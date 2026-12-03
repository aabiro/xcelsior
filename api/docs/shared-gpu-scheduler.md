# Shared GPU scheduler: one owner per GPU

Status: design accepted 2026-12-02; phase 1 in progress (see "Build order").

## The problem

A provider who also runs their own GPU services on a card (a render worker, an
inference service, a stream encoder) cannot rent that card on Xcelsior today.
The agent lists every compute process it did not start as *outside use*
(`gpu_outside_use()` in `workers/worker_agent.py`), and placement never offers
a GPU with outside use (`device_outside_use()` in
`control_plane/scheduler/filters.py`). That rule is right for processes nobody
admitted. It is wrong for the provider's own, declared work: the card sits idle
for Xcelsior whenever the provider's services are loaded, which on a shared
workstation is always.

Partitioning the card by product ("this GPU is for my renders, that one for
Xcelsior") wastes both: each side idles while the other queues.

## The model

**One scheduler owns each GPU: the Xcelsior agent's GPU broker on that host.**
Every workload that runs on the card, the provider's and Xcelsior's alike,
holds a lease from the broker while it uses the GPU. The broker decides who runs,
who waits and who yields, by one published set of rules. The control plane
keeps placing Xcelsior work on whole devices; on a shared device the host's
broker then arbitrates between that work and the provider's.

- A process inside a granted lease is a **host workload**, not outside use. It
  is reported with its lease, and placement treats the device as shared, not
  withheld.
- A compute process with no lease is still **outside use**, exactly as today:
  the device is withheld and the benchmark waits. Undeclared work never gets a
  free pass.

### Lease kinds

| Kind | Who | Holds the GPU | Preempted |
|---|---|---|---|
| `reservation` | resident provider services that keep a model loaded (an inference service, an encoder, the MPS daemon) | a fixed VRAM amount, always | never; counted out of what Xcelsior may sell |
| `work` | everything that runs to completion or serves for a while: provider renders and jobs, Xcelsior instances, batch jobs, serverless workers, spot | VRAM it declares, for as long as it runs | by the rules below, at its yield points |

Reservations are capped (`max_reserved_fraction`, default 0.30 of the card's
VRAM). A reservation that would pass the cap is refused, so resident services
cannot quietly take the card back.

### Classes and rank

| Rank | Class | Examples | Yield grace |
|---|---|---|---|
| 3 | `committed` | Xcelsior on-demand instance (the renter pays wall-clock) | never preempted by provider work |
| 2 | `interactive` | Xcelsior serverless worker; a provider's request-driven service burst | 30 s (drain in-flight requests) |
| 1 | `batch` | provider renders and jobs; Xcelsior batch jobs | 120 s (stop at the next frame or chunk) |
| 0 | `spot` | Xcelsior spot | 30 s notice, as spot has today |

### Rules

1. **Grant.** A request is granted when its VRAM fits beside the reservations
   and the granted work, and, for an `exclusive` lease, when no other work lease
   is granted. Requests are served in order of *effective rank*, then age.
2. **Exclusive.** A lease that runs code the provider does not control (a
   renter's instance or batch container) is exclusive of all other work: GeForce
   cards cannot fence VRAM between processes, so a renter's CUDA must not share
   the card with the provider's work. Reservations stay; the listing shows the
   VRAM they leave (`claimable_vram_mb`). Xcelsior-managed engines (the vLLM
   serverless images) are not exclusive: they run with a declared memory budget
   (`--gpu-memory-utilization`) and can share.
3. **Preempt.** If a request cannot be granted, the broker asks lower-ranked
   granted leases to yield, lowest rank first, newest first, until the request
   would fit. A lease is only asked if the requester's effective rank is
   strictly higher than the victim's class rank. `committed` leases are never
   asked to yield for provider work.
4. **Aging (no starvation of the waiting side).** A waiting request's effective
   rank rises by one for every `aging_s` (default 600 s) it has waited, up to
   rank 2. So provider batch work that has waited 10 minutes outranks a
   serverless worker's idle hold, and after 20 minutes it can make a busy
   serverless worker drain. Spot ages too.
5. **Bounded holds (no starvation of the running side).** A `batch` lease lasts
   at most `max_hold_s` (default 5,400 s, the same bound as the render chunk
   limit), then it must be requested again and queues behind anything that has
   aged above it. A serverless worker gives its lease back when it scales to
   zero.
6. **Yield is cooperative, and visible when it fails.** A preempted Xcelsior
   lease that does not release within its grace is stopped by the agent, as spot
   preemption is today. A preempted provider lease that does not release is
   never killed; the broker marks it `overdue`, the agent reports the device as
   `owner_busy`, and placement stops sending new Xcelsior work there until it
   clears. Either way the event is recorded with who waited, for how long and on
   whom.
7. **Committed work is protected by draining, not by killing.** A provider who
   needs the card back from a long instance sets the device to `draining`:
   running instances finish, no new ones are placed, provider work is granted as
   soon as they end. Draining is reported like any other availability state.
8. **Everything waiting is on the record.** The broker exposes its queue (each
   waiter, its class, effective rank, how long it has waited and what it waits
   on). The agent reports the shared-device summary with every observation, and
   any wait longer than `aging_s` is logged as a starvation warning on both
   sides.

### Benchmarks on a shared card

The benchmark takes an exclusive `batch` lease at rank 3 (it does not age
beyond that and it holds at most the benchmark's own run). Provider work yields
for it like it would for a renter. Reservations stay, so the benchmark measures
`allocatable_vram_mb` with them loaded, and the listing is the card minus its
reservations. Outside use (unleased processes) still defers the benchmark.

## Interfaces

- **Broker socket.** `/run/xcelsior/gpu-broker.sock`, owned by root, group
  `xcelsior-gpu`, mode 0660. Line-delimited JSON requests: `reserve`,
  `acquire`, `poll`, `heartbeat`, `release`, `status`. A lease is tied to the
  client's connection: if the client dies, its lease ends.
- **Client.** `workers/gpu_lease_client.py`, one file with no dependencies
  beyond the standard library, so the provider's services can vendor it.
  `with gpu_lease(cls="batch", vram_mb=6000, holder="render:job-123") as lease:`
  then `lease.should_yield()` between frames.
- **Agent report.** Each device in the observation carries `host_workloads`
  (`{"leases": n, "vram_mb": m, "reserved_mb": r, "owner_busy": bool,
  "draining": bool}`), alongside `outside_use`.
- **Placement.** A device whose only non-Xcelsior compute is leased host work is
  placeable, with `allocatable_vram_mb` capped at total minus reservations. A
  device with `owner_busy` or `draining` takes no new work.

## Build order

1. Broker policy core, socket server and client, with tests. (this change)
2. Agent: run the broker; count leased processes as host workloads; acquire a
   lease before starting an Xcelsior container on a shared device and release it
   when the container ends; report `host_workloads`. Agent version bump, signed.
3. Control plane: migration for the `host_workloads` columns; placement and
   evidence read them; `owner_busy` and `draining` take a device out of new
   placement.
4. Provider integrations: the render worker leases per chunk and checks
   `should_yield()` between frames; resident services are declared as
   reservations in the broker's host config; jobs that cannot be interrupted
   lease `batch` with `yieldable: false` and a declared maximum hold.
5. Roll out on the shared host; then a Qwen3-8B AWQ serverless endpoint on it.
