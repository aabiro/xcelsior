# Shared GPU scheduler: one owner per GPU

Status: design accepted 2026-12-02; phases 1-3 built (agent 2.4.7, migration 176); see "Build order".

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

| Rank | Class | Examples | Yield grace | Hold |
|---|---|---|---|---|
| 3 | `committed` | Xcelsior on-demand work: instances and batch jobs (the renter pays wall-clock) | never preempted | none |
| 2 | `interactive` | Xcelsior serverless worker; a provider's request-driven service burst | 30 s (drain in-flight requests) | 1,800 s |
| 1 | `batch` | provider renders and jobs | 120 s (stop at the next frame or chunk) | 5,400 s |
| 0 | `spot` | Xcelsior spot | 30 s notice, as spot has today | `aging_s` |

The hold is how long a granted lease keeps the rank it was granted at (see
rules 3 and 5). A request may name its own `max_hold_s`; the host config sets
the defaults.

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
3. **Preempt.** If a request cannot be granted, the broker asks granted
   leases to yield, lowest rank first, newest first, until the request would
   fit. Within its hold a lease yields only to a request whose effective rank is
   strictly higher than the rank the lease was granted at, and of another class.
   Past its hold it yields to any request of at least its class's rank.
   `committed` leases and leases that cannot yield are never asked.
4. **Aging (no starvation of the waiting side).** A waiting request's effective
   rank rises by one for every `aging_s` (default 600 s) it has waited, up to
   rank 2. A lease granted that way keeps that rank for its hold. Aging lifts a
   request over another class only, so two renders never take turns every
   `aging_s`.
5. **Bounded holds (no starvation of the running side).** Past its hold a lease
   keeps the card while nobody needs it, and yields to the next request of at
   least its class's rank. So a render that has waited `aging_s` behind a
   serverless worker that never scales to zero gets the card when the worker's
   1,800 s hold ends, and keeps it for its own hold (5,400 s, the render chunk
   bound); the worker then preempts the next fresh render at once. Worst case
   on either side is a hold plus a grace, never forever. A lease that cannot
   yield must declare its hold, and outrunning it is rule 6's failure.
6. **Yield is cooperative, and visible when it fails.** A preempted Xcelsior
   lease that does not release within its grace is stopped by the agent, as spot
   preemption is today. A preempted provider lease that does not release, or one
   that cannot yield and outruns its declared hold, is never killed; the broker
   marks it `overdue`, the agent reports the device as `owner_busy`, and
   placement stops sending new Xcelsior work there until it clears. A resident
   service seen holding more than it reserved makes the device `owner_busy` too. Either way the event is recorded with who waited, for how long and on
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

### Declared workloads (services that do not lease)

A provider service that cannot be changed to lease is declared in the host
config instead, recognised by its processes: a container name, a process name
(`comm`, host processes only) or a command path prefix (`argv0_prefix`, host
processes only).

- `reservation`: a resident service, counted at its declared `vram_mb` always,
  whatever it is doing. Declare its peak: what it holds above that makes the
  device `owner_busy`.
- `work`: a provider job that does not lease. Counted at what it holds while it
  runs, never preempted (the broker cannot ask it), and so the one way to keep
  Xcelsior waiting without a bound; the waiter's starvation warnings say so.
  Beside an exclusive Xcelsior lease it is outside use: the renter was promised
  the card less its reservations.

Leasing is better on both counts, and is the upgrade path for each declared
service.

### Benchmarks on a shared card

The benchmark takes an exclusive `committed` lease, as a renter would, and
waits up to 300 s for it. Provider work yields for it; declared work that is
running defers it. Reservations stay, so the benchmark measures allocatable VRAM
with them loaded, and verification judges it against the card less its
reservations (`host_gpu_devices.host_reserved_mb`), which is also what
placement may give work. Outside use (undeclared, unleased processes) still
defers the benchmark.

## Interfaces

- **Turning it on.** `XCELSIOR_GPU_SHARING=1` in the host's `worker.env`, on a
  single-GPU host. The contract is `/etc/xcelsior/gpu-broker.json`:

  ```json
  {
    "max_reserved_fraction": 0.5,
    "batch_max_hold_s": 5400,
    "interactive_max_hold_s": 1800,
    "draining": false,
    "declared": [
      {"holder": "inference-service", "vram_mb": 6144,
       "match": {"container_name": "inference-service"}},
      {"holder": "mps", "vram_mb": 64, "match": {"comm": "nvidia-cuda-mps"}},
      {"holder": "validation-worker", "kind": "work",
       "match": {"argv0_prefix": "/srv/work/validation/"}}
    ]
  }
  ```

  `max_reserved_fraction` is at most 0.75. A config the broker refuses leaves the
  GPU unshared, as before, and the agent logs why.
- **Broker socket.** `/run/xcelsior/gpu-broker.sock`, owned by the worker's
  service user, group `xcelsior-gpu` when that group exists (else the service
  user's group), mode 0660. The service user must be a member of
  `xcelsior-gpu` to hand the socket to it, and so must every user whose
  processes lease (`groupadd --system xcelsior-gpu; usermod -aG xcelsior-gpu
  <user>`); a process started before its user joined keeps its old groups.
  Line-delimited JSON requests: `reserve`, `acquire`, `poll`, `heartbeat`,
  `release`, `status`. A lease is tied to the client's connection: if the
  client dies, its lease ends.
- **Client.** `workers/gpu_lease_client.py`, one file with no dependencies
  beyond the standard library, so the provider's services can vendor it.
  `with gpu_lease(cls="batch", vram_mb=6000, holder="render:job-123") as lease:`
  then `lease.should_yield()` between frames.
- **Agent report.** Each device in the observation carries `host_workloads`
  (`{"leases": n, "vram_mb": m, "reserved_mb": r, "owner_busy": bool,
  "draining": bool}`), alongside `outside_use`.
- **Placement.** A device whose only non-Xcelsior compute is leased or declared
  host work is placeable, with `allocatable_vram_mb` the card less its
  reservations (migration 176). A device with `owner_busy` or `draining` takes
  no new work.
- **Listings.** `/api/v2/gpu/available` (each row and its inventory),
  `/api/v2/marketplace/search` and `/marketplace` carry `placeable_vram_gb`:
  the most one job can be granted, `allocatable_vram_mb` rounded down to 0.1 GB.
  `vram_gb` stays the card's size, because the rate card prices by it. A VRAM
  filter and the VRAM sort use the placeable value, and the dashboard shows a
  shared card as "4.6 of 12 GB per job" and "Shared with the host's own work"
  in place of "Whole GPU".
- **Xcelsior's leases.** A managed vLLM serverless worker carries
  `gpu_share: {"engine": "vllm", "vram_mb": n}` in its spec; it leases
  `interactive`, shares the card, and the agent passes
  `--gpu-memory-utilization n/total`. Every other workload runs code the host
  does not control and leases exclusive: `spot` for spot, `committed` for the
  rest. A start waits up to 150 s for the grant, then is refused
  (`gpu_shared_busy`) and placed again.

## Build order

1. Broker policy core, socket server and client, with tests. (done)
2. Agent: run the broker; count leased processes as host workloads; acquire a
   lease before starting an Xcelsior container on a shared device and release it
   when the container ends; report `host_workloads`. Agent version bump, signed.
   (done: 2.4.7)
3. Control plane: migration for the `host_workloads` columns; placement and
   evidence read them; `owner_busy` and `draining` take a device out of new
   placement. (done: 176)
4. Provider integrations: the render worker leases per chunk and checks
   `should_yield()` between frames; resident services are declared as
   reservations in the broker's host config; jobs that cannot be interrupted
   lease `batch` with `yieldable: false` and a declared maximum hold.
5. Roll out on the shared host; then a Qwen3-8B AWQ serverless endpoint on it.
