# Slurm adapter and pod tier: production implementation plan

Status as of 2026-11-07 (updated the same day: Alliance facts verified against the official docs, decisions D1–D6 made, admin HPC dashboard fixed; updated 2026-11-08: Phase 0 hardening and the research corrections in §5a). Owner: Aaryn Biro. Audience: whoever implements it, human or agent.

**The claim this plan makes true:** "Slurm schedules GPUs inside a cluster. Xcelsior schedules across clusters." Xcelsior is the meta-scheduler: one control plane that submits into Slurm-run clusters, Kubernetes facilities and independent hosts through one marketplace. Public wording stays "Slurm-native, integration-ready" until a partner route lands.

The local two-node validation kit is in [slurm-local/](slurm-local/README.md). Phase 1 below is that kit.

---

## 1. Where things stand (verified)

### 1.1 What existed before this change (adapter v2.2)

`workers/slurm_adapter.py` turned a job dict into an sbatch script and shelled out to `sbatch`, `squeue`, `sacct` and `scancel` **on whatever machine ran it**. It was reachable from an admin-only API route (`/api/slurm/*` in `api/routes/health.py`), the CLI (`xcelsior slurm-submit`) and the admin HPC dashboard page. It had never run against a real Slurm controller. Reading it and then running it against one found 25 defects; the full list is in the appendix. The ones that matter most:

- It could not express a CPU job, a payload command or a node target. It could not return output or report start/end times. Four of the six local validation cases were impossible to write against it.
- **Reconcile crash.** Any PENDING job raised `CheckViolation` and aborted the whole reconcile pass. The adapter wrote its job state `queued` into `slurm_job_mappings.observed_state`, whose constraint (migration 067) does not allow it. A regression test fails on the old code with exactly that error and passes on the new code.
- **Command injection.** Job name, tier, extra env and image were interpolated raw into the generated script. Through the admin API, that was command injection on the target cluster.
- **Wrong final state.** `sacct` reports `CANCELLED by <uid>`, which mapped to `failed`. Every cancelled job read as failed once it left controller memory.
- **First job always failed.** Output went to a directory the script created *after* Slurm had already opened the output file. The first job on every node failed.
- **Bad profiles.** The `generic` profile requested `gpu:gpu:N`, which no cluster matches. The `nibi` profile described 4 × A100 per node; Nibi is an H100 cluster (288 H100, 8 per node). Unknown profile names silently fell back to `generic`.
- **Lying cancel.** Slurm 25.11's plain `scancel` exits 0 and prints nothing for unknown or aged-out ids, so cancel "succeeded" on any id. The container rehearsal found this.

### 1.2 What this change delivers (adapter v3.0, phase 0)

Done, unit-tested (111 adapter tests, 14 pod tests, 2 new database regression tests) and run end to end against a real Slurm 25.11 cluster in the container rehearsal. All 24 suite cases passed, including the optional SYNC-1 against the pytest database. The pyright gate is at 0 under Python 3.12.

- **Transport.** `SlurmRunner` runs commands locally or over SSH, with the script on stdin and one quoted argv per connection. A forced-command gate, `xcl-slurm-gate`, allowlists exactly those shapes. This is the access model of Alliance automation ("robot") nodes: restricted key, `from=`, `command=`.
- **Profiles.** Operators add profiles through `XCELSIOR_SLURM_PROFILES_FILE`, and unknown names are errors. Profiles now carry:
  - typed or untyped GRES;
  - a CPU partition;
  - a `qos` switch;
  - memory scaling;
  - default and maximum walltime;
  - an output directory;
  - an SSH host;
  - a `cluster_id`, now stored on every mapping.
- **Job spec.** New fields: `command`, `num_gpus: 0` for CPU jobs, `nodelist`, `partition`, `cpus`, `mem_gb` and `walltime`. Every directive value is validated, every shell value is quoted, and `--comment xcelsior:<id>` makes jobs findable after a crash.
- **Errors.** Every failure carries a machine-readable `error_code`: `unsatisfiable_request`, `invalid_partition`, `invalid_nodelist`, `invalid_gres`, `walltime_exceeds_limit`, `transport_error`, `not_found`, `already_terminal`, `invalid_job_spec`, `unknown_profile` and others.
- **States.** The full Slurm state list is mapped. `CANCELLED by <uid>` is normalised, and anything unknown maps to `unknown`, never a guess. A projection onto the database's observed-state vocabulary ends the CheckViolation. The reconcile routes each mapping through its cluster's profile, and one failing row no longer stops the pass.
- **Metering.** `get_slurm_job_accounting()` returns epoch `submitted_at`, `started_at` and `completed_at`, `duration_sec` (ElapsedRaw), `gpu_count`, `gpu_seconds` and `billable`. `accounting_to_meter_fields()` projects that onto `billing.UsageMeter`.
- **Output.** `get_slurm_job_output()` reads the tail of stdout or stderr through the transport.
- **Pod data model.** `workers/slurm_pod.py` builds a pod spec (`xcelsior.pod/v0`) from scheduler inventory, probe jobs and facility declarations. Each field carries provenance: observed or declared, the method, and the Slurm job id as evidence. `verify_pod_spec()` rejects overclaims.
- **Alliance profiles, verified.** The `nibi` and `narval` profiles were checked against docs.alliancecan.ca and against Alliance's own automation wrapper (`slurm_commands.sh`). See §3 P3.1 for what that changed.
- **Admin HPC dashboard fixed.** The page and its API contract now agree: submit, preview, cancel, refresh and the job list all work, and the page is admin-only like its routes.
- **Wiring.** The API route and CLI file mappings under the profile's `cluster_id`. The CLI accepts file profiles. The module imports without the database stack.

### 1.3 Known gaps left open on purpose

Resolved since this plan was first written: the broken HPC dashboard, the QoS default (decision D6), the unverified Alliance profiles, and the two locally failing Prometheus tests. The tests failed because a local `.env.test` set `GUNICORN_WORKERS=2`; `tests/conftest.py` now pins 1.

Still open, each placed in a phase below:

1. **`register_slurm_job` still re-points an open mapping.** `ON CONFLICT (xcelsior_job_id) DO UPDATE SET slurm_job_id = …` re-points a non-terminal mapping at a new Slurm id, which contradicts its own docstring. → P2.2
2. **Polling cost.** Reconcile polls one `squeue` per job, which means N SSH round trips per tick. Alliance also asks that scripts not poll `squeue` every few seconds. → P2.3
3. **No `preempted` observed state.** The constraint lacks it, so a preempted job projects to `cancelled` (terminal). Decision D2 adds it in P2.1's migration.
4. **Untested container paths.** The Docker runtime path escapes the job cgroup, and the Apptainer path has never run. → P2.7
5. **Alliance automation is not for AI agents.** Alliance states its automation nodes "are not suitable for usage of AI agents". Agent-originated bookings must never be routed to an Alliance cluster. → P3.2

---

## 2. Target architecture

```mermaid
flowchart LR
  subgraph CP[Xcelsior control plane]
    API[API and MCP tools] --> SUB[Slurm submitter]
    SCHED[Scheduler / placement] --> SUB
    REG[(slurm_clusters registry)] --> SUB
    SUB --> MAP[(slurm_job_mappings)]
    REC[Reconciler task] --> MAP
    ACCT[Accounting ingester] --> MET[(usage_meters / attempts)]
    PODV[Pod verifier] --> POD[(pod_listings + evidence)]
  end
  subgraph CONN[Cluster connector]
    RUN[SlurmRunner over SSH] --> GATE[forced-command gate on the login or robot node]
  end
  SUB --> RUN
  REC --> RUN
  ACCT --> RUN
  PODV --> RUN
  GATE --> SLURM[slurmctld / slurmdbd]
  SLURM --> NODES[compute nodes]
```

**Principles:**

- **The cluster is authoritative for its own state; Xcelsior is authoritative for intent.** Xcelsior records `desired_state`, observes `observed_state` and reconciles the two. It never infers a job's fate from silence.
- **Every remote action is one allowlisted command over one restricted key.** No interactive shells, no agent forwarding, no ad-hoc scripts on the partner's login node.
- **Billing time comes from the cluster's accounting (slurmdbd), not from Xcelsior's polling clock.** Polling lag must never change a bill.
- **The partner keeps its scheduler, its hardware and its policy.** The adapter adapts to the site, never the reverse.
- **Every spec on a pod listing is either observed by a scheduler-run job, with the job id as evidence, or labelled as declared by the facility.**

---

## 3. Phases

Sizes: S ≈ 1–2 days, M ≈ 3–5 days, L ≈ 1–2 weeks of focused work. Each phase ends with an exit gate.

### P0: adapter correctness (done in this change)

See §1.2. Exit gate: done.
- Unit tests green.
- DB regression proven on old code.
- Rehearsal: 24/24 cases, SYNC-1 included.
- Pyright gate at 0.

### P1: local two-node validation (done 2026-11-07)

Ran `slurm-local/` on the real tower and ASUS. V-1 to V-12 passed, and all 24 suite cases passed, SYNC-1 included. Docker and the runners were unchanged. The results are in `slurm-local/RESULTS_2026-11-07.md` and the evidence in `slurm-local/evidence/r1107050537/`. The cluster stays installed, with services disabled at boot. The real run found three kit defects that the containers had hidden, all fixed: a SIGPIPE false failure in preflight, an empty untouchables snapshot, and an `~/.ssh/config` alias whose `Host *` key bypassed the restricted key.

Exit gate:
- `CHECKLIST.md` sections A–C all PASS (SYNC-1 optional);
- rollback verified on both machines (section D), or the cluster kept running by choice;
- `RESULTS_TEMPLATE.md` filled in from the run's `results.json`.

Watch-outs:
- The ASUS's hardware crashes can take a node DOWN mid-run. Re-run the affected case with `--only` before calling it an adapter failure.
- The tower is production-adjacent. The kit caps Slurm at 8 GB and 8 CPUs on it in total, starts nothing at boot and proves Docker and the runners unchanged (V-12). Its GPU is shared with services outside Slurm (MPS, pxl-publisher, a GPU test worker, a Docker container), found 2026-11-08.

### P2: control-plane integration (the production path)

This turns the adapter from an admin tool into a placement target for real jobs. Everything here runs in the control plane on prod and reaches clusters only through the connector.

#### P2.1 Cluster registry (M, needs a migration)

- Add a table `slurm_clusters` with these columns:
  - `cluster_id` (PK), `display_name`, `profile` (JSONB, the same keys as today's profile dicts), `ssh_host` and `ssh_port`;
  - `known_hosts_line` (the pinned host key, never trust-on-first-use);
  - `credential_ref` (a Vaultwarden / secret-store reference, never the key itself);
  - `remote_user`, `status` (`active | paused | retired`), `owner_org`, `created_at` and `updated_at`.
- `available_profiles()` reads the registry. Built-ins and the JSON file become seed data and a dev override.
- `get_runner()` builds SSH options from the registry: `-F <generated config> -o UserKnownHostsFile=<tmp pinned file> -o StrictHostKeyChecking=yes -i <materialised key> -o IdentitiesOnly=yes -o IdentityAgent=none`. The key is materialised to a 0600 tmpfs file for the call's lifetime. Never let the service user's `~/.ssh/config` apply. IdentityFile entries accumulate across Host blocks, so a `Host *` key gets offered first. On the local run that let an unrestricted key in.
- Admin API for CRUD, plus a "test connection" action that runs `sinfo --version` and `scontrol show config` through the gate.
- Bookkeeping per `CONTRIBUTING`/memory rules: a domain claim in `control_plane/db_roles.py`, `EXPECTED_HEAD` bumps, and the migration applied to both the dev and pytest databases.
- Acceptance: the adapter never reads a profile from code in production, and `cluster_id` on every mapping is a foreign key to `slurm_clusters`.

#### P2.2 Submission inside the job lifecycle (L)

- A Slurm cluster becomes a placement target alongside hosts. The scheduler creates a `job_attempts` row (migration 055) whose target is `slurm:<cluster_id>`, then calls the submitter.
- **Idempotent submit:**
  1. The submit key is `attempt_id`.
  2. Before any `sbatch`, look for an existing job carrying `--comment xcelsior:<job_id>`: `squeue --me -h -o "%i %k"`, then `sacct -X -n -o JobID,Comment` (needs `AccountingStoreFlags=job_comment` on the site, or fall back to `JobName=xcl-<job_id>`).
  3. If one exists, register it instead of resubmitting.
  4. This closes the crash window between `sbatch` and the mapping insert.
- Fix `register_slurm_job` so that a conflict on an open mapping with a *different* Slurm id raises, rather than re-pointing. The same id is a no-op. Always pass `tenant_id` and `attempt_id`, so the existing unique indexes do their job.
- Every remote failure maps to an attempt outcome:
  - `error_code` in {`unsatisfiable_request`, `invalid_*`, `walltime_exceeds_limit`} → attempt `rejected` (terminal, not retried);
  - `transport_error`, `timeout`, `controller_unreachable` → retry with backoff, then `lost`.
- Acceptance tests:
  - a crash injected between `sbatch` and register leaves exactly one Slurm job and one mapping after recovery;
  - a retried submit never creates a second job;
  - rejected requests never retry.

#### P2.3 Reconciler as a durable scheduled task (M)

- Register it through `control_plane.scheduled_tasks.register_task(..., service=...)` under its own database identity. It runs every 15–30 s per active cluster.
- **Batch per cluster:** one `squeue -h -j <id,id,…> -o %i|%T|%R` plus one `sacct -X -n --parsable2 -j <ids> -o JobID,State,…` per tick, instead of one call per job. Chunk at about 200 ids per call. Keep every argument free of spaces and quotes, since site wrappers word-split the command.
- **Interval per profile.** 15–30 s on clusters we run. On Alliance clusters, 60 s or more and sacct-first: their docs ask that scripts not run `squeue` "at high frequency (e.g. every few seconds)". Also respect `MaxSubmit`: 1000 pending or running jobs per account.
- Persist `observed_state` and `last_observed_at` as today. Alert when `last_observed_at` is older than 3× the interval for any open mapping.
- `not_found` handling: if the job is in neither squeue nor sacct for N consecutive ticks, mark the mapping `unknown` and raise an operator event. Never assume it completed.
- Desired → cluster: `desired_state = cancelled` sends `cancel_slurm_job`. Treat `already_terminal` as success.
- Acceptance tests:
  - a load test with 2,000 open mappings on the rehearsal cluster finishes a tick in under 10 s;
  - a controller restart during a tick loses no transition.

#### P2.4 Metering and billing from accounting (L)

- On a terminal transition, the accounting ingester calls `get_slurm_job_accounting()`. It writes or settles the attempt's meter through the existing attempt-billing path (`control_plane/attempt_billing.py`, `billing.settle_attempt_meter`):
  - `started_at` and `completed_at` come from slurmdbd;
  - `duration_sec` is ElapsedRaw;
  - `gpu_seconds` = ElapsedRaw × AllocTRES `gres/gpu`.
- While running, the active meter uses `started_at` and leaves `completed_at = 0.0`, the shape METER-3 proves.
- Rules, each with a test:
  - a job cancelled while pending is never billed (`billable = false`);
  - a timeout bills to its end;
  - a requeued job bills each run segment, which needs `sacct --duplicates`;
  - a preempted job bills to the preemption time.
- Daily reconciliation: sum the day's `sacct` `ElapsedRaw × GPUs` per cluster and compare it with meter rows. Alert on any drift over 1%.
- Pricing comes from the cluster's rate card in the registry. A partner facility has its own rate, distinct from host offers.
- Acceptance: billing a set of rehearsal jobs reproduces `sacct` to the second, and the reconciliation report is clean.

#### P2.5 Output and artifacts (M)

- Shared-filesystem clusters: the adapter reads output through the gate (`tail -c`) and caps it at 64 KiB per fetch. A streaming endpoint pages with an offset (add `tail -c +<offset>` to the gate allowlist with bounds).
- Large artifacts: an `rsync` pull through the site's transfer wrapper (Alliance ships one), into Xcelsior's artifact store with tenant scoping. Retention follows the artifact policy.
- Acceptance: a 100 MB result file arrives intact with its checksum verified, and output from another tenant's job is unreachable.

#### P2.6 API, MCP and UI parity (M)

- New tenant-facing endpoints:
  - `POST /api/v1/hpc/jobs` (command, image, num_gpus, walltime, cluster or pod);
  - `GET /api/v1/hpc/jobs/{id}` (Xcelsior id, never a raw Slurm id);
  - `DELETE` the same path;
  - `GET /api/v1/hpc/jobs/{id}/output`;
  - `GET /api/v1/hpc/clusters`.
- These are scoped to the tenant, not admin-only. Map `error_code` onto HTTP status: 400 `invalid_*`, 409 `already_terminal`, 422 `unsatisfiable_request` or `walltime_exceeds_limit`, 503 `transport_error` or `controller_unreachable`.
- MCP tools `submit_hpc_job`, `get_hpc_job`, `cancel_hpc_job`, `get_hpc_job_output` and `list_hpc_clusters`. They return `error_code` verbatim so agents can branch. Regenerate `mcp/openapi-v1.json` and run `npm run generate:api`.
- ~~Move the HPC dashboard page onto the v1 endpoints.~~ Done 2026-11-09: `/dashboard/hpc` was rebuilt as an internal operator console on `/api/v1/hpc/*` (cluster health, connection check, jobs by state and cluster, cached output and reported progress). Submit and cancel still go through the admin-only `/api/slurm/*` bridge. `hpc-page.test.tsx` pins the page; `TestHpcDashboardContract` still pins the bridge shapes. Not yet looked at in a browser against staging data.
- Keep the old `/api/slurm/*` admin routes until the UI moves, then remove them.
- Acceptance: an agent books, polls, cancels and fetches output through MCP alone, and the UI shows the same states as the API.

#### P2.7 Security (M, gates any external cluster)

- **Payload trust (decision D1).** Who may run arbitrary `command`s on a partner cluster, and under whose account?
- **Gate per cluster.** The gate's allowlist is versioned in the repo. Every allow and deny is shipped to the audit log with tenant, job and cluster ids.
- **Keys.** One key per cluster, rotated quarterly. `from=` is pinned to the control plane's egress IPs; the prod Hetzner address must be stable or proxied. Rotation runbook and tested revocation.
- **Containers.** Apptainer only on shared clusters, with `--containall` and no host mounts beyond the job's work dir. Remove the Docker runtime path from non-owned profiles, because it escapes Slurm's cgroups.
- **Secrets** never appear in generated scripts. Pass them through the site's mechanism or not at all.
- Run a `/security-review` and a red-team pass on the script generator (fuzz every job field through `bash -n` and execution in a sandbox).
- Acceptance: the fuzzer finds no field that reaches shell evaluation, and a pen-test of the gate finds no escape.

#### P2.8 Observability (S)

- Metrics: submissions by `error_code`, submit latency, reconcile lag, transport failures per cluster, accounting drift, and the gate deny rate. Wire them into the existing Prometheus and Grafana setup, with alerts on reconcile staleness, transport failures over 5 minutes and drift over 1%.

#### P2.9 Rollout (S)

1. Feature flag `slurm_placement`.
2. **Shadow mode:** the reconciler and accounting ingester run against the local cluster while billing is computed but not charged, and compared for a week.
3. Admin-only.
4. Allowlisted tenants.
5. General availability.

The rollback switch is the flag; mappings stay for audit.

**P2 exit gate:**
- the local cluster is registered as a real cluster in staging;
- jobs placed through the scheduler run, reconcile and bill to the second;
- the MCP round trip works;
- the security review is closed;
- the dashboards are live.

### P3: academic scale validation (research; contingent on a PI and Mitacs)

Nothing here starts until a sponsoring PI exists. Research use only; no commercial workloads on the cluster.

- **P3.1 Profile truth (done 2026-11-07, from the official docs).** These changed the profiles:
  - **Partitions:** Alliance routes each job to a partition from its resources and walltime (by-node or by-core, 3 h to 7 day tiers). The `nibi` and `narval` profiles now omit `--partition`.
  - **GPU requests:** `--gpus-per-node=h100:N`, or `--gpus=h100:N` across nodes. The docs say `--gres=gpu:…` "may not be supported in the future". Profiles gained `gpu_request: "gpus"`. Nibi's MIG names are `h100_1g.10gb`, `h100_2g.20gb` and `h100_3g.40gb`; MIG isn't modelled yet.
  - **Accounts and time:** `--account=def-<pi>` and `--time` are required, and there is no user QoS. Profiles gained `account_required`, and submits without an account return `missing_account`.
  - **Bundles:** Nibi gives each H100 14 cores and 250 GB; Narval gives each A100 12 cores and 124 GB. Profiles set `--cpus-per-gpu` and size memory under the bundle.
  - **Modules:** `cuda/12.2` and `python/3.11` (3.11.2 and 3.11.5) exist; Apptainer is a module, now loaded.
  - **Hardware:** Nibi has 36 nodes of 8 × H100 SXM 80 GB with NVLink, and Nokia Ethernet at 200 Gb/s non-blocking between GPU nodes. Narval has 4 × A100 40 GB per node on InfiniBand HDR. Graham is retired, and submissions to it are refused.
  - **Remaining:** confirm all of this on a real run (P3.3). Model MIG instances, and `--switches=1` for tightly coupled jobs.
- **P3.2 Automation access (S, needs the PI).** The rules, from Alliance's automation page:
  - Access is by request, explaining the exact commands and tools.
  - The key must be uploaded to CCDB, not `authorized_keys`, and carry all three of `restrict`, `from=` and `command=`.
  - `from=` must be a public IP pattern at least as specific as `x.y.z.*`. Prod's egress (46.225.20.97) qualifies.
  - The node is `robot.nibi.alliancecan.ca`.

  Alliance's own `slurm_commands.sh` allows `squeue`, `scancel`, `sbatch`, `scontrol`, `sq`, `sinfo` and `sacct`, plus `cat` and `ls`. It runs `$SSH_ORIGINAL_COMMAND` unquoted, so the adapter now sends only word-split-safe tokens, with no env prefix and output read with `cat`. `TestWordSplitSafeTransport` pins this. **Alliance states that automation nodes "are designed for predictable workloads. They are not suitable for usage of AI agents."** So the research project uses deterministic, scripted adapter traffic only. No MCP or agent-originated submission is ever routed to an Alliance cluster, and the access request must say so.
- **P3.3 Validation runs (M).** Run the same suite with a `nibi` profile at small scale: CPU, 1 GPU and 1 node × 8 GPUs. Add cases for multi-node jobs, requeue/preemption accounting and the NCCL all-reduce probe (P4.2).
- **P3.4 Write-up (S).** The results report is the research output and the proposal's evidence.

Exit gate: the suite passes on Nibi at small scale, and the profile is corrected from observed behaviour.

### P4: pod tier productization

Build on `slurm_pod.py`'s spec. The facility partner brings the hardware and capex; Xcelsior brings orchestration, metering and the agent booking layer.

- **P4.1 Data model (M, migration).** Tables:
  - `pod_listings`: `pod_id`, `cluster_id` FK, `partition` or `reservation`, `status`, `spec` JSONB in `xcelsior.pod/v0`, `listing_title` and `rate_card`;
  - `pod_verifications`: append-only, with `pod_id`, `spec_snapshot`, `checks`, `status`, `probe_job_ids` and `verified_at`.

  A listing is bookable only while its latest verification is `verified` and younger than its re-verification interval.
- **P4.2 Verification pipeline (L).** Probe jobs at onboarding and on a schedule:
  - per-node GPU (NVML);
  - NVLink topology (`nvidia-smi topo -m`, replacing v0's link-count approximation);
  - NIC link speed and RDMA devices (`ibv_devinfo`, `rdma link`);
  - fabric bandwidth with `nccl-tests` all-reduce across all nodes, which verifies "800G per GPU" as achieved bus bandwidth against the declared figure with a tolerance.

  Drift fails verification and suspends the listing with an operator event. The spec version moves to `v1` with the fabric fields.
- **P4.3 Booking model (L, decision D5).** Whole-pod or block bookings map to a Slurm reservation (`scontrol create reservation`, which needs operator rights the partner grants) or a dedicated partition. Jobs submitted under a booking carry `--reservation`. Billing is per pod-hour for the booked window, not per job. There is a cancellation and no-show policy.
- **P4.4 Marketplace surface (M).** Listing pages with each spec's provenance shown ("verified by job 4123 on …" vs "declared by facility"). Book-a-pod in the API, MCP (`list_pods`, `book_pod`, `get_pod_booking`) and UI.
- **P4.5 Partner onboarding (S, contract).** The partner provides:
  - a Slurm account and a robot/automation key path;
  - accounting read access (`sacct` for our jobs);
  - a reservation or partition for bookings;
  - a declared spec sheet;
  - an SLA.

  Xcelsior provides orchestration, metering, payment and the agent booking layer.

Exit gate: one partner pod listed with `verified` status from P4.2 probes, booked end to end through MCP, and billed per pod-hour.

---

## 4. Testing strategy

| Layer | What | Where |
|---|---|---|
| Unit | job translation, quoting, error codes, state maps, accounting parsing, pod spec; Slurm output shapes captured from a real cluster | `tests/test_slurm_adapter.py`, `tests/test_slurm_pod.py` |
| Database contract | mapping constraints, reconcile projection, idempotent register, terminal retention | `tests/test_shared_state_contract.py` |
| Real Slurm, no hardware | the container rehearsal: two nodes, real slurmctld/slurmdbd/MariaDB, GPU via NVML, SSH through the gate; also install and rollback | `hpc/slurm-local/rehearsal/run-rehearsal.sh` |
| Real hardware | the same suite on tower + ASUS | `hpc/slurm-local/tests/validate_adapter.py` |
| Live gates | P2 acceptance cases (crash recovery, batching load, billing to the second) added to `tests/live/`, which skips silently without a cluster; check it before calling a gate unasserted | `tests/live/` |
| Security | field fuzzer through `bash -n` + sandboxed execution; gate allowlist tests | P2.7 |

CI note: GitHub Actions was billing-locked from about 2026-07-21 to 2026-12-01. Lint, black and pyright now run on hosted runners on every push to main and every pull request (`ci.yml`). The Slurm unit tests (`tests/test_slurm_*.py`) are in `ci.yml`'s `test` job, which cannot pass until CI has a Stripe catalog (`api/scripts/ci-runner/README.md`, "What hosted CI cannot pass yet"), so run them locally until then. The rehearsal is not a CI job yet. It needs Docker, the Slurm debs that `scripts/05-build-slurm-debs.sh` builds (about 15 minutes), and a GPU for the GPU cases, which the suite has no mode to leave out. Hosted runners have Docker but no GPU, and the sandboxed self-hosted runner has no Docker socket. A nightly rehearsal needs either a CPU-only mode in `validate_adapter.py` or a GPU runner with Docker.

---

## 5. Decisions (made 2026-11-07)

These were open questions. Each is now decided on the recommendation below. Any can be revisited; the "Status" column says what is already built on it.

| # | Decision | Chosen | Why | Status |
|---|---|---|---|---|
| D1 | Whose account runs tenant code on a partner cluster | **One Xcelsior service account per partner cluster**, with per-tenant Unix groups for output separation and the strict payload policy of D4. Academic clusters are the exception: there the PI's allocation runs research jobs only, never tenant work | Partners sign one contract with one accountable party. Per-tenant accounts on a partner's cluster would make Xcelsior an identity provider for someone else's site | Shapes P2.1 (`credential_ref` per cluster) and P2.7 |
| D2 | `preempted` as an observed state | **Add it to the constraint** in P2.1's migration | Spot and preemptible capacity need to tell preemption from cancellation. Until then a preempted job projects to `cancelled` and stays terminal | Pending: P2.1 migration |
| D3 | Billing source of truth for Slurm jobs | **slurmdbd accounting** (Start, End, ElapsedRaw) | Polling lag must never move money; ElapsedRaw is exact to the second | Built: `get_slurm_job_accounting`, METER-1..3 |
| D4 | Tenant `command` payloads | **Free-form command inside an allowlisted Apptainer image** on clusters we don't own. On our own clusters, a bare command is allowed for operators | A partner's login and compute nodes run only what their policy allows; the image allowlist is that policy | Shapes P2.6 and P2.7 |
| D5 | Pod booking mechanism | **Slurm reservations** (`scontrol create reservation`) | Time-boxed, native to Slurm, and they leave the partner's partitions alone | Shapes P4.3 |
| D6 | `--qos` on built-in profiles | **Off by default**, on per cluster where the site defines QoS | Clusters reject QoS names they don't define; Alliance has no user QoS | Built: `qos: False` default; `qos: True` opt-in |
| D7 | How a Slurm mapping relates to a job's attempts (blueprint 2.1, chosen 2026-11-08) | **One mapping per submission**: `mapping_id` is the key, `submission_name` is the job's name in Slurm (`<job id>-a<n>` for a scheduler attempt), and a job has at most one open mapping | A retry is a new attempt and a new Slurm job. Keyed by job, a second attempt could only overwrite the first, losing its record and the run it bills. A separate attempt table would repeat every mapping column | Built: migration 157 |
| D8 | Billing a suspended job's time (blueprint 2.3; approved by the owner 2026-11-08) | **Suspended seconds are billed only while the job still holds its GPUs.** Slurm keeps a suspended job's allocation (nodes, memory, GRES) unless the site releases it, so the default per cluster is `suspend_holds_gres = true`; a cluster whose suspend policy releases GRES is registered with it false and its suspended time is free. ElapsedRaw excludes suspended time, so the ledger stores `Suspended` beside it and bills `ElapsedRaw + Suspended` when GRES is held, `ElapsedRaw` when not. The other segment rules are the plan's own (P2.4): a job cancelled before it started bills nothing; a TIMEOUT run bills `min(ElapsedRaw, time limit)`, the §5a cap, so enforcement lag is never the tenant's; a preempted run bills to the preemption time; every run of a requeued job bills on its own record | Allocation billing charges what was withheld from others. A suspended job that keeps its GRES keeps a GPU idle for everyone else; one whose GRES was released does not | Built: migration 158 (`slurm_billing_segments`), `workers/slurm_billing.py` |

## 5a. Corrections from the 2026-11-08 research, and Phase 0

A sourced review of this plan against SchedMD's documentation and source, Alliance policy, and how other systems drive Slurm found the following. **Phase 0** (no new features) is done in the repository: public claims corrected, the adapter defects below marked *fixed*, the gate rewritten, and the kit reworked around a service account. The kit changes were installed on the real machines the same day, after a rollback of the 2026-11-07 install: V-1 to V-12 and 26 of 26 suite cases passed, SEC-1 and SEC-2 included (`slurm-local/RESULTS_2026-11-08.md`).

**Fixed in Phase 0**
- Multi-node GPU and memory requests put the job's total on every node (`--gres` and `--mem` are per node): 16 GPUs on Nibi asked for 3,844 GB per node. Now per node, with `srun` so the payload runs on every node.
- A remote runner refuses to run without its own `-F` ssh config; `XCELSIOR_SLURM_SSH_OPTIONS` no longer drops it; the SSH env overrides apply only to the profile named in `XCELSIOR_SLURM_SSH_PROFILE`.
- The script builder's QoS fallback was True; a job missing from squeue and sacct reported `failed` (now `unknown`); `controller_health()` uses `scontrol ping`, since `sinfo --version` never reaches the controller.
- The gate admitted any flags on read commands and passed `sbatch` scripts unread. It now admits exact argv shapes and refuses `#SBATCH` directives outside the adapter's set. Jobs ran as the operator's account, whose `~/.ssh` and `~/.bashrc` a job could write; they now run as `xclslurm`, with the key in a root-owned file and an sshd `ForceCommand`.
- MariaDB lacked `innodb_snapshot_isolation=OFF`, which SchedMD requires (MariaDB 11.8's default can stop slurmdbd).

**Phase 1 progress (2026-11-08): the reconciler's first slice is built**
- `workers/slurm_reconciler.py`, the only code that polls Slurm for job state, runs as the `slurm_reconcile` scheduled task (30 s tick; each cluster at its own `poll_interval_seconds`). A pass sends one `squeue --me -t all` and, only for jobs that have left the controller, one `sacct -D -X -S now-Nminutes`. A mapping is settled only when its job is gone from the controller and its latest accounting run is finished. Writes happen on change only, guarded by `version`. Health is kept in three parts with a jittered breaker, and adapter-named jobs with no mapping are reported as orphans. `sync_slurm_statuses` now delegates to it.
- Migration 152 adds `slurm_clusters` (the registry, with a CHECK that a research-only cluster is never marketplace or agent-reachable) and widens `observed_state` with `preempted`, `held` and `suspended`. Alliance profiles are `research_only` in code. Clusters are registered explicitly (`slurm_reconciler.register_cluster`), so the task is idle in production until one is.
- On the real cluster: SYNC-1 passes with the new settle rule, and SYNC-2 shows five open jobs costing exactly one squeue and one sacct. The scheduled path ran once through the real gate and recorded health and orphans.
- **Scenario matrix (1.4), done 2026-11-08 on the real cluster** (run `r1108113648`): requeue, spot preemption, OOM, SPECIAL_EXIT hold, suspend/resume and a node failure (slurmd killed on the asus). In every case the mapping stayed open while Slurm could still bring the job back, and settled correctly once it couldn't, with accounting holding every run (`REQUEUED`/`PREEMPTED`/`NODE_FAIL` before the final one).
- **Job-id reuse, staged 2026-11-08, and it was not covered by construction.** Cluster-scoped keys do cover the same id on two clusters. But one cluster renumbers from FirstJobId when its controller state is lost, and wraps at MaxJobId, and the bounded sacct window only excludes records *older* than a mapping. Staged with a scripted cluster, four cases failed: a settled mapping's id could not be registered again (067's unique index covered settled rows, so `sbatch` succeeded and registration then failed); a newer job under an open mapping's id was taken for it, in squeue and in accounting; and such a job was not reported as an orphan. Fixed: migration 153 makes the id unique among open mappings only, and the reconciler accepts a job under a mapping's id only if its name is that mapping's `xcl-<xcelsior job id>` (a name without the prefix, from a job the adapter didn't submit, is matched by id as before). Orphans are matched by name too. Registering a new job onto an id an *open* mapping holds is still refused, except from the two submit paths (`just_submitted=True`): an id `sbatch` has just returned can't belong to a job the controller still holds, so the old mapping is closed as `unknown` (`state_reason` `slurm_job_id_reused`, its successor in `metadata`).
- **Read surface (1.5, 1.6), done:** `GET /api/v1/hpc/clusters`, `/api/v1/hpc/jobs` and `/jobs/{id}`, plus MCP `list_hpc_clusters`, `list_hpc_jobs` and `get_hpc_job`, all reading the reconciler's copy with a stale flag. `/api/slurm/status/{id}` no longer polls Slurm.
- **Output cache (part of 1.7), done:** migration 154 adds `slurm_job_outputs`. `GET /api/v1/hpc/jobs/{id}/output` and MCP `get_hpc_job_output` read only that table; a read that finds the copy older than the cluster's poll interval files one request, and the reconciler fetches requested tails on its pass (at most 10 per pass), plus one final copy after the job settles. Many readers cost one `tail` per job and stream per interval. Before this, nothing in the product read job output at all; only the tests and this kit called the reader.
- **Registry-built runner (1.2), done:** migration 155 gives `slurm_clusters` `ssh_host`, `ssh_port`, `remote_user`, a pinned `known_hosts_line` and a `credential_ref` (`env:NAME` or `file:/path`). `workers/slurm_transport.py` generates the `-F` config from the row: the pinned key is the only known host (`StrictHostKeyChecking yes`; a different key is `host_key_mismatch`), one ControlMaster per cluster is shared by a pass's commands and by passes within 120 s, an env-held key sits on tmpfs only while in use, and the master's socket name carries a hash of the pin and credential, so a re-pin never reuses a master authenticated under the old key. `check_cluster_connection` stores `scontrol show config` facts (the gate now admits that shape), and the reconcile task captures them again on a pass once they are a week old. Clusters without `ssh_host` keep their profile's transport. Registration and the check are also `POST /api/v1/hpc/clusters` and `POST /api/v1/hpc/clusters/{id}/connection-check`: human platform admins only, audited, registered disabled by default, and an API registration can only name a key as `env:XCELSIOR_SLURM_KEY_*` or a file in the API's key directory. `GET /api/v1/hpc/clusters` shows each cluster's transport with the host key's fingerprint, never the key line.
- **The rest of 1.7, done:** the progress-file contract (`XCELSIOR_PROGRESS_FILE`, a small JSON object rewritten atomically, fetched like output and reported as the job's own, stale after 10 minutes); the success verdict (COMPLETED with ExitCode and DerivedExitCode `0:0`); scheduler progress (elapsed against the time limit). Metrics come from database state at `/metrics/prometheus` (`control_plane/slurm_metrics.py`): reconcile lag, failures by stage and error code, stale, orphaned and awaiting-accounting jobs. Alerts in `native-control-plane-rules.yml`: reconcile lag past three intervals, a job awaiting accounting for 15 minutes, any refused host key, and unreadable metrics; `tests/fixtures/native_slurm_alerts.yml` stages the outage for promtool.
- **Size check before reading output:** where reading means `cat` (Alliance's wrapper allows `cat` and `ls`, not `tail`), a pass asks `ls -l` first (migration 156 keeps the last size), reads only when the file changed, and never past 2 MiB. It is on by default for profiles that read with `cat` (Nibi, Narval) and can be turned on for any profile (`output_size_check`). On xcl-local it runs with `tail` (SIZE-1), since the lab gate has no `cat`; the `cat` cap is tested with a scripted cluster.
- **Registered in staging, 2026-11-08:** the staging image (built from this tree, run as uid 10001 against the staging database, migrated 152 to 156) registered xcl-local through the registry transport and passed the connection check: controller up, all 19 config facts stored. Later the same day the key went into staging's own environment (`XCELSIOR_SLURM_KEY_XCL_LOCAL` in the gitignored `.env.staging` and `.env.staging.secrets`, both mode 0600) and xcl-local was enabled there: a scheduled pass from the staging image, given no key of its own, reached the tower with transport and controller healthy. Whatever runs staging's scheduled tasks polls it every 30 s once the stack is up. The tower authorises that key until 2027-02-06 (`expiry-time`); after that the passes fail as transport errors until the key is re-authorised with the kit's `authorize-adapter-key`.

**Phase 2 progress (2026-11-09)**
- **2.1, the data model, done and on main as `9363ef56`:** decision D7, migration 157. A mapping is one submission; `register_slurm_job` never re-points (a different Slurm job for the same submission raises `mapping_conflict`, the same one is a no-op), and the shared-state contract test now asserts exactly that. The reconciler, output cache and v1 reads are keyed by submission; a retried job shows once per attempt in `GET /api/v1/hpc/jobs`, and a single-job read returns its current submission.
- **2.2 and 2.3, code on main. The 2.2 crash proof has been run; the 2.3 week has not.** The scheduler places a job whose execution spec names `hpc_cluster_id` onto that cluster when `XCELSIOR_SLURM_PLACEMENT` is on. The attempt's target is `slurm:<cluster_id>` and `jobs.host_id` stays empty. The switch defaults off: the job stays queued with reason `slurm_placement_disabled` and is never placed on a host. A host pin together with a cluster id is refused (`slurm_and_host_pin`). `workers/slurm_submitter.py` claims the `slurm_submissions` row, looks the name up in one `squeue` and one bounded `sacct --name` before any `sbatch`, and adopts a job it finds. A timed-out or dropped `sbatch` stays `unknown` until two lookups, at least one poll interval apart, miss it; only then is it tried again, at most three times. Two ids under one name are `lost` (`ambiguous_name`) and neither is adopted or cancelled. A refusal, including a refused host key, is `rejected` and is never retried. An accounting or controller outage does not count as absence. The shadow ledger (migration 158, `workers/slurm_billing.py`) is written in the transaction that settles a mapping, one row per accounting run. The reconciler's shadow write does not charge. `settle_finished_attempt` charges that integer sum and calls `mark_charged`; no running task calls it, and the placement switch does not. Decision D8 is approved: suspended time bills only while the job still holds its GPUs (`suspend_holds_gres`, default true); a TIMEOUT caps ElapsedRaw at the limit and then adds held suspension. An open Slurm submission or an open mapping counts against the team's GPU and concurrency caps, once per attempt. An attempt being replaced is not counted. A terminal mapping releases the hold. The readiness floor is 158, so a process refuses to serve on a database that does not have the ledger yet.
- **2.2 crash proof, run 2026-11-09 on xcl-local.** One hundred CPU injections (`sleep`, `--nodelist=asus`, no GPU request). Each pass ran `sbatch` and then crashed before the mapping insert; the next pass adopted the name. Each of the 100 left one Slurm job and one mapping. Jobs that had a node were on asus. Each job was cancelled after the count. The tower was not rebooted and GPU services were not touched. The scripted test in `tests/test_slurm_submitter.py` is still a separate stand-in, not this run.
- **Not done as of 2026-11-09; met 2026-11-18, two bullets down.** The blueprint's 2.3 exit (one week of shadow mode, including one requeued job and one suspended job, daily drift under 1%) had not elapsed. The staging ledger does now have those two shapes, and they are not the week. Job 293, CPU only on asus, completed with elapsed 62s and suspended 9s, rule `ran_to_end+suspended_gres_held`, billable 71s, not charged. Job 296, CPU only on asus, has a 5s `REQUEUED` run and a 20s `COMPLETED` run, neither charged. Both stay `assigned` / `scheduled` with the attempt `reserved`. The service account can requeue its own job. Slurm refuses its suspend unless the caller is an operator; the tower operator suspended job 293 and resumed it, and the job then finished. The gate allows those one-id verbs and still refuses update, hold, and a list of ids. The poll image contains the adapter functions and does not call them. Earlier CPU attempts 291, 292, 294, and 295 were cancelled; three of them have a requeued run whose second run never started. The hourly drift record is still the one day 2026-11-08 at 100% (sacct 327 GPU-seconds, ledger 0). These CPU jobs add no GPU-seconds. That one day is not the week. A placed job stays `assigned` / `scheduled` with its attempt `reserved` until 2.4. Nothing here is deployed to production. On 2026-11-09 the staging database `xcelsior` was upgraded from 156 to 158. The poll image was rebuilt again so it contains the scontrol verbs. The staging stack is running on this host: Redis listens on 127.0.0.1:6391, two reads of the API on 127.0.0.1:9500 both reported ready at schema 158, and the background process is only the read-only Slurm poll. The test stack still holds Redis 6380 and API port 9501. `xcelsior_test` is still at alembic 149. `XCELSIOR_SLURM_PLACEMENT` is unset. Charging is not enabled on that process.
- **The 100 % drift days were a measurement artefact, fixed 2026-11-10.** The report counted every sacct run named `xcl-…`, and the adapter gives that prefix to the validation kit's suite and scenario jobs as well, which never go through the submitter and can never have a ledger row. 2026-11-08 was 117 kit runs (Slurm ids 5–119, 327 GPU-seconds) and no platform job; the ledger table did not exist on staging until 11-09 anyway. 2026-11-09 was 179 kit runs (ids 120–290) plus the six CPU-only platform runs 291–296, which matched the ledger at 0 GPU-seconds. `report_day` now counts a run only when its name is `xcl-<submission_name>` of a mapping under that Slurm id, lists the rest under `unmatched.unattributed` with their GPU-seconds, and still counts a platform run with no ledger row as drift (`tests/test_slurm_billing.py`).
- **The shadow week started 2026-11-10 (first GPU job 05:22 EST; the exit can be judged from 2026-11-17).** The staging bg-worker places with `tick_slurm_only` (claims only jobs that name `hpc_cluster_id`, so the dev pool's host jobs on the shared database are never claimed), submits with `submit_due`, polls, and records drift hourly. `XCELSIOR_SLURM_PLACEMENT=1` is set on that service alone (66829bb0). `hpc/slurm-local/shadow_week.py tick` queues one GPU job (`nvidia-smi -L; sleep`) through `submit_job` with no owner, so there is no quote, hold or charge. Once a day it also has the tower operator requeue one running job and suspend another for 90 s. Day one found and fixed two defects:
  - The first job was rejected at sbatch. Staging's `XCELSIOR_SLURM_EMAIL` became `--mail-user`, which the gate refuses; the xcl-local profile now turns mail off (3590f0d7).
  - A requeued run was stored with no `ended_at`, so the drift skipped requeues on both sides. Every run but a job's latest now takes its End (79198acd). The one row written before the fix (job 298 run 0) was filled from sacct's own value, 11:35:02.

  Results so far: job 297 ran 240 s. Job 298 has a 75 s REQUEUED run and a 301 s COMPLETED run, each billed on its own record. Job 299 ran 211 s plus 90 s suspended with its GPU held, so it bills 301 s (D8). Job 300 ran 241 s. Nothing was charged. The 2026-11-10 preview (not stored) is 0.0 % drift: sacct 1068 GPU-seconds, ledger 1068, 5 platform runs, none missing or differing. Read the week with `python3 hpc/slurm-local/shadow_week.py drift` (one line per UTC day). The driver needs a schedule: every 4 hours from the user's crontab under `flock`. The auto-mode classifier refused to install it, so until the user adds it, ticks run only when started by hand.
- **2.3 exit met, judged 2026-11-18.** (The driver's crontab line is now stale: in admin mode its ownerless jobs are refused placement and sit queued with reason `slurm_placement_not_allowed`; remove the line.) The week ran 2026-11-10 to 2026-11-17 on the staging bg-worker with the cron driver every four hours, unattended; the cron log has no error. The stored daily reports (`slurm_billing_drift`, `shadow_week.py drift`), one UTC day each:

  | Day | sacct GPU-s | ledger GPU-s | platform runs | requeued | suspended | drift |
  |---|---|---|---|---|---|---|
  | 11-10 | 1549 | 1549 | 7 | 1 | 1 | 0.00 % |
  | 11-11 | 2025 | 2025 | 9 | 1 | 1 | 0.00 % |
  | 11-12 | 2029 | 2029 | 9 | 1 | 1 | 0.00 % |
  | 11-13 | 1777 | 1777 | 8 | 1 | 1 | 0.00 % |
  | 11-14 | 2030 | 2030 | 9 | 1 | 1 | 0.00 % |
  | 11-15 | 2029 | 2029 | 9 | 1 | 1 | 0.00 % |
  | 11-16 | 2027 | 2027 | 9 | 1 | 1 | 0.00 % |
  | 11-17 | 2026 | 2026 | 9 | 1 | 1 | 0.00 % |

  Eight days, 69 platform runs, no run missing from either side and none differing; every day has a requeued job (two records, each billed on its own) and a suspended job (`ran_to_end+suspended_gres_held`, D8). Nothing was charged: 0 of 86 ledger rows carry `charged`, and no usage meter names a `slurm:` host. 73 submissions, one rejected (the day-one `--mail-user`). Four pre-week CPU rows from 2026-11-09 (jobs 292, 294, 295, 296, first `REQUEUED` runs) still have no `ended_at`; they predate 79198acd, fall outside the week, and are left as they are. The exit the blueprint set for 2.3 is therefore met; what 2.4 and 3.4 still need on staging is listed under each.
- **2.4: the lifecycle and the charging gate are built (2026-11-14); charging is not on anywhere.**
  - **A Slurm job now reads running.** Before this a placed job read `assigned`/`scheduled` until settlement, however long Slurm ran it. `workers/slurm_lifecycle.py` (the `slurm_lifecycle` task, every 30 s, `api` identity) moves an attempt to `running` when its mapping is observed running, and closes it when the mapping settles (completed → succeeded, failed, cancelled, preempted, and a mapping lost to id reuse → lost), with the same `job.v1.attempt_status_changed` event a host attempt appends. Closing runs in every mode, `off` included, so turning placement off never strands a running job.
  - **`XCELSIOR_SLURM_PLACEMENT` is a rollout mode** (plan P2.9): `off`, `shadow` (place, never charge), `admin` (only a platform admin's jobs), `allowlist` (those and `XCELSIOR_SLURM_TENANTS`), `all`. Only the last three charge. The old truthy values (`1`, `true`, `yes`, `on`) read as `shadow`, so staging's current setting can't start charging by itself; an unrecognised value is `off`. A job the mode doesn't admit stays queued with reason `slurm_placement_not_allowed`.
  - **Whether a placement may ever be charged is fixed when it is placed** (migration 163, `slurm_submissions.charge`; readiness floor 163). A shadow placement is closed and never charged, whatever the switch says later, so turning charging on doesn't bill the shadow week's jobs. A chargeable placement that finishes while charging is off is closed at once and charged on the first pass after charging is back on. `settle_finished_attempt` now also closes a job that reads `running`.
  - **2.4 exit met on staging, 2026-11-19 (judged after the 2.3 week).** The staging image was rebuilt from a clean checkout of `origin/main` (worktree `xcelsior-shadow-week`), the staging database upgraded 161 → 165, and `XCELSIOR_SLURM_PLACEMENT=admin` set on the worker and the api (e5c741be, which also adds the lifecycle step to the worker's loop). xcl-local got a rate card (`gpu_hour_micros` 350000, `cpu_hour_micros` 20000, `RTX 3060`). The lifecycle's first pass closed the shadow week's 80 open attempts as succeeded and charged none (their placements carry `charge = false`). Then two admin-owned jobs (the seeded demo admin, wallet 125.000000):
    - `hpc-3a9c416e5b4631020eb2c654`, submitted through `POST /api/v1/hpc/jobs` from a browser session: Slurm 375, ran 151 s, one ledger row `ran_to_end`, 151 GPU-seconds, `shadow_cost_micros` 14681 (151 × 350000 / 3600), `charged` with meter `TX-1795146377-ac4f53c4b0cd`; wallet entry `charge / Slurm compute` −14681, balance 124.985319.
    - `hpc-93f4188297a7c60856f5ca5c`, the 3.4 agent job below, cancelled after 121 s: ledger 121 s, 11764 micros, wallet −11764, balance 124.973555.

    Both wallet debits equal their ledger rows to the micro, and the meter's seconds are the ledger's, not the attempt's wall clock. Production stays `off`; nothing is deployed there.

**Phase 3 progress (2026-11-15)**
- **3.4, the write surface, is built; its staging exit has not run.** `POST /api/v1/hpc/jobs` queues a Slurm job (202 with `Location`) and `DELETE /api/v1/hpc/jobs/{id}` cancels one. MCP `submit_hpc_job` and `cancel_hpc_job` call them (operator profile; `instances:write` and `control_plane:read`; cancel previews without `confirm:true`).
  - **Refusals, in this order:** a research-only cluster, or an Alliance profile name such as `nibi` whether registered or not → 403 `research_only_cluster`, before anything is looked up or written; an unknown cluster → 404; placement `off` → 503; a disabled cluster → 409; an agent (connector token, client credentials, agent key) on a cluster without `agent_access` → 403 `agent_access_denied`; a customer on a cluster not offered on the marketplace → 403; an owner the mode doesn't admit → 403 (shadow admits platform admins only, allowlist adds `XCELSIOR_SLURM_TENANTS`); a charging mode with an empty wallet → 402.
  - **Idempotency:** the key (body or `Idempotency-Key` header; required on MCP) fixes the job id, `hpc-` plus a hash of owner and key. A retry returns the same job; the same key with a different job is 409 `idempotency_conflict`.
  - **Money:** a Slurm job takes no host quote and no wallet hold. It is charged from accounting after it finishes, by the 2.4 lifecycle, only in a charging mode.
  - **Cancel:** a job not yet placed is terminated at once. A placed one is marked `stopped`/`cancel` and its open mapping `cancelled`, which the reconciler sends to Slurm on its next pass. A finished one answers `already_finished`.
  - `GET /api/v1/hpc/jobs/{id}` also shows a job before it reaches Slurm (`in_slurm: false`, with the submission state), so an agent can poll from the moment it submits.
  - **Tests:** 13 new in `tests/test_hpc_v1.py` (38 there); MCP 338 unit tests; the Slurm, contract, schema-floor and ledger suites (606) pass; pyright gate 0.
  - **3.4 exit met on staging, 2026-11-19.** An agent (a confidential OAuth client of the demo admin, client-credentials token with `instances:read instances:write control_plane:read`, so `_is_interactive_human` is false) drove the stdio MCP server (`XCELSIOR_MCP_TOOL_PROFILE=operator`, `XCELSIOR_API_URL` at the staging api) with nothing but tool calls: `submit_hpc_job` on `nibi` → the 403 problem `research_only_cluster` ("nibi is a research-only allocation: no tenant or agent jobs"); `submit_hpc_job` on xcl-local (which was opened to agents, `agent_access = true`) → `hpc-93f4188297a7c60856f5ca5c`, Slurm 376; `get_hpc_job` polled it pending then running; `get_hpc_job_output` filed a refresh and on the next pass returned `GPU 0: NVIDIA GeForce RTX 3060 (UUID: GPU-20f5…)`; `cancel_hpc_job` without `confirm` previewed and changed nothing, with `confirm: true` set `desired_state = cancelled`, the reconciler's next pass sent `scancel`, and the job settled `cancelled` with verdict `cancelled` three passes later. **One defect found and fixed on the way (f4a96f6f):** the stdio entry passed `undefined` where `createMcpServer` takes the profile, so an operator-profile stdio client got the customer surface and no HPC tools; the HTTP entry had always passed it. A source-level test now holds both entries to it. MCP unit tests 342, pyright unchanged. Nothing is deployed to production.
- **Not started:** 3.1 (structured-JSON gate), 3.2 (tenancy), 3.3 (artifacts and rsync), 3.5 (onboarding pack), 3.6 (rollout).

**Changes to P2 before it is built**
- **P2.3 command set.** `squeue -j a,b,c` with more than one id makes squeue load the whole job table and filter client-side (Slurm 25.11 source). Poll with one `squeue --me -h -t all -o …` per cluster per tick; without `-t all`, squeue hides jobs that just finished. Run `sacct` only for jobs that left squeue, plus a periodic sweep, always with `-S` (without it sacct searches from epoch 0 and, after job ids wrap, can return another job's record). Since 2026-11-18 (57a0a5cb), that holds for every sacct the adapter sends. The two single-job reads, the accounting lookup a cancel makes and the status fallback, take the submission's age, or 30 days without one. The gate admits no unbounded shape. It was reinstalled on the tower that day with the kit's `gate` step (manifest entry unchanged, so `90-rollback.sh` still removes it). The previous file is in `~/xcl-slurm-kit/gate-backups/`. Checked through the real gate: the bounded shapes return job 358's record, the old ones are refused, and the batched shape is unchanged. An image built before that commit, staging's included, is refused on the two old shapes until rebuilt. There, a cancel of a job that already ended reads `not_found` instead of `already_terminal`, and nothing else changes. Intervals: 30 s owned, 60 s partners, 120 s Alliance (Alliance publishes no number, only "not every few seconds").
- **P2.3 state map.** PREEMPTED and NODE_FAIL are not terminal when Slurm requeues: the same id returns to PENDING. SPECIAL_EXIT and REQUEUE_HOLD are holds awaiting release, not failures; SUSPENDED keeps its memory and GPUs, so it is not "queued". These need the P2.1 migration (D2's `preempted`, plus `held` and `suspended`).
- **P2.2 idempotency tag.** `--comment` reaches sacct only where the site sets `AccountingStoreFlags=job_comment` (xcl-local does now; Alliance is unknown). Look up by `--job-name=xcl-<attempt>` first, via squeue then a bounded sacct, before any resubmit.
- **P2.3 leadership.** Run one reconciler per cluster under a lease with fencing, so blue and green deploys never both reconcile. Remove the live-polling `/api/slurm/status/{id}` route, or "only the reconciler polls" isn't true. Serve output reads from a cache: on Alliance every read is a full `cat`.
- **P2.4 billing.** `sacct -j ID -X` without `-D` shows only the latest record, so a requeued job's earlier runs are never billed. Build per-segment records from `sacct -D -X -S …`. Cap a TIMEOUT job's tenant charge at its requested limit (the lab billed 78 s on a 60 s limit, from enforcement lag). Cross-check `Suspended`. Treat "not in accounting yet" as non-final.
- **D1.** Per-tenant Unix groups give no separation when every tenant runs as one UID (signals, `/proc/<pid>/environ`, `scontrol write batch_script`). On partner clusters, use per-tenant Slurm sub-accounts under an `xcelsior` parent; on owned clusters, per-tenant UIDs with `PrivateData=jobs`. Keep secrets out of batch scripts.
- **D4.** The image allowlist is enforced only in client code, and Apptainer's own image controls don't work where unprivileged user namespaces are on. The gate must build the script from a structured request: digest-pinned, pre-staged SIFs, `--containall --cleanenv`, no `docker://` pull at run time (compute nodes on Narval, Rorqual and Trillium have no internet).
- **D5.** Creating a reservation needs Operator, which also lets the holder modify every user's jobs. Partners should create one standing reservation or partition that Xcelsior sub-allocates. No GPU cloud surveyed sells reservation slices of a shared cluster; build P4 only after a partner commits.
- **P3 (Alliance).** The Terms of Service (TOS-01, 3.1) limit use to academic research under a PI and forbid account sharing, so no Alliance allocation can ever be marketplace capacity. Whether integration testing of this adapter counts as research is for the PI and research office; otherwise use paid non-academic access. Mitacs funds an intern, not compute. Nibi details to model: about half the GPU nodes are MIG (one instance per job); a GPU model has been mandatory since 2026-04-06; `--account` is optional with one allocation and may be `def-`, `rrg-` or `rpp-`; `sinfo` and `sacct` were added to the robot wrapper only on 2026-10-15, so check them on first connection and keep a squeue-only fallback.
- **Slurm version.** 25.11.8 (2026-09-02) fixed eight CVEs, including an Operator-to-Administrator escalation; Ubuntu 26.04 still ships 25.11.2. Partners must run a fixed release, checked at registration. xcl-local now runs SchedMD's own 25.11.8 packages (`slurm-local/scripts/05-build-slurm-debs.sh`, V-13), rebuilt and re-validated 2026-11-08 (26/26), so Phase 0 is complete; rollback R-1 to R-5 has run on both machines twice.

---

## 6. Definition of production-ready

The adapter is production-ready when all of these hold:

1. No profile, key or host is read from code in production; the registry and secret store hold them, and host keys are pinned.
2. Submits are idempotent across crashes, and rejected requests never retry.
3. Reconcile is batched, durable and alerting, and never infers completion from silence.
4. Billing for Slurm jobs reproduces slurmdbd to the second, with a daily drift report.
5. Tenant-facing API, MCP and UI share one schema; the dashboard works.
6. A security review and a fuzzer pass on script generation and the gate are closed.
7. The suite passes on the local cluster and, if P3 happens, on an academic cluster.

---

## Appendix A: defects found in adapter v2.2 and their status

| # | Defect | Status | Proof |
|---|---|---|---|
| 1 | CPU jobs impossible: `partition_cpu` unused, `--gres` always emitted | fixed | CPU-1, unit tests |
| 2 | No payload command | fixed | GPU-1 |
| 3 | No node targeting | fixed | CPU-1 |
| 4 | No output retrieval | fixed | GPU-1, FAIL-6 |
| 5 | No start/end timestamps for billing | fixed | METER-1..3 |
| 6 | `CANCELLED by <uid>` from sacct mapped to `failed` | fixed | LIFE-5, unit test |
| 7 | PENDING written as `queued` into `observed_state` → CheckViolation aborts reconcile | fixed | regression test fails on old code; SYNC-1 |
| 8 | Unknown states guessed (`running` from squeue, `failed` from sacct) | fixed → `unknown` | unit test |
| 9 | Shell injection via name, tier, extra env, image | fixed | FAIL-6, bash-execution unit test |
| 10 | `#SBATCH` directive injection via newlines in fields | fixed (validation) | unit tests |
| 11 | Output dir created inside the script, after Slurm opened the file | fixed | every rehearsal job |
| 12 | Temp sbatch scripts leaked on the submit host | fixed (stdin) | unit test |
| 13 | Unknown profile silently became `generic` | fixed → `unknown_profile` | unit test |
| 14 | `generic` requested `gpu:gpu:N` | fixed → untyped | unit test |
| 15 | `nibi` described 4 × A100; Nibi is 8 × H100 | corrected and verified against the official docs; partitions omitted, `--gpus-per-node`, account required | P3.1, unit tests |
| 16 | `--qos` always emitted for priority ≥ 10 | off by default, opt-in per profile | D6, unit test |
| 17 | Fixed memory formula (12 GB for one GPU) | profile-scaled | unit test |
| 18 | Walltime never checked against the profile maximum | fixed (client and Slurm side) | FAIL-4 |
| 19 | Every mapping filed under cluster `unknown` → cross-cluster id collisions | fixed in route and CLI | unit test |
| 20 | Module imported the DB stack at load; unusable on a submit host | fixed (lazy) | unit test |
| 21 | Plain `scancel` reports success for unknown ids | fixed (`-v` + accounting) | FAIL-9, LIFE-3 |
| 22 | No machine-readable errors | added `error_code` | FAIL-* |
| 23 | No remote transport; adapter assumed it ran on the login node | SSH runner + gate | every rehearsal case |
| 24 | Docker multi-GPU flag never expanded (single quotes); Docker escapes cgroups | flag fixed (`SLURM_JOB_GPUS`); escape documented | P2.7 |
| 25 | One failing row stopped the reconcile pass | per-row isolation | DB tests |

## Appendix B: sources for the Alliance facts above

All read on 2026-11-07. docs.alliancecan.ca serves these pages to a plain HTTP client; only some automated fetchers are challenged.

- Nibi: https://docs.alliancecan.ca/wiki/Nibi (hardware, interconnect, GPU instance names, robot node, scratch policy)
- Narval: https://docs.alliancecan.ca/wiki/Narval
- Graham, retired: https://docs.alliancecan.ca/wiki/Graham
- GPU requests: https://docs.alliancecan.ca/wiki/Using_GPUs_with_Slurm
- Partitions, 7-day limit, 1000-job cap: https://docs.alliancecan.ca/wiki/Job_scheduling_policies
- Accounts and polling guidance: https://docs.alliancecan.ca/wiki/Running_jobs
- Per-GPU bundles: https://docs.alliancecan.ca/wiki/Allocations_and_compute_scheduling
- Modules: https://docs.alliancecan.ca/wiki/Available_software
- Automation nodes, key rules, the AI-agent statement: https://docs.alliancecan.ca/wiki/Automation_in_the_context_of_multifactor_authentication
- The wrapper source: https://github.com/ComputeCanada/software-stack-custom/tree/main/bin/computecanada/allowed_commands
