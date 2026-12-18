# Job reconciliation operation

Migration `122` enqueues a job in the same transaction as insertion or a change
to status, desired state, phase, host, active attempt, generation, or lifecycle
intent. Deletion removes that job's queue entry. Queue writes use the caller's
database role; all roles with control-table write access already have these
rights. The trigger is not a security-definer function.

Worker observations enqueue the host and jobs whose current attempts belong
to that host. An empty snapshot still enqueues those jobs. Workload-supplied
job identifiers cannot enqueue unrelated jobs. Duplicate snapshots add no work.
The maintenance task `job_reconciliation_recovery` runs every 60 seconds and
adds at most 1,000 missing active-job requests per pass. Active jobs retain a
periodic queue entry after reconciliation; existing requests are never postponed
by recovery. Terminal jobs with an active attempt remain eligible.

The scheduler processes the queue under resource advisory locks and per-entry
savepoints. A locked job is retried instead of waiting while holding its queue
row. Failure preserves the request, records its error, and backs off. A finding
is evidence of a discrepancy; it does not by itself authorize billing or prove
container termination.

Migration `123` adds requests for changes to current attempt-bound commands and
leases in the mutation's own transaction. ACK/NACK, retry/dead-letter, release,
fencing, shortened deadlines and removal of authority wake the owning job.
The join verifies job, current attempt, host and fence. Historical attempts and
unbound admin commands do not route requests. Healthy lease extensions and
duplicate ACK/release calls do not add work. Wall-clock expiry without a write
remains covered by periodic controllers; this is not a new timer per lease.

Coalescing preserves any existing claim and never postpones a request. Runtime
writers lock commands/leases before the request trigger touches the queue;
the reconciler already owns its queue row, so its stop/lease-expiry repairs use
`NOWAIT` runtime locks. Contention rolls the entry's savepoint back and records a
retry. After the queue transaction commits, a waiting writer commits its change
and makes the request immediately due again. No repair bypasses fencing or
retries an exhausted command automatically.

## Expired-lease repair

`XCELSIOR_RECONCILE_ACTION_JOB_LEASE_AUTHORITY_MISSING=report_only` is the default.
After reviewing findings, `enforce` delegates to `expire_stale_leases` for only
that job's current matching attempt/host/fence. An unclaimed offer must be past
its deadline; an active lease must be past its expiry plus the existing
30-second grace. The controller refuses missing, released, rebound or otherwise
unproven authority. It never manufactures a replacement lease or shortens grace.

Settlement, allocation release, pending-command cancellation, the expiry outbox
event and finding evidence share one transaction. Runtime locks use `NOWAIT`;
contention retries through the queue's savepoint. Stop/cancel/terminal intent
survives, and restart intent is consumed once. The controller then re-reads the
job before resolving findings. A running attempt becomes `lost`, which does not
prove that the physical container stopped. Duplicate repairs add no event or
new attempt. Set the flag back to `report_only` and restart to disable this
remedy; committed expiry is not undone. Startup/deploy checks reject invalid
values, and Compose passes the flag to API, maintenance and scheduler services.

Gates: `tests/test_job_reconcile_lease_repair.py` plus the existing lease,
queue, lifecycle and runtime-event suites. No production enforcement is enabled
by this change; active-meter repair uses the separate billing authority below.

## Stop-command repair

`XCELSIOR_RECONCILE_ACTION_JOB_STOP_COMMAND_MISSING=report_only` is the default.
The setting reaches both the scheduler and the API/background-worker container
environments. Startup validation and deployment preflight reject misspellings;
the runtime action resolver also defaults unknown values to report-only.

After reviewing production findings, an operator can set this one action to
`enforce`. A missing stop command is then created through the lifecycle service
only when desired state is stopped and job, attempt, host, lease and fence agree.
The command and finding's action evidence commit together. Stop preserves the
container; cancel, terminate and restart retain their recorded removal intent.
The controller does not change a terminal projection back to running/stopping.
Enabling the flag also repairs a finding first recorded in report-only mode.

The original `intent:attempt_id` idempotency key is reused. A pre-existing
expired or exhausted command is recorded as `fenced_stop_refused`, with reason
`command_requires_operator_retry`; this controller cannot grant it a new retry
budget. Inspect worker delivery, command result and current authority before
using the existing operator command retry workflow. An acknowledged command
does not prove the workload stopped: authority stays live until the fenced
attempt/lease services settle it.

When a lease expires, the attempt is recorded as failed/lost and its authority
is cleared. Stop, cancel, termination and already terminal job states survive;
only work still desired running or explicitly restarting returns to the queue.
Restart intent is consumed and job payload status is updated with the projection.
Lease expiry remains authority loss, not proof that a remote container stopped.

To disable repair, restore the setting to `report_only` and restart the
scheduler. Already committed commands remain delivery obligations. Findings,
periodic checks and recovery continue. Downgrading `122` removes the trigger
and function but retains requests and findings; deploy the prior application
first because the application requires its declared schema floor. Downgrading
`123` removes only the runtime triggers/functions, retaining requests and the
job-change trigger from `122`; deploy the preceding application first.

## Containers that outlived their attempt

`XCELSIOR_RECONCILE_ACTION_TERMINAL_ATTEMPT_CONTAINER=report_only` is the default.
The setting reaches the scheduler and the API (manual enforcement); startup
validation and the deploy preflight reject misspellings, as they now do for
`XCELSIOR_RECONCILE_ACTION_STALE_FENCE_CONTAINER`.

The stale-fence check compares a live container with its job's current
authority on the same host. A job with no authority on that host (finished,
failed, or moved elsewhere) had nothing to compare with, so a container that
outlived its attempt was never reported. That happens when the worker misses
its fence-loss kill, restarts without its journal, or the host crashes and
Docker's restart policy starts the container again. On 2026-11-26 the ASUS
host had three such containers from two jobs that failed on 11-13 and 11-14,
two of them attempts of one job, all with the GPU attached and SSH ports open.

`terminal_attempt_container` (error, one finding per attempt) is opened when
a container is live in an observation received at least 10 minutes after its
own attempt on that host ended (`ended_at`; an attempt without one is never
flagged). With enforcement on, the durable `stop_container` command is
enqueued once. A finding first recorded in report-only mode is acted on when
the flag is turned on. When the owner stopped the job, the container is
stopped and kept (`remove: false`). Settlement clears `lifecycle_intent`, so
the stop is read from what it leaves behind: the job is `stopped` and the
container's attempt is its latest, `cancelled`. An earlier attempt of a
stopped job (lost, fenced) is removed, and so is the stopped attempt's once a
start has created a fresh one. Agents before 2.4.2 always
remove, so that stop is not sent to them: the finding stays `report_only`
with `agent_cannot_keep_container` until the agent is upgraded. Every other
case stops and removes.

A kept container must stay stopped. Job containers run with `--restart
on-failure:3`, and `docker stop` or `docker kill` leaves exit code 137, so
Docker starts such a container again the next time its daemon starts, a host
reboot included. From agent 2.4.3, every container the worker keeps after a
stop gets restart policy `no`: an owner's stop, `stop_container` with
`remove: false`, and the worker's own fence-loss kill, which kills the
container without removing it.

An administrator can enforce one finding by hand
(`POST /api/admin/reconciler/findings/{id}/enforce`) while the flag is
report-only. It decides keep-or-remove from the job at that moment, not from
the finding, and refuses a stop that must keep the container on an older
agent.

## Active-meter repair and settlement

The `billing_meter_reconcile` maintenance task runs every 300 seconds under its
existing API database identity. Scheduler/reconciler roles gain no meter-write
privileges. All billing actions remain independently report-only by default:

| Setting | Opt-in action |
| --- | --- |
| `XCELSIOR_RECONCILE_ACTION_BILLING_ACTIVE_METER_MISSING` | Open a missing active attempt meter |
| `XCELSIOR_RECONCILE_ACTION_BILLING_MISSING_METER` | Reconstruct missing terminal usage |
| `XCELSIOR_RECONCILE_ACTION_BILLING_ORPHANED_METER` | Settle an open meter after terminal authority exists |

Compose passes these settings to API and maintenance; startup/deploy preflight
rejects values other than `report_only` or `enforce`. The job controller continues
to report `job_active_meter_missing`; billing owns `billing_active_meter_missing`
findings and their repair evidence. On its next pass the job controller resolves
its finding when the active meter exists.

Active repair locks and revalidates current job/attempt/host/fence, running
intent/status, server-recorded start, and an active unexpired matching lease.
It requires exactly one matching running workload in the latest observation,
received within 180 seconds by the API. Locks also serialize host observation
receipt and price changes. `NOWAIT` contention records `authority_locked` and
leaves repair for a later sweep. Rebound/stopped attempts, stale or conflicting
observations, missing owner, and missing/nonfinite/negative prices are refused.
Repair follows the explicit host-rate model and requires an explicit positive
GPU count; it never fetches a replacement quote. This is not historical quote
reconstruction.

A repaired meter captures its owner, start, and rate with `completed_at=NULL`
and zero duration/cost. It causes no wallet debit, invoice line or provider
payout. One meter per attempt remains enforced by the existing unique index.
Repair and action evidence commit or roll back together. A pre-existing closed
meter on a running attempt is reported and never reopened.

`BillingEngine.meter_job` and orphan repair settle the same row from the bound
terminal attempt's database end time and captured rate, including a zero rate.
Missing, reversed or future end times and conflicting host/job ownership refuse
settlement. No current-time or current-price fallback fills missing evidence.
Concurrent/repeated completion returns the same settled meter. Missing-terminal
repair now uses the caller's transaction and preserves the locked pricing
fields instead of dropping them. Provider settlement refuses any open meter.
This repair does not debit wallets or prove physical container termination.

Before enabling active repair, review findings and prove the completion or
orphan-settlement path in the target environment. Orphan enforcement is separate;
active repair alone cannot settle a terminal event that no completion writer
processed. To disable a remedy, restore its flag to `report_only` and restart
API/maintenance. Existing open meters remain obligations and must still settle;
do not delete them or roll back to an application that treats every existing
meter as completed. Rollout, false-positive measurement and real worker-to-billing
acceptance remain outstanding.

Gates: `tests/test_active_meter_repair.py`, `tests/test_billing_controller.py`,
`tests/test_attempt_scoped_usage_meters.py`, `tests/test_provider_settlement.py`,
`tests/test_invoice_reads_match_billed_usage.py`, and startup/role gates.
No job controller action creates a meter, assumes an exit code, or restarts a
job without established execution authority.

## Wallet balance against its ledger

A wallet's three credit columns (`paid_credit_micros`, `platform_credit_micros`,
`unfunded_credit_micros`) each equal the sum of the wallet's `ledger_postings` on
the matching customer account, to the micro, and `balance_micros` is generated
from them. `billing/double_entry.py` writes the postings and the columns in the
same transaction, so a disagreement means money moved with no record of why.

The `wallet_balance_reconcile` maintenance task checks this every 3600 seconds
under the reconciler identity, which reads billing tables and writes only
`reconciliation_findings`. It is report-only and has no enforce mode: it never
changes a balance or a ledger row, because only a person can tell which side is
wrong. Each disagreeing customer gets one open `wallet_kinds_not_ledger_postings`
finding (severity `error`) with the three columns as the wallet holds them and as
the postings sum them. Postings for a customer with no wallet are reported the
same way. A finding
resolves on the first sweep where the two agree again.

`XCELSIOR_WALLET_RECONCILE_LIMIT` (default 500) caps how many disagreeing
customers one sweep records. A capped sweep logs that it was truncated. Open
findings are rechecked by customer, so a finding never resolves just because
the cap left it out of a sweep.

Gate: `tests/test_a_wallet_balance_is_its_ledger_sum.py`.

## Host balances against the platform ledger

Since migration 220 a host's money is a double-entry ledger too:
`platform_ledger_transactions` and `platform_ledger_postings`, written only by
`billing/platform_ledger.py`, with `provider_balances` holding each host's
available, held and withdrawing balances, changed in the same transaction as
the postings that move them. The database refuses a transaction whose lines do
not sum to zero or whose host lines are not its amount, and any `UPDATE`,
`DELETE` or `TRUNCATE` of either ledger table.

The `provider_balance_reconcile` maintenance task checks two things every 3600
seconds under the reconciler identity, report-only like the wallet sweep:

* `provider_balances_not_ledger_postings`: a host's cached balances are not the
  sum of its postings to each host account (a balance set by hand).
* `provider_ledger_not_payout_rows`: a host's ledger balances are not what its
  payout rows say: its queued balance rows and deductions no withdrawal took,
  its rows held for review, and its open withdrawals (a row changed without a
  posting, or a posting with no row change).

Each disagreeing host gets one open finding of that type (severity `error`)
with the three balances on each side. While the second disagrees,
`provider_payouts.request_withdrawal` refuses the host's withdrawals with
`balance_not_reconciled` (409). A finding resolves on the first sweep where the
two agree again; nothing is repaired, because only a person can tell which side
is wrong. `XCELSIOR_PROVIDER_BALANCE_RECONCILE_LIMIT` (default 500) caps how many
hosts one sweep records, as the wallet sweep's limit does.

The `card_fee_sweep` task (hourly, billing identity) posts what Stripe kept of
each card top-up the customer ledger credited as a deposit, read from the
charge's balance transaction: `card_fees` against `payments_clearing`, keyed by
the payment intent so a fee posts once. A fee Stripe has not settled is asked
for again for 35 days; one in another currency is logged and left for a person.

Gates: `tests/test_host_money_is_kept_in_the_platform_ledger.py` and
`tests/test_migration_220_carries_host_money_into_the_ledger.py`.

## Acceptance and remaining work

The PostgreSQL gates are `tests/test_job_reconcile_queue.py`,
`tests/test_job_reconcile_requests.py`, and
`tests/test_job_reconcile_observations.py`. Migration gates exercise empty
bootstrap and `122`/`123` up/down/up over representative lifecycle and billing rows.
`tests/test_reconcile_runtime_events.py` proves atomic wakeups, rollback,
coalescing, renewal/replay suppression and concurrent writer/repair contention.
The populated input is a reproducible production-shaped fixture, not a copy
of production data.

This increment deployed on 2026-10-17 with repair actions kept report-only;
migration 123 and service handoffs passed. Later verification confirmed the
same policy under the newer schema-125 release. See the
[production rollout record](review/2026-10-17-control-plane-production-rollout.md).
Measure the finding rate under active workloads and investigate false positives
before enabling a remedy. B2.9
still needs the remaining lifecycle/billing remedies and deployed
recovery/failure drills. General
job submission consolidation and retirement of legacy writers remain separate
programme gates.

## Isolated worker-to-invoice acceptance

Run the explicit hardware gate on a workstation with local Docker, the NVIDIA
container runtime, a GPU with at least 1 GiB free, and a cached PyTorch CUDA image:

```sh
python api/scripts/run_security_gates.py --worker-billing-acceptance \
  --gpu-device 0 \
  --cuda-image pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime \
  --output /tmp/xcelsior-worker-billing-acceptance
```

This creates a disposable local PostgreSQL cluster and a loopback HTTP API,
with synthetic jobs and a newly issued host token. It refuses remote/existing
database targets and Docker contexts. The cached image is resolved to its exact
image ID and runs with no network, host mounts or privileges, bounded memory/CPU,
and a 90-second internal deadline. Only the gate's named containers are removed.
Worker tokens/journals live inside the temporary state directory, including when
the same runner executes regular worker tests.

The gate places five attempts through the real scheduler and exercises worker
command claim/ACK, lease claim, CUDA computation, running observation, active
meter repair, exit monitoring, fenced terminal reporting and invoice generation.
Exit 0 must become `succeeded`; exit 7 must become `failed`. Every attempt must release
allocations/leases, settle their original meter exactly once, reject stale
running reports, and match invoice line micro-CAD. Display totals are checked
separately using the currency rounding rule. A queued job, an observation without
matching authority, a zero-cost terminal meter or an incomplete cleanup fails.
Logs, source hashes and `worker_billing.json` remain in the output directory.

Three journeys inject one HTTP 503: before the terminal transaction, after the
transaction commits, and before a worker-process restart. The retry must find
both the on-disk attempt journal and the real exited container intact. A second
worker process adopts the restart case. After a lost committed reply, the API's
409 ends retries without a legacy status fallback. Every journey retains exactly
one settled meter and the matching invoice amount.

Batch and interactive v2 exit monitors retry uncertain terminal reports. They
stop renewal before reporting, preserve stop-command intent and requested
container retention, and recheck the exact attempt label before cleanup. Running
restart adoption rearms exit monitoring; legacy adoption skips v2 labels. Docker
timeouts, daemon errors and malformed inspect output cannot fabricate a failed
workload. Newly journaled interactive attempts retain their exit interpretation
across restart. Gate: `tests/test_worker_terminal_recovery.py`.

This proves the worker protocol/observation/exit path against real CUDA and
PostgreSQL. The harness launches the container after lease claim; public launch,
`run_job` provisioning, deployed service identities, private ingress, wallet debit,
provider payment, serverless callback recovery and deployed failure drills remain
separate gates. Recovery relies on the local journal and labeled container;
external deletion and outages beyond lease authority are not covered by this
proof. Existing journals without the interactive field retain the older batch
interpretation. Production reconciliation policies remain report-only. See the
[original acceptance](review/2026-10-17-worker-billing-acceptance.md) and
[terminal recovery evidence](review/2026-10-20-worker-terminal-recovery.md).

## Execution cutover versus compatibility removal

V2 enrollment and the private gateway's `/agent/v2` prefix do not retire the
compatibility execution protocol. The work alias still invokes the compatibility
handler. Production remained in scoped scheduler `canary` mode on 2026-10-20;
full contraction is Track B B16 and is not complete.

Protocol negotiation now returns `legacy_execution_allowed`. The server disables
new legacy work in `active` mode; the worker requires an explicit boolean `true`
before legacy polling, execution or startup adoption. An old server that omits
the field cannot authorize compatibility work for the new worker. Deploy the API
contract before upgrading mixed-mode workers. Unconfirmed negotiation waits and
retries without legacy fallback. API rejection/inspection failures never imply
permission to change a container.

The API verifies compatibility candidates against current database status,
host, active attempt and all attempt history. Failed ownership reads preserve
queued hints and return 503. Legacy lease operations lock the placement job row
and refuse any fenced history before writing the legacy lease table. Genuine
legacy renewal/release can drain existing work during cutover; new claims are
disabled in active mode. The remaining administrative command/SSH/lifecycle
compatibility paths are separate B16 removal gates.

Read-only production evidence found twelve stopped jobs without fenced history.
Preserve their container/storage state while deciding migration or retirement;
these jobs were not changed. See the
[cutover boundary record](review/2026-10-20-worker-cutover-boundary.md).

The next inventory checked each assigned Docker host's daemon identity, named
container and full name/label census. No matching containers remained for any
of the twelve stopped rows. The only referenced managed volume was registered
`available` with no attachments or snapshots, while its expected directory,
image and snapshot directory were absent on the configured storage host. These
rows need recovery/metadata disposition rather than a blind container restart;
the audit does not establish irrecoverable loss or authorize retirement.

Legacy `start_container`/`pause_container` queue insertion now checks current
host/container identity and fenced history under the job lock. Old starts are
disabled in active mode, and the worker refuses stale attempt labels or
unconfirmed negotiation. Clean/signal exits of supported legacy interactive
containers retain their writable layer. The shared status funnel supplies host
attribution for legacy host-token calls as well as fenced calls. These behaviors
are checked by a real stopped-container marker test in the isolated acceptance.

The next B16 increment measures authenticated status PATCH and destructive
command-drain calls, including empty polls and fencing refusals. Status counts
include v2 compatibility projections, and command delivery is not an execution
ACK. Retirement policy is exposed per replica and per path; active scheduler
mode does not declare these two handlers retired. Both still need continuous
deployed evidence before removal. See the
[measurement and recovery audit](review/2026-10-20-legacy-observation-gates.md),
which also records the checked offsite volume paths and worker image censuses.
See the [resume-retirement record](review/2026-10-20-legacy-resume-retirement.md).
