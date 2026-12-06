# Xcelsior observability runbook

This runbook is for alerts emitted by
`api/infra/observability/prometheus/alert-rules.yml`. Preserve durable evidence
and fencing authority while diagnosing; an alert is not permission to mutate
ledger or workload state.

## API and worker availability

User impact: API/MCP requests fail, or durable scheduler, reconciler, outbox,
or maintenance work stops progressing.

1. Confirm whether every green/blue target is down in Prometheus `up`, then
   inspect the matching container health and recent Loki logs.
2. For workers, compare `xcelsior_service_expected`,
   `xcelsior_service_heartbeat_fresh_replicas`, and the latest row in
   `service_heartbeats`.
3. Check PostgreSQL reachability before restarting a worker. A shared database
   outage can make every heartbeat stale simultaneously.
4. Restart only the failed replica after capturing logs. Do not start a second
   legacy scheduler or bypass transactional claims to drain the queue.

## Telemetry freshness

User impact: dashboards can show old values or misleading zeros.

1. Check the API scrape target, then
   `xcelsior_control_plane_metrics_available` and
   `xcelsior_control_plane_metrics_last_success_timestamp_seconds`.
2. Inspect API logs for the first failing durable-metrics query and verify that
   migrations are at the expected revision.
3. Check OTel Collector exporter queue failures before restarting Loki or
   Tempo. Persistent queues intentionally replay after recovery.
4. Never treat an absent availability or freshness series as zero work.

## Queue backlog and age

User impact: submitted jobs wait without placement.

1. Compare queue depth and oldest age with scheduler heartbeat freshness.
2. Inspect durable queue reason fields, host observation freshness, admitted
   capacity, and scheduler mode/kill-switch configuration.
3. Repair the failed dependency or capacity condition.
4. Do not hand-assign jobs, clear claims, or requeue strict workloads without
   verifying the current lease and fencing token.

## Billing meter invariants

User impact: work can be unbilled or final cost settlement can remain open.

1. Query the affected terminal attempts and their `usage_meters` by
   `attempt_id`; preserve attempt, meter, wallet, and audit rows.
2. Confirm the `billing_meter_reconcile` scheduled task is fresh and inspect
   its `last_error`.
3. Use only the idempotent billing reconciler for missing meters when its
   enforcement policy is approved. Escalate open terminal meters for manual
   review.
4. An attempt nobody should pay for (an internal proof run on the owner's
   host, a test account's smoke run) is written off, never dismissed: the meter
   sweep reopens a dismissed missing-meter finding as a new one five minutes
   later. The write-off keeps the reason and who decided, the sweep never meters
   the attempt, and `xcelsior_billing_missing_meters` stops counting it:

   ```bash
   docker exec xcelsior-bg-worker-1 python api/scripts/write_off_finding.py \
       <finding_id> --note "why it is never billed" --by <who>
   ```

   or **Write off** on the finding in the admin control-plane page.
5. Never directly edit wallets, meter totals, or completed timestamps.

## Leases, fences, and observations

User impact: capacity remains reserved, a stale worker may still run, or the
control plane makes decisions from old host state.

1. Join the job, attempt, lease, command journal, latest observation, and open
   reconciliation finding by resource ID.
2. Determine the highest committed fencing token and whether storage or host
   isolation is definitive.
3. Let the lease/reconciliation sweeps perform their idempotent action, or use
   an approved fenced operator action.
4. Never reassign strict work before definitive host and storage fencing.

## Hard invariants

User impact: a scheduling or fencing safety rule was broken. Two workloads may
share an exclusive GPU, or work may have started or been written without current
authority.

Each counter is zero-tolerance, so these fire on any increase with no `for:`
wait. Every alert has a critical rule over 5 minutes and a warning rule over 30
minutes, so a single event stays visible after the critical window passes.

| Alert | Counter | What was accepted |
| --- | --- | --- |
| `XcelsiorInvariantExclusiveAllocationCollision` | `xcelsior_scheduler_allocation_constraint_violations_total` | A duplicate active exclusive GPU allocation |
| `XcelsiorInvariantUnvettedWorkerStart` | `xcelsior_worker_unvetted_starts_total` | A start without a valid current attempt, lease and fence |
| `XcelsiorInvariantStaleFenceMutation` | `xcelsior_stale_fence_acceptances_total` | A mutation, route, secret or storage write behind a stale fence |
| `XcelsiorInvariantPrematureStrictReassignment` | `xcelsior_premature_strict_reassignments_total` | A strict workload reassigned before definitive fencing |

1. Find the affected job, attempt and host in the API, scheduler and worker logs
   around the increase.
2. Preserve the job, attempt, lease, command journal and observation rows, as in
   [Leases, fences, and observations](#leases-fences-and-observations), before
   any repair.
3. Treat it as a correctness defect in the writer that accepted the action, not
   as a capacity or load problem. Keep repair policies in `report_only`.
4. Never reset the counter, and never resolve the alert by editing allocation,
   lease or fencing rows by hand.

## Outbox and projectors

User impact: committed state is not reflected in SSE, search, analytics, or
other projection sinks.

1. Separate unpublished `outbox_events`, unprepared fan-out, pending delivery
   receipts, and dead letters by destination/sink.
2. Inspect `attempt_count`, `last_error`, claim expiry, and the sink checkpoint
   before retrying.
3. Repair the sink or dispatcher, then use the bounded idempotent retry path.
4. Never mark an outbox event or receipt delivered without sink evidence, and
   never skip the source outbox to write a downstream projection directly.

## PostgreSQL capacity

User impact: requests and workers slow down or fail as connections or disk
approach exhaustion.

1. Verify `up{job="postgres"}`, connection utilization, deadlock increments,
   database size, and the host filesystem containing PostgreSQL data.
2. Identify connection owners and long transactions before changing pool or
   server limits.
3. Free space by approved retention/backup policy only; preserve audit,
   billing, outbox, and backup evidence.
4. Do not terminate unknown sessions or delete PostgreSQL files directly.

## Backup and restore freshness

User impact: recovery point or recoverability is unproven.

1. Check the node-exporter textfile directory and the four
   `xcelsior_*_last_{success,failure}_timestamp_seconds` series.
2. Inspect the backup/restore timer and service logs. Keep the last known-good
   backup immutable while diagnosing the newest failure.
3. Re-run an isolated restore drill only through the checked-in workflow.
4. Never restore into production, overwrite the source database, or declare a
   backup healthy without a successful restore validation.

## SLO

User impact: placement, convergence, command delivery, MCP launches, queue
explanations, billing consistency or host freshness is outside its target.

These alerts are critical and fire when the condition holds for 5 minutes. The
group is named `xcelsior.slo-burn-rate`, but each rule compares a current value
with a fixed threshold; none computes a multi-window burn rate. Some summaries
name a percentile or a percentage that the expression does not compute, so act
on the expression.

| Alert | Fires when | Start in |
| --- | --- | --- |
| `XcelsiorSloPlacementLatency` | `xcelsior_scheduler_placement_duration_seconds > 2` | [Queue backlog and age](#queue-backlog-and-age) |
| `XcelsiorSloAssignmentToClaimLatency` | `xcelsior_scheduler_claim_latency_seconds > 60` | [Active v2 control plane](#active-v2-control-plane) |
| `XcelsiorSloConvergenceLatency` | `xcelsior_reconciler_convergence_duration_seconds > 60` | [Leases, fences, and observations](#leases-fences-and-observations) |
| `XcelsiorSloCommandAckLatency` | `xcelsior_worker_command_latency_seconds > 15` | [Active v2 control plane](#active-v2-control-plane), step 4 |
| `XcelsiorSloMcpPreviewAvailability` | `sum(xcelsior_mcp_funnel_transitions_total) < 1` | API and MCP logs |
| `XcelsiorSloApprovedLaunchSuccess` | `sum(xcelsior_mcp_launch_outcomes_total) < 1` | API and MCP logs |
| `XcelsiorSloQueueReasonCompleteness` | `xcelsior_queue_reason_completeness < 1` | [Queue backlog and age](#queue-backlog-and-age), step 2 |
| `XcelsiorSloBillingMeterConsistency` | `xcelsior_billing_meter_mismatches_total > 0` | [Billing meter invariants](#billing-meter-invariants) |
| `XcelsiorSloStaleHostRemoval` | `xcelsior_stale_host_observations > 5` | [Leases, fences, and observations](#leases-fences-and-observations) |

The two MCP rules fire when the summed counter is below 1, which means no
preview transition or launch outcome has been recorded at all. They do not
measure the 99.95% and 99.9% ratios their summaries name.

## Active v2 control plane

Production uses `XCELSIOR_SCHEDULER_MODE=active` in the API, scheduler and
maintenance worker. All standard placements use the transactional scheduler.
The API advertises host claim/ACK and fenced runtime-metadata features; signed
workers confirm v2 with legacy execution disabled. Old authenticated worker work,
lease, command-drain and status-PATCH mutations return HTTP 410. The old
process-memory preemption poll and admin enqueue routes also return 410; they
cannot announce a request that v2 workers will never consume. Durable fair-share
preemption remains the separately tracked B16.4 feature.

Open **Xcelsior Control Plane** at
`/d/xcelsior-control-plane/xcelsior-control-plane`:

1. Check API up, durable metrics available and V2 scheduling active. These should
   be 1. `NO DATA` is unknown, not a healthy zero.
2. Check ready hosts and worker observations. `xcelsior_ready_hosts` requires
   admission, availability and a fresh v2 observation; registration alone does
   not prove usable capacity.
3. Compare queue depth/age with active attempts and reserved GPU devices. Zero
   jobs is expected on an idle site. Reserved and preparing attempts count as
   active even before a container starts.
4. Inspect pending, claimed and dead-letter worker commands. Pending counts
   exclude expired commands; claimed work remains visible until ACK/NACK or
   claim expiry. NACKs retry with bounded backoff. Dead letters need inspection;
   do not delete rows simply to clear the graph.
5. Check service heartbeat age/fresh replicas, reconciliation backlog/errors,
   expired leases, billing invariants, event delivery and background failures.
   Keep repair policies in the approved `report_only` posture.

Host-management directives now use the same durable command table and protocol
as attempt commands. Results are journaled before ACK; lost ACKs replay the
recorded result. A journal write failure produces a retryable NACK. `health_probe`
is a GPU-free readiness directive that exercises claim, dispatch and durable ACK
without creating a customer job or touching a container.

Runtime connection details, including the public SSH port, are included in the
fenced attempt-status transaction. Stale authority or invalid metadata cannot
change those fields. Repeating a status may update connection metadata without
replaying the lifecycle. The shared runner does not send a compatibility PATCH
for a fenced attempt.

For a worker update on a serving host, use the actual systemd script path and
verify every signed dependency. `XCELSIOR_WORKER_VERIFY_ON_STARTUP=0` explicitly
defers the startup GPU benchmark during that handoff; restore the unit's normal
configuration afterward. Verify the new source hash, v2-only negotiation,
heartbeat/observation and a durable health-probe ACK. Check existing serving and
VTT process identities before and after.

Native Grafana uses the dedicated `grafana/native/control-plane.yml` provider
and existing datasource UID `prometheus`. Preserve other providers/datasources.
Use Grafana's authenticated dashboard-provisioning reload endpoint and verify
all datasource queries and rendered panels. The executed
cutover and monitoring record (internal:
`~/xcelsior-internal-docs/api/docs/review/2026-10-20-active-control-plane-cutover.md`)
contains the package identity, checks and rollback boundary.

The former retirement dashboard and native alert are removed. The operator
requested the active cutover while no customer jobs were running, without a
long retirement-observation wait. Historical stopped jobs and missing-volume
metadata remain protected; the active cutover does not pretend to restore or
retire their data. Physical schema contraction is a separate migration and
must preserve that historical disposition.

### Retired execution paths

`XcelsiorRetiredExecutionPathUsed` fires when a path marked retired
(`xcelsior_legacy_path_retired == 1`) still receives requests; the `path` label
names it. Identify the old worker or client and inspect stopped legacy jobs
before removing the handler. A blocked (HTTP 410) request still proves the path
has callers, so refusals are not zero traffic. The worker cutover boundary
record is internal:
`~/xcelsior-internal-docs/api/docs/review/2026-10-20-worker-cutover-boundary.md`.

## Security controls

These alerts come from the security collectors. Unavailable evidence is never a
passing check. The full monitoring and response procedure is the internal record
`~/xcelsior-internal-docs/api/docs/review/2026-10-17-security-completion.md`
(section "Monitoring and response").

- `XcelsiorSecurityEvidenceUnavailable`: security state cannot be verified.
  Inspect database query failures and the collector deployment.
- `XcelsiorAbuseJobRunnable` (critical): a job with a durable abuse block is
  runnable again. Preserve the job and its reconciliation history, then find the
  writer that bypassed the block.
- `XcelsiorDatabaseIdentityMismatch`: runtime database sessions are using a
  shared or unexpected role. Compare the dedicated DSNs and current session
  identities with the approved service-role contract. Do not broaden grants to
  silence it.
- `XcelsiorPublicDestinationRefusals`: repeated outbound public URL requests are
  being refused. Review sanitized webhook and connector failures for repeated
  destination-policy violations, without logging callback credentials.
- `XcelsiorHostSecurityControlFailed` (critical): ingress containment or worker
  egress verification is missing. Read the host collector and the current policy
  status. The tower is read-only: do not automatically repair or restart its
  services.
- `XcelsiorHostSecurityCollectorStale`: the host security status file is older
  than five minutes. Verify the collector schedule before trusting the last
  successful value.

## Native alert delivery

Native Prometheus loads `prometheus/native-control-plane-rules.yml` for the
active control plane. Its ten rules use raw metrics and label notifications
with `platform=xcelsior,component=control-plane`; Tower rule groups are retained.
Validate both syntax and `tests/fixtures/native_control_plane_alerts.yml` using
the installed native `promtool` before reload.

### Who is told, and when

Alerts are routed by what a person must do, not by which component fired
(`api/scripts/configure_native_alerts.py`, `prepare_alertmanager`):

| Severity | Where it goes | When |
|---|---|---|
| `critical`: a person must act now | the `xcelsior-page` receiver: Telegram only | once when it fires (after 1 minute of grouping), once when it resolves; no reminders while it keeps firing |
| `critical` with `notify: once`: an event, not a state | the `xcelsior-page-once` receiver: Telegram only | once when it fires; no "resolved", since the alert clears an hour later while what it reported is still open |
| `warning` and anything unlabelled | the `xcelsior-digest` receiver: no integrations | in the daily digest at 13:00 UTC (`api/scripts/alert_digest.py`, `xcelsior-alert-digest.timer`), and only on a day something fired |

Before this, the root route pushed every alert, warnings included, to the
ntfy webhook; the control-plane route sent each alert to ntfy *and* Telegram,
repeated warnings every 12 hours and criticals every 4 hours, and two
six-week-old billing findings kept a "critical" re-sending for weeks
(about 275 phone notifications in the 14 days to 2026-12-06, almost none
actionable). Rules for writing an alert:

* `critical` only if someone must act now; a degraded-but-serving state is a
  `warning`.
* A count of rows that are kept on purpose (dead letters, attempts without a
  meter, outbox dead letters, open findings) is a history: alert when it rises
  (compare it with its own value an hour earlier), never on `> 0`. On
  2026-12-06 one host refusal from 12-03 and two proof runs from July and
  October kept three alerts firing all day, every day, and the standing
  "critical findings" alert hid 11 new `terminal_attempt_container` findings on
  2026-11-27. `tests/test_alert_thresholds_follow_their_sources.py` holds
  every rule on these counts to this.
* A threshold sits outside the system's normal state. The tower's image warmer
  keeps `/` at about 110 GiB free, so `TowerDiskHigh` warns at half the warmer's
  floor (60 GiB), not at 100 GiB, and the test above derives it from the
  worker's defaults. A trend alert (`*FillsWithin24h`) only counts on a disk
  that is already past its high-water mark, so a one-off write is not a fill.
* Every rule needs `for:` so a single bad scrape never alerts,
  `keep_firing_for:` longer than the target's usual scrape gaps so one incident
  stays one alert, and an inhibit rule when a bigger alert explains it.

The `xcelsior-page` and `xcelsior-page-once` receivers are copies of the
control-plane receiver's Telegram settings with their own message (what fired, since when, the instance and the
runbook). The original receivers stay in the file, unreferenced, so rolling
back is restoring the route from the backup the script writes. Neither ntfy
adapter is on any route afterwards: the root receiver `log-only` posted to
`ntfy-relay.py` (127.0.0.1:9099), which copies every alert to Telegram as
"🚨 [WARNING] …", and that was how tower warnings reached the phone. Both stay
installed until the owner retires them.

The digest reads Alertmanager and Prometheus on loopback and needs
`TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in the root-only
`/etc/xcelsior/alert-digest.env` (the Alertmanager page bot's values). It
applies Alertmanager's running inhibit rules to the day's alert history too, so
the "fired and cleared" list leaves out warnings a bigger alert explained: on
the tower outages of 2026-11-25, 12-02 and 12-04 it would have listed
`TowerHostDown`'s exporter-down warnings (GPU, storage, Ollama) every time.

### The alert ledger: triaging what fired

Telegram and the digest say an alert fired; the ledger keeps it until someone
says what it was. `ops_alerts` (migration 177, `control_plane/ops_alerts.py`)
holds one row per episode, from when an alert started firing until it stopped:

* the bg worker's `ops_alert_ledger` task copies every Alertmanager alert in
  every minute, inhibited and silenced ones included;
* the scheduler records its own HOST DOWN / RECOVERED (one episode per outage)
  and JOB FAILED messages.

A row is `untriaged` until someone records `fixed`, `expected`, `noise` (the
rule must change: say which) or `explained`, with a note. The ledger marks an
inhibited alert `explained` by the alert inhibiting it, and a silenced one
`expected`, and changes those back if that stops while the alert is still
firing; it never changes a person's triage. Untriaged rows are the queue:

* the **Alert Ledger** tab of the admin control-plane page;
* `GET /api/admin/ops/alerts?view=untriaged|open|all|<state>` and
  `POST /api/admin/ops/alerts/{alert_id}/triage` (`{"state", "note"}`);
* on the production host:

  ```bash
  docker exec xcelsior-bg-worker-1 python api/scripts/alert_queue.py list
  docker exec xcelsior-bg-worker-1 python api/scripts/alert_queue.py triage <alert_id> \
      --state fixed --note "what it was, what was done" --by <who>
  ```

`xcelsior_ops_alerts_untriaged` counts the queue, and the digest names it on a
day it is sent. Nothing alerts on the queue: it is work for the next person, or
agent, to look, not a reason to wake anyone. When the task cannot read
Alertmanager it ends nothing and fails, which `XcelsiorScheduledTaskFailure`
reports. A `noise` row is a rule to fix: change the rule in this repository and
say so in the note.

### The synthetic monitor

Customer-facing flows are checked from outside every ten minutes by
`.github/workflows/synthetic.yml` (`api/synthetic/README.md`), which alerts
through its own Telegram bot with the same rules. Production watches it back:
`xcelsior-synthetic-heartbeat.timer` writes when its last scheduled run
succeeded, and `XcelsiorSyntheticMonitorSilent` (critical) fires after an hour
without one. `XcelsiorSyntheticHeartbeatStale` (warning) fires when the timer
itself cannot reach GitHub, so that case is never reported as the monitor
stopping.

### The ntfy adapter (unrouted)

The adapter reads only `NTFY_URL` and `NTFY_TOKEN` from the root-owned mode-0600
`/etc/xcelsior/alert-webhook.env`. The native Alertmanager file containing the
bot credential is mode 0600 and owned by its runtime user. Render secrets on the
host; never commit that file or print full integration URLs/tokens. The
[official configuration reference](https://prometheus.io/docs/alerting/latest/configuration/)
documents routing and Telegram/webhook integrations. Validate with the installed
`amtool`; native production uses Alertmanager 0.28.

For a bounded operator-authorized delivery test, post one synthetic alert to
native Alertmanager, verify webhook upstream receipts and Telegram transport
success, then resolve the test and verify it is absent from active alerts.
Version 0.26's notification counters have `integration` labels, without a
`receiver` label. Those counters include historical/shared integrations: use the
dedicated adapter receipts and routing evidence to attribute Xcelsior delivery.
Transport acceptance does not establish that a person read the message.

The exercised route surfaced two pre-existing proof attempts without usage
meters. Keep their evidence and the billing alert visible while their ownership
and price history are reviewed; do not invent a charge to clear a graph.

### Native database freshness collection

The native database timers write bounded `.prom` files under
`/var/lib/node_exporter/textfile_collector`. The production host's Debian
`prometheus-node-exporter` service needs the bundled
`native/prometheus-node-exporter-textfile.conf` drop-in to collect that
directory; it preserves the existing `$ARGS`. Validate the effective unit and
restart only this exporter when installing the drop-in. The directory must be
traversable by the exporter and the metrics files readable. The database dumps
and restore evidence stay under their separate private backup directory.

Verify `node_textfile_scrape_error == 0` and both
`xcelsior_backup_last_success_timestamp_seconds` and
`xcelsior_restore_last_success_timestamp_seconds` through native Prometheus's
`prod-hetzner-host` target. `native-control-plane-rules.yml` includes separate
missing, stale and failed-since-success alerts. A later success supersedes an
older failure timestamp. Validate all native rule fixtures with `promtool`
before reloading Prometheus. The missing and stale alerts for the restore drill
are warnings (digest); a failed backup or drill is critical (Telegram).

## Prod host disk

Native Prometheus warns above 80% for 10 minutes and fires a critical alert
above 90% for 5 minutes. For `/`, the alerts are `XcelsiorProdDiskHigh` and
`XcelsiorProdDiskCritical`. For each mounted export under `/exports/volumes/`,
they are `XcelsiorProdVolumeHigh` and `XcelsiorProdVolumeFull`.
`XcelsiorProdDiskFillsWithin24h` also checks the root filesystem trend.
Alertmanager inhibits the warning while the same filesystem has a critical alert.

On the monitoring host, validate with
`python3 api/scripts/configure_native_alerts.py` from the release checkout.
Apply with `--apply` and check that native Prometheus lists all five rules
with healthy evaluations. Verify that `node_filesystem_size_bytes{job="prod-hetzner-host"}`
includes `/` and the currently mounted exports. Check
`findmnt -T /exports/volumes` on the host to confirm where the sparse backing
files consume space. If the backing directory is moved to its own filesystem,
include that mount in the host capacity alerts.

What keeps `/` in check without anyone cleaning by hand:
- `prod-docker-gc.timer` (Sunday 04:00) runs `/usr/local/sbin/prod-docker-gc` (`api/scripts/prod_docker_gc.sh`). It removes unused images older than 14 days, dangling layers and build cache older than 7 days. It keeps rollback tags (`cutover-*`, `rollout-backup*`, `*preserved-live*`, `before-security-hold*`, `*-blue`), never touches volumes, and skips while a deploy or build runs. Preview with `prod-docker-gc --dry-run`.
- journald is capped at 8 GB, about 17 days at the measured ~450 MB a day, and stops growing while `/` has less than 30 GB free (`api/infra/systemd/journald-90-xcelsior.conf`; the drop-in overrides the 200M still in `/etc/systemd/journald.conf`). Check with `journalctl --disk-usage` and `journalctl -u systemd-journald -n 3`.
- `api/infra/docker/daemon.json` sets bounded defaults for new container logs
  and BuildKit cache. Follow the [Docker maintenance procedure](../../runbooks/prod-hetzner.md#docker-maintenance).

When an alert fires, check `docker system df`, `du -xh / --max-depth=2 | sort -h | tail`,
and `du -h /exports/volumes/*.img`. Compare that last result with
`du -h --apparent-size /exports/volumes/*.img` to see the capacity configured
for each sparse file.

## Slurm reconciler

The reconciler (`workers/slurm_reconciler.py`, the `slurm_reconcile` task in
the background worker) is the only code that talks to a Slurm cluster. Its
metrics come from what it records in `slurm_clusters` and
`slurm_job_mappings` (`control_plane/slurm_metrics.py`), labelled by cluster.

- `XcelsiorSlurmReconcileStale`: no pass has had an answer from the cluster's
  controller for three poll intervals. Look at
  `xcelsior_slurm_failures_total{cluster=...}` for the stage and error code,
  and at `GET /api/v1/hpc/clusters` for the last error. `transport_error` is
  SSH; `squeue_failed` is the controller; the breaker
  (`xcelsior_slurm_breaker_open`) spaces retries out to at most 15 minutes,
  so a recovered cluster may take that long to be polled again.
- `XcelsiorSlurmEndingAwaitingAccounting`: a job left the controller 15
  minutes ago and sacct has no finished record for it. slurmdbd is down or
  backlogged (`accounting:*` failures), or the record was lost. Its mapping
  stays open by design: silence is never a verdict.
- `XcelsiorSlurmHostKeyRefused`: the cluster presented a key that isn't the
  one pinned in `slurm_clusters.known_hosts_line`. Do not re-pin from the
  connection. Get the new key out of band (the cluster's admins, or the
  console), then `register_cluster(..., known_hosts_line=...)` and
  `check_cluster_connection`.
- `XcelsiorSlurmMetricsUnavailable`: the API couldn't read those tables, so
  the other three can't fire. Check database connectivity first.

### Registering a Slurm cluster

1. Put the adapter's private key where the API may name it: an environment
   variable `XCELSIOR_SLURM_KEY_<NAME>` in the API's environment, or a file in
   `XCELSIOR_SLURM_KEY_DIR` (default `/etc/xcelsior/slurm-keys`). The key must
   be one the cluster restricts to its forced-command wrapper.
2. Get the cluster's host key out of band (the site's documentation or admins,
   or a console), never from a first connection.
3. `POST /api/v1/hpc/clusters` as a platform admin with `profile_key`,
   `ssh_host`, `remote_user`, `known_hosts_line` and `credential_ref`. It is
   registered disabled.
4. `POST /api/v1/hpc/clusters/{id}/connection-check`. `ok: true` means the
   controller answered and every config fact was captured; `host_key_mismatch`
   means the pin is wrong or something else answered.
5. Register again with `"enabled": true`. The reconciler polls it from its next
   tick and refreshes its config facts weekly.
