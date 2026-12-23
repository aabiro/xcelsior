import logging
import time
import os
import signal
import sys
import threading
import uuid

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(__file__))

from control_plane.scheduled_tasks import register_task as _register_task, claim_and_run_tasks
from control_plane.db_roles import current_service, roles_required, resolve_service_dsn
from control_plane.task_identities import TASK_SERVICES, DDL_TASKS

log = logging.getLogger("xcelsior.bg_worker")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s [bg-worker] %(message)s",
)

# P3/C3 — scrub PII from bg-worker logs too.
try:
    from log_pii_filter import install as _install_pii_scrub

    _install_pii_scrub()
except Exception:  # pragma: no cover
    pass

_stop = threading.Event()
WORKER_ID = f"bg-worker-{uuid.uuid4().hex[:8]}"


def register_task(task_name, func, default_interval_sec, enabled=True):
    """Keep the legacy deployment compatible; strict cutover is explicit."""
    if not roles_required():
        return _register_task(task_name, func, default_interval_sec, enabled)
    if task_name in DDL_TASKS:
        # A separately credentialed one-shot command maintains these rows.
        return _register_task(task_name, func, default_interval_sec, False, service="reconciler")
    service = TASK_SERVICES[task_name]  # unknown tasks fail closed at startup
    resolve_service_dsn(service)  # refuse a partial credential rollout
    return _register_task(task_name, func, default_interval_sec, enabled, service=service)


#: How long a host has to report the release it was sent before the watchdog rules.
ROLLOUT_GRACE_SEC = 300
#: A host that reports the release is left this long before the row is closed.
ROLLOUT_SETTLE_SEC = 45


def rollout_verdict(
    *, target_sha, current_sha, age_sec: float, enqueued_at: float, last_heartbeat
) -> str:
    """What the watchdog does with one pending rollout row.

    - ``completed``: the host reports the release.
    - ``wait``: still inside the grace period.
    - ``not_applied``: the host has reported since the command and is on another
      release. It refused the upgrade or never took it; there is nothing to
      undo, so no rollback is sent.
    - ``rollback_requested``: the host has been silent since the command. If it
      installed the release and the new agent cannot report, the rollback puts
      the previous one back; the agent applies it only while it is running the
      release named, so a host that was simply offline ignores it.

    The row never says "rolled back": the watchdog asks, and only the host's
    next report shows what it runs.
    """
    if current_sha and current_sha == target_sha:
        return "completed" if age_sec >= ROLLOUT_SETTLE_SEC else "wait"
    if age_sec < ROLLOUT_GRACE_SEC:
        return "wait"
    try:
        reported_at = float(last_heartbeat)
    except (TypeError, ValueError):
        reported_at = 0.0
    if reported_at > enqueued_at:
        return "not_applied"
    return "rollback_requested"


def main():
    log.info("bg-worker starting — loading tasks…")
    if roles_required() and os.environ.get("XCELSIOR_EXTERNAL_PARTITION_MAINTENANCE") != "1":
        raise RuntimeError("strict database roles require external partition maintenance")
    if roles_required() and current_service() != "reconciler":
        raise RuntimeError("strict maintenance executor requires the reconciler database identity")

    # Force bg tasks env so any transitive import of api.py sees it
    os.environ["XCELSIOR_BG_TASKS"] = "true"

    # A durable no-op task proves that the maintenance executor itself is
    # claiming and settling work.  Metrics derive freshness from its
    # last_run_at, avoiding a new cross-domain DB privilege for the billing
    # service role.
    register_task("maintenance_heartbeat", lambda: None, 15)

    # 1. Auto-billing cycle (every 5 minutes)
    def _billing_cycle():
        from billing import get_billing_engine

        be = get_billing_engine()
        be.auto_billing_cycle()
        # After the cycle's charges and final settlements: give back anything
        # charged past a spending limit (a host slower to stop than the margin).
        be.credit_spend_cap_overshoot()
        be.check_low_balance_and_topup()

    register_task("billing_cycle", _billing_cycle, 300)

    def _billing_control_cycle():
        from billing import get_billing_engine
        from volumes import get_volume_engine

        get_billing_engine().stop_jobs_for_suspended_wallets()
        get_billing_engine().stop_jobs_over_spend_cap()
        volumes = get_volume_engine()
        volumes.cleanup_stale_volumes()
        volumes.reconcile_orphaned_attachments()

    register_task("billing_control_cycle", _billing_control_cycle, 30)

    # When the machine running a rental fails mid-run: the renter's failure
    # credit, and the front of the line on another machine, offered or (if they
    # chose it at launch) started at once. Idempotent per failed attempt.
    def _host_failure_remedies():
        from host_failures import remedy_host_failures

        result = remedy_host_failures()
        if result.get("remedied") or result.get("relaunched") or result.get("errors"):
            __import__("logging").getLogger("xcelsior.bg_worker").info(
                "host failure remedies: %s", result
            )

    register_task("host_failure_remedies", _host_failure_remedies, 30)

    # 1a-i. Stripe Billing Meters dual-write drain (observability only).
    def _stripe_meter_outbox():
        from stripe_meters import drain_meter_outbox

        drain_meter_outbox()

    register_task("stripe_meter_outbox", _stripe_meter_outbox, 30)

    # 1a-i1. The meter outbox forgets skipped rows after 90 days and sent rows
    # after 400; pending rows stay until they are sent or skipped.
    def _stripe_meter_outbox_retention():
        from stripe_meters import prune_meter_outbox

        prune_meter_outbox()

    register_task("stripe_meter_outbox_retention", _stripe_meter_outbox_retention, 86_400)

    # 1a-i2. What Stripe kept of each card top-up, into the platform ledger
    # (billing/card_fees.py). Hourly: a fee is known once the charge's balance
    # transaction exists, minutes after the top-up.
    def _card_fee_sweep():
        import card_fees

        result = card_fees.sweep_card_fees()
        if result.get("posted") or result.get("failed"):
            __import__("logging").getLogger("xcelsior.bg_worker").info("card fee sweep: %s", result)

    register_task("card_fee_sweep", _card_fee_sweep, 3600)

    # 1a-i2b. The daily price book: publishes the day's slot once its publish
    # time has passed (a slot has one book), and alerts when the live book is
    # stale. Nothing reads the book for launches or bills yet.
    def _price_book_publish():
        from price_book import publish_due

        publish_due()  # logs each book it publishes

    register_task("price_book_publish", _price_book_publish, 300)

    # 1a-i3. Wise payout rail. The cycle applies recorded webhook deliveries,
    # polls open transfers and creates transfers for payouts an admin has
    # approved; it does nothing until Wise is configured, and sends nothing
    # until XCELSIOR_WISE_PAYOUTS_ENABLED is set. Batching only groups queued
    # ledger rows into pending payouts for approval and moves no money.
    def _wise_payout_cycle():
        import wise_payouts

        result = wise_payouts.run_cycle()
        executed = result.get("executed") or {}
        if executed.get("created") or executed.get("unknown") or executed.get("review"):
            __import__("logging").getLogger("xcelsior.bg_worker").info(
                "wise payout cycle: %s", result
            )

    register_task("wise_payout_cycle", _wise_payout_cycle, 120)

    def _wise_payout_batch():
        import wise_payouts

        if not wise_payouts.wise_configured():
            return
        result = wise_payouts.batch_queued_settlements()
        if result.get("created"):
            __import__("logging").getLogger("xcelsior.bg_worker").info(
                "wise payout batch: created %s", result["created"]
            )

    register_task("wise_payout_batch", _wise_payout_batch, 86_400)

    # 1a-i4. Provider balances (billing/provider_payouts.py): accrue each
    # billed job's share to its provider's balance, release withdrawals whose
    # first-withdrawal hold has passed, pay released Stripe withdrawals, and
    # mark Wise withdrawals paid once Wise has paid them.
    def _provider_payout_cycle():
        import provider_payouts

        result = provider_payouts.run_cycle()
        if result.get("released") or result.get("stripe") or result.get("wise_paid"):
            __import__("logging").getLogger("xcelsior.bg_worker").info(
                "provider payout cycle: %s", result
            )

    register_task("provider_payout_cycle", _provider_payout_cycle, 600)

    # Automatic withdrawals for providers who turned them on. Hourly, acting
    # only on the payout days of each provider's ladder tier (UTC; see
    # ladder.PAYOUT_WEEKDAYS) and at most once a day per provider.
    def _provider_auto_withdraw():
        import provider_payouts

        result = provider_payouts.auto_withdraw_cycle()
        if result.get("requested"):
            __import__("logging").getLogger("xcelsior.bg_worker").info(
                "automatic withdrawals: %s", result
            )

    register_task("provider_auto_withdraw", _provider_auto_withdraw, 3600)

    # Host track record: one row per host per day (host_daily_facts), then the
    # ladder and badges for every host account (hosts/track_record.py). Hourly;
    # the first run backfills each host's whole history.
    def _track_record_cycle():
        import track_record

        result = track_record.run_cycle()
        if result.get("tier_changes") or result.get("badges_awarded"):
            __import__("logging").getLogger("xcelsior.bg_worker").info(
                "track record cycle: %s", result
            )

    register_task("track_record_cycle", _track_record_cycle, 3600)

    # 1a-ii. Billing controller (§12.4, Track B B3.3): surface meter invariants
    # — a ran attempt with no meter (billing leak) or an orphaned open meter.
    # Report-only by default; enforcing billing_missing_meter is opt-in via
    # XCELSIOR_RECONCILE_ACTION_BILLING_MISSING_METER=enforce.
    def _billing_meter_reconcile():
        from control_plane.billing_controller import reconcile_billing_meters_task

        reconcile_billing_meters_task()

    register_task("billing_meter_reconcile", _billing_meter_reconcile, 300)

    # 1a-ii-b. A wallet's balance is the sum of its ledger rows, to the micro.
    # Report-only: a disagreement becomes a finding a person resolves.
    def _wallet_balance_reconcile():
        from control_plane.wallet_reconcile import reconcile_wallet_balances_task

        reconcile_wallet_balances_task()

    register_task("wallet_balance_reconcile", _wallet_balance_reconcile, 3600)

    # 1a-ii-c. A host's balances are the sum of its platform ledger postings,
    # and agree with the rows they are for. Report-only, as above.
    def _provider_balance_reconcile():
        from control_plane.provider_balance_reconcile import reconcile_provider_balances_task

        reconcile_provider_balances_task()

    register_task("provider_balance_reconcile", _provider_balance_reconcile, 3600)

    # Bounded anti-entropy scan: recover requests missed before trigger cutover
    # or lost to operator cleanup; active jobs then retain periodic requests.
    from control_plane.reconcile_requests import recover_job_requests_task

    register_task("job_reconciliation_recovery", recover_job_requests_task, 60)

    # 1a-iii. Audit partition maintenance (§13.6/§4.5, Track B B4.1): keep the
    # monthly partition window full so a write never creates a partition inline
    # in a request handler, **and drop partitions past the retention period**.
    # Daily; idempotent.
    #
    # The drop is what makes the 24-month retention in docs/audit-retention.md a
    # policy rather than a claim. These tables are append-only — DELETE is
    # rejected by trigger — so dropping a whole partition is the only mechanism
    # that can ever remove a row, and until this task did it, partitions were
    # created ahead of time and never removed.
    def _audit_partition_maintenance():
        from control_plane.audit_partitions import audit_partition_maintenance_task

        audit_partition_maintenance_task()

    register_task("audit_partition_maintenance", _audit_partition_maintenance, 86_400)

    # Migration 057 seeded this row and nothing registered a handler for it, so
    # it failed daily with "not found in registry" and telemetry partitions
    # stopped at the last month 057 created. See the task's docstring.
    def _telemetry_partition_maintenance():
        from control_plane.audit_partitions import telemetry_partition_maintenance_task

        telemetry_partition_maintenance_task()

    register_task("telemetry_partition_maintenance", _telemetry_partition_maintenance, 86_400)

    # 1a-iv. Signed audit checkpoints (§13.6/§12.2, Track B B4.5): daily, seal
    # the previous interval into a signed Merkle manifest and self-verify it.
    def _audit_checkpoint():
        from control_plane.audit_checkpoints import audit_checkpoint_task

        audit_checkpoint_task()

    register_task("audit_checkpoint", _audit_checkpoint, 86_400)

    # 1a-v. Projection dispatcher (Track B B4.4 / DA§12.1). Stage one
    # materializes per-sink obligations; stage two delivers the audit_log sink.
    # They are separate durable tasks so a crash at either boundary resumes from
    # PostgreSQL state. Warehouse delivery remains deferred to B11.
    def _projection_fanout_prepare():
        from control_plane.projection_runtime import prepare_projection_fanout_task

        prepare_projection_fanout_task()

    register_task("projection_fanout_prepare", _projection_fanout_prepare, 5)

    def _projection_deliver_audit_log():
        from control_plane.projection_runtime import deliver_audit_log_task

        deliver_audit_log_task()

    register_task("projection_deliver_audit_log", _projection_deliver_audit_log, 5)

    def _projection_retention():
        from control_plane.projection_runtime import projection_retention_task

        projection_retention_task()

    # Hourly, so a day's receipts never outrun the deletes.
    register_task("projection_delivery_retention", _projection_retention, 3_600)

    # 1b. Expire past-due wallet launch holds (frees available balance)
    def _wallet_hold_expiry():
        from billing import get_billing_engine

        n = get_billing_engine().expire_stale_wallet_holds(limit=500)
        if n:
            log.info("wallet_hold_expiry: expired %d hold(s)", n)

    register_task("wallet_hold_expiry", _wallet_hold_expiry, 60)

    def _orphan_wallet_holds():
        from billing import get_billing_engine

        result = get_billing_engine().release_orphaned_wallet_holds()
        if result["count"]:
            log.info("orphan_wallet_holds: released %d hold(s)", result["count"])

    register_task("orphan_wallet_holds", _orphan_wallet_holds, 300)

    def _stripe_deposit_reconcile():
        from stripe_connect import STRIPE_ENABLED, get_stripe_manager

        if not STRIPE_ENABLED:
            return
        missing = get_stripe_manager().reconcile_uncredited_payment_intents()
        if missing:
            log.warning("stripe deposits missing for %d payment intent(s)", len(missing))

    register_task("stripe_deposit_reconcile", _stripe_deposit_reconcile, 3600)

    # 1c. Expire past-deadline per-host agent tokens (blueprint §19.2).
    # Verification already refuses an expired credential; this keeps the
    # one-active-token index and operator views honest about what is live.
    def _host_agent_token_expiry():
        from control_plane.agent_tokens import expire_stale_tokens
        from control_plane.db import run_transaction

        n = run_transaction(
            lambda c: expire_stale_tokens(c, limit=500),
            what="host_agent_token_expiry",
        )
        if n:
            log.info("host_agent_token_expiry: expired %d token(s)", n)

    register_task("host_agent_token_expiry", _host_agent_token_expiry, 300)

    # 2. Stripe webhook event processor (every 30 seconds)
    def _webhook_processor():
        from stripe_connect import get_stripe_manager

        sm = get_stripe_manager()
        sm.process_pending_events()

    register_task("webhook_processor", _webhook_processor, 30)

    # 4. Serverless reconcile (autoscaler + dispatch)
    def _serverless_reconcile():
        from serverless.service import get_serverless_service

        get_serverless_service().reconcile_all()

    register_task("serverless_reconcile", _serverless_reconcile, 45)

    def _serverless_webhook_retry():
        from serverless.repo import ServerlessRepo
        from serverless.webhooks import retry_pending_webhooks

        retry_pending_webhooks(ServerlessRepo())

    register_task("serverless_webhook_retry", _serverless_webhook_retry, 30)

    # 5. Cloud burst evaluator (every 2 minutes)
    def _burst_evaluator():
        from cloudburst import get_burst_engine

        cbe = get_burst_engine()
        cbe.evaluate_burst_need()
        cbe.drain_idle_instances()
        cbe.update_burst_spending()

    register_task("burst_evaluator", _burst_evaluator, 120)

    # 6. SLA: measure this month, credit last month's affected customers (every hour)
    def _sla_credits():
        from sla import get_sla_engine

        se = get_sla_engine()
        se.run_cycle()

    register_task("sla_credits", _sla_credits, 3600)

    # Email each finished instance's receipt once (default on; opt out in settings).
    # XCELSIOR_RECEIPT_EMAILS=0 stops the sweep for the whole service.
    def _receipt_emails():
        from receipt_emails import send_pending_receipt_emails, sweep_enabled

        if sweep_enabled():
            send_pending_receipt_emails()

    register_task("receipt_emails", _receipt_emails, 120)

    # At zero balance: the emails at zero and on day 5, the deletion after day 7.
    def _zero_balance_hold():
        from zero_balance_hold import sweep

        sweep()

    register_task("zero_balance_hold", _zero_balance_hold, 600)

    # Email every host a change to the take, once, while its 30 days' notice runs.
    def _take_change_notices():
        from take_notices import sweep

        sweep()

    register_task("take_change_notices", _take_change_notices, 600)

    # Remove from the disk registry every stopped disk no longer held.
    def _disk_purge():
        from control_plane.disk_store import purge_released

        purge_released()

    register_task("disk_purge", _disk_purge, 600)

    # 6b. Re-verification sweep (P5 C2's first commit).
    #
    # `VerificationStore.list_hosts_needing_reverification()` has existed and
    # worked for months; its only wrapper had **no callers**, so `next_check_at`
    # was written and never read and nothing ever asked a verified host to prove
    # itself again, so a stamp could age indefinitely against a one-day
    # interval. A `require_verified` placement control over a fact nothing
    # maintains would teach users the feature is broken.
    def _reverification_sweep():
        from verification_sweep import run_sweep

        run_sweep()

    from verification_sweep import SWEEP_INTERVAL_SEC as _reverify_interval

    register_task("reverification_sweep", _reverification_sweep, _reverify_interval)

    # 6c. Placement observation maintenance (P5 C1).
    #
    # `placement_decision_observations` counts how often a decision was asked
    # for, and exists *because* it can be pruned — a `times_seen` column on the
    # WORM row is unimplementable. A prune function with no caller would make
    # "prunable" a claim rather than a property, which is the same defect as the
    # reverification sweep above: correct code that nothing invokes.
    #
    # It also reports observations still carrying `decision_id IS NULL` — a
    # decision that was seen and could not be written down. Recording is
    # best-effort by design, so those are expected to be rare and are worth
    # noticing when they are not. The partial index exists for this query, and
    # an index nothing runs is the same defect one layer down.
    def _placement_observation_maintenance():
        from control_plane.db import control_plane_transaction
        from control_plane.scheduler.placement_record import prune_observations

        with control_plane_transaction() as conn:
            _row = conn.execute(
                "SELECT count(*) FROM placement_decision_observations WHERE decision_id IS NULL"
            ).fetchone()
            # A `count(*)` always returns a row, so the fallback is unreachable
            # in practice — but subscripting the Optional directly is how a
            # driver-level surprise becomes a TypeError in a maintenance loop
            # that nothing is watching.
            unrecorded = int(_row[0]) if _row else 0
            pruned = prune_observations(conn)

        if unrecorded:
            log.warning(
                "placement observations: %d decision(s) were seen and never "
                "recorded — the audit write failed for them",
                unrecorded,
            )
        if pruned:
            log.info("placement observations: pruned %d expired count(s)", pruned)

    register_task("placement_observation_maintenance", _placement_observation_maintenance, 86_400)

    # 6d. Expired agent-command sweep.
    #
    # `api_agent_commands_drain` already deletes expired rows — but only when an
    # agent drains, so the cleanup is coupled to fleet health and stops in
    # exactly the case that generates the most garbage: workers that cannot
    # reach the API. Production accumulated 40 expired reverify rows against 2
    # live ones that way, at ~48/day with no ceiling.
    def _expired_agent_command_sweep():
        from control_plane.db import control_plane_transaction
        from routes.agent import prune_expired_agent_commands

        with control_plane_transaction() as conn:
            removed = prune_expired_agent_commands(conn)
        if removed:
            log.info("agent commands: pruned %d expired row(s)", removed)

    register_task("expired_agent_command_sweep", _expired_agent_command_sweep, 3600)

    # 6e. The alert ledger (control_plane/ops_alerts.py): every Alertmanager
    # alert becomes a row someone can triage, so an alert nobody acted on is
    # still there for the next person, or agent, to look.
    def _ops_alert_ledger():
        from control_plane.ops_alerts import run_ledger_sync

        counts = run_ledger_sync()
        if counts["ended"]:
            log.info("alert ledger: %d held, %d ended", counts["held"], counts["ended"])

    register_task("ops_alert_ledger", _ops_alert_ledger, 60)

    # 6f. The admins' bell (control_plane/admin_notices.py): each untriaged
    # alert and each open error or critical reconciliation finding becomes one
    # in-app notice per admin, so it is seen without watching the pager.
    def _admin_alert_notices():
        from control_plane.admin_notices import run as notify_admins

        written = notify_admins()
        if written:
            log.info("admin notices: %d written", written)

    register_task("admin_alert_notices", _admin_alert_notices, 60)

    # 6g. What a machine does not report itself (hosts/host_watch.py): it went
    # offline or came back, an update landed or did not. Lines in its log and
    # notices to its owner.
    def _host_watch():
        from host_watch import run as watch_hosts

        counts = watch_hosts()
        if any(counts.values()):
            log.info("host watch: %s", counts)

    register_task("host_watch", _host_watch, 60)

    # 6h. Machine logs and finished install sessions are kept 30 days.
    def _host_event_retention():
        from host_watch import prune

        removed = prune()
        if any(removed.values()):
            log.info("host event retention: %s", removed)

    register_task("host_event_retention", _host_event_retention, 86_400)

    # 7. Event snapshotting (every 15 minutes)
    def _event_snapshots():
        from events import get_snapshot_manager, get_event_store

        sm = get_snapshot_manager()
        sm.snapshot_all_jobs(get_event_store())

    register_task("event_snapshots", _event_snapshots, 900)

    def _callback_credential_retention():
        from control_plane.db import run_transaction
        from control_plane.serverless_credentials import prune_callback_credentials

        run_transaction(prune_callback_credentials, what="callback_credential_retention")

    register_task(
        "serverless_callback_credential_retention", _callback_credential_retention, 86_400
    )

    # 7b. Event archive / retention (DA§2.2 / §16.1, Track B B4.2): move events
    # older than the retention window to cold storage, preserving chain hashes.
    # Previously dead (queried columns the live `events` table lacks) and never
    # scheduled; now corrected and run daily.
    def _events_archive():
        from events import get_snapshot_manager

        n = get_snapshot_manager().archive_old_events()
        if n:
            log.info("events_archive: moved %d events to cold storage", n)

    register_task("events_archive", _events_archive, 86_400)

    # 8. Data retention / privacy purge (every 6 hours)
    def _privacy_purge():
        from privacy import get_lifecycle_manager, get_consent_manager

        lm = get_lifecycle_manager()
        lm.purge_expired()
        cm = get_consent_manager()
        cm.expire_implied_consents()

    register_task("privacy_purge", _privacy_purge, 21600)

    # Cross-store account deletion is a durable claimed workflow.  Run a
    # bounded batch frequently so identity revocation begins promptly, while
    # failed external sinks remain visible and retry until their deadline.
    def _privacy_deletion_requests():
        from privacy_deletion import process_deletion_requests_task

        result = process_deletion_requests_task(limit=10, claim_ttl_sec=180)
        if result["claimed"]:
            log.info("privacy deletion workflow: %s", result)

    register_task("privacy_deletion_requests", _privacy_deletion_requests, 30)

    # Accounts the synthetic monitor made and a dead run left behind are
    # deleted two hours on (synthetic_accounts.py).
    def _synthetic_account_janitor():
        from synthetic_accounts import sweep_stale_accounts

        sweep_stale_accounts()

    register_task("synthetic_account_janitor", _synthetic_account_janitor, 1800)

    # 9. Session cleanup (every hour)
    def _session_cleanup():
        from db import UserStore

        count = UserStore.cleanup_expired_sessions()
        if count:
            log.info("Session cleanup: purged %d expired sessions", count)

    register_task("session_cleanup", _session_cleanup, 3600)

    # 10. FINTRAC compliance check (every hour)
    def _fintrac_check():
        from billing import get_billing_engine

        be = get_billing_engine()
        be.fintrac_check_transaction(customer_id="__periodic_scan__", amount_cad=0)

    register_task("fintrac_check", _fintrac_check, 3600)

    # 11. Job log cleanup (daily)
    def _job_log_cleanup():
        from db import _get_pg_pool

        cutoff = time.time() - (7 * 86400)
        pool = _get_pg_pool()
        with pool.connection() as conn:
            cur = conn.execute("DELETE FROM job_logs WHERE ts < %s", (cutoff,))
            deleted = cur.rowcount
            conn.commit()
        if deleted:
            log.info("Job log cleanup: purged %d old log rows", deleted)

    register_task("job_log_cleanup", _job_log_cleanup, 86400)

    # 11b. Telemetry snapshots retention (Track B B7.6, DA§9.4): prune legacy
    # unpartitioned telemetry_snapshots to enforce bounded table size.
    def _telemetry_retention():
        from control_plane.telemetry_retention import telemetry_retention_task

        telemetry_retention_task()

    register_task("telemetry_retention", _telemetry_retention, 86400)

    # 12. Notification + push retention cleanup (every 6 hours)
    def _notification_cleanup():
        from db import NotificationStore, WebPushSubscriptionStore

        notification_retention_days = max(
            int(os.environ.get("XCELSIOR_NOTIFICATION_RETENTION_DAYS", "30")), 1
        )
        revoked_retention_days = max(
            int(os.environ.get("XCELSIOR_WEB_PUSH_REVOKED_RETENTION_DAYS", "30")), 1
        )
        deleted_notifications = NotificationStore.delete_old(notification_retention_days)
        deleted_revoked = WebPushSubscriptionStore.delete_revoked_older_than(revoked_retention_days)
        if deleted_notifications or deleted_revoked:
            log.info(
                "Notification cleanup: purged %d notifications and %d revoked push subs",
                deleted_notifications,
                deleted_revoked,
            )

    register_task("notification_cleanup", _notification_cleanup, 21600)

    # A renter asked to hear when a racked GPU on a public profile is free:
    # one notice each, then the request is forgotten (hosts/pod.py).
    def _profile_gpu_free_alerts():
        from pod import send_free_gpu_alerts

        sent = send_free_gpu_alerts()
        if sent:
            log.info("Free-GPU notices sent: %d", sent)

    register_task("profile_gpu_free_alerts", _profile_gpu_free_alerts, 60)

    # 15. user_images pending sweeper
    def _user_images_pending_sweeper():
        from db import _get_pg_pool

        cutoff = time.time() - 3600.0
        stale_queued_cutoff = time.time() - 86400.0
        pool = _get_pg_pool()
        with pool.connection() as conn:
            cur = conn.execute(
                "UPDATE user_images SET status = 'failed' WHERE status = 'pending' AND deleted_at = 0 AND created_at < %s",
                (cutoff,),
            )
            marked = cur.rowcount
            cur2 = conn.execute(
                "UPDATE user_images SET status = 'failed', error = 'registry_down_24h' WHERE status = 'queued_registry_down' AND deleted_at = 0 AND created_at < %s",
                (stale_queued_cutoff,),
            )
            stale_queued = cur2.rowcount
            conn.commit()
        if marked:
            log.info("user_images sweeper: marked %d pending→failed (>1h old)", marked)
        if stale_queued:
            log.info(
                "user_images sweeper: marked %d queued_registry_down→failed (>24h old)",
                stale_queued,
            )

    register_task("user_images_pending_sweeper", _user_images_pending_sweeper, 300)

    # 16. user_images hard-delete GC
    def _user_images_hard_delete_gc():
        import os as _os
        from db import _get_pg_pool

        retention_days = int(_os.environ.get("XCELSIOR_USER_IMAGES_GC_DAYS", "30"))
        if retention_days <= 0:
            return
        cutoff = time.time() - (retention_days * 86400.0)
        pool = _get_pg_pool()
        with pool.connection() as conn:
            cur = conn.execute(
                "DELETE FROM user_images WHERE deleted_at > 0 AND deleted_at < %s", (cutoff,)
            )
            purged = cur.rowcount
            conn.commit()
        if purged:
            log.info(
                "user_images GC: hard-deleted %d rows (deleted_at < %d days ago)",
                purged,
                retention_days,
            )

    register_task("user_images_hard_delete_gc", _user_images_hard_delete_gc, 86400)

    # 17. registry health probe
    def _registry_health_probe():
        import registry_health

        registry_health.probe_registry()

    probe_int = __import__("registry_health").PROBE_INTERVAL_SEC
    register_task("registry_health_probe", _registry_health_probe, probe_int)

    # 18. retry snapshots queued during registry outage
    def _retry_queued_snapshots():
        import registry_health
        from control_plane.job_targets import resolve_job_command_target
        from db import _get_pg_pool
        from routes.agent import enqueue_agent_command

        if not registry_health.is_registry_healthy():
            return
        pool = _get_pg_pool()
        with pool.connection() as conn:
            rows = conn.execute(
                "SELECT image_id, owner_id, source_job_id, host_id, name, tag, image_ref, description FROM user_images WHERE status = 'queued_registry_down' AND deleted_at = 0 ORDER BY created_at ASC LIMIT 20"
            ).fetchall()

        promoted = 0
        for image_id, owner_id, job_id, host_id, name, tag, image_ref, description in rows:
            if not host_id:
                with pool.connection() as conn:
                    conn.execute(
                        "UPDATE user_images SET status='failed', error='host_missing' WHERE image_id=%s",
                        (image_id,),
                    )
                    conn.commit()
                continue
            # Resolve residual container identity: attempt-owned must use
            # xcl-{job}-{attempt_prefix}, never bare xcl-{job}.
            target = resolve_job_command_target(str(job_id)) if job_id else None
            if target is None or not target.has_live_attempt:
                log.warning(
                    "snapshot registry-retry skip image_id=%s job=%s: "
                    "fenced history without live authority",
                    image_id,
                    job_id,
                )
                with pool.connection() as conn:
                    conn.execute(
                        "UPDATE user_images SET status='failed', error='fenced_no_live_authority' "
                        "WHERE image_id=%s AND status='queued_registry_down'",
                        (image_id,),
                    )
                    conn.commit()
                continue
            container_name = target.container_name
            use_host = target.host_id if target and target.host_id else host_id
            try:
                enqueue_agent_command(
                    use_host,
                    "snapshot_container",
                    {
                        "job_id": job_id,
                        "image_id": image_id,
                        "owner_id": owner_id,
                        "image_ref": image_ref,
                        "name": name,
                        "tag": tag,
                        "description": description or "",
                        "container_name": container_name,
                    },
                    created_by="bg_worker_snapshot_registry_retry",
                )
                with pool.connection() as conn:
                    conn.execute(
                        "UPDATE user_images SET status='pending' WHERE image_id=%s AND status='queued_registry_down'",
                        (image_id,),
                    )
                    conn.commit()
                promoted += 1
            except Exception as e:
                log.warning(
                    "snapshot registry-retry enqueue failed image_id=%s err=%s",
                    image_id,
                    type(e).__name__,
                )
        if promoted:
            log.info(
                "snapshot registry-retry: promoted %d queued snapshots to pending",
                promoted,
            )

    register_task("snapshot_queue_retry", _retry_queued_snapshots, 60)

    # 19. agent upgrade rollout watchdog
    def _agent_rollout_watchdog():
        from db import _get_pg_pool
        from routes.agent import enqueue_agent_command

        pool = _get_pg_pool()
        counts: dict[str, int] = {}
        with pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT r.id, r.host_id, r.target_sha, r.enqueued_at,
                       EXTRACT(EPOCH FROM NOW()) - r.enqueued_at AS age_sec,
                       h.payload->>'agent_sha256' AS current_sha,
                       h.payload->>'last_agent_heartbeat' AS last_heartbeat
                  FROM agent_rollouts r
             LEFT JOIN hosts h ON h.host_id = r.host_id
                 WHERE r.status = 'pending'
                 ORDER BY r.enqueued_at ASC
                 LIMIT 100
                """,
            ).fetchall()

        for rid, host_id, target_sha, enqueued_at, age_sec, current_sha, last_heartbeat in rows:
            verdict = rollout_verdict(
                target_sha=target_sha,
                current_sha=current_sha,
                age_sec=float(age_sec or 0),
                enqueued_at=float(enqueued_at or 0),
                last_heartbeat=last_heartbeat,
            )
            if verdict == "wait":
                with pool.connection() as conn:
                    conn.execute(
                        "UPDATE agent_rollouts SET last_check_at=EXTRACT(EPOCH FROM NOW()) WHERE id=%s",
                        (rid,),
                    )
                    conn.commit()
                continue
            error = None
            if verdict == "rollback_requested":
                try:
                    enqueue_agent_command(
                        host_id,
                        "rollback_agent",
                        {"reason": "upgrade_timeout", "target_sha": target_sha},
                        created_by="bg_rollout_watchdog",
                    )
                except Exception as e:
                    log.warning("rollout watchdog: enqueue rollback failed host=%s: %s", host_id, e)
                    continue
                error = "silent_since_the_upgrade_command"
            elif verdict == "not_applied":
                error = "host_reports_another_release"
            with pool.connection() as conn:
                conn.execute(
                    "UPDATE agent_rollouts SET status=%s, completed_at=EXTRACT(EPOCH FROM NOW()), "
                    "last_check_at=EXTRACT(EPOCH FROM NOW()), error=%s "
                    "WHERE id=%s AND status='pending'",
                    (verdict, error, rid),
                )
                conn.commit()
            counts[verdict] = counts.get(verdict, 0) + 1
        if counts:
            log.info("rollout watchdog: %s", counts)

    register_task("agent_rollout_watchdog", _agent_rollout_watchdog, 30)

    # 20. Stuck-job reaper
    try:
        from reaper import reaper_tick

        register_task("reaper_tick", reaper_tick, 60)
    except Exception as e:
        log.warning("reaper_tick not registered: %s", e)

    # 21. Lightning Network deposit watcher
    try:
        import lightning as _ln

        if _ln.LN_ENABLED:

            def _ln_credit_callback(customer_id, amount_cad, deposit_id):
                from billing import get_billing_engine

                be = get_billing_engine()
                # The idempotency key is mandatory: process_ln_deposits
                # retries any deposit whose mark_credited did not land, so
                # without it a failed mark re-credits the wallet on every
                # 5-second sweep.
                return be.deposit(
                    customer_id,
                    amount_cad,
                    f"Lightning deposit {deposit_id}",
                    idempotency_key=_ln.credit_idempotency_key(deposit_id),
                )

            # Do NOT use _ln.start_ln_watcher thread here.
            # Instead run it as a regular scheduled task since we migrated to pg!
            def _ln_watcher_task():
                _ln.process_ln_deposits(credit_callback=_ln_credit_callback)

            register_task("lightning_watcher", _ln_watcher_task, 5)
            log.info("Lightning deposit watcher registered")

            # Companion §10.1 reconciliation. Report-only: it records
            # discrepancies between deposits and the wallet ledger and
            # never moves money itself (Track B B9.3b-3). Runs whether or
            # not the watcher is healthy — a stalled watcher is precisely
            # the condition it exists to surface.
            def _ln_reconcile_task():
                from control_plane.billing_reconcile import (
                    reconcile_ln_deposits_task,
                )

                reconcile_ln_deposits_task()

            register_task("lightning_reconcile", _ln_reconcile_task, 300)
            log.info("Lightning deposit reconciler registered")
    except Exception as e:
        log.warning("Lightning watcher startup failed: %s", e)

    # 22. Artifact catalog janitor / cleanup
    def _artifact_catalog_janitor():
        from artifacts import get_artifact_manager

        mgr = get_artifact_manager()
        mgr.cleanup_expired()

    register_task("artifact_catalog_janitor", _artifact_catalog_janitor, 60)

    # 22b. Artifact inventory reconciliation (Track B B9.2d, companion §6.6).
    # Report-only: flags `available` rows whose bytes have vanished (a 404
    # waiting to happen) without touching state or bytes. Off the request
    # path by construction — HEAD-per-row is too slow for a request, and a
    # 10-minute cadence catches drift long before a retention window.
    def _artifact_inventory_reconcile():
        from artifacts import get_artifact_manager

        get_artifact_manager().reconcile_inventory()

    register_task("artifact_inventory_reconcile", _artifact_inventory_reconcile, 600)

    # 22c. Slurm reconciler (hpc/IMPLEMENTATION_PLAN.md §5a): the only code
    # that polls Slurm for job state. Each registered cluster is polled at
    # its own interval (poll_interval_seconds, 30 s at the least) with one
    # squeue and at most one bounded sacct; dashboards, the API and agents
    # read slurm_job_mappings instead. Idle until a cluster is registered.
    def _slurm_reconcile():
        from slurm_reconciler import reconcile_due_clusters

        reconcile_due_clusters()

    register_task("slurm_reconcile", _slurm_reconcile, 30)

    # 22d. Slurm submitter (blueprint 2.2). Claims each pending submission and
    # calls sbatch at most once per claim. A name already on the cluster is
    # adopted. Idle until the scheduler writes a slurm_submissions row, which
    # it does only while XCELSIOR_SLURM_PLACEMENT is on.
    def _slurm_submit():
        from slurm_submitter import submit_due

        submit_due()

    register_task("slurm_submit", _slurm_submit, 30)

    # 22e. Shadow billing drift (blueprint 2.3). Compares yesterday's ledger
    # with the cluster's own accounting. It records the comparison and does
    # not charge. Once a day is enough; the report skips a day already stored.
    def _slurm_billing_drift():
        from slurm_billing import report_due_clusters

        report_due_clusters()

    register_task("slurm_billing_drift", _slurm_billing_drift, 3600)

    # 22f. Slurm attempt lifecycle (blueprint 2.4). A Slurm attempt has no
    # worker to report on it, so this moves it from what the reconciler saw:
    # running, then closed when its mapping settles. It charges only a
    # placement made in a charging mode of XCELSIOR_SLURM_PLACEMENT (admin,
    # allowlist, all) while charging is on; a shadow placement never is.
    def _slurm_lifecycle():
        from slurm_lifecycle import advance_attempts

        advance_attempts()

    register_task("slurm_lifecycle", _slurm_lifecycle, 30)

    # ── Launch executor thread ───────────────────────────────────────
    def _executor_loop():
        log.info("Durable scheduled task executor started (worker_id=%s)", WORKER_ID)
        while not _stop.is_set():
            try:
                executed = claim_and_run_tasks(WORKER_ID)
                # Sleep briefly if we didn't do any work
                if not executed:
                    _stop.wait(2.0)
            except Exception as e:
                log.error("Executor loop error: %s", e)
                _stop.wait(5.0)

    t = threading.Thread(target=_executor_loop, daemon=True, name="bg-executor")
    t.start()

    # ── Graceful shutdown on SIGTERM / SIGINT ─────────────────────────
    def _shutdown(signum, frame):
        log.info("bg-worker received signal %d — shutting down", signum)
        _stop.set()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    # Block until stopped
    _stop.wait()
    t.join(timeout=5)
    log.info("bg-worker stopped")


if __name__ == "__main__":
    main()
