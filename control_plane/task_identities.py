"""Database authority required by each maintenance task's current code.

Tasks spanning several domains use the existing API writer. This is explicit
technical debt, not permission to widen the billing/reconciler roles. Partition
DDL moves to the separately credentialed, one-shot maintenance command.
"""

TASK_SERVICES = {
    "maintenance_heartbeat": "reconciler",
    "ops_alert_ledger": "reconciler",  # copies Alertmanager into ops_alerts
    # Reads ops_alerts and reconciliation_findings; writes admins' notifications.
    "admin_alert_notices": "api",
    # Reads hosts and agent_rollouts; writes host_events and owners' notifications.
    "host_watch": "api",
    # Deletes old host_events and expired host_setup_sessions (control only).
    "host_event_retention": "reconciler",
    "billing_cycle": "billing",
    "billing_control_cycle": "api",  # fenced lifecycle and volume housekeeping
    "host_failure_remedies": "api",  # failure credits (ledger) and relaunches (launches)
    "stripe_meter_outbox": "billing",
    "stripe_meter_outbox_retention": "billing",  # deletes skipped and sent outbox rows
    # Reads succeeded Stripe top-ups and asks Stripe what it kept; writes the
    # platform ledger's card fees.
    "card_fee_sweep": "billing",
    # Reads the fleet and writes the price book; its alerts go to ops_alerts,
    # which the billing role cannot write.
    "price_book_publish": "api",
    "wise_payout_cycle": "billing",  # transfers for approved payouts; reads state back
    "wise_payout_batch": "billing",  # queued Wise settlements into pending payouts
    # Locks jobs and reads hosts and provider_accounts to accrue balances.
    "provider_payout_cycle": "api",
    "provider_auto_withdraw": "api",  # reads provider_accounts, writes withdrawals
    # Reads hosts, jobs, meters and the ledger; writes host_daily_facts,
    # provider_tier_history and user_badges.
    "track_record_cycle": "api",
    "billing_meter_reconcile": "api",  # enforcing repair can write meters
    # Reads wallets and the ledger; writes reconciliation_findings only.
    "wallet_balance_reconcile": "reconciler",
    # Reads provider_balances, the platform ledger and the payout rows; writes
    # reconciliation_findings only.
    "provider_balance_reconcile": "reconciler",
    "job_reconciliation_recovery": "reconciler",
    "audit_checkpoint": "projector",
    "projection_fanout_prepare": "projector",
    "projection_deliver_audit_log": "projector",
    "projection_delivery_retention": "projector",
    "wallet_hold_expiry": "billing",
    # Releases holds and, past a threshold, writes the alert ledger. The
    # billing role cannot write ops_alerts, so this uses the API writer.
    "orphan_wallet_holds": "api",
    # Reads ledger_transactions and writes ops_alerts. The billing role
    # cannot write the alert ledger; the reconciler can read billing and
    # write control-plane alerts.
    "stripe_deposit_reconcile": "reconciler",
    "host_agent_token_expiry": "reconciler",
    "webhook_processor": "api",  # payment handlers can update identity
    "serverless_reconcile": "api",
    "serverless_webhook_retry": "api",
    "serverless_callback_credential_retention": "reconciler",
    "burst_evaluator": "api",
    "sla_credits": "api",
    "receipt_emails": "api",  # reads jobs, users and the ledger; writes receipt_emails
    # reads wallets, users, disks and volumes; writes the hold's steps, ends
    # stopped instances and deletes their disks and volumes (G6)
    "zero_balance_hold": "api",
    # reads hosts, users, tier history and pricing configs; writes the notices
    "take_change_notices": "api",
    # deletes released disk images from the disk registry; writes instance_disks
    "disk_purge": "api",
    "reverification_sweep": "api",
    "placement_observation_maintenance": "reconciler",
    "expired_agent_command_sweep": "reconciler",
    "event_snapshots": "projector",
    "events_archive": "projector",
    "privacy_purge": "api",
    "privacy_deletion_requests": "api",
    "synthetic_account_janitor": "api",
    "session_cleanup": "api",
    "fintrac_check": "api",
    "job_log_cleanup": "reconciler",
    "telemetry_retention": "reconciler",
    "notification_cleanup": "api",
    # Reads hosts, devices and profiles; writes notifications, deletes gpu_free_alerts.
    "profile_gpu_free_alerts": "api",
    "user_images_pending_sweeper": "api",
    "user_images_hard_delete_gc": "api",
    "registry_health_probe": "reconciler",
    "snapshot_queue_retry": "api",
    "agent_rollout_watchdog": "api",
    "reaper_tick": "api",
    "lightning_watcher": "billing",
    "lightning_reconcile": "billing",
    "artifact_catalog_janitor": "api",
    "artifact_inventory_reconcile": "api",
    "slurm_reconcile": "api",  # writes slurm_job_mappings and slurm_clusters
    "slurm_submit": "api",  # writes slurm_submissions and slurm_job_mappings
    "slurm_billing_drift": "api",  # writes slurm_billing_drift; the ledger is not charged
    "slurm_lifecycle": "api",  # moves Slurm attempts and jobs; charges wallets in charging modes
}

DDL_TASKS = frozenset({"audit_partition_maintenance", "telemetry_partition_maintenance"})
