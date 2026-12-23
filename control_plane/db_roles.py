"""Per-service PostgreSQL roles, grants, and connection identity.

Data-architecture companion §4.2 ("Logical schemas and roles") and §4.3
("Connection pools and workload isolation"). The end state the companion
requires is explicit:

    "The end state should avoid a single unrestricted application role."

This module is the in-repo authority for three things:

1. **Domain ownership of every table.** :data:`TABLE_DOMAINS` assigns each
   relation to exactly one logical domain (``identity``/``control``/
   ``billing``/``marketplace``/``storage``/``audit``/``serverless``/
   ``retrieval``). A drift test asserts the live database contains no
   table this map does not claim, so a new migration cannot silently
   create an ungranted (and therefore unreachable) relation.

2. **Least-privilege role definitions.** :data:`SERVICE_ROLES` encodes the
   companion's recommended roles together with the *denial* properties
   that make them meaningful — ``xcelsior_scheduler`` has no arbitrary
   billing mutation, ``xcelsior_billing`` has no host-command rights,
   ``xcelsior_readonly`` writes nothing, and **no runtime role holds
   ``CREATE`` on a schema**, which is what makes companion §4.4 rule 1
   ("Alembic is the only production DDL authority") enforceable by the
   database rather than by convention.

3. **Runtime connection identity.** :func:`resolve_service_dsn` maps a
   service name to its own DSN (falling back to the shared one when an
   operator has not cut that service over yet) and always stamps
   ``application_name`` plus the §4.3 session timeouts, so pool
   saturation and long transactions are attributable per service.

Rollout is deliberately opt-in: a service uses its dedicated role only
once ``XCELSIOR_POSTGRES_DSN_<SERVICE>`` is set. Provisioning the roles
(``scripts/provision_db_roles.py``) is safe to run before any service is
cut over — it only creates roles and grants.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Iterable, Mapping

from psycopg import sql

# ── Logical domains (companion §4.2) ──────────────────────────────────
#
# One authority per fact: every relation belongs to exactly one domain.
# Kept as literal names (not prefixes) so an unclassified new table is a
# test failure instead of an accidental grant.

IDENTITY_TABLES = frozenset(
    {
        "users",
        "teams",
        "team_members",
        "team_invites",
        "sessions",
        "api_keys",
        # Long-lived agent credentials (083). Identity domain: it is a bearer
        # credential resolved on the auth path, not control-plane state.
        "agent_api_keys",
        "oauth_clients",
        "oauth_refresh_tokens",
        # One revoked client-credentials JWT, kept until its own expiry.
        "oauth_revoked_jtis",
        # A user's standing approval of a third-party connector (091). Identity
        # domain: it is read on the authorization path and is the record the
        # user revokes, not control-plane state.
        "oauth_consent_grants",
        # An agent's pending request for a permission its Quick Connect key
        # lacks (162). Identity domain for the same reason as the grant above:
        # it is answered on the authorization path by the signed-in user.
        "mcp_permission_requests",
        "mfa_methods",
        "mfa_challenges",
        "mfa_backup_codes",
        "user_ssh_keys",
        "user_avatars",
        "business_logos",
        "user_images",
        "web_push_subscriptions",
        "notifications",
        "casl_consent",
        "consent_records",
        "privacy_configs",
        "data_disclosures",
        "legal_requests",
        "retention_records",
        "user_encryption_keys",
        "privacy_deletion_requests",
        "privacy_deletion_sink_status",
        "facebook_deletion_confirmations",
        "fintrac_reports",
        "verification_history",
        "host_verifications",
        # Identifier-only projection of security.suspended.* state. The SSH
        # gateway reads this view and must not receive the state table.
        "ssh_account_suspensions",
        # Public identity (181-183): a handle given up and held, the
        # profile a person publishes, what they earned and pinned, whom they
        # starred, a partner's own statements, and one-to-one messages.
        "username_history",
        "user_profiles",
        "user_badges",
        "profile_showcase",
        "profile_stars",
        "partner_declared_facts",
        "dm_conversations",
        "dm_messages",
        "dm_read_state",
        "user_blocks",
        # A browser its owner trusts (186): a sign-in credential, read on the
        # login path to keep a stranger's failed guesses off that browser.
        "trusted_browsers",
        # A person's question to Xcelsior and its thread (223), like dm_messages.
        "support_tickets",
        "support_ticket_messages",
    }
)

CONTROL_TABLES = frozenset(
    {
        "jobs",
        "hosts",
        # Host admission (082). Control-plane rather than identity: these
        # decide whether a machine may take work, and are written by the
        # scheduler/operator path, not by the auth service.
        "host_compatibility_sessions",
        "host_admission_evidence",
        "host_admission_decisions",
        "job_attempts",
        "job_logs",
        "job_failure_log",
        "host_gpu_devices",
        "gpu_device_allocations",
        # Where an owner racked each GPU, a GPU the owner stopped offering
        # (the scheduler reads it), rack changes for the activity feed (182),
        # and each host's daily track-record facts (184).
        "gpu_rack_bays",
        "gpu_rent_pauses",
        "pod_events",
        "host_daily_facts",
        "placement_leases",
        # Recognize the old relation during the supported 126 handoff. The
        # provisioner filters missing relations after 127 drops it.
        "leases",
        "agent_commands",
        "agent_rollouts",
        "host_agent_tokens",
        "serverless_attempt_credentials",
        # One Automatic Resume checkpoint key per attempt (200), encrypted. The
        # API issues it; status reports and lease expiry erase it.
        "attempt_checkpoint_keys",
        "node_versions",
        "host_observations",
        "host_observation_sessions",
        # The SLA downtime log is what the health check observed: the scheduler
        # writes it as it marks hosts dead and alive. It was a marketplace table,
        # which the scheduler may only read, so under per-service roles nothing
        # could have written it.
        "sla_downtime",
        "observed_workloads",
        "reconciliation_queue",
        "reconciliation_findings",
        # The alert ledger (177): the bg worker copies Alertmanager into it and
        # the scheduler records its own host and job alerts.
        "ops_alerts",
        "scheduled_tasks",
        "scheduler_shadow_decisions",
        "service_heartbeats",
        "scheduling_virtual_clock",
        "scheduling_team_state",
        "telemetry_latest",
        "telemetry_samples",
        "telemetry_snapshots",
        "state",
        "api_idempotency_keys",
        "volumes",
        "volume_attachments",
        "volume_snapshots",
        # A stopped instance's disk, stored off the host as an image (217). The
        # API records it when the host reports the push; billing reads it.
        "instance_disks",
        # A stopped run's disk on its way to the registry (219): the host's
        # stopped report opens it, its stored or failed report closes it.
        "disk_stores",
        # What a host's machine and installer are doing (222): the host panel's
        # live log, written by the agent, the installer and the server.
        "host_events",
        "host_setup_sessions",
        "volume_object_checkpoints",
        "volume_checkpoint_reads",
        # Artifact→volume promotion (P3). Claimed here rather than with the
        # storage catalog because the row is keyed to the volume it lands on and
        # is written by the same service that mounts and attaches; the artifacts
        # it names live in `storage.artifacts` and are only read.
        "volume_promotions",
        "volume_promotion_files",
        # Environment sweeps (P7). Claimed alongside the volume/launch state
        # rather than with `user_images`, which sits in the user domain: the
        # image is the user's *asset*, while a sweep is control-plane state
        # about instances the scheduler placed. The row is written by the
        # service that launches the members and records which host each landed
        # on, which is the same writer that owns the rest of this group.
        "image_sweeps",
        "image_sweep_members",
        "worker_model_cache",
        "registry_health_cache",
        "benchmarks",
        "cloud_burst_instances",
        "slurm_job_mappings",
        # The Slurm reconciler's cluster registry: polled and written by the
        # same control-plane writer that owns slurm_job_mappings.
        "slurm_clusters",
        # Cached output tails: the reconciler fetches them, API reads file
        # refresh requests. Same writer as the mappings they hang off.
        "slurm_job_outputs",
        # Phase 2 (158): the submit log the scheduler opens and the submitter
        # advances, the per-run billing ledger the reconciler writes when a
        # mapping settles, and the daily drift report. All written by the
        # same control-plane writer as the mappings; usage_meters stay in the
        # billing domain and are reached through attempt settlement.
        "slurm_submissions",
        "slurm_billing_segments",
        "slurm_billing_drift",
        # Unified launch service (Track B B2): the launch/action-plan spine
        # is control-plane state the API writer owns.
        "action_plans",
        "launch_passphrases",
        # P4 pipelines: per-stage execution state for one approved graph.
        # Control-plane, beside action_plans, because the approval it hangs
        # off lives there and the executor is the same writer.
        "pipeline_stages",
        # P5 C1: the placement decision record. Control-plane because the
        # scheduler writes it at the moment it chooses (or refuses); the WORM
        # trigger means the grant is effectively insert-and-select regardless of
        # what this set says.
        "placement_decisions",
        # Recurrence counts for the above. Deliberately a *separate* table
        # because it is mutable and prunable — a `times_seen` column on a WORM
        # row is unimplementable, and that constraint is right: what was decided
        # is evidence, how often it was asked is telemetry.
        "placement_decision_observations",
        "mcp_client_policies",
    }
)

BILLING_TABLES = frozenset(
    {
        "wallets",
        # The double-entry ledger (202). Written only by billing/double_entry.py;
        # append-only (RUNTIME_APPEND_ONLY_TABLES).
        "ledger_transactions",
        "ledger_postings",
        # The platform ledger (220): host earnings, balances, withdrawals and
        # card fees. Written only by billing/platform_ledger.py; the two
        # ledger tables are append-only, the balances its cache.
        "platform_ledger_transactions",
        "platform_ledger_postings",
        "provider_balances",
        # Disputes, card refunds and reversals: recorded, never edited.
        "payment_notices",
        "wallet_holds",
        "usage_meters",
        "invoices",
        "billing_cycles",
        "payout_ledger",
        "payout_splits",
        "payment_intents",
        "crypto_deposits",
        "ln_deposits",
        "stripe_event_inbox",
        "stripe_meter_event_outbox",
        "storage_billing_rates",
        # The daily price book (212). Written only by billing/price_book.py;
        # configs, references, books and rows are append-only.
        "pricing_configs",
        "gpu_types",
        "market_references",
        "price_overrides",
        "price_books",
        "price_rows",
        "live_price_book",
        # The rate a customer accepted to start an instance after its 7-day
        # rate lock (216). Written by control_plane/rate_lock.py.
        "restart_quotes",
        # Each step of a zero-balance disk hold, done once (218): the emails at
        # zero and on day 5 and the deletion after day 7.
        "zero_balance_hold_steps",
        # Which host was told of which take change (225).
        "take_change_notices",
        # Every interval a wallet spent at zero (218), recorded by the wallet
        # trigger; the storage meters split their slices on them.
        "wallet_zero_periods",
        # Kept classified while the old release serves during the staged 213
        # deploy; migration 214 drops both legacy Stripe catalog tables.
        "gpu_pricing",
        "stripe_compute_prices",
        # Wise payout rail (159): where a provider is paid, one row per
        # transfer, and the webhook delivery log. Same writer as payout_splits.
        "provider_wise_recipients",
        "wise_payouts",
        "wise_webhook_inbox",
        # Receipt emails (168): one row per finished run emailed or skipped,
        # and the moment the feature started (runs before it are not mailed).
        "receipt_emails",
        "receipt_email_settings",
        # Receipt shares (169): finished runs their owners chose to count on
        # the public workload pages.
        "receipt_shares",
        # Provider balances (180): one row per withdrawal and what a provider
        # owes outside a job's split. Same writer as payout_splits.
        "provider_withdrawals",
        # The tier each account held (184). Read when automatic withdrawals
        # run on its payout days, so it lives with the splits.
        "provider_tier_history",
        "provider_balance_adjustments",
    }
)

MARKETPLACE_TABLES = frozenset(
    {
        "gpu_offers",
        "gpu_allocations",
        "provider_accounts",
        "reputation_events",
        "reputation_scores",
        "sla_monthly",
        "sla_violations",
        # A renter's review of one job, its praise tags, and a visitor's
        # request to hear when a GPU is free (182).
        "host_reviews",
        "host_review_tags",
        "gpu_free_alerts",
    }
)

AUDIT_TABLES = frozenset(
    {
        "events",
        "events_archive",
        "legacy_lease_archive",
        "job_retired_projection_archive",
        "lightning_retired_projection_archive",
        "retired_control_task_archive",
        "job_spec_backfill_evidence",
        "job_history_dispositions",
        "billing_history_dispositions",
        "scheduling_team_policies",
        "event_snapshots",
        "outbox_events",
        "alembic_version",
        # One redacted record per MCP tool call (Track B B2.1, §17.10).
        "mcp_tool_audit",
        # Partitioned, append-only audit stream (Track B B4.1, §13.6). Its
        # monthly partitions (audit_events_v2_YYYYMM / _default) inherit this
        # domain via the partition-prefix rule in domain_of().
        "audit_events_v2",
        # Event contract registry (Track B B4.3, §12.1/§13.4).
        "event_contracts",
        # Per-sink projection delivery + checkpoints (Track B B4.4, §12.1).
        "projection_deliveries",
        "projection_checkpoints",
        # Signed Merkle checkpoints over the audit stream (Track B B4.5, §12.2).
        "audit_checkpoints",
    }
)

SERVERLESS_TABLES = frozenset(
    {
        "serverless_endpoints",
        "serverless_workers",
        "serverless_jobs",
        "serverless_job_stream_events",
        "serverless_api_keys",
        "serverless_batches",
        "serverless_semantic_cache",
        "serverless_cache_savings",
        "serverless_token_ledger",
        "serverless_kv_cache_samples",
        "serverless_prefix_affinity",
        "serverless_lora_adapters",
        "inference_endpoints",
        "inference_jobs",
        "inference_results",
    }
)

RETRIEVAL_TABLES = frozenset(
    {
        "ai_docs",
        "ai_conversations",
        "ai_messages",
        "ai_confirmations",
        "chat_conversations",
        "chat_messages",
        "chat_feedback",
    }
)

# The ``storage`` PostgreSQL schema (migration 064) is wholly the storage
# domain; membership is by schema, not by an enumerated name list.
STORAGE_SCHEMA = "storage"

TABLE_DOMAINS: dict[str, frozenset[str]] = {
    "identity": IDENTITY_TABLES,
    "control": CONTROL_TABLES,
    "billing": BILLING_TABLES,
    "marketplace": MARKETPLACE_TABLES,
    "audit": AUDIT_TABLES,
    "serverless": SERVERLESS_TABLES,
    "retrieval": RETRIEVAL_TABLES,
}

ALL_DOMAINS = tuple(TABLE_DOMAINS) + ("storage",)

# Runtime readers may inspect migration-owned evidence, never rewrite it.
RUNTIME_READ_ONLY_TABLES = frozenset(
    {
        "alembic_version",
        "legacy_lease_archive",
        "job_retired_projection_archive",
        "lightning_retired_projection_archive",
        "retired_control_task_archive",
        "job_spec_backfill_evidence",
        "job_history_dispositions",
        "billing_history_dispositions",
        "scheduling_team_policies",
    }
)


# Retention must not erase live host session fences. Whole-host deletion remains
# an explicit identity removal and cascades through the host-owned registry.
RUNTIME_NON_DELETABLE_TABLES = frozenset({"host_observation_sessions"})

# A ledger transaction is never edited; a mistake is answered by a new one.
# Runtime writers may add rows and read them. The ledger tables' own triggers
# also refuse UPDATE, DELETE and TRUNCATE for every role, the owner included
# (migration 202); a payment notice is a record of an event and is kept as
# written.
RUNTIME_APPEND_ONLY_TABLES = frozenset(
    {
        "ledger_transactions",
        "ledger_postings",
        "payment_notices",
        # The platform ledger (220), on the same terms.
        "platform_ledger_transactions",
        "platform_ledger_postings",
        # The price history (212): every past rate stays as it was published.
        "pricing_configs",
        "market_references",
        "price_books",
        "price_rows",
    }
)


def domain_of(table: str) -> str | None:
    """Return the logical domain owning ``table`` (schema-qualified aware).

    Partitions of a partitioned table (``telemetry_samples_202607``,
    ``telemetry_samples_default``) resolve to their parent's domain.
    """
    name = table.strip()
    if "." in name:
        schema, _, bare = name.partition(".")
        if schema == STORAGE_SCHEMA:
            return "storage"
        name = bare
    for dom, tables in TABLE_DOMAINS.items():
        if name in tables:
            return dom
    # Declarative partition children inherit the parent's domain.
    for dom, tables in TABLE_DOMAINS.items():
        for parent in tables & {"telemetry_samples", "audit_events_v2", "placement_decisions"}:
            if name.startswith(parent + "_"):
                return dom
    return None


# ── Role definitions (companion §4.2) ─────────────────────────────────


@dataclass(frozen=True, slots=True)
class ServiceRole:
    """A PostgreSQL role and the domains it may read/write.

    ``write`` implies ``read``. ``sequences`` is derived: any domain a
    role may INSERT into also needs USAGE on that domain's sequences.
    """

    name: str
    description: str
    read: frozenset[str] = field(default_factory=frozenset)
    write: frozenset[str] = field(default_factory=frozenset)
    #: DDL authority. Exactly one role (the migrator) may hold this.
    ddl: bool = False
    #: Roles that must never be granted to a long-running runtime service.
    runtime: bool = True
    read_tables: frozenset[str] = field(default_factory=frozenset)
    #: Narrow projections across a domain boundary, never whole-table writes.
    column_updates: Mapping[str, frozenset[str]] = field(default_factory=dict)

    @property
    def readable(self) -> frozenset[str]:
        return frozenset(self.read | self.write)


SERVICE_ROLES: dict[str, ServiceRole] = {
    "migrator": ServiceRole(
        name="xcelsior_migrator",
        description="DDL only; used by the release migration job, never by a runtime service.",
        read=frozenset(ALL_DOMAINS),
        write=frozenset(ALL_DOMAINS),
        ddl=True,
        runtime=False,
    ),
    "api": ServiceRole(
        name="xcelsior_api",
        description="Tenant-scoped API reads/writes. No DDL — Alembic is the only DDL authority.",
        write=frozenset(
            {
                "identity",
                "control",
                "billing",
                "storage",
                "serverless",
                "retrieval",
                "audit",
                "marketplace",  # provider/pricing/settlement API writers
            }
        ),
    ),
    "scheduler": ServiceRole(
        name="xcelsior_scheduler",
        description="Claim and placement rights; no arbitrary billing mutation, no identity writes.",
        write=frozenset({"control", "audit"}),
        read=frozenset({"identity", "billing", "marketplace", "serverless"}),
        column_updates={
            "public.serverless_workers": frozenset(
                {"attempt_id", "host_id", "allocated_at", "updated_at"}
            ),
            # A priced placement holds the live book FOR SHARE
            # (attempt_billing.pin_live_book), and PostgreSQL grants that lock
            # only with UPDATE on a column. `singleton` is the primary key its
            # CHECK holds TRUE, so this moves nothing: book_version stays the
            # publisher's.
            "public.live_price_book": frozenset({"singleton"}),
        },
    ),
    "reconciler": ServiceRole(
        name="xcelsior_reconciler",
        description="Observation and drift-repair rights over control state only.",
        write=frozenset({"control", "audit"}),
        read=frozenset({"identity", "billing", "marketplace", "serverless", "storage"}),
    ),
    "billing": ServiceRole(
        name="xcelsior_billing",
        description="Ledger and meter rights; no host command rights.",
        write=frozenset({"billing", "marketplace", "audit"}),
        read=frozenset({"identity", "control", "serverless", "storage"}),
        column_updates={
            "public.serverless_endpoints": frozenset(
                {
                    "total_gpu_seconds",
                    "total_cost_micros",
                    "unbilled_token_cost_micros",
                    "updated_at",
                }
            ),
        },
    ),
    "retrieval": ServiceRole(
        name="xcelsior_retrieval",
        description="Retrieval tables plus read-only approved document sources.",
        write=frozenset({"retrieval"}),
        read=frozenset({"identity", "storage"}),
    ),
    "projector": ServiceRole(
        name="xcelsior_projector",
        description="Outbox claim, checkpoint, and projection state.",
        write=frozenset({"audit"}),
        read=frozenset(ALL_DOMAINS),
    ),
    "readonly": ServiceRole(
        name="xcelsior_readonly",
        description="Audited operational queries; writes nothing.",
        read=frozenset(ALL_DOMAINS),
    ),
    "ssh_gateway": ServiceRole(
        name="xcelsior_ssh_gateway",
        description="SSH route inventory only; no credential, billing, or command access.",
        read_tables=frozenset(
            {
                "public.jobs",
                "public.hosts",
                "public.job_attempts",
                "public.placement_leases",
                "public.ssh_account_suspensions",
            }
        ),
    ),
}

#: Explicit denial contract asserted by tests. ``(role_key, table, verb)``
#: triples that MUST be rejected by PostgreSQL once roles are provisioned.
#: These are the properties that make the split meaningful rather than
#: cosmetic — each one maps to a sentence in companion §4.2.
DENIAL_CONTRACT: tuple[tuple[str, str, str], ...] = (
    # "no access to secrets or arbitrary billing mutation"
    ("scheduler", "wallets", "UPDATE"),
    ("scheduler", "ledger_transactions", "INSERT"),
    ("scheduler", "users", "UPDATE"),
    ("scheduler", "api_keys", "UPDATE"),
    # "ledger and meter rights; no host command rights"
    ("billing", "agent_commands", "INSERT"),
    ("billing", "agent_commands", "UPDATE"),
    ("billing", "placement_leases", "UPDATE"),
    # reconciler repairs control state, never money
    ("reconciler", "wallets", "UPDATE"),
    ("reconciler", "usage_meters", "INSERT"),
    # read-only means read-only
    ("readonly", "jobs", "UPDATE"),
    ("readonly", "events", "INSERT"),
    ("api", "host_observation_sessions", "DELETE"),
    ("scheduler", "host_observation_sessions", "DELETE"),
    ("reconciler", "host_observation_sessions", "DELETE"),
    ("api", "legacy_lease_archive", "UPDATE"),
    ("api", "legacy_lease_archive", "INSERT"),
    ("api", "legacy_lease_archive", "DELETE"),
    ("api", "job_spec_backfill_evidence", "INSERT"),
    ("api", "job_spec_backfill_evidence", "UPDATE"),
    ("api", "job_spec_backfill_evidence", "DELETE"),
    ("api", "job_history_dispositions", "INSERT"),
    ("api", "job_history_dispositions", "UPDATE"),
    ("api", "job_history_dispositions", "DELETE"),
    ("readonly", "wallets", "UPDATE"),
    # retrieval never touches the control plane
    ("retrieval", "jobs", "UPDATE"),
    ("retrieval", "agent_commands", "INSERT"),
    # projector reads everything but only settles the outbox
    ("projector", "jobs", "UPDATE"),
    # the ledger takes new transactions, never edits, from any runtime writer
    ("billing", "ledger_transactions", "UPDATE"),
    ("billing", "ledger_postings", "UPDATE"),
    ("billing", "ledger_postings", "DELETE"),
    ("api", "ledger_transactions", "DELETE"),
    ("api", "ledger_postings", "UPDATE"),
    ("api", "payment_notices", "UPDATE"),
    # the reconciler reads the ledger and never writes money
    ("reconciler", "ledger_postings", "INSERT"),
    # the platform ledger (220) takes new transactions and is never edited,
    # and the reconciler that checks it moves no host money
    ("billing", "platform_ledger_transactions", "UPDATE"),
    ("billing", "platform_ledger_postings", "DELETE"),
    ("api", "platform_ledger_postings", "UPDATE"),
    ("api", "platform_ledger_transactions", "DELETE"),
    ("reconciler", "platform_ledger_postings", "INSERT"),
    ("reconciler", "provider_balances", "UPDATE"),
)


def runtime_role_keys() -> tuple[str, ...]:
    """Role keys that may be handed to a long-running service."""
    return tuple(k for k, r in SERVICE_ROLES.items() if r.runtime)


def sequence_domains(conn) -> list[tuple[str, str, str | None]]:
    """Classify serial/identity sequences and the standalone placement fence."""
    rows = conn.execute("""
        SELECT ns.nspname, seq.relname, nt.nspname, tbl.relname
          FROM pg_class seq JOIN pg_namespace ns ON ns.oid=seq.relnamespace
          LEFT JOIN pg_depend d ON d.objid=seq.oid AND d.classid='pg_class'::regclass
            AND d.refclassid='pg_class'::regclass AND d.deptype IN ('a','i')
          LEFT JOIN pg_class tbl ON tbl.oid=d.refobjid
          LEFT JOIN pg_namespace nt ON nt.oid=tbl.relnamespace
         WHERE seq.relkind='S' AND ns.nspname IN ('public','storage')
    """).fetchall()
    return [
        (
            schema,
            seq,
            (
                domain_of(f"{ts}.{table}")
                if table
                else {"public.placement_fencing_token_seq": "control"}.get(f"{schema}.{seq}")
            ),
        )
        for schema, seq, ts, table in rows
    ]


# ── Grant SQL generation ──────────────────────────────────────────────


def _qualified(domain: str, table: str) -> str:
    table = table.replace('"', '""')
    if domain == "storage":
        return f'"{STORAGE_SCHEMA}"."{table}"'
    return f'public."{table}"'


def _domain_tables(domain: str, storage_tables: Iterable[str]) -> list[str]:
    if domain == "storage":
        return sorted(storage_tables)
    return sorted(TABLE_DOMAINS[domain])


def grant_statements(
    role: ServiceRole,
    *,
    storage_tables: Iterable[str] = (),
    existing_tables: Iterable[str] | None = None,
) -> list[str]:
    """Idempotent GRANT/REVOKE statements bringing ``role`` to its contract.

    ``existing_tables`` (schema-qualified, lowercase) filters the output to
    relations that actually exist, so provisioning a database that has not
    reached the latest migration does not fail on a missing table.
    """
    present: set[str] | None = None
    if existing_tables is not None:
        present = {t.lower() for t in existing_tables}

    def exists(domain: str, table: str) -> bool:
        if present is None:
            return True
        key = f"{STORAGE_SCHEMA}.{table}" if domain == "storage" else f"public.{table}"
        return key in present

    stmts: list[str] = [
        # Start from zero every run so removing a domain from the contract
        # actually removes the privilege (idempotent convergence, not drift).
        f'REVOKE ALL ON ALL TABLES IN SCHEMA public FROM "{role.name}"',
        f'REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM "{role.name}"',
        f'REVOKE ALL ON SCHEMA public FROM "{role.name}"',
        f'GRANT USAGE ON SCHEMA public TO "{role.name}"',
    ]
    if storage_tables or role.readable & {"storage"}:
        stmts += [
            f'REVOKE ALL ON ALL TABLES IN SCHEMA "{STORAGE_SCHEMA}" FROM "{role.name}"',
            f'REVOKE ALL ON ALL SEQUENCES IN SCHEMA "{STORAGE_SCHEMA}" FROM "{role.name}"',
            f'REVOKE ALL ON SCHEMA "{STORAGE_SCHEMA}" FROM "{role.name}"',
            f'GRANT USAGE ON SCHEMA "{STORAGE_SCHEMA}" TO "{role.name}"',
        ]

    if role.ddl:
        # The migrator — and only the migrator — may create objects.
        stmts.append(f'GRANT CREATE ON SCHEMA public TO "{role.name}"')
        if storage_tables:
            stmts.append(f'GRANT CREATE ON SCHEMA "{STORAGE_SCHEMA}" TO "{role.name}"')

    for domain in sorted(role.write):
        tables = set(_domain_tables(domain, storage_tables))
        if present is not None:
            tables.update(t.split(".", 1)[1] for t in present if domain_of(t) == domain)
        for table in sorted(tables):
            if not exists(domain, table):
                continue
            # Runtime audit writers must not rewrite the migration stamp.
            if role.runtime and table in RUNTIME_READ_ONLY_TABLES:
                verbs = "SELECT"
            elif role.runtime and table in RUNTIME_APPEND_ONLY_TABLES:
                verbs = "SELECT, INSERT"
            elif role.runtime and table in RUNTIME_NON_DELETABLE_TABLES:
                verbs = "SELECT, INSERT, UPDATE"
            else:
                verbs = "SELECT, INSERT, UPDATE, DELETE"
            # REVOKE ALL, which this plan runs first, strips REFERENCES and
            # TRIGGER from the table owner. PostgreSQL then refuses the
            # foreign keys and triggers the migrator has to create. Put those
            # two privileges back on the DDL role only.
            if role.ddl:
                verbs = f"{verbs}, REFERENCES, TRIGGER"
            stmts.append(f"GRANT {verbs} ON {_qualified(domain, table)} " f'TO "{role.name}"')
    for domain in sorted(role.read - role.write):
        tables = set(_domain_tables(domain, storage_tables))
        if present is not None:
            tables.update(t.split(".", 1)[1] for t in present if domain_of(t) == domain)
        for table in sorted(tables):
            if not exists(domain, table):
                continue
            stmts.append(f'GRANT SELECT ON {_qualified(domain, table)} TO "{role.name}"')

    # Sequence rights are added by the provisioner from their owning table,
    # never by granting every writer access to every sequence in a schema.
    # Every connection checks schema readiness, even roles with no audit domain.
    if present is None or "public.alembic_version" in present:
        stmts.append(f'GRANT SELECT ON public.alembic_version TO "{role.name}"')
    for qualified in sorted(role.read_tables):
        if present is None or qualified in present:
            schema, table = qualified.split(".", 1)
            stmts.append(f'GRANT SELECT ON "{schema}"."{table}" TO "{role.name}"')
    for qualified, columns in sorted(role.column_updates.items()):
        if present is not None and qualified not in present:
            continue
        if not columns:
            continue
        schema, table = qualified.split(".", 1)
        names = sql.SQL(", ").join(sql.Identifier(name) for name in sorted(columns))
        stmts.append(
            sql.SQL("GRANT UPDATE ({}) ON {} TO {}")
            .format(names, sql.Identifier(schema, table), sql.Identifier(role.name))
            .as_string()
        )
    return stmts


# ── Runtime connection identity (companion §4.3) ──────────────────────

#: Logical service names that resolve their own DSN. Keys mirror the
#: ``XCELSIOR_POSTGRES_DSN_<SERVICE>`` environment contract.
SERVICE_POOLS = (
    "api",
    "scheduler",
    "reconciler",
    "billing",
    "projector",
    "retrieval",
    "readonly",
    "ssh_gateway",
    "migrator",
)

_DEFAULT_SESSION_TIMEOUTS: Mapping[str, str] = {
    # §4.3: bound every runtime session. Individual control-plane
    # transactions still narrow these further with SET LOCAL.
    "statement_timeout": "30000",
    "lock_timeout": "5000",
    "idle_in_transaction_session_timeout": "60000",
}

#: The scheduler reservation pool is explicitly "small, low timeout, no
#: long queries" (§4.3).
_SERVICE_SESSION_OVERRIDES: Mapping[str, Mapping[str, str]] = {
    "scheduler": {"statement_timeout": "15000", "lock_timeout": "3000"},
    "readonly": {"statement_timeout": "120000", "idle_in_transaction_session_timeout": "30000"},
    # Migrations legitimately run long DDL and must never be killed
    # mid-statement by a pool default.
    "migrator": {
        "statement_timeout": "0",
        "lock_timeout": "0",
        "idle_in_transaction_session_timeout": "0",
    },
}


_service_context: ContextVar[str | None] = ContextVar("xcelsior_database_service", default=None)


def roles_required() -> bool:
    return os.environ.get("XCELSIOR_DB_ROLES_REQUIRED", "0").lower() in {"1", "true", "yes"}


def scoped_service() -> str | None:
    return _service_context.get()


@contextmanager
def service_scope(service: str):
    """Select a separate pool for one task; never SET ROLE on a shared session."""
    if service not in SERVICE_POOLS or not SERVICE_ROLES[service].runtime:
        raise ValueError("invalid runtime database service")
    token = _service_context.set(service)
    try:
        yield
    finally:
        _service_context.reset(token)


def current_service() -> str:
    """The logical service this process is (``XCELSIOR_SERVICE`` or ``api``)."""
    raw = scoped_service() or (os.environ.get("XCELSIOR_SERVICE") or "").strip().lower()
    if roles_required() and raw not in SERVICE_POOLS:
        raise RuntimeError("XCELSIOR_SERVICE must identify a database service in strict role mode")
    return raw if raw in SERVICE_POOLS else "api"


def application_name(service: str | None = None) -> str:
    """``application_name`` stamped on every connection (§4.3)."""
    svc = (service or current_service()).strip().lower()
    explicit = (os.environ.get("XCELSIOR_PG_APPLICATION_NAME") or "").strip()
    if explicit:
        return explicit[:63]
    return f"xcelsior-{svc}"[:63]


def session_options(service: str | None = None) -> str:
    """libpq ``options`` string carrying the §4.3 session timeouts.

    Returned in ``-c key=value`` form so the settings apply to the
    physical session at connect time — they survive pool checkout/return
    and cannot be forgotten by a call site.
    """
    svc = (service or current_service()).strip().lower()
    merged = dict(_DEFAULT_SESSION_TIMEOUTS)
    merged.update(_SERVICE_SESSION_OVERRIDES.get(svc, {}))
    for key in list(merged):
        env_key = f"XCELSIOR_PG_{key.upper()}"
        override = (os.environ.get(env_key) or "").strip()
        if override:
            merged[key] = override
    return " ".join(f"-c {k}={v}" for k, v in sorted(merged.items()))


def service_dsn_env_var(service: str) -> str:
    return f"XCELSIOR_POSTGRES_DSN_{service.strip().upper()}"


def resolve_service_dsn(service: str | None = None, *, fallback: str | None = None) -> str:
    """DSN for ``service``, falling back to the shared application DSN.

    A service uses its dedicated least-privilege role only once an
    operator sets ``XCELSIOR_POSTGRES_DSN_<SERVICE>``. Until then this
    returns the shared DSN unchanged, so provisioning roles is not a
    breaking change for any deployment.
    """
    svc = (service or current_service()).strip().lower()
    if svc not in SERVICE_POOLS:
        raise ValueError("unknown database service")
    specific = (os.environ.get(service_dsn_env_var(svc)) or "").strip()
    if specific:
        return specific
    if roles_required():
        raise RuntimeError(
            f"{service_dsn_env_var(svc)} is required; shared database fallback refused"
        )
    if fallback is not None:
        return fallback
    # The *shared* DSN, never the service-aware one — resolving another
    # service's DSN must not silently inherit this process's override.
    from db import resolve_shared_postgres_dsn

    return resolve_shared_postgres_dsn()


def connection_kwargs(service: str | None = None) -> dict[str, str]:
    """psycopg connect kwargs stamping identity and session limits."""
    svc = (service or current_service()).strip().lower()
    return {
        "application_name": application_name(svc),
        "options": session_options(svc),
    }
