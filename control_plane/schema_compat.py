"""Schema-revision compatibility contract (blueprint §13.8 / ADR-009).

Every control-plane service declares the Alembic revision range it can
run against. Readiness (`/readyz`) must call
:func:`assert_schema_compatible` and fail — refusing traffic — when the
database is outside that range, instead of limping along against a schema
it does not understand.

Most revisions are zero-padded numeric strings (``"001"``…``"061"``).
Non-numeric ids (e.g. hash revisions in the chain) are ordered via the
Alembic script graph so a legitimate head is never rejected as an
"unknown branch".
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import cast

from psycopg import Connection

# The minimum schema this code requires. Raise this alongside code that needs a
# newer schema; the maximum is open-ended until a breaking contract migration
# defines one.
#
# It said "057" — migration 057 completed the Track A expand set — for 59
# revisions after the code moved past it, and the instruction to raise it was
# never followed. The gate therefore certified as compatible every schema from
# 057 upward, including ones missing columns the application writes on its
# money paths:
#
#   095  wallets/payout_ledger/sla_monthly/reservations `_micros` columns
#   116  wallets.low_balance_warned_at, written by `_warn_low_balance`
#   121  agent_api_keys.key_ciphertext, written when a Quick Connect key is minted
#
# A database at, say, 079 passed this check, the service started, and then every
# query naming a `_micros` column raised `UndefinedColumn` inside an
# `except Exception` and rendered as an empty result — no cycle rows written, so
# each job re-billed from its start; the GST threshold computed from 0.0; SLA
# credits never issued. That is the exact class `/readyz` is supposed to refuse
# to serve, reported instead as healthy.
#
# 122 durably enqueues job mutations; without its trigger the controller can
# miss terminal stop intent between recovery scans. The floor is what
# the code *needs*, not where the chain happens to end, and
# `test_schema_floor_covers_what_the_code_uses` derives it so it cannot drift
# silently again.
# 123 also wakes jobs for command outcomes and lease-only authority changes.
# 126 stores attempt callback digests. The new runtime can serve at 126 while
# operators retire the old writers, before 127 removes the obsolete lease table.
# 132 makes historical disposition explicit. Deploy the qualified 126-compatible
# native writers at dfacc879 before 131/132, then deploy this runtime. Historical
# jobs cannot be resumed as a substitute for a new customer admission.
# 134 moves lifecycle authority to the controller-owned native column.
# 137 permits native host action completion without a fabricated job identifier.
# 139 makes Connect mappings available without runtime table creation.
# 140 requires canonical Lightning payment facts and removes two unused
# compatibility columns. Replace every writer/diagnostic reader at that boundary.
# 141 contracts Lightning float/epoch twins after all old writers stop.
# 142 keeps observation session/generation fences independently of retention.
# 143 grants that registry to the runtime roles before they ingest it.
# 144 stores optional customer GST/HST fields and the provider seller
# identity that payout routes query. A database at 143 is missing them.
# 145 stores the Facebook user id on the account and the public deletion
# receipt that /delete-data reads. A database at 144 is missing both.
# 146 gives that receipt a tenant, which the receipt writer now stores.
# 147 imports immutable Stripe compute Prices and stores attempt, meter and
# cycle pricing snapshots plus physical-host scope. Paid launches quote them.
# 148 records queue bids and the database-owned queue-entry time that the
# claim ranks on. A database at 147 cannot claim or audit a paid queue.
# 150 stores the account address and onboarding choices read by profile setup.
# 158 is the Slurm submit ledger and the shadow billing tables. Placement
# counts an open submission against the team cap, and the submitter reads
# that ledger. A database at 157 has the mapping rename and not the ledger.
# 161 records a Quick Connect key's Read / Write / Custom preset, which the
# key's issuer reads. 162 stores agents' permission requests, which the
# approval page and the MCP permission tools read. A database at 160 has
# neither.
# 163 records whether a Slurm placement may be charged, which placement
# writes and the lifecycle task reads. A database at 162 refuses that insert.
# 164 keys users by user_id. Sessions, API keys, MFA, SSH keys, teams,
# notifications, push subscriptions, consent grants and chats are written
# and read by user_id, which a database at 163 does not have.
# 165 records who owns a connector by user id (`oauth_clients.created_by_user_id`),
# which every client lookup now filters and reads by.
# 166 stores each host's GPU identity baseline and verification hold
# (`host_verifications.identity_baseline`, `hold_reason`, `hold_until`), which
# every verification writes. A database at 165 refuses that upsert.
# 167 adds the xcelsior-bench columns to `benchmarks` (`gpu_uuid`,
# `bench_version`, `verification_id`, `verdict`), which verification writes and
# the host-evidence read model reads.
# 168 adds `receipt_emails` and `receipt_email_settings`, which the receipt
# email sweep claims and reads.
# 169 adds `receipt_shares`, which the receipt share routes write and the
# public workload pages read.
# 170 records each GPU's outside use (`host_gpu_devices.outside_processes`,
# `outside_vram_mb`), which every inventory sync writes and placement reads.
# A database at 169 refuses that upsert.
# 171 removes what no serving release reads (the email copies 164 and 165
# kept, their triggers, rows whose user is gone) and drops `NOT NULL` from
# `receipt_shares.owner_id`, which sharing a run no longer writes. A database
# at 170 refuses that insert.
# 172 and 173 add tables only the operator's volume checkpoint tool uses; the
# services never touch them. 174 removes copies nothing reads.
# 175 separates approved single-run inference from reusable endpoints. The
# endpoint listing, scheduler and receipt queries read the new columns.
# 176 records a shared GPU's host workloads (`host_gpu_devices.host_reserved_mb`,
# `host_workload_*`, `owner_busy`, `gpu_draining`), which every inventory sync
# writes and placement reads. A database at 175 refuses that upsert.
# 177 adds the alert ledger (`ops_alerts`), which the bg worker's ledger task
# writes and the metrics collector counts. A database at 176 has no such table.
# 178 lets the ledger hold the synthetic monitor's rows (source `synthetic`),
# which the API's ingest route writes. A database at 177 refuses that insert.
# 179 is data only.
# 180 adds provider balances and withdrawals (`provider_withdrawals`,
# `provider_balance_adjustments`, the `balance` rail on `payout_splits`), which
# the bg worker's payout cycle writes and the earnings routes read. A database
# at 179 has no such tables and refuses a balance row.
# 185 gives every host its owning account; 186 adds `trusted_browsers`, which
# every password sign-in reads. A database at 185 fails every sign-in.
# 187 records when a partner was listed and placed on core
# (`user_profiles.partner_since`, `core_since`); a partner's card number is
# ordered by the first. A database at 186 fails every partner profile read.
# 188 stored each account's new-provider window, which 205 drops.
# 189 records when a trusted browser passed the second factor
# (`trusted_browsers.second_factor_at`), which every sign-in on an account with
# one reads and every "Trust this browser" sign-in writes. A database at 188
# trusts no browser and asks every one for the code.
# 190 lets a `pod_events` level-up record level 1 (one verified GPU racked is a
# pod). A database at 189 refuses the rack change that reaches it.
# 195 keeps `prev_hash`, `metadata`, and `prev_hash_recorded` on
# `events_archive`. Chain verification and the next event on a stream whose
# hot prefix was archived read them. A database at 190 raises UndefinedColumn
# on that check.
# 197 records `serverless_token_ledger.usage_estimated`, which a streamed chat
# charge writes. A database at 195 refuses that insert.
# 199 records `wallets.suspension_reason`, which a deposit reads to decide
# whether a suspended wallet may come back. A database at 197 raises
# UndefinedColumn on that read. The floor is 199 because it is the newer
# of the two.
# 200 adds `attempt_checkpoint_keys`, which every terminal attempt report and
# lease expiry update to erase the attempt's Automatic Resume key. A database
# at 199 raises UndefinedTable there and fails every terminal status report.
# 201 adds `job_attempts.pause_windows`, which every Automatic Resume report
# writes and the meter and wallet slices read. A database at 200 raises
# UndefinedColumn on every meter settlement.
# 202 replaces the single-entry wallet rows with the double-entry ledger
# (`ledger_transactions`, `ledger_postings`, `payment_notices`) and splits the
# wallet balance into credit kinds. Every money writer and reader uses them, so
# a database at 201 fails the first deposit or charge with UndefinedTable.
# 203 adds `job_attempts.suspend_windows` and `billing_cycles.attempt_id`, which
# every GPU slice and meter settlement reads and writes. A database at 202
# raises UndefinedColumn on the first slice.
# 205 drops the new-provider window table 188 added and the cut column of
# `provider_tier_history`: every host pays the one take rate. A tier change writes no cut, so a database at 203 refuses it (the
# column is NOT NULL).
# 209 protects launch approval and consumption, including previously approved plans.
# 212 adds the price book tables the background worker's daily publish reads
# and writes; a database at 211 fails that task with UndefinedTable.
# 213 adds the rental's write-once rate columns on `job_attempts`, which every
# placement writes and every meter, slice and settlement reads. A database at
# 212 raises UndefinedColumn on the first placement.
# 215 adds `hosts.payout_floor_micros`, the host's private payout floor, which
# the fleet snapshot, every placement and every listing read. A database at
# 214 raises UndefinedColumn on the first scheduler pass.
# 216 adds `pricing_configs.stopped_lock_s` and `restart_quotes`, which every
# start and every placement of a later run read (the 7-day rate lock).
# 217 adds `pricing_configs.disk_storage_rate_micros` and `instance_disks`,
# which the billing cycle, every stop and every terminate read.
# 218 adds `wallets.zero_since` and `zero_balance_hold_steps`, which storage
# billing and the zero-balance hold sweep read.
# 219 adds `disk_stores`, which every stopped report and every start read.
# 220 adds the platform ledger (`platform_ledger_transactions`,
# `platform_ledger_postings`) and `provider_balances`, which every accrual,
# withdrawal, deduction and balance read writes or reads. A database at 219
# raises UndefinedTable on the first payout cycle.
# 221 adds the take to the pricing config (`pricing_configs.take_rate_bp`,
# `take_ladder_on`, `take_ladder_json`) and the switch and level a run's take
# was decided with (`job_attempts.take_ladder_on`, `take_level`), which every
# placement, floor check, host listing and price book read writes or reads.
# 222 adds `host_events` and `host_setup_sessions`: the agent's verify report,
# the host panel, the installer's step reports and the retention task write
# or read them. A database at 221 raises UndefinedTable on the first report.
# 223 adds `support_tickets` and `support_ticket_messages`, which the help page,
# the host panel's "Report a problem" and the admin queue read and write.
# 224 adds the payout terms, the zero-balance hold, the volume rate, the
# smallest top-up and the failure credit to the pricing config, and the config
# a withdrawal, an earning and a hold step was decided under, which every
# reader of those settings and every withdrawal, accrual and hold reads or
# writes. A database at 223 raises UndefinedColumn on the first price book read.
# 225 adds `take_change_notices`, which the task that tells hosts of a take
# change reads and writes.
REQUIRED_MIN_REVISION = "225"
REQUIRED_MAX_REVISION: str | None = None


class SchemaIncompatibleError(RuntimeError):
    """Database revision is outside this service's supported range."""


@dataclass(frozen=True)
class SchemaCompat:
    current: str | None
    minimum: str
    maximum: str | None
    compatible: bool
    reason: str


def _revision_ord(revision: str) -> int | None:
    """Numeric order for zero-padded revision ids; None for hash ids."""
    try:
        return int(revision, 10)
    except (TypeError, ValueError):
        return None


@lru_cache(maxsize=1)
def _alembic_script():
    """Load the project's Alembic ScriptDirectory (once per process)."""
    try:
        from alembic.config import Config
        from alembic.script import ScriptDirectory
    except ImportError:  # pragma: no cover
        return None
    root = Path(__file__).resolve().parent.parent
    ini = root / "alembic.ini"
    if not ini.is_file():
        return None
    try:
        return ScriptDirectory.from_config(Config(str(ini)))
    except Exception:  # pragma: no cover
        return None


def _revision_at_least(current: str, minimum: str) -> bool | None:
    """True if ``current`` is ``minimum`` or a descendant in the Alembic graph.

    Returns None when the graph cannot be consulted (missing alembic
    package / config) so the caller can fall back to numeric-only logic.
    """
    if current == minimum:
        return True
    script = _alembic_script()
    if script is None:
        return None
    try:
        # walk from current toward base; if we see minimum, current >= min.
        for rev in script.walk_revisions(base="base", head=current):
            if rev.revision == minimum:
                return True
        return False
    except Exception:
        return None


def _revision_at_most(current: str, maximum: str) -> bool | None:
    """True if ``current`` is ``maximum`` or an ancestor of ``maximum``."""
    if current == maximum:
        return True
    script = _alembic_script()
    if script is None:
        return None
    try:
        for rev in script.walk_revisions(base="base", head=maximum):
            if rev.revision == current:
                return True
        return False
    except Exception:
        return None


def configured_range() -> tuple[str, str | None]:
    """Supported range, env-overridable per §30 for staged deploys."""
    minimum = os.environ.get("XCELSIOR_DB_SCHEMA_MIN_REVISION", REQUIRED_MIN_REVISION)
    maximum = os.environ.get("XCELSIOR_DB_SCHEMA_MAX_REVISION") or REQUIRED_MAX_REVISION
    supported = _revision_at_least(minimum, REQUIRED_MIN_REVISION)
    if supported is None:
        configured, required = _revision_ord(minimum), _revision_ord(REQUIRED_MIN_REVISION)
        supported = configured is not None and required is not None and configured >= required
    if not supported:
        raise SchemaIncompatibleError(
            "configured schema minimum cannot lower the runtime's required revision "
            f"{REQUIRED_MIN_REVISION}"
        )
    return minimum, maximum


def current_revision(conn: Connection) -> str | None:
    """The database's Alembic head, or None if migrations never ran."""
    exists = conn.execute("SELECT to_regclass('alembic_version')").fetchone()
    if exists is None or exists[0] is None:
        return None
    row = conn.execute("SELECT version_num FROM alembic_version").fetchone()
    if row is None:
        return None
    # Pool row_factory may yield tuples or dicts; normalize either shape.
    if isinstance(row, dict):
        return str(cast("dict[str, object]", row)["version_num"])
    return str(row[0])


def check_schema_compatible(conn: Connection) -> SchemaCompat:
    minimum, maximum = configured_range()
    current = current_revision(conn)
    if current is None:
        return SchemaCompat(
            current,
            minimum,
            maximum,
            False,
            "alembic_version missing or empty — migrations have not run",
        )

    cur_ord = _revision_ord(current)
    min_ord = _revision_ord(minimum)

    # Prefer numeric compare when both sides are numeric (fast path).
    if cur_ord is not None and min_ord is not None:
        if cur_ord < min_ord:
            return SchemaCompat(
                current,
                minimum,
                maximum,
                False,
                f"database at {current}, service requires >= {minimum} — "
                "run alembic upgrade before deploying this build",
            )
    else:
        # Hash / mixed revisions: walk the Alembic graph.
        at_least = _revision_at_least(current, minimum)
        if at_least is False:
            return SchemaCompat(
                current,
                minimum,
                maximum,
                False,
                f"database at {current}, service requires >= {minimum} — "
                "run alembic upgrade before deploying this build",
            )
        if at_least is None and (cur_ord is None or min_ord is None):
            return SchemaCompat(
                current,
                minimum,
                maximum,
                False,
                f"non-numeric revision (current={current!r}, min={minimum!r}) "
                "and Alembic graph unavailable — unknown migration branch",
            )

    if maximum is not None:
        max_ord = _revision_ord(maximum)
        if cur_ord is not None and max_ord is not None:
            if cur_ord > max_ord:
                return SchemaCompat(
                    current,
                    minimum,
                    maximum,
                    False,
                    f"database at {current} exceeds supported maximum {maximum} — "
                    "deploy newer service binaries first",
                )
        else:
            at_most = _revision_at_most(current, maximum)
            if at_most is False:
                return SchemaCompat(
                    current,
                    minimum,
                    maximum,
                    False,
                    f"database at {current} exceeds supported maximum {maximum} — "
                    "deploy newer service binaries first",
                )
            if at_most is None and (cur_ord is None or max_ord is None):
                return SchemaCompat(
                    current,
                    minimum,
                    maximum,
                    False,
                    f"non-numeric revision (current={current!r}, max={maximum!r}) "
                    "and Alembic graph unavailable — unknown migration branch",
                )

    return SchemaCompat(current, minimum, maximum, True, "compatible")


def assert_schema_compatible(conn: Connection) -> SchemaCompat:
    """Readiness-check form: raise on incompatibility, return details."""
    compat = check_schema_compatible(conn)
    if not compat.compatible:
        raise SchemaIncompatibleError(compat.reason)
    return compat
