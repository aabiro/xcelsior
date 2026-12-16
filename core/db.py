# Xcelsior Database Abstraction Layer
# Supports SQLite (dev/default) and PostgreSQL (production).
# Implements expand/contract dual-write migration pattern.
#
# Architecture follows REPORT_EXCELSIOR_TECHNICAL_FINAL.md:
#   - psycopg3 for Postgres (native SQLAlchemy 2.0+ integration)
#   - JSONB + GIN indexing for flexible payloads
#   - Dual-write for zero-downtime migration
#   - Feature-flagged read/write switching

import os

# Auto-load .env file (must be before any os.environ reads) — except under the
# test suite. `.env` is the developer's own config, and it holds real
# credentials; loaded here, it silently filled every variable `.env.test` did
# not set, so tests passed or failed by whose machine ran them, and could reach
# live services with live keys. conftest sets XCELSIOR_SKIP_DOTENV before
# anything imports this module.
from dotenv import load_dotenv

if not os.environ.get("XCELSIOR_SKIP_DOTENV"):
    load_dotenv()

import json
import logging
import os
import sqlite3
import threading
import time
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, cast

from oauth_delegation import assert_delegable  # scope-write guard, see #16

log = logging.getLogger("xcelsior")

# ── Configuration ─────────────────────────────────────────────────────

DEFAULT_DB_FILE = os.path.join(os.path.dirname(__file__), "xcelsior.db")

# Database backend: "sqlite", "postgres", or "dual" (dual-write migration mode)
DB_BACKEND = os.environ.get("XCELSIOR_DB_BACKEND", "postgres").lower()


_DEFAULT_POSTGRES_DSN = "postgresql://xcelsior:xcelsior@localhost:5432/xcelsior"


def resolve_shared_postgres_dsn() -> str:
    """The shared application DSN, ignoring any per-service override.

    This is the fallback every service uses until an operator cuts it
    over to its own least-privilege role (companion §4.2).
    """
    return (
        os.environ.get("XCELSIOR_POSTGRES_DSN")
        or os.environ.get("XCELSIOR_PG_DSN")
        or os.environ.get("DATABASE_URL")
        or _DEFAULT_POSTGRES_DSN
    )


def resolve_postgres_dsn() -> str:
    """Postgres DSN for this process.

    Resolution order (data-architecture companion §4.2/§4.3):

    1. ``XCELSIOR_POSTGRES_DSN_<SERVICE>`` for the logical service this
       process declares via ``XCELSIOR_SERVICE`` — this is how a service
       is cut over to its own least-privilege role. Unset by default, so
       provisioning roles never changes behaviour on its own.
    2. the shared application DSN (``XCELSIOR_POSTGRES_DSN`` / legacy
       ``XCELSIOR_PG_DSN`` / ``DATABASE_URL``).
    """
    from control_plane.db_roles import resolve_service_dsn

    return resolve_service_dsn(fallback=resolve_shared_postgres_dsn())


# PostgreSQL connection string (used when backend is "postgres" or "dual")
POSTGRES_DSN = resolve_postgres_dsn()

# During dual-write, which DB to read from: "sqlite" or "postgres"
DUAL_READ_FROM = os.environ.get("XCELSIOR_DUAL_READ_FROM", "sqlite").lower()

# Connection pool settings (Postgres)
PG_POOL_SIZE = int(os.environ.get("XCELSIOR_PG_POOL_SIZE", "20"))
PG_MAX_OVERFLOW = int(os.environ.get("XCELSIOR_PG_MAX_OVERFLOW", "10"))


def _db_path():
    return os.environ.get("XCELSIOR_DB_PATH", DEFAULT_DB_FILE)


# ── SQLite Backend ────────────────────────────────────────────────────


def _ensure_sqlite_tables(conn):
    """Ensure all scheduler persistence tables and indexes exist in SQLite."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS state " "(namespace TEXT PRIMARY KEY, payload TEXT NOT NULL)"
    )
    conn.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            priority INTEGER NOT NULL,
            submitted_at REAL NOT NULL,
            host_id TEXT,
            payload TEXT NOT NULL
        )
        """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS hosts (
            host_id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            registered_at REAL NOT NULL,
            payload TEXT NOT NULL
        )
        """)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_jobs_queue "
        "ON jobs(status, priority DESC, submitted_at ASC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_hosts_status " "ON hosts(status, registered_at ASC)"
    )


@contextmanager
def sqlite_connection():
    """SQLite connection with WAL mode enabled."""
    conn = sqlite3.connect(_db_path(), timeout=30, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    _ensure_sqlite_tables(conn)
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def sqlite_transaction():
    """Execute a mutation in a single SQLite write transaction."""
    with sqlite_connection() as conn:
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise


# ── PostgreSQL Backend ────────────────────────────────────────────────

_pg_pool: Any = None
_pg_pool_lock = threading.Lock()
_scoped_pg_pools: dict[tuple[str, str, bool], Any] = {}
_pg_pool_identity: tuple[str, str, bool] | None = None


def _get_pg_pool() -> Any:
    """Lazy-initialize PostgreSQL connection pool using psycopg3.

    Retries with exponential backoff if PG is temporarily unavailable
    (up to 5 attempts: 1s, 2s, 4s, 8s, 16s).
    """
    global _pg_pool, _pg_pool_identity
    from control_plane.db_roles import current_service, scoped_service, roles_required

    service = current_service()
    scoped = scoped_service() is not None
    pool_key = (service, resolve_postgres_dsn(), roles_required())
    if not scoped and _pg_pool is not None and pool_key[2] and _pg_pool_identity != pool_key:
        raise RuntimeError(
            "database identity configuration changed; restart required before pool reuse"
        )
    if scoped and pool_key in _scoped_pg_pools:
        return _scoped_pg_pools[pool_key]
    if not scoped and _pg_pool is not None:
        return _pg_pool

    with _pg_pool_lock:
        if scoped and pool_key in _scoped_pg_pools:
            return _scoped_pg_pools[pool_key]
        if not scoped and _pg_pool is not None:
            return _pg_pool

        try:
            from psycopg_pool import ConnectionPool
        except ImportError:
            log.error(
                "psycopg or psycopg_pool not installed. "
                "Install with: pip install 'psycopg[binary]' psycopg_pool"
            )
            raise

        max_attempts = 5

        # Reset hook — runs when a connection is RETURNED to the pool.
        # Many call sites mutate ``conn.row_factory = dict_row`` directly
        # (legacy pattern used in 20+ places). Without a reset hook, the
        # next caller to check out that same connection inherits
        # ``dict_row`` silently and code that expects ``row[0]`` crashes
        # with ``KeyError: 0``. This reset restores the default tuple
        # factory so every checkout starts clean.
        def _reset_conn(_conn):
            try:
                from psycopg.rows import tuple_row

                _conn.row_factory = tuple_row
            except Exception:
                pass

        for attempt in range(1, max_attempts + 1):
            try:
                # Re-read DSN at pool init (conftest may set vars after import).
                dsn = resolve_postgres_dsn()
                # Companion §4.3: every physical session carries this
                # service's application_name and bounded statement /
                # lock / idle-in-transaction timeouts. Applied as libpq
                # connect options so they hold for the life of the
                # session and cannot be forgotten by a call site.
                conn_kwargs: dict[str, Any] = {"autocommit": False}
                from control_plane.db_roles import connection_kwargs, roles_required

                conn_kwargs.update(connection_kwargs(service))
                pool = ConnectionPool(
                    dsn,
                    open=True,
                    min_size=1 if scoped else 2,
                    max_size=min(PG_POOL_SIZE, 4) if scoped else PG_POOL_SIZE,
                    max_idle=PG_MAX_OVERFLOW,
                    kwargs=conn_kwargs,
                    reset=_reset_conn,
                )
                # Verify the pool can actually connect
                with pool.connection() as conn:
                    if roles_required():
                        from control_plane.db_role_audit import require_runtime_role

                        require_runtime_role(conn, service)
                    _ensure_pg_tables(conn)
                    conn.commit()

                if scoped:
                    _scoped_pg_pools[pool_key] = pool
                else:
                    _pg_pool = pool
                    _pg_pool_identity = pool_key
                log.info(
                    "PostgreSQL connection pool initialized (size=%d, max_idle=%d)",
                    PG_POOL_SIZE,
                    PG_MAX_OVERFLOW,
                )
                return pool
            except Exception as e:
                if "pool" in locals():
                    pool.close()
                if isinstance(e, RuntimeError):
                    raise
                if attempt == max_attempts:
                    log.error(
                        "Failed to connect to PostgreSQL after %d attempts: %s",
                        max_attempts,
                        e,
                    )
                    raise
                delay = 2 ** (attempt - 1)  # 1s, 2s, 4s, 8s
                log.warning(
                    "PostgreSQL connection attempt %d/%d failed: %s — retrying in %ds",
                    attempt,
                    max_attempts,
                    e,
                    delay,
                )
                time.sleep(delay)

    raise RuntimeError("PostgreSQL pool initialization exited retry loop unexpectedly")


def _pg_schema_is_migrated(conn) -> bool:
    """True when Alembic has stamped a revision on this database.

    Production schema authority is Alembic only. Runtime ensure
    paths use this to stay seed-only (or no-op) on migrated DBs.
    """
    cur = conn.cursor()
    try:
        cur.execute("SELECT to_regclass('public.alembic_version')")
        reg = cur.fetchone()
        reg_value = (
            next(iter(reg.values()), None)
            if isinstance(reg, Mapping)
            else (reg[0] if reg is not None else None)
        )
        if reg_value is None:
            return False
        cur.execute("SELECT version_num FROM alembic_version LIMIT 1")
        row = cur.fetchone()
        if row is None:
            return False
        version = row.get("version_num") if isinstance(row, Mapping) else row[0]
        return bool(version)
    except Exception:
        return False


def _ensure_pg_tables(conn):
    """Startup check: refuse an unmigrated database; never write schema or data.

    Schema evolution is owned by Alembic (residual ensure-only objects
    live in migration 061). Compute prices have one writer, the Stripe
    catalog import (``api/scripts/import_compute_catalog.py::import_catalog``,
    run by ``run_db_migrations.py --import-compute-catalog`` at deploy), so
    startup writes no ``gpu_pricing`` rows. On an unmigrated database this
    refuses to invent schema and logs — operators must run
    ``alembic upgrade head`` or ``scripts/bootstrap_pg_from_empty.sh``.
    """
    from control_plane.db_roles import current_service, roles_required, service_dsn_env_var

    dedicated = roles_required() or bool(os.environ.get(service_dsn_env_var(current_service())))
    if not _pg_schema_is_migrated(conn):
        if dedicated:
            raise RuntimeError("database schema is not migrated; runtime bootstrap refused")
        log.error(
            "PostgreSQL schema is not Alembic-managed (alembic_version "
            "missing/empty). Runtime CREATE/ALTER is disabled  — "
            "run scripts/bootstrap_pg_from_empty.sh or alembic upgrade head."
        )


@contextmanager
def pg_connection():
    """PostgreSQL connection from pool."""
    pool = _get_pg_pool()
    with pool.connection() as conn:
        yield conn


@contextmanager
def pg_transaction():
    """PostgreSQL transactional block."""
    pool = _get_pg_pool()
    with pool.connection() as conn:
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


# ── Unified Interface ─────────────────────────────────────────────────

#: Job fields that are columns, laid over the payload by every Postgres reader
#: so a caller always sees the column. ``priority``, ``submitted_at`` and
#: ``pricing_mode`` were read from the payload's copy until 171; the queue
#: orders by the columns and settlement charges by ``pricing_mode``, so a copy
#: that drifted would have queued and billed one job two ways.
_JOB_COLUMN_OVERLAY = (
    "'job_id',job_id,'owner',owner_id,'owner_id',owner_id,"
    "'tenant_id',tenant_id,'team_id',team_id,'status',status,'host_id',host_id,"
    "'phase',phase,'desired_state',desired_state,'error_message',error_message,"
    "'exit_code',exit_code,'wallet_hold_id',wallet_hold_id,"
    "'priority',priority,'submitted_at',submitted_at,'pricing_mode',pricing_mode"
)

#: Keys ``upsert_job`` keeps out of a Postgres payload because a column holds
#: them. A copy in the payload is a second value nothing reads, and the release
#: before 171 read the copy, not the column; 174 strips the copies it left.
_JOB_COLUMN_ONLY = frozenset(
    {
        "owner",
        "owner_id",
        "tenant_id",
        "team_id",
        "priority",
        "submitted_at",
        "pricing_mode",
        "wallet_hold_id",
    }
)


class DatabaseOps:
    """Unified database operations that work across SQLite and PostgreSQL."""

    @staticmethod
    def decode_payload(payload) -> Any:
        """Decode a JSON payload from either backend."""
        if payload is None:
            return None
        if isinstance(payload, (dict, list)):
            return payload  # Already decoded (psycopg3 JSONB auto-decodes)
        try:
            return json.loads(payload)
        except (TypeError, json.JSONDecodeError):
            return None

    @staticmethod
    def encode_payload(data):
        """Encode data for storage. Returns JSON string for SQLite, dict for Postgres."""
        if isinstance(data, str):
            return data
        return json.dumps(data)

    @staticmethod
    def replay_job_admission(conn, job_id, admission_request):
        """Return an exact recorded request without recomputing server policy.

        Locking serializes a retry with lifecycle writers. Missing request
        evidence cannot be reconstructed from mutable observations.
        """
        from control_plane.job_specs import validate_execution_spec

        row = conn.execute(
            "SELECT spec,spec_hash FROM jobs WHERE job_id=%s FOR UPDATE", (job_id,)
        ).fetchone()
        if row is None:
            return None
        spec, digest = (row["spec"], row["spec_hash"]) if isinstance(row, dict) else row
        validate_execution_spec(spec, digest)
        if spec.get("admission_request") != admission_request:
            raise ValueError("job id already admitted with a different execution spec or request")
        return DatabaseOps.get_job(conn, job_id, backend="postgres")

    @staticmethod
    def upsert_job(conn, job, backend="sqlite", *, admission_spec=None, admission_request=None):
        """Persist observations; only explicit admission may freeze authority.

        ``admission_spec`` marks a submission, whose retry must leave an
        existing job untouched. Ordinary status writers preserve its spec.
        """
        job_id = str(job.get("job_id", "")).strip()
        if admission_request is not None and admission_spec is None:
            raise ValueError("admission request requires an approved launch spec")
        if not job_id:
            log.error(
                "upsert_job refused: missing job_id (status=%r) — "
                "caller must set job_id from the jobs PK",
                job.get("status") if isinstance(job, dict) else None,
            )
            raise ValueError("upsert_job requires job_id")

        status = str(job.get("status") or "queued")
        priority = int(job.get("priority", 0) or 0)
        submitted_at = float(job.get("submitted_at", time.time()) or time.time())
        host_id = job.get("host_id")
        from control_plane.contracts import FINISHED_JOB_STATUSES, require_job_pricing_mode

        # A job that can still run is on demand; a finished one keeps the mode
        # it ran under (the jobs table CHECK holds the same rule).
        pricing_mode = (
            str(job.get("pricing_mode") or "on_demand").strip().lower()
            if status in FINISHED_JOB_STATUSES
            else require_job_pricing_mode(job.get("pricing_mode"))
        )
        # Validated at the API boundary (`host_key_fingerprint.parse_...`); this
        # only carries it. A value that never passed that boundary cannot reach
        # here, because nothing else writes the key into the job dict.
        host_key_fingerprint = job.get("host_key_fingerprint") or None

        if backend == "postgres":
            from psycopg.types.json import Jsonb
            from control_plane.job_specs import (
                canonical_spec_hash,
                make_execution_spec,
                validate_execution_spec,
            )
            from control_plane.state import initial_desired_state, job_phase

            execution_spec = (
                make_execution_spec(
                    job, launch_spec=admission_spec, admission_request=admission_request
                )
                if admission_spec is not None
                else None
            )
            execution_hash = (
                canonical_spec_hash(execution_spec) if execution_spec is not None else None
            )
            phase = job_phase(status)
            # **A key the dict does not carry leaves its column alone.** The
            # payload no longer holds a copy of these (174), so a dict built
            # without them is not a request to queue the job now at priority 0
            # on demand. Defaults still apply to a new row.
            kept = {c for c in ("priority", "submitted_at", "pricing_mode") if job.get(c) is None}

            def incoming(column: str) -> str:
                return f"jobs.{column}" if column in kept else f"EXCLUDED.{column}"

            conflict = (
                "DO NOTHING"
                if admission_spec is not None
                else f"""DO UPDATE SET
                    phase = CASE WHEN jobs.status IS DISTINCT FROM EXCLUDED.status
                        THEN EXCLUDED.phase ELSE jobs.phase END,
                    desired_state = CASE
                        WHEN jobs.status IS NOT DISTINCT FROM EXCLUDED.status
                            THEN jobs.desired_state
                        WHEN EXCLUDED.status IN ('stopping','stopped','paused','cancelled','terminated')
                            THEN 'stopped'
                        WHEN EXCLUDED.phase='pending' THEN 'running'
                        ELSE jobs.desired_state END,
                    effective_priority = CASE
                        WHEN jobs.priority IS DISTINCT FROM {incoming("priority")}
                        THEN {incoming("priority")} ELSE jobs.effective_priority END,
                    queued_at = CASE WHEN EXCLUDED.phase='pending'
                        AND (jobs.status IS DISTINCT FROM EXCLUDED.status
                             OR jobs.submitted_at IS DISTINCT FROM {incoming("submitted_at")})
                        THEN EXCLUDED.queued_at ELSE jobs.queued_at END,
                    status = EXCLUDED.status,
                    priority = {incoming("priority")},
                    submitted_at = {incoming("submitted_at")},
                    host_id = EXCLUDED.host_id,
                    pricing_mode = {incoming("pricing_mode")},
                    -- Fingerprint and host assignment always move together.
                    host_key_fingerprint = EXCLUDED.host_key_fingerprint,
                    payload = EXCLUDED.payload,
                    owner_id = COALESCE(jobs.owner_id, EXCLUDED.owner_id),
                    tenant_id = COALESCE(jobs.tenant_id, EXCLUDED.tenant_id),
                    team_id = COALESCE(jobs.team_id, EXCLUDED.team_id),
                    updated_at = clock_timestamp()
            """
            )
            result = conn.execute(
                f"""
                INSERT INTO jobs(
                    job_id, status, priority, submitted_at, host_id,
                    pricing_mode, host_key_fingerprint, payload,
                    owner_id, tenant_id, team_id, updated_at, spec, spec_hash,
                    phase, desired_state, effective_priority, queued_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, clock_timestamp(), %s, %s,
                        %s, %s, %s, CASE WHEN %s THEN to_timestamp(%s) ELSE NULL END)
                ON CONFLICT(job_id) {conflict}
                """,
                (
                    job_id,
                    status,
                    priority,
                    submitted_at,
                    host_id,
                    pricing_mode,
                    host_key_fingerprint,
                    Jsonb({k: v for k, v in job.items() if k not in _JOB_COLUMN_ONLY}),
                    job.get("owner_id") or job.get("owner") or None,
                    job.get("tenant_id") or job.get("owner_id") or job.get("owner") or None,
                    job.get("team_id") or None,
                    Jsonb(execution_spec) if execution_spec is not None else None,
                    execution_hash,
                    phase,
                    initial_desired_state(status),
                    priority,
                    phase == "pending",
                    submitted_at,
                ),
            )
            if admission_spec is not None:
                if result.rowcount == 0:
                    if admission_request is not None:
                        replay = DatabaseOps.replay_job_admission(conn, job_id, admission_request)
                        if replay is None:
                            raise ValueError("existing job admission is no longer present")
                        return replay
                    row = conn.execute(
                        "SELECT spec,spec_hash FROM jobs WHERE job_id=%s FOR UPDATE", (job_id,)
                    ).fetchone()
                    if row is None:
                        raise ValueError("existing job admission is no longer present")
                    existing_spec, existing_hash = (
                        (row["spec"], row["spec_hash"]) if isinstance(row, dict) else row
                    )
                    validate_execution_spec(existing_spec, existing_hash)
                    if existing_hash != execution_hash:
                        raise ValueError("job id already admitted with a different execution spec")
                    return DatabaseOps.get_job(conn, job_id, backend=backend)
                return job
        else:
            conn.execute(
                """
                INSERT INTO jobs(job_id, status, priority, submitted_at, host_id, payload)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status = excluded.status,
                    priority = excluded.priority,
                    submitted_at = excluded.submitted_at,
                    host_id = excluded.host_id,
                    payload = excluded.payload
                """,
                (job_id, status, priority, submitted_at, host_id, json.dumps(job)),
            )

    @staticmethod
    def upsert_host(conn, host, backend="sqlite"):
        """Upsert a host record."""
        host_id = str(host.get("host_id", "")).strip()
        if not host_id:
            return

        status = str(host.get("status") or "active")
        registered_at = float(host.get("registered_at", time.time()) or time.time())

        # A host's price is its GPU model's published rate, read when the host
        # is shown; nothing a host or a caller sends is stored as one.
        from host_metadata import HOST_PRICE_KEYS

        host = {k: v for k, v in host.items() if k not in HOST_PRICE_KEYS}

        if backend == "postgres":
            from psycopg.types.json import Jsonb
            from control_plane.state import host_states

            # Registration and inventory cannot confer operator admission.
            # The conflict arm uses the locked row's current authority, never
            # the caller's (possibly stale or forged) compatibility payload.
            administrative, availability = host_states(status, "pending")
            payload = {
                k: v
                for k, v in host.items()
                if k
                not in {
                    "owner",
                    "owner_id",
                    "owner_user_id",
                    "tenant_id",
                    "provider_id",
                    "user_id",
                    "location_confirmed_at",
                    "location_confirmed_by",
                }
            }
            payload.update(
                admitted=False,
                admission_state="pending",
                admission_version=0,
                admission_decision_id=None,
            )

            conn.execute(
                """
                INSERT INTO hosts(host_id, status, registered_at, payload, owner_user_id,
                                  owner_id, tenant_id, provider_id, region, country, province, capabilities,
                                  administrative_state, availability_state)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, COALESCE(%s::jsonb,'{}'::jsonb),
                        %s, %s)
                ON CONFLICT(host_id) DO UPDATE SET
                    -- owner_user_id is not here: the INSERT sets it, and only an
                    -- operator changes it (migration 185).
                    status = CASE WHEN hosts.administrative_state IN ('draining','disabled')
                        THEN hosts.administrative_state ELSE EXCLUDED.status END,
                    registered_at = EXCLUDED.registered_at,
                    payload = EXCLUDED.payload || jsonb_build_object(
                        'status', CASE WHEN hosts.administrative_state IN ('draining','disabled')
                            THEN hosts.administrative_state ELSE EXCLUDED.status END,
                        'admitted', hosts.admission_state='admitted',
                        'admission_state', hosts.admission_state,
                        'admission_version', hosts.admission_version,
                        'admission_decision_id', hosts.admission_decision_id)
                        || CASE WHEN hosts.payload ? 'location_confirmed_at'
                            THEN jsonb_build_object(
                                'country', hosts.country, 'province', hosts.province,
                                'region', hosts.region,
                                'location_confirmed_at', hosts.payload->'location_confirmed_at',
                                'location_confirmed_by', hosts.payload->'location_confirmed_by')
                            ELSE '{}'::jsonb END
                        || CASE WHEN hosts.payload ? 'draining_since'
                            THEN jsonb_build_object('draining_since', hosts.payload->'draining_since')
                            ELSE '{}'::jsonb END,
                    administrative_state = CASE
                        WHEN hosts.administrative_state IN ('draining','disabled')
                            THEN hosts.administrative_state
                        WHEN EXCLUDED.status='disabled' THEN 'disabled'
                        WHEN hosts.admission_state='admitted' AND EXCLUDED.status='draining'
                            THEN 'draining'
                        WHEN hosts.admission_state='admitted' THEN 'admitted'
                        ELSE 'pending' END,
                    availability_state = CASE
                        WHEN EXCLUDED.status='dead' THEN 'not_ready'
                        WHEN hosts.administrative_state IN ('draining','disabled') THEN 'unknown'
                        WHEN hosts.observation_session_id IS NOT NULL THEN hosts.availability_state
                        WHEN EXCLUDED.status='active' THEN 'ready' ELSE 'unknown' END,
                    owner_id = COALESCE(hosts.owner_id, EXCLUDED.owner_id),
                    tenant_id = COALESCE(hosts.tenant_id, EXCLUDED.tenant_id),
                    provider_id = COALESCE(hosts.provider_id, EXCLUDED.provider_id),
                    region = CASE WHEN hosts.payload ? 'location_confirmed_at' THEN hosts.region ELSE COALESCE(EXCLUDED.region, hosts.region) END,
                    country = CASE WHEN hosts.payload ? 'location_confirmed_at' THEN hosts.country ELSE COALESCE(EXCLUDED.country, hosts.country) END,
                    province = CASE WHEN hosts.payload ? 'location_confirmed_at' THEN hosts.province ELSE COALESCE(EXCLUDED.province, hosts.province) END,
                    -- Merge, never replace: the heartbeat and the native
                    -- observation each report their own keys, explicitly true
                    -- or false. Replacing let each erase the other's, so
                    -- gpu_uuid_binding flapped and paid work was refused.
                    capabilities = CASE WHEN %s THEN hosts.capabilities || EXCLUDED.capabilities
                        ELSE hosts.capabilities END
                """,
                (
                    host_id,
                    status,
                    registered_at,
                    Jsonb(payload),
                    host.get("owner_user_id") or None,
                    host.get("owner_id") or host.get("owner") or None,
                    host.get("tenant_id") or host.get("owner_id") or host.get("owner") or None,
                    host.get("provider_id") or None,
                    host.get("region") or None,
                    host.get("country") or None,
                    host.get("province") or None,
                    (
                        Jsonb(host["capabilities"])
                        if isinstance(host.get("capabilities"), dict)
                        else None
                    ),
                    administrative,
                    availability,
                    isinstance(host.get("capabilities"), dict),
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO hosts(host_id, status, registered_at, payload)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(host_id) DO UPDATE SET
                    status = excluded.status,
                    registered_at = excluded.registered_at,
                    payload = excluded.payload
                """,
                (host_id, status, registered_at, json.dumps(host)),
            )

    @staticmethod
    def get_job(conn, job_id, backend="sqlite"):
        """Fetch a single job by ID.

        Indexed ``status`` and ``host_id`` columns are authoritative when they
        diverge from the JSONB payload (legacy reaper SQL, partial migrations).
        So is ``wallet_hold_id``: billing and settlement set and clear the
        column alone, so the payload's copy is whatever the job held when it
        was last saved. So are ``priority``, ``submitted_at`` and
        ``pricing_mode`` (see ``_JOB_COLUMN_OVERLAY``). ``updated_at`` is not
        overlaid: the payload's is the last status transition (the reaper's
        clock), the column's the last write of any kind, which are different
        facts.
        """
        ph = "%s" if backend == "postgres" else "?"
        if backend == "postgres":
            row = conn.execute(
                f"SELECT payload || jsonb_build_object({_JOB_COLUMN_OVERLAY},"
                "'version',version) AS payload FROM jobs WHERE job_id=%s",
                (job_id,),
            ).fetchone()
            if row is None:
                return None
            return DatabaseOps.decode_payload(row["payload"] if isinstance(row, dict) else row[0])
        row = conn.execute(
            f"SELECT status, host_id, payload FROM jobs WHERE job_id = {ph}",
            (job_id,),
        ).fetchone()
        if not row:
            return None
        if isinstance(row, dict):
            col_status = row.get("status")
            col_host_id = row.get("host_id")
            payload = row.get("payload")
        else:
            col_status, col_host_id, payload = row[0], row[1], row[2]
        job = DatabaseOps.decode_payload(payload)
        if not isinstance(job, dict):
            return job
        # PK is column authority — payload may omit job_id (billing fixtures,
        # partial writers). Without this, upsert_job silently no-ops.
        job["job_id"] = str(job_id)
        if col_status and job.get("status") != col_status:
            job["status"] = col_status
        # Indexed host_id column wins; NULL clears stale payload after reaper/unassign.
        if col_host_id:
            job["host_id"] = col_host_id
        else:
            job["host_id"] = None
        return job

    @staticmethod
    def get_host(conn, host_id, backend="sqlite"):
        """Fetch a single host by ID."""
        if backend == "postgres":
            row = conn.execute(
                "SELECT payload || jsonb_build_object('host_id',host_id,'status',status,"
                "'owner',owner_id,'owner_id',owner_id,'owner_user_id',owner_user_id,"
                "'tenant_id',tenant_id,'provider_id',provider_id,"
                "'region',region,'country',country,'province',province,'capabilities',capabilities,'version',version,"
                "'admitted',admission_state='admitted','admission_state',admission_state,"
                "'admission_version',admission_version,'admission_decision_id',admission_decision_id,"
                "'administrative_state',administrative_state,'availability_state',availability_state) AS payload "
                "FROM hosts WHERE host_id=%s",
                (host_id,),
            ).fetchone()
            return (
                None
                if row is None
                else DatabaseOps.decode_payload(row["payload"] if isinstance(row, dict) else row[0])
            )
        ph = "%s" if backend == "postgres" else "?"
        row = conn.execute(f"SELECT payload FROM hosts WHERE host_id = {ph}", (host_id,)).fetchone()
        if not row:
            return None
        payload = row["payload"] if isinstance(row, dict) else row[0]
        return DatabaseOps.decode_payload(payload)

    @staticmethod
    def load_jobs(conn, status=None, backend="sqlite"):
        """Load jobs from DB, optionally filtered by status."""
        ph = "%s" if backend == "postgres" else "?"
        if backend == "postgres":
            query = (
                f"SELECT payload || jsonb_build_object({_JOB_COLUMN_OVERLAY}) AS payload FROM jobs"
            )
            if status:
                query += " WHERE status=%s"
            query += " ORDER BY submitted_at ASC,job_id ASC"
            rows = conn.execute(query, (status,) if status else ()).fetchall()
            return [
                DatabaseOps.decode_payload(row["payload"] if isinstance(row, dict) else row[0])
                for row in rows
            ]
        if status:
            rows = conn.execute(
                f"SELECT payload FROM jobs WHERE status = {ph} "
                "ORDER BY submitted_at ASC, job_id ASC",
                (status,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT payload FROM jobs ORDER BY submitted_at ASC, job_id ASC"
            ).fetchall()

        jobs = []
        for row in rows:
            payload = row["payload"] if isinstance(row, dict) else row[0]
            item = DatabaseOps.decode_payload(payload)
            if isinstance(item, dict):
                jobs.append(item)
        return jobs

    @staticmethod
    def load_hosts(conn, active_only=False, backend="sqlite"):
        """Load hosts from DB, optionally filtered to active only.

        `host_id` comes from the **column**, not from the payload.

        The column is the primary key — it is what `delete_host`, every
        `ON CONFLICT`, and every foreign key refer to. Registration happens to
        duplicate it inside the payload JSON as well, and this used to read
        only the payload, so the duplicate was load-bearing: a row written by
        anything that did not copy it in (a migration, an ops repair, another
        code path) produced a host dict with no `host_id` at all.

        Callers index it directly — `routes/hosts.py` alone does
        `h["host_id"]` in nine places, including `_resolve_host_id`, which
        every admission route funnels through. So one such row turned every
        host lookup in the process into `KeyError` -> 500, for every host, not
        just the malformed one. Found by the first test ever to call those
        routes.

        Taking it from the column also repairs drift rather than propagating
        it: where the two disagree, the key everything else resolves by wins.
        """
        if backend == "postgres":
            query = (
                "SELECT payload || jsonb_build_object('host_id',host_id,'status',status,"
                "'owner',owner_id,'owner_id',owner_id,'owner_user_id',owner_user_id,"
                "'tenant_id',tenant_id,'provider_id',provider_id,"
                "'region',region,'country',country,'province',province,'capabilities',capabilities,'version',version,"
                "'admitted',admission_state='admitted','admission_state',admission_state,"
                "'admission_version',admission_version,'admission_decision_id',admission_decision_id,"
                "'administrative_state',administrative_state,'availability_state',availability_state) AS payload FROM hosts"
            )
            if active_only:
                query += " WHERE status='active'"
            query += " ORDER BY registered_at ASC,host_id ASC"
            rows = conn.execute(query).fetchall()
            return [
                DatabaseOps.decode_payload(row["payload"] if isinstance(row, dict) else row[0])
                for row in rows
            ]

        if active_only:
            rows = conn.execute(
                "SELECT host_id, payload FROM hosts WHERE status = 'active' "
                "ORDER BY registered_at ASC, host_id ASC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT host_id, payload FROM hosts ORDER BY registered_at ASC, host_id ASC"
            ).fetchall()

        hosts = []
        for row in rows:
            if isinstance(row, dict):
                host_id, payload = row["host_id"], row["payload"]
            else:
                host_id, payload = row[0], row[1]
            item = DatabaseOps.decode_payload(payload)
            if isinstance(item, dict):
                if host_id is not None:
                    item["host_id"] = host_id
                hosts.append(item)
        return hosts

    @staticmethod
    def delete_job(conn, job_id, backend="sqlite"):
        """Delete a job by ID."""
        ph = "%s" if backend == "postgres" else "?"
        conn.execute(f"DELETE FROM jobs WHERE job_id = {ph}", (job_id,))

    @staticmethod
    def delete_host(conn, host_id, backend="sqlite"):
        """Delete a host by ID."""
        ph = "%s" if backend == "postgres" else "?"
        conn.execute(f"DELETE FROM hosts WHERE host_id = {ph}", (host_id,))

    @staticmethod
    def delete_all_jobs(conn, backend="sqlite"):
        conn.execute("DELETE FROM jobs")

    @staticmethod
    def delete_all_hosts(conn, backend="sqlite"):
        conn.execute("DELETE FROM hosts")

    @staticmethod
    def upsert_state(conn, namespace, data, backend="sqlite"):
        """Upsert a state namespace record."""
        if backend == "postgres":
            from psycopg.types.json import Jsonb

            conn.execute(
                """
                INSERT INTO state(namespace, payload) VALUES (%s, %s)
                ON CONFLICT(namespace) DO UPDATE SET payload = EXCLUDED.payload
                """,
                (namespace, Jsonb(data) if isinstance(data, (dict, list)) else data),
            )
        else:
            payload = json.dumps(data) if not isinstance(data, str) else data
            conn.execute(
                "INSERT INTO state(namespace, payload) VALUES (?, ?) "
                "ON CONFLICT(namespace) DO UPDATE SET payload = excluded.payload",
                (namespace, payload),
            )

    @staticmethod
    def get_state(conn, namespace, backend="sqlite"):
        """Load a state namespace."""
        ph = "%s" if backend == "postgres" else "?"
        row = conn.execute(
            f"SELECT payload FROM state WHERE namespace = {ph}", (namespace,)
        ).fetchone()
        if not row:
            return None
        payload = row["payload"] if isinstance(row, dict) else row[0]
        return DatabaseOps.decode_payload(payload)

    @staticmethod
    def get_states(conn, namespaces, backend="sqlite"):
        """Load several state namespaces in one query: {namespace: payload}."""
        namespaces = list(dict.fromkeys(namespaces))
        if not namespaces:
            return {}
        ph = "%s" if backend == "postgres" else "?"
        rows = conn.execute(
            f"SELECT namespace, payload FROM state WHERE namespace IN ({', '.join([ph] * len(namespaces))})",
            tuple(namespaces),
        ).fetchall()
        found = {}
        for row in rows:
            name, payload = (
                (row["namespace"], row["payload"]) if isinstance(row, dict) else (row[0], row[1])
            )
            found[name] = DatabaseOps.decode_payload(payload)
        return found

    @staticmethod
    def query_hosts_by_gpu(conn, gpu_model=None, min_vram_gb=None, backend="sqlite"):
        """Query hosts using JSONB operators (Postgres) or payload scan (SQLite).

        This demonstrates the GIN index advantage described in the reports.
        """
        if backend == "postgres":
            conditions = ["status = 'active'"]
            params = []
            if gpu_model:
                conditions.append("payload->>'gpu_model' = %s")
                params.append(gpu_model)
            if min_vram_gb is not None:
                conditions.append("(payload->>'free_vram_gb')::float >= %s")
                params.append(min_vram_gb)

            query = (
                "SELECT payload FROM hosts WHERE "
                + " AND ".join(conditions)
                + " ORDER BY (payload->>'free_vram_gb')::float DESC"
            )
            rows = conn.execute(query, params).fetchall()
            return [
                DatabaseOps.decode_payload(row["payload"] if isinstance(row, dict) else row[0])
                for row in rows
                if row
            ]
        else:
            # SQLite fallback: load all and filter in Python
            hosts = DatabaseOps.load_hosts(conn, active_only=True, backend="sqlite")
            result = []
            for h in hosts:
                if gpu_model and h.get("gpu_model") != gpu_model:
                    continue
                if min_vram_gb is not None and h.get("free_vram_gb", 0) < min_vram_gb:
                    continue
                result.append(h)
            return sorted(result, key=lambda h: -h.get("free_vram_gb", 0))


# ── Dual-Write Engine ─────────────────────────────────────────────────


class DualWriteEngine:
    """Implements the expand/contract dual-write migration pattern.

    Phase 1 (Dual-Write / Shadow):
        - Primary (SQLite): All reads and writes go here
        - Secondary (Postgres): Writes mirrored, failures logged but don't block

    Phase 2 (Read Switch):
        - Set XCELSIOR_DUAL_READ_FROM=postgres
        - Reads switch to Postgres, writes still go to both

    Phase 3 (Cutover):
        - Set XCELSIOR_DB_BACKEND=postgres
        - Full cutover, SQLite stops being written

    Phase 4 (Cleanup):
        - Remove dual-write code, archive SQLite
    """

    def __init__(self):
        self.backend = DB_BACKEND
        self.read_from = DUAL_READ_FROM
        self.ops = DatabaseOps

    @contextmanager
    def connection(self):
        """Get a connection for the current read backend."""
        if self.backend == "postgres" or (self.backend == "dual" and self.read_from == "postgres"):
            with pg_connection() as conn:
                yield conn, "postgres"
        else:
            with sqlite_connection() as conn:
                yield conn, "sqlite"

    @contextmanager
    def transaction(self):
        """Get a transactional connection.

        In dual mode, yields the primary (SQLite) connection.
        Secondary writes happen in the commit hook.
        """
        if self.backend == "postgres":
            with pg_transaction() as conn:
                yield conn, "postgres"
        elif self.backend == "dual":
            with sqlite_transaction() as conn:
                yield conn, "sqlite"
        else:
            with sqlite_transaction() as conn:
                yield conn, "sqlite"

    def mirror_to_secondary(self, operation, *args, **kwargs):
        """Mirror a write operation to the secondary database.

        Called after successful primary write in dual mode.
        Failures are logged but never propagate.
        """
        if self.backend != "dual":
            return

        secondary = "postgres" if self.read_from == "sqlite" else "sqlite"

        def _do_mirror():
            try:
                if secondary == "postgres":
                    with pg_transaction() as conn:
                        operation(conn, *args, backend="postgres", **kwargs)
                else:
                    with sqlite_transaction() as conn:
                        operation(conn, *args, backend="sqlite", **kwargs)
            except Exception as e:
                log.warning(
                    "Dual-write mirror failed (secondary=%s, op=%s): %s",
                    secondary,
                    operation.__name__,
                    e,
                )

        # Run mirror in background thread to avoid latency impact
        threading.Thread(target=_do_mirror, daemon=True).start()


# ── Singleton ─────────────────────────────────────────────────────────

_engine = None
_engine_lock = threading.Lock()


def get_engine():
    """Get the global DualWriteEngine instance."""
    global _engine
    if _engine is not None:
        return _engine

    with _engine_lock:
        if _engine is not None:
            return _engine
        _engine = DualWriteEngine()
        log.info(
            "Database engine initialized: backend=%s, read_from=%s",
            _engine.backend,
            _engine.read_from if _engine.backend == "dual" else _engine.backend,
        )
        return _engine


# ── PostgreSQL LISTEN/NOTIFY for Event Bus ────────────────────────────


class PgEventBus:
    """Lightweight event bus using PostgreSQL LISTEN/NOTIFY.

    Used for SSE dashboard streaming. Payloads are kept < 8000 bytes
    (Postgres NOTIFY limit). Publish IDs and let clients fetch details.
    """

    def __init__(self, channel="xcelsior_events"):
        self.channel = channel
        self._listeners = []
        self._running = False

    def notify(self, event_type, data):
        """Publish an event via NOTIFY. Non-blocking."""
        if DB_BACKEND not in ("postgres", "dual"):
            # Fallback: dispatch to in-memory listeners
            self._dispatch_inmemory(event_type, data)
            return

        def _do_notify():
            try:
                with pg_connection() as conn:
                    payload = json.dumps({"type": event_type, "data": data, "ts": time.time()})
                    # Truncate to stay under 8000 bytes
                    if len(payload) > 7900:
                        payload = json.dumps(
                            {
                                "type": event_type,
                                "data": {"id": data.get("id", "?")},
                                "ts": time.time(),
                            }
                        )
                    # pg_notify() binds channel + payload as parameters —
                    # injection-safe and case-consistent with the quoted
                    # sql.Identifier() used on the LISTEN side (start_pg_listen).
                    conn.execute("SELECT pg_notify(%s, %s)", (self.channel, payload))
                    conn.commit()
            except Exception as e:
                log.debug("PgEventBus notify failed: %s", e)

        threading.Thread(target=_do_notify, daemon=True).start()

    def _dispatch_inmemory(self, event_type, data):
        """Dispatch events via in-memory callbacks (SQLite fallback)."""
        event = {"type": event_type, "data": data, "ts": time.time()}
        for listener in self._listeners:
            try:
                listener(event)
            except Exception:
                pass

    def add_listener(self, callback):
        """Register an in-memory event listener."""
        self._listeners.append(callback)

    def remove_listener(self, callback):
        """Remove an in-memory event listener."""
        try:
            self._listeners.remove(callback)
        except ValueError:
            pass


# ── Persistent Auth Storage ────────────────────────────────────────────

# Legacy compat — kept for tests that monkeypatch this value
AUTH_DB_FILE = os.environ.get("XCELSIOR_AUTH_DB_PATH", "data/auth.db")
_auth_schema_lock = threading.Lock()
_auth_schema_ensured = False


def _ensure_oauth_auth_tables(conn) -> None:
    """A1.6: auth/OAuth schema is Alembic-owned (migration 061 / 051).

    No runtime CREATE/ALTER. On a migrated DB this is a pure no-op; on an
    unmigrated DB we log once-path-equivalent and refuse to invent tables
    (operators must ``alembic upgrade head``).
    """
    if _pg_schema_is_migrated(conn):
        return
    log.error(
        "Auth schema ensure skipped — PostgreSQL is not Alembic-managed "
        ". Run alembic upgrade head before serving auth traffic."
    )


def _ensure_auth_schema(conn) -> None:
    global _auth_schema_ensured
    if _auth_schema_ensured:
        return
    with _auth_schema_lock:
        if _auth_schema_ensured:
            return
        _ensure_oauth_auth_tables(conn)
        _auth_schema_ensured = True


_auth_transaction_connection: ContextVar[Any | None] = ContextVar(
    "auth_transaction_connection", default=None
)


@contextmanager
def auth_transaction(lock_key: str):
    """Compose synchronous auth-store calls into one serialized transaction.

    The transaction owns commit/rollback; nested stores must not commit early.
    PostgreSQL's transaction lock also serializes callers in other API workers.
    Keep this context in one thread and do not launch background work from it.
    """
    with auth_connection() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (lock_key,))
        token = _auth_transaction_connection.set(conn)
        try:
            yield conn
        finally:
            _auth_transaction_connection.reset(token)


@contextmanager
def auth_connection():
    """PostgreSQL connection for auth tables (users, sessions, API keys, teams, notifications, SSH keys)."""
    existing = _auth_transaction_connection.get()
    if existing is not None:
        yield existing
        return

    from psycopg.rows import dict_row

    pool = _get_pg_pool()
    with pool.connection() as conn:
        # NOTE: Don't mutate conn.row_factory — the connection is returned
        # to the shared pool and the next caller would silently inherit
        # dict_row. Instead, save/restore it so the leak is contained.
        _prev_rf = conn.row_factory
        conn.row_factory = dict_row
        try:
            _ensure_auth_schema(conn)
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.row_factory = _prev_rf


class AvatarStore:
    """Durable profile-avatar storage in Postgres.

    Avatars are small (<= 2 MB) and must survive redeploys, so the image
    bytes live in the ``user_avatars`` table rather than the ephemeral
    artifact-manager local directory that previously lost them.
    """

    @staticmethod
    def get(user_id: str) -> dict | None:
        uid = str(user_id or "").strip()
        if not uid:
            return None
        with auth_connection() as conn:
            row = conn.execute(
                "SELECT content_type, data, updated_at FROM user_avatars WHERE user_id = %s",
                (uid,),
            ).fetchone()
        if not row:
            return None
        return {
            "content_type": row["content_type"],
            "data": bytes(row["data"]),
            "updated_at": float(row["updated_at"] or 0),
        }

    @staticmethod
    def put(user_id: str, content_type: str, data: bytes, updated_at: float) -> None:
        uid = str(user_id or "").strip()
        if not uid:
            return
        with auth_connection() as conn:
            conn.execute(
                """
                INSERT INTO user_avatars (user_id, content_type, data, updated_at)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE SET
                    content_type = EXCLUDED.content_type,
                    data = EXCLUDED.data,
                    updated_at = EXCLUDED.updated_at
                """,
                (uid, content_type, data, updated_at),
            )

    @staticmethod
    def delete(user_id: str) -> None:
        uid = str(user_id or "").strip()
        if not uid:
            return
        with auth_connection() as conn:
            conn.execute("DELETE FROM user_avatars WHERE user_id = %s", (uid,))

    @staticmethod
    def exists(user_id: str) -> bool:
        uid = str(user_id or "").strip()
        if not uid:
            return False
        with auth_connection() as conn:
            row = conn.execute("SELECT 1 FROM user_avatars WHERE user_id = %s", (uid,)).fetchone()
        return row is not None


class BusinessLogoStore:
    """A business account's logo, in Postgres beside `user_avatars`.

    What is stored is the image `business_profile.process_logo` produced, and
    `tile` is the background it needs behind it.
    """

    @staticmethod
    def get(user_id: str) -> dict | None:
        uid = str(user_id or "").strip()
        if not uid:
            return None
        with auth_connection() as conn:
            row = conn.execute(
                "SELECT content_type, data, tile, updated_at FROM business_logos WHERE user_id = %s",
                (uid,),
            ).fetchone()
        if not row:
            return None
        return {
            "content_type": row["content_type"],
            "data": bytes(row["data"]),
            "tile": row["tile"],
            "updated_at": float(row["updated_at"] or 0),
        }

    @staticmethod
    def meta(user_id: str) -> dict | None:
        """Tile and version without reading the image bytes."""
        uid = str(user_id or "").strip()
        if not uid:
            return None
        with auth_connection() as conn:
            row = conn.execute(
                "SELECT tile, updated_at FROM business_logos WHERE user_id = %s", (uid,)
            ).fetchone()
        if not row:
            return None
        return {"tile": row["tile"], "updated_at": float(row["updated_at"] or 0)}

    @staticmethod
    def put(user_id: str, content_type: str, data: bytes, tile: str, updated_at: float) -> None:
        uid = str(user_id or "").strip()
        if not uid:
            return
        with auth_connection() as conn:
            conn.execute(
                """
                INSERT INTO business_logos (user_id, content_type, data, tile, updated_at)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE SET
                    content_type = EXCLUDED.content_type,
                    data = EXCLUDED.data,
                    tile = EXCLUDED.tile,
                    updated_at = EXCLUDED.updated_at
                """,
                (uid, content_type, data, tile, updated_at),
            )

    @staticmethod
    def delete(user_id: str) -> bool:
        uid = str(user_id or "").strip()
        if not uid:
            return False
        with auth_connection() as conn:
            cur = conn.execute("DELETE FROM business_logos WHERE user_id = %s", (uid,))
            return bool(cur.rowcount)


# ── Who a row belongs to (migration 164) ───────────────────────────────
#
# A table that belongs to a user refers to it by `user_id` and holds no copy
# of the user's email, role or name; those are read from `users`, the one
# place they live. Store methods keep taking an email, since that is what
# their callers hold, and resolve it here. The legacy email columns are filled
# by a database trigger for the release still serving during a deploy and are
# dropped by the contract step, so nothing in this module reads or writes them.

#: The user id of the account with this email. One bind parameter.
_USER_ID_OF = "(SELECT user_id FROM users WHERE email = %s)"

_SESSION_COLUMNS = (
    "s.token, u.email, s.user_id, u.role, u.name, u.is_admin, s.created_at, "
    "s.expires_at, s.session_type, s.client_id, s.ip_address, s.user_agent, s.last_active"
)
_SESSION_FROM = "FROM sessions s JOIN users u ON u.user_id = s.user_id"

_API_KEY_COLUMNS = (
    "k.key, k.name, u.email, k.user_id, u.role, u.is_admin, k.scope, k.created_at, k.last_used"
)
_API_KEY_FROM = "FROM api_keys k JOIN users u ON u.user_id = k.user_id"

_TEAM_COLUMNS = (
    "t.team_id, t.name, o.email AS owner_email, t.owner_user_id, t.created_at, t.plan, "
    "t.max_members, t.billing_customer_id"
)
_TEAM_FROM = "FROM teams t LEFT JOIN users o ON o.user_id = t.owner_user_id"

_SSH_KEY_COLUMNS = (
    "k.id, u.email, k.user_id, k.name, k.public_key, k.fingerprint, k.created_at, "
    "k.registered_by_client_id, k.registered_by_auth_type"
)
_SSH_KEY_FROM = "FROM user_ssh_keys k JOIN users u ON u.user_id = k.user_id"

_NOTIFICATION_COLUMNS = (
    "n.id, u.email AS user_email, n.user_id, n.type, n.title, n.body, n.data, n.read, "
    "n.created_at, n.action_url, n.entity_type, n.entity_id, n.priority"
)
_NOTIFICATION_FROM = "FROM notifications n JOIN users u ON u.user_id = n.user_id"

_MFA_METHOD_COLUMNS = (
    "m.id, u.email, m.user_id, m.method_type, m.secret, m.phone_number, m.credential_id, "
    "m.public_key, m.sign_count, m.device_name, m.enabled, m.created_at"
)
_MFA_METHOD_FROM = "FROM mfa_methods m JOIN users u ON u.user_id = m.user_id"

_GRANT_COLUMNS = (
    "g.grant_id, g.tenant_id, g.user_id, u.email, g.client_id, g.resource, g.scopes, "
    "g.surface, g.granted_at, g.last_used_at, g.revoked_at"
)
_GRANT_FROM = "FROM oauth_consent_grants g JOIN users u ON u.user_id = g.user_id"


class UserStore:
    """Persistent user/session/API key storage backed by PostgreSQL."""

    # ── Users ──

    @staticmethod
    def get_user(email: str) -> dict | None:
        with auth_connection() as conn:
            row = conn.execute("SELECT * FROM users WHERE email = %s", (email,)).fetchone()
            return dict(row) if row else None

    @staticmethod
    def get_user_by_id(user_id: str) -> dict | None:
        with auth_connection() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = %s", (user_id,)).fetchone()
            return dict(row) if row else None

    @staticmethod
    def get_user_by_customer_id(customer_id: str) -> dict | None:
        with auth_connection() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE customer_id = %s", (customer_id,)
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def get_user_by_username(handle: str) -> dict | None:
        """The account holding *handle* (canonical form) now, not a held old one."""
        if not handle:
            return None
        with auth_connection() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = %s", (handle,)).fetchone()
            return dict(row) if row else None

    @staticmethod
    def get_username(user_id: str) -> str | None:
        """The account's handle, or None while it has not claimed one."""
        if not user_id:
            return None
        with auth_connection() as conn:
            row = conn.execute(
                "SELECT username FROM users WHERE user_id = %s", (user_id,)
            ).fetchone()
        return (row or {}).get("username") or None

    @staticmethod
    def check_username(raw: str, user_id: str | None = None) -> dict:
        """``usernames.check`` for *raw*, as seen by *user_id* when signed in."""
        import usernames

        with auth_connection() as conn:
            current = changed_at = None
            if user_id:
                row = conn.execute(
                    "SELECT username, username_changed_at FROM users WHERE user_id = %s",
                    (user_id,),
                ).fetchone()
                if row:
                    current, changed_at = row["username"], row["username_changed_at"]
            with conn.cursor() as cur:
                return usernames.check(
                    cur, raw, user_id=user_id, current=current, changed_at=changed_at
                )

    @staticmethod
    def username_taken(handle: str) -> bool:
        """Whether *handle* is in use or held for someone (``usernames.taken``)."""
        import usernames

        with auth_connection() as conn, conn.cursor() as cur:
            return usernames.taken(cur, handle)

    @staticmethod
    def set_username(user_id: str, raw: str) -> dict:
        """Set or change the account's handle, in one transaction.

        The only writer of ``users.username`` after sign-up (``update_user``
        does not accept it). A rename is refused while the last one is cooling
        down; a first claim is not a rename. The handle given up is held for
        its old owner for ``HANDLE_HOLD_DAYS``, and taking back one's own held
        handle ends that hold. The unique index decides a race between two
        people claiming the same handle: the loser gets ``taken``.

        Returns ``{username, previous, username_changed_at, can_rename_at}``.
        Raises ``usernames.UsernameRefused`` and ``LookupError`` (no account).
        """
        import psycopg
        import usernames

        handle = usernames.canonical(raw)
        reason = usernames.problem(handle)
        if reason:
            raise usernames.UsernameRefused(reason)
        try:
            with auth_connection() as conn:
                row = conn.execute(
                    "SELECT username, username_changed_at FROM users "
                    "WHERE user_id = %s FOR UPDATE",
                    (user_id,),
                ).fetchone()
                if not row:
                    raise LookupError(user_id)
                current, changed_at = row["username"], row["username_changed_at"]
                if current == handle:
                    return {
                        "username": handle,
                        "previous": current,
                        "username_changed_at": changed_at,
                        "can_rename_at": usernames.can_rename_at(current, changed_at),
                    }
                if current:
                    wait = usernames.can_rename_at(current, changed_at)
                    if wait is not None:
                        raise usernames.UsernameRefused("cooldown", can_rename_at=wait)
                with conn.cursor() as cur:
                    if usernames.taken(cur, handle, for_user_id=user_id):
                        raise usernames.UsernameRefused("taken")
                if current:
                    # A hold that already ran out belongs to nobody, so it is
                    # replaced; a live one can only be this account's own.
                    conn.execute(
                        """
                        INSERT INTO username_history (username, user_id, released_at, held_until)
                        VALUES (%(old)s, %(u)s, now(), now() + make_interval(days => %(days)s))
                        ON CONFLICT (username) DO UPDATE
                           SET user_id = EXCLUDED.user_id,
                               released_at = EXCLUDED.released_at,
                               held_until = EXCLUDED.held_until
                         WHERE username_history.user_id = EXCLUDED.user_id
                            OR username_history.held_until <= now()
                        """,
                        {"old": current, "u": user_id, "days": usernames.HANDLE_HOLD_DAYS},
                    )
                conn.execute(
                    "DELETE FROM username_history "
                    "WHERE username = %s AND (user_id = %s OR held_until <= now())",
                    (handle, user_id),
                )
                updated = conn.execute(
                    """
                    UPDATE users
                       SET username = %s,
                           username_changed_at = CASE
                               WHEN username IS NULL THEN username_changed_at
                               ELSE now()
                           END
                     WHERE user_id = %s
                     RETURNING username_changed_at
                    """,
                    (handle, user_id),
                ).fetchone()
        except psycopg.errors.UniqueViolation as exc:
            raise usernames.UsernameRefused("taken") from exc
        new_changed_at = (updated or {}).get("username_changed_at")
        return {
            "username": handle,
            "previous": current,
            "username_changed_at": new_changed_at,
            "can_rename_at": usernames.can_rename_at(handle, new_changed_at),
        }

    @staticmethod
    def touch_last_seen(user_id: str) -> bool:
        """Record that the account was seen now, at most once a minute.

        The guard is in the statement, so two workers racing write once, and
        ``SKIP LOCKED`` means a request never waits behind a row another
        transaction holds (a rename, a profile save). Skipped inside a composed
        auth transaction, whose rollback it must not be able to cause.
        """
        if not user_id or _auth_transaction_connection.get() is not None:
            return False
        with auth_connection() as conn:
            cur = conn.execute(
                """
                UPDATE users SET last_seen_at = now()
                 WHERE user_id = (
                        SELECT user_id FROM users
                         WHERE user_id = %s
                           AND (last_seen_at IS NULL
                                OR last_seen_at < now() - interval '60 seconds')
                           FOR UPDATE SKIP LOCKED
                       )
                """,
                (user_id,),
            )
            return bool(cur.rowcount)

    @staticmethod
    def create_user(user: dict) -> None:
        """Insert an account. ``username`` must already be canonical and valid
        (``usernames.problem``); a taken one fails on ``uq_users_username``."""
        with auth_connection() as conn:
            conn.execute(
                """
                INSERT INTO users (email, user_id, name, password_hash, salt, role, is_admin,
                    customer_id, provider_id, country, province, oauth_provider, team_id, created_at,
                    username)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
                (
                    user["email"],
                    user["user_id"],
                    user.get("name", ""),
                    user.get("password_hash", ""),
                    user.get("salt", ""),
                    user.get("role", "submitter"),
                    int(user.get("is_admin", 0)),
                    user.get("customer_id"),
                    user.get("provider_id"),
                    user.get("country", ""),
                    user.get("province", ""),
                    user.get("oauth_provider"),
                    user.get("team_id"),
                    user.get("created_at", time.time()),
                    user.get("username") or None,
                ),
            )

    @staticmethod
    def update_user(email: str, updates: dict) -> None:
        allowed = {
            "name",
            "role",
            "is_admin",
            "country",
            "province",
            "address_line1",
            "address_line2",
            "city",
            "postal_code",
            "account_type",
            "onboarding_intent",
            "business_name",
            "gst_hst_number",
            "business_display_name",
            "business_website",
            "business_tagline",
            "provider_id",
            "team_id",
            "password_hash",
            "salt",
            "reset_token",
            "reset_token_expires",
            "notifications_enabled",
            "preferences",
            "mfa_enabled",
            "email_verified",
            "email_verification_token",
            "email_verification_expires",
            "pending_email",
            "email_change_token",
            "email_change_expires",
            "oauth_subject",
        }
        fields = {k: v for k, v in updates.items() if k in allowed}
        if not fields:
            return
        # Wrap JSONB fields for psycopg3
        if "preferences" in fields and isinstance(fields["preferences"], dict):
            from psycopg.types.json import Jsonb

            fields["preferences"] = Jsonb(fields["preferences"])
        # Cast is_admin to int for PostgreSQL INTEGER column
        if "is_admin" in fields:
            fields["is_admin"] = int(fields["is_admin"])
        set_clause = ", ".join(f"{k} = %s" for k in fields)
        values = list(fields.values()) + [email]
        with auth_connection() as conn:
            conn.execute(cast(Any, f"UPDATE users SET {set_clause} WHERE email = %s"), values)

    @staticmethod
    def find_by_oauth_subject(subject: str) -> dict | None:
        """The account that signed in with this provider subject, if any."""
        subject = str(subject or "").strip()
        if not subject:
            return None
        with auth_connection() as conn:
            row = conn.execute(
                """
                SELECT user_id, email, customer_id, oauth_provider
                  FROM users
                 WHERE oauth_subject = %s
                """,
                (subject,),
            ).fetchone()
        return dict(row) if row else None

    @staticmethod
    def clear_oauth_subject(subject: str) -> None:
        """Forget a provider subject. A Facebook deauthorize calls this."""
        subject = str(subject or "").strip()
        if not subject:
            return
        with auth_connection() as conn:
            conn.execute(
                """
                UPDATE users
                   SET oauth_subject = '',
                       oauth_provider = CASE
                           WHEN oauth_provider = 'facebook' THEN ''
                           ELSE oauth_provider
                       END
                 WHERE oauth_subject = %s
                """,
                (subject,),
            )

    @staticmethod
    def save_facebook_deletion_confirmation(
        code_hash: str, request_id: str | None, outcome: str
    ) -> None:
        with auth_connection() as conn:
            conn.execute(
                """
                INSERT INTO facebook_deletion_confirmations
                    (code_hash, request_id, outcome, tenant_id)
                VALUES (
                    %s, %s, %s,
                    COALESCE(
                        (SELECT tenant_id FROM privacy_deletion_requests
                          WHERE request_id = %s::uuid),
                        %s
                    )
                )
                ON CONFLICT (code_hash) DO UPDATE
                    SET request_id = EXCLUDED.request_id,
                        outcome = EXCLUDED.outcome,
                        tenant_id = EXCLUDED.tenant_id
                """,
                (code_hash, request_id, outcome, request_id, code_hash),
            )

    @staticmethod
    def get_facebook_deletion_confirmation(code_hash: str) -> dict | None:
        code_hash = str(code_hash or "").strip()
        if not code_hash:
            return None
        with auth_connection() as conn:
            row = conn.execute(
                """
                SELECT code_hash, request_id, outcome, created_at
                  FROM facebook_deletion_confirmations
                 WHERE code_hash = %s
                """,
                (code_hash,),
            ).fetchone()
        return dict(row) if row else None

    @staticmethod
    def set_admin(email: str, is_admin: int) -> None:
        """Set user admin flag. Only callable from admin endpoints."""
        with auth_connection() as conn:
            conn.execute("UPDATE users SET is_admin = %s WHERE email = %s", (int(is_admin), email))

    @staticmethod
    def change_email(old_email: str, new_email: str) -> None:
        """Change a user's email: one row, because nothing else holds it.

        Every table that belongs to a user refers to it by ``user_id`` (164),
        so sessions, keys, MFA methods, SSH keys, grants and memberships follow
        without being touched. Marks the new address verified and clears the
        pending-change fields. Raises if new_email already belongs to another
        account.
        """
        with auth_connection() as conn:
            taken = conn.execute("SELECT 1 FROM users WHERE email = %s", (new_email,)).fetchone()
            if taken:
                raise ValueError("Email already in use")
            conn.execute(
                "UPDATE users SET email = %s, email_verified = 1, pending_email = NULL, "
                "email_change_token = NULL, email_change_expires = NULL WHERE email = %s",
                (new_email, old_email),
            )

    @staticmethod
    def confirm_email_change(token: str) -> tuple[str, str]:
        """Consume a verification link once, holding the user row through the change."""
        try:
            with auth_connection() as conn:
                row = conn.execute(
                    "SELECT email, pending_email, email_change_expires FROM users "
                    "WHERE email_change_token = %s FOR UPDATE",
                    (token,),
                ).fetchone()
                if not row or not row.get("pending_email"):
                    raise ValueError("This confirmation link is invalid or has already been used")
                if time.time() > (row["email_change_expires"] or 0):
                    raise ValueError(
                        "This confirmation link has expired. Please request a new email change."
                    )
                old_email, new_email = row["email"], row["pending_email"]
                if conn.execute("SELECT 1 FROM users WHERE email = %s", (new_email,)).fetchone():
                    raise ValueError("Email already in use")
                conn.execute(
                    "UPDATE users SET email = %s, email_verified = 1, pending_email = NULL, "
                    "email_change_token = NULL, email_change_expires = NULL WHERE email = %s",
                    (new_email, old_email),
                )
                return old_email, new_email
        except Exception as error:
            if getattr(error, "sqlstate", None) == "23505":
                raise ValueError("Email already in use") from error
            raise

    @staticmethod
    def delete_user(email: str) -> None:
        """Hard-delete a user; everything keyed to it cascades (164)."""
        with auth_connection() as conn:
            conn.execute("DELETE FROM users WHERE email = %s", (email,))

    @staticmethod
    def user_exists(email: str) -> bool:
        with auth_connection() as conn:
            row = conn.execute("SELECT 1 FROM users WHERE email = %s", (email,)).fetchone()
            return row is not None

    @staticmethod
    def list_users(team_id: str | None = None) -> list[dict]:
        with auth_connection() as conn:
            if team_id:
                rows = conn.execute("SELECT * FROM users WHERE team_id = %s", (team_id,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM users").fetchall()
            return [dict(r) for r in rows]

    # ── Sessions ──
    #
    # A session row holds what belongs to the session (token, lifetime,
    # device); who it belongs to is `user_id`, and the user's email, role,
    # name and admin flag are read from `users` (164). A session therefore
    # cannot outlive its user or carry a stale role.

    @staticmethod
    def create_session(session: dict) -> None:
        with auth_connection() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    token, user_id, created_at, expires_at,
                    ip_address, user_agent, last_active, session_type, client_id
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
                (
                    session["token"],
                    session["user_id"],
                    session.get("created_at", time.time()),
                    session["expires_at"],
                    session.get("ip_address"),
                    session.get("user_agent"),
                    session.get("last_active", session.get("created_at", time.time())),
                    session.get("session_type", "legacy"),
                    session.get("client_id"),
                ),
            )

    @staticmethod
    def get_session(token: str) -> dict | None:
        with auth_connection() as conn:
            row = conn.execute(
                f"SELECT {_SESSION_COLUMNS} {_SESSION_FROM} "
                "WHERE s.token = %s AND s.expires_at > %s",
                (token, time.time()),
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def delete_session(token: str) -> None:
        with auth_connection() as conn:
            conn.execute("DELETE FROM sessions WHERE token = %s", (token,))
            conn.execute("DELETE FROM oauth_refresh_tokens WHERE session_token = %s", (token,))

    @staticmethod
    def list_session_tokens(email: str) -> list[str]:
        """Every session token the account holds, including ones a refresh rotated out.

        An access token names the session it was minted from, and a rotated
        refresh token's bearers stay live until they expire, so revoking an
        account's sessions has to reach the rotated ones too.
        """
        with auth_connection() as conn:
            rows = conn.execute(
                f"""SELECT token FROM sessions WHERE user_id = {_USER_ID_OF}
                    UNION
                    SELECT session_token FROM oauth_refresh_tokens
                     WHERE user_id = {_USER_ID_OF} AND session_token IS NOT NULL""",
                (email, email),
            ).fetchall()
        return [str(row["token"]) for row in rows if row["token"]]

    @staticmethod
    def delete_user_sessions(email: str) -> None:
        with auth_connection() as conn:
            conn.execute(f"DELETE FROM sessions WHERE user_id = {_USER_ID_OF}", (email,))
            conn.execute(
                f"DELETE FROM oauth_refresh_tokens WHERE user_id = {_USER_ID_OF}", (email,)
            )

    @staticmethod
    def cleanup_expired_sessions() -> int:
        now = time.time()
        max_lifetime = 86400 * 30  # Must match MAX_SESSION_LIFETIME in routes/_deps.py
        with auth_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM sessions WHERE expires_at < %s OR created_at < %s",
                (now, now - max_lifetime),
            )
            conn.execute("DELETE FROM oauth_refresh_tokens WHERE expires_at < %s", (now,))
            return cursor.rowcount

    @staticmethod
    def list_user_sessions(email: str) -> list[dict]:
        """Return active browser/legacy sessions for a user.

        Excludes machine-principal sessions (client_credentials, API tokens)
        so the Settings → Active Sessions panel shows only real user devices.
        Capped at 20 rows to prevent UI flooding.
        """
        now = time.time()
        max_lifetime = 86400 * 30  # Must match MAX_SESSION_LIFETIME in routes/_deps.py
        with auth_connection() as conn:
            rows = conn.execute(
                f"SELECT {_SESSION_COLUMNS} {_SESSION_FROM} "
                "WHERE u.email = %s AND s.expires_at > %s AND s.created_at > %s "
                "  AND s.session_type IN ('browser', 'legacy') "
                "  AND (s.client_id IS NULL OR s.client_id = 'xcelsior-web') "
                "ORDER BY s.last_active DESC "
                "LIMIT 20",
                (email, now, now - max_lifetime),
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def update_session_last_active(token: str) -> None:
        with auth_connection() as conn:
            conn.execute(
                "UPDATE sessions SET last_active = %s WHERE token = %s",
                (time.time(), token),
            )

    @staticmethod
    def rotate_session_token(old_token: str, new_session: dict) -> None:
        with auth_connection() as conn:
            conn.execute("DELETE FROM sessions WHERE token = %s", (old_token,))
            conn.execute(
                """
                INSERT INTO sessions (
                    token, user_id, created_at, expires_at,
                    ip_address, user_agent, last_active, session_type, client_id
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    new_session["token"],
                    new_session["user_id"],
                    new_session.get("created_at", time.time()),
                    new_session["expires_at"],
                    new_session.get("ip_address"),
                    new_session.get("user_agent"),
                    new_session.get("last_active", time.time()),
                    new_session.get("session_type", "legacy"),
                    new_session.get("client_id"),
                ),
            )

    # ── API Keys ──

    @staticmethod
    def create_api_key(key_data: dict) -> None:
        with auth_connection() as conn:
            conn.execute(
                """
                INSERT INTO api_keys (key, name, user_id, scope, created_at, last_used)
                VALUES (%s, %s, %s, %s, %s, %s)
            """,
                (
                    key_data["key"],
                    key_data.get("name", "default"),
                    key_data["user_id"],
                    key_data.get("scope", "full-access"),
                    key_data.get("created_at", time.time()),
                    key_data.get("last_used"),
                ),
            )

    @staticmethod
    def get_api_key(key: str) -> dict | None:
        with auth_connection() as conn:
            row = conn.execute(
                f"SELECT {_API_KEY_COLUMNS} {_API_KEY_FROM} WHERE k.key = %s", (key,)
            ).fetchone()
            if row:
                d = dict(row)
                conn.execute(
                    "UPDATE api_keys SET last_used = %s WHERE key = %s", (time.time(), key)
                )
                return d
            return None

    @staticmethod
    def list_api_keys(email: str) -> list[dict]:
        with auth_connection() as conn:
            rows = conn.execute(
                f"SELECT {_API_KEY_COLUMNS} {_API_KEY_FROM} WHERE u.email = %s", (email,)
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def delete_api_key_by_preview(email: str, preview: str) -> bool:
        with auth_connection() as conn:
            rows = conn.execute(
                f"SELECT key FROM api_keys WHERE user_id = {_USER_ID_OF}", (email,)
            ).fetchall()
            for row in rows:
                k = row["key"]
                if api_key_preview(k) == preview:
                    conn.execute("DELETE FROM api_keys WHERE key = %s", (k,))
                    return True
            return False

    @staticmethod
    def delete_user_api_keys(email: str) -> None:
        with auth_connection() as conn:
            conn.execute(f"DELETE FROM api_keys WHERE user_id = {_USER_ID_OF}", (email,))

    # ── Teams ──

    @staticmethod
    def create_team(team: dict) -> None:
        with auth_connection() as conn:
            conn.execute(
                f"""
                INSERT INTO teams (
                    team_id, name, owner_user_id, created_at, plan, max_members, billing_customer_id
                )
                VALUES (%s, %s, {_USER_ID_OF}, %s, %s, %s, %s)
            """,
                (
                    team["team_id"],
                    team["name"],
                    team["owner_email"],
                    team.get("created_at", time.time()),
                    team.get("plan", "free"),
                    team.get("max_members", 5),
                    team.get("billing_customer_id", ""),
                ),
            )
            # Add owner as admin member
            conn.execute(
                f"""
                INSERT INTO team_members (team_id, user_id, role, joined_at)
                VALUES (%s, {_USER_ID_OF}, 'admin', %s)
            """,
                (team["team_id"], team["owner_email"], time.time()),
            )

    @staticmethod
    def get_team(team_id: str) -> dict | None:
        with auth_connection() as conn:
            row = conn.execute(
                f"SELECT {_TEAM_COLUMNS} {_TEAM_FROM} WHERE t.team_id = %s", (team_id,)
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def list_team_members(team_id: str) -> list[dict]:
        with auth_connection() as conn:
            rows = conn.execute(
                """
                SELECT u.email, tm.role, tm.joined_at, u.name, u.user_id
                FROM team_members tm JOIN users u ON u.user_id = tm.user_id
                WHERE tm.team_id = %s
            """,
                (team_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def add_team_member(team_id: str, email: str, role: str = "member") -> bool:
        with auth_connection() as conn:
            team = conn.execute(
                "SELECT max_members FROM teams WHERE team_id = %s", (team_id,)
            ).fetchone()
            if not team:
                return False
            count = conn.execute(
                "SELECT COUNT(*) as c FROM team_members WHERE team_id = %s", (team_id,)
            ).fetchone()["c"]
            if count >= team["max_members"]:
                return False
            member = conn.execute("SELECT user_id FROM users WHERE email = %s", (email,)).fetchone()
            if not member:
                # A membership is a user's; an address without an account is an
                # invite (team_invites), not a member.
                return False
            conn.execute(
                """
                INSERT INTO team_members (team_id, user_id, role, joined_at)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (team_id, user_id) DO UPDATE SET role = EXCLUDED.role, joined_at = EXCLUDED.joined_at
            """,
                (team_id, member["user_id"], role, time.time()),
            )
            conn.execute("UPDATE users SET team_id = %s WHERE email = %s", (team_id, email))
            return True

    @staticmethod
    def remove_team_member(team_id: str, email: str) -> None:
        with auth_connection() as conn:
            conn.execute(
                f"DELETE FROM team_members WHERE team_id = %s AND user_id = {_USER_ID_OF}",
                (team_id, email),
            )
            conn.execute(
                "UPDATE users SET team_id = NULL WHERE email = %s AND team_id = %s",
                (email, team_id),
            )

    @staticmethod
    def update_team_member_role(team_id: str, email: str, role: str) -> bool:
        """Update a team member's role. Returns False if member not found."""
        with auth_connection() as conn:
            cur = conn.execute(
                f"UPDATE team_members SET role = %s WHERE team_id = %s AND user_id = {_USER_ID_OF}",
                (role, team_id, email),
            )
            return cur.rowcount > 0

    @staticmethod
    def delete_team(team_id: str) -> None:
        with auth_connection() as conn:
            conn.execute("UPDATE users SET team_id = NULL WHERE team_id = %s", (team_id,))
            conn.execute("DELETE FROM team_members WHERE team_id = %s", (team_id,))
            conn.execute("DELETE FROM teams WHERE team_id = %s", (team_id,))

    @staticmethod
    def get_user_teams(email: str) -> list[dict]:
        with auth_connection() as conn:
            rows = conn.execute(
                f"""
                SELECT {_TEAM_COLUMNS}, tm.role as member_role
                {_TEAM_FROM} JOIN team_members tm ON t.team_id = tm.team_id
                WHERE tm.user_id = {_USER_ID_OF}
            """,
                (email,),
            ).fetchall()
            return [dict(r) for r in rows]

    # ── Team Invites ──

    @staticmethod
    def create_team_invite(invite: dict) -> None:
        with auth_connection() as conn:
            conn.execute(
                """
                INSERT INTO team_invites (token, team_id, email, role, invited_by, created_at, expires_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (token) DO NOTHING
                """,
                (
                    invite["token"],
                    invite["team_id"],
                    invite["email"].lower(),
                    invite.get("role", "member"),
                    invite["invited_by"],
                    invite["created_at"],
                    invite["expires_at"],
                ),
            )

    @staticmethod
    def get_team_invite(token: str) -> dict | None:
        with auth_connection() as conn:
            row = conn.execute("SELECT * FROM team_invites WHERE token = %s", (token,)).fetchone()
            return dict(row) if row else None

    @staticmethod
    def delete_team_invite(token: str) -> None:
        with auth_connection() as conn:
            conn.execute("DELETE FROM team_invites WHERE token = %s", (token,))

    @staticmethod
    def get_pending_invites_for_email(email: str) -> list[dict]:
        with auth_connection() as conn:
            import time as _time

            rows = conn.execute(
                "SELECT * FROM team_invites WHERE email = %s AND expires_at > %s",
                (email.lower(), _time.time()),
            ).fetchall()
            return [dict(r) for r in rows]

    # ── SSH Keys ──

    @staticmethod
    def add_ssh_key(key_data: dict) -> None:
        # `registered_by_*` (migration 099) records which credential added the
        # key. NULL is the honest value for a row registered interactively and
        # for every row written before the columns existed, so the caller
        # passing nothing writes NULL rather than a placeholder that would read
        # as a claim about provenance.
        with auth_connection() as conn:
            conn.execute(
                "INSERT INTO user_ssh_keys (id, user_id, name, public_key, fingerprint, "
                "created_at, registered_by_client_id, registered_by_auth_type) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    key_data["id"],
                    key_data["user_id"],
                    key_data.get("name", "default"),
                    key_data["public_key"],
                    key_data["fingerprint"],
                    key_data.get("created_at", time.time()),
                    key_data.get("registered_by_client_id"),
                    key_data.get("registered_by_auth_type"),
                ),
            )

    @staticmethod
    def list_ssh_keys(email: str) -> list[dict]:
        with auth_connection() as conn:
            rows = conn.execute(
                f"SELECT {_SSH_KEY_COLUMNS} {_SSH_KEY_FROM} "
                "WHERE u.email = %s ORDER BY k.created_at DESC",
                (email,),
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def delete_ssh_key(email: str, key_id: str) -> bool:
        with auth_connection() as conn:
            cur = conn.execute(
                f"DELETE FROM user_ssh_keys WHERE id = %s AND user_id = {_USER_ID_OF}",
                (key_id, email),
            )
            return cur.rowcount > 0

    @staticmethod
    def delete_user_ssh_keys(email: str) -> None:
        with auth_connection() as conn:
            conn.execute(f"DELETE FROM user_ssh_keys WHERE user_id = {_USER_ID_OF}", (email,))


class NotificationStore:
    """Per-user in-app notification storage backed by PostgreSQL."""

    @staticmethod
    def create(
        user_email: str,
        notif_type: str,
        title: str,
        body: str = "",
        data: dict | None = None,
        *,
        action_url: str = "",
        entity_type: str = "",
        entity_id: str = "",
        priority: int = 0,
        conn=None,
    ) -> str:
        from psycopg.types.json import Jsonb
        import uuid as _uuid

        nid = f"notif-{_uuid.uuid4().hex[:12]}"
        payload = dict(data or {})
        from contextlib import nullcontext

        with nullcontext(conn) if conn is not None else auth_connection() as write_conn:
            recipient = write_conn.execute(
                "SELECT user_id FROM users WHERE email = %s", (user_email,)
            ).fetchone()
            if recipient is None:
                # A notice is a user's; an address with no account has nobody
                # to read it, and storing it anyway only grows the table.
                log.debug("notification %s for %r has no recipient account", notif_type, user_email)
                return ""
            user_id = recipient["user_id"] if isinstance(recipient, dict) else recipient[0]
            write_conn.execute(
                """
                INSERT INTO notifications (
                    id,
                    user_id,
                    type,
                    title,
                    body,
                    data,
                    read,
                    created_at,
                    action_url,
                    entity_type,
                    entity_id,
                    priority
                )
                VALUES (%s, %s, %s, %s, %s, %s, 0, %s, %s, %s, %s, %s)
                """,
                (
                    nid,
                    user_id,
                    notif_type,
                    title,
                    body,
                    Jsonb(payload),
                    time.time(),
                    action_url,
                    entity_type,
                    entity_id,
                    priority,
                ),
            )

        if conn is None:
            NotificationStore.deliver(nid)
        return nid

    @staticmethod
    def deliver(notification_id: str) -> None:
        """Send the optional push projection of an already committed notice."""
        try:
            with auth_connection() as conn:
                row = conn.execute(
                    f"SELECT {_NOTIFICATION_COLUMNS} {_NOTIFICATION_FROM} WHERE n.id=%s",
                    (notification_id,),
                ).fetchone()
            if row is None:
                return
            from web_push import deliver_web_push_notification

            deliver_web_push_notification(
                row["user_email"],
                {
                    key: row[key]
                    for key in (
                        "id",
                        "type",
                        "title",
                        "body",
                        "data",
                        "action_url",
                        "entity_type",
                        "entity_id",
                        "priority",
                    )
                },
            )
        except Exception as exc:
            log.debug("Web push delivery error: %s", exc)

    @staticmethod
    def list_for_user(user_email: str, unread_only: bool = False, limit: int = 50) -> list[dict]:
        with auth_connection() as conn:
            sql = (
                f"SELECT {_NOTIFICATION_COLUMNS} {_NOTIFICATION_FROM} "
                f"WHERE n.user_id = {_USER_ID_OF}"
            )
            params: list = [user_email]
            if unread_only:
                sql += " AND n.read = 0"
            sql += " ORDER BY n.created_at DESC LIMIT %s"
            params.append(limit)
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def unread_count(user_email: str) -> int:
        with auth_connection() as conn:
            row = conn.execute(
                f"SELECT COUNT(*) as c FROM notifications WHERE user_id = {_USER_ID_OF} AND read = 0",
                (user_email,),
            ).fetchone()
            return row["c"] if row else 0

    @staticmethod
    def total_count() -> int:
        with auth_connection() as conn:
            row = conn.execute("SELECT COUNT(*) as c FROM notifications").fetchone()
            return int(row["c"]) if row else 0

    @staticmethod
    def mark_read(notification_id: str, user_email: str) -> bool:
        with auth_connection() as conn:
            cur = conn.execute(
                f"UPDATE notifications SET read = 1 WHERE id = %s AND user_id = {_USER_ID_OF}",
                (notification_id, user_email),
            )
            return cur.rowcount > 0

    @staticmethod
    def mark_all_read(user_email: str) -> int:
        with auth_connection() as conn:
            cur = conn.execute(
                f"UPDATE notifications SET read = 1 WHERE user_id = {_USER_ID_OF} AND read = 0",
                (user_email,),
            )
            return cur.rowcount

    @staticmethod
    def delete_old(days: int = 30) -> int:
        cutoff = time.time() - days * 86400
        with auth_connection() as conn:
            cur = conn.execute("DELETE FROM notifications WHERE created_at < %s", (cutoff,))
            return cur.rowcount

    @staticmethod
    def delete(notification_id: str, user_email: str) -> bool:
        with auth_connection() as conn:
            cur = conn.execute(
                f"DELETE FROM notifications WHERE id = %s AND user_id = {_USER_ID_OF}",
                (notification_id, user_email),
            )
            return cur.rowcount > 0


class WebPushSubscriptionStore:
    """Stores active web push subscriptions for authenticated users."""

    @staticmethod
    def upsert(
        user_email: str,
        endpoint: str,
        p256dh: str,
        auth: str,
        *,
        user_agent: str = "",
    ) -> str:
        import uuid as _uuid

        subscription_id = f"wps-{_uuid.uuid4().hex[:12]}"
        now = time.time()

        with auth_connection() as conn:
            row = conn.execute(
                f"""
                INSERT INTO web_push_subscriptions (
                    id,
                    user_id,
                    endpoint,
                    p256dh,
                    auth,
                    user_agent,
                    created_at,
                    last_used_at,
                    revoked_at
                )
                VALUES (%s, {_USER_ID_OF}, %s, %s, %s, %s, %s, %s, NULL)
                ON CONFLICT (endpoint) DO UPDATE
                SET user_id = EXCLUDED.user_id,
                    p256dh = EXCLUDED.p256dh,
                    auth = EXCLUDED.auth,
                    user_agent = EXCLUDED.user_agent,
                    last_used_at = EXCLUDED.last_used_at,
                    revoked_at = NULL
                RETURNING id
                """,
                (subscription_id, user_email, endpoint, p256dh, auth, user_agent, now, now),
            ).fetchone()
            return row["id"] if row else subscription_id

    @staticmethod
    def list_active_for_user(user_email: str) -> list[dict]:
        with auth_connection() as conn:
            rows = conn.execute(
                f"""
                SELECT w.id, u.email AS user_email, w.user_id, w.endpoint, w.p256dh, w.auth,
                       w.user_agent, w.created_at, w.last_used_at, w.revoked_at
                FROM web_push_subscriptions w JOIN users u ON u.user_id = w.user_id
                WHERE w.user_id = {_USER_ID_OF} AND w.revoked_at IS NULL
                ORDER BY w.last_used_at DESC, w.created_at DESC
                """,
                (user_email,),
            ).fetchall()
            return [dict(row) for row in rows]

    @staticmethod
    def count_active_for_user(user_email: str) -> int:
        with auth_connection() as conn:
            row = conn.execute(
                f"""
                SELECT COUNT(*) AS count
                FROM web_push_subscriptions
                WHERE user_id = {_USER_ID_OF} AND revoked_at IS NULL
                """,
                (user_email,),
            ).fetchone()
            return int(row["count"]) if row else 0

    @staticmethod
    def count_active() -> int:
        with auth_connection() as conn:
            row = conn.execute("""
                SELECT COUNT(*) AS count
                FROM web_push_subscriptions
                WHERE revoked_at IS NULL
                """).fetchone()
            return int(row["count"]) if row else 0

    @staticmethod
    def count_revoked() -> int:
        with auth_connection() as conn:
            row = conn.execute("""
                SELECT COUNT(*) AS count
                FROM web_push_subscriptions
                WHERE revoked_at IS NOT NULL
                """).fetchone()
            return int(row["count"]) if row else 0

    @staticmethod
    def count_stale_active(max_age_days: int = 30) -> int:
        cutoff = time.time() - max(max_age_days, 1) * 86400
        with auth_connection() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS count
                FROM web_push_subscriptions
                WHERE revoked_at IS NULL
                  AND last_used_at < %s
                """,
                (cutoff,),
            ).fetchone()
            return int(row["count"]) if row else 0

    @staticmethod
    def revoke(user_email: str, endpoint: str) -> bool:
        with auth_connection() as conn:
            cur = conn.execute(
                f"""
                UPDATE web_push_subscriptions
                SET revoked_at = %s
                WHERE user_id = {_USER_ID_OF} AND endpoint = %s AND revoked_at IS NULL
                """,
                (time.time(), user_email, endpoint),
            )
            return cur.rowcount > 0

    @staticmethod
    def delete_revoked_older_than(days: int = 30) -> int:
        cutoff = time.time() - max(days, 1) * 86400
        with auth_connection() as conn:
            cur = conn.execute(
                """
                DELETE FROM web_push_subscriptions
                WHERE revoked_at IS NOT NULL
                  AND revoked_at < %s
                """,
                (cutoff,),
            )
            return cur.rowcount

    @staticmethod
    def revoke_endpoint(endpoint: str) -> bool:
        with auth_connection() as conn:
            cur = conn.execute(
                """
                UPDATE web_push_subscriptions
                SET revoked_at = %s
                WHERE endpoint = %s AND revoked_at IS NULL
                """,
                (time.time(), endpoint),
            )
            return cur.rowcount > 0

    @staticmethod
    def touch(endpoint: str) -> None:
        with auth_connection() as conn:
            conn.execute(
                "UPDATE web_push_subscriptions SET last_used_at = %s WHERE endpoint = %s",
                (time.time(), endpoint),
            )


# Masked API key form. Revocation matches this exact string, and the assistant
# shows the same one. 12 + 4 is what key deletion has always compared.
API_KEY_PREVIEW_PREFIX_LEN = 12
API_KEY_PREVIEW_SUFFIX_LEN = 4


def api_key_preview(key: str) -> str:
    """The masked key name shown to a person and accepted by revocation."""
    text = key or ""
    if len(text) <= API_KEY_PREVIEW_PREFIX_LEN + API_KEY_PREVIEW_SUFFIX_LEN:
        return text
    return text[:API_KEY_PREVIEW_PREFIX_LEN] + "..." + text[-API_KEY_PREVIEW_SUFFIX_LEN:]


# Global event bus instance
event_bus = PgEventBus()


def emit_event(event_type, data):
    """Convenience: emit a scheduler event for dashboard SSE streaming."""
    event_bus.notify(event_type, data)


def start_pg_listen(callback, channel="xcelsior_events", *, stop_event=None):
    """Start a background thread that LISTENs on a Postgres channel.

    When a NOTIFY arrives, `callback(event_type, data)` is called.
    This bridges PgEventBus → SSE delivery in multi-process deployments.

    Only starts if DB_BACKEND is 'postgres' or 'dual'.
    A supplied ``stop_event`` makes the listener lifecycle-owned and joinable.
    Returns the thread (or None if not applicable).
    """
    if DB_BACKEND not in ("postgres", "dual"):
        # SQLite mode: register callback directly as in-memory listener
        def _adapter(event):
            cursor = event.get("cursor")
            try:
                if cursor:
                    callback(event.get("type", "message"), event.get("data", {}), cursor=cursor)
                else:
                    callback(event.get("type", "message"), event.get("data", {}))
            except TypeError:
                callback(event.get("type", "message"), event.get("data", {}))

        event_bus.add_listener(_adapter)
        log.info("PgEventBus: registered in-memory listener (SQLite mode)")
        return None

    def _listen_loop():
        import select

        while stop_event is None or not stop_event.is_set():
            conn = None
            try:
                # Dedicated connection for LISTEN (not from pool)
                import psycopg
                from psycopg import sql

                conn = psycopg.connect(resolve_postgres_dsn(), autocommit=True)
                # Compose the channel as an identifier rather than f-string
                # interpolation — keeps it injection-safe and satisfies
                # psycopg's LiteralString-typed query overload.
                conn.execute(sql.SQL("LISTEN {}").format(sql.Identifier(channel)))
                log.info("PgEventBus: LISTEN started on channel '%s'", channel)

                while stop_event is None or not stop_event.is_set():
                    # Use select() to wait for notifications without busy-polling
                    poll_timeout = 1.0 if stop_event is not None else 30.0
                    ready = select.select([conn.fileno()], [], [], poll_timeout)
                    if stop_event is not None and stop_event.is_set():
                        break
                    if ready == ([], [], []):
                        # Timeout — send a keepalive query. The notifies()
                        # generator below has already ended, so this does not
                        # wait on the connection lock.
                        conn.execute("SELECT 1")
                        continue

                    # Drain every notification already queued. timeout=0 polls
                    # once and lets the generator finish, which releases the
                    # connection lock. Leaving notifies() suspended holds that
                    # lock, and the next keepalive waits forever.
                    gen = conn.notifies(timeout=0)
                    try:
                        for notify in gen:
                            try:
                                payload = json.loads(notify.payload)
                                event_type = payload.get("type", "message")
                                event_data = payload.get("data", {})
                                cursor = payload.get("cursor")
                                try:
                                    if cursor:
                                        callback(event_type, event_data, cursor=cursor)
                                    else:
                                        callback(event_type, event_data)
                                except TypeError:
                                    callback(event_type, event_data)
                            except (json.JSONDecodeError, AttributeError):
                                pass
                    finally:
                        gen.close()
            except Exception as e:
                if stop_event is not None and stop_event.is_set():
                    break
                log.warning("PgEventBus LISTEN error: %s — reconnecting in 5s", e)
                if stop_event is None:
                    time.sleep(5)
                elif stop_event.wait(5):
                    break
            finally:
                # Close on EVERY exit path (stop, error, reconnect). A LISTEN
                # connection abandoned open by an exiting thread leaves the
                # server backend blocked in ClientWrite forever once its send
                # buffer fills — and one such backend stalls every
                # DROP DATABASE on the cluster at the ProcSignalBarrier
                # (observed: 18 stuck drops behind 2 leaked worker listeners).
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

    t = threading.Thread(target=_listen_loop, daemon=True, name="pg-listen")
    t.start()
    return t


# ────────────────────────────────────────────────────────────────────
# MFA Store
# ────────────────────────────────────────────────────────────────────


class MfaStore:
    """MFA methods, backup codes, and challenges backed by PostgreSQL."""

    # ── Methods ──

    @staticmethod
    def list_methods(email: str) -> list[dict]:
        with auth_connection() as conn:
            rows = conn.execute(
                f"SELECT {_MFA_METHOD_COLUMNS} {_MFA_METHOD_FROM} "
                f"WHERE m.user_id = {_USER_ID_OF} ORDER BY m.created_at",
                (email,),
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def get_method(method_id: int) -> dict | None:
        with auth_connection() as conn:
            row = conn.execute(
                f"SELECT {_MFA_METHOD_COLUMNS} {_MFA_METHOD_FROM} WHERE m.id = %s",
                (method_id,),
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def get_method_by_type(email: str, method_type: str) -> dict | None:
        with auth_connection() as conn:
            row = conn.execute(
                f"SELECT {_MFA_METHOD_COLUMNS} {_MFA_METHOD_FROM} "
                f"WHERE m.user_id = {_USER_ID_OF} AND m.method_type = %s AND m.enabled = 1",
                (email, method_type),
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def create_method(data: dict) -> int:
        with auth_connection() as conn:
            row = conn.execute(
                f"""
                INSERT INTO mfa_methods (user_id, method_type, secret, phone_number,
                    credential_id, public_key, sign_count, device_name, enabled, created_at)
                VALUES ({_USER_ID_OF}, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    data["email"],
                    data["method_type"],
                    data.get("secret"),
                    data.get("phone_number"),
                    data.get("credential_id"),
                    data.get("public_key"),
                    data.get("sign_count", 0),
                    data.get("device_name"),
                    data.get("enabled", 1),
                    data.get("created_at", time.time()),
                ),
            ).fetchone()
            return row["id"]

    @staticmethod
    def delete_method(method_id: int, email: str) -> None:
        with auth_connection() as conn:
            conn.execute(
                f"DELETE FROM mfa_methods WHERE id = %s AND user_id = {_USER_ID_OF}",
                (method_id, email),
            )

    @staticmethod
    def delete_methods_by_type(email: str, method_type: str) -> None:
        with auth_connection() as conn:
            conn.execute(
                f"DELETE FROM mfa_methods WHERE user_id = {_USER_ID_OF} AND method_type = %s",
                (email, method_type),
            )

    # ── Passkey helpers ──

    @staticmethod
    def get_passkey_by_credential(credential_id: str) -> dict | None:
        with auth_connection() as conn:
            row = conn.execute(
                f"SELECT {_MFA_METHOD_COLUMNS} {_MFA_METHOD_FROM} "
                "WHERE m.credential_id = %s AND m.method_type = 'passkey' AND m.enabled = 1",
                (credential_id,),
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def update_passkey_sign_count(method_id: int, sign_count: int) -> None:
        with auth_connection() as conn:
            conn.execute(
                "UPDATE mfa_methods SET sign_count = %s WHERE id = %s",
                (sign_count, method_id),
            )

    # ── Backup Codes ──

    @staticmethod
    def list_backup_codes(email: str) -> list[dict]:
        with auth_connection() as conn:
            rows = conn.execute(
                "SELECT b.id, u.email, b.user_id, b.code_hash, b.used, b.created_at "
                "FROM mfa_backup_codes b JOIN users u ON u.user_id = b.user_id "
                f"WHERE b.user_id = {_USER_ID_OF} ORDER BY b.id",
                (email,),
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def create_backup_codes(email: str, code_hashes: list[str]) -> None:
        now = time.time()
        with auth_connection() as conn:
            # Delete old codes
            conn.execute(f"DELETE FROM mfa_backup_codes WHERE user_id = {_USER_ID_OF}", (email,))
            for h in code_hashes:
                conn.execute(
                    "INSERT INTO mfa_backup_codes (user_id, code_hash, used, created_at) "
                    f"VALUES ({_USER_ID_OF}, %s, 0, %s)",
                    (email, h, now),
                )

    @staticmethod
    def use_backup_code(email: str, code_hash: str) -> bool:
        """Mark one unused backup code used. Only one caller can win the row."""
        with auth_connection() as conn:
            cur = conn.execute(
                f"UPDATE mfa_backup_codes SET used = 1 WHERE user_id = {_USER_ID_OF} "
                "AND code_hash = %s AND used = 0",
                (email, code_hash),
            )
            return cur.rowcount == 1

    # ── Challenges ──

    @staticmethod
    def create_challenge(data: dict) -> None:
        with auth_connection() as conn:
            conn.execute(
                f"""
                INSERT INTO mfa_challenges (challenge_id, user_id, session_token, challenge_data, created_at, expires_at)
                VALUES (%s, {_USER_ID_OF}, %s, %s, %s, %s)
                """,
                (
                    data["challenge_id"],
                    data["email"],
                    data.get("session_token"),
                    data.get("challenge_data"),
                    data.get("created_at", time.time()),
                    data["expires_at"],
                ),
            )

    @staticmethod
    def get_challenge(challenge_id: str) -> dict | None:
        with auth_connection() as conn:
            row = conn.execute(
                "SELECT c.challenge_id, u.email, c.user_id, c.session_token, c.challenge_data, "
                "c.created_at, c.expires_at "
                "FROM mfa_challenges c JOIN users u ON u.user_id = c.user_id "
                "WHERE c.challenge_id = %s",
                (challenge_id,),
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def delete_challenge(challenge_id: str) -> None:
        with auth_connection() as conn:
            conn.execute("DELETE FROM mfa_challenges WHERE challenge_id = %s", (challenge_id,))

    @staticmethod
    def cleanup_expired_challenges() -> None:
        with auth_connection() as conn:
            conn.execute("DELETE FROM mfa_challenges WHERE expires_at < %s", (time.time(),))


#: Every client column except the creator's address, which is read from the
#: creator's account (164/165): a connector belongs to a user id, and the address
#: is whatever that user's is now. NULL when no account created it.
_CLIENT_COLUMNS = (
    "client_id, client_name, client_type, redirect_uris, grant_types, scopes, "
    "client_secret_hash, client_secret_salt, client_secret_preview, is_first_party, "
    "status, last_used, created_at, updated_at, workspace_customer_id, team_id, "
    "is_system_managed, registration_source, resource_audience, registration_expires_at, "
    "client_uri, logo_uri, policy_uri, tos_uri, software_id, software_version, contacts, "
    "permission_preset, created_by_user_id, "
    "(SELECT u.email FROM users u WHERE u.user_id = oauth_clients.created_by_user_id) "
    "AS created_by_email"
)


class OAuthStore:
    @staticmethod
    def update_client(
        client_id: str,
        updates: dict,
        created_by_email: str | None = None,
        *,
        actor: object,
    ) -> bool:
        allowed = {
            "client_name",
            "redirect_uris",
            "grant_types",
            "scopes",
            "status",
            "permission_preset",
        }
        fields = {k: v for k, v in updates.items() if k in allowed}
        # The lock, not the door (#16). Enforced here so a caller cannot omit it
        # by not knowing about it: registration was guarded and the update path was
        # not, which left a two-request escalation open after the first fix.
        # `actor` is required and has no default — a forgotten argument is a
        # TypeError rather than a silent exemption.
        assert_delegable(fields.get("scopes"), actor=actor)

        if not fields:
            return False
        # Wrap JSONB fields for psycopg3
        from psycopg.types.json import Jsonb

        for k in ["redirect_uris", "grant_types", "scopes"]:
            if k in fields:
                fields[k] = Jsonb(list(fields[k]))
        set_clause = ", ".join(f"{k} = %s" for k in fields)
        values = list(fields.values())
        values.append(time.time())
        set_clause += ", updated_at = %s"
        if created_by_email:
            values.extend([client_id, created_by_email])
            where = "client_id = %s AND created_by_user_id = (SELECT user_id FROM users WHERE email = %s) AND is_first_party = 0"
        else:
            values.append(client_id)
            where = "client_id = %s"
        with auth_connection() as conn:
            cur = conn.execute(
                cast(Any, f"UPDATE oauth_clients SET {set_clause} WHERE {where}"),
                values,
            )
            return cur.rowcount > 0

    @staticmethod
    def _workspace_where(
        client_id: str,
        *,
        workspace_customer_id: str,
        personal_customer_id: str,
        user_email: str,
    ) -> tuple[str, list]:
        if workspace_customer_id == personal_customer_id:
            return (
                "client_id = %s AND created_by_user_id = (SELECT user_id FROM users WHERE email = %s) AND is_first_party = 0 "
                "AND (workspace_customer_id = %s OR workspace_customer_id IS NULL)",
                [client_id, user_email, workspace_customer_id],
            )
        return (
            "client_id = %s AND workspace_customer_id = %s AND is_first_party = 0",
            [client_id, workspace_customer_id],
        )

    @staticmethod
    def update_client_in_workspace(
        client_id: str,
        updates: dict,
        *,
        workspace_customer_id: str,
        personal_customer_id: str,
        user_email: str,
        actor: object,
    ) -> bool:
        allowed = {"client_name", "redirect_uris", "grant_types", "scopes", "status"}
        # The lock, not the door (#16). Enforced here so a caller cannot omit it
        # by not knowing about it: registration was guarded and the update path was
        # not, which left a two-request escalation open after the first fix.
        # `actor` is required and has no default — a forgotten argument is a
        # TypeError rather than a silent exemption.
        assert_delegable(updates.get("scopes"), actor=actor)

        fields = {k: v for k, v in updates.items() if k in allowed}
        if not fields:
            return False
        from psycopg.types.json import Jsonb

        for k in ["redirect_uris", "grant_types", "scopes"]:
            if k in fields:
                fields[k] = Jsonb(list(fields[k]))
        set_clause = ", ".join(f"{k} = %s" for k in fields)
        values = list(fields.values())
        values.append(time.time())
        set_clause += ", updated_at = %s"
        where, where_vals = OAuthStore._workspace_where(
            client_id,
            workspace_customer_id=workspace_customer_id,
            personal_customer_id=personal_customer_id,
            user_email=user_email,
        )
        values.extend(where_vals)
        with auth_connection() as conn:
            cur = conn.execute(
                cast(Any, f"UPDATE oauth_clients SET {set_clause} WHERE {where}"),
                values,
            )
            return cur.rowcount > 0

    @staticmethod
    def rotate_client_secret_in_workspace(
        client_id: str,
        new_secret_hash: str,
        new_secret_salt: str,
        new_secret_preview: str,
        *,
        workspace_customer_id: str,
        personal_customer_id: str,
        user_email: str,
    ) -> bool:
        set_clause = (
            "client_secret_hash = %s, client_secret_salt = %s, "
            "client_secret_preview = %s, updated_at = %s"
        )
        values = [new_secret_hash, new_secret_salt, new_secret_preview, time.time()]
        where, where_vals = OAuthStore._workspace_where(
            client_id,
            workspace_customer_id=workspace_customer_id,
            personal_customer_id=personal_customer_id,
            user_email=user_email,
        )
        values.extend(where_vals)
        with auth_connection() as conn:
            cur = conn.execute(
                cast(Any, f"UPDATE oauth_clients SET {set_clause} WHERE {where}"),
                values,
            )
            return cur.rowcount > 0

    @staticmethod
    def rotate_client_secret(
        client_id: str,
        new_secret_hash: str,
        new_secret_salt: str,
        new_secret_preview: str,
        created_by_email: str | None = None,
    ) -> bool:
        set_clause = (
            "client_secret_hash = %s, client_secret_salt = %s, "
            "client_secret_preview = %s, updated_at = %s"
        )
        values = [new_secret_hash, new_secret_salt, new_secret_preview, time.time()]
        if created_by_email:
            values.extend([client_id, created_by_email])
            where = "client_id = %s AND created_by_user_id = (SELECT user_id FROM users WHERE email = %s) AND is_first_party = 0"
        else:
            values.append(client_id)
            where = "client_id = %s"
        with auth_connection() as conn:
            cur = conn.execute(f"UPDATE oauth_clients SET {set_clause} WHERE {where}", values)
            return cur.rowcount > 0

    @staticmethod
    def set_client_status(client_id: str, status: str, created_by_email: str | None = None) -> bool:
        values = [status, time.time()]
        if created_by_email:
            values.extend([client_id, created_by_email])
            where = "client_id = %s AND created_by_user_id = (SELECT user_id FROM users WHERE email = %s) AND is_first_party = 0"
        else:
            values.append(client_id)
            where = "client_id = %s"
        with auth_connection() as conn:
            cur = conn.execute(
                f"UPDATE oauth_clients SET status = %s, updated_at = %s WHERE {where}", values
            )
            return cur.rowcount > 0

    @staticmethod
    def update_last_used(client_id: str):
        with auth_connection() as conn:
            conn.execute(
                "UPDATE oauth_clients SET last_used = %s WHERE client_id = %s",
                (time.time(), client_id),
            )

    @staticmethod
    def create_client(client: dict, *, actor: object) -> None:
        from psycopg.types.json import Jsonb

        # The lock, not the door (#16). Enforced here so a caller cannot omit it
        # by not knowing about it: registration was guarded and the update path was
        # not, which left a two-request escalation open after the first fix.
        # `actor` is required and has no default — a forgotten argument is a
        # TypeError rather than a silent exemption.
        assert_delegable(client.get("scopes"), actor=actor)

        with auth_connection() as conn:
            conn.execute(
                """
                INSERT INTO oauth_clients (
                    client_id,
                    client_name,
                    client_type,
                    redirect_uris,
                    grant_types,
                    scopes,
                    client_secret_hash,
                    client_secret_salt,
                    client_secret_preview,
                    created_by_user_id,
                    is_first_party,
                    workspace_customer_id,
                    team_id,
                    is_system_managed,
                    created_at,
                    updated_at,
                    registration_source,
                    resource_audience,
                    registration_expires_at,
                    client_uri,
                    logo_uri,
                    policy_uri,
                    tos_uri,
                    software_id,
                    software_version,
                    contacts
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s,
                        (SELECT user_id FROM users WHERE email = %s),
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (client_id) DO UPDATE SET
                    client_name = EXCLUDED.client_name,
                    client_type = EXCLUDED.client_type,
                    redirect_uris = EXCLUDED.redirect_uris,
                    grant_types = EXCLUDED.grant_types,
                    scopes = EXCLUDED.scopes,
                    client_secret_hash = EXCLUDED.client_secret_hash,
                    client_secret_salt = EXCLUDED.client_secret_salt,
                    client_secret_preview = EXCLUDED.client_secret_preview,
                    created_by_user_id = EXCLUDED.created_by_user_id,
                    is_first_party = EXCLUDED.is_first_party,
                    is_system_managed = EXCLUDED.is_system_managed,
                    updated_at = EXCLUDED.updated_at,
                    registration_source = EXCLUDED.registration_source,
                    resource_audience = EXCLUDED.resource_audience,
                    registration_expires_at = EXCLUDED.registration_expires_at,
                    client_uri = EXCLUDED.client_uri,
                    logo_uri = EXCLUDED.logo_uri,
                    policy_uri = EXCLUDED.policy_uri,
                    tos_uri = EXCLUDED.tos_uri,
                    software_id = EXCLUDED.software_id,
                    software_version = EXCLUDED.software_version,
                    contacts = EXCLUDED.contacts
                """,
                (
                    client["client_id"],
                    client["client_name"],
                    client["client_type"],
                    Jsonb(list(client.get("redirect_uris") or [])),
                    Jsonb(list(client.get("grant_types") or [])),
                    Jsonb(list(client.get("scopes") or [])),
                    client.get("client_secret_hash"),
                    client.get("client_secret_salt"),
                    client.get("client_secret_preview"),
                    client.get("created_by_email"),
                    int(client.get("is_first_party", 0)),
                    client.get("workspace_customer_id"),
                    client.get("team_id"),
                    int(client.get("is_system_managed", 0)),
                    client.get("created_at", time.time()),
                    client.get("updated_at", time.time()),
                    client.get("registration_source", "manual"),
                    client.get("resource_audience"),
                    client.get("registration_expires_at"),
                    client.get("client_uri"),
                    client.get("logo_uri"),
                    client.get("policy_uri"),
                    client.get("tos_uri"),
                    client.get("software_id"),
                    client.get("software_version"),
                    Jsonb(list(client.get("contacts") or [])),
                ),
            )

    @staticmethod
    def get_client(client_id: str) -> dict | None:
        with auth_connection() as conn:
            row = conn.execute(
                f"SELECT {_CLIENT_COLUMNS} FROM oauth_clients WHERE client_id = %s",
                (client_id,),
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def revoke_client_credential(
        jti: str, tenant_id: str, client_id: str, expires_at: float
    ) -> None:
        """Reject this machine token until the expiry it already carries."""
        if not jti:
            return
        with auth_connection() as conn:
            conn.execute(
                """
                INSERT INTO oauth_revoked_jtis
                    (jti, tenant_id, client_id, expires_at)
                VALUES (%s, %s, %s, to_timestamp(%s))
                ON CONFLICT (jti) DO NOTHING
                """,
                (jti, tenant_id or "", client_id or "", float(expires_at or 0)),
            )

    @staticmethod
    def client_credential_revoked(jti: str) -> bool:
        if not jti:
            return False
        with auth_connection() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM oauth_revoked_jtis
                 WHERE jti = %s AND expires_at > clock_timestamp()
                """,
                (jti,),
            ).fetchone()
        return row is not None

    @staticmethod
    def list_clients(
        created_by_email: str | None = None,
        *,
        workspace_customer_id: str | None = None,
        personal_customer_id: str | None = None,
    ) -> list[dict]:
        with auth_connection() as conn:
            if created_by_email is None:
                rows = conn.execute(
                    f"SELECT {_CLIENT_COLUMNS} FROM oauth_clients ORDER BY created_at DESC"
                ).fetchall()
            elif workspace_customer_id:
                if personal_customer_id and workspace_customer_id == personal_customer_id:
                    rows = conn.execute(
                        f"""
                        SELECT {_CLIENT_COLUMNS} FROM oauth_clients
                         WHERE created_by_user_id = (SELECT user_id FROM users WHERE email = %s)
                           AND is_first_party = 0
                           AND (
                                workspace_customer_id = %s
                                OR workspace_customer_id IS NULL
                           )
                         ORDER BY created_at DESC
                        """,
                        (created_by_email, workspace_customer_id),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        f"""
                        SELECT {_CLIENT_COLUMNS} FROM oauth_clients
                         WHERE is_first_party = 0
                           AND workspace_customer_id = %s
                         ORDER BY created_at DESC
                        """,
                        (workspace_customer_id,),
                    ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT {_CLIENT_COLUMNS} FROM oauth_clients
                     WHERE created_by_user_id = (SELECT user_id FROM users WHERE email = %s) OR is_first_party = 1
                     ORDER BY created_at DESC
                    """,
                    (created_by_email,),
                ).fetchall()
            return [dict(row) for row in rows]

    @staticmethod
    def get_system_managed_client(created_by_email: str, client_name: str) -> dict | None:
        """Look up a per-user, system-managed client (e.g. the MCP quick-connect
        client) — these are excluded from the user-facing OAuth client list."""
        with auth_connection() as conn:
            row = conn.execute(
                f"""
                SELECT {_CLIENT_COLUMNS} FROM oauth_clients
                 WHERE created_by_user_id = (SELECT user_id FROM users WHERE email = %s) AND client_name = %s AND is_system_managed = 1
                 ORDER BY created_at DESC
                 LIMIT 1
                """,
                (created_by_email, client_name),
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def delete_client(client_id: str, created_by_email: str | None = None) -> bool:
        with auth_connection() as conn:
            if created_by_email:
                cur = conn.execute(
                    "DELETE FROM oauth_clients WHERE client_id = %s AND created_by_user_id = (SELECT user_id FROM users WHERE email = %s) AND is_first_party = 0",
                    (client_id, created_by_email),
                )
            else:
                cur = conn.execute("DELETE FROM oauth_clients WHERE client_id = %s", (client_id,))
            return cur.rowcount > 0

    @staticmethod
    def delete_client_in_workspace(
        client_id: str,
        *,
        workspace_customer_id: str,
        personal_customer_id: str,
        user_email: str,
    ) -> bool:
        with auth_connection() as conn:
            if workspace_customer_id == personal_customer_id:
                cur = conn.execute(
                    """
                    DELETE FROM oauth_clients
                     WHERE client_id = %s
                       AND created_by_user_id = (SELECT user_id FROM users WHERE email = %s)
                       AND is_first_party = 0
                       AND (workspace_customer_id = %s OR workspace_customer_id IS NULL)
                    """,
                    (client_id, user_email, workspace_customer_id),
                )
            else:
                cur = conn.execute(
                    """
                    DELETE FROM oauth_clients
                     WHERE client_id = %s
                       AND workspace_customer_id = %s
                       AND is_first_party = 0
                    """,
                    (client_id, workspace_customer_id),
                )
            return cur.rowcount > 0

    @staticmethod
    def create_refresh_token(token_data: dict) -> None:
        from psycopg.types.json import Jsonb

        with auth_connection() as conn:
            conn.execute(
                """
                INSERT INTO oauth_refresh_tokens (
                    token_id,
                    token_hash,
                    family_id,
                    parent_token_id,
                    session_token,
                    client_id,
                    user_id,
                    session_type,
                    scopes,
                    audience,
                    created_at,
                    expires_at,
                    consumed_at,
                    revoked_at,
                    replaced_by_token_id,
                    reuse_detected_at
                )
                VALUES (%s, %s, %s, %s, %s, %s,
                        COALESCE(%s, (SELECT user_id FROM users WHERE email = %s)),
                        %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    token_data["token_id"],
                    token_data["token_hash"],
                    token_data["family_id"],
                    token_data.get("parent_token_id"),
                    token_data.get("session_token"),
                    token_data["client_id"],
                    token_data.get("user_id") or None,
                    token_data.get("email"),
                    token_data.get("session_type", "browser"),
                    Jsonb(list(token_data.get("scopes") or [])),
                    token_data.get("audience", "xcelsior-api"),
                    token_data.get("created_at", time.time()),
                    token_data["expires_at"],
                    token_data.get("consumed_at"),
                    token_data.get("revoked_at"),
                    token_data.get("replaced_by_token_id"),
                    token_data.get("reuse_detected_at"),
                ),
            )

    @staticmethod
    def get_refresh_token(token_hash: str) -> dict | None:
        with auth_connection() as conn:
            row = conn.execute(
                "SELECT r.token_id, r.token_hash, r.family_id, r.parent_token_id, "
                "r.session_token, r.client_id, u.email, r.user_id, r.session_type, r.scopes, "
                "r.audience, r.created_at, r.expires_at, r.consumed_at, r.revoked_at, "
                "r.replaced_by_token_id, r.reuse_detected_at "
                "FROM oauth_refresh_tokens r LEFT JOIN users u ON u.user_id = r.user_id "
                "WHERE r.token_hash = %s",
                (token_hash,),
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def mark_refresh_token_rotated(token_id: str, replaced_by_token_id: str) -> None:
        with auth_connection() as conn:
            conn.execute(
                """
                UPDATE oauth_refresh_tokens
                SET consumed_at = %s, replaced_by_token_id = %s
                WHERE token_id = %s
                """,
                (time.time(), replaced_by_token_id, token_id),
            )

    @staticmethod
    def revoke_refresh_family(family_id: str, *, reuse_detected: bool = False) -> None:
        now = time.time()
        with auth_connection() as conn:
            conn.execute(
                """
                UPDATE oauth_refresh_tokens
                SET revoked_at = COALESCE(revoked_at, %s),
                    reuse_detected_at = CASE WHEN %s THEN COALESCE(reuse_detected_at, %s) ELSE reuse_detected_at END
                WHERE family_id = %s
                """,
                (now, reuse_detected, now, family_id),
            )

    @staticmethod
    def delete_refresh_token_by_session(session_token: str) -> None:
        with auth_connection() as conn:
            conn.execute(
                "DELETE FROM oauth_refresh_tokens WHERE session_token = %s",
                (session_token,),
            )

    # ── Dynamic client registration lifecycle (RFC 7591) ──────────────

    @staticmethod
    def touch_registration(client_id: str, expires_at) -> None:
        """Push a dynamic registration's expiry out because it was just used.

        Expiry exists to garbage-collect registrations nobody ever completed a
        flow with — an open registration endpoint accumulates those. A client in
        active use must never expire underneath a working connector, so every
        successful authorization renews it.
        """
        with auth_connection() as conn:
            conn.execute(
                """
                UPDATE oauth_clients
                   SET registration_expires_at = %s, updated_at = %s
                 WHERE client_id = %s AND registration_expires_at IS NOT NULL
                """,
                (expires_at, time.time(), client_id),
            )

    @staticmethod
    def purge_expired_registrations(now=None) -> int:
        """Delete dynamic registrations whose window elapsed unused."""
        from datetime import UTC, datetime

        cutoff = now or datetime.now(UTC)
        with auth_connection() as conn:
            cur = conn.execute(
                """
                DELETE FROM oauth_clients
                 WHERE registration_expires_at IS NOT NULL
                   AND registration_expires_at < %s
                   AND is_first_party = 0
                """,
                (cutoff,),
            )
            return cur.rowcount or 0

    @staticmethod
    def count_registrations_since(since: float, *, source: str = "dcr") -> int:
        with auth_connection() as conn:
            row = conn.execute(
                "SELECT count(*) AS registrations FROM oauth_clients "
                "WHERE registration_source = %s AND created_at >= %s",
                (source, since),
            ).fetchone()
            return int(row["registrations"]) if row else 0


class ConsentStore:
    """Recorded user consent for a third-party OAuth client.

    A connector's authorization is a decision the user made once and can undo;
    treating it as a transient UI moment would mean re-prompting on every
    reconnect and having nothing to show — or revoke — afterwards. The row is
    the authority: `/oauth/authorize` skips the prompt only when a live grant
    already covers the exact scopes and resource being requested.
    """

    @staticmethod
    def get(user_id: str, client_id: str, resource: str = "") -> dict | None:
        with auth_connection() as conn:
            row = conn.execute(
                f"""
                SELECT {_GRANT_COLUMNS} {_GRANT_FROM}
                 WHERE g.user_id = %s AND g.client_id = %s AND g.resource = %s
                   AND g.revoked_at IS NULL
                """,
                (user_id, client_id, resource or ""),
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def record(
        *,
        grant_id: str,
        tenant_id: str,
        user_id: str,
        client_id: str,
        scopes: list[str],
        resource: str = "",
        surface: str = "unknown",
    ) -> None:
        from psycopg.types.json import Jsonb

        with auth_connection() as conn:
            conn.execute(
                """
                INSERT INTO oauth_consent_grants (
                    grant_id, tenant_id, user_id, client_id, resource,
                    scopes, surface
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (user_id, client_id, resource) DO UPDATE SET
                    scopes = EXCLUDED.scopes,
                    tenant_id = EXCLUDED.tenant_id,
                    surface = EXCLUDED.surface,
                    granted_at = now(),
                    revoked_at = NULL
                """,
                (
                    grant_id,
                    tenant_id,
                    user_id,
                    client_id,
                    resource or "",
                    Jsonb(sorted(set(scopes))),
                    surface or "unknown",
                ),
            )

    @staticmethod
    def touch(user_id: str, client_id: str, resource: str = "") -> None:
        with auth_connection() as conn:
            conn.execute(
                """
                UPDATE oauth_consent_grants SET last_used_at = now()
                 WHERE user_id = %s AND client_id = %s AND resource = %s
                """,
                (user_id, client_id, resource or ""),
            )

    @staticmethod
    def list_for_user(user_id: str) -> list[dict]:
        with auth_connection() as conn:
            rows = conn.execute(
                f"""
                SELECT {_GRANT_COLUMNS} {_GRANT_FROM}
                 WHERE g.user_id = %s AND g.revoked_at IS NULL
                 ORDER BY g.granted_at DESC
                """,
                (user_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    @staticmethod
    def revoke(user_id: str, client_id: str) -> int:
        """Withdraw consent for every resource this user granted this client."""
        with auth_connection() as conn:
            cur = conn.execute(
                """
                UPDATE oauth_consent_grants SET revoked_at = now()
                 WHERE user_id = %s AND client_id = %s AND revoked_at IS NULL
                """,
                (user_id, client_id),
            )
            return cur.rowcount or 0


class AgentKeyStore:
    """Durable storage for long-lived agent API keys (MCP + Agent Skill).

    Only the SHA-256 digest of a key is stored. ``key_prefix`` keeps a short
    display fragment so a key is identifiable in a list without ever holding
    the secret. Keys do not expire; they are revoked.
    """

    @staticmethod
    def create(
        *,
        key_id: str,
        user_id: str,
        tenant_id: str,
        client_id: str,
        name: str,
        key_prefix: str,
        key_hash: str,
        scopes: str,
        audience: str,
        key_ciphertext: str | None = None,
    ) -> None:
        with auth_connection() as conn:
            conn.execute(
                """
                INSERT INTO agent_api_keys
                    (key_id, user_id, tenant_id, client_id, name, key_prefix,
                     key_hash, scopes, audience, key_ciphertext)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    key_id,
                    user_id,
                    tenant_id,
                    client_id,
                    name,
                    key_prefix,
                    key_hash,
                    scopes,
                    audience,
                    key_ciphertext,
                ),
            )

    @staticmethod
    def get_live_by_hash(key_hash: str) -> dict | None:
        """Single indexed read on the request path. Revoked keys are invisible."""
        with auth_connection() as conn:
            row = conn.execute(
                "SELECT * FROM agent_api_keys WHERE key_hash = %s AND revoked_at IS NULL",
                (key_hash,),
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def touch_last_used(key_id: str) -> None:
        """Record use. This is what tells the dashboard a key is live in a real
        config, and therefore that rotating it would break something."""
        with auth_connection() as conn:
            conn.execute(
                "UPDATE agent_api_keys SET last_used_at = now() WHERE key_id = %s",
                (key_id,),
            )

    @staticmethod
    def list_for_user(user_id: str, *, include_revoked: bool = False) -> list[dict]:
        clause = "" if include_revoked else " AND revoked_at IS NULL"
        with auth_connection() as conn:
            rows = conn.execute(
                cast(
                    Any,
                    f"SELECT * FROM agent_api_keys WHERE user_id = %s{clause} "
                    "ORDER BY created_at DESC",
                ),
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def revoke(key_id: str, user_id: str) -> bool:
        """Scoped to the owner so a key id alone cannot revoke someone else's key."""
        with auth_connection() as conn:
            cur = conn.execute(
                "UPDATE agent_api_keys SET revoked_at = now() "
                "WHERE key_id = %s AND user_id = %s AND revoked_at IS NULL",
                (key_id, user_id),
            )
            return cur.rowcount > 0

    @staticmethod
    def revoke_all_for_client(user_id: str, client_id: str) -> int:
        """Used when rotating: the previous key must stop working, or rotation
        just accumulates live credentials."""
        with auth_connection() as conn:
            cur = conn.execute(
                "UPDATE agent_api_keys SET revoked_at = now() "
                "WHERE user_id = %s AND client_id = %s AND revoked_at IS NULL",
                (user_id, client_id),
            )
            return cur.rowcount

    @staticmethod
    def set_scopes_for_client(user_id: str, client_id: str, scopes: str) -> int:
        """Change what this user's live keys for one client may do, in place.

        The key itself is untouched, so a config that already holds it keeps
        working with the new permissions. Validation reads this column on every
        request, so the change applies to the next call.
        """
        with auth_connection() as conn:
            cur = conn.execute(
                "UPDATE agent_api_keys SET scopes = %s "
                "WHERE user_id = %s AND client_id = %s AND revoked_at IS NULL",
                (scopes, user_id, client_id),
            )
            return cur.rowcount

    @staticmethod
    def rename(key_id: str, user_id: str, name: str) -> bool:
        with auth_connection() as conn:
            cur = conn.execute(
                "UPDATE agent_api_keys SET name = %s "
                "WHERE key_id = %s AND user_id = %s AND revoked_at IS NULL",
                (name, key_id, user_id),
            )
            return cur.rowcount > 0


class McpPermissionRequestStore:
    """An agent's requests for permissions its Quick Connect key lacks.

    A row is a question, never a grant. The grant is the key's scopes, written
    only when the signed-in owner approves. `decide` is a single conditional
    update, so two answers to one request cannot both land.
    """

    @staticmethod
    def create(
        *,
        request_id: str,
        code: str,
        tenant_id: str,
        user_id: str,
        client_id: str,
        key_id: str,
        surface: str,
        scopes: str,
        reason: str,
        ttl_seconds: int,
    ) -> dict:
        with auth_connection() as conn:
            row = conn.execute(
                """
                INSERT INTO mcp_permission_requests
                    (request_id, code, tenant_id, user_id, client_id, key_id,
                     surface, scopes, reason, expires_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s,
                        now() + make_interval(secs => %s))
                RETURNING *, (expires_at <= now()) AS is_expired
                """,
                (
                    request_id,
                    code,
                    tenant_id,
                    user_id,
                    client_id,
                    key_id,
                    surface,
                    scopes,
                    reason,
                    ttl_seconds,
                ),
            ).fetchone()
            return dict(row)

    @staticmethod
    def get_by_code(code: str) -> dict | None:
        with auth_connection() as conn:
            row = conn.execute(
                "SELECT *, (expires_at <= now()) AS is_expired "
                "FROM mcp_permission_requests WHERE code = %s",
                (code,),
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def list_open_for_key(tenant_id: str, key_id: str) -> list[dict]:
        """Pending and not yet expired, newest first."""
        with auth_connection() as conn:
            rows = conn.execute(
                """
                SELECT *, false AS is_expired FROM mcp_permission_requests
                 WHERE tenant_id = %s AND key_id = %s
                   AND status = 'pending' AND expires_at > now()
                 ORDER BY created_at DESC
                """,
                (tenant_id, key_id),
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def decide(code: str, user_id: str, status: str) -> dict | None:
        """Answer a request once. None when it is not this user's, was already
        answered, or has expired."""
        with auth_connection() as conn:
            row = conn.execute(
                """
                UPDATE mcp_permission_requests
                   SET status = %s, decided_at = now()
                 WHERE code = %s AND user_id = %s
                   AND status = 'pending' AND expires_at > now()
                RETURNING *, false AS is_expired
                """,
                (status, code, user_id),
            ).fetchone()
            return dict(row) if row else None
