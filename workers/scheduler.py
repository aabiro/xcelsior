# Xcelsior v2.0.0 — distributed GPU scheduler.
# Pull-based architecture. PostgreSQL + JSONB. Defense in depth. SSE dashboards.
# 20 phases + production hardening. No shortcuts. Ever upward.

import json
import logging
import math
import os
import re
import shlex
import shutil
import smtplib
import subprocess
import threading
import time
import urllib.request
import uuid
from contextlib import contextmanager, nullcontext
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import TYPE_CHECKING, Any, cast
from control_plane.contracts import require_whole_gpu_count

if TYPE_CHECKING:  # pragma: no cover - typing only
    from psycopg import Connection as PgConnection

from db import (
    get_engine,
    DatabaseOps,
    emit_event,
    DB_BACKEND,
)

# v2.1 modules — event sourcing, verification, billing, reputation
from events import (
    JobState,
    EventType,
    VALID_TRANSITIONS,
    get_event_store,
    get_state_machine,
)
from verification import get_verification_engine
from billing import get_billing_engine
from reputation import get_reputation_engine

HOSTS_FILE = os.environ.get(
    "XCELSIOR_HOSTS_FILE", os.path.join(os.path.dirname(__file__), "hosts.json")
)
JOBS_FILE = os.environ.get(
    "XCELSIOR_JOBS_FILE", os.path.join(os.path.dirname(__file__), "jobs.json")
)
LOG_FILE = os.environ.get(
    "XCELSIOR_LOG_FILE", os.path.join(os.path.dirname(__file__), "xcelsior.log")
)
DEFAULT_DB_FILE = os.path.join(os.path.dirname(__file__), "xcelsior.db")


def _db_path():
    return os.environ.get("XCELSIOR_DB_PATH", DEFAULT_DB_FILE)


# ── Phase 13: Security ───────────────────────────────────────────────

SSH_KEY_PATH = os.environ.get("XCELSIOR_SSH_KEY_PATH", os.path.expanduser("~/.ssh/xcelsior"))
SSH_USER = os.environ.get("XCELSIOR_SSH_USER", "xcelsior")
API_TOKEN = os.environ.get("XCELSIOR_API_TOKEN", "")

# Guard against concurrent process_queue / failover_and_reassign
_scheduler_lock = threading.Lock()


# ── Phase 7: Logging ─────────────────────────────────────────────────


def setup_logging(log_file=None, level=logging.INFO):
    """
    Log everything. Every move. Every crash. Every win.
    Console + file. No silent failures. Structured JSON with redaction (B7.2).
    """
    from structured_logging import configure_structured_logging

    log_file = log_file or LOG_FILE
    return configure_structured_logging(log_file=log_file, level=level)


log = setup_logging()


# ── Helpers ───────────────────────────────────────────────────────────

# Safe name pattern: alphanumeric, hyphens, underscores, dots, colons, slashes, and @
_SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9._:/@-]+$")

# Host-death detection grace period: don't mark a host dead (or requeue its
# jobs) until it has been unreachable for this many seconds. Prevents a brief
# systemd restart of the worker agent from cascading into container churn.
HOST_DEATH_GRACE_SEC = 120
# An agent heartbeats every 10 s. Nine missed in a row is not a slow network.
# HOST_DEATH_GRACE_SEC then applies on top before the host is marked dead.
AGENT_HEARTBEAT_STALE_SEC = int(os.environ.get("XCELSIOR_AGENT_HEARTBEAT_STALE_SEC", "90"))

# First-miss timestamps per host, used to enforce the grace period above.
_host_first_miss: dict = {}


def _validate_name(value, label="value"):
    """Reject shell-unsafe characters in names used in commands."""
    if not value or not _SAFE_NAME_RE.match(str(value)):
        raise ValueError(
            f"Invalid {label}: {value!r} — only alphanumeric, hyphens, underscores, dots, colons, slashes, and @ allowed"
        )
    return str(value)


def _coerce_list(value):
    """Normalize deserialized payloads to a list shape."""
    return value if isinstance(value, list) else []


def _active_backend() -> str:
    """Runtime backend for scheduler persistence (honours CI/test env overrides)."""
    return (os.environ.get("XCELSIOR_DB_BACKEND") or DB_BACKEND or "postgres").lower()


@contextmanager
def _db_connection():
    """Shared DB connection — SQLite in test/CI when configured, else PostgreSQL pool."""
    backend = _active_backend()
    if backend == "sqlite":
        from db import sqlite_connection

        with sqlite_connection() as conn:
            yield conn
        return

    from db import _get_pg_pool
    from psycopg.rows import dict_row

    pool = _get_pg_pool()
    with pool.connection() as conn:
        conn.row_factory = dict_row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


@contextmanager
def _atomic_mutation():
    """Execute a mutation in a single transaction."""
    backend = _active_backend()
    if backend == "sqlite":
        from db import sqlite_transaction

        with sqlite_transaction() as conn:
            yield conn
        return
    with _db_connection() as conn:
        yield conn


def _pg_conn(conn):
    """Narrow a dual-backend connection to psycopg for control-plane calls.

    ``_atomic_mutation`` yields either a sqlite3 or a psycopg connection.
    Every call site that reaches the control-plane helpers below is already
    guarded by ``_active_backend() == "postgres"``, but that runtime check
    is invisible to the type checker — this makes the narrowing explicit
    instead of leaving the union to be silently accepted.
    """
    return cast("PgConnection", conn)


def _namespace_key(path):
    return os.path.realpath(path)


def _decode_payload(payload) -> Any:
    # Returns decoded JSON — a dict for host/job records, occasionally a list,
    # or None on failure. Typed Any (like json.loads) so record accessors such
    # as host["status"] aren't mis-flagged as list-subscripts by the type
    # checker; the JSONB payloads are genuinely heterogeneous.
    if isinstance(payload, (dict, list)):
        return payload
    try:
        return json.loads(payload)
    except (TypeError, json.JSONDecodeError):
        return None


def _upsert_job_row(conn, job, *, admission_spec=None, admission_request=None):
    return DatabaseOps.upsert_job(
        conn,
        job,
        backend=_active_backend(),
        admission_spec=admission_spec,
        admission_request=admission_request,
    )


def _upsert_host_row(conn, host):
    DatabaseOps.upsert_host(conn, host, backend=_active_backend())


def _append_submission_outbox(conn, job_id):
    """Admission and its replay require one durable, immutable submission intent."""
    from control_plane.job_specs import validate_execution_spec
    from control_plane.outbox import append_event

    row = conn.execute("SELECT spec,spec_hash FROM jobs WHERE job_id=%s", (job_id,)).fetchone()
    if row is None:
        raise RuntimeError("native submission lost its admission")
    spec, digest = (row["spec"], row["spec_hash"]) if isinstance(row, dict) else row
    spec = validate_execution_spec(spec, digest, require_admission=True)
    append_event(
        _pg_conn(conn),
        aggregate_type="job",
        aggregate_id=str(job_id),
        event_type="job.v1.submitted",
        payload={"name": spec.get("name"), "tier": spec.get("tier")},
        idempotency_key=f"job_submitted:{job_id}",
    )


def _get_job_by_id_conn(conn, job_id):
    return DatabaseOps.get_job(conn, job_id, backend=_active_backend())


def _get_host_by_id_conn(conn, host_id):
    return DatabaseOps.get_host(conn, host_id, backend=_active_backend())


def _load_jobs_from_conn(conn, status=None):
    backend = _active_backend()
    if backend == "sqlite":
        return DatabaseOps.load_jobs(conn, status=status, backend=backend)
    if status:
        rows = conn.execute(
            """
            SELECT status, payload, spec,job_id,host_id,owner_id,tenant_id,team_id,error_message,exit_code,
                   priority,submitted_at,pricing_mode,wallet_hold_id
            FROM jobs
            WHERE status = %s
            ORDER BY submitted_at ASC, job_id ASC
            """,
            (status,),
        ).fetchall()
    else:
        rows = conn.execute("""
            SELECT status, payload, spec,job_id,host_id,owner_id,tenant_id,team_id,error_message,exit_code,
                   priority,submitted_at,pricing_mode,wallet_hold_id
            FROM jobs
            ORDER BY submitted_at ASC, job_id ASC
            """).fetchall()
    jobs = []
    for row in rows:
        item = _decode_payload(row["payload"])
        if isinstance(item, dict):
            from control_plane.job_specs import EXECUTION_FIELDS

            spec = _decode_payload(row["spec"])
            if isinstance(spec, dict):
                # Placement ownership must match native claim scope even when
                # observations drift. Name remains a mutable display label.
                item.update(
                    {
                        key: value
                        for key, value in spec.items()
                        if key in EXECUTION_FIELDS and key != "name"
                    }
                )
            # The indexed `status` column is authoritative; legacy reaper SQL
            # could update the column without syncing payload.status.
            col_status = row["status"] if isinstance(row, dict) else row[0]
            if col_status and item.get("status") != col_status:
                item["status"] = col_status
            item.update(
                job_id=row["job_id"],
                host_id=row["host_id"],
                owner=row["owner_id"],
                owner_id=row["owner_id"],
                tenant_id=row["tenant_id"],
                team_id=row["team_id"],
                error_message=row["error_message"],
                exit_code=row["exit_code"],
                # Columns, as in `DatabaseOps.get_job`: the queue orders by
                # them and settlement charges by pricing_mode.
                priority=row["priority"],
                submitted_at=row["submitted_at"],
                pricing_mode=row["pricing_mode"],
                wallet_hold_id=(
                    str(row["wallet_hold_id"]) if row["wallet_hold_id"] is not None else None
                ),
            )
            jobs.append(item)
    return jobs


def _load_hosts_from_conn(conn, active_only=False):
    return DatabaseOps.load_hosts(conn, active_only=active_only, backend=_active_backend())


# Fields a payload patch may never carry: they are columns (or shadow one in
# every read) owned by admission, placement and the lease engine. A display or
# runtime-metadata patch that wrote them back from a stale read is exactly how a
# concurrent placement was undone.
_JOB_PATCH_FORBIDDEN = frozenset(
    {
        "job_id",
        "status",
        "phase",
        "desired_state",
        "host_id",
        "priority",
        "submitted_at",
        "queued_at",
        "owner",
        "owner_id",
        "tenant_id",
        "team_id",
        "pricing_mode",
        "spot_rate_cad",
        "host_key_fingerprint",
        "spec",
        "spec_hash",
        "active_attempt_id",
        "generation",
        "version",
        "lifecycle_intent",
        "error_message",
        "exit_code",
    }
)


def _set_job_fields(job_id, **updates):
    """Patch payload fields for one job atomically.

    PostgreSQL: one row-locking ``UPDATE`` merges only the given payload keys,
    so a concurrent placement, lock or rename is never overwritten from a
    stale read. Authority columns are refused, not silently dropped.
    """
    if _active_backend() == "postgres":
        forbidden = sorted(set(updates) & _JOB_PATCH_FORBIDDEN)
        if forbidden:
            raise ValueError(f"job payload patch cannot set authority fields: {forbidden}")
        from psycopg.types.json import Jsonb

        with _atomic_mutation() as conn:
            row = conn.execute(
                "UPDATE jobs SET payload = COALESCE(payload, '{}'::jsonb) || %s::jsonb, "
                "version = version + 1, updated_at = clock_timestamp() "
                "WHERE job_id = %s RETURNING job_id",
                (Jsonb(json.loads(json.dumps(updates, default=str))), job_id),
            ).fetchone()
            if row is None:
                return None
            return _get_job_by_id_conn(conn, job_id)
    with _atomic_mutation() as conn:
        job = _get_job_by_id_conn(conn, job_id)
        if not job:
            return None
        job.update(updates)
        _upsert_job_row(conn, job)
        return job


def _set_host_fields(host_id, **updates):
    """Patch fields for one host atomically."""
    with _atomic_mutation() as conn:
        host = _get_host_by_id_conn(conn, host_id)
        if not host:
            return None
        host.update(updates)
        _upsert_host_row(conn, host)
        return host


def set_host_draining(host_id, draining=True, expected_version=None):
    """Mark a host as draining or restore it to its schedulable state."""
    if _active_backend() == "postgres":
        from control_plane.db import run_transaction
        from control_plane.host_lifecycle import set_draining

        return run_transaction(
            lambda conn: set_draining(
                conn, host_id=host_id, draining=draining, expected_version=expected_version
            ),
            what="host_drain",
        )
    with _atomic_mutation() as conn:
        host = _get_host_by_id_conn(conn, host_id)
        if not host:
            return None

        if draining:
            host["status"] = "draining"
            host["draining_since"] = time.time()
        else:
            host.pop("draining_since", None)
            host["status"] = "active" if host.get("admitted", False) else "pending"

        _upsert_host_row(conn, host)
        outbox_enqueued = False
        if _active_backend() == "postgres":
            from control_plane.outbox_runtime import try_append_lifecycle_outbox

            outbox_enqueued = try_append_lifecycle_outbox(
                _pg_conn(conn),
                aggregate_type="host",
                aggregate_id=str(host_id),
                event_type="host.v1.status_changed",
                payload={"status": host["status"]},
                idempotency_key=(
                    f"host_status:{host_id}:{host['status']}:"
                    f"{host.get('draining_since') or host.get('status')}:{time.time()}"
                ),
            )

    engine = get_engine()
    engine.mirror_to_secondary(DatabaseOps.upsert_host, host)
    if not outbox_enqueued:
        emit_event("host_update", {"host_id": host_id, "status": host["status"]})
    return host


def _load_state_list(path):
    """Read the database namespace; a path identifies a key, never a file."""
    namespace = _namespace_key(path)
    backend = _active_backend()
    with _db_connection() as conn:
        stored = DatabaseOps.get_state(conn, namespace, backend=backend)
        if stored is not None:
            return _coerce_list(stored)

    return []


def _save_state_list(path, data):
    """Replace the authoritative database value without creating a file mirror."""
    namespace = _namespace_key(path)
    backend = _active_backend()
    with _atomic_mutation() as conn:
        DatabaseOps.upsert_state(conn, namespace, data, backend=backend)


# ── Phase 1: Allocate ────────────────────────────────────────────────

_allocate_blocked_notified: dict[str, float] = {}

_ACTIVE_GPU_STATUSES = ("running", "starting", "assigned", "leased")


def _is_spot_job(job: dict) -> bool:
    """True when job should use spot capacity pools and preemptible semantics."""
    return bool(
        job.get("pricing_mode") == "spot"
        or job.get("preemptible")
        or job.get("spot")
        or job.get("tier") == "spot"
    )


def _host_gpu_count(host: dict) -> int:
    return max(1, int(host.get("gpu_count", 1) or 1))


def _host_physical_gpu_count(conn, host_id: str, existing: dict | None) -> int:
    """GPUs the host actually reported: its live physical device rows.

    Nothing in production writes ``payload.gpu_count`` and the heartbeat
    describes GPU0 only, so the payload value is a fallback for hosts whose
    physical inventory has not arrived yet (and for the SQLite backend).
    """
    if _active_backend() == "postgres":
        from control_plane.scheduler.filters import PHYSICAL_GPU_UUID_PATTERN

        row = conn.execute(
            "SELECT count(*) AS n FROM host_gpu_devices "
            "WHERE host_id=%s AND retired_at IS NULL AND gpu_uuid ~ %s",
            (host_id, PHYSICAL_GPU_UUID_PATTERN),
        ).fetchone()
        count = int((row["n"] if isinstance(row, dict) else row[0]) if row else 0)
        if count > 0:
            return count
    return max(1, int((existing or {}).get("gpu_count", 1) or 1))


def _host_spot_gpu_slots(host: dict) -> int:
    """GPUs on this host reserved for interruptible spot workloads."""
    total = _host_gpu_count(host)
    slots = host.get("spot_gpu_slots")
    if slots is None:
        return total
    return max(0, min(int(slots), total))


def _gpus_active_on_host(jobs: list[dict], host_id: str, *, spot_only: bool = False) -> int:
    used = 0
    for j in jobs:
        if j.get("host_id") != host_id:
            continue
        if j.get("status") not in _ACTIVE_GPU_STATUSES:
            continue
        if spot_only and not _is_spot_job(j):
            continue
        used += max(1, int(j.get("num_gpus", 1) or 1))
    return used


def host_accepts_spot_job(host: dict, job: dict, jobs: list[dict] | None = None) -> bool:
    """Spot jobs require spot_enabled and free capacity in the spot GPU pool."""
    if not host.get("spot_enabled", True):
        return False
    if jobs is None:
        jobs = list_jobs()
    needed = max(1, int(job.get("num_gpus", 1) or 1))
    host_id = host["host_id"]
    total_gpus = _host_gpu_count(host)
    total_used = _gpus_active_on_host(jobs, host_id, spot_only=False)
    spot_used = _gpus_active_on_host(jobs, host_id, spot_only=True)
    spot_slots = _host_spot_gpu_slots(host)
    return total_used + needed <= total_gpus and spot_used + needed <= spot_slots


def host_isolates_egress(host: dict | None) -> bool:
    """The host verified its tenant egress isolation on its last heartbeat."""
    caps = (host or {}).get("capabilities")
    return isinstance(caps, dict) and caps.get("egress_isolation") is True


def host_can_run_egress(host: dict | None, job: dict) -> bool:
    from egress_isolation import OPEN, job_egress

    # Funded rentals still need the isolated bridge. Only an administrator
    # "open" decision runs without it.
    return job_egress(job) == OPEN or host_isolates_egress(host)


def host_accepts_job(host: dict, job: dict, jobs: list[dict] | None = None) -> bool:
    """Return True if host has capacity and checkpoint compatibility for the job."""
    if not host_can_run_egress(host, job):
        return False
    try:
        from criu_hosts import host_supports_checkpoint, job_is_resumable

        if job_is_resumable(job):
            if not host_supports_checkpoint(host):
                return False
    except Exception:
        pass
    if host.get("status", "active") != "active":
        return False
    if jobs is None:
        jobs = list_jobs()
    needed = max(1, int(job.get("num_gpus", 1) or 1))
    host_id = host["host_id"]
    total_gpus = _host_gpu_count(host)
    total_used = _gpus_active_on_host(jobs, host_id, spot_only=False)
    if total_used + needed > total_gpus:
        return False
    if _is_spot_job(job):
        return host_accepts_spot_job(host, job, jobs)
    return True


def _filter_host_capacity(job: dict, candidates: list[dict], jobs: list[dict]) -> list[dict]:
    return [h for h in candidates if host_accepts_job(h, job, jobs)]


def _filter_spot_capacity(job: dict, candidates: list[dict], jobs: list[dict]) -> list[dict]:
    return _filter_host_capacity(job, candidates, jobs)


# GPU driver / CUDA context overhead — nvidia-smi always reports free_vram_gb
# as slightly less than total_vram_gb (typically 0.3–1.0 GB lost to driver,
# display output, and reserved system memory). Without this tolerance,
# requests for `total_vram_gb` of a card will never match on an idle host
# (e.g. RTX 2060: total=6.0, free=5.52 — a 6.0GB request would fail despite
# the card being completely idle). This buffer permits that common case
# while still rejecting hosts with active reservations consuming most VRAM.
VRAM_DRIVER_OVERHEAD_GB = 1.0


def _vram_fits(host, vram_needed):
    """Return True if host can accept a job requesting vram_needed GB.

    Checks both physical capacity (total_vram_gb) and current availability
    with a tolerance for driver overhead on idle hosts.
    """
    if vram_needed <= 0:
        return True
    total = float(host.get("total_vram_gb", 0) or 0)
    free = float(host.get("free_vram_gb", 0) or 0)
    return total >= vram_needed and (free + VRAM_DRIVER_OVERHEAD_GB) >= vram_needed


def _gpu_model_candidates(candidates: list[dict], requested_gpu_model: str) -> list[dict]:
    """Return exact GPU model matches for an explicit model request.

    Selecting a different card can change performance, architecture support,
    and price. Callers that accept any sufficiently capable GPU must omit
    ``gpu_model`` instead of silently substituting hardware.
    """
    requested = (requested_gpu_model or "").strip().lower()
    if not requested:
        return candidates
    return [h for h in candidates if (h.get("gpu_model") or "").strip().lower() == requested]


def _priced_at_listed_rate(candidates: list[dict]) -> list[dict]:
    """Candidates whose ``cost_per_hour`` is what a renter is billed on them.

    Every ranker below reads ``cost_per_hour``. A launch is billed from the
    catalog, never from a host's asking price, so ranking on the ask let a host
    win work by asking less while earning the same.
    """
    from service_tier_pricing import price_hosts_at_listed_rate

    return price_hosts_at_listed_rate(candidates)


def _as_given(best: dict, hosts: list[dict]) -> dict:
    """The caller's own host dict for the winner, not the priced copy ranked on.

    Ranking reads a copy whose ``cost_per_hour`` is the billed rate; callers get
    back the host they passed in, unchanged.
    """
    return next((h for h in hosts if h.get("host_id") == best.get("host_id")), best)


def _allocate_host_score(
    job: dict, host: dict, *, volume_host_ids: set[str] | None = None
) -> tuple:
    """Sort key for host preference (higher is better)."""
    num_gpus_needed = job.get("num_gpus", 1) or 1
    volume_host_ids = volume_host_ids or set()
    requested = (job.get("gpu_model") or "").strip().lower()
    host_model = (host.get("gpu_model") or "").strip().lower()
    exact_gpu = 1 if (not requested or host_model == requested) else 0
    gpu_match = min(host.get("gpu_count", 1), num_gpus_needed)
    vram = host.get("free_vram_gb", 0)
    latency = host.get("latency_ms", 999)
    base_cost = host.get("cost_per_hour", 999)
    compute = host.get("compute_score") or estimate_compute_score(host.get("gpu_model", ""))
    price = max(base_cost, 0.01)
    efficiency = compute / price
    gravity = 1.3 if host.get("host_id") in volume_host_ids else 1.0
    return (exact_gpu, gpu_match, efficiency * gravity, vram, -latency, -base_cost)


def _allocate_candidates(job, hosts, jobs: list[dict] | None = None):
    """Hosts matching VRAM/admission/isolation filters (before GPU capacity)."""
    del jobs  # capacity applied separately
    if not hosts:
        return []

    preferred_host_id = job.get("preferred_host_id")
    if preferred_host_id:
        hosts = [h for h in hosts if h.get("host_id") == preferred_host_id]
        if not hosts:
            return []

    num_gpus_needed = job.get("num_gpus", 1) or 1
    requested_gpu_model = (job.get("gpu_model") or "").strip().lower()
    requested_region = ""
    if job.get("region"):
        from host_metadata import normalize_region

        requested_region = normalize_region(str(job.get("region") or ""), default="")

    vram_needed = job.get("vram_needed_gb", 0) or 0
    candidates = [
        h for h in hosts if h.get("status", "active") == "active" and _vram_fits(h, vram_needed)
    ]
    if not candidates:
        return []

    if requested_gpu_model:
        candidates = _gpu_model_candidates(candidates, requested_gpu_model)
        if not candidates:
            return []

    if requested_region:
        from host_metadata import normalize_host_region

        candidates = [h for h in candidates if normalize_host_region(h) == requested_region]
        if not candidates:
            log.warning(
                "ALLOCATE: no hosts match requested region %s for job=%s",
                requested_region,
                job.get("name", "?"),
            )
            return []

    if num_gpus_needed > 1:
        gpu_candidates = [h for h in candidates if h.get("gpu_count", 1) >= num_gpus_needed]
        if gpu_candidates:
            candidates = gpu_candidates
        else:
            log.warning(
                "ALLOCATE: job=%s needs %d GPUs but no single host has enough — "
                "best available: %d GPUs",
                job.get("name", "?"),
                num_gpus_needed,
                max((h.get("gpu_count", 1) for h in candidates), default=0),
            )

    admitted_candidates = [h for h in candidates if h.get("admitted", False)]
    if not admitted_candidates:
        _now = time.time()
        _jkey = job.get("job_id", "?")
        if _now - _allocate_blocked_notified.get(_jkey, 0) >= 300:
            _allocate_blocked_notified[_jkey] = _now
            log.warning(
                "ALLOCATE BLOCKED: %d hosts have VRAM but none are admitted (job=%s)",
                len(candidates),
                job.get("name", "?"),
            )
        return []
    candidates = admitted_candidates

    isolated = [h for h in candidates if host_can_run_egress(h, job)]
    if not isolated:
        _now = time.time()
        _jkey = f"egress:{job.get('job_id', '?')}"
        if _now - _allocate_blocked_notified.get(_jkey, 0) >= 300:
            _allocate_blocked_notified[_jkey] = _now
            log.warning(
                "ALLOCATE BLOCKED: %d admitted hosts but none has verified egress isolation (job=%s)",
                len(candidates),
                job.get("name", "?"),
            )
        return []
    return isolated


def allocate(job, hosts, jobs: list[dict] | None = None):
    """Find the best host for this job.

    Enforces:
    - VRAM capacity check
    - GPU count check (multi-GPU jobs)
    - Admission gating (REPORT_FEATURE_FINAL.md §62: only admitted hosts)
    - Isolation tier enforcement (REPORT_FEATURE_FINAL.md §193:
      untrusted workloads require strong isolation tier)
    - Data gravity: prefer hosts that already have job's volumes mounted

    Prioritize: available VRAM > GPU count > speed > lowest cost.
    If nothing fits, return None (queue or reject).
    """
    jobs = jobs or list_jobs()
    candidates = _allocate_candidates(job, hosts, jobs)
    if not candidates:
        return None
    candidates = _priced_at_listed_rate(candidates)

    candidates = _filter_host_capacity(job, candidates, jobs)
    if not candidates:
        return None

    volume_ids = job.get("volume_ids", [])
    volume_host_ids = set()
    if volume_ids:
        try:
            from volumes import get_volume_engine

            ve = get_volume_engine()
            volume_host_ids = ve.get_volume_host_ids(volume_ids)
        except Exception:
            pass

    best = max(
        candidates, key=lambda h: _allocate_host_score(job, h, volume_host_ids=volume_host_ids)
    )
    log.info(
        "ALLOCATE job=%s -> host=%s (%s, %sGB free, %d GPUs, admitted=%s, runtime=%s)",
        job.get("name", "?"),
        best["host_id"],
        best.get("gpu_model"),
        best.get("free_vram_gb"),
        best.get("gpu_count", 1),
        best.get("admitted", False),
        best.get("recommended_runtime", "runc"),
    )
    return _as_given(best, hosts)


def _job_may_trigger_preemption(job: dict) -> bool:
    """Non-spot workloads may reclaim GPUs from preemptible spot jobs."""
    return not _is_spot_job(job)


def _running_jobs_on_host(jobs: list[dict], host_id: str) -> list[dict]:
    return [
        j for j in jobs if j.get("host_id") == host_id and j.get("status") in _ACTIVE_GPU_STATUSES
    ]


def identify_preemption_candidates(
    host_id: str,
    gpus_needed: int = 1,
    jobs: list[dict] | None = None,
) -> list[dict]:
    """Select running preemptible jobs on a host to free ``gpus_needed`` GPUs."""
    jobs = jobs or list_jobs()
    hosts = {h["host_id"]: h for h in list_hosts(active_only=False)}
    host = hosts.get(host_id)
    if not host:
        return []

    needed = max(1, int(gpus_needed or 1))
    total_gpus = _host_gpu_count(host)
    total_used = _gpus_active_on_host(jobs, host_id, spot_only=False)
    if total_used + needed <= total_gpus:
        return []

    shortfall = (total_used + needed) - total_gpus
    preemptible = [j for j in _running_jobs_on_host(jobs, host_id) if j.get("preemptible")]
    preemptible.sort(
        key=lambda j: (
            int(j.get("priority", 0) or 0),
            float(j.get("started_at") or 0),
            j.get("job_id", ""),
        )
    )

    selected: list[dict] = []
    freed = 0
    for job in preemptible:
        selected.append(job)
        freed += max(1, int(job.get("num_gpus", 1) or 1))
        if freed >= shortfall:
            break
    if freed < shortfall:
        return []
    return selected


def identify_drain_preemption_candidates(
    host_id: str, jobs: list[dict] | None = None
) -> list[dict]:
    """Jobs to evict when a host is draining: spot first, then on-demand."""
    jobs = jobs or list_jobs()
    hosts = {h["host_id"]: h for h in list_hosts(active_only=False)}
    host = hosts.get(host_id)
    if not host or host.get("status") != "draining":
        return []

    running = _running_jobs_on_host(jobs, host_id)
    spot_jobs = sorted(
        [j for j in running if _is_spot_job(j)],
        key=lambda j: (int(j.get("priority", 0) or 0), float(j.get("started_at") or 0)),
    )
    other_jobs = sorted(
        [j for j in running if not _is_spot_job(j)],
        key=lambda j: (int(j.get("priority", 0) or 0), float(j.get("started_at") or 0)),
    )
    return spot_jobs + other_jobs


# ── Best-Fit Bin-Packing Allocator ───────────────────────────────────
# Processes queue in decreasing VRAM order (largest jobs first) to
# minimize fragmentation. Scoring: waste ratio, locality, reputation.


def allocate_binpack(job, hosts, volume_host_ids=None):
    """Best-fit-decreasing bin packer with locality + reputation scoring.

    Score = (1 - waste_ratio) * locality_bonus * reputation_bonus

    Args:
        job: dict with vram_needed_gb, num_gpus, tier, etc.
        hosts: list of host dicts
        volume_host_ids: set of host_ids where user has attached volumes

    Returns:
        Best host or None
    """
    if not hosts:
        return None

    vram_needed = job.get("vram_needed_gb", 0)
    num_gpus_needed = job.get("num_gpus", 1) or 1
    requested_gpu_model = (job.get("gpu_model") or "").strip().lower()
    volume_host_ids = volume_host_ids or set()

    # Filter: VRAM (with driver-overhead tolerance) + admission
    candidates = [
        h
        for h in hosts
        if h.get("status", "active") == "active"
        and h.get("admitted", False)
        and _vram_fits(h, vram_needed)
    ]
    if not candidates:
        return None

    if requested_gpu_model:
        candidates = _gpu_model_candidates(candidates, requested_gpu_model)
        if not candidates:
            return None
    candidates = _priced_at_listed_rate(candidates)

    # GPU count filter for multi-GPU gang scheduling
    if num_gpus_needed > 1:
        multi = [h for h in candidates if h.get("gpu_count", 1) >= num_gpus_needed]
        if multi:
            candidates = multi
        else:
            return None  # Gang scheduling: all GPUs must be on one host

    jobs = list_jobs()
    candidates = _filter_spot_capacity(job, candidates, jobs)
    if not candidates:
        return None

    def _binpack_score(h):
        total_vram = max(h.get("total_vram_gb", 1), 1)
        free_vram = h.get("free_vram_gb", 0)
        waste_ratio = (free_vram - vram_needed) / total_vram
        fit_score = 1.0 - waste_ratio  # Tighter fit = higher score

        locality = 1.0
        # Data gravity: prefer hosts with user's volumes attached
        if h.get("host_id") in volume_host_ids:
            locality *= 1.3

        # Reputation bonus
        rep = h.get("reputation_score", 0.5)
        rep_bonus = 0.8 + (rep * 0.4)  # Range: 0.8 to 1.2

        # Compute efficiency
        compute = h.get("compute_score") or estimate_compute_score(h.get("gpu_model", ""))
        price = max(h.get("cost_per_hour", 0.01), 0.01)
        efficiency = compute / price / 100  # Normalized

        return fit_score * locality * rep_bonus * (1 + efficiency * 0.1)

    best = max(candidates, key=_binpack_score)
    log.info(
        "BINPACK job=%s -> host=%s (%s, %.1fGB free, score=%.3f)",
        job.get("name", "?"),
        best["host_id"],
        best.get("gpu_model"),
        best.get("free_vram_gb", 0),
        _binpack_score(best),
    )
    return _as_given(best, hosts)


# Throttle: track last job_error notification per job_id
_job_error_notified: dict[str, float] = {}


def _evict_stale_throttles():
    """Remove throttle entries older than 1 hour to prevent memory leak."""
    cutoff = time.time() - 3600
    for d in (_job_error_notified, _renter_notified, _allocate_blocked_notified):
        stale = [k for k, v in d.items() if v < cutoff]
        for k in stale:
            del d[k]


# ── Queue-block diagnostics + renter notifications ───────────────────

_renter_notified: dict[str, float] = {}
_queue_diag_logged: dict[str, float] = {}


def _diagnose_queue_block(job: dict | None, hosts: list[dict]) -> tuple[str, str]:
    """Return (reason_code, human_message) explaining why a job can't be allocated."""
    if not job:
        return "unknown", "Your job could not be allocated. It remains queued."

    active = [h for h in hosts if h.get("status") == "active"]
    if not active:
        return (
            "no_hosts_online",
            "No GPU hosts are currently online. Your job remains queued and will be assigned when a host becomes available.",
        )

    vram = job.get("vram_needed_gb", 0)
    with_vram = [h for h in active if h.get("free_vram_gb", 0) >= vram]
    if not with_vram:
        return (
            "insufficient_vram",
            f"No hosts have enough free VRAM ({vram} GB needed). Your job remains queued.",
        )

    gpu_model = (job.get("gpu_model") or "").strip().lower()
    candidates = with_vram
    if gpu_model:
        with_gpu = [
            h for h in candidates if (h.get("gpu_model") or "").strip().lower() == gpu_model
        ]
        if not with_gpu:
            admitted_upgrades = [h for h in with_vram if h.get("admitted", False)]
            upgrade_candidates = _gpu_model_candidates(
                admitted_upgrades, job.get("gpu_model") or ""
            )
            if upgrade_candidates:
                jobs = list_jobs()
                if not _filter_host_capacity(job, upgrade_candidates, jobs):
                    models = sorted({str(h.get("gpu_model") or "GPU") for h in upgrade_candidates})
                    return (
                        "gpu_busy",
                        (
                            f"No {job.get('gpu_model', gpu_model)} hosts are online; "
                            f"{', '.join(models)} GPU(s) match but are fully in use. "
                            "Your job will start when a GPU frees up."
                        ),
                    )
            if admitted_upgrades:
                models = sorted({h.get("gpu_model", "GPU") for h in admitted_upgrades})
                return (
                    "gpu_upgrade_available",
                    (
                        f"No {job.get('gpu_model', gpu_model)} hosts are online, but "
                        f"{', '.join(models)} GPU(s) with sufficient VRAM are available. "
                        "Choose “Any GPU” or wait for your requested model."
                    ),
                )
            return (
                "no_matching_gpu",
                f"No hosts with a {job.get('gpu_model', gpu_model)} GPU are available. Your job remains queued.",
            )
        candidates = with_gpu

    # Check if matching hosts are unadmitted (scoped to VRAM+GPU-filtered set)
    admitted = [h for h in candidates if h.get("admitted", False)]
    if not admitted:
        return "hosts_not_admitted", (
            "GPU hosts are online but haven't passed admission checks yet. "
            "The provider has been notified. Your job will be assigned automatically once a host is cleared."
        )

    if job and _is_spot_job(job):
        jobs = list_jobs()
        spot_ready = [h for h in admitted if host_accepts_spot_job(h, job, jobs)]
        if not spot_ready:
            disabled = [h for h in admitted if not h.get("spot_enabled", True)]
            if disabled and len(disabled) == len(admitted):
                return (
                    "spot_disabled",
                    "Matching hosts have spot instances disabled. Your job remains queued.",
                )
            return (
                "no_spot_capacity",
                "No hosts have free spot GPU capacity right now. Your job remains queued.",
            )

    jobs = list_jobs()
    alloc_candidates = _allocate_candidates(job, active, jobs)
    if alloc_candidates:
        with_capacity = _filter_host_capacity(job, alloc_candidates, jobs)
        if not with_capacity:
            models = sorted({str(h.get("gpu_model") or "GPU") for h in alloc_candidates})
            return (
                "gpu_busy",
                (
                    f"Matching {', '.join(models)} GPU(s) are online but fully in use. "
                    "Your job will start automatically when a GPU frees up."
                ),
            )

    return (
        "no_hosts_available",
        "No GPU hosts currently match your requirements. Your job remains queued.",
    )


def _persist_queue_reason(job: dict, reason: str, detail: str) -> bool:
    """Write queue_reason into the job payload so the frontend can display it.

    On Postgres, also appends a durable ``job.v1.queue_blocked`` outbox
    intent in the same transaction (multi-replica SSE). Returns True when
    that intent is durable so callers skip process-local ``emit_event``.
    """
    try:
        job["queue_reason"] = reason
        job["queue_reason_detail"] = detail
        # Waiting for GPU capacity is legitimate — don't let the queued reaper
        # count hours spent behind an active job against submitted_at.
        if reason == "gpu_busy" and job.get("status") == "queued":
            job["submitted_at"] = time.time()
        outbox_enqueued = False
        with _atomic_mutation() as conn:
            _upsert_job_row(conn, job)
            if _active_backend() == "postgres":
                from control_plane.outbox_runtime import try_append_lifecycle_outbox

                job_id = str(job.get("job_id") or "")
                # Align idempotency with the 300s process-local notify throttle.
                window = int(time.time() // 300)
                outbox_enqueued = try_append_lifecycle_outbox(
                    _pg_conn(conn),
                    aggregate_type="job",
                    aggregate_id=job_id,
                    event_type="job.v1.queue_blocked",
                    payload={"error": reason, "message": detail},
                    idempotency_key=f"queue_blocked:{job_id}:{reason}:{window}",
                )
        return outbox_enqueued
    except Exception:
        log.debug("Failed to persist queue_reason for job %s", job.get("job_id"))
        return False


def _notify_renter_queue_block(job_id: str, job: dict | None, reason: str, detail: str, now: float):
    """Send in-app notification to the renter (throttled: once per 15 min per job)."""
    last = _renter_notified.get(job_id, 0)
    if now - last < 900:
        return
    _renter_notified[job_id] = now

    if not job:
        return
    owner_id = job.get("owner", "")
    if not owner_id:
        return

    try:
        from db import UserStore, NotificationStore

        user = UserStore.get_user_by_id(owner_id)
        if not user:
            return
        email = user.get("email", "")
        if not email:
            return

        job_name = job.get("name") or job_id

        NotificationStore.create(
            user_email=email,
            notif_type="job_queue_blocked",
            title=f'Instance "{job_name}" waiting for GPU',
            body=detail,
            data={"job_id": job_id, "reason": reason},
            action_url=f"/dashboard/instances/{job_id}",
            entity_type="job",
            entity_id=job_id,
            priority=1,  # high
        )
    except Exception:
        log.debug("Failed to send queue-block notification for job %s", job_id)


# ── Phase 2: Host Registry ───────────────────────────────────────────


def load_hosts(active_only=False):
    """Load hosts from SQLite-backed storage."""
    with _db_connection() as conn:
        return _load_hosts_from_conn(conn, active_only=active_only)


def register_host(
    host_id,
    ip,
    gpu_model,
    total_vram_gb,
    free_vram_gb,
    cost_per_hour=0.20,
    country="",
    province="",
    region="",
    *,
    spot_enabled: bool | None = None,
    spot_gpu_slots: int | None = None,
    spot_min_cents: int | None = None,
    pending_until_admitted: bool = False,
    owner_user_id: str | None = None,
):
    """
    Register a host. If it exists, update it. If not, add it.
    Every host sends: GPU model, VRAM, IP, uptime.
    You store it.

    ``owner_user_id`` is the registering account (``users.user_id``). A new
    host needs one (``HostOwnerRequired`` otherwise). An existing host keeps
    the owner it has: re-registering never changes it, and a row without one
    gets its owner from an operator, never from whoever registers it next.
    """
    from ownership import HostOwnerRequired

    require_whole_gpu_count(spot_gpu_slots)
    owner_user_id = str(owner_user_id or "").strip() or None
    with _atomic_mutation() as conn:
        existing = _get_host_by_id_conn(conn, host_id)
        if existing is None and owner_user_id is None:
            raise HostOwnerRequired(host_id)
        gpu_count = _host_physical_gpu_count(conn, host_id, existing)
        admitted_before_update = bool(existing and existing.get("admitted") is True)
        initial_status = (
            "pending" if pending_until_admitted and not admitted_before_update else "active"
        )
        entry = {
            "host_id": host_id,
            "ip": ip,
            "gpu_model": gpu_model,
            "total_vram_gb": total_vram_gb,
            "free_vram_gb": free_vram_gb,
            "cost_per_hour": cost_per_hour,
            "gpu_count": gpu_count,
            "spot_enabled": True if spot_enabled is None else bool(spot_enabled),
            # Unspecified slots follow the host's physical GPU count on every
            # heartbeat; a provider's explicit choice is kept (below) and the
            # scheduler caps it by the physical device count at placement.
            "spot_gpu_slots": (
                gpu_count if spot_gpu_slots is None else max(0, min(int(spot_gpu_slots), gpu_count))
            ),
            "spot_min_cents": 0 if spot_min_cents is None else max(0, int(spot_min_cents)),
            "registered_at": time.time(),
            "last_seen": time.time(),
            "status": initial_status,
            "owner_user_id": existing.get("owner_user_id") if existing else owner_user_id,
        }
        if country:
            entry["country"] = country.upper()
        if province:
            entry["province"] = province.upper()
        from host_metadata import normalize_region

        if region or province or not existing:
            entry["region"] = normalize_region(
                region,
                country=entry.get("country", country),
                province=entry.get("province", province),
            )
        if existing:
            from host_metadata import merge_host_update

            entry = merge_host_update(existing, entry)
            # Preserve host metadata set by other flows (country/autoscaled tags).
            for field in (
                "country",
                "province",
                "region",
                "owner",
                "autoscaled",
                "compute_score",
                "cpu_count",
                "admitted",
                "gpu_count",
                "spot_enabled",
                "spot_gpu_slots",
                "spot_min_cents",
                "checkpoint_class",
                "capabilities",
                "cuda_driver_version",
            ):
                if field in existing and field not in entry:
                    entry[field] = existing[field]
            if "spot_gpu_slots" not in existing:
                entry["spot_gpu_slots"] = _host_spot_gpu_slots(entry)
            # The registration value is a heartbeat field; provider-set spot
            # slots survive it.
            if spot_gpu_slots is None and existing.get("spot_gpu_slots_set") is True:
                entry["spot_gpu_slots"] = max(0, min(int(existing.get("spot_gpu_slots") or 0), 64))
                entry["spot_gpu_slots_set"] = True
            entry["gpu_count"] = gpu_count
            if existing.get("status") == "draining":
                entry["status"] = "draining"
                if "draining_since" in existing:
                    entry["draining_since"] = existing["draining_since"]
        else:
            from host_metadata import describe_host

            entry = describe_host(entry)
        if spot_gpu_slots is not None:
            entry["spot_gpu_slots_set"] = True
        _upsert_host_row(conn, entry)
        outbox_enqueued = False
        if _active_backend() == "postgres":
            from control_plane.outbox_runtime import try_append_lifecycle_outbox

            outbox_enqueued = try_append_lifecycle_outbox(
                _pg_conn(conn),
                aggregate_type="host",
                aggregate_id=str(host_id),
                event_type="host.v1.status_changed",
                payload={"status": entry.get("status") or initial_status},
                idempotency_key=(
                    f"host_status:{host_id}:{entry.get('status') or initial_status}:"
                    f"{entry.get('last_seen') or entry.get('registered_at') or time.time()}"
                ),
            )

    # Mirror to secondary DB in dual-write mode
    engine = get_engine()
    engine.mirror_to_secondary(DatabaseOps.upsert_host, entry)

    if not outbox_enqueued:
        emit_event(
            "host_update", {"host_id": host_id, "status": entry.get("status") or initial_status}
        )

    if existing:
        log.info("HOST UPDATED %s | %s | %s | %sGB", host_id, ip, gpu_model, total_vram_gb)
        return entry

    log.info(
        "HOST REGISTERED %s | %s | %s | %sGB | $%s/hr",
        host_id,
        ip,
        gpu_model,
        total_vram_gb,
        cost_per_hour,
    )
    return entry


def update_host_spot_settings(
    host_id: str,
    *,
    spot_enabled: bool | None = None,
    spot_gpu_slots: int | None = None,
    spot_min_cents: int | None = None,
) -> dict | None:
    """Update provider spot controls on a host and sync marketplace offer."""
    require_whole_gpu_count(spot_gpu_slots)
    with _atomic_mutation() as conn:
        host = _get_host_by_id_conn(conn, host_id)
        if not host:
            return None

        if spot_enabled is not None:
            host["spot_enabled"] = bool(spot_enabled)
        if spot_gpu_slots is not None:
            gpu_count = _host_physical_gpu_count(conn, host_id, host)
            host["gpu_count"] = gpu_count
            host["spot_gpu_slots"] = max(0, min(int(spot_gpu_slots), gpu_count))
            host["spot_gpu_slots_set"] = True
        if spot_min_cents is not None:
            host["spot_min_cents"] = max(0, int(spot_min_cents))

        _upsert_host_row(conn, host)
        outbox_enqueued = False
        if _active_backend() == "postgres":
            from control_plane.outbox_runtime import try_append_lifecycle_outbox

            outbox_enqueued = try_append_lifecycle_outbox(
                _pg_conn(conn),
                aggregate_type="host",
                aggregate_id=str(host_id),
                event_type="host.v1.status_changed",
                payload={
                    "status": host.get("status"),
                    "spot_enabled": host.get("spot_enabled"),
                },
                idempotency_key=(
                    f"host_spot:{host_id}:{host.get('spot_enabled')}:"
                    f"{host.get('spot_gpu_slots')}:{host.get('spot_min_cents')}:"
                    f"{time.time()}"
                ),
            )

    try:
        from host_metadata import normalize_host_region
        from marketplace import get_marketplace_engine

        me = get_marketplace_engine()
        marketplace_eligible = host.get("admitted") is True and host.get("status") == "active"
        if marketplace_eligible:
            ask_cents = max(
                1,
                int(round(float(host.get("cost_per_hour", 0.20) or 0.20) * 100)),
            )
            me.upsert_offer(
                provider_id=str(host.get("owner_user_id") or host_id),
                host_id=host_id,
                gpu_model=str(host.get("gpu_model") or "unknown"),
                gpu_count_total=max(1, int(host.get("gpu_count", 1) or 1)),
                vram_gb=float(host.get("total_vram_gb") or host.get("vram_gb") or 0),
                ask_cents_per_hour=ask_cents,
                region=normalize_host_region(host),
                province=str(host.get("province") or ""),
                spot_enabled=bool(host.get("spot_enabled", True)),
                spot_min_cents=int(host.get("spot_min_cents", 0) or 0),
            )
        else:
            stale_offer = me.get_offer_for_host(host_id)
            if stale_offer:
                me.disable_offer(str(stale_offer["offer_id"]))
    except Exception as exc:
        log.debug("Spot settings marketplace sync skipped for %s: %s", host_id, exc)

    if not outbox_enqueued:
        emit_event(
            "host_update",
            {"host_id": host_id, "spot_enabled": host.get("spot_enabled")},
        )
    return host


def remove_host(host_id):
    """Host is dead. Remove it. No funeral."""
    outbox_enqueued = False
    with _atomic_mutation() as conn:
        DatabaseOps.delete_host(conn, host_id, backend=_active_backend())
        if _active_backend() == "postgres":
            from control_plane.outbox_runtime import try_append_lifecycle_outbox

            outbox_enqueued = try_append_lifecycle_outbox(
                _pg_conn(conn),
                aggregate_type="host",
                aggregate_id=str(host_id),
                event_type="host.v1.removed",
                payload={},
                idempotency_key=f"host_removed:{host_id}:{time.time()}",
            )

    engine = get_engine()
    engine.mirror_to_secondary(DatabaseOps.delete_host, host_id)
    if not outbox_enqueued:
        emit_event("host_removed", {"host_id": host_id})
    log.warning("HOST REMOVED %s", host_id)


def list_hosts(active_only=True):
    """Show what we've got."""
    return load_hosts(active_only=active_only)


# ── Phase 4: Health Check ─────────────────────────────────────────────


def ping_host(ip):
    """Ping once. Returns True if alive, False if dead."""
    try:
        result = subprocess.run(
            ["ping", "-c", "1", "-W", "2", ip],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return result.returncode == 0
    except Exception:
        return False


def ping_is_evidence_of_a_host(ip: str) -> bool:
    """Whether an answer to a ping at ``ip`` says anything about the host itself.

    Only for an address on the mesh or a private network, where the address is
    the machine. A host registered through the public site is recorded with the
    address the request arrived from, which behind the CDN is the CDN's edge:
    it answers every ping, so two registrations that never ran an agent stayed
    "active" for months (2026-11-11). For a public address only the agent's
    own heartbeat counts.
    """
    import ipaddress

    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return addr.is_private or addr in ipaddress.ip_network("100.64.0.0/10")


def check_hosts():
    """
    Ping every registered host. Once.
    Dead? Mark it dead. Alive? Update last_seen.
    A host that runs an agent is judged by its agent's own heartbeat alone.
    A host that never reported one is pinged, and a recent last_seen is
    trusted if the ping fails (Tailscale/Headscale IP mismatch).
    Returns dict of results.
    """
    hosts = load_hosts(active_only=False)
    results = {}
    updates = []
    deaths = []
    alerts = []
    recoveries = []
    revivals = []
    observed: list[str] = []
    up: list[str] = []
    down: dict[str, float] = {}
    now = time.time()

    for h in hosts:
        # `h["ip"]` raised KeyError on any row registered without one, which
        # took the whole admin health check down with a 500 rather than
        # reporting that one host as unreachable. A host with no address cannot
        # be pinged, so it is dead by definition — but a recent agent heartbeat
        # still counts, exactly as it does for a host whose ping fails.
        ip = str(h.get("ip") or "").strip()
        heartbeat = h.get("last_agent_heartbeat")
        if isinstance(heartbeat, (int, float)) and heartbeat > 0:
            # A host that runs an agent is alive when its agent says so, and
            # only then. The machine answering a ping says nothing about the
            # worker on it: on 2026-11-13 a worker had been crash-looping for
            # 55 hours while its host stayed "active" here, and a job placed on
            # it would never have started.
            alive = (now - heartbeat) < AGENT_HEARTBEAT_STALE_SEC
        else:
            alive = ping_host(ip) if ip and ping_is_evidence_of_a_host(ip) else False
            # Trust recent agent heartbeat even if ping fails
            if not alive:
                last_seen = h.get("last_seen", 0)
                if isinstance(last_seen, (int, float)) and (now - last_seen) < 60:
                    alive = True
        updates.append((h["host_id"], ip, alive))
        results[h["host_id"]] = "alive" if alive else "dead"

    with _atomic_mutation() as conn:
        for host_id, ip, alive in updates:
            current = _get_host_by_id_conn(conn, host_id)
            if not current:
                continue
            observed.append(host_id)
            if alive:
                up.append(host_id)
                previous_seen = current.get("last_seen")
                current["last_seen"] = time.time()
                # Clear any pending death timer on revival
                _host_first_miss.pop(host_id, None)
                if current.get("status") == "dead":
                    revivals.append((host_id, ip))
                if current.pop("down_alerted_at", None):
                    down_for = (
                        now - previous_seen
                        if isinstance(previous_seen, (int, float)) and previous_seen > 0
                        else None
                    )
                    recoveries.append((host_id, ip, down_for))
                if current.get("status") != "draining":
                    current["status"] = "active"
            else:
                # Track first-miss time so brief restarts don't trigger requeue.
                first_miss = _host_first_miss.setdefault(host_id, now)
                grace_remaining = HOST_DEATH_GRACE_SEC - (now - first_miss)
                if grace_remaining > 0:
                    # Still in grace window — don't mark dead yet.
                    if current.get("status") not in ("dead", "draining"):
                        # Keep prior status (active/etc); just note the miss.
                        log.info(
                            "Host %s unreachable — in grace period (%.0fs remaining)",
                            host_id,
                            grace_remaining,
                        )
                else:
                    # Grace exhausted → mark dead and requeue (once per death).
                    if current.get("status") != "dead":
                        deaths.append((host_id, ip))
                    current["status"] = "dead"
                    down[host_id] = first_miss
                # Page a long outage, once; its recovery is paged above. An
                # outage older than a day when first seen here (a host retired
                # without being removed, say) is not news.
                if current.get("status") == "dead" and not current.get("down_alerted_at"):
                    last_seen = current.get("last_seen")
                    since = (
                        last_seen
                        if isinstance(last_seen, (int, float)) and last_seen > 0
                        else first_miss
                    )
                    if HOST_DOWN_ALERT_SEC <= now - since < HOST_DOWN_ALERT_MAX_AGE_SEC:
                        current["down_alerted_at"] = now
                        alerts.append((host_id, ip, now - since))
            _upsert_host_row(conn, current)

    _record_sla_liveness(observed=observed, down=down, up=up, now=now)

    for host_id, ip in revivals:
        log.info("HOST REVIVED %s (%s)", host_id, ip)
    for host_id, ip in deaths:
        log.warning("HOST DEAD %s (%s)", host_id, ip)
        # Requeue running jobs from dead host so they get rescheduled
        _requeue_dead_host_jobs(host_id, ip)
    for host_id, ip, down_for in alerts:
        alert_host_dead(host_id, ip, down_for)
    for host_id, ip, down_for in recoveries:
        alert_host_recovered(host_id, ip, down_for)

    return results


def _record_sla_liveness(*, observed: list[str], down: dict[str, float], up: list[str], now: float):
    """Write this check's verdicts to the SLA downtime log, which nothing else writes.

    Outside the host transaction and never raising: the SLA log is a record of
    what the health check saw, and failing to write it must not stop the check
    from marking hosts or requeueing their jobs. It is synced from state, so the
    next check repairs a missed write.
    """
    if not observed or _active_backend() != "postgres":
        return
    try:
        from sla import get_sla_engine

        get_sla_engine().sync_host_liveness(observed=observed, down=down, up=up, now=now)
    except Exception:
        log.exception("SLA downtime log not updated; the next health check retries")


def _requeue_dead_host_jobs(host_id: str, ip: str):
    """Requeue all running/assigned/leased jobs from a dead host so they get rescheduled.

    Delegates to requeue_job() per-job to ensure proper VRAM release,
    retry tracking, and JSONB payload consistency.
    """
    try:
        backend = _active_backend()
        active_statuses = ("running", "starting", "assigned", "leased")
        with _db_connection() as conn:
            if backend == "sqlite":
                jobs = [
                    {"job_id": j["job_id"], "name": j.get("name")}
                    for j in DatabaseOps.load_jobs(conn, backend=backend)
                    if j.get("host_id") == host_id and j.get("status") in active_statuses
                ]
            else:
                jobs = conn.execute(
                    "SELECT job_id, payload->>'name' AS name FROM jobs "
                    "WHERE host_id = %s AND status IN ('running', 'starting', 'assigned', 'leased')",
                    (host_id,),
                ).fetchall()
        if not jobs:
            return

        requeued_ids = []
        for j in jobs:
            try:
                result = requeue_job(j["job_id"])
                if result:
                    requeued_ids.append(j["job_id"])
            except Exception as e:
                log.error("Failed to requeue job %s from dead host %s: %s", j["job_id"], host_id, e)

        if requeued_ids:
            log.warning(
                "REQUEUED %d jobs from dead host %s (%s): %s",
                len(requeued_ids),
                host_id,
                ip,
                requeued_ids,
            )
    except Exception as e:
        log.error("Failed to requeue jobs from dead host %s: %s", host_id, e)


def health_loop(interval=5, callback=None):
    """
    Ping hosts every `interval` seconds. Forever.
    If one dies — mark it dead.
    If one comes back — mark it active.
    Run this in a thread.
    """
    while True:
        try:
            results = check_hosts()
            if callback:
                callback(results)
        except Exception as e:
            log.error("Health monitor error: %s", e)
        time.sleep(interval)


def start_health_monitor(interval=5, callback=None):
    """Start the health loop in a background thread. Fire and forget."""
    t = threading.Thread(target=health_loop, args=(interval, callback), daemon=True)
    t.start()
    return t


# ── Service tiers ────────────────────────────────────────────────────


def list_tiers():
    """Return all tiers with their details."""
    from service_tier_pricing import SERVICE_TIERS

    return {name: dict(info) for name, info in SERVICE_TIERS.items()}


# ── Phase 3: Job Queue ────────────────────────────────────────────────

# Extended status set — aligns with events.JobState
# Legacy 4 statuses preserved for backward compat; new statuses for v2.1
VALID_STATUSES = (
    "queued",
    "assigned",
    "leased",
    "starting",
    "running",
    "completed",
    "failed",
    "preempted",
    "cancelled",
    # User-controlled lifecycle states — billing.py writes these via raw SQL
    # today, but the worker agent's `report_job_status` goes through
    # `update_job_status` and was getting HTTP 400'd when a clean container
    # exit produced "stopped" (see _monitor_interactive).
    "stopping",
    "stopped",
    "restarting",
    "paused",
    "terminated",
)


def load_jobs():
    """Load jobs from SQLite-backed storage."""
    with _db_connection() as conn:
        return _load_jobs_from_conn(conn)


def submit_job(
    name,
    vram_needed_gb,
    priority=0,
    tier=None,
    num_gpus=1,
    gpu_model=None,
    nfs_server=None,
    nfs_path=None,
    nfs_mount_point=None,
    image=None,
    interactive=False,
    command=None,
    ssh_port=22,
    owner="",
    volume_ids=None,
    encrypted_workspace=False,
    init_script=None,
    git_repo=None,
    auto_launch=None,
    exposed_ports=None,
    source_template_id=None,
    job_type=None,
    pricing_mode="on_demand",
    region="",
    # P5. A dict shaped like `PlacementPreferenceIn`, or None. Kept out of the
    # spec on purpose — `canonicalize`/`spec_hash` must not see it, or two
    # identical workloads asking for different reliability hash apart and an
    # approved plan stops matching a rerun.
    placement_preference=None,
    job_id=None,
    trace_id=None,
    exclusive_gpu=False,
    preferred_host_id=None,
    # The one GPU a renter launched from a host's pod rack (a
    # `host_gpu_devices.gpu_device_id` on `preferred_host_id`). Only set when
    # given, so the spec and its hash are unchanged for every other job.
    pinned_gpu_device_id=None,
    serverless_config=None,
    conn=None,
    admitted_launch_spec=None,
    # Internal: bind the job to a registered Slurm cluster (blueprint 2.2).
    # No customer route passes it; the staging shadow week does. Only set when
    # given, so the spec and its hash are unchanged for every other job.
    hpc_cluster_id=None,
    service_tier_price_id=None,
    gpu_exclusive_price_id=None,
    queue_bid_price_id=None,
    queue_bid_units=0,
    wallet_hold_id=None,
    # Identities allowed to launch a private snapshot image besides `owner`
    # (which is the billing customer, and can be a team): the caller's own
    # user id and email. See core/snapshot_image_access.py.
    image_principals=None,
    # Admin-only: place this job on a host that is not currently verified,
    # for operator testing while verified-only placement is on. The launch
    # route sets it only for a platform admin. Only set when true, so the spec
    # and its hash are unchanged for every other job.
    verification_gate_override=False,
    # The quick-start template the launch form started from, already checked
    # against the published templates by the route. Only set when given. The
    # admin query that reads it is in api/docs/first-job-workloads.md.
    launch_template_id=None,
    # The spending limit in micros (`control_plane.launch.spend_cap`). Part of
    # the canonical launch spec, so only set when given: an uncapped job's spec
    # and hash are unchanged.
    max_spend_micros=None,
):
    # A caller may supply a deterministic ``job_id`` so a retried submission
    # upserts the same row instead of creating a duplicate — the launch
    # service (Track B B2.5) derives one from the action plan so a replayed
    # execute is exactly-once. Omitted: a fresh random id as before.
    """
    Submit a job to the queue.
    Each job has: model name, VRAM needed, priority, tier.
    Tier overrides priority. Pay more = jump the queue.
    FIFO within the same priority. Higher priority goes first.

    Multi-GPU: num_gpus specifies how many GPUs are needed (default 1).
    NFS: Optionally specify NFS server/path for shared storage.
    Interactive: If True, container stays running with SSH access until stopped.
    """

    # Every job is created here, so this is the one place a snapshot reference
    # typed straight into `image` cannot get past (CVP-01 T-22 residual).
    from snapshot_image_access import snapshot_launch_decision

    _image_problem, _snapshot_namespace = snapshot_launch_decision(
        image, [owner, *(image_principals or ())]
    )
    if _image_problem:
        raise PermissionError(_image_problem)
    from control_plane.launch.canonicalize import canonicalize

    hpc_cluster_id = str(hpc_cluster_id or "").strip() or None
    if hpc_cluster_id and str(preferred_host_id or "").strip():
        # Placement refuses this too (slurm_and_host_pin); refusing it here
        # keeps the job from queueing only to be released forever.
        raise ValueError("a job cannot name both a Slurm cluster and a host")
    pinned_gpu_device_id = str(pinned_gpu_device_id or "").strip() or None
    if pinned_gpu_device_id and (
        not str(preferred_host_id or "").strip() or max(1, int(num_gpus or 1)) != 1
    ):
        # A pinned GPU is one card on one named host; the route checks the
        # card is that host's.
        raise ValueError("a pinned GPU needs its host and exactly one GPU")

    if trace_id is None:
        from control_plane.request_context import event_context

        trace_id = event_context().get("trace_id")

    if job_id:
        job_id = str(job_id).strip()
        if not job_id:
            raise ValueError("submission requires a nonempty job id")
    if conn is not None and (serverless_config is None or _active_backend() != "postgres"):
        raise ValueError("caller-owned submission requires native serverless provisioning")

    launch_spec = canonicalize(
        {
            "name": name,
            "vram_needed_gb": vram_needed_gb,
            "tier": tier,
            "service_tier_price_id": service_tier_price_id,
            "exclusive_gpu": exclusive_gpu,
            "gpu_exclusive_price_id": gpu_exclusive_price_id,
            "queue_bid_price_id": queue_bid_price_id,
            "queue_bid_units": queue_bid_units,
            "num_gpus": num_gpus,
            "gpu_model": gpu_model,
            "nfs_server": nfs_server,
            "nfs_path": nfs_path,
            "nfs_mount_point": nfs_mount_point,
            "image": image,
            "interactive": interactive,
            "command": command,
            "ssh_port": ssh_port,
            "volume_ids": volume_ids,
            "encrypted_workspace": encrypted_workspace,
            "init_script": init_script,
            "git_repo": git_repo,
            "auto_launch": auto_launch,
            "exposed_ports": exposed_ports,
            "template_image_id": source_template_id,
            "pricing_mode": pricing_mode,
            "region": region,
            "max_spend_micros": max_spend_micros,
        }
    )
    if admitted_launch_spec is not None and launch_spec != admitted_launch_spec:
        raise ValueError("submission does not match its approved launch spec")

    # Request intent is separate from server-selected defaults. Retrying a
    # committed admission must not re-price or re-authorize its workload from
    # a changed account balance, tier policy or configured NFS endpoint.
    admission_request = json.loads(
        json.dumps(
            {
                "version": 1,
                "launch_spec": launch_spec,
                "owner": str(owner or ""),
                "priority": None,
                "exclusive_gpu": bool(exclusive_gpu),
                "job_type": str(job_type or "").strip(),
                "preferred_host_id": preferred_host_id or None,
                "placement_preference": placement_preference or None,
                "serverless_config": serverless_config,
                **({"hpc_cluster_id": hpc_cluster_id} if hpc_cluster_id else {}),
                **({"pinned_gpu_device_id": pinned_gpu_device_id} if pinned_gpu_device_id else {}),
                **(
                    {"verification_gate_override": True}
                    if verification_gate_override is True
                    else {}
                ),
                **({"launch_template_id": launch_template_id} if launch_template_id else {}),
            },
            allow_nan=False,
        )
    )

    # Validate Docker image if provided
    if image:
        from security import validate_docker_image

        # A snapshot its owner may launch lives in the platform's own registry,
        # which is not on the public allow-list. Without this every launch from
        # a saved template was refused as "not from an approved registry".
        image = validate_docker_image(
            image, trusted_prefixes=(_snapshot_namespace,) if _snapshot_namespace else ()
        )

    if owner:
        from abuse_policy import account_suspended

        if account_suspended({"owner": owner, "customer_id": owner, "user_id": owner}):
            raise ValueError(f"Account '{owner}' is suspended by security policy")

    if job_id:
        from abuse_policy import job_blocked

        with get_engine().connection() as (policy_conn, backend):
            if job_blocked(policy_conn, job_id, backend=backend):
                raise ValueError(f"Job '{job_id}' is blocked by security policy")

        if _active_backend() == "postgres":
            with nullcontext(conn) if conn is not None else _atomic_mutation() as replay_conn:
                replay = DatabaseOps.replay_job_admission(
                    replay_conn, str(job_id).strip(), admission_request
                )
                if replay is not None:
                    _append_submission_outbox(replay_conn, str(job_id).strip())
                    return replay

    pricing_mode = (pricing_mode or "on_demand").strip().lower()
    if pricing_mode not in ("on_demand", "spot", "reserved"):
        pricing_mode = "on_demand"

    from service_tier_pricing import SERVICE_TIERS, SPOT_PRIORITY, normalize_tier, quote_tier

    tier = normalize_tier(tier)
    service_tier_quote = None
    if hpc_cluster_id and (
        service_tier_price_id or tier != "standard" or exclusive_gpu or queue_bid_units
    ):
        raise ValueError("a Slurm job buys no instance service tier, exclusive GPU or queue bid")
    # Serverless has its own admitted billing quote; its internal workers do
    # not buy an instance queue class. Nor does a Slurm job: its cluster's
    # rate card prices each run from accounting (workers/slurm_billing.py),
    # so it takes no host quote and no wallet hold. New customer instances
    # always do.
    if (
        serverless_config is None
        and hpc_cluster_id is None
        and (
            owner or service_tier_price_id or tier != "standard" or exclusive_gpu or queue_bid_units
        )
    ):
        if not gpu_model:
            raise ValueError("Select a GPU model before requesting a priced service tier")
        service_tier_quote = quote_tier(
            gpu_model,
            pricing_mode,
            tier=tier,
            num_gpus=max(1, int(num_gpus or 1)),
            price_id=service_tier_price_id,
            gpu_exclusive=bool(exclusive_gpu),
            gpu_exclusive_price_id=gpu_exclusive_price_id,
            queue_bid_units=queue_bid_units,
            queue_bid_price_id=queue_bid_price_id,
            min_vram_gb=vram_needed_gb or None,
        )
    is_spot = pricing_mode == "spot"
    if is_spot:
        priority = SPOT_PRIORITY
    else:
        priority = SERVICE_TIERS[tier]["priority"] if service_tier_quote else 1

    normalized_region = ""
    if region:
        from host_metadata import normalize_region

        normalized_region = normalize_region(region, default="")

    resolved_nfs_server = nfs_server or ""
    if not resolved_nfs_server and volume_ids:
        try:
            from volumes import NFS_SERVER as _vol_nfs_server

            if _vol_nfs_server:
                resolved_nfs_server = _vol_nfs_server
        except Exception:
            pass

    from abuse_policy import egress_for_owner

    job = {
        "job_id": str(job_id).strip() if job_id else str(uuid.uuid4())[:8],
        "name": name,
        "owner": owner,
        # Decided here from the account, never from the request. A spend limit
        # is not an input. Funded means a settled payment: direct internet on
        # the isolated bridge. Unfunded stays on the proxy.
        "egress": egress_for_owner({"owner": owner}),
        "vram_needed_gb": vram_needed_gb,
        "priority": priority,
        "tier": tier,
        "status": "queued",
        "host_id": None,
        "submitted_at": time.time(),
        "started_at": None,
        "completed_at": None,
        "retries": 0,
        "max_retries": 3,
        "num_gpus": max(1, int(num_gpus or 1)),
        "gpu_model": gpu_model or "",
        "nfs_server": resolved_nfs_server,
        "nfs_path": nfs_path or "",
        "nfs_mount_point": nfs_mount_point or "",
        "image": image or "",
        "interactive": bool(interactive),
        "command": command or "",
        "ssh_port": int(ssh_port or 22),
        "volume_ids": volume_ids or [],
        "encrypted_workspace": bool(encrypted_workspace),
        "exclusive_gpu": (
            bool(service_tier_quote.get("gpu_exclusive"))
            if service_tier_quote
            else bool(exclusive_gpu)
        ),
        "host_exclusive": bool(service_tier_quote and service_tier_quote["host_exclusive"]),
        "service_tier_quote": service_tier_quote,
        "service_tier_price_id": (
            service_tier_quote["stripe_price_id"] if service_tier_quote else None
        ),
        "queue_bid_price_id": queue_bid_price_id,
        "queue_bid_units": queue_bid_units,
        # P2.1 — optional provisioning hooks (all bounded by the agent to 15 s).
        "init_script": init_script or "",
        "git_repo": git_repo or "",
        "auto_launch": list(auto_launch or []),
        "exposed_ports": list(exposed_ports or []),
        "source_template_id": source_template_id or "",
        "job_type": (job_type or "").strip(),
        "pricing_mode": pricing_mode,
        # `upsert_job` converts this to the integer basis points the schema
        # stores. It stays a percent here because that is what the caller said.
        "placement_preference": placement_preference or None,
        "region": normalized_region,
        "trace_id": trace_id,
        "preferred_host_id": preferred_host_id,
    }
    if hpc_cluster_id:
        job["hpc_cluster_id"] = hpc_cluster_id
    if pinned_gpu_device_id:
        job["pinned_gpu_device_id"] = pinned_gpu_device_id
    if verification_gate_override is True:
        job["verification_gate_override"] = True
    if launch_template_id:
        job["launch_template_id"] = str(launch_template_id)

    if job["job_type"] == "serverless_worker" or serverless_config is not None:
        allowed = {
            "serverless_worker_id",
            "serverless_endpoint_id",
            "environment",
            "volume_mounts",
            "http_port",
            "health_check_path",
            "serverless_billing_quote",
        }
        # Optional: how a managed engine shares a GPU with its host's own work
        # (api/docs/shared-gpu-scheduler.md). Without it the worker is exclusive.
        share = (serverless_config or {}).get("gpu_share")
        # Optional: a managed engine's model cache kept on the host (agent 2.5.1),
        # always at the cache mount; the NFS volume it replaces is its fallback.
        cache = (serverless_config or {}).get("model_cache")
        if (
            job["job_type"] != "serverless_worker"
            or not isinstance(serverless_config, dict)
            or set(serverless_config) - {"gpu_share", "model_cache"} != allowed
            or not isinstance(serverless_config["serverless_billing_quote"], dict)
            or (
                cache is not None
                and not (
                    isinstance(cache, dict)
                    and set(cache) <= {"key", "mount", "replaces_volume_id"}
                    and isinstance(cache.get("key"), str)
                    and cache["key"]
                    and cache.get("mount") == "/xcelsior-cache"
                    and isinstance(cache.get("replaces_volume_id", ""), str)
                )
            )
            or (
                share is not None
                and not (
                    isinstance(share, dict)
                    and set(share) == {"engine", "vram_mb"}
                    and share["engine"] == "vllm"
                    and type(share["vram_mb"]) is int
                    and share["vram_mb"] > 0
                )
            )
        ):
            raise ValueError("serverless execution requires a complete server-selected binding")
        job.update(serverless_config)

    # Spot jobs are preemptible interruptible instances (no bidding).
    if is_spot:
        job["spot"] = True
        job["preemptible"] = True
        job["pricing_mode"] = "spot"
        from control_plane.spot_admission import lock_admission_quote

        if not service_tier_quote:
            lock_admission_quote(job)
        else:
            job["spot_rate_cad"] = service_tier_quote["total_per_hour_cad"] / job["num_gpus"]

    if service_tier_quote:
        from service_tier_pricing import fund_tier_submission, TierSchedulingUnavailable
        from control_plane.scheduler.config import SchedulerConfig

        if not owner or not SchedulerConfig.from_env().owns_job(job):
            raise TierSchedulingUnavailable(
                "Paid service tiers require a customer and native scheduler ownership"
            )
        job["wallet_hold_id"] = fund_tier_submission(
            owner,
            job["job_id"],
            service_tier_quote,
            hold_id=wallet_hold_id,
            # A new job has spent nothing, so what is left is the whole limit.
            budget_micros=int(max_spend_micros) if max_spend_micros else None,
        )
    outbox_enqueued = False
    try:
        with nullcontext(conn) if conn is not None else _atomic_mutation() as write_conn:
            # Fairness and quota policy key on the admitted spec's team/tenant.
            # Both are resolved here from the server-selected owner, never taken
            # from the request, and frozen into the spec with the rest of it.
            job.update(_admission_identity(write_conn, owner))
            admitted = _upsert_job_row(
                write_conn, job, admission_spec=launch_spec, admission_request=admission_request
            )
            if admitted is not None:
                job = admitted
            if _active_backend() == "postgres":
                from control_plane.queue_bids import record_submission

                record_submission(write_conn, job)
                if service_tier_quote:
                    write_conn.execute(
                        "UPDATE jobs SET wallet_hold_id=%s::uuid WHERE job_id=%s",
                        (job["wallet_hold_id"], job["job_id"]),
                    )
                if pinned_gpu_device_id:
                    # The column indexes the pin the admitted spec carries; the
                    # spec stays the placement authority.
                    write_conn.execute(
                        "UPDATE jobs SET pinned_gpu_device_id=%s::uuid WHERE job_id=%s",
                        (pinned_gpu_device_id, job["job_id"]),
                    )
                _append_submission_outbox(write_conn, str(job["job_id"]))
                outbox_enqueued = True

    except Exception:
        if service_tier_quote:
            from billing import get_billing_engine

            get_billing_engine().release_wallet_hold(
                job["wallet_hold_id"], reason="submission_failed"
            )
        raise

    # Mirror to secondary DB
    if conn is None:
        engine = get_engine()
        engine.mirror_to_secondary(DatabaseOps.upsert_job, job)

    if not outbox_enqueued:
        emit_event(
            "job_submitted",
            {"job_id": job["job_id"], "name": name, "tier": tier},
        )

    log.info(
        "JOB SUBMITTED %s | %s | %sGB VRAM | tier=%s (priority %s)",
        job["job_id"],
        name,
        vram_needed_gb,
        tier,
        priority,
    )
    return job


def _admission_identity(conn, owner) -> dict:
    """Tenant and team identity of an admitted job, from server-side records.

    ``owner`` is the billing customer the API resolved for the caller's active
    workspace (a team's shared wallet when acting for a team), so it is the
    tenant. The team is the one team whose shared wallet that customer is; an
    ambiguous or personal wallet records no team.
    """
    owner = str(owner or "").strip()
    if not owner:
        return {}
    identity = {"tenant_id": owner}
    if _active_backend() == "postgres":
        rows = conn.execute(
            "SELECT team_id FROM teams WHERE billing_customer_id = %s ORDER BY team_id LIMIT 2",
            (owner,),
        ).fetchall()
        if len(rows) == 1:
            team_id = rows[0]["team_id"] if isinstance(rows[0], dict) else rows[0][0]
            if team_id:
                identity["team_id"] = str(team_id)
    return identity


def get_next_job():
    """
    Pull the next job off the queue.
    Highest priority first. Within same priority: FIFO. No mercy.
    """
    with _db_connection() as conn:
        row = conn.execute("""
            SELECT job_id
            FROM jobs
            WHERE status = 'queued'
            ORDER BY priority DESC, submitted_at ASC, job_id ASC
            LIMIT 1
            """).fetchone()
        if not row:
            return None
        # Through the one reader, so the job carries its columns, not the
        # payload's copies of them.
        return _get_job_by_id_conn(conn, row["job_id"])


def _reserve_host_vram(conn, host_id, amount_gb):
    """Reserve VRAM on a host.

    Returns:
      True: reservation applied.
      False: host exists but has insufficient free VRAM.
      None: host not found.
    """
    if amount_gb <= 0:
        return True
    host = _get_host_by_id_conn(conn, host_id)
    if not host:
        return None
    total = float(host.get("total_vram_gb", 0) or 0)
    free = float(host.get("free_vram_gb", 0) or 0)
    if free + 1e-9 < amount_gb:
        return False
    host["free_vram_gb"] = round(max(0.0, min(total, free - amount_gb)), 4)
    _upsert_host_row(conn, host)
    return True


def _release_host_vram(conn, host_id, amount_gb):
    """Release VRAM on a host with clamping to [0, total_vram_gb]."""
    if not host_id or amount_gb <= 0:
        return False
    host = _get_host_by_id_conn(conn, host_id)
    if not host:
        return False
    total = float(host.get("total_vram_gb", 0) or 0)
    free = float(host.get("free_vram_gb", 0) or 0)
    host["free_vram_gb"] = round(max(0.0, min(total, free + amount_gb)), 4)
    _upsert_host_row(conn, host)
    return True


def reconcile_host_vram():
    """Periodic VRAM reconciliation: recompute free_vram_gb from ground truth.

    Sole free-capacity repair path for host ``free_vram_gb``. Pure policy
    lives in :mod:`control_plane.capacity` — this function only reads hosts/
    jobs and writes host free capacity when drift exceeds tolerance. It does
    not place, fail, requeue, or touch attempt/lease/allocation rows.

    Returns dict of {host_id: correction_amount} for hosts that were corrected.
    """
    from control_plane.capacity import (
        expected_free_vram_gb,
        free_vram_correction,
        vram_used_by_host,
    )

    corrections = {}

    with _atomic_mutation() as conn:

        hosts = _load_hosts_from_conn(conn, active_only=False)
        jobs = _load_jobs_from_conn(conn)
        host_vram_used = vram_used_by_host(jobs)

        for host in hosts:
            hid = host.get("host_id")
            if not hid:
                continue
            total = float(host.get("total_vram_gb", 0) or 0)
            current_free = float(host.get("free_vram_gb", 0) or 0)
            used = host_vram_used.get(str(hid), 0.0)
            expected_free = expected_free_vram_gb(total, used)
            delta = free_vram_correction(current_free, expected_free)
            if delta is None:
                continue
            log.warning(
                "VRAM RECONCILE host=%s total=%.2f current_free=%.2f expected_free=%.2f drift=%.2f",
                hid,
                total,
                current_free,
                expected_free,
                abs(delta),
            )
            host["free_vram_gb"] = expected_free
            _upsert_host_row(conn, host)
            corrections[str(hid)] = delta

    if corrections:
        log.info("VRAM RECONCILE corrected %d hosts: %s", len(corrections), corrections)

    return corrections


def update_job_status(job_id, status, host_id=None, **kwargs):
    """Mark a job. queued -> running -> completed/failed. That's the lifecycle.

    Any extra keyword arguments are merged into the job payload before
    persisting (e.g. host_gpu_model, host_vram_gb set at assignment time).
    """
    if status not in VALID_STATUSES:
        raise ValueError(
            f"Invalid status '{status}' for job {job_id} — must be one of {VALID_STATUSES}"
        )
    alert_failed = None
    outbox_enqueued = False
    validated_attempt_id = kwargs.pop("_attempt_id", None)
    validated_fencing_token = kwargs.pop("_fencing_token", None)
    validated_host_id = kwargs.pop("_authority_host_id", None)

    with _atomic_mutation() as conn:

        # Postgres: lock the job row first, then load status under that lock.
        # CAS (expected_status) must not use a pre-lock snapshot — concurrent
        # assigned→running would otherwise be force-failed (regresses the old
        # reaper SQL ``WHERE status = expected`` under row lock).
        locked_col_status = None
        authority_host_id = None
        if _active_backend() == "postgres":
            authority = conn.execute(
                """SELECT j.active_attempt_id, j.host_id, a.fencing_token, j.status
                     FROM jobs j
                     LEFT JOIN job_attempts a
                       ON a.attempt_id = j.active_attempt_id
                    WHERE j.job_id=%s
                      FOR UPDATE OF j""",
                (job_id,),
            ).fetchone()
            if authority is None:
                return None
            active_attempt_id = (
                authority.get("active_attempt_id") if isinstance(authority, dict) else authority[0]
            )
            authority_host_id = (
                authority.get("host_id") if isinstance(authority, dict) else authority[1]
            )
            authority_fence = (
                authority.get("fencing_token") if isinstance(authority, dict) else authority[2]
            )
            locked_col_status = (
                authority.get("status") if isinstance(authority, dict) else authority[3]
            )
            tuple_matches = (
                active_attempt_id is not None
                and validated_attempt_id is not None
                and validated_fencing_token is not None
                and validated_host_id is not None
                and authority_fence is not None
                and authority_host_id is not None
                and str(validated_attempt_id) == str(active_attempt_id)
                and int(validated_fencing_token) == int(authority_fence)
                and str(validated_host_id) == str(authority_host_id)
            )
            if active_attempt_id is not None and not tuple_matches:
                raise RuntimeError(
                    f"job {job_id} is attempt-owned ({active_attempt_id}); "
                    "raw lifecycle mutation is fenced out"
                )

        # Full payload load under the same transaction (after FOR UPDATE on PG).
        j = _get_job_by_id_conn(conn, job_id)
        if not j:
            return None

        # Column status from the locked row is CAS authority; keep payload in sync.
        if locked_col_status is not None:
            j["status"] = locked_col_status
        old_status = j.get("status")
        old_host_id = j.get("host_id")
        assigned_host = authority_host_id if _active_backend() == "postgres" else old_host_id
        if validated_host_id is not None and str(validated_host_id) != str(assigned_host or ""):
            raise RuntimeError(
                f"job {job_id} host authority changed; raw lifecycle mutation is fenced out"
            )

        from abuse_policy import MINING_REASON, job_blocked, record_mining_violation

        blocked = job_blocked(conn, job_id, backend=_active_backend())
        if blocked and status != "terminated":
            raise ValueError("Instance is permanently terminated by security policy")
        policy_reason = kwargs.get("policy_reason")
        if policy_reason:
            if policy_reason != MINING_REASON or status != "terminated" or host_id != old_host_id:
                raise ValueError("Invalid or stale policy termination")
            record_mining_violation(conn, j, backend=_active_backend())

        # Optional CAS: callers (stuck-job reaper) race workers that advance
        # status between candidate SELECT and this mutation. If the row is
        # no longer in the expected state, return None without writing —
        # do not force-fail a job that already left the stuck state.
        expected_status = kwargs.pop("expected_status", None)
        if expected_status is not None and old_status != expected_status:
            return None
        if "expected_host_id" in kwargs and assigned_host != kwargs.pop("expected_host_id"):
            return None

        # Validate state transition against the state machine
        from events import VALID_TRANSITIONS, JobState

        try:
            old_state = JobState(old_status) if old_status else None
            new_state = JobState(status)
            if old_state and new_state not in VALID_TRANSITIONS.get(old_state, set()):
                log.warning(
                    "INVALID TRANSITION job=%s %s -> %s (allowed: %s)",
                    job_id,
                    old_status,
                    status,
                    [s.value for s in VALID_TRANSITIONS.get(old_state, set())],
                )
        except ValueError:
            pass  # Unknown state enum value — allow for forward compat

        # Idempotency: if already running, don't allow accidental reassignment.
        if status == "running" and old_status == "running":
            return j

        # Reserve GPU memory when job starts running (best-effort — never
        # block the status transition because the container is already live).
        if status == "running" and old_status != "running":
            target_host = host_id or j.get("host_id")
            reserved = float(j.get("vram_needed_gb", 0) or 0)
            if target_host and reserved > 0:
                reserve_result = _reserve_host_vram(conn, target_host, reserved)
                if reserve_result is False:
                    log.warning(
                        "VRAM RESERVE FAILED job=%s host=%s needed=%.1fGB — proceeding anyway",
                        job_id,
                        target_host,
                        reserved,
                    )
                else:
                    j["vram_reserved_gb"] = reserved

        # Release GPU memory when a running job reaches terminal state.
        if status in ("completed", "failed", "cancelled", "terminated") and old_status == "running":
            reserved = float(j.get("vram_reserved_gb", j.get("vram_needed_gb", 0)) or 0)
            if reserved > 0:
                _release_host_vram(conn, j.get("host_id"), reserved)
            j["vram_reserved_gb"] = 0

        j["status"] = status
        if host_id and not (status == "running" and old_status == "running"):
            j["host_id"] = host_id
            # **The host changed, so the container changed, so the fingerprint
            # is stale.** A2 of docs/host-key-fingerprint-plan.md requires that
            # a reported host key never outlive its container; a stale one makes
            # a client report "verified" against the wrong host, which is worse
            # than reporting nothing.
            #
            # Cleared here rather than at `_clear_job_output`, which the plan
            # nominated: that hook is gated on `user_initiated`, and **automatic
            # failover — the primary way a job changes host — does not pass it**.
            # The gate is correct for logs (a failover must not erase the
            # evidence of why it failed over) and fatal for a fingerprint.
            #
            # Every placement path reaches this line: normal placement, the CRIU
            # checkpoint migration, and failover. `_upsert_job_row` writes the
            # column in the same statement as `host_id`, so the two move
            # together or not at all.
            if str(host_id) != str(old_host_id or ""):
                j.pop("host_key_fingerprint", None)
        if status == "running":
            j["started_at"] = time.time()
        if status in ("completed", "failed", "cancelled", "terminated"):
            j["completed_at"] = time.time()

        # Merge extra keyword args into payload (e.g., host GPU info on assignment)
        if kwargs:
            j.update(kwargs)

        # Stamp updated_at so the stuck-job reaper's cutoff query measures
        # time-since-last-transition, not time-since-submission. Without this
        # the reaper falls back to submitted_at (via COALESCE) — it still
        # works, but can either miss recently-stuck jobs with old submissions
        # or fire on legitimately long-queued jobs that just transitioned.
        j["updated_at"] = time.time()

        _upsert_job_row(conn, j)

        # Durable side-effect intent for multi-replica SSE.
        # Append inside the same transaction as the status mutation so a
        # crash after commit cannot lose the event (dispatcher redelivers).
        # Postgres only; sqlite keeps emit_event below.
        #
        # SAVEPOINT is mandatory: a failed INSERT aborts the open PG
        # transaction (INERROR). Without ROLLBACK TO SAVEPOINT the later
        # commit discards the job upsert while we still return the
        # in-memory new status (split-brain). Isolate append failures so
        # the status write always commits; fall back to emit_event.
        if _active_backend() == "postgres":
            from control_plane.outbox import append_event

            try:
                conn.execute("SAVEPOINT legacy_status_outbox_append")
            except Exception as e:
                log.warning(
                    "outbox SAVEPOINT create failed job=%s: %s " "(falling back to emit_event)",
                    job_id,
                    e,
                )
            else:
                try:
                    append_event(
                        _pg_conn(conn),
                        aggregate_type="job",
                        aggregate_id=str(job_id),
                        event_type="job.v1.legacy_status_changed",
                        payload={
                            "status": status,
                            "previous_status": old_status,
                            "host_id": host_id or j.get("host_id") or old_host_id,
                        },
                        destination_class="default",
                        idempotency_key=(
                            f"legacy_status:{job_id}:{old_status}:{status}:"
                            f"{j.get('updated_at')}"
                        ),
                    )
                    conn.execute("RELEASE SAVEPOINT legacy_status_outbox_append")
                    outbox_enqueued = True
                except Exception as e:
                    try:
                        conn.execute("ROLLBACK TO SAVEPOINT legacy_status_outbox_append")
                    except Exception as rb_err:
                        # Outer transaction is doomed — do not return success
                        # with an in-memory status the DB will not keep.
                        log.error(
                            "outbox SAVEPOINT rollback failed job=%s: %s " "(original: %s)",
                            job_id,
                            rb_err,
                            e,
                        )
                        raise e from rb_err
                    log.warning(
                        "outbox append failed for job_status job=%s: %s "
                        "(SAVEPOINT restored; falling back to emit_event)",
                        job_id,
                        e,
                    )

        if status == "failed":
            alert_failed = (job_id, j.get("name", "?"), j.get("host_id"))

    lvl = logging.WARNING if status == "failed" else logging.INFO
    log.log(
        lvl,
        "JOB %s %s -> %s | %s | host=%s",
        status.upper(),
        old_status,
        status,
        job_id,
        host_id or old_host_id or "—",
    )

    # Mirror to secondary DB + emit SSE event
    engine = get_engine()
    engine.mirror_to_secondary(DatabaseOps.upsert_job, j)
    # Primary production path for multi-replica correctness is the outbox
    # (dispatcher → pg_notify on xcelsior_events). Avoid dual fan-out when
    # the intent is already durable — clients would see duplicate SSE.
    if not outbox_enqueued:
        emit_event(
            "job_status",
            {"job_id": job_id, "status": status, "host_id": host_id or old_host_id},
        )

    # Detach volumes when instance reaches terminal state
    if status in ("completed", "failed", "cancelled", "terminated"):
        try:
            from volumes import get_volume_engine

            get_volume_engine().detach_all_for_instance(job_id)
        except Exception as e:
            log.warning("Volume detach on %s failed for %s: %s", status, job_id, e)
        # Release launch fund hold once (idempotent).
        try:
            from billing import get_billing_engine

            get_billing_engine().release_wallet_hold_for_job(job_id, reason=f"job_{status}")
        except Exception as e:
            log.debug("wallet hold release on %s for %s: %s", status, job_id, e)

    # ── v2.1: Record event + trigger billing/reputation ──
    try:
        sm = get_state_machine()
        if isinstance(old_status, str):
            sm.transition(job_id, old_status, status, actor="scheduler")
    except Exception as exc:
        log.debug("Event record skip: %s", exc)

    if status == "completed" and j.get("started_at") and j.get("completed_at"):
        try:
            be = get_billing_engine()
            host_data = {}
            if j.get("host_id"):
                hosts_list = load_hosts(active_only=False)
                for h in hosts_list:
                    if h["host_id"] == j["host_id"]:
                        host_data = h
                        break
            be.meter_job(j, host_data)
            # Reputation: reward host
            if j.get("host_id"):
                re_engine = get_reputation_engine()
                updated = re_engine.record_job_completed(j["host_id"])
                total = updated.jobs_completed + updated.jobs_failed_host
                job_sr = updated.jobs_completed / total if total > 0 else 1.0
                re_engine.update_reliability(
                    j["host_id"],
                    uptime_pct=max(updated.uptime_pct, 0.5),
                    job_success_rate=job_sr,
                )
        except Exception as exc:
            log.debug("Billing/reputation skip: %s", exc)

    host_fault_code = None
    if status == "failed" and j.get("host_id"):
        # Whose fault: only a host-fault failure penalises the host or counts
        # toward de-verification. This used to pass is_host_fault=True for
        # every failure, so a renter's own crash cost the host reputation.
        from failure_fault import (
            HOST,
            STORAGE_NOT_HOST_CODES,
            classify_failure,
            record_failed_attempt,
        )

        failure_code = j.get("failure_code") or j.get("reason_code")
        failure_detail = {"error": j.get("error_message") or j.get("failure_reason") or ""}
        is_host_fault = classify_failure(failure_code, failure_detail) == HOST
        if is_host_fault:
            record_failed_attempt(j["host_id"], job_id, failure_code, failure_detail)
            host_fault_code = str(failure_code or "host fault")
        elif str(failure_code or "") in STORAGE_NOT_HOST_CODES:
            # Not counted against the host, but a refused export or a storage
            # server no host can reach is the platform's to fix, so it is paged.
            host_fault_code = str(failure_code)
        try:
            re_engine = get_reputation_engine()
            updated = re_engine.record_job_failure(j["host_id"], is_host_fault=is_host_fault)
            total = updated.jobs_completed + updated.jobs_failed_host
            job_sr = updated.jobs_completed / total if total > 0 else 0.5
            re_engine.update_reliability(
                j["host_id"],
                uptime_pct=max(updated.uptime_pct, 0.5),
                job_success_rate=job_sr,
            )
        except Exception as exc:
            log.debug("Reputation penalty skip: %s", exc)

    # Only a failure on the host's side is the operator's to act on. A renter's
    # own crash, and control-plane conditions that fail jobs everywhere at once,
    # are not paged here (Prometheus and the synthetic monitor cover platform
    # outages); a completed job never was an incident.
    if alert_failed and host_fault_code:
        alert_job_failed(*alert_failed, failure_code=host_fault_code)

    try:
        from routes.instances import emit_lifecycle_log

        emit_lifecycle_log(job_id, old_status, status, j)
    except Exception:
        pass

    return j


def list_jobs(status=None):
    """List jobs. Filter by status or get everything."""
    with _db_connection() as conn:
        return _load_jobs_from_conn(conn, status=status)


def get_job(job_id: str):
    """Get a single job by ID. Returns full JSONB payload dict or None."""
    with _db_connection() as conn:
        return _get_job_by_id_conn(conn, job_id)


def process_queue():
    """Run one native scheduling pass; never assign an unfenced legacy row.

    Mode, claims-enabled, canary scope, admission, fairness and reservation
    authority are all enforced by SchedulerService. Failures propagate to the
    caller without starting an alternate allocator.
    """
    report = _control_plane_tick()
    if report is None or not report.placements:
        return []
    hosts = {h["host_id"]: h for h in list_hosts(active_only=False)}
    return [
        (
            get_job(r.job_id) or {"job_id": r.job_id, "name": r.job_id},
            hosts.get(r.host_id, {"host_id": r.host_id}),
        )
        for r in report.placements
    ]


def scheduler_tick():
    """Single scheduler iteration: assign queued jobs to hosts.

    Container lifecycle is managed by the worker agent on each host.
    The scheduler only handles queue processing (job→host assignment).
    Uses _scheduler_lock to prevent concurrent process_queue calls from
    the failover monitor thread.
    """
    with _scheduler_lock:
        try:
            process_queue()
        except Exception as e:
            log.error("Scheduler queue error: %s", e)


_cp_service = None
_cp_config = None


def _control_plane_config():
    """Cached SchedulerConfig (env is static per process); None off postgres."""
    global _cp_config
    if _cp_config is None:
        if _active_backend() != "postgres":
            return None
        from control_plane.scheduler.config import SchedulerConfig

        _cp_config = SchedulerConfig.from_env()
    return _cp_config


def _control_plane_tick():
    """Track A Phase 4: one transactional-scheduler tick (canary/active).

    No-op unless XCELSIOR_SCHEDULER_MODE is canary or active on the
    postgres backend. Failure never enables a compatibility placement path.
    """
    global _cp_service
    from control_plane.scheduler.config import SchedulerMode

    cfg = _control_plane_config()
    if cfg is None or cfg.mode not in (SchedulerMode.CANARY, SchedulerMode.ACTIVE):
        return None
    if _cp_service is None:
        from control_plane.scheduler.service import SchedulerService

        _cp_service = SchedulerService(cfg)
    return _cp_service.tick()


def start_shadow_runner():
    """Track A Phase 3: start the shadow placement runner if enabled.

    Runs the new claim→filter→score pipeline read-only alongside this
    native pipeline and persists would-be decisions for comparison. Requires
    XCELSIOR_SCHEDULER_MODE=shadow, the postgres backend, and migration
    058; anything missing logs once and leaves placement disabled.
    """
    try:
        from control_plane.scheduler.config import SchedulerConfig, SchedulerMode

        cfg = SchedulerConfig.from_env()
        if cfg.mode is not SchedulerMode.SHADOW:
            return None
        if _active_backend() != "postgres":
            log.warning("Shadow scheduler requires the postgres backend; not starting")
            return None
        from control_plane.scheduler.main import run_shadow_loop, shadow_schema_ready

        if not shadow_schema_ready():
            log.error(
                "Shadow scheduler enabled but scheduler_shadow_decisions is "
                "missing — run alembic upgrade to 058; not starting"
            )
            return None
        thread = threading.Thread(
            target=run_shadow_loop, args=(cfg,), name="shadow-scheduler", daemon=True
        )
        thread.start()
        log.info(
            "Shadow scheduler thread started (replica=%s, interval=%ds)",
            cfg.replica_id,
            cfg.shadow_interval_sec,
        )
        return thread
    except Exception as e:
        log.error("Shadow scheduler failed to start: %s", e)
        return None


def scheduler_main():
    """Production scheduler entry point.

    Starts background threads for health monitoring and failover,
    then runs the scheduler tick loop with lease expiry checks.
    Intended to be the single command for the scheduler-worker container.
    """
    log.info("SCHEDULER MAIN starting — tick=2s, health=30s, failover=60s")

    # Start health monitor: pings all hosts every 30s, marks dead/alive
    start_health_monitor(interval=30)
    log.info("Health monitor thread started (30s interval)")

    # Start failover monitor: requeues orphaned jobs every 60s
    start_failover_monitor(interval=60)
    log.info("Failover monitor thread started (60s interval)")

    # Track A Phase 3: shadow placement comparison (no-op unless enabled)
    start_shadow_runner()

    # Track A Phase 7: outbox dispatcher — delivers the transactional
    # writers' side-effect intents (SSE via pg_notify, agent wake).
    if _active_backend() == "postgres":
        try:
            from control_plane.outbox_runtime import start_outbox_dispatcher

            if start_outbox_dispatcher() is not None:
                log.info("Outbox dispatcher thread started")
        except Exception as e:
            log.error("Outbox dispatcher failed to start: %s", e)

    tick_count = 0
    from control_plane.operational_metrics import ServiceHeartbeat

    scheduler_heartbeat = ServiceHeartbeat("scheduler")

    while True:
        try:
            scheduler_heartbeat.emit_if_due()
        except Exception as e:
            log.error("Scheduler heartbeat failed: %s", e)
        scheduler_tick()

        # Fenced lease expiry is owned by SchedulerService's transactional sweep.
        tick_count += 1

        # Reconcile VRAM every 30th tick (60s) to catch drift
        if tick_count % 30 == 0:
            try:
                reconcile_host_vram()
            except Exception as e:
                log.error("VRAM reconciliation failed: %s", e)

        time.sleep(2)


# ── Phase 5 & 6: Run Job / Kill Job ──────────────────────────────────


def ssh_exec(ip, cmd, timeout=30):
    """
    Run a command on a remote host via SSH.
    Key-based auth only. No passwords. No agent forwarding.
    Returns (returncode, stdout, stderr).
    """
    full_cmd = [
        "ssh",
        "-i",
        SSH_KEY_PATH,
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "PasswordAuthentication=no",
        "-o",
        "KbdInteractiveAuthentication=no",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=3",
        f"{SSH_USER}@{ip}",
        cmd,
    ]
    try:
        result = subprocess.run(full_cmd, capture_output=True, text=True, timeout=timeout)
        return result.returncode, result.stdout.strip(), result.stderr.strip()
    except subprocess.TimeoutExpired:
        log.warning("SSH command timed out after %ds to %s: %s", timeout, ip, cmd[:120])
        return 255, "", f"ssh timeout after {timeout}s"


def generate_ssh_keypair(path=None):
    """Generate an Ed25519 SSH keypair. No passphrase. Fast. Secure."""
    path = path or SSH_KEY_PATH
    # Resolve to absolute and ensure it's under home directory
    path = os.path.realpath(os.path.expanduser(path))
    home = os.path.realpath(os.path.expanduser("~"))
    if not path.startswith(home + os.sep):
        log.error("SSH KEYGEN REJECTED: path %s is outside home directory", path)
        raise ValueError(f"SSH key path must be under home directory: {path}")
    if os.path.isdir(path):
        log.error("SSH KEYGEN REJECTED: path %s is a directory, expected file", path)
        raise ValueError(f"SSH key path must be a file, not a directory: {path}")
    if os.path.exists(path):
        log.info("SSH key already exists: %s", path)
        return path

    dirpath = os.path.dirname(path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)
    result = subprocess.run(
        ["ssh-keygen", "-t", "ed25519", "-f", path, "-N", "", "-C", "xcelsior"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode == 0:
        os.chmod(path, 0o600)
        log.info("SSH KEYPAIR GENERATED: %s", path)
    else:
        log.error("SSH KEYGEN FAILED: %s", result.stderr.strip())
    return path


def get_public_key(path=None):
    """Read the public key. For distributing to hosts."""
    path = (path or SSH_KEY_PATH) + ".pub"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return f.read().strip()


def check_job_running(job, host):
    """Check if a job's container is still running. Returns True/False."""
    container_name = job.get("container_name", f"xcl-{job['job_id']}")
    _validate_name(container_name, "container name")
    cmd = f"docker inspect -f '{{{{.State.Running}}}}' {shlex.quote(container_name)}"
    rc, stdout, _ = ssh_exec(host["ip"], cmd)
    return rc == 0 and stdout == "true"


def kill_job(job, host):
    """
    Kill the container. Clean up. Mark job COMPLETE.
    No lingering processes. No orphaned containers.
    """
    container_name = job.get("container_name", f"xcl-{job['job_id']}")
    _validate_name(container_name, "container name")

    # Kill it
    ssh_exec(host["ip"], f"docker kill {shlex.quote(container_name)}")
    # Remove it
    ssh_exec(host["ip"], f"docker rm -f {shlex.quote(container_name)}")
    # NOTE: Caller is responsible for setting the final status (cancelled, completed, etc.)
    log.info(
        "JOB KILLED job=%s host=%s container=%s", job["job_id"], host["host_id"], container_name
    )


def terminate_job(job, host):
    """Hard-kill and fully remove a container (user-initiated terminate).

    This is a destructive operation: the container and its anonymous volumes
    are removed. Named volumes are preserved.
    """
    container_name = job.get("container_name", f"xcl-{job['job_id']}")
    _validate_name(container_name, "container name")
    # Best-effort kill first, then force-remove
    ssh_exec(host["ip"], f"docker kill {shlex.quote(container_name)}")
    ssh_exec(host["ip"], f"docker rm -f {shlex.quote(container_name)}")
    log.info(
        "TERMINATE job=%s host=%s container=%s", job["job_id"], host["host_id"], container_name
    )


def run_job_local(job, docker_image=None):
    """
    Run a job locally (no SSH). For testing or single-machine setups.
    Returns (container_id, container_name) or (None, None) on failure.
    """
    image = docker_image or f"xcelsior/{job['name']}:latest"
    container_name = f"xcl-{job['job_id']}"

    try:
        result = subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--name",
                container_name,
                "--label",
                "xcelsior.managed=true",
                "--label",
                f"xcelsior.job_id={job['job_id']}",
                "--label",
                f"xcelsior.container_name={container_name}",
                image,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception:
        update_job_status(job["job_id"], "failed")
        return None, None

    if result.returncode != 0:
        update_job_status(job["job_id"], "failed")
        return None, None

    container_id = result.stdout.strip()[:12]

    _set_job_fields(job["job_id"], container_id=container_id, container_name=container_name)

    return container_id, container_name


def kill_job_local(container_name):
    """Kill and remove a local container."""
    subprocess.run(["docker", "kill", container_name], capture_output=True, timeout=10)
    subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, timeout=10)


# ── Phase 12: Alerts ─────────────────────────────────────────────────

ALERT_CONFIG = {
    "email_enabled": bool(
        os.environ.get("XCELSIOR_SMTP_HOST") and os.environ.get("XCELSIOR_SMTP_USER")
    ),
    "smtp_host": os.environ.get("XCELSIOR_SMTP_HOST", ""),
    "smtp_port": int(os.environ.get("XCELSIOR_SMTP_PORT", "587")),
    "smtp_user": os.environ.get("XCELSIOR_SMTP_USER", ""),
    "smtp_pass": os.environ.get("XCELSIOR_SMTP_PASS", ""),
    "email_from": os.environ.get("XCELSIOR_EMAIL_FROM", ""),
    "email_to": os.environ.get("XCELSIOR_EMAIL_TO", ""),
    "reply_to": os.environ.get("XCELSIOR_EMAIL_REPLY_TO", ""),
    "telegram_enabled": bool(
        os.environ.get("XCELSIOR_TG_TOKEN") and os.environ.get("XCELSIOR_TG_CHAT_ID")
    ),
    "telegram_bot_token": os.environ.get("XCELSIOR_TG_TOKEN", ""),
    "telegram_chat_id": os.environ.get("XCELSIOR_TG_CHAT_ID", ""),
}


def configure_alerts(**kwargs):
    """Update alert config at runtime."""
    ALERT_CONFIG.update(kwargs)


def send_email(subject, body, to_email=None, *, html_body=None):
    """Send an email alert. SMTP. No dependencies.

    If to_email is provided, sends to that address instead of the admin email.
    """
    cfg = ALERT_CONFIG
    if not cfg["email_enabled"]:
        return False

    try:
        recipient = to_email or cfg["email_to"]
        msg = MIMEText(body)
        if html_body is not None:
            msg = MIMEMultipart("alternative")
            msg.attach(MIMEText(body, "plain", "utf-8"))
            msg.attach(MIMEText(html_body, "html", "utf-8"))
        msg["Subject"] = subject
        msg["From"] = cfg["email_from"]
        msg["To"] = recipient
        if cfg.get("reply_to"):
            msg["Reply-To"] = cfg["reply_to"]

        with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"]) as server:
            server.starttls()
            server.login(cfg["smtp_user"], cfg["smtp_pass"])
            server.send_message(msg)

        log.info("EMAIL SENT: %s -> %s", subject, recipient)
        return True
    except Exception as e:
        log.error("EMAIL FAILED: %s | %s", subject, e)
        return False


def send_telegram(message):
    """Send a Telegram alert. HTTP POST. No dependencies."""
    cfg = ALERT_CONFIG
    if not cfg["telegram_enabled"]:
        return False

    try:
        url = f"https://api.telegram.org/bot{cfg['telegram_bot_token']}/sendMessage"
        payload = json.dumps(
            {
                "chat_id": cfg["telegram_chat_id"],
                "text": f"[Xcelsior] {message}",
                "parse_mode": "HTML",
            }
        ).encode()

        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}
        )
        urllib.request.urlopen(req, timeout=10)

        log.info("TELEGRAM SENT: %s", message)
        return True
    except Exception as e:
        log.error("TELEGRAM FAILED: %s | %s", message, e)
        return False


def alert(subject, body=None):
    """
    Send an alert through all enabled channels.
    Fire and forget. Non-blocking.
    """
    body = body or subject
    sent = []

    if ALERT_CONFIG["email_enabled"]:
        threading.Thread(target=send_email, args=(subject, body), daemon=True).start()
        sent.append("email")

    if ALERT_CONFIG["telegram_enabled"]:
        threading.Thread(
            target=send_telegram, args=(f"<b>{subject}</b>\n{body}",), daemon=True
        ).start()
        sent.append("telegram")

    if not sent:
        log.debug("ALERT (no channels): %s", subject)
    return sent


# A host is paged only when it has been unreachable this long, and its
# recovery is paged only if its outage was. Requeueing does not wait for this:
# jobs move after HOST_DEATH_GRACE_SEC. On 2026-11-25..12-05 every agent restart
# and short network blip became a HOST DOWN with no message when it came back.
HOST_DOWN_ALERT_SEC = int(os.environ.get("XCELSIOR_HOST_DOWN_ALERT_SEC", "900"))
HOST_DOWN_ALERT_MAX_AGE_SEC = 24 * 3600
# The same host failing jobs for the same reason is one incident.
JOB_FAILURE_ALERT_WINDOW_SEC = 6 * 3600
_job_failure_alerted: dict[tuple[str, str], float] = {}


def _minutes(seconds: float) -> str:
    minutes = max(1, int(seconds // 60))
    return f"{minutes} min" if minutes < 120 else f"{minutes / 60:.1f} h"


def _record_alert_in_ledger(record) -> None:
    """Keep a message in the alert ledger (`ops_alerts`), so it can be triaged later.

    Best effort, after the message is on its way: the ledger never stands
    between an outage and the person who must hear about it.
    """
    try:
        from control_plane import ops_alerts
        from control_plane.db import control_plane_transaction

        with control_plane_transaction() as conn:
            record(conn, ops_alerts)
    except Exception as exc:
        log.warning("alert ledger: message not recorded: %s", exc)


def _utc(epoch: float):
    from datetime import datetime, timezone

    return datetime.fromtimestamp(epoch, timezone.utc)


def alert_host_dead(host_id, ip, down_for_sec=None):
    """A host has been unreachable for HOST_DOWN_ALERT_SEC. Sound the alarm."""
    since = f" for {_minutes(down_for_sec)}" if down_for_sec else ""
    summary = f"Host {host_id} ({ip}) has not reported{since}. Its running jobs were requeued."
    alert(f"HOST DOWN: {host_id}", summary)
    started = _utc(time.time() - (down_for_sec or 0))
    _record_alert_in_ledger(
        lambda conn, ledger: ledger.record_scheduler_alert(
            conn,
            kind="host_down",
            subject=str(host_id),
            started_at=started,
            summary=summary,
            labels={"host": str(host_id)},
        )
    )


def alert_host_recovered(host_id, ip, down_for_sec=None):
    """The pair of a HOST DOWN: the host reports again."""
    after = f" after {_minutes(down_for_sec)}" if down_for_sec else ""
    alert(f"HOST RECOVERED: {host_id}", f"Host {host_id} ({ip}) is reporting again{after}.")
    ended = _utc(time.time())
    _record_alert_in_ledger(
        lambda conn, ledger: ledger.end_scheduler_alert(
            conn, kind="host_down", subject=str(host_id), ended_at=ended
        )
    )


def alert_job_failed(job_id, job_name, host_id=None, failure_code=None):
    """A job failed for a reason on the host's side, could not mount the
    platform's storage, or exhausted its failover."""
    host = host_id or "unknown"
    key = (str(host), str(failure_code or "failover"))
    now = time.time()
    last = _job_failure_alerted.get(key)
    if last is not None and now - last < JOB_FAILURE_ALERT_WINDOW_SEC:
        log.warning(
            "JOB FAILED %s on %s (%s): already alerted for this host and cause",
            job_id,
            host,
            key[1],
        )
        return []
    _job_failure_alerted[key] = now
    reason = f" ({failure_code})" if failure_code else ""
    summary = (
        f"Job {job_id} ({job_name}) failed on host {host}{reason}. "
        "Further failures on this host for the same reason in the next 6 h are not re-sent."
    )
    sent = alert(f"JOB FAILED: {job_name}", summary)
    at = _utc(now)
    _record_alert_in_ledger(
        lambda conn, ledger: ledger.record_scheduler_alert(
            conn,
            kind="job_failed",
            subject=f"{key[0]}:{key[1]}",
            started_at=at,
            ended_at=at,
            summary=summary,
            labels={"host": key[0], "failure_code": key[1], "job_id": str(job_id)},
        )
    )
    return sent


# ── Phase 14: Failover ────────────────────────────────────────────────


def _clear_job_output(job_id) -> None:
    """Drop the previous attempt's logs, both persisted and buffered.

    Best-effort on purpose: failing to clear logs must not fail the requeue the
    user asked for. A stale log tail is a confusing next run; a refused requeue
    is a broken one.
    """
    try:
        from db import _get_pg_pool

        with _get_pg_pool().connection() as conn:
            conn.execute("DELETE FROM job_logs WHERE job_id = %s", (job_id,))
            conn.commit()
    except Exception as exc:
        log.warning("requeue: could not clear persisted logs for %s: %s", job_id, exc)
    try:
        from routes.instances import _job_log_buffers

        _job_log_buffers.pop(job_id, None)
    except Exception as exc:
        log.debug("requeue: could not clear log buffer for %s: %s", job_id, exc)


def requeue_job(job_id, *, user_initiated: bool = False, expected_version: int | None = None):
    """
    Reset a failed/running/leased/assigned job back to queued.
    Increment retry counter (failover only). Clear host assignment. Release VRAM.
    If max retries exceeded, mark permanently failed — unless user_initiated.
    """
    exhausted = None
    requeued = None

    with _atomic_mutation() as conn:
        j = _get_job_by_id_conn(conn, job_id)
        if not j:
            return None
        from abuse_policy import account_suspended, job_blocked

        if job_blocked(conn, job_id, backend=_active_backend()) or account_suspended(j):
            return None
        if expected_version is not None and int(j.get("version") or 0) != int(expected_version):
            return None

        # Phase 4 boundary: a job bound by the transactional scheduler
        # (active attempt) is owned by the lease/fencing engine — its
        # failover path is the lease-expiry sweep, which fails the
        # attempt, releases device allocations exactly once, and requeues
        # with a fresh fence. A legacy requeue here would clobber the
        # jobs projection while attempt/lease/allocations stay live.
        # (User relaunch for v2 jobs arrives with the Phase 5 attempt
        # termination flow.)
        if _active_backend() == "postgres":
            _row = conn.execute(
                "SELECT active_attempt_id FROM jobs WHERE job_id = %s",
                (job_id,),
            ).fetchone()
            _owned = (
                (_row.get("active_attempt_id") if isinstance(_row, dict) else _row[0])
                if _row
                else None
            )
            if _owned:
                log.warning(
                    "REQUEUE REJECTED job=%s — attempt-owned (attempt=%s); "
                    "lease engine owns its failover",
                    job_id,
                    _owned,
                )
                return None

        # Cancelled is terminal for automated failover. A user may explicitly
        # relaunch it through the authenticated requeue endpoint.
        if j["status"] == "cancelled" and not user_initiated:
            log.warning(
                "REQUEUE REJECTED job=%s status=cancelled — explicit relaunch required", job_id
            )
            return None

        if j["status"] not in (
            "running",
            "starting",
            "failed",
            "leased",
            "assigned",
            "cancelled",
        ):
            log.warning("REQUEUE REJECTED job=%s status=%s — not requeuable", job_id, j["status"])
            return None

        old_host_id = j.get("host_id")
        old_status = j["status"]

        # Release VRAM if the job had any reserved on its host
        reserved = float(j.get("vram_reserved_gb", j.get("vram_needed_gb", 0)) or 0)
        if old_host_id and reserved > 0 and old_status in ("running", "starting"):
            _release_host_vram(conn, old_host_id, reserved)
            log.info(
                "REQUEUE VRAM RELEASED job=%s host=%s vram=%.2fGB", job_id, old_host_id, reserved
            )

        # Manual UI relaunch resets the failover counter — user explicitly opted in.
        if user_initiated:
            retries = 0
        else:
            retries = int(j.get("retries", 0) or 0) + 1
        max_retries = int(j.get("max_retries", 3) or 3)

        if not user_initiated and retries > max_retries:
            j["status"] = "failed"
            j["completed_at"] = time.time()
            j["vram_reserved_gb"] = 0
            _upsert_job_row(conn, j)
            exhausted = (retries, max_retries, j.get("name", "?"), old_host_id)
        else:
            j["status"] = "queued"
            j["host_id"] = None
            j["started_at"] = None
            j["completed_at"] = None
            j["submitted_at"] = time.time()
            j["retries"] = retries
            j["vram_reserved_gb"] = 0
            j.pop("failure_reason", None)
            j.pop("host_gpu_model", None)
            j.pop("host_vram_gb", None)
            j.pop("error_message", None)
            # **A requeue destroys the container, so the host key it presented
            # is gone.** Clearing on host *change* (in `update_job_status`) is
            # not sufficient here: a requeue can be re-placed on the same host
            # and still get a new container with new keys, and even when it
            # moves there is a window — queued, `host_id` already None,
            # `public_ssh_port` still in the payload — where the dead
            # container's fingerprint would still be served.
            #
            # It belongs in this list: like `host_gpu_model` and `host_vram_gb`
            # it is a fact about a container that no longer exists. Ungated, so
            # it covers automatic retries as well as user relaunches.
            j.pop("host_key_fingerprint", None)
            if user_initiated:
                j["relaunch_count"] = int(j.get("relaunch_count", 0) or 0) + 1
            _upsert_job_row(conn, j)
            requeued = (j, retries, max_retries, old_host_id or "—", old_status)

    if exhausted:
        retries, max_retries, name, host_id = exhausted
        log.error(
            "FAILOVER EXHAUSTED job=%s retries=%d/%d — permanently failed",
            job_id,
            retries,
            max_retries,
        )
        alert_job_failed(job_id, name, host_id)
        # Detach any volumes still attached to this instance
        try:
            from volumes import get_volume_engine

            ve = get_volume_engine()
            detached = ve.detach_all_for_instance(job_id)
            if detached:
                log.info("FAILOVER EXHAUSTED: detached %d volumes from job %s", detached, job_id)
        except Exception as e:
            log.warning("FAILOVER EXHAUSTED: volume detach failed for job %s: %s", job_id, e)
        return None

    if requeued:
        j, retries, max_retries, old_host, old_status = requeued
        log.warning(
            "FAILOVER REQUEUE job=%s retry=%d/%d old_host=%s",
            job_id,
            retries,
            max_retries,
            old_host,
        )
        # Starting a job over means starting its output over, and that is a
        # property of the requeue rather than of whichever route asked for it.
        # It lived in `/instance/{job_id}/requeue` only, so `/api/v1/instances/
        # {job_id}/retry` — the path `retry_instance` calls — left the previous
        # attempt's output mixed into the next run.
        #
        # Ordering is load-bearing and was documented at the old call site:
        # the wipe must precede `emit_lifecycle_log`, never follow it, or it
        # deletes the lifecycle lines that call is about to write. Here it does.
        #
        # Gated on `user_initiated` deliberately. Both user-facing doors pass
        # it; automatic failover does not, and a failover that erased the logs
        # explaining *why* it failed over would destroy the evidence for the
        # retry it just performed.
        if user_initiated:
            _clear_job_output(job_id)
        try:
            from routes.instances import emit_lifecycle_log

            emit_lifecycle_log(job_id, old_status, "queued", j)
        except Exception:
            pass
        return j

    return None


def failover_dead_hosts():
    """
    Find all running jobs on dead hosts. Requeue them.
    This is the core failover loop — call it after check_hosts().
    Returns list of requeued jobs.
    """
    dead_host_ids = {
        h["host_id"] for h in list_hosts(active_only=False) if h.get("status") == "dead"
    }

    if not dead_host_ids:
        return []

    jobs = load_jobs()
    requeued = []

    for j in jobs:
        if j["status"] == "running" and j.get("host_id") in dead_host_ids:
            log.warning("FAILOVER DETECTED job=%s on dead host=%s", j["job_id"], j["host_id"])
            result = requeue_job(j["job_id"])
            if result:
                requeued.append(result)

    return requeued


def failover_and_reassign():
    """
    Full failover cycle:
    1. Check hosts (ping) — dead hosts trigger _requeue_dead_host_jobs which
       delegates to requeue_job() per-job (releases VRAM, increments retry counter)
    2. Leave re-placement to the next native scheduler tick.
    Returns the compatibility result shape without inline assignments.
    """
    check_hosts()

    # check_hosts() already requeues jobs from newly-dead hosts via
    # _requeue_dead_host_jobs → requeue_job(), so we only need to
    # run the assignment pass here.
    # Lease expiry and the next native scheduler tick own re-placement.
    return [], []


# ── Auto-Remediation: Checkpoint + Re-Queue ──────────────────────────
# Docker CRIU Checkpoint support for transparent job migration.
# On health check failure, checkpoint the container, snapshot its state,
# then requeue with the checkpoint reference so the next host can resume.

CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")


def checkpoint_container(host_id: str, job_id: str, container_name: str = "") -> dict | None:
    """Create a Docker CRIU checkpoint for a running container on a remote host.

    Uses `docker checkpoint create` via SSH to freeze the container state.
    Returns checkpoint metadata or None on failure.
    """
    if not container_name:
        # Match the worker container naming convention: xcl-{job_id}
        container_name = f"xcl-{job_id}"

    # Validate inputs to prevent path traversal / injection.
    # _validate_name allows "/" and "..". Those are safe for the local realpath
    # check below and unsafe in the remote directory, which is not resolved here.
    _validate_name(job_id, "job_id")
    _validate_name(container_name, "container name")
    from criu_hosts import checkpoint_part_is_safe

    if not checkpoint_part_is_safe(job_id) or not checkpoint_part_is_safe(container_name):
        log.error("CHECKPOINT NAME REJECTED job=%s container=%s", job_id, container_name)
        return None

    checkpoint_name = f"ckpt-{job_id}-{int(time.time())}"
    if not checkpoint_part_is_safe(checkpoint_name):
        log.error("CHECKPOINT NAME REJECTED job=%s name=%s", job_id, checkpoint_name)
        return None
    checkpoint_path = os.path.join(CHECKPOINT_DIR, checkpoint_name)

    # Ensure checkpoint_path stays under CHECKPOINT_DIR
    resolved = os.path.realpath(checkpoint_path)
    if not resolved.startswith(os.path.realpath(CHECKPOINT_DIR)):
        log.error("CHECKPOINT PATH TRAVERSAL BLOCKED: %s", checkpoint_path)
        return None

    # Look up host IP for SSH
    with _db_connection() as conn:
        host = _get_host_by_id_conn(conn, host_id)
    if not host or not host.get("ip"):
        log.error("CHECKPOINT FAILED: host %s not found or missing IP", host_id)
        return None
    host_ip = host["ip"]

    try:
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)

        remote_ckpt_dir = f"/tmp/xcelsior-checkpoints/{checkpoint_name}"
        quoted_remote = shlex.quote(remote_ckpt_dir)
        docker_cmd = (
            f"mkdir -p {quoted_remote} && "
            f"docker checkpoint create "
            f"--checkpoint-dir={quoted_remote} "
            f"--leave-running=false "
            f"{shlex.quote(container_name)} {shlex.quote(checkpoint_name)}"
        )

        log.info(
            "CHECKPOINT job=%s host=%s container=%s checkpoint=%s",
            job_id,
            host_id,
            container_name,
            checkpoint_name,
        )

        # Execute checkpoint on remote host via SSH
        rc, stdout, stderr = ssh_exec(host_ip, docker_cmd)

        checkpoint_meta = {
            "checkpoint_name": checkpoint_name,
            "checkpoint_path": remote_ckpt_dir,
            "local_path": checkpoint_path,
            "job_id": job_id,
            "host_id": host_id,
            "host_ip": host_ip,
            "container": container_name,
            "created_at": time.time(),
            "success": rc == 0,
            "stderr": (stderr or "")[:500],
        }

        # Persist metadata locally
        meta_file = os.path.join(checkpoint_path, "meta.json")
        os.makedirs(checkpoint_path, exist_ok=True)
        with open(meta_file, "w") as f:
            json.dump(checkpoint_meta, f, indent=2)

        if not checkpoint_meta["success"]:
            log.error(
                "CHECKPOINT DOCKER FAILED job=%s host=%s: %s",
                job_id,
                host_id,
                checkpoint_meta["stderr"],
            )
            return None

        return checkpoint_meta

    except Exception as e:
        log.error("CHECKPOINT FAILED job=%s host=%s: %s", job_id, host_id, e)

    return None


def resume_from_checkpoint(job_id: str, target_host_id: str, checkpoint_meta: dict) -> bool:
    """Resume a checkpointed job on a new host via SSH.

    Transfers the checkpoint via the scheduler (source→scheduler→target)
    since hosts don't have cross-host SSH credentials.
    Updates job status and reserves VRAM on success.
    """
    checkpoint_name = checkpoint_meta.get("checkpoint_name", "")
    checkpoint_path = checkpoint_meta.get("checkpoint_path", "")
    source_ip = checkpoint_meta.get("host_ip", "")
    container = checkpoint_meta.get("container", f"xcl-{job_id}")

    if not checkpoint_name:
        log.error("RESUME FAILED: no checkpoint_name for job=%s", job_id)
        return False

    # Validate inputs
    _validate_name(checkpoint_name, "checkpoint name")
    _validate_name(container, "container name")

    # Look up target host IP
    target_ip = ""

    def _restart_source_if_stopped(*, already_tried: bool = False) -> None:
        """Put the source container back. Checkpoint already stopped it.

        ``already_tried`` is for a same-host start that just failed: repeating
        that command does not help. A cross-host failure, or a start we killed
        ourselves, still needs one start on the source.
        """
        if "source_restarted" in checkpoint_meta:
            return
        if not source_ip or not checkpoint_name:
            return
        if already_tried and target_ip and source_ip == target_ip:
            checkpoint_meta["source_restarted"] = False
            return
        remote = checkpoint_path or f"/tmp/xcelsior-checkpoints/{checkpoint_name}"
        src_cmd = (
            f"docker start "
            f"--checkpoint-dir={shlex.quote(remote)} "
            f"--checkpoint={shlex.quote(checkpoint_name)} "
            f"{shlex.quote(container)}"
        )
        src_rc, _, src_err = ssh_exec(source_ip, src_cmd, timeout=120)
        checkpoint_meta["source_restarted"] = src_rc == 0
        if src_rc != 0:
            log.error(
                "RESUME SOURCE RESTART FAILED job=%s: %s",
                job_id,
                (src_err or "")[:300],
            )

    with _db_connection() as conn:
        target_host = _get_host_by_id_conn(conn, target_host_id)
    if not target_host or not target_host.get("ip"):
        log.error("RESUME FAILED: target host %s not found or missing IP", target_host_id)
        _restart_source_if_stopped()
        return False
    target_ip = target_host["ip"]

    log.info(
        "RESUME job=%s target_host=%s checkpoint=%s",
        job_id,
        target_host_id,
        checkpoint_name,
    )

    try:
        remote_ckpt_dir = checkpoint_path or f"/tmp/xcelsior-checkpoints/{checkpoint_name}"

        # Step 1: Transfer checkpoint via scheduler if source != target.
        # Hosts don't have SSH keys to each other, so we pull to the
        # scheduler first, then push to the target.
        if source_ip and source_ip != target_ip:
            os.makedirs(CHECKPOINT_DIR, exist_ok=True)
            local_staging = os.path.join(CHECKPOINT_DIR, checkpoint_name)
            # scp -r host:/dir/name existing-name/ nests a second copy inside
            # name/name, and docker start then looks in the empty parent.
            # Copy into the parent so the image lands at parent/name.
            if os.path.isdir(local_staging) and not os.path.islink(local_staging):
                shutil.rmtree(local_staging)
            elif os.path.lexists(local_staging):
                os.remove(local_staging)

            pull_dest = (
                CHECKPOINT_DIR if CHECKPOINT_DIR.endswith(os.sep) else CHECKPOINT_DIR + os.sep
            )
            # Pull from source host to scheduler
            pull_cmd = [
                "scp",
                "-r",
                "-i",
                SSH_KEY_PATH,
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "PasswordAuthentication=no",
                f"{SSH_USER}@{source_ip}:{remote_ckpt_dir}",
                pull_dest,
            ]
            pull_result = subprocess.run(pull_cmd, capture_output=True, text=True, timeout=300)
            if pull_result.returncode != 0:
                log.error(
                    "RESUME TRANSFER PULL FAILED job=%s: %s",
                    job_id,
                    (pull_result.stderr or "")[:300],
                )
                _restart_source_if_stopped()
                return False

            # Push from scheduler to target host
            push_cmd = [
                "scp",
                "-r",
                "-i",
                SSH_KEY_PATH,
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "PasswordAuthentication=no",
                local_staging,
                f"{SSH_USER}@{target_ip}:/tmp/xcelsior-checkpoints/",
            ]
            push_result = subprocess.run(push_cmd, capture_output=True, text=True, timeout=300)
            if push_result.returncode != 0:
                log.error(
                    "RESUME TRANSFER PUSH FAILED job=%s: %s",
                    job_id,
                    (push_result.stderr or "")[:300],
                )
                _restart_source_if_stopped()
                return False

            log.info(
                "RESUME CHECKPOINT TRANSFERRED job=%s via scheduler: %s -> %s",
                job_id,
                source_ip,
                target_ip,
            )

        # Step 2: Start container from checkpoint on target host
        docker_cmd = (
            f"docker start "
            f"--checkpoint-dir={shlex.quote(remote_ckpt_dir)} "
            f"--checkpoint={shlex.quote(checkpoint_name)} "
            f"{shlex.quote(container)}"
        )
        rc, stdout, stderr = ssh_exec(target_ip, docker_cmd)

        if rc == 0:
            # Step 3: Update job status and reserve VRAM
            result = update_job_status(job_id, "running", target_host_id)
            if not result:
                # VRAM reservation failed — kill the orphaned container
                log.error(
                    "RESUME VRAM RESERVATION FAILED job=%s on host=%s — killing container",
                    job_id,
                    target_host_id,
                )
                ssh_exec(target_ip, f"docker kill {shlex.quote(container)}")
                _restart_source_if_stopped()
                return False
            log.info("RESUME SUCCESS job=%s on host=%s", job_id, target_host_id)
            return True

        log.error(
            "RESUME FAILED job=%s: %s",
            job_id,
            (stderr or "")[:300],
        )
        _restart_source_if_stopped(already_tried=True)
    except subprocess.TimeoutExpired:
        log.error("RESUME TRANSFER TIMEOUT job=%s", job_id)
        _restart_source_if_stopped()
    except Exception as e:
        log.error("RESUME EXCEPTION job=%s: %s", job_id, e)
        _restart_source_if_stopped()

    return False


# Health failure tracking: consecutive failures per host
_health_failure_counts: dict[str, int] = {}
HEALTH_FAILURE_THRESHOLD = 3  # Consecutive failures before remediation


def remediate_unhealthy_host(host_id: str) -> list[dict]:
    """Auto-remediate an unhealthy host: checkpoint running jobs and re-queue.

    Called when a host has HEALTH_FAILURE_THRESHOLD consecutive health check
    failures. Steps:
    1. Checkpoint all running containers on the host (best-effort)
    2. Re-queue jobs with checkpoint metadata for resume
    3. Mark host as dead

    Returns list of requeued job dicts with checkpoint info.
    """
    jobs = load_jobs()
    running_on_host = [j for j in jobs if j["status"] == "running" and j.get("host_id") == host_id]

    if not running_on_host:
        log.info("REMEDIATE host=%s has no running jobs", host_id)
        return []

    requeued = []

    for job in running_on_host:
        job_id = job["job_id"]
        log.warning("REMEDIATE CHECKPOINT job=%s on unhealthy host=%s", job_id, host_id)

        # Step 1: Attempt checkpoint (best-effort)
        ckpt = checkpoint_container(host_id, job_id)

        # Step 2: Requeue with checkpoint reference
        result = requeue_job(job_id)
        if result:
            if ckpt and ckpt.get("success"):
                # Persist checkpoint metadata atomically via _set_job_fields
                # (single read-modify-write transaction avoids TOCTOU race
                # where process_queue could reassign the job between transactions)
                _set_job_fields(result["job_id"], resume_from=ckpt)
                result["resume_from"] = ckpt
            requeued.append(result)

    # Step 3: Record remediation
    with_checkpoint = sum(1 for row in requeued if isinstance(row, dict) and row.get("resume_from"))
    log.warning(
        "REMEDIATE COMPLETE host=%s: %d jobs requeued, %d with a checkpoint",
        host_id,
        len(requeued),
        with_checkpoint,
    )

    return requeued


def record_health_check(host_id: str, healthy: bool) -> dict | None:
    """Record a health check result and trigger remediation if needed.

    Returns remediation result if threshold exceeded, else None.
    """
    if healthy:
        _health_failure_counts.pop(host_id, None)
        return None

    count = _health_failure_counts.get(host_id, 0) + 1
    _health_failure_counts[host_id] = count

    if count >= HEALTH_FAILURE_THRESHOLD:
        log.warning(
            "HEALTH THRESHOLD EXCEEDED host=%s failures=%d — triggering remediation",
            host_id,
            count,
        )
        _health_failure_counts.pop(host_id, None)
        requeued = remediate_unhealthy_host(host_id)
        return {"host_id": host_id, "action": "remediated", "requeued": requeued}

    return None


def start_failover_monitor(interval=10, callback=None):
    """
    Run failover checks in a background thread.
    Ping hosts, requeue orphaned jobs, reassign.
    """

    def loop():
        while True:
            try:
                requeued, assigned = failover_and_reassign()
                if callback and (requeued or assigned):
                    callback(requeued, assigned)
            except Exception as e:
                log.error("Failover monitor error: %s", e)
            time.sleep(interval)

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return t


# ── Phase 16: Docker Image Builder ───────────────────────────────────

BUILDS_DIR = os.path.join(os.path.dirname(__file__), "builds")
REGISTRY = os.environ.get("XCELSIOR_REGISTRY", "")


def generate_dockerfile(model_name, base_image="python:3.11-slim", quantize=None):
    """
    Generate a Dockerfile for a model.
    Supports optional quantization step (gguf, gptq, awq).
    Returns Dockerfile contents as a string.
    """
    quant_step = ""
    if quantize == "gguf":
        quant_step = (
            "RUN pip install --no-cache-dir llama-cpp-python && \\\n"
            "    python -c \"print('GGUF quantize ready')\"\n"
        )
    elif quantize == "gptq":
        quant_step = (
            "RUN pip install --no-cache-dir auto-gptq && \\\n"
            "    python -c \"print('GPTQ quantize ready')\"\n"
        )
    elif quantize == "awq":
        quant_step = (
            "RUN pip install --no-cache-dir autoawq && \\\n"
            "    python -c \"print('AWQ quantize ready')\"\n"
        )

    dockerfile = f"""FROM {base_image}

LABEL maintainer="xcelsior"
LABEL model="{model_name}"

WORKDIR /app

# Install model dependencies
RUN pip install --no-cache-dir torch transformers accelerate

{quant_step}# Copy model files
COPY . /app/

# Default: run the model server
CMD ["python", "-m", "http.server", "8080"]
"""
    return dockerfile


def build_image(
    model_name, context_dir=None, tag=None, quantize=None, base_image="python:3.11-slim"
):
    """
    Build a Docker image for a model.
    1. Generate Dockerfile
    2. Write to build dir
    3. docker build
    Returns (image_tag, success).
    """
    build_dir = context_dir or os.path.join(BUILDS_DIR, model_name)
    os.makedirs(build_dir, exist_ok=True)

    # Generate and write Dockerfile
    dockerfile = generate_dockerfile(model_name, base_image=base_image, quantize=quantize)
    dockerfile_path = os.path.join(build_dir, "Dockerfile")
    with open(dockerfile_path, "w") as f:
        f.write(dockerfile)

    tag = tag or f"xcelsior/{model_name}:latest"

    log.info(
        "BUILD START model=%s tag=%s dir=%s quantize=%s",
        model_name,
        tag,
        build_dir,
        quantize or "none",
    )

    try:
        result = subprocess.run(
            ["docker", "build", "-t", tag, build_dir],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            log.error("BUILD FAILED model=%s err=%s", model_name, result.stderr.strip())
            return tag, False

        log.info("BUILD SUCCESS model=%s tag=%s", model_name, tag)
        return tag, True

    except subprocess.TimeoutExpired:
        log.error("BUILD TIMEOUT model=%s (600s)", model_name)
        return tag, False
    except Exception as e:
        log.error("BUILD ERROR model=%s err=%s", model_name, e)
        return tag, False


def push_image(tag, registry=None):
    """
    Push an image to a registry.
    If no registry configured, just tag locally.
    Returns (remote_tag, success).
    """
    registry = registry or REGISTRY
    if not registry:
        log.warning("PUSH SKIP — no registry configured. Set XCELSIOR_REGISTRY.")
        return tag, False

    remote_tag = (
        f"{registry}/{tag}"
        if "/" not in tag[: tag.index(":")]
        else f"{registry}/{tag.split('/')[-1]}"
    )

    try:
        # Tag for remote
        subprocess.run(
            ["docker", "tag", tag, remote_tag], capture_output=True, text=True, timeout=30
        )

        # Push
        result = subprocess.run(
            ["docker", "push", remote_tag],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode != 0:
            log.error("PUSH FAILED tag=%s err=%s", remote_tag, result.stderr.strip())
            return remote_tag, False

        log.info("PUSH SUCCESS tag=%s", remote_tag)
        return remote_tag, True

    except Exception as e:
        log.error("PUSH ERROR tag=%s err=%s", remote_tag, e)
        return remote_tag, False


def build_and_push(
    model_name, context_dir=None, quantize=None, base_image="python:3.11-slim", push=True
):
    """
    Full pipeline: generate Dockerfile, build image, optionally push.
    Returns dict with build results.
    """
    tag, built = build_image(
        model_name, context_dir=context_dir, quantize=quantize, base_image=base_image
    )

    result = {
        "model": model_name,
        "tag": tag,
        "quantize": quantize,
        "built": built,
        "pushed": False,
        "remote_tag": None,
    }

    if built and push:
        remote_tag, pushed = push_image(tag)
        result["pushed"] = pushed
        result["remote_tag"] = remote_tag

    return result


def list_builds():
    """List all local build directories."""
    if not os.path.exists(BUILDS_DIR):
        return []
    builds = []
    for name in sorted(os.listdir(BUILDS_DIR)):
        build_dir = os.path.join(BUILDS_DIR, name)
        if os.path.isdir(build_dir):
            has_dockerfile = os.path.exists(os.path.join(build_dir, "Dockerfile"))
            builds.append(
                {
                    "model": name,
                    "path": build_dir,
                    "has_dockerfile": has_dockerfile,
                }
            )
    return builds


# ── Phase 17: Marketplace ────────────────────────────────────────────

MARKETPLACE_FILE = os.environ.get(
    "XCELSIOR_MARKETPLACE_FILE", os.path.join(os.path.dirname(__file__), "marketplace.json")
)
# Phase 4 supply incentive: new providers pay 0% platform fee for their first
# N days of listing, to bootstrap liquidity. Set to 0 to disable. Each account's
# window is stored when it first lists (billing/intro_window.py), with the
# length in force then, so a change here never moves a window already open.
# 30 days since 2026-12-09 (owner decision; it was 90).
PROVIDER_INTRO_FEE_DAYS = int(os.environ.get("XCELSIOR_PROVIDER_INTRO_FEE_DAYS", "30"))


def load_marketplace():
    """Load marketplace listings."""
    return _load_state_list(MARKETPLACE_FILE)


def save_marketplace(listings):
    """Write marketplace listings."""
    _save_state_list(MARKETPLACE_FILE, listings)


def base_platform_cut() -> float:
    """The platform's base cut as a fraction: the ladder's operator tier."""
    from ladder import base_cut_bps

    return base_cut_bps() / 10_000


def _infer_platform_fees_from_payout(payout: float, cut: float) -> float:
    """Infer platform revenue from accumulated provider payout and fee cut."""
    if payout <= 0 or not (0 < cut < 1):
        return 0.0
    return round(payout * cut / (1 - cut), 6)


def _host_owner(cur, host_id: str) -> str | None:
    cur.execute("SELECT owner_user_id FROM hosts WHERE host_id = %s", (host_id,))
    row = cur.fetchone()
    return (row["owner_user_id"] if isinstance(row, dict) else row[0]) if row else None


def _open_intro_window(host_id: str, listed_at: float) -> None:
    """Open the host owner's new-provider window at this listing, if it has none yet.

    The window is the account's, stored once (``intro_window``): the first
    listing of any of its hosts opens it, and a later listing never moves it.
    A host without an owner opens nothing.
    """
    from db import _get_pg_pool
    from intro_window import open_window

    with _get_pg_pool().connection() as conn:
        cur = conn.cursor()
        open_window(cur, _host_owner(cur, host_id), listed_at, PROVIDER_INTRO_FEE_DAYS)


def _listed_platform_cut(value, base: float) -> float:
    """A stored cut of 0% is a real cut. Only a missing cut falls back to the base."""
    if value is None:
        return base
    return float(value)


def _fee_split_micros(total_cost_cad: float, cut: float) -> tuple[int, int]:
    """Platform fee and host payout in micro-CAD. A 0% cut leaves the whole charge."""
    from decimal import Decimal, ROUND_HALF_UP

    from money import cad_to_micros

    total = cad_to_micros(total_cost_cad)
    fee = int((Decimal(total) * Decimal(str(cut))).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    if fee < 0:
        fee = 0
    if fee > total:
        fee = total
    return fee, total - fee


def _platform_cut_for_host(host_id: str) -> float:
    """The platform cut a host's listing shows.

    The base cut (:func:`base_platform_cut`), or 0% while the host owner's
    new-provider window is open (``intro_window``). What a charge pays is
    decided by the payout split (``provider_payouts.cut_schedule``), which
    reads the same window and then the owner's ladder tier.
    """
    from db import _get_pg_pool
    from intro_window import window_end

    with _get_pg_pool().connection() as conn:
        cur = conn.cursor()
        end = window_end(cur, _host_owner(cur, host_id))
    if end is not None and time.time() < end:
        return 0.0
    return base_platform_cut()


def _sync_marketplace_listing(listing: dict) -> bool:
    """Upgrade legacy listing fee metadata and apply reputation-managed cuts."""
    if not isinstance(listing, dict):
        return False

    changed = False
    base_cut = base_platform_cut()
    current_cut = _listed_platform_cut(listing.get("platform_cut"), base_cut)

    if "total_platform_fees" not in listing:
        listing["total_platform_fees"] = _infer_platform_fees_from_payout(
            float(listing.get("total_earned", 0.0) or 0.0),
            current_cut,
        )
        changed = True

    source = listing.get("platform_cut_source")
    if source == "manual":
        return changed

    if (
        source is None
        and "platform_cut" in listing
        and not math.isclose(current_cut, base_cut, rel_tol=0, abs_tol=1e-9)
    ):
        listing["platform_cut_source"] = "manual"
        return True

    desired_cut = _platform_cut_for_host(str(listing.get("host_id", "")).strip())
    if (
        source == "reputation"
        or "platform_cut" not in listing
        or math.isclose(current_cut, base_cut, rel_tol=0, abs_tol=1e-9)
    ):
        if not math.isclose(current_cut, desired_cut, rel_tol=0, abs_tol=1e-9):
            listing["platform_cut"] = desired_cut
            changed = True
        if listing.get("platform_cut_source") != "reputation":
            listing["platform_cut_source"] = "reputation"
            changed = True

    return changed


def _sync_marketplace_listings(listings: list[dict], persist: bool = False) -> list[dict]:
    """Apply marketplace listing fee upgrades in-memory and optionally persist."""
    changed = False
    for listing in listings:
        if _sync_marketplace_listing(listing):
            changed = True
    if changed and persist:
        save_marketplace(listings)
    return listings


def list_rig(
    host_id,
    gpu_model,
    vram_gb,
    price_per_hour,
    description="",
    owner="anonymous",
    region="",
    province="",
):
    """
    List a rig on the marketplace.
    ``price_per_hour`` is stored as the host's ask, which nothing bills: a launch
    is billed the published rate for its GPU model. Xcelsior takes its cut on every job.
    """
    from host_metadata import normalize_region

    listings = load_marketplace()
    normalized_region = normalize_region(region, province=province)

    # Update if exists
    for i, l in enumerate(listings):
        if l["host_id"] == host_id:
            listings[i].update(
                {
                    "gpu_model": gpu_model,
                    "vram_gb": vram_gb,
                    "price_per_hour": price_per_hour,
                    "description": description,
                    "owner": owner,
                    "region": normalized_region,
                    "province": province.upper() if province else "",
                    "updated_at": time.time(),
                    "active": True,
                }
            )
            # A listing from before the window was stored opens it from its own date.
            _open_intro_window(host_id, float(listings[i].get("listed_at") or time.time()))
            _sync_marketplace_listing(listings[i])
            save_marketplace(listings)
            log.info(
                "MARKETPLACE UPDATED listing=%s | %s | $%s/hr", host_id, gpu_model, price_per_hour
            )
            return listings[i]

    now = time.time()
    _open_intro_window(host_id, now)
    platform_cut = _platform_cut_for_host(host_id)
    listing = {
        "host_id": host_id,
        "gpu_model": gpu_model,
        "vram_gb": vram_gb,
        "price_per_hour": price_per_hour,
        "description": description,
        "owner": owner,
        "region": normalized_region,
        "province": province.upper() if province else "",
        "platform_cut": platform_cut,
        "platform_cut_source": "reputation",
        "listed_at": now,
        "updated_at": now,
        "active": True,
        "total_jobs": 0,
        "total_earned": 0.0,
        "total_platform_fees": 0.0,
    }

    listings.append(listing)
    save_marketplace(listings)
    log.info(
        "MARKETPLACE LISTED %s | %s | %sGB | $%s/hr | owner=%s",
        host_id,
        gpu_model,
        vram_gb,
        price_per_hour,
        owner,
    )
    return listing


def unlist_rig(host_id):
    """Remove a rig from the marketplace."""
    listings = load_marketplace()
    for l in listings:
        if l["host_id"] == host_id:
            l["active"] = False
            save_marketplace(listings)
            log.info("MARKETPLACE UNLISTED %s", host_id)
            return True
    return False


def get_marketplace(active_only=True):
    """Get all marketplace listings."""
    listings = _sync_marketplace_listings(load_marketplace(), persist=True)
    changed = False
    try:
        from host_metadata import normalize_region

        hosts_by_id = {h.get("host_id"): h for h in list_hosts(active_only=False)}
        for listing in listings:
            host = hosts_by_id.get(listing.get("host_id")) or {}
            province = str(listing.get("province") or host.get("province") or "").upper()
            region = normalize_region(
                str(listing.get("region") or ""),
                country=str(host.get("country") or ""),
                province=province,
            )
            if listing.get("region") != region:
                listing["region"] = region
                changed = True
            if province and listing.get("province") != province:
                listing["province"] = province
                changed = True
        if changed:
            save_marketplace(listings)
    except Exception as exc:
        log.debug("Marketplace listing region sync skipped: %s", exc)
    if active_only:
        return [l for l in listings if l.get("active", True)]
    return listings


def marketplace_bill(job_id):
    """
    Bill a marketplace job. Host gets paid, Xcelsior takes its cut.
    Returns (host_payout, platform_fee, total_cost) or None.
    """
    jobs = load_jobs()
    job = None
    for j in jobs:
        if j["job_id"] == job_id:
            job = j
            break

    if not job or not job.get("host_id"):
        return None

    if not job.get("started_at") or not job.get("completed_at"):
        return None

    # Find marketplace listing for this host
    listings = _sync_marketplace_listings(load_marketplace(), persist=True)
    listing = None
    for l in listings:
        if l["host_id"] == job["host_id"]:
            listing = l
            break

    if not listing:
        return None

    duration_sec = job["completed_at"] - job["started_at"]
    duration_hr = duration_sec / 3600

    rate_per_hour = None
    allocation_type = "on_demand"
    try:
        from marketplace import get_marketplace_engine

        me = get_marketplace_engine()
        with me._conn() as conn:
            alloc = conn.execute(
                """SELECT price_cents_per_hour, allocation_type
                   FROM gpu_allocations WHERE job_id = %s
                   ORDER BY created_at DESC LIMIT 1""",
                (job_id,),
            ).fetchone()
        if alloc:
            rate_per_hour = float(alloc["price_cents_per_hour"]) / 100.0
            allocation_type = alloc.get("allocation_type") or "on_demand"
    except Exception:
        pass

    if rate_per_hour is None:
        from billing import resolve_compute_rate_cad

        hosts = load_hosts(active_only=False)
        host_data = next((h for h in hosts if h["host_id"] == job["host_id"]), {})
        rate_per_hour, allocation_type = resolve_compute_rate_cad(job, host_data)
        if allocation_type != "spot":
            rate_per_hour = listing["price_per_hour"]

    total_cost = round(duration_hr * rate_per_hour, 6)

    base_cut = base_platform_cut()
    platform_cut = _listed_platform_cut(listing.get("platform_cut"), base_cut)
    from money import micros_to_cad

    fee_micros, host_micros = _fee_split_micros(total_cost, platform_cut)
    platform_fee = micros_to_cad(fee_micros)
    host_payout = micros_to_cad(host_micros)

    # Update listing stats
    listing["total_jobs"] = listing.get("total_jobs", 0) + 1
    listing["total_earned"] = round(listing.get("total_earned", 0) + host_payout, 6)
    listing["total_platform_fees"] = round(listing.get("total_platform_fees", 0) + platform_fee, 6)
    save_marketplace(listings)

    log.info(
        "MARKETPLACE BILLED job=%s | total=$%s | host_payout=$%s | platform_fee=$%s",
        job_id,
        total_cost,
        host_payout,
        platform_fee,
    )

    return {
        "job_id": job_id,
        "host_id": job["host_id"],
        "total_cost": total_cost,
        "platform_fee": platform_fee,
        "host_payout": host_payout,
        "platform_cut_pct": platform_cut,
        "duration_sec": round(duration_sec, 2),
        "tier": job.get("tier") or "standard",
    }


def marketplace_stats():
    """Aggregate marketplace stats."""
    listings = _sync_marketplace_listings(load_marketplace(), persist=True)
    active = [l for l in listings if l.get("active", True)]
    total_earned = sum(l.get("total_earned", 0) for l in listings)
    total_jobs = sum(l.get("total_jobs", 0) for l in listings)
    base_cut = base_platform_cut()
    platform_revenue = 0.0
    for l in listings:
        if "total_platform_fees" in l:
            platform_revenue += float(l.get("total_platform_fees", 0) or 0)
            continue
        payout = float(l.get("total_earned", 0) or 0)
        cut = _listed_platform_cut(l.get("platform_cut"), base_cut)
        platform_revenue += _infer_platform_fees_from_payout(payout, cut)
    platform_revenue = round(platform_revenue, 6)

    return {
        "total_listings": len(listings),
        "active_listings": len(active),
        "total_jobs_completed": total_jobs,
        "total_host_payouts": round(total_earned, 6),
        "platform_revenue": platform_revenue,
        "default_platform_cut_pct": base_cut,
    }


def register_host_located(
    host_id,
    ip,
    gpu_model,
    total_vram_gb,
    free_vram_gb,
    cost_per_hour=0.20,
    country="",
    province="",
    *,
    owner_user_id: str | None = None,
):
    """Register a host, recording where it is.

    Location is metadata: it appears on the invoice line and lets a caller
    filter for latency. It is not a placement constraint and carries no
    default — a host in Frankfurt is as valid as one in Toronto.
    """
    entry = register_host(
        host_id,
        ip,
        gpu_model,
        total_vram_gb,
        free_vram_gb,
        cost_per_hour,
        country=country,
        province=province,
        owner_user_id=owner_user_id,
    )
    # Ensure country is set even if register_host didn't receive it
    if not entry.get("country"):
        _set_host_fields(host_id, country=country.upper())
        entry["country"] = country.upper()
    if province and not entry.get("province"):
        _set_host_fields(host_id, province=province.upper())
        entry["province"] = province.upper()

    log.info(
        "HOST REGISTERED (country=%s, province=%s) %s | %s",
        entry.get("country", ""),
        entry.get("province", ""),
        host_id,
        ip,
    )
    return entry


def list_hosts_filtered(active_only=True):
    """List hosts. Kept as a thin alias; geography is not a filter."""
    return list_hosts(active_only=active_only)


# ── Phase 19: Auto-Scaling ───────────────────────────────────────────

AUTOSCALE_ENABLED = os.environ.get("XCELSIOR_AUTOSCALE", "").lower() in ("1", "true", "yes")
AUTOSCALE_MAX_HOSTS = int(os.environ.get("XCELSIOR_AUTOSCALE_MAX", "20"))
AUTOSCALE_PROVIDER = os.environ.get("XCELSIOR_AUTOSCALE_PROVIDER", "")  # e.g. "ssh", "api"
AUTOSCALE_POOL_FILE = os.environ.get(
    "XCELSIOR_AUTOSCALE_FILE", os.path.join(os.path.dirname(__file__), "autoscale_pool.json")
)


def load_autoscale_pool():
    """Load the pool of available-on-demand hosts."""
    return _load_state_list(AUTOSCALE_POOL_FILE)


def save_autoscale_pool(pool):
    """Write the autoscale pool."""
    _save_state_list(AUTOSCALE_POOL_FILE, pool)


def add_to_pool(
    host_id, ip, gpu_model, vram_gb, cost_per_hour=0.20, country="CA", *, owner_user_id: str
):
    """Add a host to the autoscale pool (available but not yet active).

    ``owner_user_id`` is the account the host is registered for when it is
    provisioned: a host is registered by the account that owns it.
    """
    pool = load_autoscale_pool()

    for p in pool:
        if p["host_id"] == host_id:
            p.update(
                {
                    "ip": ip,
                    "gpu_model": gpu_model,
                    "vram_gb": vram_gb,
                    "cost_per_hour": cost_per_hour,
                    "country": country,
                    "owner_user_id": owner_user_id,
                }
            )
            save_autoscale_pool(pool)
            return p

    entry = {
        "host_id": host_id,
        "ip": ip,
        "gpu_model": gpu_model,
        "vram_gb": vram_gb,
        "cost_per_hour": cost_per_hour,
        "country": country,
        "owner_user_id": owner_user_id,
        "provisioned": False,
    }
    pool.append(entry)
    save_autoscale_pool(pool)
    log.info("AUTOSCALE POOL ADD %s | %s | %sGB", host_id, gpu_model, vram_gb)
    return entry


def remove_from_pool(host_id):
    """Remove a host from the autoscale pool."""
    pool = load_autoscale_pool()
    pool = [p for p in pool if p["host_id"] != host_id]
    save_autoscale_pool(pool)
    log.info("AUTOSCALE POOL REMOVE %s", host_id)


def provision_host(pool_entry):
    """
    Provision a host from the pool — make it active.
    SSH provider: connects to the host and starts the worker agent container.
    """
    entry = register_host(
        pool_entry["host_id"],
        pool_entry["ip"],
        pool_entry["gpu_model"],
        pool_entry["vram_gb"],
        pool_entry["vram_gb"],  # starts fully free
        pool_entry.get("cost_per_hour", 0.20),
        owner_user_id=pool_entry.get("owner_user_id"),
    )

    _set_host_fields(
        pool_entry["host_id"],
        country=pool_entry.get("country", "CA"),
        autoscaled=True,
    )

    # Mark as provisioned in pool
    pool = load_autoscale_pool()
    for p in pool:
        if p["host_id"] == pool_entry["host_id"]:
            p["provisioned"] = True
            break
    save_autoscale_pool(pool)

    # SSH into host and start the worker agent container
    if AUTOSCALE_PROVIDER == "ssh":
        ip = pool_entry["ip"]
        host_id = pool_entry["host_id"]
        base_url = os.environ.get("XCELSIOR_BASE_URL", "https://xcelsior.ca")
        registry = os.environ.get("XCELSIOR_REGISTRY", "")
        image = f"{registry}/xcelsior-worker:latest" if registry else "xcelsior-worker:latest"
        cost = float(pool_entry.get("cost_per_hour", 0.20))
        docker_cmd = (
            f"docker pull {shlex.quote(image)} 2>/dev/null; "
            f"docker rm -f xcelsior-worker 2>/dev/null; "
            f"docker run -d --restart unless-stopped --name xcelsior-worker "
            f"--gpus all "
            f"-e XCELSIOR_HOST_ID={shlex.quote(host_id)} "
            f"-e XCELSIOR_SCHEDULER_URL={shlex.quote(base_url)} "
            f"-e XCELSIOR_API_TOKEN={shlex.quote(API_TOKEN)} "
            f"-e XCELSIOR_COST_PER_HOUR={cost:.4f} "
            f"-v /var/run/docker.sock:/var/run/docker.sock "
            f"{shlex.quote(image)}"
        )
        rc, stdout, stderr = ssh_exec(ip, docker_cmd)
        if rc != 0:
            log.error(
                "AUTOSCALE SSH PROVISION FAILED host=%s ip=%s rc=%d stderr=%s",
                host_id,
                ip,
                rc,
                stderr,
            )
        else:
            log.info("AUTOSCALE SSH PROVISION OK host=%s container=%s", host_id, stdout[:12])

            # Wait for the worker to register via heartbeat (up to 90s)
            for _ in range(18):
                time.sleep(5)
                hosts = load_hosts(active_only=True)
                for h in hosts:
                    if h["host_id"] == host_id and h.get("last_heartbeat", 0) > time.time() - 30:
                        log.info("AUTOSCALE WORKER READY host=%s", host_id)
                        break
                else:
                    continue
                break
            else:
                log.warning("AUTOSCALE WORKER TIMEOUT host=%s — no heartbeat after 90s", host_id)

    log.info(
        "AUTOSCALE PROVISIONED %s | %s | %sGB",
        pool_entry["host_id"],
        pool_entry["gpu_model"],
        pool_entry["vram_gb"],
    )
    return entry


def deprovision_host(host_id):
    """
    Deprovision: stop worker container, remove from active hosts,
    mark pool entry as unprovisioned.
    """
    # SSH into host and stop the worker container before removing
    if AUTOSCALE_PROVIDER == "ssh":
        pool = load_autoscale_pool()
        ip = None
        for p in pool:
            if p["host_id"] == host_id:
                ip = p.get("ip")
                break
        if ip:
            rc, _, stderr = ssh_exec(ip, "docker stop xcl-worker && docker rm xcl-worker")
            if rc != 0:
                log.warning("AUTOSCALE SSH DEPROVISION warn host=%s: %s", host_id, stderr)
            else:
                log.info("AUTOSCALE SSH DEPROVISION OK host=%s", host_id)

    remove_host(host_id)

    pool = load_autoscale_pool()
    for p in pool:
        if p["host_id"] == host_id:
            p["provisioned"] = False
            break
    save_autoscale_pool(pool)

    log.info("AUTOSCALE DEPROVISIONED %s", host_id)


def autoscale_up():
    """
    Scale up: check queued jobs, provision hosts from pool to match demand.
    Returns list of newly provisioned hosts.
    """
    jobs = load_jobs()
    queued = [j for j in jobs if j["status"] == "queued"]

    if not queued:
        return []

    active_hosts = list_hosts(active_only=True)
    active_count = len(active_hosts)

    pool = load_autoscale_pool()
    available = [p for p in pool if not p.get("provisioned", False)]
    for p in [p for p in available if not p.get("owner_user_id")]:
        # Added before pool entries named an owner: it cannot be registered
        # until it is added again with one.
        log.warning("AUTOSCALE pool entry %s has no owner; re-add it with one", p["host_id"])
    available = [p for p in available if p.get("owner_user_id")]

    if not available:
        log.info("AUTOSCALE UP — no hosts available in pool")
        return []

    # How many more hosts do we need?
    needed = len(queued)
    can_add = min(needed, len(available), AUTOSCALE_MAX_HOSTS - active_count)

    if can_add <= 0:
        return []

    # Sort by VRAM descending — provision biggest first
    available.sort(key=lambda p: -p.get("vram_gb", 0))

    provisioned = []
    for i in range(can_add):
        entry = provision_host(available[i])
        provisioned.append(entry)

    log.info(
        "AUTOSCALE UP — provisioned %d hosts for %d queued jobs", len(provisioned), len(queued)
    )
    return provisioned


def autoscale_down():
    """
    Scale down: deprovision idle autoscaled hosts with no running jobs.
    Returns list of deprovisioned host IDs.
    """
    hosts = load_hosts(active_only=True)
    jobs = load_jobs()
    busy_host_ids = {j["host_id"] for j in jobs if j["status"] == "running" and j.get("host_id")}

    deprovisioned = []
    for h in hosts:
        if h.get("autoscaled") and h["host_id"] not in busy_host_ids:
            deprovision_host(h["host_id"])
            deprovisioned.append(h["host_id"])

    if deprovisioned:
        log.info("AUTOSCALE DOWN — deprovisioned %d idle hosts", len(deprovisioned))
    return deprovisioned


def autoscale_cycle():
    """
    Full autoscale cycle:
    1. Scale up if jobs are queued
    2. Leave placement to the dedicated scheduler
    3. Scale down idle autoscaled hosts
    Returns (provisioned, assigned, deprovisioned).
    """
    provisioned = autoscale_up()

    # Provisioning never claims jobs with an API/provider database role.
    # The dedicated scheduler observes the new capacity on its next tick.
    deprovisioned = autoscale_down()
    return provisioned, [], deprovisioned


def start_autoscale_monitor(interval=15, callback=None):
    """Run autoscale checks in a background thread."""

    def loop():
        while True:
            if AUTOSCALE_ENABLED:
                provisioned, assigned, deprovisioned = autoscale_cycle()
                if callback and (provisioned or assigned or deprovisioned):
                    callback(provisioned, assigned, deprovisioned)
            time.sleep(interval)

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return t


# ── Run it ────────────────────────────────────────────────────────────


def storage_healthcheck():
    """Basic readiness check for PostgreSQL persistence."""
    try:
        with _db_connection() as conn:
            conn.execute("SELECT 1")
        return {"ok": True, "backend": "postgresql"}
    except Exception as exc:
        log.error("STORAGE HEALTHCHECK FAILED err=%s", exc)
        return {"ok": False, "backend": "postgresql", "error": str(exc)}


def get_metrics_snapshot():
    """Return scheduler metrics for observability endpoints."""
    jobs = load_jobs()
    hosts = load_hosts(active_only=False)
    queued = [j for j in jobs if j.get("status") == "queued"]
    running = [j for j in jobs if j.get("status") == "running"]
    failed = [j for j in jobs if j.get("status") == "failed"]
    snapshot: dict[str, Any] = {
        "queue_depth": len(queued),
        "active_hosts": len([h for h in hosts if h.get("status") == "active"]),
        "failed_jobs": len(failed),
        "running_jobs": len(running),
    }

    try:
        from db import NotificationStore

        snapshot["notifications"] = {
            "retained_total": NotificationStore.total_count(),
        }
    except Exception as exc:
        log.debug("Notification metrics unavailable: %s", exc)

    try:
        from web_push import get_web_push_observability_snapshot

        snapshot["web_push"] = get_web_push_observability_snapshot()
    except Exception as exc:
        log.debug("Web push metrics unavailable: %s", exc)

    try:
        from volumes import get_volume_metrics

        snapshot["volumes"] = get_volume_metrics()
    except Exception as exc:
        log.debug("Volume metrics unavailable: %s", exc)

    try:
        from spot_metrics import get_spot_metrics_snapshot

        snapshot["spot"] = get_spot_metrics_snapshot(jobs)
    except Exception as exc:
        log.debug("Spot metrics unavailable: %s", exc)

    return snapshot


# ── Spot Pricing & Preemption ─────────────────────────────────────────
# Supply/demand multiplier curve per REPORT_EXCELSIOR_TECHNICAL_2.md §3.3
# SpotPrice = BasePrice * e^(k * (D/S - threshold))

SPOT_SENSITIVITY = float(os.environ.get("XCELSIOR_SPOT_SENSITIVITY", "0.5"))
SPOT_THRESHOLD = float(os.environ.get("XCELSIOR_SPOT_THRESHOLD", "0.8"))
SPOT_UPDATE_INTERVAL = int(os.environ.get("XCELSIOR_SPOT_UPDATE_INTERVAL", "600"))  # 10 min


def load_spot_prices():
    """Load recent spot price history (in-memory / DB-backed via spot_pricing)."""
    from spot_pricing import get_in_memory_history

    return get_in_memory_history()


def save_spot_prices(_prices):
    """No-op — spot history is persisted by spot_pricing.record_spot_history."""


def compute_spot_price(base_price, demand, supply, k=None, threshold=None):
    """Compute spot price using unified supply/demand surge curve (CAD/hr)."""
    del k, threshold
    from spot_pricing import apply_surge

    return apply_surge(float(base_price), int(demand), int(supply))


def update_spot_prices():
    """Recalculate spot prices via unified spot_pricing service."""
    from spot_pricing import update_all_spot_prices

    spot_prices = update_all_spot_prices()
    # Durable SSE after history persistence (update_all_spot_prices records
    # spot_price_history). Process-local emit only when outbox is not durable.
    outbox_enqueued = False
    if _active_backend() == "postgres" and spot_prices:
        try:
            from control_plane.outbox_runtime import try_append_lifecycle_outbox

            # Bounded price map for NOTIFY — same shape clients already consume.
            # Cap to model→rate pairs (floats); drop oversized maps to summary.
            prices_payload = dict(spot_prices)
            raw = json.dumps(prices_payload)
            if len(raw) > 7000:
                prices_payload = {
                    "_truncated": True,
                    "models": sorted(spot_prices.keys())[:32],
                    "count": len(spot_prices),
                }
            with _atomic_mutation() as conn:
                outbox_enqueued = try_append_lifecycle_outbox(
                    _pg_conn(conn),
                    aggregate_type="pricing",
                    aggregate_id="spot",
                    event_type="pricing.v1.spot_prices_updated",
                    payload={"prices": prices_payload},
                    # One durable fan-out per minute epoch (refresh interval
                    # is typically longer); within-minute repeats collapse.
                    idempotency_key=f"spot_prices:{int(time.time() // 60)}",
                )
        except Exception as exc:
            log.warning("spot_prices outbox append failed: %s", exc)
            outbox_enqueued = False
    if not outbox_enqueued:
        emit_event("spot_prices", spot_prices)
    log.info(
        "spot.price_updated prices=%s models=%d",
        json.dumps(spot_prices),
        len(spot_prices),
    )
    try:
        from spot_metrics import refresh_spot_gauges

        refresh_spot_gauges()
    except Exception as exc:
        log.debug("Spot gauge refresh after price update skipped: %s", exc)
    return spot_prices


def get_current_spot_prices():
    """Get the latest spot prices per GPU model (CAD/hr)."""
    from spot_pricing import get_current_spot_prices as _current

    return _current()


def identify_preemptible_jobs(spot_prices=None):
    """Return preemptible jobs that block queued on-demand workloads (capacity model)."""
    del spot_prices
    jobs = list_jobs()
    hosts = list_hosts()
    queued = [j for j in jobs if j.get("status") == "queued"]
    queued.sort(key=lambda j: (-int(j.get("priority", 0) or 0), j.get("submitted_at", 0)))

    victims: list[tuple[dict, str]] = []
    seen: set[str] = set()
    for job in queued:
        if not _job_may_trigger_preemption(job):
            continue
        candidates = _allocate_candidates(job, hosts, jobs)
        blocked = [h for h in candidates if not host_accepts_job(h, job, jobs)]
        needed = max(1, int(job.get("num_gpus", 1) or 1))
        for host in blocked:
            found = identify_preemption_candidates(host["host_id"], needed, jobs)
            if not found:
                continue
            for victim in found:
                jid = victim["job_id"]
                if jid not in seen:
                    seen.add(jid)
                    victims.append((victim, f"capacity for queued {job['job_id']}"))
            break
    return victims


def start_spot_price_monitor(interval=None, callback=None):
    """Refresh spot prices; workload eviction belongs to the durable controller."""
    interval = interval or SPOT_UPDATE_INTERVAL

    def loop():
        while True:
            try:
                prices = update_spot_prices()
                if callback and prices:
                    callback(prices, [])
            except Exception as e:
                log.error("Spot price monitor error: %s", e)
            time.sleep(interval)

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return t


# ── Compute Score (XCU) ──────────────────────────────────────────────
# Xcelsior Compute Unit: normalize GPU performance across consumer cards.
# RTX 3090 and 4090 both have 24GB VRAM but 4090 has ~2x TFLOPS.

_SCHEDULER_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = (
    os.path.dirname(_SCHEDULER_DIR)
    if os.path.basename(_SCHEDULER_DIR) == "workers"
    else _SCHEDULER_DIR
)
COMPUTE_SCORES_FILE = os.environ.get(
    "XCELSIOR_COMPUTE_SCORES_FILE", os.path.join(_REPO_ROOT, "archive", "compute_scores.json")
)

# Reference TFLOPS for common GPUs (FP16 tensor core)
GPU_REFERENCE_TFLOPS = {
    "RTX 2060": 13.0,
    "RTX 2070": 14.9,
    "RTX 2080": 20.3,
    "RTX 2080 Ti": 26.9,
    "RTX 3060": 12.7,
    "RTX 3060 Ti": 16.2,
    "RTX 3070": 20.3,
    "RTX 3070 Ti": 21.7,
    "RTX 3080": 29.8,
    "RTX 3080 Ti": 34.1,
    "RTX 3090": 35.6,
    "RTX 3090 Ti": 40.0,
    "RTX 4060": 15.1,
    "RTX 4060 Ti": 22.1,
    "RTX 4070": 29.1,
    "RTX 4070 Ti": 40.1,
    "RTX 4080": 48.7,
    "RTX 4090": 82.6,
    "A100": 312.0,
    "A10G": 31.2,
    "H100": 989.5,
    "L4": 30.3,
    "T4": 8.1,
}


def load_compute_scores():
    """Load compute score records."""
    return _load_state_list(COMPUTE_SCORES_FILE)


def save_compute_scores(scores):
    """Write compute score records."""
    _save_state_list(COMPUTE_SCORES_FILE, scores)


def estimate_compute_score(gpu_model, benchmark_result=None):
    """Estimate compute score (XCU) for a GPU.

    If benchmark_result is provided, use actual measurement.
    Otherwise, use reference TFLOPS table.

    XCU = TFLOPS / 10 (normalized so RTX 4090 ≈ 8.3 XCU)
    """
    if benchmark_result and "tflops" in benchmark_result:
        return round(benchmark_result["tflops"] / 10.0, 2)

    tflops = reference_tflops(gpu_model)
    if tflops is not None:
        return round(tflops / 10.0, 2)

    # Unknown GPU — conservative estimate
    return 1.0


def reference_tflops(gpu_model) -> float | None:
    """The reference figure for a GPU model, or None when the table has none.

    A table name matches only as whole words, and the longest match wins.
    Matching any substring in table order read an RTX 3060 Ti as an RTX 3060
    and an L40S as an L4.
    """
    import re

    text = str(gpu_model or "").lower()
    best: tuple[int, float] | None = None
    for ref_name, tflops in GPU_REFERENCE_TFLOPS.items():
        pattern = r"(?<![a-z0-9])" + re.escape(ref_name.lower()) + r"(?![a-z0-9])"
        if re.search(pattern, text) and (best is None or len(ref_name) > best[0]):
            best = (len(ref_name), float(tflops))
    return best[1] if best else None


def _upsert_compute_score(scores: list, entry: dict) -> list:
    for i, s in enumerate(scores):
        if s["host_id"] == entry["host_id"]:
            scores[i] = entry
            return scores
    scores.append(entry)
    return scores


def register_compute_score(host_id, gpu_model, score, benchmark_details=None):
    """Register a compute score for a host.

    The score list is one JSON value. Two hosts saved at the same time used
    to each write the list they had read, so one host's score disappeared.
    The row is locked for the read-modify-write.
    """
    entry = {
        "host_id": host_id,
        "gpu_model": gpu_model,
        "score": score,
        "details": benchmark_details,
        "run_at": time.time(),
    }
    namespace = _namespace_key(COMPUTE_SCORES_FILE)
    backend = _active_backend()
    if backend == "postgres":
        from psycopg.types.json import Jsonb

        with _atomic_mutation() as conn:
            conn.execute(
                """INSERT INTO state(namespace, payload) VALUES (%s, %s)
                   ON CONFLICT(namespace) DO NOTHING""",
                (namespace, Jsonb([])),
            )
            row = conn.execute(
                "SELECT payload FROM state WHERE namespace = %s FOR UPDATE",
                (namespace,),
            ).fetchone()
            payload = row["payload"] if isinstance(row, dict) else row[0]
            scores = _coerce_list(DatabaseOps.decode_payload(payload))
            scores = _upsert_compute_score(scores, entry)
            DatabaseOps.upsert_state(conn, namespace, scores, backend=backend)
    else:
        scores = _upsert_compute_score(load_compute_scores(), entry)
        save_compute_scores(scores)
    _set_host_fields(host_id, compute_score=score)

    log.info("COMPUTE SCORE host=%s gpu=%s score=%.2f XCU", host_id, gpu_model, score)
    return entry


def get_compute_score(host_id):
    """Get the compute score for a host."""
    scores = load_compute_scores()
    for s in scores:
        if s["host_id"] == host_id:
            return s["score"]
    return None


# ── Enhanced Allocation (Compute-Aware) ───────────────────────────────


def allocate_compute_aware(job, hosts):
    """Compute-aware allocation — delegates to allocate() which already
    includes XCU/dollar efficiency scoring alongside admission gating,
    GPU count, isolation tier, and VRAM checks."""
    return allocate(job, hosts)


# ── Host allocation ───────────────────────────────────────────────────


def allocate_best_host(job, hosts):
    """Pick the best host for a job on merit alone.

    1. Prefer verified hosts
    2. Require the VRAM to fit
    3. Rank by compute efficiency (XCU per $/hr), weighted by reputation

    Geography is not a factor. Xcelsior is a global marketplace: capacity is
    selected on price, availability, hardware, and host reputation.
    """
    if not hosts:
        return None

    # 1. Verification filter — prefer verified hosts, but fall back to all.
    #
    # **This is the silent fallback Gate P5 names as "the failure mode that
    # would quietly destroy trust", and it is already shipped.** It is left in
    # place here deliberately rather than changed in passing: this is the
    # unconstrained placement path, every job goes through it, and removing the
    # cold-start fallback would change where every job lands. That is a P5 C2
    # decision — `docs/placement-preference-plan.md` §5.4 — not a drive-by edit.
    #
    # What C2 must reconcile: a `require_verified` preference cannot be honoured
    # by a scheduler whose behaviour is to fall back when the constraint cannot
    # be met. Either the preference decides authoritatively for constrained
    # requests, or this fallback is skipped for them. A correct preference
    # module wired into this block would still fail the gate end to end.
    try:
        ve = get_verification_engine()
        verified_ids = set(ve.get_verified_hosts())
        verified_hosts = [h for h in hosts if h["host_id"] in verified_ids]
        if verified_hosts:
            hosts = verified_hosts
        # If no verified hosts, fall back to all (for cold-start)
    except Exception as exc:
        # Was a bare `except: pass`, which made "the verification store is
        # unreachable" indistinguishable from "every host is verified" — the
        # placement proceeded across all hosts either way and said nothing. A
        # constrained request must not be told it got a verified host after
        # this branch; that would be a false statement in the audit trail C1
        # is built to hold.
        log.warning("verification filter unavailable, placing across all hosts: %s", exc)

    # 2. VRAM filter (with driver-overhead tolerance)
    _needed = job.get("vram_needed_gb", 0) or 0
    candidates = [h for h in hosts if _vram_fits(h, _needed)]
    if not candidates:
        return None
    candidates = _priced_at_listed_rate(candidates)

    # 3. Sort by compute efficiency * reputation boost.
    #
    # The ranker lives in `control_plane.scheduler.ranking` and neither path
    # owns it. It used to be a closure here, and `preference.choose_host` picked
    # the cheapest survivor instead — two selection policies, not two
    # implementations of one. A constrained request would have been placed by a
    # different rule than an unconstrained one, silently: jobs landing elsewhere
    # with nothing erroring.
    from control_plane.scheduler.ranking import host_efficiency_score

    best = max(candidates, key=host_efficiency_score)
    log.info(
        "ALLOCATE job=%s -> host=%s (%s, %sGB free)",
        job.get("name", "?"),
        best["host_id"],
        best.get("gpu_model"),
        best.get("free_vram_gb"),
    )
    return _as_given(best, hosts)


if __name__ == "__main__":
    # Clean slate
    for f in (HOSTS_FILE, JOBS_FILE):
        if os.path.exists(f):
            os.remove(f)

    # Phase 2: Register hosts
    register_host("rig-01", "127.0.0.1", "RTX 4090", 24, 24)
    register_host("rig-02", "192.0.2.1", "RTX 3090", 24, 16)
    register_host("rig-03", "127.0.0.1", "A100", 80, 80, cost_per_hour=0.50)

    print("=== REGISTERED HOSTS ===")
    for h in list_hosts(active_only=False):
        print(
            f"  {h['host_id']} | {h['ip']} | {h['gpu_model']} | {h['free_vram_gb']}GB free | ${h['cost_per_hour']}/hr"
        )

    # Phase 4: Health check
    print("\n=== HEALTH CHECK ===")
    results = check_hosts()
    for host_id, status in results.items():
        print(f"  {host_id}: {status}")

    # Phase 3: Submit + allocate
    job = submit_job("test-job", vram_needed_gb=8, priority=1)
    assigned = process_queue()

    print("\n=== ASSIGNED ===")
    for j, h in assigned:
        print(f"  {j['name']} -> {h['host_id']}")

    # Phase 5 & 6: Run a real local container, watch it, kill it
    print("\n=== PHASE 5 & 6: LOCAL DOCKER TEST ===")
    test_job = submit_job("alpine-test", vram_needed_gb=0, priority=0)
    update_job_status(test_job["job_id"], "running")

    # Run alpine with a 3-second sleep — simulates a short job
    cid, cname = run_job_local(test_job, docker_image="alpine:latest")
    if cid:
        # Re-run with a command: sleep 2 then exit
        kill_job_local(cname)
        cname = f"xcl-{test_job['job_id']}-demo"
        result = subprocess.run(
            ["docker", "run", "-d", "--name", cname, "alpine:latest", "sleep", "2"],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            print(f"  Container started: {cname}")
            # Poll until done
            while True:
                inspect = subprocess.run(
                    ["docker", "inspect", "-f", "{{.State.Status}}", cname],
                    capture_output=True,
                    text=True,
                )
                status = inspect.stdout.strip()
                print(f"  Status: {status}")
                if status == "exited":
                    break
                time.sleep(1)

            # Clean up
            subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
            update_job_status(test_job["job_id"], "completed")
            print(f"  Job {test_job['job_id']} COMPLETED. Container removed.")
        else:
            print(f"  Docker run failed: {result.stderr.strip()}")
    else:
        print("  Docker not available — skipping live test.")
        print("  (Phase 5 & 6 functions are written and ready for real hosts.)")

    print("\n=== FINAL JOB STATUS ===")
    for j in list_jobs():
        host = j["host_id"] or "—"
        print(f"  [{j['status']:>9}] {j['job_id']} | {j['name']} | host: {host}")

    # Cleanup
    for f in (HOSTS_FILE, JOBS_FILE, LOG_FILE):
        if os.path.exists(f):
            os.remove(f)


# ── Crypto Confirmation Watcher ───────────────────────────────────────


def _process_crypto_confirmations():
    """Check pending BTC deposits and credit wallets on confirmation."""
    try:
        import bitcoin as btc
    except ImportError:
        return []
    if not btc.BTC_ENABLED:
        return []

    from billing import BillingEngine

    credited = []
    pending = btc.get_pending_deposits()
    if not pending:
        return credited

    be = BillingEngine()

    for dep in pending:
        try:
            updated = btc.check_and_update_deposit(dep)
            if updated["status"] == "confirmed":
                # Credit the CAD wallet. The key makes the credit once per
                # deposit: two watchers reading the same pending row, or a
                # retry after mark_credited failed, would otherwise each post
                # the full amount for one payment.
                be.deposit(
                    updated["customer_id"],
                    updated["amount_cad"],
                    f"Bitcoin deposit {updated['deposit_id']} ({updated['amount_btc']:.8f} BTC)",
                    idempotency_key=f"btc-deposit:{updated['deposit_id']}",
                )
                btc.mark_credited(updated["deposit_id"])
                credited.append(updated)
                log.info(
                    "BTC wallet credited: %s +$%.2f CAD (%s)",
                    updated["customer_id"],
                    updated["amount_cad"],
                    updated["deposit_id"],
                )
        except Exception as e:
            log.error("Crypto watcher error for %s: %s", dep["deposit_id"], e)

    return credited


def start_crypto_watcher(interval: int = 60, callback=None):
    """Run BTC confirmation checks in a background thread."""

    def loop():
        while True:
            try:
                credited = _process_crypto_confirmations()
                if callback and credited:
                    callback(credited)
            except Exception as e:
                log.error("Crypto watcher error: %s", e)
            time.sleep(interval)

    t = threading.Thread(target=loop, daemon=True, name="crypto-watcher")
    t.start()
    log.info("Crypto confirmation watcher started (interval=%ds)", interval)
    return t


# ── Stripe Webhook Inbox Processor ───────────────────────────────────
# Per Phase 1.1: background worker loop in scheduler.py to process inbox rows.
# Delegates to stripe_connect._process_single_event() for actual handling.


def process_webhook_inbox():
    """Process pending Stripe webhook events from the inbox.

    Claims events via UPDATE ... WHERE status='pending' AND next_retry_at <= now()
    with row lock (FOR UPDATE SKIP LOCKED) to prevent double processing.
    Called periodically by the background scheduler.
    """
    if _active_backend() == "sqlite":
        return {"processed": 0, "errors": 0}

    try:
        from stripe_connect import get_stripe_manager

        engine = get_stripe_manager()
    except Exception as e:
        log.debug("Stripe Connect not available: %s", e)
        return {"processed": 0, "errors": 0}

    from db import _get_pg_pool
    from psycopg.rows import dict_row

    processed = 0
    errors = 0

    try:
        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            pending = conn.execute(
                """SELECT event_id FROM stripe_event_inbox
                   WHERE status = 'pending'
                     AND (next_retry_at IS NULL OR next_retry_at <= %s)
                   ORDER BY received_at ASC
                   LIMIT 50
                   FOR UPDATE SKIP LOCKED""",
                (time.time(),),
            ).fetchall()

        for row in pending:
            try:
                result = engine._process_single_event(row["event_id"])
                if result:
                    processed += 1
                else:
                    errors += 1
            except Exception as e:
                errors += 1
                log.error("Webhook inbox processing error for %s: %s", row["event_id"], e)

    except Exception as e:
        log.debug("Webhook inbox sweep skipped: %s", e)

    if processed or errors:
        log.info("WEBHOOK INBOX: processed=%d errors=%d", processed, errors)
    return {"processed": processed, "errors": errors}
