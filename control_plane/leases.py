"""Lease & fencing engine (blueprint §8.3, §11, ADR-005).

Authority lives in the tuple ``job_id + attempt_id + host_id + lease_id +
fencing_token``. Every worker-facing operation here is a compare-and-swap
against that exact tuple — a stale worker's request simply matches zero
rows and gets a typed rejection, never a partial effect.

Rules enforced (§8.3):
- claim requires the exact offered lease before its claim deadline;
- renewal cannot change host, lower the fence, or resurrect a
  non-active lease;
- released/expired/fenced leases never return to active;
- expiry sweeps close the attempt and release its allocations exactly once;
  only work still desired running (or explicitly restarting) is requeued
  with a *higher* fence. Stop and terminal intent survive authority loss.

All functions run inside the caller's transaction
(``control_plane.db.run_transaction``).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Any, cast

from psycopg import Connection, sql
from psycopg.types.json import Jsonb

from control_plane.state import job_phase
from control_plane.sweep_isolation import SweepQuarantine

DEFAULT_EXPIRY_GRACE_SEC = 30.0

_EXPIRY_QUARANTINE = SweepQuarantine("lease_expiry")


class LeaseError(Exception):
    """Base for typed lease-protocol rejections."""

    code = "lease_error"

    def __init__(self, message: str, **details: Any):
        super().__init__(message)
        self.details = details


class LeaseClaimRejected(LeaseError):
    """Wrong binding, expired offer, or already-claimed lease."""

    code = "lease_claim_rejected"


class LeaseRenewRejected(LeaseError):
    """Renewal denied: lease not active under this exact authority."""

    code = "lease_renew_rejected"


class LeaseStartRejected(LeaseRenewRejected):
    """The current attempt may settle, but its execution intent no longer runs."""

    code = "lease_start_rejected"


class FencingViolation(LeaseError):
    """A stale attempt/fence tried to act with authority it lost."""

    code = "fencing_violation"


@dataclass(frozen=True)
class LeaseGrant:
    lease_id: str
    job_id: str
    attempt_id: str
    host_id: str
    fencing_token: int
    expires_at: Any
    renewal_ttl_sec: int
    gpu_device_uuids: tuple[str, ...]


def _get(row: Any, key: str, index: int) -> Any:
    if isinstance(row, dict):
        return cast("dict[str, Any]", row)[key]
    return row[index]


def claim_lease(
    conn: Connection,
    *,
    lease_id: str,
    job_id: str,
    attempt_id: str,
    host_id: str,
    fencing_token: int,
    worker_session_id: str,
) -> LeaseGrant:
    """Worker claims its offered lease — the §11.2 hard gate.

    The UPDATE matches only the exact offered lease with the exact
    authority tuple, before its claim deadline. Anything else — wrong
    host, wrong fence, expired offer, already active — matches zero rows
    and is rejected with a diagnosis, so the worker NACKs instead of
    starting a container it has no authority to run.
    """
    # Status reporting and expiry lock job before lease; claim follows the
    # same order while projecting the claim and its outbox intent atomically.
    conn.execute("SELECT job_id FROM jobs WHERE job_id=%s FOR UPDATE", (job_id,)).fetchone()
    row = conn.execute(
        """
        UPDATE placement_leases
           SET status = 'active',
               claimed_at = clock_timestamp(),
               last_renewed_at = clock_timestamp(),
               expires_at = clock_timestamp()
                            + make_interval(secs => renewal_ttl_sec),
               last_worker_session_id = %(session)s
         WHERE lease_id = %(lease_id)s
           AND job_id = %(job_id)s
           AND attempt_id = %(attempt_id)s
           AND host_id = %(host_id)s
           AND fencing_token = %(fence)s
           AND status = 'offered'
           AND claim_deadline >= clock_timestamp()
           AND EXISTS (
               SELECT 1 FROM jobs j JOIN job_attempts a ON a.attempt_id=j.active_attempt_id
               WHERE j.job_id=placement_leases.job_id
                 AND j.active_attempt_id=placement_leases.attempt_id
                 AND j.host_id=placement_leases.host_id
                 AND j.spec->>'execution_spec_version'='v1'
                 AND j.spec_hash=a.spec_hash AND j.generation=a.job_generation
                 AND a.fencing_token=placement_leases.fencing_token)
        RETURNING expires_at, renewal_ttl_sec
        """,
        {
            "session": worker_session_id,
            "lease_id": lease_id,
            "job_id": job_id,
            "attempt_id": attempt_id,
            "host_id": host_id,
            "fence": fencing_token,
        },
    ).fetchone()
    replayed = False
    if row is None:
        row = _replayable_claim(
            conn,
            lease_id=lease_id,
            job_id=job_id,
            attempt_id=attempt_id,
            host_id=host_id,
            fencing_token=fencing_token,
            worker_session_id=worker_session_id,
        )
        replayed = row is not None
    if row is None:
        raise LeaseClaimRejected(
            _diagnose_claim_failure(conn, lease_id, host_id, fencing_token),
            lease_id=lease_id,
            attempt_id=attempt_id,
            host_id=host_id,
            fencing_token=fencing_token,
        )
    # The successful claim grants concrete devices, never a host-wide count.
    # Check inside this transaction so missing/retired/foreign allocations roll
    # back both the lease claim and its attempt projection.
    requested = conn.execute("SELECT spec FROM jobs WHERE job_id=%s", (job_id,)).fetchone()
    spec = _get(requested, "spec", 0)
    count = spec.get("num_gpus", 1)
    devices = conn.execute(
        """SELECT a.host_id AS allocation_host, d.host_id AS device_host,
                  d.gpu_uuid, d.retired_at, a.allocation_mode
           FROM gpu_device_allocations a JOIN host_gpu_devices d USING(gpu_device_id)
           WHERE a.attempt_id=%s AND a.job_id=%s AND a.released_at IS NULL
           ORDER BY a.gpu_device_id FOR SHARE OF a,d""",
        (attempt_id, job_id),
    ).fetchall()
    uuids = tuple(_get(d, "gpu_uuid", 2) for d in devices)
    if (
        type(count) is not int
        or not 1 <= count <= 64
        or len(devices) != count
        or any(
            _get(d, "allocation_host", 0) != host_id
            or _get(d, "device_host", 1) != host_id
            or _get(d, "retired_at", 3) is not None
            or _get(d, "allocation_mode", 4) != "exclusive"
            for d in devices
        )
        or any(
            not isinstance(u, str) or not re.fullmatch(r"GPU-[A-Za-z0-9-]{1,100}", u) for u in uuids
        )
        or len(set(uuids)) != len(uuids)
    ):
        raise LeaseClaimRejected("gpu_allocation_authority_missing")
    if not replayed:
        from control_plane.attempts import report_attempt_status

        report_attempt_status(
            conn,
            job_id=job_id,
            attempt_id=attempt_id,
            host_id=host_id,
            fencing_token=fencing_token,
            status="lease_claimed",
        )
    return LeaseGrant(
        lease_id=lease_id,
        job_id=job_id,
        attempt_id=attempt_id,
        host_id=host_id,
        fencing_token=fencing_token,
        expires_at=_get(row, "expires_at", 0),
        renewal_ttl_sec=int(_get(row, "renewal_ttl_sec", 1)),
        gpu_device_uuids=uuids,
    )


def _replayable_claim(
    conn: Connection,
    *,
    lease_id: str,
    job_id: str,
    attempt_id: str,
    host_id: str,
    fencing_token: int,
    worker_session_id: str,
) -> Any:
    """The committed claim a lost response hid from its own worker session.

    A claim whose HTTP response is lost leaves the lease active with no
    container behind it; refusing the retry would hold the reserved GPUs
    until the lease expires. The same session may receive the grant again,
    but only while the attempt has done nothing since the claim — any
    progress (starting, running, terminal) means the original response
    arrived and a second grant could start a second container.
    """
    if not worker_session_id:
        return None
    return conn.execute(
        """
        SELECT l.expires_at, l.renewal_ttl_sec
          FROM placement_leases l
          JOIN jobs j ON j.job_id = l.job_id
                     AND j.active_attempt_id = l.attempt_id
                     AND j.host_id = l.host_id
          JOIN job_attempts a ON a.attempt_id = l.attempt_id
                             AND a.fencing_token = l.fencing_token
         WHERE l.lease_id = %(lease_id)s
           AND l.job_id = %(job_id)s
           AND l.attempt_id = %(attempt_id)s
           AND l.host_id = %(host_id)s
           AND l.fencing_token = %(fence)s
           AND l.status = 'active'
           AND l.expires_at > clock_timestamp()
           AND l.last_worker_session_id = %(session)s
           AND a.status = 'lease_claimed'
           AND j.spec->>'execution_spec_version' = 'v1'
           AND j.spec_hash = a.spec_hash
           AND j.generation = a.job_generation
           FOR UPDATE OF l
        """,
        {
            "session": worker_session_id,
            "lease_id": lease_id,
            "job_id": job_id,
            "attempt_id": attempt_id,
            "host_id": host_id,
            "fence": fencing_token,
        },
    ).fetchone()


def _diagnose_claim_failure(
    conn: Connection, lease_id: str, host_id: str, fencing_token: int
) -> str:
    row = conn.execute(
        "SELECT status, host_id, fencing_token, claim_deadline < clock_timestamp() "
        "AS offer_expired FROM placement_leases WHERE lease_id = %s",
        (lease_id,),
    ).fetchone()
    if row is None:
        return "lease does not exist"
    status = _get(row, "status", 0)
    if _get(row, "host_id", 1) != host_id:
        return "lease is bound to a different host"
    if int(_get(row, "fencing_token", 2)) != fencing_token:
        return "fencing token does not match current lease"
    if status == "offered" and _get(row, "offer_expired", 3):
        return "lease offer expired before claim"
    return f"lease is {status}, not claimable"


def renew_lease(
    conn: Connection,
    *,
    lease_id: str,
    attempt_id: str,
    host_id: str,
    fencing_token: int,
    worker_session_id: str,
    require_running_intent: bool = False,
) -> Any:
    """Extend an active lease under the exact same authority tuple.

    A lease whose deadline already passed is not renewable — the worker
    must treat authority as lost (§11.5); reconciliation decides what
    happens next. Returns the new expiry.
    """
    row = conn.execute(
        """
        UPDATE placement_leases
           SET last_renewed_at = clock_timestamp(),
               expires_at = clock_timestamp()
                            + make_interval(secs => renewal_ttl_sec),
               last_worker_session_id = %(session)s
         WHERE lease_id = %(lease_id)s
           AND attempt_id = %(attempt_id)s
           AND host_id = %(host_id)s
           AND fencing_token = %(fence)s
           AND status = 'active'
           AND expires_at >= clock_timestamp()
           AND (NOT %(start)s OR EXISTS (
               SELECT 1 FROM jobs j JOIN job_attempts a ON a.attempt_id=j.active_attempt_id
               WHERE j.job_id=placement_leases.job_id
                 AND a.attempt_id=placement_leases.attempt_id
                 AND j.host_id=placement_leases.host_id
                 AND a.host_id=placement_leases.host_id
                 AND a.fencing_token=placement_leases.fencing_token
                 AND a.spec_hash=j.spec_hash AND a.job_generation=j.generation
                 AND j.desired_state='running' AND j.lifecycle_intent IS NULL
                 AND a.status IN ('lease_claimed','starting')))
        RETURNING expires_at
        """,
        {
            "session": worker_session_id,
            "lease_id": lease_id,
            "attempt_id": attempt_id,
            "host_id": host_id,
            "fence": fencing_token,
            "start": require_running_intent,
        },
    ).fetchone()
    if row is None:
        if (
            require_running_intent
            and conn.execute(
                """SELECT 1 FROM jobs j JOIN job_attempts a ON a.attempt_id=j.active_attempt_id
               WHERE a.attempt_id=%s AND a.host_id=%s AND a.fencing_token=%s
                 AND (j.desired_state<>'running' OR j.lifecycle_intent IS NOT NULL)""",
                (attempt_id, host_id, fencing_token),
            ).fetchone()
        ):
            raise LeaseStartRejected("execution intent changed before container start")
        raise LeaseRenewRejected(
            "lease not active under this authority (expired, fenced, or rebound)",
            lease_id=lease_id,
            attempt_id=attempt_id,
            fencing_token=fencing_token,
        )
    expires_at = _get(row, "expires_at", 0)
    conn.execute(
        "UPDATE serverless_attempt_credentials SET expires_at=%s "
        "WHERE attempt_id=%s AND revoked_at IS NULL",
        (expires_at, attempt_id),
    )
    return expires_at


def release_lease(
    conn: Connection,
    *,
    lease_id: str,
    attempt_id: str,
    host_id: str,
    fencing_token: int,
) -> bool:
    """Voluntary release by the current authority holder; idempotent."""
    result = conn.execute(
        """
        UPDATE placement_leases
           SET status = 'released',
               released_at = clock_timestamp()
         WHERE lease_id = %s
           AND attempt_id = %s
           AND host_id = %s
           AND fencing_token = %s
           AND status IN ('offered', 'active')
        """,
        (lease_id, attempt_id, host_id, fencing_token),
    )
    return result.rowcount == 1


def require_current_fence(
    conn: Connection,
    *,
    job_id: str,
    attempt_id: str,
    host_id: str,
    fencing_token: int,
) -> None:
    """The §8.1 write gate: worker mutations must carry current authority.

    Verifies the attempt is the job's *active* attempt, on this host,
    with this exact fence, and still in an active status. Raises
    :class:`FencingViolation` otherwise — callers reject the update
    before touching state, billing, routing, or secrets.
    """
    row = conn.execute(
        """
        SELECT 1
          FROM job_attempts a
          JOIN jobs j ON j.job_id = a.job_id
         WHERE a.attempt_id = %s
           AND a.job_id = %s
           AND a.host_id = %s
           AND a.fencing_token = %s
           AND j.active_attempt_id = a.attempt_id
           AND a.status IN ('reserved', 'command_pending', 'lease_offered',
                            'lease_claimed', 'starting', 'running')
        """,
        (attempt_id, job_id, host_id, fencing_token),
    ).fetchone()
    if row is None:
        raise FencingViolation(
            "attempt/host/fence tuple is not the current authority for this job",
            job_id=job_id,
            attempt_id=attempt_id,
            host_id=host_id,
            fencing_token=fencing_token,
        )


def expire_stale_leases(
    conn: Connection,
    *,
    grace_sec: float = DEFAULT_EXPIRY_GRACE_SEC,
    limit: int = 50,
    current_job_id: str | None = None,
    lock_nowait: bool = False,
) -> list[dict[str, Any]]:
    """Lease-controller sweep (§12.4): fence dead claims, preserve job intent.

    Two cases, processed with row locks and SKIP LOCKED:

    - ``offered`` past its claim deadline → the worker never claimed;
      attempt fails with ``lease_claim_timeout``.
    - ``active`` past ``expires_at`` + grace → renewals stopped; attempt
      is marked ``lost`` (the container may still be running — §2.1
      distinguishes authority loss from physical stop; restart policy is
      the reconciler's concern, here we only revoke authority).

    In both cases, atomically: lease → expired, attempt → terminal, job
    authority cleared and desired stop/terminal state preserved, outbox event
    appended. A never-claimed offer also releases its allocations and requeues
    at once. A renewal timeout keeps the allocations until
    :func:`release_stopped_attempts` finds stop evidence. A run that had
    started ends as a host failure (job ``failed``, reason the failure code)
    and is never requeued; ``host_failures`` credits the renter and offers, or
    starts, a new rental on another machine. Work that was desired running but
    had not started yet is requeued with a durable reason, held
    (``next_schedule_at = infinity``, reason ``awaiting_stop_evidence``) until
    the stop is proven, except serverless workers: their scheduler job closes
    and endpoint reconciliation provisions a fresh worker/job identity for
    queued requests. A requeued job's retry mints a *new* attempt with a
    higher fence via the normal scheduler path.
    """
    # The general sweep isolates each lease: a row that fails (a billing
    # period still settling, a contended lock) rolls back alone and backs off
    # instead of failing first on every tick and blocking the whole sweep. A
    # targeted call (one job, or the reconciler's NOWAIT repair) still raises
    # so its caller can roll back its own savepoint.
    quarantine = None if (lock_nowait or current_job_id is not None) else _EXPIRY_QUARANTINE
    skip = quarantine.skipped() if quarantine is not None else []
    stale = conn.execute(
        """
        SELECT l.lease_id, l.job_id, l.attempt_id, l.host_id, l.fencing_token, l.status,
               j.status AS job_status, j.desired_state,
               j.lifecycle_intent,
               j.spec->>'job_type' AS job_type,
               (j.active_attempt_id=l.attempt_id AND j.host_id=l.host_id) AS current_authority
          FROM placement_leases l JOIN jobs j ON j.job_id = l.job_id
         WHERE ((l.status = 'offered' AND l.claim_deadline < clock_timestamp())
            OR (l.status = 'active'
                AND l.expires_at + make_interval(secs => %(grace)s)
                    < clock_timestamp()))
           AND (%(job)s::text IS NULL OR (
               j.job_id = %(job)s AND j.active_attempt_id = l.attempt_id
               AND j.host_id = l.host_id AND EXISTS (
                   SELECT 1 FROM job_attempts a WHERE a.attempt_id = l.attempt_id
                     AND a.job_id = j.job_id AND a.host_id = l.host_id
                     AND a.fencing_token = l.fencing_token)))
           AND l.lease_id <> ALL(%(skip)s::uuid[])
         ORDER BY l.lease_id
         LIMIT %(limit)s
           FOR UPDATE OF j, l
        """ + (" NOWAIT" if lock_nowait else " SKIP LOCKED"),
        {"grace": grace_sec, "limit": limit, "job": current_job_id, "skip": skip},
    ).fetchall()
    expired: list[dict[str, Any]] = []
    for row in stale:
        if quarantine is None:
            expired.append(_expire_lease_row(conn, row, lock_nowait=lock_nowait))
            continue
        ok, result = quarantine.run(
            conn,
            str(_get(row, "lease_id", 0)),
            lambda r=row: _expire_lease_row(conn, r, lock_nowait=False),
        )
        if ok and result is not None:
            expired.append(result)
    return expired


def end_attempt_as_host_failure(
    conn: Connection, *, job_id: str, attempt_id: str, failure_code: str
) -> dict[str, Any] | None:
    """End a running attempt now, the way a host that stopped answering ends it.

    For a host that is still answering but whose run must end as its failure
    (Automatic Resume's pause limit, or a restore that failed). Its lease
    expires at this moment, and the run bills only to its last renewal
    (``attempt_billing.billable_end_sql``); then everything
    :func:`expire_stale_leases` does follows: the attempt is ``lost`` with
    ``failure_code``, its checkpoint key is erased, its devices stay held until
    the stop is proven, and the job ends as a host failure. None when the
    attempt holds no active lease. The caller holds the job lock and the
    billing period lock.
    """
    conn.execute(
        """UPDATE placement_leases SET expires_at = LEAST(expires_at, clock_timestamp())
            WHERE attempt_id = %s AND job_id = %s AND status = 'active'""",
        (attempt_id, job_id),
    )
    row = conn.execute(
        """
        SELECT l.lease_id, l.job_id, l.attempt_id, l.host_id, l.fencing_token, l.status,
               j.status AS job_status, j.desired_state,
               j.lifecycle_intent,
               j.spec->>'job_type' AS job_type,
               (j.active_attempt_id=l.attempt_id AND j.host_id=l.host_id) AS current_authority
          FROM placement_leases l JOIN jobs j ON j.job_id = l.job_id
         WHERE l.attempt_id = %s AND l.job_id = %s AND l.status = 'active'
           FOR UPDATE OF j, l
        """,
        (attempt_id, job_id),
    ).fetchone()
    if row is None:
        return None
    return _expire_lease_row(conn, row, lock_nowait=False, failure_code=failure_code)


def _attempt_started(conn: Connection, attempt_id: str) -> bool:
    """Did the attempt report its container running (and so begin billing)?"""
    row = conn.execute(
        "SELECT started_at IS NOT NULL AS started FROM job_attempts WHERE attempt_id = %s",
        (attempt_id,),
    ).fetchone()
    return bool(row is not None and _get(row, "started", 0))


def _expire_lease_row(
    conn: Connection, row: Any, *, lock_nowait: bool, failure_code: str | None = None
) -> dict[str, Any]:
    """Settle one locked stale lease row; see :func:`expire_stale_leases`.

    ``failure_code`` names why an active lease ended, when it is not that its
    renewals stopped (:func:`end_attempt_as_host_failure`).
    """
    lease_id = str(_get(row, "lease_id", 0))
    job_id = str(_get(row, "job_id", 1))
    attempt_id = str(_get(row, "attempt_id", 2))
    from control_plane.billing_effects import serialize_native_period
    from psycopg.errors import LockNotAvailable

    if not serialize_native_period(conn, job_id, wait=not lock_nowait):
        raise LockNotAvailable("billing period is settling; retry lease expiry")
    if lock_nowait:
        # Reconciliation owns a queue row already. Runtime writers can
        # hold these rows while waiting for that queue, so fail fast and
        # let process_due roll back its savepoint instead of deadlocking.
        # Scheduler and reconciler logins cannot lock billing or serverless
        # rows. Those identities enqueue settlement instead of taking it.
        from control_plane.db_roles import current_service

        defer_settlement = current_service() in {"scheduler", "reconciler"}
        lock_tables = [
            "job_attempts",
            "gpu_device_allocations",
            "agent_commands",
            "attempt_checkpoint_keys",
        ]
        if not defer_settlement:
            lock_tables.extend(["usage_meters", "serverless_workers"])
        for table in lock_tables:
            conn.execute(
                sql.SQL("SELECT 1 FROM {} WHERE attempt_id = %s FOR UPDATE NOWAIT").format(
                    sql.Identifier(table)
                ),
                (attempt_id,),
            ).fetchall()
        if not defer_settlement:
            conn.execute(
                "SELECT 1 FROM wallet_holds WHERE job_id=%s FOR UPDATE NOWAIT", (job_id,)
            ).fetchall()
            conn.execute(
                "SELECT 1 FROM serverless_jobs WHERE worker_id IN "
                "(SELECT worker_id FROM serverless_workers WHERE attempt_id=%s) "
                "FOR UPDATE NOWAIT",
                (attempt_id,),
            ).fetchall()
    was = str(_get(row, "status", 5))
    terminal = "failed" if was == "offered" else "lost"
    if was == "offered":
        failure_code = "lease_claim_timeout"
    elif failure_code is None:
        failure_code = "lease_renewal_timeout"
    job_status = str(_get(row, "job_status", 6))
    desired = str(_get(row, "desired_state", 7))
    intent = _get(row, "lifecycle_intent", 8)
    serverless = _get(row, "job_type", 9) == "serverless_worker"
    current_authority = bool(_get(row, "current_authority", 10))
    if job_status not in {
        "completed",
        "failed",
        "terminated",
        "cancelled",
        "stopped",
        "paused",
    }:
        if desired == "stopped":
            job_status = {
                "terminate": "terminated",
                "cancel": "cancelled",
                "restart": "queued",
            }.get(intent, "stopped")
        else:
            job_status = "queued"
    # A serverless worker represents one attempt and one billing span.
    # Close it permanently; endpoint reconciliation creates fresh worker
    # and scheduler-job IDs instead of lending this identity to a retry.
    if serverless and job_status == "queued":
        job_status = "failed"
    # A run that started and lost its host ends there, as a host failure: it is
    # never put back in the queue to start again from the beginning on another
    # machine. The renter is offered a new rental instead, or gets one at once
    # if they chose that at launch (``host_failures``). Work that never started
    # has lost nothing and keeps its place in the queue, and a restart the
    # renter asked for is placed again as they asked.
    if (
        was == "active"
        and job_status == "queued"
        and desired != "stopped"
        and _attempt_started(conn, attempt_id)
    ):
        job_status = "failed"

    conn.execute(
        "UPDATE placement_leases SET status = 'expired' WHERE lease_id = %s",
        (lease_id,),
    )
    # An active lease that stopped renewing proves only that authority is
    # gone, not that the container stopped: a crashed agent leaves its
    # containers running. Its devices stay allocated, and work that would be
    # requeued stays out of the queue, until stop evidence arrives
    # (release_stopped_attempts). An offer that was never claimed cannot have
    # started anything and settles at once, as before.
    fenced = conn.execute(
        """
        UPDATE job_attempts
           SET status = %(terminal)s, failure_code = %(code)s, ended_at = clock_timestamp(),
               failure_details = CASE WHEN %(hold)s
                   THEN COALESCE(failure_details, '{}'::jsonb) || jsonb_build_object(
                       'awaiting_stop_evidence', true, 'fenced_at', clock_timestamp(),
                       'lease_id', %(lease)s::text)
                   ELSE failure_details END
         WHERE attempt_id = %(attempt)s
           AND status NOT IN ('succeeded', 'failed', 'cancelled',
                              'lost', 'fenced')
        """,
        {
            "terminal": terminal,
            "code": failure_code,
            "hold": was == "active",
            "lease": lease_id,
            "attempt": attempt_id,
        },
    )
    # A worker that already reported its attempt terminal proved the stop.
    hold = was == "active" and fenced.rowcount == 1
    # A lost attempt is never restored: its Automatic Resume key goes with it.
    from control_plane.checkpoint_keys import ATTEMPT_ENDED, erase_checkpoint_key

    erase_checkpoint_key(conn, attempt_id, ATTEMPT_ENDED)
    if current_authority:
        from control_plane.db_roles import current_service

        if current_service() in {"scheduler", "reconciler"}:
            from control_plane.billing_effects import queue_attempt_settlement

            queue_attempt_settlement(conn, job_id, attempt_id)
        else:
            from control_plane.attempt_billing import sync_attempt_billing
            from control_plane.serverless_workers import sync_serverless_attempt

            sync_attempt_billing(conn, attempt_id)
            sync_serverless_attempt(conn, job_id=job_id, attempt_id=attempt_id)
    if not hold:
        conn.execute(
            """
            UPDATE gpu_device_allocations
               SET status = 'released',
                   released_at = clock_timestamp(),
                   release_reason = %s
             WHERE attempt_id = %s
               AND status = 'active'
            """,
            (failure_code, attempt_id),
        )
    # Undelivered start command for this attempt is dead: cancel it so
    # a late worker fetch cannot start a fenced-out attempt.
    conn.execute(
        """
        UPDATE agent_commands
           SET status = 'cancelled'
         WHERE attempt_id = %s
           AND status IN ('pending', 'claimed')
        """,
        (attempt_id,),
    )
    conn.execute(
        """
        UPDATE jobs
           SET status = %(status)s,
               phase = %(phase)s,
               desired_state = CASE
                   WHEN %(status)s = 'queued' THEN 'running'
                   WHEN %(phase)s = 'stopped' THEN 'stopped'
                   ELSE desired_state END,
               queued_at = CASE WHEN %(status)s = 'queued'
                   THEN statement_timestamp() ELSE queued_at END,
               submitted_at = CASE WHEN %(status)s = 'queued'
                   THEN EXTRACT(EPOCH FROM statement_timestamp()) ELSE submitted_at END,
               host_id = NULL,
               active_attempt_id = NULL,
               lifecycle_intent = NULL,
               reason_code = CASE WHEN %(hold)s AND %(status)s = 'queued'
                   THEN 'awaiting_stop_evidence' ELSE %(reason)s END,
               reason_details = CASE WHEN %(hold)s AND %(status)s = 'queued'
                   THEN jsonb_build_object('attempt_id', %(attempt)s::text,
                       'host_id', %(host)s::text, 'lease_id', %(lease)s::text,
                       'fenced_at', clock_timestamp())
                   ELSE reason_details END,
               -- Held work is not claimable until its stop is proven.
               next_schedule_at = CASE
                   WHEN %(status)s = 'queued' AND %(hold)s THEN 'infinity'::timestamptz
                   WHEN %(status)s = 'queued' THEN clock_timestamp() ELSE NULL END,
               schedule_claim_owner = NULL,
               schedule_claim_token = NULL,
               schedule_claim_expires_at = NULL,
               generation = generation + CASE WHEN %(status)s = 'queued' THEN 1 ELSE 0 END,
               payload = (CASE WHEN %(status)s = 'queued'
                   THEN COALESCE(payload, '{}'::jsonb) - 'lifecycle_intent'
                        - 'stopped_at' - 'stop_reason' - 'stopping_at'
                   ELSE COALESCE(payload, '{}'::jsonb) - 'lifecycle_intent' END)
                   || jsonb_build_object('status', %(status)s::text,
                       'lease_expired_at', EXTRACT(EPOCH FROM clock_timestamp())),
               version = version + 1,
               updated_at = clock_timestamp()
         WHERE job_id = %(job)s
           AND active_attempt_id = %(attempt)s
        """,
        {
            "reason": failure_code,
            "job": job_id,
            "attempt": attempt_id,
            "status": job_status,
            "phase": job_phase(job_status),
            "hold": hold,
            "host": str(_get(row, "host_id", 3)),
            "lease": lease_id,
        },
    )
    if job_status == "stopped" and current_authority:
        # A requested stop settled by the lease expiring gets the same disk
        # transition as a reported stop (the agent route's
        # after_stopped_report): the host went quiet, so nothing is being
        # stored, and the disk the run started from is carried forward as
        # this stop's disk instead of staying billed to the earlier run.
        from control_plane.disk_store import after_stopped_report

        after_stopped_report(
            conn,
            job_id=job_id,
            attempt_id=attempt_id,
            host_id=str(_get(row, "host_id", 3)),
            storing=False,
        )
    from control_plane.outbox import append_event

    append_event(
        conn,
        aggregate_type="job",
        aggregate_id=job_id,
        event_type="job.v1.lease_expired",
        payload={
            "attempt_id": attempt_id,
            "lease_id": lease_id,
            "reason": failure_code,
            "stop_evidence_required": hold,
        },
        idempotency_key=f"lease_expired:{lease_id}",
    )
    return {
        "lease_id": lease_id,
        "job_id": job_id,
        "attempt_id": attempt_id,
        "was": was,
        "attempt_terminal": terminal,
        "stop_evidence_required": hold,
    }


# ── Stop evidence for fenced-but-unproven attempts ──────────────────────
#
# A renewal timeout revokes authority but leaves the attempt's GPUs allocated
# and its requeue held. ``release_stopped_attempts`` (a scheduler sweep)
# releases both once one of these holds, recorded on the attempt as
# ``failure_details.stop_evidence``:
#
# - ``observation_exited``: a current-session observation received after the
#   fence lists the attempt's container as exited;
# - ``observation_absent``: such an observation lists the host's containers
#   (a non-empty listing, or ``conditions.workloads == "reported"``) and the
#   attempt's container is not among them;
# - ``observation_absent_confirmed``: every current-session observation for at
#   least ``ABSENCE_CONFIRMATION_SEC`` lacks it (an empty listing alone could
#   be a failed ``docker ps``);
# - ``host_removed`` / ``host_disabled``: an operator deleted the host or set
#   it ``disabled`` — the operator's declaration that it is out of service;
# - ``host_silent_timeout``: the escape for a permanently dead host — no
#   current-session observation at all for ``STOP_EVIDENCE_TIMEOUT_SEC``
#   (``XCELSIOR_LEASE_STOP_EVIDENCE_TIMEOUT_SEC``, default one hour) after the
#   fence. A live worker self-fences within its lease TTL, so this window is
#   only reached when the agent itself never comes back;
# - ``operator``: ``release_unproven_stop`` for anything else (for example a
#   container a live host keeps failing to kill), with the actor recorded.
#
# While a host keeps reporting the container as running nothing is released:
# the reconciler's stale_fence_container finding is the signal and its stop
# command the remedy.

STOP_EVIDENCE_TIMEOUT_SEC = float(
    os.environ.get("XCELSIOR_LEASE_STOP_EVIDENCE_TIMEOUT_SEC", "3600") or 3600
)
ABSENCE_CONFIRMATION_SEC = 300.0

_STOP_EVIDENCE_QUARANTINE = SweepQuarantine("stop_evidence")


def _workload_is_attempt(workload: dict[str, Any], *, job_id: str, attempt_id: str) -> bool:
    """Does an observed container belong to this attempt (or cannot be ruled out)?"""
    if workload.get("attempt_id"):
        return str(workload["attempt_id"]) == attempt_id
    name = str(workload.get("container_name") or "")
    return workload.get("job_id") == job_id or name in (
        f"xcl-{job_id}",
        f"xcl-{job_id}-{attempt_id[:8]}",
    )


def _stop_evidence(
    conn: Connection,
    *,
    job_id: str,
    attempt_id: str,
    host_id: str,
    fenced_at: Any,
    evidence_timeout_sec: float,
) -> dict[str, Any] | None:
    host = conn.execute(
        "SELECT administrative_state, observation_session_id FROM hosts WHERE host_id=%s",
        (host_id,),
    ).fetchone()
    if host is None:
        return {"kind": "host_removed"}
    if _get(host, "administrative_state", 0) == "disabled":
        return {"kind": "host_disabled"}
    session = _get(host, "observation_session_id", 1)
    observations = (
        conn.execute(
            """
            SELECT o.observation_id, o.received_at, o.conditions, o.observed_workload_count
              FROM host_observations o
              JOIN host_observation_sessions s
                ON s.host_id = o.host_id AND s.session_id = o.session_id
               AND s.retired_at IS NULL
             WHERE o.host_id = %s AND o.session_id = %s AND o.received_at > %s
             ORDER BY o.received_at DESC
             LIMIT 200
            """,
            (host_id, session, fenced_at),
        ).fetchall()
        if session is not None
        else []
    )
    if not observations:
        silent = conn.execute(
            "SELECT %s::timestamptz < clock_timestamp() - make_interval(secs => %s)",
            (fenced_at, evidence_timeout_sec),
        ).fetchone()
        if silent is not None and silent[0]:
            return {"kind": "host_silent_timeout", "timeout_sec": evidence_timeout_sec}
        return None
    absent_since = None
    for index, observation in enumerate(observations):
        observation_id = str(_get(observation, "observation_id", 0))
        workloads = conn.execute(
            "SELECT job_id, attempt_id, container_name, state FROM observed_workloads "
            "WHERE observation_id = %s",
            (observation_id,),
        ).fetchall()
        mine = [
            str(_get(w, "state", 3))
            for w in workloads
            if _workload_is_attempt(
                {
                    "job_id": _get(w, "job_id", 0),
                    "attempt_id": _get(w, "attempt_id", 1),
                    "container_name": _get(w, "container_name", 2),
                },
                job_id=job_id,
                attempt_id=attempt_id,
            )
        ]
        if index == 0:
            evidence = {
                "observation_id": observation_id,
                "session_id": session,
                "received_at": str(_get(observation, "received_at", 1)),
            }
            if mine and all(state == "exited" for state in mine):
                return {"kind": "observation_exited", **evidence}
            if mine:
                return None  # still running (or unknown) on a reporting host
            conditions = _get(observation, "conditions", 2) or {}
            if int(_get(observation, "observed_workload_count", 3) or 0) > 0 or (
                isinstance(conditions, dict) and conditions.get("workloads") == "reported"
            ):
                return {"kind": "observation_absent", **evidence}
        if mine:
            break
        absent_since = _get(observation, "received_at", 1)
    if absent_since is not None:
        confirmed = conn.execute(
            "SELECT %s::timestamptz - %s::timestamptz >= make_interval(secs => %s)",
            (_get(observations[0], "received_at", 1), absent_since, ABSENCE_CONFIRMATION_SEC),
        ).fetchone()
        if confirmed is not None and confirmed[0]:
            return {
                "kind": "observation_absent_confirmed",
                "observation_id": str(_get(observations[0], "observation_id", 0)),
                "session_id": session,
                "absent_since": str(absent_since),
            }
    return None


def _settle_proven_stop(
    conn: Connection, *, job_id: str, attempt_id: str, evidence: dict[str, Any]
) -> dict[str, Any] | None:
    """Release a held attempt's devices and requeue hold once, with the evidence."""
    # Job before attempt: the lock order every lifecycle writer uses.
    conn.execute("SELECT 1 FROM jobs WHERE job_id=%s FOR UPDATE", (job_id,)).fetchall()
    settled = conn.execute(
        """
        UPDATE job_attempts
           SET failure_details = failure_details || jsonb_build_object(
                   'stop_evidence', %s::jsonb, 'stop_evidence_at', clock_timestamp())
         WHERE attempt_id = %s AND status = 'lost'
           AND failure_details->>'awaiting_stop_evidence' = 'true'
           AND failure_details->'stop_evidence' IS NULL
        RETURNING attempt_id, failure_code
        """,
        (Jsonb(evidence), attempt_id),
    ).fetchone()
    if settled is None:
        return None
    # Why the lease ended: its renewals stopped, or the run ended as its host's
    # failure for another reason (end_attempt_as_host_failure).
    reason = str(_get(settled, "failure_code", 1) or "lease_renewal_timeout")
    released = conn.execute(
        """
        UPDATE gpu_device_allocations
           SET status = 'released', released_at = clock_timestamp(),
               release_reason = %s
         WHERE attempt_id = %s AND status = 'active'
        """,
        (reason, attempt_id),
    ).rowcount
    requeued = conn.execute(
        """
        UPDATE jobs
           SET next_schedule_at = clock_timestamp(),
               reason_code = %s,
               reason_details = COALESCE(reason_details, '{}'::jsonb)
                   || jsonb_build_object('stop_evidence', %s::text),
               version = version + 1,
               updated_at = clock_timestamp()
         WHERE job_id = %s AND phase = 'pending'
           AND reason_code = 'awaiting_stop_evidence'
           AND reason_details->>'attempt_id' = %s
        """,
        (reason, evidence["kind"], job_id, attempt_id),
    ).rowcount
    from control_plane.outbox import append_event

    append_event(
        conn,
        aggregate_type="job",
        aggregate_id=job_id,
        event_type="job.v1.attempt_stop_proven",
        payload={
            "attempt_id": attempt_id,
            "evidence": evidence["kind"],
            "allocations_released": released,
            "requeued": bool(requeued),
        },
        idempotency_key=f"stop_proven:{attempt_id}",
    )
    return {
        "job_id": job_id,
        "attempt_id": attempt_id,
        "evidence": evidence["kind"],
        "allocations_released": released,
        "requeued": bool(requeued),
    }


def release_stopped_attempts(
    conn: Connection,
    *,
    limit: int = 50,
    evidence_timeout_sec: float | None = None,
) -> list[dict[str, Any]]:
    """Scheduler sweep: settle fenced attempts whose stop is now proven.

    Candidates are the attempts still holding devices, or still holding their
    job out of the queue, after a renewal timeout. Each is evaluated and
    settled in its own savepoint (see ``SweepQuarantine``).
    """
    timeout = STOP_EVIDENCE_TIMEOUT_SEC if evidence_timeout_sec is None else evidence_timeout_sec
    candidates = conn.execute(
        """
        SELECT a.attempt_id, a.job_id, a.host_id,
               COALESCE((a.failure_details->>'fenced_at')::timestamptz, a.ended_at) AS fenced_at
          FROM job_attempts a
         WHERE a.attempt_id IN (
                   SELECT g.attempt_id FROM gpu_device_allocations g WHERE g.status = 'active'
                   UNION
                   SELECT (j.reason_details->>'attempt_id')::uuid FROM jobs j
                    WHERE j.phase = 'pending' AND j.reason_code = 'awaiting_stop_evidence')
           AND a.status = 'lost'
           AND a.failure_details->>'awaiting_stop_evidence' = 'true'
           AND a.failure_details->'stop_evidence' IS NULL
           AND a.attempt_id <> ALL(%s::uuid[])
         ORDER BY fenced_at, a.attempt_id
         LIMIT %s
        """,
        (_STOP_EVIDENCE_QUARANTINE.skipped(), limit),
    ).fetchall()
    settled: list[dict[str, Any]] = []
    for row in candidates:
        attempt_id = str(_get(row, "attempt_id", 0))
        job_id = str(_get(row, "job_id", 1))

        def settle(row=row, attempt_id=attempt_id, job_id=job_id):
            evidence = _stop_evidence(
                conn,
                job_id=job_id,
                attempt_id=attempt_id,
                host_id=str(_get(row, "host_id", 2)),
                fenced_at=_get(row, "fenced_at", 3),
                evidence_timeout_sec=timeout,
            )
            if evidence is None:
                return None
            return _settle_proven_stop(
                conn, job_id=job_id, attempt_id=attempt_id, evidence=evidence
            )

        ok, result = _STOP_EVIDENCE_QUARANTINE.run(conn, attempt_id, settle)
        if ok and result is not None:
            settled.append(result)
    return settled


def release_unproven_stop(
    conn: Connection, *, attempt_id: str, actor: str, reason: str
) -> dict[str, Any] | None:
    """Operator escape: release a fenced attempt without physical stop evidence.

    For a host that will never report again but cannot be removed, or a
    container a live host keeps failing to kill. The operator accepts the
    double-execution risk; ``actor`` and ``reason`` are recorded on the attempt
    and in the outbox event.
    """
    if not actor.strip() or not reason.strip():
        raise ValueError("an operator release requires an actor and a reason")
    row = conn.execute(
        "SELECT job_id FROM job_attempts WHERE attempt_id=%s", (attempt_id,)
    ).fetchone()
    if row is None:
        return None
    return _settle_proven_stop(
        conn,
        job_id=str(_get(row, "job_id", 0)),
        attempt_id=attempt_id,
        evidence={"kind": "operator", "actor": actor, "reason": reason},
    )
