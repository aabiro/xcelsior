"""Fenced attempt status transitions (§8.1 write gate, §9.2 state machine).

The worker reports what actually happened to its attempt —
``lease_claimed`` → ``starting`` → ``running`` → ``succeeded``/``failed``
— and every report must carry the full authority tuple
(job, attempt, host, fence). A report that fails the fence gate is
rejected *before* any state, billing, or routing is touched: a fenced-out
worker learns definitively that its authority is gone and must stop its
container (§11.5).

Terminal reports settle everything the reservation created, exactly once
and atomically: attempt terminal + timestamps, device allocations
released, lease released, job projection updated (active attempt
cleared), outbox event appended.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, cast

from psycopg import Connection
from psycopg.types.json import Jsonb

from control_plane.leases import require_current_fence
from control_plane.attempt_billing import sync_attempt_billing
from control_plane.automatic_resume import (
    EVENT_TYPES as RESUME_EVENT_TYPES,
    PAUSE_LIMIT_FAILURE_CODE,
    PAUSE_LIMIT_LOG_LINE,
    RENTER_LOG_LINES,
    RESTORE_FAILED_FAILURE_CODE,
    pause_limit_reached,
    record_pause_windows,
    report_for_attempt,
    stored_pause_windows,
    validate_automatic_resume,
)
from control_plane.checkpoint_keys import ATTEMPT_ENDED, erase_checkpoint_key
from control_plane.serverless_workers import sync_serverless_attempt
from control_plane.state import job_phase

log = logging.getLogger("xcelsior.control_plane.attempts")

# Statuses a worker may report, in causal order. Terminal pair shares a
# rank: whichever arrives first wins; the fence gate rejects the second
# (a terminal attempt is no longer the active authority).
_REPORT_ORDER: dict[str, int] = {
    "lease_claimed": 0,
    "starting": 1,
    "running": 2,
    "succeeded": 3,
    "failed": 3,
    # User stop preserves the container but terminates execution authority.
    # It is stored as the existing terminal ``cancelled`` attempt status.
    "stopped": 3,
}

_TERMINAL = ("succeeded", "failed", "stopped")

# Attempt status → compatibility jobs.status; phase is written alongside it.
_JOB_PROJECTION = {
    "lease_claimed": "leased",
    "starting": "starting",
    "running": "running",
    "succeeded": "completed",
    "failed": "failed",
    "stopped": "stopped",
}


class AttemptStatusRejected(Exception):
    """Report refused for a reason other than fencing (bad/backward status)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class AttemptStatusResult:
    job_id: str
    attempt_id: str
    status: str
    changed: bool
    terminal: bool
    #: ``(ts, level, line)`` of a renter log line this report wrote to
    #: ``job_logs``, for the caller to push to live viewers after commit.
    renter_log: tuple[float, str, str] | None = None
    #: The report ended the attempt as its host's failure (the pause limit,
    #: or a restore that failed). The caller commits, then answers as to a
    #: fenced worker, which stops it.
    fenced: bool = False
    #: ``job_attempts.failure_code`` the attempt ended with, when fenced.
    failure_code: str | None = None


def _get(row: Any, key: str, index: int) -> Any:
    if isinstance(row, dict):
        return cast("dict[str, Any]", row)[key]
    return row[index]


def report_attempt_status(
    conn: Connection,
    *,
    job_id: str,
    attempt_id: str,
    host_id: str,
    fencing_token: int,
    status: str,
    failure_code: str | None = None,
    detail: dict[str, Any] | None = None,
    runtime_metadata: dict[str, Any] | None = None,
) -> AttemptStatusResult:
    """Apply one fenced worker status report inside the caller's txn.

    Raises :class:`control_plane.leases.FencingViolation` when the tuple
    is not the job's current authority (the worker must stop), and
    :class:`AttemptStatusRejected` for malformed/backward reports.
    Same-status repeats are idempotent no-ops (at-least-once delivery).
    """
    if status not in _REPORT_ORDER:
        raise AttemptStatusRejected(
            "unsupported_status",
            f"status {status!r} is not reportable " f"(expected one of {sorted(_REPORT_ORDER)})",
        )

    # Serialize metadata and lifecycle with placement on the job row.
    conn.execute("SELECT job_id FROM jobs WHERE job_id=%s FOR UPDATE", (job_id,)).fetchone()
    from control_plane.billing_effects import serialize_native_period

    serialize_native_period(conn, job_id)

    # §8.1: authority first, before reading anything else.
    require_current_fence(
        conn,
        job_id=job_id,
        attempt_id=attempt_id,
        host_id=host_id,
        fencing_token=fencing_token,
    )

    row = conn.execute(
        "SELECT status FROM job_attempts WHERE attempt_id = %s FOR UPDATE",
        (attempt_id,),
    ).fetchone()
    if row is None:  # pragma: no cover - fence gate already verified it
        raise AttemptStatusRejected("attempt_missing", f"attempt {attempt_id} vanished")
    current = str(_get(row, "status", 0))

    current_rank = _REPORT_ORDER.get(current, -1)  # reserved etc. rank below all
    if _REPORT_ORDER[status] < current_rank:
        raise AttemptStatusRejected(
            "out_of_order",
            f"attempt is {current}; cannot move backward to {status}",
        )

    renter_log: tuple[float, str, str] | None = None
    if runtime_metadata:
        allowed = {
            "container_id",
            "container_name",
            "public_ssh_port",
            "interactive",
            "error_message",
            "automatic_resume",
        }
        if set(runtime_metadata).difference(allowed):
            raise AttemptStatusRejected(
                "invalid_runtime_metadata", "Unknown runtime metadata field"
            )
        port = runtime_metadata.get("public_ssh_port")
        if port is not None and (type(port) is not int or not 10000 <= port <= 65000):
            raise AttemptStatusRejected("invalid_runtime_metadata", "Invalid public SSH port")
        resume_report = None
        announce_resume = False
        if "automatic_resume" in runtime_metadata:
            try:
                resume_report = validate_automatic_resume(
                    runtime_metadata["automatic_resume"], attempt_id=attempt_id
                )
            except ValueError as exc:
                raise AttemptStatusRejected("invalid_runtime_metadata", str(exc)) from exc
            # The windows billing reads are the control plane's, on the attempt
            # row locked above; the stored report carries the same list.
            timed = conn.execute(
                "SELECT pause_windows, EXTRACT(EPOCH FROM clock_timestamp())::float8 AS now "
                "FROM job_attempts WHERE attempt_id=%s",
                (attempt_id,),
            ).fetchone()
            stored_windows = _get(timed, "pause_windows", 0)
            if current == "running" and resume_report["state"] == "restore_failed":
                # The machine could not continue the run: it ends here as its
                # host's failure. The pause stays open, so nothing from the
                # pause on is billed, including any run an older agent started
                # again from the beginning before it reported.
                from control_plane.leases import end_attempt_as_host_failure

                ended = {**resume_report, "pause_windows": stored_pause_windows(stored_windows)}
                conn.execute(
                    "UPDATE jobs SET payload=COALESCE(payload,'{}'::jsonb) || %s::jsonb, "
                    "version=version+1, updated_at=clock_timestamp() "
                    "WHERE job_id=%s AND active_attempt_id=%s",
                    (Jsonb({"automatic_resume": ended}), job_id, attempt_id),
                )
                renter_log = _announce_automatic_resume(
                    conn, job_id=job_id, attempt_id=attempt_id, report=ended
                )
                end_attempt_as_host_failure(
                    conn,
                    job_id=job_id,
                    attempt_id=attempt_id,
                    failure_code=RESTORE_FAILED_FAILURE_CODE,
                )
                return AttemptStatusResult(
                    job_id,
                    attempt_id,
                    "lost",
                    True,
                    True,
                    renter_log,
                    fenced=True,
                    failure_code=RESTORE_FAILED_FAILURE_CODE,
                )
            if current == "running" and pause_limit_reached(
                stored_windows, resume_report["pause_windows"]
            ):
                # No pause past the limit is billed or allowed: the run ends
                # here as its host's failure, as if the host stopped answering.
                from control_plane.leases import end_attempt_as_host_failure

                end_attempt_as_host_failure(
                    conn,
                    job_id=job_id,
                    attempt_id=attempt_id,
                    failure_code=PAUSE_LIMIT_FAILURE_CODE,
                )
                renter_log = _write_renter_line(conn, job_id, *PAUSE_LIMIT_LOG_LINE)
                return AttemptStatusResult(
                    job_id,
                    attempt_id,
                    "lost",
                    True,
                    True,
                    renter_log,
                    fenced=True,
                    failure_code=PAUSE_LIMIT_FAILURE_CODE,
                )
            windows = record_pause_windows(
                stored_windows, resume_report["pause_windows"], float(_get(timed, "now", 1))
            )
            if windows != (stored_windows or []):
                conn.execute(
                    "UPDATE job_attempts SET pause_windows=%s WHERE attempt_id=%s",
                    (Jsonb(windows), attempt_id),
                )
                closed = _closed_window(stored_windows, windows)
                if closed is not None:
                    # A pause is the machine being down: it counts against
                    # the host's uptime like any other downtime.
                    from sla import record_pause_downtime

                    record_pause_downtime(conn, host_id, closed[0], closed[1])
            resume_report = {**resume_report, "pause_windows": windows}
            runtime_metadata = {**runtime_metadata, "automatic_resume": resume_report}
            # Compared before the merge below replaces it, under the job lock.
            prior = conn.execute(
                "SELECT payload->'automatic_resume' AS automatic_resume FROM jobs WHERE job_id=%s",
                (job_id,),
            ).fetchone()
            prior_report = report_for_attempt(
                _get(prior, "automatic_resume", 0) if prior is not None else None, attempt_id
            )
            announce_resume = resume_report["state"] in RESUME_EVENT_TYPES and (
                prior_report is None or prior_report["state"] != resume_report["state"]
            )
        conn.execute(
            "UPDATE jobs SET payload=COALESCE(payload,'{}'::jsonb) || %s::jsonb, "
            "version=version+1, updated_at=clock_timestamp() "
            "WHERE job_id=%s AND active_attempt_id=%s "
            "AND payload IS DISTINCT FROM COALESCE(payload,'{}'::jsonb) || %s::jsonb",
            (Jsonb(runtime_metadata), job_id, attempt_id, Jsonb(runtime_metadata)),
        )
        if resume_report is not None and announce_resume:
            renter_log = _announce_automatic_resume(
                conn, job_id=job_id, attempt_id=attempt_id, report=resume_report
            )
        error_message = runtime_metadata.get("error_message")
        if error_message is not None and not isinstance(error_message, str):
            raise AttemptStatusRejected("invalid_runtime_metadata", "Invalid error message")
        if isinstance(error_message, str):
            conn.execute(
                "UPDATE jobs SET error_message=%s WHERE job_id=%s AND active_attempt_id=%s",
                (error_message[:2000], job_id, attempt_id),
            )
    if detail:
        error = detail.get("error")
        exit_code = detail.get("exit_code")
        if isinstance(error, str) or type(exit_code) is int:
            conn.execute(
                "UPDATE jobs SET error_message=COALESCE(%s,error_message), "
                "exit_code=COALESCE(%s,exit_code) WHERE job_id=%s AND active_attempt_id=%s",
                (
                    error[:2000] if isinstance(error, str) else None,
                    exit_code if type(exit_code) is int and -(2**31) <= exit_code < 2**31 else None,
                    job_id,
                    attempt_id,
                ),
            )
    if current == status:
        sync_attempt_billing(conn, attempt_id)
        sync_serverless_attempt(conn, job_id=job_id, attempt_id=attempt_id)
        return AttemptStatusResult(
            job_id, attempt_id, status, False, status in _TERMINAL, renter_log
        )

    terminal = status in _TERMINAL
    stored_status = "cancelled" if status == "stopped" else status
    conn.execute(
        """
        UPDATE job_attempts
           SET status = %(status)s,
               lease_claimed_at = CASE
                   WHEN %(status)s = 'lease_claimed'
                       THEN COALESCE(lease_claimed_at, clock_timestamp())
                   ELSE lease_claimed_at END,
               started_at = CASE
                   WHEN %(status)s = 'running'
                       THEN COALESCE(started_at, clock_timestamp())
                   ELSE started_at END,
               ended_at = CASE
                   WHEN %(terminal)s THEN clock_timestamp()
                   ELSE ended_at END,
               failure_code = CASE
                   WHEN %(status)s = 'failed' THEN %(failure_code)s
                   ELSE failure_code END,
               failure_details = CASE
                   WHEN %(status)s = 'failed'
                       THEN COALESCE(%(detail)s::jsonb, failure_details)
                   ELSE failure_details END
         WHERE attempt_id = %(attempt_id)s
        """,
        {
            "status": stored_status,
            "terminal": terminal,
            "failure_code": failure_code or ("error" if status == "failed" else None),
            "detail": Jsonb(detail) if detail else None,
            "attempt_id": attempt_id,
        },
    )

    # Reports change observed phase, preserving controller desired state.
    # P5.5: when the controller
    # recorded lifecycle_intent=terminate|cancel, a worker ``stopped``
    # report settles to that terminal status (not plain ``stopped``).
    job_status = _JOB_PROJECTION[status]
    if status == "failed" and failure_code == "mining_detected":
        from abuse_policy import record_mining_violation

        row = conn.execute(
            "SELECT spec AS payload FROM jobs WHERE job_id = %s", (job_id,)
        ).fetchone()
        job = dict(_get(row, "payload", 0) or {})
        job["job_id"] = job_id
        record_mining_violation(conn, job)
        job_status = "terminated"
    eviction_plan_id = None
    if terminal and status in ("stopped", "failed"):
        intent_row = conn.execute(
            """
            SELECT lifecycle_intent, desired_state, spec->>'job_type' AS job_type
              FROM jobs
             WHERE job_id = %s
               AND active_attempt_id = %s
            """,
            (job_id, attempt_id),
        ).fetchone()
        intent = None
        if intent_row is not None:
            intent = _get(intent_row, "lifecycle_intent", 0)
        if intent == "terminate" and status == "stopped":
            job_status = "terminated"
        elif intent == "cancel" and status == "stopped":
            job_status = "cancelled"
        elif intent == "restart" and status == "stopped":
            # Tear-down complete → re-admit for a new placement attempt.
            job_status = "queued"
        elif (
            intent is None
            and failure_code != "mining_detected"
            and intent_row is not None
            and _get(intent_row, "desired_state", 1) == "running"
        ):
            # Only a human-approved host eviction stops a job the renter did not
            # stop. Its executing canonical snapshot binds this exact authority;
            # user stop/cancel/restart intent above always takes precedence.
            # An evicted rental ends as a host failure: it is never moved, and
            # host_failures credits the renter and offers the front of the line
            # (or starts it, if the renter chose that at launch).
            victim = conn.execute(
                """SELECT plan_id FROM action_plans
                    WHERE action_type='evict_host_workloads' AND status='executing'
                      AND canonical_args @> %s::jsonb LIMIT 1""",
                (
                    Jsonb(
                        {
                            "host_id": host_id,
                            "policy": "host-eviction/v1",
                            "victims": [
                                {
                                    "job_id": job_id,
                                    "attempt_id": attempt_id,
                                    "fencing_token": fencing_token,
                                }
                            ],
                        }
                    ),
                ),
            ).fetchone()
            if victim:
                eviction_plan_id = str(_get(victim, "plan_id", 0))
                job_status = (
                    "terminated"
                    if _get(intent_row, "job_type", 2) == "serverless_worker"
                    else "failed"
                )
        if (
            status == "failed"
            and job_status == "failed"
            and intent is None
            and intent_row is not None
            and eviction_plan_id is None
        ):
            from stored_disks import keeps_instance_stopped

            if keeps_instance_stopped(conn, job_id=job_id, attempt_id=attempt_id):
                # A start that never ran (refused on its host, or its disk not
                # restored there) leaves the instance stopped with its stored
                # disk; ending it would delete the disk.
                job_status = "stopped"
    if terminal:
        conn.execute(
            """
            UPDATE jobs
               SET status = %(job_status)s,
                   phase = %(phase)s,
                   desired_state = CASE
                       WHEN %(job_status)s = 'queued' THEN 'running'
                       WHEN %(phase)s = 'stopped' THEN 'stopped'
                       ELSE desired_state END,
                   queued_at = CASE WHEN %(job_status)s = 'queued'
                       THEN statement_timestamp() ELSE queued_at END,
                   active_attempt_id = NULL,
                   lifecycle_intent = NULL,
                   host_id = CASE
                       WHEN %(job_status)s = 'queued' THEN NULL
                       ELSE host_id END,
                   schedule_claim_owner = CASE
                       WHEN %(job_status)s = 'queued' THEN NULL
                       ELSE schedule_claim_owner END,
                   schedule_claim_token = CASE
                       WHEN %(job_status)s = 'queued' THEN NULL
                       ELSE schedule_claim_token END,
                   schedule_claim_expires_at = CASE
                       WHEN %(job_status)s = 'queued' THEN NULL
                       ELSE schedule_claim_expires_at END,
                   generation = CASE
                       WHEN %(job_status)s = 'queued' THEN generation + 1
                       ELSE generation END,
                   submitted_at = CASE
                       WHEN %(job_status)s = 'queued'
                           THEN EXTRACT(EPOCH FROM statement_timestamp())
                       ELSE submitted_at END,
                   payload = CASE
                       WHEN %(job_status)s = 'stopped' THEN
                           jsonb_set(
                               jsonb_set(
                                   COALESCE(payload, '{}'::jsonb)
                                       - 'lifecycle_intent',
                                   '{status}',
                                   to_jsonb(%(job_status)s::text),
                                   true
                               ),
                               '{stopped_at}',
                               to_jsonb(EXTRACT(EPOCH FROM clock_timestamp())),
                               true
                           )
                       WHEN %(job_status)s = 'terminated' THEN
                           jsonb_set(
                               jsonb_set(
                                   COALESCE(payload, '{}'::jsonb)
                                       - 'lifecycle_intent',
                                   '{status}',
                                   to_jsonb(%(job_status)s::text),
                                   true
                               ),
                               '{terminated_at}',
                               to_jsonb(EXTRACT(EPOCH FROM clock_timestamp())),
                               true
                           )
                       WHEN %(job_status)s = 'cancelled' THEN
                           jsonb_set(
                               jsonb_set(
                                   COALESCE(payload, '{}'::jsonb)
                                       - 'lifecycle_intent',
                                   '{status}',
                                   to_jsonb(%(job_status)s::text),
                                   true
                               ),
                               '{cancelled_at}',
                               to_jsonb(EXTRACT(EPOCH FROM clock_timestamp())),
                               true
                           )
                       WHEN %(job_status)s = 'queued' THEN
                           -- Consume lifecycle_intent so a later normal
                           -- stop_attempt cannot re-read intent=restart and
                           -- requeue again (sticky restart poison).
                           jsonb_set(
                               jsonb_set(
                                   (COALESCE(payload, '{}'::jsonb)
                                        - 'stopped_at'
                                        - 'stop_reason'
                                        - 'stopping_at'
                                        - 'lifecycle_intent'),
                                   '{status}',
                                   '"queued"'::jsonb,
                                   true
                               ),
                               '{resumed_at}',
                               to_jsonb(EXTRACT(EPOCH FROM clock_timestamp())),
                               true
                           )
                       ELSE jsonb_set(
                           COALESCE(payload, '{}'::jsonb),
                           '{status}',
                           to_jsonb(%(job_status)s::text),
                           true
                       )
                   END,
                   reason_code = CASE
                       WHEN %(job_status)s IN ('failed', 'terminated') THEN %(failure_code)s
                       ELSE NULL END,
                   version = version + 1,
                   updated_at = clock_timestamp()
             WHERE job_id = %(job_id)s
               AND active_attempt_id = %(attempt_id)s
            """,
            {
                "job_status": job_status,
                "phase": job_phase(job_status),
                "failure_code": failure_code or "error",
                "job_id": job_id,
                "attempt_id": attempt_id,
            },
        )
        # Settle the reservation's residue exactly once.
        conn.execute(
            """
            UPDATE gpu_device_allocations
               SET status = 'released',
                   released_at = clock_timestamp(),
                   release_reason = %s
             WHERE attempt_id = %s
               AND status = 'active'
            """,
            (f"attempt_{status}", attempt_id),
        )
        conn.execute(
            """
            UPDATE placement_leases
               SET status = 'released',
                   released_at = clock_timestamp()
             WHERE attempt_id = %s
               AND status IN ('offered', 'active')
            """,
            (attempt_id,),
        )
        # An ended attempt is never restored: its checkpoint key goes with it.
        erase_checkpoint_key(conn, attempt_id, ATTEMPT_ENDED)
    else:
        conn.execute(
            """
            UPDATE jobs
               SET status = %(job_status)s,
                   phase = %(phase)s,
                   payload = jsonb_set(
                       COALESCE(payload, '{}'::jsonb),
                       '{status}',
                       to_jsonb(%(job_status)s::text),
                       true
                   ),
                   version = version + 1,
                   updated_at = clock_timestamp()
             WHERE job_id = %(job_id)s
               AND active_attempt_id = %(attempt_id)s
            """,
            {
                "job_status": job_status,
                "phase": job_phase(job_status),
                "job_id": job_id,
                "attempt_id": attempt_id,
            },
        )

    if eviction_plan_id:
        conn.execute(
            "UPDATE jobs SET reason_code='evicted',reason_details=%s WHERE job_id=%s",
            (Jsonb(dict(plan_id=eviction_plan_id, attempt_id=attempt_id)), job_id),
        )

    sync_attempt_billing(conn, attempt_id)
    sync_serverless_attempt(conn, job_id=job_id, attempt_id=attempt_id)

    from control_plane.outbox import append_event

    if eviction_plan_id:
        append_event(
            conn,
            aggregate_type="job",
            aggregate_id=job_id,
            event_type="job.v1.evicted",
            payload=dict(plan_id=eviction_plan_id, attempt_id=attempt_id),
            idempotency_key=f"evicted:{attempt_id}",
        )

    append_event(
        conn,
        aggregate_type="job",
        aggregate_id=job_id,
        event_type="job.v1.attempt_status_changed",
        payload={
            "attempt_id": attempt_id,
            "host_id": host_id,
            "status": status,
            "fencing_token": fencing_token,
        },
        idempotency_key=f"attempt_status:{attempt_id}:{status}",
    )
    log.info(
        "attempt %s (job %s): %s -> %s%s",
        attempt_id[:8],
        job_id,
        current,
        status,
        " [terminal]" if terminal else "",
    )
    return AttemptStatusResult(job_id, attempt_id, status, True, terminal, renter_log)


def _announce_automatic_resume(
    conn: Connection, *, job_id: str, attempt_id: str, report: dict[str, Any]
) -> tuple[float, str, str]:
    """One outbox event and one renter log line for a change of resume state."""
    from control_plane.outbox import append_event

    state = str(report["state"])
    attempt_id = str(report["attempt_id"])  # canonical, as validated
    windows = report["pause_windows"]
    last_window = windows[-1] if windows else None
    append_event(
        conn,
        aggregate_type="job",
        aggregate_id=job_id,
        event_type=RESUME_EVENT_TYPES[state],
        payload={
            "attempt_id": attempt_id,
            "reason": report["reason"],
            "last_window": last_window,
        },
        idempotency_key=(
            f"automatic_resume:{attempt_id}:{state}:{len(windows)}:"
            f"{last_window[0] if last_window else 'none'}"
        ),
    )
    return _write_renter_line(conn, job_id, *RENTER_LOG_LINES[state])


def _write_renter_line(
    conn: Connection, job_id: str, level: str, line: str
) -> tuple[float, str, str]:
    """One line in the renter's instance log, committed with what it describes."""
    # The renter's instance log reads job_logs.
    row = conn.execute(
        "INSERT INTO job_logs (job_id, ts, level, line) "
        "VALUES (%s, EXTRACT(EPOCH FROM clock_timestamp()), %s, %s) RETURNING ts",
        (job_id, level, line),
    ).fetchone()
    return float(_get(row, "ts", 0)), level, line


def _closed_window(before: Any, after: list[list[float | None]]) -> tuple[float, float] | None:
    """The pause window this report closed, if it closed one."""
    from control_plane.automatic_resume import stored_pause_windows

    old = stored_pause_windows(before)
    if not old or old[-1][1] is not None or len(after) != len(old):
        return None
    start, end = after[-1]
    return None if start is None or end is None else (float(start), float(end))
