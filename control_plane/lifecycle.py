"""Fenced lifecycle controller for attempt-owned (v2) jobs — P5.5.

Terminate and cancel of attempt-owned work must not use the legacy unfenced
kill/detach path. This module records stop/terminate/cancel intent on the
job row and enqueues a durable ``stop_attempt`` bound to the current
host/attempt/fence — **in one transaction**, so a refused enqueue never
leaves the job stuck in ``stopping`` without a command.

Volume detach stays deferred until observation/ACK settles the attempt
(or a later residual step); never pre-ACK.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Literal

from control_plane.commands import (
    CommandProtocolError,
    EnqueuedAttemptCommand,
    _get,
    enqueue_current_attempt_command,
)
from control_plane.db import run_transaction

log = logging.getLogger("xcelsior.control_plane.lifecycle")

LifecycleIntent = Literal["stop", "cancel", "terminate", "restart", "resume"]


def native_admission_problem(job: dict[str, Any]) -> str | None:
    """Lifecycle requests cannot turn observations or retained history into authority."""
    from control_plane.job_specs import validate_execution_spec

    if job.get("history_disposition"):
        return "historical_job_requires_new_admission"
    try:
        validate_execution_spec(job.get("spec"), job.get("spec_hash"), require_admission=True)
    except (TypeError, ValueError):
        return "native_admission_required"
    return None


@dataclass(frozen=True)
class FencedLifecycleResult:
    ok: bool
    job_id: str
    intent: str
    status: str
    reason: str | None = None
    attempt_id: str | None = None
    command_id: str | None = None
    fencing_token: int | None = None
    host_id: str | None = None
    # True only when this call inserted a new agent_commands row (not an
    # idempotent collision on the same intent:attempt key). Billing anchors
    # and similar side effects must gate on this.
    command_created: bool = False
    # True when a repeated request re-armed an earlier command for the same
    # intent and attempt that had died undelivered (dead-lettered, cancelled,
    # or expired while pending). It is the same row, so command_created stays
    # False.
    command_redelivered: bool = False


@dataclass(frozen=True)
class FreshAttemptResult:
    """Outcome of re-admitting a stopped fenced job for a new placement."""

    ok: bool
    job_id: str
    status: str
    reason: str | None = None
    intent: str = "resume"
    #: The start quote, when the start was refused because the 7-day rate
    #: lock had ended and today's rate was not accepted (``rate_not_accepted``).
    quote: dict[str, Any] | None = None


def _mark_stopping_with_intent(
    conn: Any,
    *,
    job_id: str,
    intent: LifecycleIntent,
    now: float,
    reason_tag: str,
) -> None:
    """Project intermediate ``stopping`` and durable lifecycle_intent."""
    conn.execute(
        """
        UPDATE jobs
           SET status = 'stopping',
               phase = 'running',
               desired_state = 'stopped',
               lifecycle_intent = %s,
               payload = (COALESCE(payload,'{}'::jsonb)-'lifecycle_intent') ||
                   jsonb_build_object('stopping_at',%s::float,'status','stopping','stop_reason',%s::text),
               version = version + 1,
               updated_at = clock_timestamp()
         WHERE job_id = %s
        """,
        (intent, now, reason_tag, job_id),
    )


def _disk_registry_on() -> bool:
    from control_plane.disk_store import registry

    return registry() is not None


def _request_fenced_stop_attempt(
    *,
    job_id: str,
    intent: LifecycleIntent,
    created_by: str,
    container_name: str | None,
    reason_tag: str | None,
    preserve: bool,
    allowed_intents: frozenset[str],
    billing_evidence: dict | None = None,
) -> FencedLifecycleResult:
    """Shared path: atomic lifecycle_intent + fenced stop_attempt enqueue.

    Projection and command commit together. Refuse leaves the job row
    unchanged (no ``stopping`` without a durable command).
    """
    if intent not in allowed_intents:
        return FencedLifecycleResult(
            ok=False,
            job_id=job_id,
            intent=str(intent),
            status="",
            reason="invalid_intent",
        )

    now = time.time()
    tag = reason_tag or {
        "terminate": "user_terminated",
        "cancel": "user_cancelled",
        "restart": "user_restart",
        "stop": "user",
    }.get(intent, intent)

    def _txn(conn: Any) -> FencedLifecycleResult:
        job = conn.execute(
            """
            SELECT job_id, status, host_id, active_attempt_id,
                   payload->>'container_name' AS container_name,
                   lifecycle_intent, spec, spec_hash, history_disposition, generation
              FROM jobs
             WHERE job_id = %s
               AND status NOT IN (
                   'terminated', 'completed', 'failed', 'cancelled'
               )
             FOR UPDATE
            """,
            (job_id,),
        ).fetchone()
        if job is None:
            return FencedLifecycleResult(
                ok=False,
                job_id=job_id,
                intent=intent,
                status="",
                reason="already_terminal_or_not_found",
            )
        problem = native_admission_problem(
            {
                key: _get(job, key, index)
                for key, index in (("spec", 6), ("spec_hash", 7), ("history_disposition", 8))
            }
        )
        if problem:
            return FencedLifecycleResult(
                False, job_id, intent, str(_get(job, "status", 1)), problem
            )
        if billing_evidence is not None:
            if (
                str(_get(job, "active_attempt_id", 3)) != billing_evidence["attempt_id"]
                or _get(job, "generation", 9) != billing_evidence["generation"]
            ):
                return FencedLifecycleResult(
                    False, job_id, intent, str(_get(job, "status", 1)), "stale_billing_authority"
                )
            spec = _get(job, "spec", 6)
            owner = spec.get("owner_id") or spec.get("owner")
            if "cycle_id" in billing_evidence:
                qualified = conn.execute(
                    """SELECT 1 FROM billing_cycles b JOIN wallets w USING(customer_id)
                   WHERE b.cycle_id=%s AND b.job_id=%s AND b.customer_id=%s
                     AND b.resource_type IN ('gpu','serverless_gpu')
                     AND b.status='failed'
                     AND b.amount_micros>0 AND w.balance_micros<b.amount_micros
                   FOR UPDATE OF w""",
                    (billing_evidence["cycle_id"], job_id, owner),
                ).fetchone()
            else:
                qualified = (
                    owner == billing_evidence.get("owner")
                    and conn.execute(
                        "SELECT 1 FROM wallets WHERE customer_id=%s "
                        "AND (status='suspended' OR balance_micros<=0) FOR UPDATE",
                        (owner,),
                    ).fetchone()
                )
            if not qualified:
                return FencedLifecycleResult(
                    False,
                    job_id,
                    intent,
                    str(_get(job, "status", 1)),
                    "billing_stop_no_longer_required",
                )
        if isinstance(job, dict):
            active_attempt_id = job.get("active_attempt_id")
            job_status = str(job.get("status") or "")
            cname_from_job = job.get("container_name")
        else:
            active_attempt_id = job[3]
            job_status = str(job[1] or "")
            cname_from_job = job[4]

        if not active_attempt_id:
            return FencedLifecycleResult(
                ok=False,
                job_id=job_id,
                intent=intent,
                status=job_status,
                reason="not_attempt_owned",
            )

        # User stop is only valid from running (or already stopping).
        if intent == "stop" and job_status not in ("running", "stopping"):
            return FencedLifecycleResult(
                ok=False,
                job_id=job_id,
                intent=intent,
                status=job_status,
                reason="not_running",
            )

        attempt_id = str(active_attempt_id)
        cname = container_name or cname_from_job or f"xcl-{job_id}"
        idemp_key = f"{intent}:{attempt_id}"

        prior = conn.execute(
            """
            SELECT command_id FROM agent_commands
             WHERE job_id = %s
               AND idempotency_key = %s
             LIMIT 1
            """,
            (job_id, idemp_key),
        ).fetchone()
        command_created = prior is None

        enqueued: EnqueuedAttemptCommand = enqueue_current_attempt_command(
            conn,
            job_id=job_id,
            command="stop_attempt",
            args={
                "container_name": cname,
                "preserve": bool(preserve),
                "intent": intent,
                # A kept run's disk goes to the disk registry, when there is one
                # (control_plane/disk_store.py); an older worker ignores this.
                **({"store_disk": True} if preserve and _disk_registry_on() else {}),
            },
            created_by=created_by,
            idempotency_key=idemp_key,
        )
        # The idempotency key returns the earlier command even when it can no
        # longer reach the worker, so a repeated request used to deliver
        # nothing. The attempt still holds live authority (the enqueue above
        # verified it), so the user's repeated intent re-arms that same command
        # with a fresh delivery budget. A command in flight or acknowledged is
        # left alone.
        redelivered = prior is not None and (
            conn.execute(
                """
                UPDATE agent_commands
                   SET status = 'pending', claim_owner = NULL, claim_session = NULL,
                       claim_expires_at = NULL, next_attempt_at = NULL, attempt_count = 0,
                       error_code = NULL, error_details = NULL,
                       expires_at = EXTRACT(EPOCH FROM NOW()) + 900
                 WHERE command_id = %s
                   AND (status IN ('dead_letter', 'cancelled')
                        OR (status = 'pending'
                            AND expires_at < EXTRACT(EPOCH FROM NOW())))
                """,
                (enqueued.command_id,),
            ).rowcount
            == 1
        )

        _mark_stopping_with_intent(
            conn,
            job_id=job_id,
            intent=intent,
            now=now,
            reason_tag=tag,
        )

        return FencedLifecycleResult(
            ok=True,
            job_id=job_id,
            intent=intent,
            status="stopping",
            attempt_id=enqueued.attempt_id,
            command_id=enqueued.command_id,
            fencing_token=enqueued.fencing_token,
            host_id=enqueued.host_id,
            command_created=command_created,
            command_redelivered=redelivered,
        )

    try:
        result = run_transaction(_txn, what=f"fenced_{intent}")
    except CommandProtocolError as exc:
        log.warning("fenced %s enqueue refused for %s: %s", intent, job_id, exc)
        return FencedLifecycleResult(
            ok=False,
            job_id=job_id,
            intent=intent,
            status="",
            reason="no_active_fenced_authority",
        )
    except Exception as exc:
        log.warning("fenced %s failed for %s: %s", intent, job_id, exc)
        return FencedLifecycleResult(
            ok=False,
            job_id=job_id,
            intent=intent,
            status="",
            reason="enqueue_failed",
        )

    if result.ok:
        log.info(
            "fenced %s queued job=%s attempt=%s fence=%s cmd=%s created=%s preserve=%s",
            intent,
            job_id,
            (result.attempt_id or "")[:8],
            result.fencing_token,
            (result.command_id or "")[:8],
            result.command_created,
            preserve,
        )
    return result


def desired_stop_intent(status: str, recorded: str | None) -> str:
    """Interpret older stopped projections without discarding explicit intent."""
    return recorded or {"cancelled": "cancel", "terminated": "terminate"}.get(status, "stop")


def reconcile_fenced_stop(conn: Any, *, job_id: str, created_by: str) -> FencedLifecycleResult:
    """Repair missing stop delivery inside the caller's reconciliation transaction.

    Preserve the durable intent and current status, including a terminal
    projection whose execution authority has not yet settled. Never reset an
    expired/dead-letter command's retry budget or invent a new idempotency key.
    """
    row = conn.execute(
        """
        SELECT status, desired_state, active_attempt_id, host_id,
               lifecycle_intent,
               payload->>'container_name' AS container_name
          FROM jobs WHERE job_id = %s FOR UPDATE
        """,
        (job_id,),
    ).fetchone()
    status = str(_get(row, "status", 0)) if row else ""
    intent = str(_get(row, "lifecycle_intent", 4) or "") if row else ""

    def refused(reason: str) -> FencedLifecycleResult:
        return FencedLifecycleResult(False, job_id, intent, status, reason=reason)

    if row is None or _get(row, "desired_state", 1) != "stopped":
        return refused("not_desired_stopped")
    aid = _get(row, "active_attempt_id", 2)
    if not aid:
        return refused("not_attempt_owned")
    intent = desired_stop_intent(status, intent)
    if intent not in {"stop", "cancel", "terminate", "restart"}:
        return refused("invalid_intent")
    key = f"{intent}:{aid}"
    prior = conn.execute(
        """
        SELECT command_id FROM agent_commands
         WHERE host_id = %s AND idempotency_key = %s FOR UPDATE NOWAIT
        """,
        (_get(row, "host_id", 3), key),
    ).fetchone()
    # This entry point repairs *missing* delivery. A pre-existing command
    # needs delivery/ACK inspection or explicit operator retry, not a new key.
    if prior is not None:
        return refused("command_requires_operator_retry")
    try:
        command = enqueue_current_attempt_command(
            conn,
            job_id=job_id,
            command="stop_attempt",
            args={
                "container_name": _get(row, "container_name", 5) or f"xcl-{job_id}",
                "preserve": intent == "stop",
                "intent": intent,
                **({"store_disk": True} if intent == "stop" and _disk_registry_on() else {}),
            },
            created_by=created_by,
            idempotency_key=key,
            lock_nowait=True,
        )
    except CommandProtocolError:
        return refused("no_active_fenced_authority")
    conn.execute(
        """
        UPDATE jobs SET lifecycle_intent=%s, payload=payload-'lifecycle_intent',
               version = version + 1, updated_at = clock_timestamp()
         WHERE job_id = %s AND lifecycle_intent IS DISTINCT FROM %s
        """,
        (intent, job_id, intent),
    )
    return FencedLifecycleResult(
        True,
        job_id,
        intent,
        status,
        attempt_id=command.attempt_id,
        command_id=command.command_id,
        fencing_token=command.fencing_token,
        host_id=command.host_id,
        command_created=True,
    )


def request_fenced_stop(
    *,
    job_id: str,
    created_by: str,
    container_name: str | None = None,
    reason_tag: str | None = None,
    wallet_evidence: dict | None = None,
) -> FencedLifecycleResult:
    """User/billing stop for attempt-owned work: preserve container.

    Atomic ``lifecycle_intent=stop`` + fenced ``stop_attempt`` with
    ``preserve=True``. Worker ACK projects to ``stopped`` (container kept
    for later resume/restart). No pre-commit raw status dual-write.
    """
    return _request_fenced_stop_attempt(
        job_id=job_id,
        intent="stop",
        created_by=created_by,
        container_name=container_name,
        reason_tag=reason_tag or "user",
        preserve=True,
        allowed_intents=frozenset({"stop"}),
        billing_evidence=wallet_evidence,
    )


def request_billing_stop(*, job_id, cycle_id, expected_attempt_id, expected_generation):
    """Only an unpaid cycle for this exact still-unfunded native attempt may stop it."""
    return _request_fenced_stop_attempt(
        job_id=job_id,
        intent="stop",
        created_by="billing_outbox",
        container_name=None,
        reason_tag="billing_suspended",
        preserve=True,
        allowed_intents=frozenset({"stop"}),
        billing_evidence={
            "cycle_id": cycle_id,
            "attempt_id": str(expected_attempt_id),
            "generation": expected_generation,
        },
    )


def request_fenced_stop_remove(
    *,
    job_id: str,
    intent: LifecycleIntent,
    created_by: str,
    container_name: str | None = None,
    reason_tag: str | None = None,
) -> FencedLifecycleResult:
    """Record terminate/cancel/restart intent and enqueue fenced stop_attempt.

    Intent projection and command insert commit together. If the job has no
    active fenced authority, the transaction rolls back and the job row is
    left unchanged (not ``stopping`` with zero commands).

    ``preserve=False`` so the worker stops and removes the attempt container.
    Idempotent on the same attempt via command idempotency key
    ``{intent}:{attempt_id}``.
    """
    return _request_fenced_stop_attempt(
        job_id=job_id,
        intent=intent,
        created_by=created_by,
        container_name=container_name,
        reason_tag=reason_tag,
        preserve=False,
        allowed_intents=frozenset({"cancel", "terminate", "restart"}),
    )


def request_fresh_attempt_resume(
    *,
    job_id: str,
    created_by: str,
    intent: LifecycleIntent = "resume",
    accept_rate_micros: int | None = None,
    accepted_by: str | None = None,
) -> FreshAttemptResult:
    """Re-admit a stopped fenced-history job for a **new** placement attempt.

    Does not enqueue ``start_container`` / revive the old fence labels.
    Sets ``status=queued, phase=pending, desired_state=running``,
    clears host assignment and schedule-claim residue, records
    ``lifecycle_intent``. Scheduler claim/reserve creates the next attempt.

    The rate lock (:mod:`control_plane.rate_lock`) is decided here, in the
    same transaction: within 7 days of the last run's end the next run keeps
    its rates; after that the start must accept today's rate
    (``accept_rate_micros``), or it is refused with ``rate_not_accepted`` and
    today's quote.
    """
    if intent not in ("resume", "restart"):
        return FreshAttemptResult(
            ok=False, job_id=job_id, status="", reason="invalid_intent", intent=str(intent)
        )

    now = time.time()

    def _txn(conn: Any) -> FreshAttemptResult:
        from abuse_policy import job_blocked

        if job_blocked(conn, job_id):
            return FreshAttemptResult(
                ok=False,
                job_id=job_id,
                status="terminated",
                reason="security_policy",
                intent=intent,
            )
        job = conn.execute(
            """
            SELECT job_id, status, host_id, active_attempt_id,
                   lifecycle_intent,
                   EXISTS (
                       SELECT 1 FROM job_attempts a WHERE a.job_id = jobs.job_id
                   ) AS has_fenced_history,
                   history_disposition, spec, spec_hash
              FROM jobs
             WHERE job_id = %s
             FOR UPDATE
            """,
            (job_id,),
        ).fetchone()
        if job is None:
            return FreshAttemptResult(
                ok=False, job_id=job_id, status="", reason="not_found", intent=intent
            )
        problem = native_admission_problem(
            {
                key: _get(job, key, index)
                for key, index in (("history_disposition", 6), ("spec", 7), ("spec_hash", 8))
            }
        )
        if problem:
            return FreshAttemptResult(False, job_id, str(_get(job, "status", 1)), problem, intent)
        if isinstance(job, dict):
            status = str(job.get("status") or "")
            active_attempt_id = job.get("active_attempt_id")
            has_fenced = bool(job.get("has_fenced_history"))
            historical = job.get("history_disposition")
        else:
            status = str(job[1] or "")
            active_attempt_id = job[3]
            has_fenced = bool(job[5])
            historical = job[6]

        if historical:
            return FreshAttemptResult(
                ok=False,
                job_id=job_id,
                status=status,
                reason="historical_job_requires_new_admission",
                intent=intent,
            )

        # Idempotent: already waiting for placement.
        if status == "queued" and not active_attempt_id:
            return FreshAttemptResult(ok=True, job_id=job_id, status="queued", intent=intent)

        if status == "stopping" and not active_attempt_id:
            # Tear-down already in flight without authority — treat as resume.
            pass
        elif status not in ("stopped", "stopping"):
            return FreshAttemptResult(
                ok=False,
                job_id=job_id,
                status=status,
                reason="not_stopped",
                intent=intent,
            )

        if active_attempt_id:
            return FreshAttemptResult(
                ok=False,
                job_id=job_id,
                status=status,
                reason="still_attempt_owned",
                intent=intent,
            )
        if not has_fenced:
            return FreshAttemptResult(
                ok=False,
                job_id=job_id,
                status=status,
                reason="not_fenced_history",
                intent=intent,
            )

        from control_plane.disk_store import start_refusal

        # The stopped run's disk is still being pushed, or there is no registry
        # to restore it from: a run placed now would start without it.
        refused = start_refusal(conn, job_id)
        if refused is not None:
            return FreshAttemptResult(
                ok=False, job_id=job_id, status=status, reason=refused, intent=intent
            )

        from control_plane.rate_lock import RateNotAccepted, RateUnavailable, accept_start

        spec = _get(job, "spec", 7)
        try:
            accept_start(
                conn,
                job_id,
                spec if isinstance(spec, dict) else None,
                accept_rate_micros,
                by=accepted_by or created_by,
            )
        except RateNotAccepted as refused:
            return FreshAttemptResult(
                ok=False,
                job_id=job_id,
                status=status,
                reason="rate_not_accepted",
                intent=intent,
                quote=refused.quote.view(),
            )
        except RateUnavailable:
            return FreshAttemptResult(
                ok=False, job_id=job_id, status=status, reason="rate_unavailable", intent=intent
            )

        # Re-admit without sticky lifecycle_intent — a residual
        # resume/restart key would poison the next fenced stop ACK.
        conn.execute(
            """
            UPDATE jobs
               SET status = 'queued',
                   phase = 'pending',
                   desired_state = 'running',
                   queued_at = to_timestamp(%s),
                   host_id = NULL,
                   active_attempt_id = NULL,
                   lifecycle_intent = NULL,
                   schedule_claim_owner = NULL,
                   schedule_claim_token = NULL,
                   schedule_claim_expires_at = NULL,
                   generation = generation + 1,
                   submitted_at = %s,
                   payload = jsonb_set(
                       (COALESCE(payload, '{}'::jsonb)
                            - 'stopped_at'
                            - 'stop_reason'
                            - 'stopping_at'
                            - 'lifecycle_intent'),
                       '{status}',
                       '"queued"'::jsonb,
                       true
                   ) || jsonb_build_object(
                       'resumed_at', %s::float,
                       'resume_kind', %s::text
                   ),
                   version = version + 1,
                   updated_at = clock_timestamp()
             WHERE job_id = %s
            """,
            (now, now, now, intent, job_id),
        )
        log.info(
            "fresh-attempt resume job=%s intent=%s by=%s",
            job_id,
            intent,
            created_by,
        )
        return FreshAttemptResult(ok=True, job_id=job_id, status="queued", intent=intent)

    try:
        return run_transaction(_txn, what=f"fresh_attempt_{intent}")
    except Exception as exc:
        log.warning("fresh-attempt %s failed for %s: %s", intent, job_id, exc)
        return FreshAttemptResult(
            ok=False, job_id=job_id, status="", reason="resume_failed", intent=intent
        )


def request_unplaced_termination(*, job_id: str, created_by: str) -> FencedLifecycleResult:
    """Terminate admitted idle work without claiming a physical worker stop.

    Placement and cancellation serialize on the job lock. Any residual live
    attempt, lease or allocation refuses this path, even if its job pointer
    is missing. State, wallet-hold release and notification intent commit
    together. Worker resources remain owned by the fenced journal.
    """
    from control_plane.outbox import append_event

    def txn(conn: Any) -> FencedLifecycleResult:
        from psycopg.rows import dict_row

        with conn.cursor(row_factory=dict_row) as cursor:
            job = cursor.execute(
                """SELECT job_id,status,phase,active_attempt_id,spec,spec_hash,
                          history_disposition,version,wallet_hold_id
                     FROM jobs WHERE job_id=%s FOR UPDATE""",
                (job_id,),
            ).fetchone()
        status = str(job["status"]) if job else ""

        def refused(reason: str) -> FencedLifecycleResult:
            return FencedLifecycleResult(False, job_id, "terminate", status, reason)

        if job is None:
            return refused("not_found")
        problem = native_admission_problem(job)
        if problem:
            return refused(problem)
        if job["active_attempt_id"]:
            return refused("still_attempt_owned")
        residual = conn.execute(
            """SELECT EXISTS(SELECT 1 FROM job_attempts WHERE job_id=%s
                           AND status IN ('reserved','command_pending','lease_offered',
                                          'lease_claimed','starting','running'))
                   OR EXISTS(SELECT 1 FROM placement_leases WHERE job_id=%s
                             AND status IN ('offered','active'))
                   OR EXISTS(SELECT 1 FROM gpu_device_allocations WHERE job_id=%s
                             AND released_at IS NULL) AS live""",
            (job_id, job_id, job_id),
        ).fetchone()
        if _get(residual, "live", 0):
            return refused("execution_authority_remains")
        if status == "terminated":
            return FencedLifecycleResult(True, job_id, "terminate", status)
        if job["phase"] not in {"pending", "stopped"} or status not in {"queued", "stopped"}:
            return refused("native_attempt_required")
        now = time.time()
        conn.execute(
            """UPDATE wallet_holds SET status='released',released_at=%s,updated_at=%s
                 WHERE job_id=%s AND status='held'""",
            (now, now, job_id),
        )
        if job["wallet_hold_id"]:
            conn.execute(
                """UPDATE wallet_holds SET status='released',released_at=%s,updated_at=%s
                     WHERE hold_id=%s AND job_id=%s AND status='held'""",
                (now, now, job["wallet_hold_id"], job_id),
            )
        conn.execute(
            """UPDATE jobs SET status='terminated',phase='stopped',desired_state='stopped',
                      lifecycle_intent=NULL,wallet_hold_id=NULL,
                      schedule_claim_owner=NULL,schedule_claim_token=NULL,
                      schedule_claim_expires_at=NULL,next_schedule_at=NULL,
                      payload=(payload-'lifecycle_intent') || jsonb_build_object(
                          'status','terminated','terminated_at',%s::float),
                      version=version+1,updated_at=clock_timestamp()
                 WHERE job_id=%s""",
            (now, job_id),
        )
        append_event(
            conn,
            aggregate_type="job",
            aggregate_id=job_id,
            aggregate_version=int(job["version"]) + 1,
            event_type="job.v1.terminated",
            payload={"job_id": job_id, "status": "terminated", "created_by": created_by},
            idempotency_key=f"unplaced_terminate:{job_id}",
        )
        return FencedLifecycleResult(True, job_id, "terminate", "terminated")

    return run_transaction(txn, what="unplaced_termination")


def terminal_job_status_for_stopped_report(
    lifecycle_intent: str | None,
) -> str:
    """Map worker ``stopped`` report → jobs.status using recorded intent."""
    if lifecycle_intent == "terminate":
        return "terminated"
    if lifecycle_intent == "cancel":
        return "cancelled"
    if lifecycle_intent == "restart":
        return "queued"
    return "stopped"
