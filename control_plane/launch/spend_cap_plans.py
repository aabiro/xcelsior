"""An instance's budget: what it has spent, and raising its limit by approval.

:mod:`control_plane.launch.spend_cap` holds the arithmetic; this module reads a
job's live spend and runs the ``extend_spend_cap`` plan, which is the only way a
limit grows. The plan goes through the same approval as a launch: a person on
the approval page, or a spend envelope the person set, and it is executed
exactly once with a wallet hold for the added amount.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from control_plane.db import control_plane_transaction
from control_plane.launch import action_plans as plans_repo
from control_plane.launch import quoting, spend_cap, spend_counters
from control_plane.launch import approval_notice
from money import CURRENCY

_JOB_SQL = """SELECT j.job_id, j.status, j.host_id, j.spec, j.active_attempt_id,
                     COALESCE(j.spec->>'owner', j.spec->>'owner_id', j.owner_id) AS owner,
                     j.payload->>'name' AS name,
                     j.payload->>'stop_reason' AS stop_reason,
                     a.status AS attempt_status
                FROM jobs j LEFT JOIN job_attempts a ON a.attempt_id = j.active_attempt_id
               WHERE j.job_id = %s"""


def _canonical_hash(canonical: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _read_job(conn, job_id: str) -> dict[str, Any] | None:
    from psycopg.rows import dict_row

    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(_JOB_SQL, (job_id,)).fetchone()


def _frozen_hourly_micros(conn, job: dict[str, Any]) -> int:
    """The hourly rate the instance's current run actually pays, in micros.

    From the active attempt's frozen snapshot; before the first run, from
    the rate bound into the stored launch spec. Never today's book: an
    extension buys time at the rate the run is billed, and converting at
    today's rate would either raise an uncaught refusal (the book rose
    above the launch ceiling) or buy less time than the minutes asked for
    (the book fell, while the attempt still pays its frozen rate).
    """
    attempt_id = job.get("active_attempt_id")
    if attempt_id:
        row = conn.execute(
            """SELECT customer_rate_micros, billed_gpu_count
                 FROM job_attempts WHERE attempt_id = %s""",
            (attempt_id,),
        ).fetchone()
        if row:
            rate = row["customer_rate_micros"] if isinstance(row, dict) else row[0]
            count = row["billed_gpu_count"] if isinstance(row, dict) else row[1]
            if rate and count:
                return int(rate) * int(count)
    spec = job.get("spec") or {}
    launch = spec.get("launch_spec")
    launch = launch if isinstance(launch, dict) else {}
    unit = launch.get("max_rate_micros") or spec.get("max_rate_micros")
    count = int(launch.get("num_gpus") or spec.get("num_gpus") or 1)
    return int(unit or 0) * count


def _last_charged_rate_micros(conn, job_id: str) -> int:
    from money import cad_to_micros

    row = conn.execute(
        """SELECT rate_per_hour FROM billing_cycles
            WHERE job_id=%s AND resource_type='gpu' AND status='charged'
            ORDER BY period_end DESC LIMIT 1""",
        (job_id,),
    ).fetchone()
    if not row:
        return 0
    rate = row["rate_per_hour"] if isinstance(row, dict) else row[0]
    return cad_to_micros(float(rate or 0))


def instance_status(job_id: str, *, now: float | None = None) -> dict[str, Any]:
    """The budget of one instance. The caller has already checked ownership."""
    from billing import get_billing_engine
    from db import _get_pg_pool
    from psycopg.rows import dict_row

    now = time.time() if now is None else float(now)
    engine = get_billing_engine()
    launch_spec: dict[str, Any] | None = None
    # The billing pool, with dict rows, as the billing engine's own readers use:
    # the spend computation below is shared with the 30-second sweep.
    with _get_pg_pool().connection() as conn:
        conn.row_factory = dict_row
        job = _read_job(conn, job_id)
        if job is None:
            raise LookupError(job_id)
        launch_cap = spend_cap.launch_cap_of(job.get("spec"))
        extensions = spend_cap.extensions_by_job(conn, [job_id]).get(job_id, 0)
        running = job.get("status") == "running" and job.get("attempt_status") == "running"
        hourly = 0
        spent: int | None = None
        if running:
            try:
                spend = engine.gpu_spend_to_date(conn, job, now=now)
                spent, hourly = int(spend["spent_micros"]), int(spend["hourly_burn_micros"])
            except Exception:
                spent = None
        if spent is None:
            spent = engine.charged_gpu_micros(conn, job_id)
            hourly = _last_charged_rate_micros(conn, job_id)
        launch = (job.get("spec") or {}).get("launch_spec")
        if isinstance(launch, dict):
            launch_spec = dict(launch)
    if launch_cap and not hourly and launch_spec:
        # Never billed yet: the rate it was quoted at. Priced outside the
        # transaction, as quoting requires.
        try:
            hourly = quoting.quote_launch(launch_spec).hourly_burn_micros
        except Exception:
            hourly = 0
    cap = launch_cap + extensions if launch_cap else None
    remaining = max(0, cap - spent) if cap is not None else None
    remaining_seconds = None
    if remaining is not None and hourly > 0:
        usable = max(
            0, remaining - spend_cap.micros_for_seconds(hourly, spend_cap.STOP_MARGIN_SECONDS)
        )
        remaining_seconds = round(usable * 3600 / hourly, 1)
    return {
        "ok": True,
        "job_id": job_id,
        "capped": bool(launch_cap),
        "launch_cap_micros": launch_cap,
        "extensions_micros": extensions,
        "cap_micros": cap,
        "spent_micros": spent,
        "remaining_micros": remaining,
        "hourly_burn_micros": hourly or None,
        "remaining_seconds": remaining_seconds,
        "stop_margin_seconds": spend_cap.STOP_MARGIN_SECONDS,
        "running": running,
        "stopped_at_cap": job.get("stop_reason") == "spend_cap",
    }


def preview_extension(
    job_id: str,
    *,
    principal: Any,
    add_micros: int | None = None,
    add_minutes: int | None = None,
    trace_id: str | None = None,
    quote_id: str | None = None,
    notify_owner: bool = True,
) -> dict[str, Any]:
    """Create the plan that raises an instance's limit. Nothing is applied yet.

    A plan that waits for a person notifies its owner, unless ``notify_owner``
    is false: :func:`extend_now` approves the plan at once for the person who
    is already there.
    """
    from control_plane.launch.service import (
        PlanConflict,
        PlanNotFound,
        decide_approval,
        plan_ttl_sec,
    )

    if (add_micros is None) == (add_minutes is None):
        raise PlanConflict("extension_amount_required", "give add_micros or add_minutes")
    frozen_hourly = 0
    with control_plane_transaction() as conn:
        job = _read_job(conn, job_id)
        if job is not None and add_minutes is not None:
            frozen_hourly = _frozen_hourly_micros(conn, job)
    if job is None or str(job.get("owner") or "") != principal.tenant_id:
        raise PlanNotFound("instance not found")
    if not spend_cap.launch_cap_of(job.get("spec")):
        raise PlanConflict(
            "instance_not_capped",
            "this instance has no spending limit to extend",
        )
    launch_spec = dict((job.get("spec") or {}).get("launch_spec") or {})
    hourly = 0
    if add_minutes is not None:
        hourly = frozen_hourly
        add_micros = spend_cap.cap_from_minutes(hourly, int(add_minutes))
    add = int(add_micros or 0)
    if not 1 <= add <= spend_cap.MAX_SPEND_MICROS:
        raise PlanConflict("extension_out_of_range", "the amount added must be positive")

    # The fields the spend envelope judges travel with the plan, so a standing
    # policy re-checks the same GPU, region and count the instance runs on.
    canonical = {
        "job_id": job_id,
        "add_micros": add,
        "instance_name": str(job.get("name") or launch_spec.get("name") or ""),
        "gpu_model": launch_spec.get("gpu_model") or "",
        "num_gpus": int(launch_spec.get("num_gpus") or 1),
        "region": launch_spec.get("region") or "",
        "encrypted_workspace": bool(launch_spec.get("encrypted_workspace")),
    }
    digest = _canonical_hash(canonical)
    with control_plane_transaction() as conn:
        policy = plans_repo.load_client_policy(
            conn, client_id=principal.client_id, tenant_id=principal.tenant_id
        )
        decision = decide_approval(
            policy,
            canonical,
            estimate_micros=add,
            client_id=principal.client_id,
            tenant_id=principal.tenant_id,
        )
        plan = plans_repo.create_quoted_plan(
            conn,
            action_type=spend_cap.EXTEND_ACTION,
            principal_id=principal.principal_id,
            client_id=principal.client_id,
            tenant_id=principal.tenant_id,
            team_id=principal.team_id,
            canonical_args=canonical,
            canonical_args_hash=digest,
            spec_hash=digest,
            quote_id=quote_id or f"extend:{digest[:20]}",
            pricing_version="extend-v1",
            estimate_micros=add,
            currency=CURRENCY,
            # The amount is the approval; there is no rate to drift.
            price_tolerance_bps=0,
            required_scopes=["instances:operate"],
            approval_mode=decision.approval_mode,
            ttl_sec=plan_ttl_sec(),
            trace_id=trace_id,
        )
    if notify_owner:
        approval_notice.ask_owner(plan)
    plan_id = str(plan["plan_id"])
    return {
        "ok": True,
        "applied": False,
        "preview": True,
        "plan_id": plan_id,
        "status": plan["status"],
        "action_type": spend_cap.EXTEND_ACTION,
        "approval_mode": decision.approval_mode,
        "policy": decision.as_dict(),
        "job_id": job_id,
        "add_micros": add,
        "add_minutes_estimate": (round(add * 60 / hourly, 1) if hourly > 0 else None),
        "expires_at": plan["expires_at"].isoformat(),
        "next_action": "approve" if decision.approval_mode == "human" else "execute",
        "approval_url": (
            f"/dashboard/launch-plans/{plan_id}" if decision.approval_mode == "human" else None
        ),
        "required_scopes": ["instances:operate"],
    }


def execute_extension(plan_id: str, *, principal: Any) -> dict[str, Any]:
    """Apply one approved extension, exactly once, with a hold for the amount."""
    from billing import get_billing_engine
    from money import micros_to_cad
    from control_plane.launch.service import (
        LaunchPlanError,
        PlanConflict,
        PlanNotFound,
        _load_owned_for_update,
    )

    deferred_expired = False
    applied: dict[str, Any] | None = None
    spend_reservation = None
    with control_plane_transaction() as conn:
        try:
            plan = _load_owned_for_update(conn, plan_id, principal)
        except PlanNotFound:
            raise
        if plan["action_type"] != spend_cap.EXTEND_ACTION:
            raise PlanConflict("wrong_action_type", "this plan does not extend a spending limit")
        status = str(plan["status"])
        if status == "succeeded":
            return {**dict(plan.get("idempotent_response") or {}), "idempotent": True}
        if status in ("quoted", "awaiting_approval"):
            raise PlanConflict("plan_not_approved", "plan must be approved before execute")
        if status == "revoked":
            raise PlanConflict("plan_revoked", "a revoked plan cannot be executed")
        if status == "expired":
            raise PlanConflict("plan_expired", "the plan has expired; ask again")
        if status != "approved":
            raise PlanConflict("plan_not_executable", f"a {status} plan cannot be executed")
        if plans_repo.is_expired(plan):
            plans_repo.mark_expired(conn, plan_id)
            deferred_expired = True
        else:
            canonical = dict(plan["canonical_args"])
            if _canonical_hash(canonical) != str(plan["canonical_args_hash"]):
                raise PlanConflict("spec_hash_mismatch", "plan arguments failed integrity check")
            job_id = str(canonical["job_id"])
            job = _read_job(conn, job_id)
            if job is None or str(job.get("owner") or "") != str(plan["tenant_id"]):
                raise PlanNotFound("instance not found")
            if not spend_cap.launch_cap_of(job.get("spec")):
                raise PlanConflict(
                    "instance_not_capped", "this instance has no spending limit to extend"
                )
            add = int(plan["estimate_micros"] or 0)
            tenant_id = str(plan["tenant_id"])
            if plan.get("approval_method") == "standing_policy":
                policy = plans_repo.load_client_policy(
                    conn, client_id=plan.get("client_id"), tenant_id=tenant_id
                )
                if policy:
                    try:
                        spend_reservation = spend_counters.reserve(
                            plan_id=plan_id,
                            client_id=str(plan.get("client_id") or principal.principal_id),
                            tenant_id=tenant_id,
                            amount_micros=add,
                            hourly_limit_micros=policy.get("hourly_spend_max_micros"),
                            daily_limit_micros=policy.get("daily_spend_max_micros"),
                        )
                    except spend_counters.SpendLimitExceeded as exc:
                        raise PlanConflict(f"{exc.window}_spend_limit_exceeded", str(exc)) from exc
                    except spend_counters.SpendCounterUnavailable as exc:
                        raise LaunchPlanError(
                            "spend_counter_unavailable",
                            "distributed spend policy is unavailable; refusing execution",
                            status=503,
                        ) from exc
            hold = get_billing_engine().create_wallet_hold(
                tenant_id,
                micros_to_cad(add),
                idempotency_key=f"plan:{plan_id}",
                job_id=job_id,
                reason="launch",
            )
            if not hold.get("held"):
                if spend_reservation is not None:
                    spend_counters.release(spend_reservation)
                raise LaunchPlanError(
                    "insufficient_funds",
                    "wallet balance minus active holds is below the amount added",
                    status=402,
                )
            response = {
                "ok": True,
                "applied": True,
                "plan_id": plan_id,
                "job_id": job_id,
                "add_micros": add,
            }
            plans_repo.mark_consumed(
                conn,
                plan_id,
                job_id=job_id,
                wallet_hold_id=str(hold["hold_id"]),
                idempotent_response=response,
                idempotency_key=f"plan:{plan_id}",
            )
            applied = response
    if deferred_expired:
        raise PlanConflict("plan_expired", "the plan has expired; ask again")
    assert applied is not None
    return {**applied, "spend_cap": instance_status(applied["job_id"]), "idempotent": False}


def extend_now(
    job_id: str,
    *,
    principal: Any,
    add_micros: int | None = None,
    add_minutes: int | None = None,
    trace_id: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """A person in the dashboard adds budget: preview, approve and apply at once.

    The person's click is the approval, so it is recorded as a human approval
    on a plan like any other; the trail reads the same as an agent's request
    that a person approved. A retried request with the same ``Idempotency-Key``
    returns the first answer instead of adding the amount twice.
    """
    from control_plane.launch.service import approve

    key = (idempotency_key or "").strip()[:128]
    if key:
        with control_plane_transaction() as conn:
            prior = conn.execute(
                """SELECT plan_id FROM action_plans
                    WHERE tenant_id=%s AND action_type=%s AND quote_id=%s
                    ORDER BY created_at DESC LIMIT 1""",
                (principal.tenant_id, spend_cap.EXTEND_ACTION, f"extend-key:{key}"),
            ).fetchone()
        if prior:
            # A dict or a tuple, by the connection's row factory; typed as
            # either, so pyright on CI does not read the dict branch as a tuple.
            row: Any = prior
            plan_id = str(row["plan_id"] if isinstance(row, dict) else row[0])
            return execute_extension(plan_id, principal=principal)

    preview = preview_extension(
        job_id,
        principal=principal,
        add_micros=add_micros,
        add_minutes=add_minutes,
        trace_id=trace_id,
        quote_id=f"extend-key:{key}" if key else None,
        notify_owner=False,
    )
    approve(preview["plan_id"], principal=principal, is_human=True)
    return execute_extension(preview["plan_id"], principal=principal)
