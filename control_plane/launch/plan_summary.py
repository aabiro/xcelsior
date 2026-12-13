"""What a plan is for, in one line, and the list of a workspace's plans.

A plan that needs a person used to be reachable only through the link the agent
sent: nothing listed plans and nothing said one was waiting, so a plan could
expire before its owner knew it existed. The dashboard's list of plans and the
notification that a plan is waiting both say what the plan launches or raises
and for how much, and they say it here, once, so the two cannot describe the
same plan differently.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from control_plane.db import control_plane_transaction
from control_plane.launch import action_plans as plans_repo
from control_plane.launch import quoting, spend_cap
from money import CURRENCY

#: `GET /api/v1/launch-plans?status=…`: the plans waiting for a person, or all.
LIST_STATUSES = ("pending", "all")
DEFAULT_LIST_LIMIT = 20
MAX_LIST_LIMIT = 100

# Longest display name a row or a notification carries; names are the caller's.
_MAX_NAME_CHARS = 120


def approval_url(plan_id: str) -> str:
    """The dashboard page where a person reviews and approves one plan."""
    return f"/dashboard/launch-plans/{plan_id}"


def _text(value: Any) -> str:
    return (
        str(value).strip() if isinstance(value, (str, int)) and not isinstance(value, bool) else ""
    )


def _count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def display_name(action_type: str, canonical: Mapping[str, Any] | None) -> str:
    """The instance, GPU and count a plan launches, or the instance it raises.

    Built only from naming fields, never from the rest of the canonical args,
    which can hold an init script or encrypted environment.
    """
    args = canonical if isinstance(canonical, Mapping) else {}
    if action_type == spend_cap.EXTEND_ACTION:
        return (_text(args.get("instance_name")) or _text(args.get("job_id")))[:_MAX_NAME_CHARS]
    name = next(
        (
            _text(args.get(key))
            for key in ("name", "endpoint_name", "instance_name", "host_id", "model_ref")
            if _text(args.get(key))
        ),
        "",
    )
    gpu = next(
        (
            _text(args.get(key))
            for key in ("gpu_model", "gpu_tier", "gpu_type")
            if _text(args.get(key))
        ),
        "",
    )
    hardware = ""
    if gpu:
        per_unit = _count(args.get("num_gpus")) or _count(args.get("gpu_count")) or 1
        hardware = f"{per_unit}× {gpu}"
        members = _count(args.get("count")) if action_type == "create_image_sweep" else None
        if members:
            hardware = f"{members} × {hardware}"
    return (" · ".join(part for part in (name, hardware) if part) or action_type)[:_MAX_NAME_CHARS]


def plan_spend_cap(plan: Mapping[str, Any]) -> dict[str, Any] | None:
    """A launch plan's spending limit, as the single-plan read states it.

    An instance launch has one limit. A sweep's limit applies to each of its
    instances, so it also says how many there are and what they may spend in
    all, which is the plan's estimate.
    """
    action_type = plan.get("action_type")
    if action_type not in ("create_instance", "create_image_sweep"):
        return None
    canonical = plan.get("canonical_args")
    args = canonical if isinstance(canonical, Mapping) else {}
    cap = args.get("max_spend_micros")
    described = spend_cap.describe(
        cap if isinstance(cap, int) and not isinstance(cap, bool) else None,
        quoting.hourly_micros_from_version(plan.get("pricing_version")) or 0,
    )
    if described is None or action_type == "create_instance":
        return described
    members = _count(args.get("count")) or 1
    return {
        **described,
        "members": members,
        "total_max_spend_micros": described["max_spend_micros"] * members,
    }


def _iso(value: Any) -> str | None:
    return value.isoformat() if hasattr(value, "isoformat") else None


def summarize(plan: Mapping[str, Any]) -> dict[str, Any]:
    """One row of the list: what the plan is for, for how much, and where to decide it."""
    action_type = str(plan.get("action_type") or "")
    canonical = plan.get("canonical_args")
    args = canonical if isinstance(canonical, Mapping) else {}
    plan_id = str(plan["plan_id"])
    # The instance an extension raises; the instance a finished launch made.
    job_id = _text(args.get("job_id")) if action_type == spend_cap.EXTEND_ACTION else None
    lapsed = bool(plan.get("lapsed"))
    decided_at = plan.get("revoked_at") or plan.get("approved_at")
    if decided_at is None and (lapsed or plan.get("status") == "expired"):
        decided_at = plan.get("expires_at")
    return {
        "plan_id": plan_id,
        "action_type": action_type,
        "status": plan.get("status"),
        "approval_mode": plan.get("approval_mode"),
        "estimate_micros": int(plan.get("estimate_micros") or 0),
        "currency": plan.get("currency") or CURRENCY,
        "spend_cap": plan_spend_cap(plan),
        "display_name": display_name(action_type, args),
        "job_id": job_id or plan.get("job_id"),
        "needs_person": bool(plan.get("needs_person")),
        "expired": lapsed or plan.get("status") == "expired",
        "created_at": _iso(plan.get("created_at")),
        "expires_at": _iso(plan.get("expires_at")),
        "decided_at": _iso(decided_at),
        "approval_url": approval_url(plan_id),
    }


def list_owned_plans(
    principal: Any,
    *,
    status: str = "all",
    limit: int = DEFAULT_LIST_LIMIT,
    readable_scopes: list[str] | None = None,
    unscoped_readable: bool = True,
) -> dict[str, Any]:
    """The principal's tenant's plans, newest first; ``pending`` keeps those waiting.

    The tenant is the boundary, as for one plan (`service.get_owned_plan`):
    another workspace's plans are never listed. ``readable_scopes`` narrows a
    scoped credential's list to the plans it could read one at a time.
    """
    if status not in LIST_STATUSES:
        raise ValueError(f"status must be one of {', '.join(LIST_STATUSES)}")
    bounded = max(1, min(int(limit), MAX_LIST_LIMIT))
    with control_plane_transaction() as conn:
        rows = plans_repo.list_tenant_plans(
            conn,
            principal.tenant_id,
            limit=bounded,
            waiting_for_person=status == "pending",
            readable_scopes=readable_scopes,
            unscoped_readable=unscoped_readable,
        )
    return {"ok": True, "status": status, "plans": [summarize(row) for row in rows]}
