"""Versioned launch-plan API (Track B B2, blueprint §14, §18).

The `/api/v1/launch-plans` surface: preview (§14.1), approve/revoke (§14.2),
and execute (§14.3). Every launch surface funnels through the same
`control_plane.launch.service`, so MCP, dashboard, and REST submit
byte-identical canonical specs and share one approval/idempotency authority.

Principal resolution is here (transport concern); the service receives an
already-resolved :class:`Principal` and never touches request headers.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response

from pydantic import BaseModel, Field, SecretStr
from pydantic.json_schema import SkipJsonSchema

from control_plane.launch.plan_summary import (
    DEFAULT_LIST_LIMIT,
    MAX_LIST_LIMIT,
    display_name,
    list_owned_plans,
)
from control_plane.launch.service import (
    MAX_LAUNCH_PASSPHRASE,
    MIN_LAUNCH_PASSPHRASE,
    LaunchPlanError,
    LaunchUnlock,
    PlanConflict,
    Principal,
    approve,
    execute,
    get_owned_plan,
    launch_generation,
    preview,
    require_launch_proof,
    revoke,
    update_launch_passphrase,
    verify_launch_passphrase,
)
from routes._deps import (
    _canonical_owner_id,
    _effective_billing_customer_id,
    _require_auth,
    _require_scope,
    _require_team_instance_write,
    _user_team_id,
    effective_scopes,
)
from routes.instances import JobIn
from routes.problem import ProblemException, problem_response
from money import CURRENCY

log = logging.getLogger("xcelsior")

router = APIRouter(tags=["Launch plans"])


def _request_trace_id(request: Request) -> str | None:
    """Return a valid non-zero W3C trace id from the inbound request."""
    parts = request.headers.get("traceparent", "").split("-")
    if len(parts) != 4 or len(parts[1]) != 32:
        return None
    try:
        int(parts[1], 16)
    except ValueError:
        return None
    return parts[1].lower() if parts[1] != "0" * 32 else None


def _is_human(user: dict) -> bool:
    """Interactive humans only — no agent credential is ever a human approver.

    This used to test only `auth_type != "client_credentials"`, so an agent key
    or an MCP connector token counted as a person: an agent could prepare a
    plan, approve it here itself, and execute it, and "approval" meant nothing.
    `_is_interactive_human` refuses every machine and delegated credential;
    only a person in the dashboard approves.
    """
    from routes._deps import _is_interactive_human

    return _is_interactive_human(user)


def _resolve_principal(request: Request) -> tuple[dict, Principal]:
    """Authenticate and resolve who is acting, in which tenant.

    Tenant is the effective billing customer — the same identity the wallet
    hold is created under (execute, B2.5) — so a plan and the funds it later
    reserves can never belong to different tenants.
    """
    user = _require_auth(request)
    principal = Principal(
        principal_id=_canonical_owner_id(user),
        tenant_id=_effective_billing_customer_id(user),
        client_id=user.get("client_id"),
        team_id=_user_team_id(user),
        scopes=tuple(user.get("scopes") or ()),
    )
    return user, principal


@router.post("/api/v1/placements/simulate")
def api_simulate_placement(j: JobIn, request: Request):
    """§18 placement feasibility for a spec — read-only.

    Reuses the launch service's snapshot + Stage-C filter simulation: it creates
    no plan, no attempt, no allocation, and no lease. Answers "could this be
    placed right now, and if not, why".
    """
    from control_plane.launch.canonicalize import canonicalize, spec_hash
    from control_plane.launch.service import simulate_placement
    from control_plane.launch.validation import validate_canonical_spec

    user, _ = _resolve_principal(request)
    _require_scope(user, "instances:read")
    spec = canonicalize(j.model_dump())
    problems = validate_canonical_spec(spec)
    if problems:
        return problem_response(
            status=422,
            code="invalid_spec",
            detail="the launch spec failed validation",
            errors=[p.as_dict() for p in problems],
        )
    return {
        "ok": True,
        "spec_hash": spec_hash(spec),
        "availability": simulate_placement(spec),
    }


class PlacementPreferenceIn(BaseModel):
    """A stated placement preference: constraints on which hosts may run a job.

    Deliberately **not** part of `JobIn`. The spec is what to run; this is which
    host may run it. Folding it into the spec would put it inside `canonicalize`
    and `spec_hash`, so two identical workloads asking for different reliability
    would hash differently and an approval could not be matched to a rerun.
    """

    min_uptime_pct: float | None = Field(default=None, ge=0, le=100)
    min_tier: str | None = Field(default=None, max_length=32)
    require_verified: bool = False


class PlacementEvaluationIn(BaseModel):
    spec: JobIn
    preference: PlacementPreferenceIn


@router.post("/api/v1/placements/evaluate")
def api_evaluate_placement(body: PlacementEvaluationIn, request: Request):
    """What this preference would place on, or why it refuses — read-only.

    Separate from `/placements/simulate` on purpose. That route answers "is
    there *an* eligible host", and its `feasible` flag has one meaning. A
    constrained request has a second, independent answer — the constraint was
    or was not satisfiable — and overloading one boolean with both is how a
    refusal comes to read as an outage.

    **A refusal is a 200.** The caller asked what would happen and is being
    told, with the number that failed attached so the trade-off can be
    rendered before anything is committed. An HTTP error would say the request
    was wrong; the request was fine and the fleet could not satisfy it.
    """
    from control_plane.db import control_plane_transaction
    from control_plane.launch.canonicalize import canonicalize, spec_hash
    from control_plane.launch.service import simulate_placement
    from control_plane.launch.validation import validate_canonical_spec
    from control_plane.scheduler.constrained_placement import (
        evaluate_preference,
        record_decision,
    )
    from control_plane.scheduler.filters import FilterContext, filter_hosts
    from control_plane.scheduler.preference import PlacementPreference
    from control_plane.scheduler.snapshot import take_snapshot

    user, principal = _resolve_principal(request)
    _require_scope(user, "instances:read")

    spec = canonicalize(body.spec.model_dump())
    problems = validate_canonical_spec(spec)
    if problems:
        return problem_response(
            status=422,
            code="invalid_spec",
            detail="the launch spec failed validation",
            errors=[p.as_dict() for p in problems],
        )

    preference = PlacementPreference(
        min_uptime_pct=body.preference.min_uptime_pct,
        min_tier=body.preference.min_tier,
        require_verified=body.preference.require_verified,
    )

    job = {
        "gpu_model": spec.get("gpu_model"),
        "num_gpus": spec.get("num_gpus"),
        "vram_needed_gb": spec.get("vram_needed_gb"),
        "region": spec.get("region"),
    }

    # One transaction for the snapshot, the hard filter and the evidence read,
    # so the decision is made over a single consistent picture of the fleet
    # rather than three that drifted between statements. `take_snapshot` sets
    # REPEATABLE READ and must therefore be the first statement on this
    # connection.
    with control_plane_transaction() as conn:
        snapshot = take_snapshot(conn)
        eligible, _rejections = filter_hosts(
            job, snapshot.hosts, FilterContext(stale_host_ids=snapshot.stale_host_ids)
        )
        decision, candidates = evaluate_preference(conn, eligible, preference)

    # Recorded **after** the read transaction closes, on purpose. The record
    # takes its own connection, and taking a second one while still holding the
    # snapshot's would tie up two pool slots per request for as long as the
    # decision takes — a pool-exhaustion shape under load. The read is already
    # finished; nothing is gained by holding it.
    decision_id = record_decision(decision, candidates, preference, tenant_id=principal.tenant_id)

    return {
        "ok": True,
        "spec_hash": spec_hash(spec),
        "availability": simulate_placement(spec),
        "preference": decision.as_dict(),
        # None when the trail could not be written. Surfaced rather than hidden:
        # a caller told its decision was recorded, when it was not, would go
        # looking for a row that does not exist.
        "decision_id": decision_id,
    }


def _plan_refusal_response(result: dict):
    """The HTTP shape of a preview/quote refusal.

    A rate that rose above the rate shown is a conflict the caller resolves
    by confirming the new rate, not a malformed spec: it answers 409
    ``rate_above_max`` with the new rate attached, as documented. Every
    other problem is a validation failure: 422 ``invalid_spec``.
    """
    problems = result.get("problems") or []
    for problem in problems:
        if isinstance(problem, dict) and problem.get("code") == "rate_above_max":
            return problem_response(
                status=409,
                code="rate_above_max",
                detail=(
                    "today's rate is above the rate shown; " "confirm the new rate to continue"
                ),
                errors=problems,
                extra={"rate_micros": problem.get("rate_micros")},
            )
    return problem_response(
        status=422,
        code="invalid_spec",
        detail="the launch spec failed validation",
        errors=problems,
    )


@router.post("/api/v1/launch-plans")
def api_create_launch_plan(j: JobIn, request: Request):
    """§14.1 preview. Creates an action plan; no attempt/allocation/lease/hold/job.

    Returns the plan id, versioned estimate, current placement availability,
    expiry, approval mode, and the next action. A confirmed launch happens
    only after approval, through the execute endpoint (B2.5).
    """
    user, principal = _resolve_principal(request)
    _require_scope(user, "instances:write")
    if not _is_human(user) and j.max_spend_micros is None and j.max_runtime_minutes is None:
        # An agent's launch states its limit, or it is not prepared: a plan
        # without one authorizes spend with no end, which is what an agent
        # once described to a person as "a ten-minute smoke test". A person in
        # the dashboard may still launch without one.
        return problem_response(
            status=422,
            code="spend_limit_required",
            detail=(
                "an agent's launch needs a spending limit: give max_runtime_minutes "
                "or max_spend_micros"
            ),
            errors=[
                {
                    "code": "spend_limit_required",
                    "detail": "give max_runtime_minutes or max_spend_micros",
                    "field": "max_spend_micros",
                }
            ],
        )
    result = preview(
        j.model_dump(),
        principal=principal,
        trace_id=_request_trace_id(request),
    )
    if not result.get("ok"):
        # Structurally invalid spec — surface every problem at once as RFC 9457
        # field errors, and persist no plan.
        return _plan_refusal_response(result)
    return result


@router.post("/api/v1/launch-plans/quote")
def api_quote_launch_plan(j: JobIn, request: Request):
    """What a preview would answer, and nothing persisted.

    The estimate, the placement check, and the approval this credential's spend
    envelope would give the launch right now (`approval_mode` is
    `standing_policy` when it would approve itself), with no plan created.
    `terraform plan` calls this so a plan run, which may be speculative, never
    leaves an approval waiting in someone's dashboard.
    """
    from control_plane.launch.service import quote

    user, principal = _resolve_principal(request)
    _require_scope(user, "instances:read")
    result = quote(j.model_dump(), principal=principal)
    if not result.get("ok"):
        return _plan_refusal_response(result)
    return result


#: The read scope that lets a client-credentials token read a plan requiring the
#: write scope. Shared by the single-plan read and the list.
_PLAN_READ_EQUIVALENTS = {
    "instances:operate": "instances:read",
    "inference:write": "inference:read",
    "hosts:evict": "hosts:read",
}


def _plans_readable_by(user: dict) -> tuple[list[str] | None, bool]:
    """Which plans the single-plan read would answer for this caller.

    The list applies the read's check to every row instead of refusing the
    whole list: ``(None, True)`` when the caller reads every plan in its
    tenant, else the required scopes a plan must carry one of, and whether a
    plan that requires none is readable. A client-credentials token reads a plan
    when it holds one of the plan's scopes or that scope's read equivalent; a
    plan that requires none takes `instances:read`; a token from before scopes
    were recorded is not narrowed. Every other caller reads every plan.
    """
    if str(user.get("grant_type", "")) != "client_credentials" or not user.get("scopes"):
        return None, True
    held = effective_scopes(user.get("scopes"))
    readable = held | {scope for scope, read in _PLAN_READ_EQUIVALENTS.items() if read in held}
    return sorted(readable), "instances:read" in held


@router.get("/api/v1/launch-plans")
def api_list_launch_plans(
    request: Request,
    status: Literal["pending", "all"] = "all",
    limit: int = Query(DEFAULT_LIST_LIMIT, ge=1, le=MAX_LIST_LIMIT),
):
    """The caller's workspace's plans, newest first; `status=pending` keeps the waiting ones.

    A pending plan needs a person: it requires human approval, nobody has
    approved or revoked it, and it has not expired. Each row says what the plan
    launches or raises (`display_name`), its amount (`estimate_micros`) and, for
    an instance launch or a sweep, its spending limit (`spend_cap`, per instance
    for a sweep), when it expires, and the dashboard page where it is approved
    (`approval_url`).

    The same rules as reading one plan: the tenant is the boundary, and a
    client-credentials token lists only the plans it could read one at a time.
    """
    user, principal = _resolve_principal(request)
    readable, unscoped_readable = _plans_readable_by(user)
    return list_owned_plans(
        principal,
        status=status,
        limit=limit,
        readable_scopes=readable,
        unscoped_readable=unscoped_readable,
    )


@router.get("/api/v1/launch-plans/{plan_id}")
def api_get_launch_plan(
    plan_id: str, request: Request, response: Response, review_input: bool = False
):
    """Return action status only to its tenant; foreign ids remain not-found."""
    user, principal = _resolve_principal(request)
    human = _is_human(user)
    result = get_owned_plan(plan_id, principal=principal, review_human_input=review_input and human)
    if result["plan"].get("passphrase_required"):
        response.headers["Cache-Control"] = "private, no-store"
        if not human:
            result["plan"].pop("launch_revision", None)
    if "inference_request" in result["plan"]:
        _require_scope(user, "inference:write")
        _require_team_instance_write(user)
        response.headers["Cache-Control"] = "private, no-store"
    if str(user.get("grant_type", "")) == "client_credentials":
        # Through `IMPLIED_SCOPES`, so a `billing:write` credential can read
        # the auto-top-up plans that now record `billing:topup`.
        held = effective_scopes(user.get("scopes"))
        required = set(result["plan"].get("required_scopes") or ())
        read_equivalents = _PLAN_READ_EQUIVALENTS
        accepted = required | {read_equivalents[s] for s in required if s in read_equivalents}
        if not held.intersection(accepted):
            _require_scope(user, next(iter(accepted), "instances:read"))
    from oauth_service import agent_watching_plan, note_agent_read_plan

    if human:
        # Whether the agent is still waiting on this plan, so the page says
        # either that it starts it now or that the person has to tell it.
        result["agent_listening"] = agent_watching_plan(plan_id)
    else:
        note_agent_read_plan(plan_id)
    return result


def _protection_owner(request: Request) -> str:
    from routes._deps import _require_person_present, _require_team_billing_write

    user = _require_person_present(request)
    tenant_id = _effective_billing_customer_id(user)
    _require_team_billing_write(user, tenant_id)
    if not tenant_id:
        raise HTTPException(403, "Choose a billing workspace.")
    return tenant_id


def _protection_view(enabled: bool) -> dict:
    return {
        "enabled": enabled,
        "min_length": MIN_LAUNCH_PASSPHRASE,
        "max_length": MAX_LAUNCH_PASSPHRASE,
    }


@router.get("/api/v1/launch-protection")
def api_launch_protection(request: Request, response: Response):
    """Whether launches need the passphrase. A person signed in with billing access only; agent tokens are refused."""
    from control_plane.db import control_plane_transaction

    tenant_id = _protection_owner(request)
    response.headers["Cache-Control"] = "private, no-store"
    with control_plane_transaction() as conn:
        return _protection_view(bool(launch_generation(conn, tenant_id)))


class LaunchProtectionIn(BaseModel):
    enabled: bool
    current_passphrase: SecretStr | None = Field(default=None, repr=False, exclude=True)
    new_passphrase: SecretStr | None = Field(default=None, repr=False, exclude=True)


@router.put("/api/v1/launch-protection")
def api_update_launch_protection(request: Request, body: LaunchProtectionIn, response: Response):
    """The old passphrase is required to rotate or switch protection off."""
    from routes._deps import _check_auth_rate_limit

    tenant_id = _protection_owner(request)
    _check_auth_rate_limit(request)
    current = body.current_passphrase.get_secret_value() if body.current_passphrase else ""
    replacement = body.new_passphrase.get_secret_value() if body.new_passphrase else None
    if (body.enabled != (replacement is not None)) or len(current) > MAX_LAUNCH_PASSPHRASE:
        raise HTTPException(422, "Check the passphrase fields.")
    enabled = update_launch_passphrase(tenant_id, current, replacement=replacement)
    response.headers["Cache-Control"] = "private, no-store"
    return _protection_view(enabled)


def _approve_or_start(
    user: dict,
    principal: Principal,
    plan: dict,
    *,
    expected_version: int | None,
    unlock_requested: bool,
    revision: str,
    secret: str,
) -> dict:
    """Only an explicit, private unlock can continue straight to spending."""
    from routes._deps import _person_is_present

    plan_id = str(plan["plan_id"])
    if not unlock_requested:
        if plan.get("passphrase_required") and plan["status"] in _WAITING:
            raise PlanConflict("unlock_required", "Open this plan on Xcelsior to unlock and start.")
        return approve(
            plan_id,
            principal=principal,
            is_human=_is_human(user),
            expected_version=expected_version,
        )

    if not _person_is_present(user):
        raise HTTPException(403, "Open this plan in a signed-in Xcelsior session.")
    _require_scope(user, "instances:write")
    _require_team_instance_write(user)
    if plan["action_type"] not in ("create_instance", "create_image_sweep"):
        raise PlanConflict("unsupported_launch", "This kind of plan cannot be started here.")
    if plan["status"] in ("succeeded", "executing"):
        return {"ok": True, "idempotent": True}
    if (
        not plan.get("passphrase_required")
        or plan["status"] not in _WAITING
        or expected_version != plan["version"]
        or not revision
        or revision != plan.get("launch_revision")
    ):
        raise PlanConflict("launch_changed", "This launch changed. Review the current plan.")
    if _seconds_left(plan) <= 0:
        raise PlanConflict("plan_expired", "This quote expired. Prepare a new plan.")
    if not secret or len(secret) > MAX_LAUNCH_PASSPHRASE:
        raise HTTPException(403, "Enter the launch passphrase on Xcelsior.")
    from abuse_policy import account_suspended

    if account_suspended(user):
        raise HTTPException(403, "Account is suspended by security policy")
    unlock = LaunchUnlock(revision, verify_launch_passphrase(principal.tenant_id, plan_id, secret))
    if plan["action_type"] == "create_image_sweep":
        from routes.instances import _execute_image_sweep_plan

        result = _execute_image_sweep_plan(plan_id, user, unlock=unlock)
    else:
        result = execute(plan_id, principal=principal, unlock=unlock)
    # Preserve the response contract. The submitted job or sweep is available
    # through the same plan read, even when the chat has disconnected.
    return {"ok": True, "idempotent": bool(result.get("idempotent"))}


class LaunchPlanApproveIn(BaseModel):
    # Browser only. Keep it out of generated SDKs, tool inputs and serialization.
    launch_passphrase: SkipJsonSchema[SecretStr | None] = Field(
        default=None, repr=False, exclude=True
    )
    launch_revision: SkipJsonSchema[str | None] = Field(default=None, exclude=True, max_length=64)
    # `confirm` is intent only and never constitutes approval (§14.2); it is
    # accepted for client symmetry and deliberately ignored here.
    confirm: bool = False
    expected_version: int | None = Field(default=None, ge=1)
    confirmation: str | None = Field(default=None, max_length=32)


@router.post("/api/v1/launch-plans/{plan_id}/approve")
def api_approve_launch_plan(
    plan_id: str, request: Request, body: LaunchPlanApproveIn | None = None
):
    """§14.2 approval. A protected launch requires the saved passphrase even within a standing limit."""
    if body and body.confirmation == "unlock_and_start":
        # Require an actual session, including when anonymous reads are enabled.
        from routes._deps import _require_person_present

        _require_person_present(request)
    user, principal = _resolve_principal(request)
    plan_view = get_owned_plan(plan_id, principal=principal)["plan"]
    required_scopes = list(plan_view.get("required_scopes") or ["instances:write"])
    _require_scope(user, *required_scopes)
    if plan_view.get("action_type") == "run_serverless_job":
        _require_team_instance_write(user)
    # LaunchPlanError propagates to the app-level RFC 9457 handler (B2.8).
    result = _approve_or_start(
        user,
        principal,
        plan_view,
        expected_version=body.expected_version if body else None,
        unlock_requested=bool(body and body.confirmation == "unlock_and_start"),
        revision=(body.launch_revision or "") if body else "",
        secret=body.launch_passphrase.get_secret_value() if body and body.launch_passphrase else "",
    )
    # Same plan shape as the GET. The approval screen renders this response,
    # and the short shape had no canonical_spec, so approval ended on the
    # dashboard error page.
    full = get_owned_plan(plan_id, principal=principal)["plan"]
    return {**result, "plan": {**full, **result.get("plan", {})}}


class LaunchPlanRevokeIn(BaseModel):
    reason: str = ""


@router.post("/api/v1/launch-plans/{plan_id}/revoke")
def api_revoke_launch_plan(plan_id: str, request: Request, body: LaunchPlanRevokeIn | None = None):
    """§14.2 revoke — idempotent; a consumed or terminal plan cannot be revoked."""
    user, principal = _resolve_principal(request)
    plan_view = get_owned_plan(plan_id, principal=principal)["plan"]
    _require_scope(user, *list(plan_view.get("required_scopes") or ["instances:write"]))
    return revoke(plan_id, principal=principal, reason=(body.reason if body else ""))


_WAITING = ("quoted", "awaiting_approval")


def _seconds_left(plan: dict) -> float:
    raw = plan.get("expires_at")
    try:
        expires = datetime.fromisoformat(str(raw))
    except ValueError:
        return 0.0
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    return expires.timestamp() - datetime.now(timezone.utc).timestamp()


def _cad(micros: int) -> str:
    text = f"{micros / 1_000_000:.6f}".rstrip("0")
    whole, _, cents = text.partition(".")
    return f"CA${whole}.{cents.ljust(2, '0')}"


def launch_plan_summary(plan: dict) -> str:
    """One line a person approves: what starts, at most how much, about how long."""
    spec = plan.get("canonical_spec") or {}
    what = display_name(str(plan.get("action_type") or ""), spec)
    cap = plan.get("spend_cap") or {}
    parts = [what]
    if cap.get("max_spend_micros"):
        total = cap.get("total_max_spend_micros") or cap["max_spend_micros"]
        limit = f"at most {_cad(int(total))}"
        if cap.get("members", 1) > 1:
            limit += f" total ({_cad(int(cap['max_spend_micros']))} per instance)"
        hourly = cap.get("hourly_burn_micros")
        if hourly:
            per = " per instance" if cap.get("members", 1) > 1 else ""
            limit += f" at {_cad(int(hourly))}/hr{per}"
        minutes = cap.get("runway_minutes")
        if isinstance(minutes, (int, float)) and minutes > 0:
            limit += (
                f", about {round(minutes)} min" if minutes < 90 else f", about {minutes / 60:.1f} h"
            )
        parts.append(limit)
    elif plan.get("estimate_micros"):
        parts.append(f"{_cad(int(plan['estimate_micros']))} for the first hour, no spending limit")
    return ", ".join(parts)


@router.post("/api/v1/launch-plans/{plan_id}/approval-challenge")
def api_launch_plan_approval_challenge(plan_id: str, request: Request):
    """Have the chat app's own sign-in window ask for this plan's approval.

    For chat apps that cannot show an approval link and wait (ChatGPT). The
    MCP server calls this, then answers the tool call with an
    `insufficient_scope` challenge; the app reopens its Xcelsior sign-in, which
    shows this plan to approve or decline, and hands back to the chat. Nothing
    here approves anything: only the person in that window can.
    """
    user, principal = _resolve_principal(request)
    _require_scope(user, "instances:write")
    from routes._deps import _is_delegated_connector_token

    client_id = str(user.get("client_id") or "").strip()
    if not client_id or not _is_delegated_connector_token(user):
        return problem_response(
            status=409,
            code="no_sign_in_window",
            detail="only an app that signed in with OAuth has a sign-in window to ask in",
        )
    plan = get_owned_plan(plan_id, principal=principal)["plan"]
    if plan.get("action_type") not in ("create_instance", "create_image_sweep"):
        return problem_response(
            status=409,
            code="wrong_action_type",
            detail="only an instance launch is approved in the sign-in window",
        )
    status = str(plan.get("status") or "")
    if status not in _WAITING:
        return problem_response(
            status=409, code="plan_not_waiting", detail=f"the plan is {status}, not waiting"
        )
    left = _seconds_left(plan)
    if left <= 0:
        return problem_response(
            status=409, code="plan_expired", detail="the plan expired before it was approved"
        )
    from oauth_service import remember_launch_approval

    if not remember_launch_approval(
        principal.principal_id,
        client_id,
        plan_id,
        ttl=int(left),
        protected=bool(plan.get("passphrase_required")),
    ):
        return problem_response(
            status=409,
            code="launch_prompt_pending",
            detail="Use the original plan in Xcelsior. Do not open another sign-in window.",
        )
    return {
        "ok": True,
        "plan_id": plan_id,
        "expires_at": plan.get("expires_at"),
        "summary": launch_plan_summary(plan),
        "passphrase_required": bool(plan.get("passphrase_required")),
    }


def launch_plan_awaiting_person(request: Request, client_id: str) -> dict | None:
    """The plan this person's app asked them to approve in its sign-in window.

    Read as the signed-in person, so only their own tenant's plan can appear,
    and only while it still waits for a decision.
    """
    from oauth_service import forget_launch_approval, pending_launch_approval

    # Every sign-in passes through here; none may fail because of it.
    try:
        _user, principal = _resolve_principal(request)
        plan_id = pending_launch_approval(principal.principal_id, client_id)
        if not plan_id:
            return None
        try:
            plan = get_owned_plan(plan_id, principal=principal)["plan"]
        except LaunchPlanError:
            forget_launch_approval(principal.principal_id, client_id)
            return None
        if str(plan.get("status") or "") not in _WAITING or _seconds_left(plan) <= 0:
            forget_launch_approval(principal.principal_id, client_id)
            return None
        return {**plan, "summary": launch_plan_summary(plan)}
    except Exception as exc:  # noqa: BLE001 - an ordinary sign-in goes on
        log.warning("launch approval lookup skipped: %s", exc)
        return None


def decide_launch_plan_in_person(
    request: Request,
    plan_id: str,
    client_id: str,
    *,
    approved: bool,
    launch_passphrase: str = "",
    launch_revision: str = "",
    launch_version: int | None = None,
) -> dict:
    """Approve or decline a plan for the person at this request. Never raises.

    The sign-in still completes either way, so the chat app gets its
    connection back and its retried tool call says what the person chose.
    """
    from oauth_service import forget_launch_approval, pending_launch_approval

    try:
        user, principal = _resolve_principal(request)
        if pending_launch_approval(principal.principal_id, client_id) != plan_id:
            raise PlanConflict("launch_changed", "Open the original plan in Xcelsior.")
        forget_launch_approval(principal.principal_id, client_id)
        plan = get_owned_plan(plan_id, principal=principal)["plan"]
        _require_scope(user, *list(plan.get("required_scopes") or ["instances:write"]))
        if approved:
            _approve_or_start(
                user,
                principal,
                plan,
                expected_version=launch_version,
                unlock_requested=bool(launch_revision),
                revision=launch_revision,
                secret=launch_passphrase,
            )
            result = get_owned_plan(plan_id, principal=principal)
        else:
            result = revoke(
                plan_id, principal=principal, reason="declined in the chat app's sign-in window"
            )
        return {"ok": True, "status": result["plan"]["status"]}
    except LaunchPlanError as exc:
        return {"ok": False, "code": exc.code, "detail": exc.detail}
    except HTTPException as exc:
        return {"ok": False, "code": "forbidden", "detail": str(exc.detail)}
    except Exception:  # preserve sign-in without logging request data or retrying a launch
        log.error("Could not determine launch outcome for plan %s", plan_id)
        return {"ok": False, "code": "launch_outcome_unknown"}


class LaunchPlanExecuteIn(BaseModel):
    # `confirm` expresses intent; approval is what authorizes (§14.2). Accepted
    # for client symmetry with create_instance's two-step flow.
    confirm: bool = False


@router.post("/api/v1/launch-plans/{plan_id}/execute")
def api_execute_launch_plan(
    plan_id: str, request: Request, body: LaunchPlanExecuteIn | None = None
):
    """§14.3 execute. Exactly-once; a price move beyond tolerance is 409 quote_changed."""
    user, principal = _resolve_principal(request)
    _require_scope(user, "instances:write")
    from control_plane.launch.spend_cap import EXTEND_ACTION

    if get_owned_plan(plan_id, principal=principal)["plan"].get("action_type") == EXTEND_ACTION:
        # Raising an instance's spending limit is executed like a launch: the
        # agent that asked executes the plan the person approved.
        from control_plane.launch.spend_cap_plans import execute_extension

        return execute_extension(plan_id, principal=principal)
    # LaunchPlanError propagates to the app-level RFC 9457 handler (B2.8).
    result = execute(plan_id, principal=principal)
    if not result.get("ok") and result.get("code") == "quote_changed":
        # The approved price no longer holds; the caller must approve the
        # replacement plan (§15.4). Never a silent charge at the new price —
        # the replacement is carried as an RFC 9457 extension member.
        return problem_response(
            status=409,
            code="quote_changed",
            detail=result.get("detail", "the price moved beyond the approved tolerance"),
            extra={"replacement_plan": result.get("replacement_plan")},
        )
    return result


# ── P4 pipelines: one approval for a dependency graph ────────────────


class PipelineStageIn(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    action_type: str = Field(min_length=1, max_length=64)
    on_failure: str = Field(default="halt", max_length=16)
    max_attempts: int = Field(default=1, ge=1, le=10)
    estimate_micros: int = Field(default=0, ge=0)
    args: dict = Field(default_factory=dict)


class PipelineIn(BaseModel):
    name: str = Field(default="pipeline", max_length=120)
    stages: list[PipelineStageIn] = Field(min_length=1, max_length=20)


@router.post("/api/v1/pipelines")
def api_create_pipeline(body: PipelineIn, request: Request):
    """Quote a dependency graph and persist it as one approvable plan.

    Gate P4's "one approval, three stages". The graph lives in the plan's
    canonical args, so the existing `canonical_args_hash` check is what makes
    the approved graph server-bound — editing any stage afterwards invalidates
    it without a mechanism written for this phase.

    **The plan requires the union of its stages' scopes.** Approving
    `train → serve` on `instances:operate` alone would let the serve stage run
    without `inference:write`; one approval silently widening authority is the
    failure this phase could introduce if scopes came from the first stage.

    `approval_mode` is `"human"` and not the spend policy's decision. A standing
    policy pre-authorises spending inside ceilings; letting it approve a graph
    that sets its own ceiling is circular — the same reasoning that fixed
    `configure_auto_topup` to human-only.
    """
    import hashlib
    import json as _json
    import uuid as _uuid

    from control_plane.db import control_plane_transaction
    from control_plane.launch import action_plans as plans_repo
    from control_plane.launch.service import DEFAULT_TOLERANCE_BPS, plan_ttl_sec
    from control_plane.pipelines import (
        PipelineError,
        assert_graph_is_runnable,
        bind_stage_spend_limits,
        canonical_graph,
        required_scopes_for_graph,
    )

    user, principal = _resolve_principal(request)

    try:
        stages, graph_hash = canonical_graph([s.model_dump() for s in body.stages])
        assert_graph_is_runnable(stages)
    except PipelineError as exc:
        return problem_response(
            status=422,
            code=exc.code,
            detail=str(exc),
        )

    required = required_scopes_for_graph(stages)
    for scope in required:
        _require_scope(user, scope)

    # A stage that launches an instance carries a spending limit, bound as
    # money into its args, and is estimated at that limit, so the ceiling the
    # person approves covers everything the pipeline's instances may spend. An
    # agent must give one; a person in the dashboard may still leave it out.
    # Binding changes args and estimates, so the graph is hashed after it.
    try:
        stages, stage_spend_caps = bind_stage_spend_limits(
            stages, principal=principal, require_limit=not _is_human(user)
        )
        stages, graph_hash = canonical_graph(stages)
    except PipelineError as exc:
        return problem_response(status=422, code=exc.code, detail=str(exc))

    total_micros = sum(int(s["estimate_micros"]) for s in stages)
    canonical = {"name": body.name, "stages": stages}
    canonical_json = _json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str)
    canonical_hash = hashlib.sha256(canonical_json.encode()).hexdigest()

    with control_plane_transaction() as conn:
        protected = bool(launch_generation(conn, principal.tenant_id, lock=True))
        plan = plans_repo.create_quoted_plan(
            conn,
            action_type="run_pipeline",
            principal_id=principal.principal_id,
            client_id=principal.client_id,
            tenant_id=principal.tenant_id,
            team_id=principal.team_id,
            canonical_args=canonical,
            canonical_args_hash=canonical_hash,
            spec_hash=graph_hash,
            quote_id=f"pipeline:{graph_hash[:20]}",
            pricing_version="pipeline-v1",
            estimate_micros=total_micros,
            currency=CURRENCY,
            price_tolerance_bps=DEFAULT_TOLERANCE_BPS,
            required_scopes=required,
            approval_mode="human",
            ttl_sec=plan_ttl_sec(),
        )

    from control_plane.launch.approval_notice import ask_owner

    # Protected pipelines cannot execute stage bodies yet. Do not send a
    # customer an unlock request for something that cannot start.
    if not protected:
        ask_owner(plan)
    plan_id = str(plan["plan_id"])
    return {
        "ok": True,
        "preview": True,
        "plan_id": plan_id,
        "approval_state": plan["status"],
        "passphrase_required": protected,
        "stages": [
            {
                "index": i,
                "name": s["name"],
                "action_type": s["action_type"],
                "on_failure": s["on_failure"],
                "max_attempts": s["max_attempts"],
                "estimate_micros": s["estimate_micros"],
                # The launched instance's limit, its rate and how long it lasts.
                **({"spend_cap": stage_spend_caps[i]} if i in stage_spend_caps else {}),
            }
            for i, s in enumerate(stages)
        ],
        # The ceiling, stated before approval rather than after — a total the
        # user is agreeing to, not an estimate they will be reconciled against.
        "approved_max_micros": total_micros,
        "currency": CURRENCY,
        "required_scopes": required,
        "approval_url": f"/dashboard/launch-plans/{plan_id}",
        "expires_at": plan["expires_at"].isoformat(),
    }


@router.get("/api/v1/pipelines/{plan_id}")
def api_get_pipeline(plan_id: str, request: Request):
    """Stage-by-stage state. A foreign plan is not-found, never forbidden."""
    from control_plane.db import control_plane_transaction
    from control_plane.pipelines import pipeline_state, spent_so_far

    user, principal = _resolve_principal(request)
    _require_scope(user, "instances:read")

    with control_plane_transaction() as conn:
        owner = conn.execute(
            "SELECT tenant_id, status, estimate_micros, currency FROM action_plans "
            " WHERE plan_id = %s AND action_type = 'run_pipeline'",
            (plan_id,),
        ).fetchone()
        if not owner or str(owner[0]) != principal.tenant_id:
            return problem_response(status=404, code="not_found", detail="no such pipeline")
        rows = conn.execute(
            """SELECT stage_index, name, action_type, state, on_failure,
                      attempt_count, max_attempts, failure_code, result_ref,
                      spent_micros
                 FROM pipeline_stages
                WHERE plan_id = %s ORDER BY stage_index""",
            (plan_id,),
        ).fetchall()
        summary = pipeline_state(conn, plan_id)
        spent = spent_so_far(conn, plan_id)

    # No stages means the pipeline was never started. `finished` stays false
    # so a caller does not treat that as every stage having succeeded.
    # `execution_status` is the value a status client must read instead.
    if int(summary.get("total") or 0) == 0:
        execution_status = "not_started"
        status_detail = "This pipeline has not started and cannot run yet."
    elif summary["finished"]:
        execution_status = "finished"
        status_detail = "Every stage finished."
    else:
        execution_status = "running"
        status_detail = "This pipeline is running."

    return {
        "ok": True,
        "plan_id": plan_id,
        "approval_state": owner[1],
        "execution_status": execution_status,
        "status_detail": status_detail,
        "finished": summary["finished"],
        "failed": summary["failed"],
        # The ceiling and the spend against it, together. Returned by the same
        # call because a viewer that fetches them separately can render a spend
        # from one moment against a ceiling from another, and "over budget" is
        # the wrong thing to be wrong about.
        #
        # §3.3 enforces the ceiling *before each stage*; this is the same number
        # the user agreed to at approval, so a live view can state progress
        # against it rather than only reporting the overrun afterwards.
        "approved_max_micros": int(owner[2] or 0),
        "spent_micros": spent,
        "currency": owner[3] or CURRENCY,
        "stages": [
            {
                "index": r[0],
                "name": r[1],
                "action_type": r[2],
                "state": r[3],
                "on_failure": r[4],
                "attempt_count": r[5],
                "max_attempts": r[6],
                "failure_code": r[7],
                "result_ref": r[8],
                "spent_micros": r[9],
            }
            for r in rows
        ],
    }


@router.post("/api/v1/pipelines/{plan_id}/execute")
def api_execute_pipeline(plan_id: str, request: Request):
    """Run an approved pipeline. The graph comes from the plan, never the request.

    Gate P4's "the approved graph is server-bound: editing any stage after
    approval invalidates it" is enforced here, and it is enforced the same way
    the promotion executor does it — by rehashing the stored canonical args and
    comparing. A caller cannot supply stages; it can only name a plan.

    That is the whole reason the graph lives in `canonical_args` rather than in
    `pipeline_stages`: the rows are execution state and are written by the
    executor, so binding the approval to them would be binding it to something
    the executor itself controls.
    """
    import hashlib
    import json as _json

    from control_plane.db import control_plane_transaction
    from control_plane.launch import action_plans as plans_repo
    from control_plane.pipelines import required_scopes_for_graph, run_pipeline

    user, principal = _resolve_principal(request)
    refusal = None
    canonical = None
    approved_micros = 0

    with control_plane_transaction() as conn:
        plan = plans_repo.get_plan_for_update(conn, plan_id)
        if not plan or str(plan["tenant_id"]) != principal.tenant_id:
            refusal = (404, "not_found", "no such pipeline")
        elif plan["action_type"] != "run_pipeline":
            refusal = (409, "wrong_action_type", "that plan is not a pipeline")
        elif plan["status"] == "succeeded":
            return {**dict(plan["idempotent_response"] or {}), "idempotent": True}
        elif plan["status"] == "executing":
            refusal = (409, "already_executing", "this pipeline is already running")
        elif plan["status"] != "approved":
            refusal = (
                409,
                "approval_required",
                f"the pipeline is {plan['status']}; approve it before running",
            )
        else:
            require_launch_proof(conn, plan)
            canonical = dict(plan["canonical_args"])
            digest = hashlib.sha256(
                _json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str).encode()
            ).hexdigest()
            if digest != plan["canonical_args_hash"]:
                # The clause, enforced. Someone changed the graph after it was
                # approved; the approval covered something else.
                refusal = (
                    409,
                    "argument_hash_mismatch",
                    "the approved pipeline was altered; approve the new graph",
                )
            elif (
                plans_repo.is_expired(plan) or plans_repo.claim_approved_plan(conn, plan_id) is None
            ):
                # Commit the expiry. Raising inside this transaction would roll
                # the mark back and leave an expired plan looking approved.
                plans_repo.mark_expired(conn, plan_id)
                refusal = (409, "plan_expired", "the pipeline has expired")
            else:
                approved_micros = int(plan["estimate_micros"] or 0)

    if refusal is not None or canonical is None:
        status, code, detail = refusal or (500, "plan_missing", "the pipeline plan was not loaded")
        return problem_response(status=status, code=code, detail=detail)

    stages = list(canonical.get("stages") or [])
    for scope in required_scopes_for_graph(stages):
        _require_scope(user, scope)

    def _handler(stage: dict) -> dict:
        """B4 executes no stage bodies yet — see docs/pipeline-plan.md §6.

        Returning `ok: False` with a named code rather than pretending to
        succeed: a pipeline that reports three green stages having run nothing
        is the "looks like a backup" failure in a different costume, and the
        whole phase is about approvals meaning what they say.
        """
        return {"ok": False, "failure_code": "stage_executor_not_wired"}

    summary = run_pipeline(
        plan_id,
        principal.tenant_id,
        stages,
        _handler,
        approved_micros=approved_micros,
    )
    response = {
        "ok": True,
        "plan_id": plan_id,
        "finished": summary["finished"],
        "failed": summary["failed"],
        "counts": summary["counts"],
    }
    with control_plane_transaction() as conn:
        locked = plans_repo.get_plan_for_update(conn, plan_id)
        if locked and locked["status"] == "succeeded":
            return {**dict(locked["idempotent_response"] or {}), "idempotent": True}
        if summary["finished"] and not summary["failed"]:
            plans_repo.mark_consumed(
                conn,
                plan_id,
                job_id=f"pipeline:{plan_id}",
                wallet_hold_id=None,
                idempotent_response=response,
                idempotency_key=f"pipeline:{plan_id}",
            )
    return response


# ── Spend envelopes: what a credential may spend without a person ─────
#
# An envelope is the standing policy (`mcp_client_policies`) bound to one
# OAuth client — the client behind an agent key or a client-credentials token.
# Inside it, that credential's launch plans approve themselves; outside it they
# wait for a person at the dashboard. This is what lets an unattended caller
# (a `terraform apply` in CI) launch at all without a human approving each
# plan, while every ceiling stays a decision a human made.
#
# Setting or raising one is human-only, for the reason `configure_auto_topup`
# is: a credential that could write its own envelope would be approving its own
# spending. Removing one is open to the credential itself as well, because
# removing it only takes authority away (Gate P1: "raising a spend cap requires
# approval; lowering one does not").

#: Hard sanity bound on any one ceiling: 1,000,000 currency units in micros.
#: A typo of six extra zeros should be refused, not stored.
_ENVELOPE_CEILING_MAX_MICROS = 1_000_000 * 1_000_000


class SpendEnvelopeIn(BaseModel):
    """Ceilings in integer micros of the account currency.

    `daily_spend_max_micros` is required. Without an aggregate ceiling an
    envelope bounds each launch and nothing else, so `count = 500` in a
    Terraform file would be 500 self-approved launches.

    The ceilings bound what the credential **authorizes**: each launch reserves
    its plan's estimate against the hour and the day it was launched in, and
    raising an instance's limit reserves the increase the same way. A
    credential's launch must carry a spending limit, its estimate is that
    limit, and the instance stops before it is reached, so what is reserved is
    the most it can spend.
    """

    daily_spend_max_micros: int = Field(ge=0, le=_ENVELOPE_CEILING_MAX_MICROS)
    hourly_spend_max_micros: int | None = Field(default=None, ge=0, le=_ENVELOPE_CEILING_MAX_MICROS)
    per_action_max_micros: int | None = Field(default=None, ge=0, le=_ENVELOPE_CEILING_MAX_MICROS)
    max_gpus_per_launch: int | None = Field(default=None, ge=1, le=64)
    allowed_gpu_models: list[str] | None = Field(default=None, max_length=64)
    allowed_regions: list[str] | None = Field(default=None, max_length=64)


def _envelope_view(row: dict | None) -> dict | None:
    if not row:
        return None
    updated = row.get("updated_at")
    return {
        "client_id": row["client_id"],
        "daily_spend_max_micros": row.get("daily_spend_max_micros"),
        "hourly_spend_max_micros": row.get("hourly_spend_max_micros"),
        "per_action_max_micros": row.get("per_action_max_micros"),
        # Stored as `max_concurrency`, and compared with the GPU count of one
        # launch (`spend_policy.evaluate`). Named here for what it checks.
        "max_gpus_per_launch": row.get("max_concurrency"),
        "allowed_gpu_models": list(row.get("allowed_gpu_models") or []) or None,
        "allowed_regions": list(row.get("allowed_regions") or []) or None,
        "auto_approve": bool(row.get("auto_approve")),
        "version": int(row.get("version") or 1),
        "updated_at": updated.isoformat() if isinstance(updated, datetime) else updated,
    }


def _envelope_usage(row: dict | None, tenant_id: str) -> dict | None:
    """Reserved so far this hour and today, or None when there is no envelope."""
    if not row:
        return None
    from control_plane.launch import spend_counters

    try:
        usage = spend_counters.window_usage(client_id=row["client_id"], tenant_id=tenant_id)
    except spend_counters.SpendCounterUnavailable:
        return {"available": False}
    return {"available": True, **usage}


def _require_human(user: dict, action: str) -> None:
    if not _is_human(user):
        raise ProblemException(
            status=403,
            code="human_required",
            detail=f"{action} needs a person signed in to the dashboard, not a machine credential",
        )


def _owned_client(user: dict, client_id: str) -> tuple[dict, str]:
    """The OAuth client and the tenant its credentials resolve to, or 404.

    The tenant is the client's own workspace: that is the `tenant_id` its
    launch plans are filed under, so an envelope recorded anywhere else would
    never be found by them.
    """
    from db import OAuthStore
    from routes._deps import _user_can_access_oauth_client

    client = OAuthStore.get_client(client_id)
    if not client or not _user_can_access_oauth_client(user, client):
        raise ProblemException(status=404, code="not_found", detail="no such client")
    tenant = str(client.get("workspace_customer_id") or "").strip()
    return client, tenant or _effective_billing_customer_id(user)


@router.get("/api/v1/spend-envelope")
def api_get_own_spend_envelope(request: Request):
    """The envelope on the credential making this call, and what is left of it.

    For a machine credential to check before it acts: `terraform plan` reads
    it to say whether an apply will run unattended. A dashboard session has no
    envelope of its own, so it gets `envelope: null`.
    """
    user, principal = _resolve_principal(request)
    if not principal.client_id or _is_human(user):
        return {"ok": True, "client_id": None, "envelope": None, "usage": None}
    from control_plane.db import control_plane_transaction
    from control_plane.launch import action_plans as plans_repo

    with control_plane_transaction() as conn:
        row = plans_repo.load_client_policy(
            conn, client_id=principal.client_id, tenant_id=principal.tenant_id
        )
    return {
        "ok": True,
        "client_id": principal.client_id,
        "envelope": _envelope_view(row),
        "usage": _envelope_usage(row, principal.tenant_id),
    }


@router.get("/api/v1/spend-envelopes")
def api_list_spend_envelopes(request: Request):
    """Every envelope in the caller's workspace. Dashboard sessions only."""
    user, principal = _resolve_principal(request)
    _require_human(user, "Listing spend envelopes")
    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        cur = conn.execute(
            "SELECT * FROM mcp_client_policies WHERE tenant_id = %s ORDER BY client_id",
            (principal.tenant_id,),
        )
        cols = [c.name for c in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    return {"ok": True, "envelopes": [_envelope_view(r) for r in rows]}


@router.put("/api/v1/spend-envelopes/{client_id}")
def api_put_spend_envelope(client_id: str, body: SpendEnvelopeIn, request: Request):
    """Set the envelope a credential spends inside without asking. Human-only.

    Replaces the whole envelope: a field left out has no ceiling of that kind,
    except the daily ceiling, which is required. The credential's plans that
    fit inside it approve themselves from the next preview on; a plan already
    waiting for a person keeps waiting.
    """
    user, _principal = _resolve_principal(request)
    _require_human(user, "Setting a spend envelope")
    client, tenant_id = _owned_client(user, client_id)
    from control_plane.db import control_plane_transaction
    from routes._deps import append_user_audit_event

    def _clean(values: list[str] | None) -> list[str] | None:
        cleaned = sorted({str(v).strip() for v in values or [] if str(v).strip()})
        return cleaned or None

    with control_plane_transaction() as conn:
        cur = conn.execute(
            """
            INSERT INTO mcp_client_policies (
                client_id, principal_id, tenant_id,
                per_action_max_micros, hourly_spend_max_micros, daily_spend_max_micros,
                max_concurrency, allowed_gpu_models, allowed_regions, auto_approve
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, true)
            ON CONFLICT (client_id, tenant_id) DO UPDATE SET
                principal_id = EXCLUDED.principal_id,
                per_action_max_micros = EXCLUDED.per_action_max_micros,
                hourly_spend_max_micros = EXCLUDED.hourly_spend_max_micros,
                daily_spend_max_micros = EXCLUDED.daily_spend_max_micros,
                max_concurrency = EXCLUDED.max_concurrency,
                allowed_gpu_models = EXCLUDED.allowed_gpu_models,
                allowed_regions = EXCLUDED.allowed_regions,
                auto_approve = true,
                version = mcp_client_policies.version + 1,
                updated_at = clock_timestamp()
            RETURNING *
            """,
            (
                client["client_id"],
                _canonical_owner_id(user),
                tenant_id,
                body.per_action_max_micros,
                body.hourly_spend_max_micros,
                body.daily_spend_max_micros,
                body.max_gpus_per_launch,
                _clean(body.allowed_gpu_models),
                _clean(body.allowed_regions),
            ),
        )
        returned = cur.fetchone()
        if returned is None or cur.description is None:
            # An upsert with RETURNING always returns its row.
            raise RuntimeError("the spend envelope upsert returned no row")
        row = dict(zip([c.name for c in cur.description], returned))
    view = _envelope_view(row)
    append_user_audit_event(
        "user.spend_envelope.set", "oauth_client", client["client_id"], user, data=view
    )
    return {"ok": True, "envelope": view, "usage": _envelope_usage(row, tenant_id)}


@router.delete("/api/v1/spend-envelopes/{client_id}")
def api_delete_spend_envelope(client_id: str, request: Request):
    """Remove an envelope. Its credential's next plans wait for a person.

    A person in the dashboard may remove any envelope in their workspace; a
    credential may remove its own, because that only takes authority away.
    Idempotent: removing an envelope that is not there succeeds.
    """
    user, principal = _resolve_principal(request)
    if _is_human(user):
        _client, tenant_id = _owned_client(user, client_id)
    elif principal.client_id == client_id:
        tenant_id = principal.tenant_id
    else:
        raise ProblemException(status=404, code="not_found", detail="no such client")
    from control_plane.db import control_plane_transaction
    from routes._deps import append_user_audit_event

    with control_plane_transaction() as conn:
        cur = conn.execute(
            "DELETE FROM mcp_client_policies WHERE client_id = %s AND tenant_id = %s",
            (client_id, tenant_id),
        )
        removed = (cur.rowcount or 0) > 0
    if removed:
        append_user_audit_event("user.spend_envelope.removed", "oauth_client", client_id, user)
    return {"ok": True, "removed": removed}
