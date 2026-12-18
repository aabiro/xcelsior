"""The unified launch service (§14).

One entry point every surface calls. :func:`preview` implements §14.1 steps
1–8 and is strictly side-effect-free apart from persisting the action plan
itself: it creates *no* attempt, allocation, lease, wallet hold, or job row
(that is execute's job, B2.5). Approval (B2.4) and execute (B2.5) live here
too so a plan's whole lifecycle has one authority.

The service is transport-agnostic: it receives an already-resolved
``Principal`` (who is acting, in which tenant) and a raw request dict using
the REST ``JobIn`` field names, and returns plain dicts. The MCP tools, the
dashboard, and the REST routes all resolve their own principal and then call
the same functions, so they cannot diverge (§14, B2.7).
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from typing import Any

from control_plane.db import control_plane_transaction, run_transaction
from control_plane.launch import action_plans as plans_repo
from control_plane.launch import quoting, spend_cap, spend_counters, spend_policy
from control_plane.launch import approval_notice

# Import the functions from the submodule path directly: the package __init__
# re-exports a `canonicalize` *function*, which shadows the same-named
# submodule for attribute access — `from ...canonicalize import` sidesteps it.
from control_plane.launch.canonicalize import (
    CANON_SPEC_VERSION,
    canonicalize,
    spec_hash as _spec_hash,
)
from control_plane.launch.validation import validate_canonical_spec
from control_plane.scheduler.filters import FilterContext, aggregate_reason, filter_hosts
from control_plane.scheduler.snapshot import take_snapshot

# Plan expiry — B18 variable. A quoted price is only honoured for this long,
# after which the plan can no longer be approved or executed (§9.5 expiry).
# An hour, not ten minutes: a person approves from a notification or the
# dashboard's list of waiting plans, not by watching the chat, and ten minutes
# expired a plan before its owner ever saw it. Execute still re-quotes and
# refuses a price that moved past the plan's tolerance, so a longer wait never
# launches at a price nobody approved.
_DEFAULT_PLAN_TTL_SEC = 3600
# Default price tolerance (basis points) recorded on the plan; execute
# re-quotes and refuses beyond it (§15.4).
DEFAULT_TOLERANCE_BPS = 500

# The scope an action requires. Kept here so a new action type cannot exist
# without declaring one (B5.1 will drive the MCP scope check from the plan).
ACTION_REQUIRED_SCOPES: dict[str, list[str]] = {
    "create_instance": ["instances:operate"],
    # Raising an instance's spending limit (`control_plane.launch.spend_cap`).
    # The same authority as the launch whose budget it grows.
    "extend_spend_cap": ["instances:operate"],
    "create_serverless_endpoint": ["inference:write"],
    "run_serverless_job": ["inference:write"],
    "evict_host_workloads": ["hosts:evict"],
    # Widening auto-top-up. Gate P1: "raising a spend cap requires approval;
    # lowering one does not." The scope is the same `billing:topup` the direct
    # route already demands — the plan adds approval, it does not add authority.
    # It is `billing:topup` rather than `billing:write` so the connector that
    # created a plan can also revoke it; `billing:write` contains it, and
    # approval stays human-only whatever scope the plan records.
    "configure_auto_topup": ["billing:topup"],
    # A pipeline's required scopes are the **union of its stages'**, computed
    # per graph rather than fixed here — `required_scopes` on the row carries
    # them. This entry exists so the action type is known; an empty list would
    # be wrong, and any single scope here would be a floor the union already
    # exceeds. See `control_plane.pipelines.required_scopes_for_graph`.
    "run_pipeline": [],
}


def _iso(value: Any) -> str:
    """Render a timestamptz (or anything) as an ISO string for JSON."""
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def plan_ttl_sec() -> int:
    try:
        return max(60, int(os.environ.get("XCELSIOR_MCP_ACTION_PLAN_TTL_SEC", "")))
    except (TypeError, ValueError):
        return _DEFAULT_PLAN_TTL_SEC


class LaunchPlanError(Exception):
    """A launch-plan operation the transport must map to an HTTP status.

    Carries a stable ``code`` (RFC 9457 ``code``, B2.8), a human ``detail``,
    and the HTTP ``status`` so every surface reports the same failure the
    same way.
    """

    def __init__(self, code: str, detail: str, *, status: int, retryable: bool = False):
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.status = status
        self.retryable = retryable


class PlanNotFound(LaunchPlanError):
    def __init__(self, detail: str = "action plan not found"):
        super().__init__("plan_not_found", detail, status=404)


class PlanConflict(LaunchPlanError):
    def __init__(self, code: str, detail: str):
        super().__init__(code, detail, status=409)


@dataclass(frozen=True)
class Principal:
    """Who is acting, resolved by the transport before it calls the service."""

    principal_id: str
    tenant_id: str
    client_id: str | None = None
    team_id: str | None = None
    scopes: tuple[str, ...] = ()


LAUNCH_ACTIONS = frozenset({"create_instance", "create_image_sweep", "run_pipeline"})
MIN_LAUNCH_PASSPHRASE = 8
MAX_LAUNCH_PASSPHRASE = 128


def _lock_launch_setting(conn, tenant_id: str) -> None:
    # Absence of a verifier is meaningful too. Serialize enrollment with a
    # concurrent approval or wallet hold even when there is no row to lock.
    from control_plane.db import stable_advisory_key

    conn.execute(
        "SELECT pg_advisory_xact_lock(%s)",
        (stable_advisory_key("launch-passphrase", tenant_id),),
    )


def launch_generation(conn, tenant_id: str, *, lock: bool = False) -> str | None:
    if lock:
        _lock_launch_setting(conn, tenant_id)
    row = conn.execute(
        "SELECT generation FROM launch_passphrases WHERE tenant_id = %s", (tenant_id,)
    ).fetchone()
    return str(row[0]) if row else None


def _locked_launch_setting(conn, tenant_id: str):
    if not tenant_id:
        raise LaunchPlanError("workspace_required", "Choose a billing workspace.", status=403)
    _lock_launch_setting(conn, tenant_id)
    return conn.execute(
        """SELECT verifier, generation, attempts,
                  window_start <= clock_timestamp() - interval '15 minutes'
           FROM launch_passphrases WHERE tenant_id = %s FOR UPDATE""",
        (tenant_id,),
    ).fetchone()


def _matches_launch_passphrase(conn, tenant_id: str, row, current: str) -> bool:
    """Commit the failure counter even when the caller will refuse the request."""
    from cryptography.exceptions import InvalidKey
    from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

    verifier, _, attempts, expired = row
    if attempts >= 5 and not expired:
        raise LaunchPlanError("launch_passphrase_limited", "Try again in 15 minutes.", status=429)
    try:
        Argon2id.verify_phc_encoded(current.encode(), verifier)
    except InvalidKey:
        restart = expired or not attempts
        conn.execute(
            """UPDATE launch_passphrases
               SET attempts = CASE WHEN %s THEN 1 ELSE attempts + 1 END,
                   window_start = CASE WHEN %s THEN clock_timestamp() ELSE window_start END
               WHERE tenant_id = %s""",
            (restart, restart, tenant_id),
        )
        return False
    if attempts:
        conn.execute(
            "UPDATE launch_passphrases SET attempts = 0 WHERE tenant_id = %s", (tenant_id,)
        )
    return True


def _incorrect_launch_passphrase() -> LaunchPlanError:
    return LaunchPlanError(
        "launch_passphrase_invalid", "Check the launch passphrase and try again.", status=403
    )


def verify_launch_passphrase(tenant_id: str, plan_id: str, current: str) -> str:
    """Check the existing credential for this plan. Only retry counters may change."""
    with control_plane_transaction() as conn:
        row = _locked_launch_setting(conn, tenant_id)
        if row is None:
            raise PlanConflict("launch_setting_changed", "Refresh the launch protection setting.")
        plan = plans_repo.get_plan(conn, plan_id)
        if plan is None or str(plan["tenant_id"]) != tenant_id:
            raise PlanNotFound()
        if _matches_launch_passphrase(conn, tenant_id, row, current):
            return _launch_proof(plan, str(row[1]))
    raise _incorrect_launch_passphrase()


def update_launch_passphrase(tenant_id: str, current: str, *, replacement: str | None) -> bool:
    """Dashboard settings only. Set, rotate or explicitly disable protection."""
    import uuid

    from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

    if replacement is not None and not (
        MIN_LAUNCH_PASSPHRASE <= len(replacement) <= MAX_LAUNCH_PASSPHRASE and replacement.strip()
    ):
        raise LaunchPlanError(
            "invalid_launch_passphrase",
            f"Use {MIN_LAUNCH_PASSPHRASE} to {MAX_LAUNCH_PASSPHRASE} characters.",
            status=422,
        )
    with control_plane_transaction() as conn:
        row = _locked_launch_setting(conn, tenant_id)
        if row is None and (replacement is None or current):
            raise PlanConflict("launch_setting_changed", "Refresh the launch protection setting.")
        if row is None or _matches_launch_passphrase(conn, tenant_id, row, current):
            if replacement is None:
                conn.execute("DELETE FROM launch_passphrases WHERE tenant_id = %s", (tenant_id,))
                return False
            verifier = Argon2id(
                salt=os.urandom(16), length=32, iterations=3, lanes=1, memory_cost=19456
            ).derive_phc_encoded(replacement.encode())
            conn.execute(
                """INSERT INTO launch_passphrases (tenant_id, verifier, generation)
                   VALUES (%s, %s, %s)
                   ON CONFLICT (tenant_id) DO UPDATE SET verifier = EXCLUDED.verifier,
                       generation = EXCLUDED.generation, attempts = 0, window_start = clock_timestamp()""",
                (tenant_id, verifier, str(uuid.uuid4())),
            )
            return True
    raise _incorrect_launch_passphrase()


def _launch_proof(plan: dict[str, Any], generation: str) -> str:
    # Bound to the approved quote, workspace, settings generation and plan.
    binding = (
        str(plan["tenant_id"]),
        str(plan["plan_id"]),
        str(plan["action_type"]),
        str(plan["canonical_args_hash"]),
        str(plan["quote_id"]),
        str(plan["pricing_version"]),
        str(plan["currency"]),
        _iso(plan["expires_at"]),
        str(plan["estimate_micros"]),
        generation,
    )
    return "launch-passphrase:" + hashlib.sha256("\0".join(binding).encode()).hexdigest()


def _launch_revision(plan: dict[str, Any], generation: str) -> str:
    """Opaque comparison value for the rendered page, never a credential."""
    proof = _launch_proof(plan, generation)
    return hashlib.sha256(f"review:{plan['version']}:{proof}".encode()).hexdigest()


@dataclass(frozen=True, repr=False)
class LaunchUnlock:
    """Internal only. The browser supplies the revision, never the proof."""

    revision: str
    proof: str


def unlock_for_execution(
    conn, plan: dict[str, Any], principal: Principal, unlock: LaunchUnlock
) -> dict[str, Any]:
    """Verify what the customer saw under the same row lock as the spend.

    No approved plan is left for a later agent call on a failed launch. The
    caller consumes or claims it in this transaction, or rolls it back.
    """
    if plan["status"] not in ("quoted", "awaiting_approval"):
        raise PlanConflict("plan_not_waiting", "This launch was already decided.")
    if plans_repo.is_expired(plan):
        raise PlanConflict("plan_expired", "The quote expired. Prepare a new plan.")
    generation = launch_generation(conn, principal.tenant_id, lock=True)
    if not generation or _launch_revision(plan, generation) != unlock.revision:
        raise PlanConflict("launch_changed", "This launch changed. Review the current plan.")
    return _approve_locked(conn, plan, principal, is_human=True, verified_launch=unlock.proof)


def require_launch_proof(conn, plan: dict[str, Any], *, unlock: LaunchUnlock | None = None) -> None:
    """Run before the wallet hold or a batch claim, never on a completed replay."""
    generation = launch_generation(conn, str(plan["tenant_id"]), lock=True)
    protected = str(plan.get("approval_session_id") or "").startswith("launch-passphrase:")
    # A stored approval (including one from a previous release) is never
    # sufficient. Only the private request that verified this plan may spend.
    if (protected or generation or unlock is not None) and (
        not generation
        or unlock is None
        or unlock.proof != plan.get("approval_session_id")
        or plan.get("approval_method") != "human"
        or plan.get("approval_session_id") != _launch_proof(plan, generation)
    ):
        raise PlanConflict(
            "launch_protection_changed",
            "Prepare a new launch plan and unlock it with the current passphrase.",
        )


def _single_rental(spec: dict[str, Any]) -> None:
    # A replacement after host failure is a separately funded rental. The
    # initial unlock may never authorize the scheduler to buy that second run.
    if spec.get("restart_elsewhere_on_host_failure") is True:
        raise PlanConflict(
            "separate_launch_required",
            "Turn off automatic relaunch. Each new rental needs its own unlock.",
        )


def protected_decision(
    decision: spend_policy.PolicyDecision, protected: bool
) -> spend_policy.PolicyDecision:
    if not protected:
        return decision
    return spend_policy.PolicyDecision(
        allowed=decision.allowed,
        approval_mode="human",
        reasons=[*decision.reasons, "the workspace requires a launch passphrase"],
    )


def simulate_placement(spec: dict[str, Any]) -> dict[str, Any]:
    """Feasibility of placing this spec *right now* — read-only (§14.1 step 6).

    Reuses the shadow scheduler's consistent snapshot and the pure Stage-C
    hard filters. Creates no allocation and no lease; it only asks "is there
    an eligible host". Runs in its own REPEATABLE READ transaction and does
    not hold a lock while it thinks.
    """
    snapshot = run_transaction(lambda conn: take_snapshot(conn), what="launch_preview_snapshot")
    job = {
        "gpu_model": spec.get("gpu_model"),
        "num_gpus": spec.get("num_gpus"),
        "vram_needed_gb": spec.get("vram_needed_gb"),
        "service_tier_quote": spec.get("service_tier_quote"),
        "region": spec.get("region"),
        "max_rate_micros": spec.get("max_rate_micros"),
        "host_exclusive": bool(spec.get("whole_machine")),
    }
    ctx = FilterContext(stale_host_ids=snapshot.stale_host_ids)
    eligible, rejections = filter_hosts(job, snapshot.hosts, ctx)
    return {
        "feasible": bool(eligible),
        "eligible_hosts": len(eligible),
        "hosts_considered": len(snapshot.hosts),
        "reason": aggregate_reason(rejections) if not eligible else None,
    }


def decide_approval(
    policy: dict[str, Any] | None,
    spec: dict[str, Any],
    *,
    estimate_micros: int,
    client_id: str | None,
    tenant_id: str,
) -> spend_policy.PolicyDecision:
    """The approval a plan earns from its credential's spend envelope.

    The policy's fixed limits are judged by :func:`spend_policy.evaluate`; the
    rolling hourly and daily ceilings are judged against what is already
    reserved this hour and today. A plan that would cross one goes to a human
    at preview, rather than self-approving and then failing at execute with
    nothing the user can do about it. Counters that cannot be read send the
    plan to a human too: an envelope whose remaining balance is unknown does
    not authorize anything.
    """
    usage: dict[str, int] | None = None
    rolling = policy is not None and (
        policy.get("hourly_spend_max_micros") is not None
        or policy.get("daily_spend_max_micros") is not None
    )
    if rolling and client_id:
        try:
            usage = spend_counters.window_usage(client_id=client_id, tenant_id=tenant_id)
        except spend_counters.SpendCounterUnavailable:
            return spend_policy.PolicyDecision(
                allowed=True,
                approval_mode="human",
                reasons=["spend counters unavailable; requires human approval"],
            )
    return spend_policy.evaluate(
        spec, estimate_micros=estimate_micros, policy=policy, window_usage=usage
    )


@dataclass(frozen=True)
class _PricedSpec:
    spec: dict[str, Any]
    spec_hash: str
    quote: quoting.Quote
    availability: dict[str, Any]


def _price_request(
    request: dict[str, Any], *, runway_hours: float
) -> tuple[_PricedSpec | None, dict[str, Any] | None]:
    """§14.1 steps 1–6: validate, bind the price, quote, check placement.

    Writes nothing. Returns the priced spec, or the refusal a caller returns
    as-is when the spec cannot be priced.
    """
    # 1–2. validate + canonicalize.
    requested_vram_gb = request.get("vram_needed_gb")
    spec = canonicalize(request)
    problems = validate_canonical_spec(spec)
    if problems:
        return None, {
            "ok": False,
            "problems": [p.as_dict() for p in problems],
            "plan_id": None,
        }

    from rate_quote import GPU_MODEL_REQUIRED, RateAboveMax, quote_rate, RateUnavailable

    if not spec.get("gpu_model"):
        return None, {
            "ok": False,
            "problems": [
                {
                    "code": "gpu_model_required_for_pricing",
                    "field": "gpu_model",
                    "detail": GPU_MODEL_REQUIRED,
                }
            ],
            "plan_id": None,
        }
    try:
        rate_quote = quote_rate(
            spec["gpu_model"],
            spec["pricing_mode"],
            num_gpus=spec["num_gpus"],
            max_rate_micros=spec.get("max_rate_micros") or None,
            # Interactive canonicalization clears VRAM for the reservation,
            # but it must still identify the requested GPU variant.
            min_vram_gb=requested_vram_gb or spec.get("vram_needed_gb") or None,
            whole_machine=bool(spec.get("whole_machine")),
            # A request that already names its type — a replacement preview
            # built from a saved spec, whose VRAM was cleared when it was
            # first canonicalized — keeps that type, not the default variant.
            gpu_type_id=spec.get("gpu_type_id") or None,
        )
    except RateAboveMax as exc:
        # Today's rate rose above the rate shown: say the new one so it can be confirmed.
        return None, {
            "ok": False,
            "problems": [
                {
                    "code": "rate_above_max",
                    "field": "max_rate_micros",
                    "detail": str(exc),
                    "rate_micros": exc.rate_micros,
                }
            ],
            "plan_id": None,
        }
    except (ValueError, RateUnavailable) as exc:
        return None, {
            "ok": False,
            "problems": [{"code": "rate_unavailable", "field": "gpu_model", "detail": str(exc)}],
            "plan_id": None,
        }
    # The plan binds the rate it was quoted, so execute refuses a rate that rose.
    spec["max_rate_micros"] = rate_quote["unit_amount_micros"]
    spec["gpu_type_id"] = rate_quote["gpu_type_id"]

    # 4–5. versioned quote + expected burn / worst-case authorized amount.
    try:
        quote_ = quoting.quote_launch(spec, runway_hours=runway_hours)
    except RateAboveMax as exc:
        return None, {
            "ok": False,
            "problems": [
                {
                    "code": "rate_above_max",
                    "field": "max_rate_micros",
                    "detail": str(exc),
                    "rate_micros": exc.rate_micros,
                }
            ],
            "plan_id": None,
        }
    except (ValueError, RateUnavailable) as exc:
        return None, {
            "ok": False,
            "problems": [{"code": "rate_unavailable", "field": "gpu_model", "detail": str(exc)}],
            "plan_id": None,
        }
    if quote_.hourly_burn_micros < rate_quote["total_rate_micros"]:
        # The book fell between the binding read and this quote: the quote
        # displays the lower rate, so bind the ceiling to the rate actually
        # displayed. Left at the earlier read, the ceiling would let a
        # later rate charge more than the price shown (an increase never
        # reaches here — the quote above refuses it against the ceiling).
        try:
            current = quote_rate(
                spec["gpu_model"],
                spec["pricing_mode"],
                num_gpus=spec["num_gpus"],
                max_rate_micros=spec["max_rate_micros"],
                gpu_type_id=spec["gpu_type_id"],
            )
        except RateAboveMax as exc:
            return None, {
                "ok": False,
                "problems": [
                    {
                        "code": "rate_above_max",
                        "field": "max_rate_micros",
                        "detail": str(exc),
                        "rate_micros": exc.rate_micros,
                    }
                ],
                "plan_id": None,
            }
        except (ValueError, RateUnavailable) as exc:
            return None, {
                "ok": False,
                "problems": [
                    {"code": "rate_unavailable", "field": "gpu_model", "detail": str(exc)}
                ],
                "plan_id": None,
            }
        spec["max_rate_micros"] = current["unit_amount_micros"]
    # A limit stated as time becomes money at the quoted rate *before* the spec
    # is hashed, so the approval binds the amount, not the minutes.
    minutes = request.get("max_runtime_minutes")
    if minutes and spec.get("max_spend_micros"):
        return None, {
            "ok": False,
            "problems": [
                {
                    "code": "spend_cap_ambiguous",
                    "field": "max_runtime_minutes",
                    "detail": "give max_spend_micros or max_runtime_minutes, not both",
                }
            ],
            "plan_id": None,
        }
    if minutes:
        cap = spend_cap.cap_from_minutes(quote_.hourly_burn_micros, int(minutes))
        if cap > 0:
            spec["max_spend_micros"] = cap
    cap = spec.get("max_spend_micros")
    if cap:
        if spend_cap.cap_too_small(cap, quote_.hourly_burn_micros):
            return None, {
                "ok": False,
                "problems": [
                    {
                        "code": "spend_cap_too_small",
                        "field": "max_spend_micros",
                        "detail": (
                            "the spending limit must cover at least "
                            f"{spend_cap.MIN_CAP_SECONDS // 60} minutes at the quoted rate"
                        ),
                    }
                ],
                "plan_id": None,
            }
        quote_ = quoting.capped(quote_, cap)
    # 6. placement feasibility (read-only).
    return (
        _PricedSpec(
            spec=spec,
            spec_hash=_spec_hash(spec),
            quote=quote_,
            availability=simulate_placement({**spec, "service_tier_quote": rate_quote}),
        ),
        None,
    )


def quote(
    request: dict[str, Any],
    *,
    principal: Principal,
    action_type: str = "create_instance",
    runway_hours: float = quoting.DEFAULT_RUNWAY_HOURS,
) -> dict[str, Any]:
    """What :func:`preview` would answer, with nothing persisted.

    The same validation, price binding, quote, placement check and approval
    decision, and no plan row. It exists for callers that must ask "what
    would this cost, and would it run without a person?" without starting
    anything: `terraform plan` is the first. A plan created on every
    `terraform plan` would expire unused minutes later, and a speculative run
    in a pull request must not leave approvals waiting in someone's dashboard.

    The decision is a forecast. Prices move and the envelope's windows fill,
    so the preview that follows can still land on a human approval.
    """
    priced, refusal = _price_request(request, runway_hours=runway_hours)
    if refusal is not None:
        return refusal
    assert priced is not None
    with control_plane_transaction() as conn:
        policy = plans_repo.load_client_policy(
            conn, client_id=principal.client_id, tenant_id=principal.tenant_id
        )
        protected = action_type in LAUNCH_ACTIONS and bool(
            launch_generation(conn, principal.tenant_id)
        )
    decision = decide_approval(
        policy,
        priced.spec,
        estimate_micros=priced.quote.estimate_micros,
        client_id=principal.client_id,
        tenant_id=principal.tenant_id,
    )
    if protected:
        _single_rental(priced.spec)
    decision = protected_decision(decision, protected)
    return {
        "ok": True,
        "passphrase_required": protected,
        "plan_id": None,
        "persisted": False,
        "action_type": action_type,
        "approval_mode": decision.approval_mode,
        "policy": decision.as_dict(),
        "spec_hash": priced.spec_hash,
        "estimate": priced.quote.as_dict(),
        "spend_cap": spend_cap.describe(
            priced.spec.get("max_spend_micros"), priced.quote.hourly_burn_micros
        ),
        "availability": priced.availability,
        "required_scopes": ACTION_REQUIRED_SCOPES.get(action_type, []),
    }


def preview(
    request: dict[str, Any],
    *,
    principal: Principal,
    action_type: str = "create_instance",
    runway_hours: float = quoting.DEFAULT_RUNWAY_HOURS,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """§14.1 steps 1–8. Returns a plan preview; no compute-side effects.

    On a structurally invalid spec it returns the problems and does *not*
    persist a plan — a plan for an unlaunchable spec is dead weight.
    """
    if trace_id is None:
        from control_plane.request_context import event_context

        trace_id = event_context().get("trace_id")

    priced, refusal = _price_request(request, runway_hours=runway_hours)
    if refusal is not None:
        return refusal
    assert priced is not None
    spec, spec_hash, quote_, availability = (
        priced.spec,
        priced.spec_hash,
        priced.quote,
        priced.availability,
    )

    required_scopes = ACTION_REQUIRED_SCOPES.get(action_type, [])

    # 3 + 7. policy-driven approval mode, then persist the plan.
    with control_plane_transaction() as conn:
        policy = plans_repo.load_client_policy(
            conn, client_id=principal.client_id, tenant_id=principal.tenant_id
        )
        decision = decide_approval(
            policy,
            spec,
            estimate_micros=quote_.estimate_micros,
            client_id=principal.client_id,
            tenant_id=principal.tenant_id,
        )
        protected = action_type in LAUNCH_ACTIONS and bool(
            launch_generation(conn, principal.tenant_id, lock=True)
        )
        if protected:
            _single_rental(spec)
        decision = protected_decision(decision, protected)
        plan = plans_repo.create_quoted_plan(
            conn,
            action_type=action_type,
            principal_id=principal.principal_id,
            client_id=principal.client_id,
            tenant_id=principal.tenant_id,
            team_id=principal.team_id,
            canonical_args=spec,
            canonical_args_hash=spec_hash,
            spec_hash=spec_hash,
            quote_id=quote_.quote_id,
            pricing_version=quote_.pricing_version,
            estimate_micros=quote_.estimate_micros,
            currency=quote_.currency,
            price_tolerance_bps=DEFAULT_TOLERANCE_BPS,
            required_scopes=required_scopes,
            approval_mode=decision.approval_mode,
            ttl_sec=plan_ttl_sec(),
            trace_id=trace_id,
        )

    approval_notice.ask_owner({**plan, "passphrase_required": protected})
    plan_id = str(plan["plan_id"])
    return {
        "ok": True,
        "plan_id": plan_id,
        "passphrase_required": protected,
        "status": plan["status"],
        "action_type": action_type,
        "approval_mode": decision.approval_mode,
        "policy": decision.as_dict(),
        "spec_hash": spec_hash,
        "estimate": quote_.as_dict(),
        "spend_cap": spend_cap.describe(spec.get("max_spend_micros"), quote_.hourly_burn_micros),
        "availability": availability,
        "expires_at": _iso(plan["expires_at"]),
        "next_action": "approve",
        "approval_url": (
            f"/dashboard/launch-plans/{plan_id}" if decision.approval_mode == "human" else None
        ),
        "required_scopes": required_scopes,
    }


def _load_owned_for_update(conn, plan_id: str, principal: Principal) -> dict[str, Any]:
    """Row-lock a plan the principal is allowed to act on, else :class:`PlanNotFound`.

    The isolation boundary is the *tenant* (workspace): a plan is invisible
    across tenants, which is why a cross-tenant id returns not-found rather
    than a permission hint (no existence leak). Within a tenant, §14.2
    deliberately lets a human approve a plan a machine client created, so
    ownership is not narrowed to the exact principal here.
    """
    plan = plans_repo.get_plan_for_update(conn, plan_id)
    if plan is None or str(plan["tenant_id"]) != principal.tenant_id:
        raise PlanNotFound()
    return plan


def _plan_view(plan: dict[str, Any]) -> dict[str, Any]:
    """The public shape of a plan for approve/revoke/execute responses."""
    return {
        "plan_id": str(plan["plan_id"]),
        "status": plan["status"],
        "approval_mode": plan.get("approval_mode"),
        "approved_by": plan.get("approved_by"),
        "approval_method": plan.get("approval_method"),
        "estimate_micros": plan.get("estimate_micros"),
        "expires_at": _iso(plan.get("expires_at")),
        "job_id": plan.get("job_id"),
        "version": plan.get("version"),
    }


def get_owned_plan(
    plan_id: str, *, principal: Principal, review_human_input: bool = False
) -> dict[str, Any]:
    """Read a tenant-owned plan without leaking cross-tenant existence."""
    with control_plane_transaction() as conn:
        plan = plans_repo.get_plan(conn, plan_id)
        if plan is None or str(plan["tenant_id"]) != principal.tenant_id:
            raise PlanNotFound()
        view = _plan_view(plan)
        if plan["action_type"] in LAUNCH_ACTIONS:
            generation = launch_generation(conn, principal.tenant_id)
            view["passphrase_required"] = bool(generation)
            if generation and plan["status"] in ("quoted", "awaiting_approval"):
                view["launch_revision"] = _launch_revision(plan, generation)
        view.update(
            {
                "action_type": plan.get("action_type"),
                "required_scopes": list(plan.get("required_scopes") or ()),
                "resulting_resource_id": plan.get("resulting_resource_id"),
                "canonical_spec": {
                    key: value
                    for key, value in dict(plan.get("canonical_args") or {}).items()
                    if key
                    not in {
                        "init_script",
                        "environment",
                        "env",
                        "registry_password",
                        "token",
                        "secret",
                        "model_cache_storage",
                    }
                },
            }
        )
        if plan.get("action_type") == "create_image_sweep" and plan["status"] == "succeeded":
            # Completion means the sweep was processed. Report partial or
            # zero starts without handing out individual members' job data.
            sweep = (plan.get("idempotent_response") or {}).get("sweep") or {}
            view["sweep_result"] = {
                k: sweep[k] for k in ("launched_count", "requested_count") if k in sweep
            }
        if plan["action_type"] in ("create_instance", "create_image_sweep"):
            # What the person is approving, stated the way the preview stated
            # it: the limit, the rate it was quoted at, and how long it lasts.
            from control_plane.launch.plan_summary import plan_spend_cap

            view["spend_cap"] = plan_spend_cap(plan)
        if plan["action_type"] == "create_serverless_endpoint":
            from serverless.cache import estimate_model_cache_storage, needs_nfs_model_cache

            canonical = plan.get("canonical_args") or {}
            # Shown only for an endpoint that will get an NFS cache volume. A
            # managed vLLM plan quoted before its cache moved to the host keeps
            # the quote in its signed arguments, but no volume is made for it.
            if needs_nfs_model_cache(
                mode=canonical.get("mode"),
                managed_engine=canonical.get("managed_engine"),
                model_ref=canonical.get("model_ref") or canonical.get("model_name"),
            ):
                cache_storage = canonical.get("model_cache_storage")
                if not cache_storage:
                    from host_metadata import normalize_region

                    cache_storage = estimate_model_cache_storage(
                        normalize_region(canonical.get("region"))
                    )
                view["model_cache_storage"] = cache_storage
        if (
            review_human_input
            and plan["action_type"] == "run_serverless_job"
            and plan["status"] in ("quoted", "awaiting_approval", "approved")
        ):
            from serverless.job_plans import read_request

            view["inference_request"] = read_request(plan)
        return {"ok": True, "plan": view}


def approve(
    plan_id: str,
    *,
    principal: Principal,
    is_human: bool = False,
    expected_version: int | None = None,
) -> dict[str, Any]:
    """§14.2 approval. Server-bound; ``confirm:true`` never reaches here.

    A standing-policy plan re-checks its policy and self-approves only inside
    the ceilings; anything else needs a human. Idempotent: approving an
    already-approved plan is a no-op success.
    """
    deferred_expired = False
    updated: dict[str, Any] | None = None
    with control_plane_transaction() as conn:
        plan = _load_owned_for_update(conn, plan_id, principal)
        status = str(plan["status"])
        if expected_version is not None and int(plan["version"]) != int(expected_version):
            raise PlanConflict(
                "stale_plan_version",
                f"expected version {expected_version}, current version is {plan['version']}",
            )

        if status == "approved":
            return {"ok": True, "plan": _plan_view(plan), "idempotent": True}
        if status not in ("quoted", "awaiting_approval"):
            raise PlanConflict("plan_not_approvable", f"a {status} plan cannot be approved")
        if plans_repo.is_expired(plan):
            # Lazy expiry on access: persist the terminal transition durably
            # (it commits with this transaction), then refuse *after* the block
            # so the raise cannot roll the mark back.
            plans_repo.mark_expired(conn, plan_id)
            deferred_expired = True
        else:
            updated = _approve_locked(conn, plan, principal, is_human=is_human)

    if deferred_expired:
        raise PlanConflict("plan_expired", "the quote has expired; re-preview")
    assert updated is not None  # set on the non-expired branch
    return {"ok": True, "plan": _plan_view(updated), "idempotent": False}


def _approve_locked(
    conn,
    plan: dict[str, Any],
    principal: Principal,
    *,
    is_human: bool,
    verified_launch: str | None = None,
) -> dict[str, Any]:
    """Apply the approval transition on an already-locked, non-expired plan.

    Returns the updated plan row. May raise :class:`PlanConflict`
    (``auto_approval_denied`` / ``human_approval_required``) inside the caller's
    transaction; those are pure refusals with no state change, so the rollback
    the raise triggers is correct.
    """
    approval_mode = str(plan["approval_mode"])
    if plan["action_type"] in LAUNCH_ACTIONS:
        generation = launch_generation(conn, principal.tenant_id, lock=True)
        if generation or verified_launch:
            if not is_human or not generation or _launch_proof(plan, generation) != verified_launch:
                raise LaunchPlanError(
                    "launch_passphrase_required",
                    "Enter the launch passphrase on the Xcelsior approval page.",
                    status=403,
                )
            return plans_repo.mark_approved(
                conn,
                str(plan["plan_id"]),
                approved_by=principal.principal_id,
                approval_method="human",
                approval_session_id=verified_launch,
            )
    plan_id = str(plan["plan_id"])
    if approval_mode == "standing_policy":
        policy = plans_repo.load_client_policy(
            conn, client_id=plan.get("client_id"), tenant_id=str(plan["tenant_id"])
        )
        decision = spend_policy.evaluate(
            plan["canonical_args"],
            estimate_micros=int(plan["estimate_micros"] or 0),
            policy=policy,
        )
        if decision.approval_mode != "standing_policy":
            # The policy no longer covers this plan (removed, tightened, or the
            # estimate moved). Auto-approval is refused; a human must decide.
            raise PlanConflict(
                "auto_approval_denied",
                "plan is no longer within standing policy; requires human approval",
            )
        return plans_repo.mark_approved(
            conn,
            plan_id,
            approved_by=str(plan.get("client_id") or plan["principal_id"]),
            approval_method="standing_policy",
        )
    # Human (or a no-approval action). The transport has already authenticated
    # the caller and confirmed it is an interactive human for the human path.
    if approval_mode == "human" and not is_human:
        raise PlanConflict(
            "human_approval_required",
            "this plan requires an interactive human approval",
        )
    return plans_repo.mark_approved(
        conn,
        plan_id,
        approved_by=principal.principal_id,
        approval_method="human" if approval_mode == "human" else "none",
        approval_session_id=None,
    )


def revoke(plan_id: str, *, principal: Principal, reason: str = "") -> dict[str, Any]:
    """§14.2 revoke. Idempotent; a consumed/terminal plan cannot be revoked."""
    with control_plane_transaction() as conn:
        plan = _load_owned_for_update(conn, plan_id, principal)
        status = str(plan["status"])
        if status == "revoked":
            return {"ok": True, "plan": _plan_view(plan), "idempotent": True}
        if status not in ("quoted", "awaiting_approval", "approved"):
            raise PlanConflict("plan_not_revocable", f"a {status} plan cannot be revoked")
        updated = plans_repo.mark_revoked(conn, plan_id, reason=reason or "revoked by owner")
        return {"ok": True, "plan": _plan_view(updated), "idempotent": False}


def _comparable_requote_micros(
    plan: dict[str, Any], spec: dict[str, Any], requote: quoting.Quote
) -> int:
    """The re-quote, scaled to the runway the plan approved.

    A capped plan's estimate is its limit, which never moves, so comparing
    estimates would never see a rate rise: the same money would silently buy
    less time than the person was told. Price the approved runway at the new
    rate instead, so a rise beyond tolerance still produces a replacement plan.
    """
    if not spec.get("max_spend_micros"):
        return requote.estimate_micros
    approved_hourly = quoting.hourly_micros_from_version(plan.get("pricing_version"))
    if not approved_hourly:
        return requote.estimate_micros
    return math.ceil(
        requote.hourly_burn_micros * int(plan["estimate_micros"] or 0) / approved_hourly
    )


def _deterministic_job_id(plan_id: str) -> str:
    """A stable job id per plan, so a replayed execute upserts one job row.

    Hex from the first character. The worker and the SSH gateway both derive
    an interactive instance's port from the id's first four characters read as
    hex (``hosts/ssh_gateway.expected_public_ssh_port``), and agents already on
    hosts do too. The ``job-`` prefix this once carried made every interactive
    launch through a plan fail before its container started ("invalid literal
    for int() with base 16: 'job-'"), and the gateway could never route one.
    """
    return hashlib.sha256(plan_id.encode()).hexdigest()[:12]


def _submit_refusal(exc: Exception) -> LaunchPlanError | None:
    """The typed refusal for a submit failure ``/instance`` already maps.

    ``submit_job`` refuses some launches with plain exceptions, and the
    ``/instance`` route turns them into 402, 503 and 409. Plan execution let
    them through, so an approved plan answered 500 "Internal Server Error" to
    every MCP caller: found 2026-11-24 by the live rehearsal, launching with the
    scheduler paused. Same statuses here, so both paths report a refusal the
    same way. Anything else is a real fault and stays a 500.
    """
    from rate_quote import FundingRequired, RateUnavailable, SchedulingUnavailable

    if isinstance(exc, FundingRequired):
        return LaunchPlanError("funding_required", str(exc), status=402)
    if isinstance(exc, SchedulingUnavailable):
        return LaunchPlanError("scheduling_unavailable", str(exc), status=503, retryable=True)
    if isinstance(exc, RateUnavailable):
        return LaunchPlanError("launch_refused", str(exc), status=409)
    return None


def _submit_from_spec(
    spec: dict[str, Any],
    *,
    job_id: str,
    owner: str,
    trace_id: str | None = None,
    placement_preference: dict[str, Any] | None = None,
):
    """Create the job through the one job-creation authority (B0.2 rule 11).

    Maps the canonical spec onto ``submit_job`` — the same call the REST
    ``/instance`` path makes — passing a deterministic ``job_id`` so a retry
    upserts rather than duplicates. Does *not* call ``process_queue``: §10.1
    enqueues durably and lets the scheduler claim it.
    """
    from scheduler import submit_job

    return submit_job(
        spec.get("name"),
        float(spec.get("vram_needed_gb") or 0),
        int(spec.get("priority") or 0),
        max_rate_micros=spec.get("max_rate_micros") or None,
        whole_machine=bool(spec.get("whole_machine")),
        # Passed **beside** the spec, never folded into it: the spec feeds
        # `canonicalize`/`spec_hash`, and a preference inside it would make two
        # identical workloads asking for different reliability hash apart, so an
        # approved plan would stop matching its rerun.
        placement_preference=placement_preference,
        num_gpus=int(spec.get("num_gpus") or 1),
        gpu_model=spec.get("gpu_model") or None,
        gpu_type_id=spec.get("gpu_type_id") or None,
        nfs_server=spec.get("nfs_server") or None,
        nfs_path=spec.get("nfs_path") or None,
        nfs_mount_point=spec.get("nfs_mount_point") or None,
        image=spec.get("image") or None,
        interactive=bool(spec.get("interactive", True)),
        command=spec.get("command") or None,
        ssh_port=int(spec.get("ssh_port") or 22),
        owner=owner,
        volume_ids=list(spec.get("volume_ids") or []),
        encrypted_workspace=bool(spec.get("encrypted_workspace", False)),
        init_script=spec.get("init_script") or None,
        git_repo=spec.get("git_repo") or None,
        auto_launch=list(spec.get("auto_launch") or []),
        exposed_ports=list(spec.get("exposed_ports") or []),
        source_template_id=spec.get("template_image_id") or None,
        pricing_mode=spec.get("pricing_mode") or "on_demand",
        region=spec.get("region") or "",
        trace_id=trace_id,
        job_id=job_id,
        max_spend_micros=spec.get("max_spend_micros") or None,
        restart_elsewhere_on_host_failure=spec.get("restart_elsewhere_on_host_failure") is True,
        admitted_launch_spec=spec,
    )


def execute(
    plan_id: str, *, principal: Principal, unlock: LaunchUnlock | None = None
) -> dict[str, Any]:
    """§14.3 execute. Exactly-once: repeated execute returns the original job.

    The plan is row-locked for the whole operation, so concurrent executes of
    one plan serialize and the loser sees ``succeeded`` and replays the stored
    response. The wallet hold and the job are both keyed to the plan
    (idempotency key / deterministic id), so even the rare crash between them
    replays without a second hold or job — the single-transaction version is
    deferred with the billing-engine ``conn=`` variant (B9.5), exactly as the
    Lightning credit path chose in B9.3b-2. A price move beyond the plan's
    tolerance returns a *replacement plan* and charges nothing (§15.4).
    """
    from billing import get_billing_engine
    from money import micros_to_cad

    replacement_spec: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    deferred_expired = False
    spend_reservation = None

    with control_plane_transaction() as conn:
        plan = _load_owned_for_update(conn, plan_id, principal)
        if plan["action_type"] != "create_instance":
            raise PlanConflict(
                "wrong_action_type", "this plan does not authorize an instance launch"
            )
        status = str(plan["status"])

        # Exactly-once replay.
        if status == "succeeded":
            return {
                "ok": True,
                "job": plan.get("idempotent_response") or {"job_id": plan.get("job_id")},
                "plan": _plan_view(plan),
                "idempotent": True,
            }
        if unlock is not None:
            plan = unlock_for_execution(conn, plan, principal, unlock)
            status = str(plan["status"])
        if status in ("quoted", "awaiting_approval"):
            raise PlanConflict("plan_not_approved", "plan must be approved before execute")
        if status == "revoked":
            raise PlanConflict("plan_revoked", "a revoked plan cannot be executed")
        if status == "expired":
            raise PlanConflict("plan_expired", "the quote has expired; re-preview")
        if status != "approved":
            raise PlanConflict("plan_not_executable", f"a {status} plan cannot be executed")
        if plans_repo.is_expired(plan):
            # Lazy expiry on access: persist the terminal transition durably
            # (commits with this transaction) and refuse *after* the block, so
            # the raise cannot roll the mark back.
            plans_repo.mark_expired(conn, plan_id)
            deferred_expired = True
        else:
            require_launch_proof(conn, plan, unlock=unlock)
            spec = dict(plan["canonical_args"])
            if spec.get("spec_version") != CANON_SPEC_VERSION:
                # A plan quoted before a canonical-format change would
                # rebuild under today's version at submit and fail there as
                # a different spec. Name the real problem here instead: the
                # plan is outdated, and a fresh preview is the remedy.
                raise PlanConflict(
                    "plan_outdated",
                    "this plan was quoted under an older launch format; prepare a fresh preview",
                )
            if unlock is not None:
                _single_rental(spec)
            # Integrity: the spec must still hash to what was quoted (§14.3).
            if _spec_hash(spec) != str(plan["canonical_args_hash"]):
                raise PlanConflict("spec_hash_mismatch", "plan arguments failed integrity check")

            # Re-quote and enforce tolerance (§15.4).
            from rate_quote import RateUnavailable

            try:
                requote = quoting.quote_launch(spec)
            except RateUnavailable:
                # An immutable Price was superseded. Build a fresh preview
                # after releasing this transaction; never silently substitute.
                requote = None
            if unlock is not None and (
                requote is None
                or requote.pricing_version != plan["pricing_version"]
                or requote.currency != plan["currency"]
            ):
                # A protected approval covers exactly the displayed quote.
                # Raising here rolls the approval back too. Never auto-prepare
                # a replacement or open another prompt after an unlock.
                raise PlanConflict("quote_changed", "The rate changed. Prepare a new plan.")
            if requote is None or quoting.price_moved_beyond_tolerance(
                int(plan["estimate_micros"] or 0),
                _comparable_requote_micros(plan, spec, requote),
                int(plan["price_tolerance_bps"] or 0),
            ):
                # Do not consume, do not charge; a replacement plan is built
                # after this transaction releases the lock (avoids nesting txns).
                replacement_spec = {**spec, "max_rate_micros": None}
            else:
                tenant_id = str(plan["tenant_id"])
                job_id = _deterministic_job_id(plan_id)
                policy = plans_repo.load_client_policy(
                    conn,
                    client_id=plan.get("client_id"),
                    tenant_id=tenant_id,
                )
                # The envelope bounds what runs *without* a person. A plan a
                # human approved is that person's decision and is not refused
                # for crossing the ceiling the human set for unattended use;
                # without this a token with an envelope could never launch
                # past it at all, approval or not.
                if policy and plan.get("approval_method") == "standing_policy":
                    try:
                        spend_reservation = spend_counters.reserve(
                            plan_id=plan_id,
                            client_id=str(plan.get("client_id") or principal.principal_id),
                            tenant_id=tenant_id,
                            amount_micros=int(plan["estimate_micros"] or 0),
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
                # The hold is the estimate the person approved. For a launch
                # with a spending limit that is the limit itself, held for as
                # long as it can run, so the wallet shows one number: the one
                # the person was told. The control loop keeps it equal to what
                # is left while the instance runs.
                hold_micros = int(plan["estimate_micros"] or 0)
                hold_expires_in = 3600
                if spec.get("max_spend_micros"):
                    hourly = (
                        requote.hourly_burn_micros
                        if requote is not None
                        else quoting.hourly_micros_from_version(plan.get("pricing_version"))
                    )
                    hold_expires_in = spend_cap.hold_seconds(hold_micros, int(hourly or 0))
                if unlock is not None and plans_repo.is_expired(plan):
                    raise PlanConflict("plan_expired", "The quote expired. Prepare a new plan.")
                hold = get_billing_engine().create_wallet_hold(
                    tenant_id,
                    micros_to_cad(hold_micros),
                    idempotency_key=f"plan:{plan_id}",
                    job_id=job_id,
                    expires_in_sec=hold_expires_in,
                    reason="launch",
                )
                if not hold.get("held"):
                    if spend_reservation is not None:
                        spend_counters.release(spend_reservation)
                    raise LaunchPlanError(
                        "insufficient_funds",
                        "wallet balance minus active holds is below the estimate",
                        status=402,
                    )
                try:
                    _submit_from_spec(
                        spec,
                        job_id=job_id,
                        owner=tenant_id,
                        trace_id=plan.get("trace_id"),
                    )
                except Exception as exc:
                    # Match /instance: a failed submit releases the hold rather
                    # than stranding funds until expiry.
                    try:
                        get_billing_engine().release_wallet_hold(
                            str(hold["hold_id"]), reason="launch_execute_failed"
                        )
                    except Exception:
                        pass
                    if spend_reservation is not None:
                        spend_counters.release(spend_reservation)
                    refusal = _submit_refusal(exc)
                    if refusal is not None:
                        raise refusal from exc
                    raise
                updated = plans_repo.mark_consumed(
                    conn,
                    plan_id,
                    job_id=job_id,
                    wallet_hold_id=str(hold["hold_id"]),
                    idempotent_response={"job_id": job_id, "phase": "pending"},
                    idempotency_key=f"plan:{plan_id}",
                )
                result = {
                    "ok": True,
                    "job": {"job_id": job_id, "phase": "pending"},
                    "plan": _plan_view(updated),
                    "idempotent": False,
                }

    if deferred_expired:
        raise PlanConflict("plan_expired", "the quote has expired; re-preview")
    if replacement_spec is not None:
        replacement = preview(
            replacement_spec,
            principal=principal,
            trace_id=plan.get("trace_id"),
        )
        return {
            "ok": False,
            "code": "quote_changed",
            "detail": "the price moved beyond the approved tolerance; a new plan was created",
            "replacement_plan": replacement,
        }
    assert result is not None  # exactly one branch above ran
    return result
