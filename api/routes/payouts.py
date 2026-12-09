"""Routes: a provider's balance, withdrawals and payout statements.

* A **provider** sees their balance, chooses where withdrawals go and whether
  one is made on each payout day of their ladder tier (``hosts/ladder.py``),
  withdraws, cancels a withdrawal still held, and reads a statement for each
  one. Moving money needs a person at a first-party
  session: an API key or connector token may read, never withdraw.
* A **platform admin**, also a person at a first-party session, clears or
  rejects a withdrawal held for review, pays or forfeits a failed job's held
  share, sets one provider's minimum, and records what a provider owes. Every
  one of those is written to the audit log with who did it.

No provider route takes an amount. See ``billing/provider_payouts.py``.
"""

from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

import provider_payouts as payouts
from routes._deps import (
    _is_platform_admin,
    _require_auth,
    _require_scope,
    append_user_audit_event,
)
from routes.providers import _require_provider_access
from routes.wise import _actor, _person_present

router = APIRouter()
log = logging.getLogger("xcelsior.payouts")


def _require_payout_admin(request: Request) -> dict:
    """A human platform admin at a first-party session, as Wise payouts require.
    No machine principal, agent key or connector token may direct a payout."""

    user = _require_auth(request)
    if not _is_platform_admin(user) or not _person_present(user):
        raise HTTPException(403, "A platform admin signed in to the dashboard is required")
    return user


def _raise(exc: payouts.PayoutError):
    raise HTTPException(exc.status_code, {"code": exc.reason, "message": str(exc)}) from exc


def _auto_withdraw_days() -> str:
    """Each tier's payout days in words, read from ``hosts/ladder.py``, never copied.

    Built when this module is imported, so it reads no cut: a bad
    ``XCELSIOR_PLATFORM_CUT`` is refused by the startup check, with its message.
    """
    from provider_expectations import payout_schedule

    return " ".join(f"{row['label']}: {row['payout_plain']}." for row in payout_schedule())


def _audit(user: dict, action: str, entity_id: str, **details) -> None:
    """Best effort, like every audit write: the change is already committed."""
    entity = "job" if action.startswith("admin.held_earning") else "provider"
    append_user_audit_event(action, entity, entity_id, user, data=details)


# ── Provider ─────────────────────────────────────────────────────────


class PayoutSettingsRequest(BaseModel):
    auto_withdraw: bool | None = None
    payout_method: Literal["", "stripe", "wise"] | None = None


class WithdrawRequest(BaseModel):
    method: Literal["stripe", "wise"]


@router.get("/api/providers/{provider_id}/balance", tags=["Providers"])
def api_provider_balance(provider_id: str, request: Request):
    """Balance, minimum, payout methods, open withdrawal and history."""
    user = _require_provider_access(request, provider_id)
    _require_scope(user, "providers:read")
    try:
        balance = payouts.get_balance(provider_id)
    except payouts.PayoutError as exc:
        _raise(exc)
    balance["earnings"] = payouts.balance_earnings(provider_id)
    return {"ok": True, "balance": balance}


@router.patch(
    "/api/providers/{provider_id}/payout-settings",
    tags=["Providers"],
    description=(
        "Where withdrawals go, and whether one is made automatically on each payout day "
        "of the provider's ladder tier. " + _auto_withdraw_days()
    ),
)
def api_provider_payout_settings(provider_id: str, body: PayoutSettingsRequest, request: Request):
    """Where withdrawals go, and whether one is made on each payout day of the provider's tier."""
    user = _require_provider_access(request, provider_id)
    _require_scope(user, "providers:write")
    if not _person_present(user):
        raise HTTPException(403, "Sign in to the dashboard to change how you are paid")
    try:
        balance = payouts.set_payout_settings(
            provider_id, auto_withdraw=body.auto_withdraw, payout_method=body.payout_method
        )
    except payouts.PayoutError as exc:
        _raise(exc)
    _audit(
        user,
        "provider.payout_settings",
        provider_id,
        auto_withdraw=balance["auto_withdraw"],
        payout_method=balance["payout_method"],
    )
    return {"ok": True, "balance": balance}


@router.post("/api/providers/{provider_id}/withdrawals", tags=["Providers"])
def api_provider_withdraw(provider_id: str, body: WithdrawRequest, request: Request):
    """Withdraw the whole balance to Stripe or Wise."""
    user = _require_provider_access(request, provider_id)
    _require_scope(user, "providers:write")
    if not _person_present(user):
        raise HTTPException(403, "Sign in to the dashboard to withdraw")
    try:
        withdrawal = payouts.request_withdrawal(
            provider_id, method=body.method, requested_by=f"user:{_actor(user)}"
        )
    except payouts.PayoutError as exc:
        _raise(exc)
    _audit(
        user,
        "provider.withdrawal_requested",
        provider_id,
        withdrawal_id=withdrawal["id"],
        rail=withdrawal["rail"],
        amount_micros=withdrawal["amount_micros"],
        status=withdrawal["status"],
    )
    return {"ok": True, "withdrawal": withdrawal}


@router.post("/api/providers/{provider_id}/withdrawals/{withdrawal_id}/cancel", tags=["Providers"])
def api_provider_cancel_withdrawal(provider_id: str, withdrawal_id: int, request: Request):
    """Cancel a withdrawal that is still held or in review."""
    user = _require_provider_access(request, provider_id)
    _require_scope(user, "providers:write")
    if not _person_present(user):
        raise HTTPException(403, "Sign in to the dashboard to cancel a withdrawal")
    try:
        withdrawal = payouts.cancel_withdrawal(
            withdrawal_id, actor=f"user:{_actor(user)}", provider_id=provider_id
        )
    except payouts.PayoutError as exc:
        _raise(exc)
    _audit(user, "provider.withdrawal_cancelled", provider_id, withdrawal_id=withdrawal_id)
    return {"ok": True, "withdrawal": withdrawal}


@router.get(
    "/api/providers/{provider_id}/withdrawals/{withdrawal_id}/statement", tags=["Providers"]
)
def api_provider_withdrawal_statement(provider_id: str, withdrawal_id: int, request: Request):
    """What one withdrawal paid for, job by job."""
    user = _require_provider_access(request, provider_id)
    _require_scope(user, "providers:read")
    try:
        statement = payouts.withdrawal_statement(withdrawal_id, provider_id=provider_id)
    except payouts.PayoutError as exc:
        _raise(exc)
    return {"ok": True, "statement": statement}


# ── Admin ────────────────────────────────────────────────────────────


class MinimumRequest(BaseModel):
    minimum_cad: str | None = Field(default=None, max_length=16)


class DeductionRequest(BaseModel):
    amount_cad: str = Field(min_length=1, max_length=16)
    reason: Literal["dispute", "host_fault_refund", "correction"]
    job_id: str = Field(default="", max_length=128)
    note: str = Field(default="", max_length=500)


class ReasonRequest(BaseModel):
    reason: str = Field(default="", max_length=500)


@router.get("/api/admin/withdrawals", tags=["Admin"])
def api_admin_withdrawals(
    request: Request,
    status: str | None = Query(default=None, max_length=16),
    limit: int = Query(default=100, ge=1, le=500),
):
    _require_payout_admin(request)
    return {"ok": True, "withdrawals": payouts.list_withdrawals(status=status, limit=limit)}


@router.get("/api/admin/held-earnings", tags=["Admin"])
def api_admin_held_earnings(request: Request, limit: int = Query(default=100, ge=1, le=500)):
    """Failed jobs' shares held until an admin pays or forfeits them."""
    _require_payout_admin(request)
    return {"ok": True, "held": payouts.list_held_earnings(limit=limit)}


@router.post("/api/admin/withdrawals/{withdrawal_id}/approve", tags=["Admin"])
def api_admin_approve_withdrawal(withdrawal_id: int, request: Request):
    user = _require_payout_admin(request)
    try:
        withdrawal = payouts.approve_withdrawal(withdrawal_id, approver=_actor(user))
    except payouts.PayoutError as exc:
        _raise(exc)
    _audit(
        user, "admin.withdrawal_approved", withdrawal["provider_id"], withdrawal_id=withdrawal_id
    )
    return {"ok": True, "withdrawal": withdrawal}


@router.post("/api/admin/withdrawals/{withdrawal_id}/reject", tags=["Admin"])
def api_admin_reject_withdrawal(withdrawal_id: int, body: ReasonRequest, request: Request):
    user = _require_payout_admin(request)
    try:
        withdrawal = payouts.cancel_withdrawal(
            withdrawal_id, actor=f"admin:{_actor(user)}", reason=body.reason
        )
    except payouts.PayoutError as exc:
        _raise(exc)
    _audit(
        user,
        "admin.withdrawal_rejected",
        withdrawal["provider_id"],
        withdrawal_id=withdrawal_id,
        reason=body.reason,
    )
    return {"ok": True, "withdrawal": withdrawal}


@router.put("/api/admin/providers/{provider_id}/payout-minimum", tags=["Admin"])
def api_admin_payout_minimum(provider_id: str, body: MinimumRequest, request: Request):
    """One provider's own withdrawal minimum; empty restores the platform's."""
    user = _require_payout_admin(request)
    try:
        balance = payouts.set_minimum(provider_id, body.minimum_cad)
    except payouts.PayoutError as exc:
        _raise(exc)
    _audit(user, "admin.payout_minimum", provider_id, minimum_micros=balance["minimum_micros"])
    return {"ok": True, "balance": balance}


@router.post("/api/admin/providers/{provider_id}/deductions", tags=["Admin"])
def api_admin_add_deduction(provider_id: str, body: DeductionRequest, request: Request):
    """Record an amount a provider owes; the next Stripe withdrawal nets it."""
    user = _require_payout_admin(request)
    try:
        balance = payouts.add_deduction(
            provider_id,
            amount_cad=body.amount_cad,
            reason=body.reason,
            actor=_actor(user),
            job_id=body.job_id,
            note=body.note,
        )
    except payouts.PayoutError as exc:
        _raise(exc)
    _audit(
        user,
        "admin.payout_deduction",
        provider_id,
        amount_cad=body.amount_cad,
        reason=body.reason,
        job_id=body.job_id,
    )
    return {"ok": True, "balance": balance}


@router.post("/api/admin/held-earnings/{job_id}/{decision}", tags=["Admin"])
def api_admin_resolve_held(job_id: str, decision: Literal["pay", "forfeit"], request: Request):
    """Pay a failed job's held share into the balance, or forfeit it."""
    user = _require_payout_admin(request)
    try:
        count = payouts.resolve_held_earning(job_id, pay=decision == "pay", actor=_actor(user))
    except payouts.PayoutError as exc:
        _raise(exc)
    _audit(user, f"admin.held_earning_{decision}", job_id, rows=count)
    return {"ok": True, "rows": count}
