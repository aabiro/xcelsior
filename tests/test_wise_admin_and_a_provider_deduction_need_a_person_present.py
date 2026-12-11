"""The Wise admin console and a provider deduction require a person who is an admin.

Nothing here calls Wise. The payout functions are stubs that record the call.
"""

import time
import uuid

import pytest
from fastapi import HTTPException

import routes.payouts as payout_routes
import routes.wise as wise_routes

ADMIN = {"is_admin": True, "auth_type": "session", "session_type": "browser", "user_id": "admin-1"}
API_KEY = {"is_admin": True, "auth_type": "api_key", "user_id": "admin-1"}


def _as(monkeypatch, module, user):
    monkeypatch.setattr(module, "_require_auth", lambda _request: user)


def test_each_wise_admin_route_runs_for_a_signed_in_admin_and_refuses_an_api_key(monkeypatch):
    calls = []
    wise = wise_routes.wise
    monkeypatch.setattr(wise, "rail_status", lambda: calls.append("status") or {"ok": True})
    monkeypatch.setattr(wise, "list_payouts", lambda **_k: calls.append("list") or [])
    monkeypatch.setattr(
        wise,
        "batch_queued_settlements",
        lambda **_k: calls.append("batch") or {"created": [], "skipped": {}},
    )
    monkeypatch.setattr(
        wise,
        "approve_payout",
        lambda **_k: calls.append("approve")
        or {
            "provider_id": "p",
            "amount_micros": 1,
            "target_currency": "CAD",
        },
    )
    monkeypatch.setattr(
        wise, "reject_payout", lambda **_k: calls.append("reject") or {"provider_id": "p"}
    )
    monkeypatch.setattr(
        wise, "release_payout", lambda **_k: calls.append("release") or {"provider_id": "p"}
    )
    monkeypatch.setattr(wise, "sync_payout", lambda **_k: calls.append("sync") or {"id": 1})
    monkeypatch.setattr(
        wise,
        "link_recipient",
        lambda **_k: calls.append("link")
        or {
            "changed": False,
            "recipient": {
                "display_hint": "****",
                "target_currency": "CAD",
                "payouts_enabled_after": "later",
            },
        },
    )
    monkeypatch.setattr(wise_routes, "append_user_audit_event", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "stripe_connect.get_stripe_manager",
        lambda: type("M", (), {"get_provider": lambda self, _pid: {"id": "p"}})(),
    )

    _as(monkeypatch, wise_routes, ADMIN)
    assert wise_routes.api_admin_wise_status(object())["ok"] is True
    assert wise_routes.api_admin_wise_payouts(object())["ok"] is True
    assert wise_routes.api_admin_wise_batch(object())["ok"] is True
    assert wise_routes.api_admin_wise_approve(1, object())["ok"] is True
    assert (
        wise_routes.api_admin_wise_reject(1, wise_routes.WiseRejectRequest(reason="no"), object())[
            "ok"
        ]
        is True
    )
    assert (
        wise_routes.api_admin_wise_release(
            1, wise_routes.WiseReleaseRequest(confirm_no_transfer=True), object()
        )["ok"]
        is True
    )
    assert wise_routes.api_admin_wise_sync(1, object())["ok"] is True
    assert (
        wise_routes.api_admin_wise_link_recipient(
            "prov-1", wise_routes.WiseLinkRecipientRequest(recipient_id=1), object()
        )["ok"]
        is True
    )
    assert calls == ["status", "list", "batch", "approve", "reject", "release", "sync", "link"]

    _as(monkeypatch, wise_routes, API_KEY)
    with pytest.raises(HTTPException) as exc:
        wise_routes.api_admin_wise_status(object())
    assert exc.value.status_code == 403


def test_a_signed_in_admin_records_a_deduction_and_an_api_key_cannot(monkeypatch):
    from db import _get_pg_pool

    tag = uuid.uuid4().hex[:10]
    provider = f"deduct-{tag}"
    pool = _get_pg_pool()
    with pool.connection() as conn:
        conn.execute(
            """INSERT INTO provider_accounts
                 (provider_id, provider_type, stripe_account_id, status, email,
                  legal_name, country, province, created_at, default_currency)
               VALUES (%s, 'individual', '', 'active', %s, 'Deduct', 'CA', 'ON', %s, 'cad')""",
            (provider, f"{provider}@example.test", time.time()),
        )
        conn.commit()
    try:
        monkeypatch.setattr(payout_routes, "append_user_audit_event", lambda *_a, **_k: None)
        _as(monkeypatch, payout_routes, API_KEY)
        with pytest.raises(HTTPException) as exc:
            payout_routes.api_admin_add_deduction(
                provider,
                payout_routes.DeductionRequest(amount_cad="1.00", reason="correction"),
                object(),
            )
        assert exc.value.status_code == 403

        _as(monkeypatch, payout_routes, ADMIN)
        result = payout_routes.api_admin_add_deduction(
            provider,
            payout_routes.DeductionRequest(amount_cad="1.00", reason="correction"),
            object(),
        )
        assert result["ok"] is True
    finally:
        with pool.connection() as conn:
            conn.execute(
                "DELETE FROM provider_balance_adjustments WHERE provider_id = %s", (provider,)
            )
            conn.execute("DELETE FROM provider_accounts WHERE provider_id = %s", (provider,))
            conn.commit()
