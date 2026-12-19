"""PayPal Connect manager unit tests."""

from __future__ import annotations

import json

import pytest

import paypal_connect as pc


class _FakeConn:
    def __init__(self):
        self.params = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params):
        self.params = params


def test_onboarding_persists_the_tracking_id_paypal_saw(monkeypatch):
    monkeypatch.setattr(pc, "PAYPAL_ENABLED", True)
    monkeypatch.setattr(pc, "_access_token", lambda: "tok")
    seen = {}

    class Resp:
        status_code = 201

        def json(self):
            return {"links": [{"rel": "action_url", "href": "https://paypal.example/go"}]}

    def post(url, headers=None, json=None, timeout=None):
        seen["body"] = json
        return Resp()

    monkeypatch.setattr(pc.httpx, "post", post)
    mgr = pc.PayPalConnectManager()
    mgr.tracking_id = lambda provider_id: "xcelsior-prov-1-once"
    fake = _FakeConn()
    mgr._conn = lambda: fake
    result = mgr.create_onboarding_link("prov-1", "seller@example.com")
    assert seen["body"]["tracking_id"] == "xcelsior-prov-1-once"
    assert result["tracking_id"] == "xcelsior-prov-1-once"
    assert fake.params[2] == "xcelsior-prov-1-once"


def test_not_authorized_logs_the_partner_scope_and_tells_the_provider_plainly(monkeypatch, caplog):
    monkeypatch.setattr(pc, "PAYPAL_ENABLED", True)
    monkeypatch.setattr(pc, "_access_token", lambda: "tok")
    raw = {
        "name": "NOT_AUTHORIZED",
        "debug_id": "f49ddf693ad4b",
        "message": "Authorization failed due to insufficient permissions.",
        "details": [
            {
                "issue": "NOT_AUTHORIZED",
                "description": "Authorization failed due to insufficient permissions.",
            }
        ],
    }

    class Resp:
        status_code = 403
        text = json.dumps(raw)

        def json(self):
            return raw

    monkeypatch.setattr(pc.httpx, "post", lambda *args, **kwargs: Resp())
    mgr = pc.PayPalConnectManager()
    with caplog.at_level("ERROR", logger="xcelsior.paypal_connect"):
        with pytest.raises(RuntimeError) as refused:
            mgr.create_onboarding_link("prov-1", "seller@example.com")
    # The provider reads plain words; the scope the app lacks goes to the log.
    assert str(refused.value) == pc.PAYOUTS_NOT_OPEN
    message = " ".join(record.getMessage() for record in caplog.records)
    assert "f49ddf693ad4b" in message
    assert "NOT_AUTHORIZED" in message
    assert "partner-referrals/readwrite" in message
    assert "insufficient permissions" not in message


def test_auth_assertion_jwt_shape():
    pc._PAYPAL_CLIENT_ID = "test-client-id"
    assertion = pc.auth_assertion(merchant_id="BEC6DEHNQBV32")
    parts = assertion.split(".")
    assert len(parts) == 3
    assert parts[2] == ""


def test_platform_payee_sandbox_prefers_email(monkeypatch):
    monkeypatch.setattr(pc, "_PAYPAL_MODE", "sandbox")
    monkeypatch.setattr(pc, "_PAYPAL_PLATFORM_MERCHANT_ID", "BEC6DEHNQBV32")
    monkeypatch.setattr(pc, "_PAYPAL_PLATFORM_PAYEE_EMAIL", "payee@example.com")
    assert pc.platform_payee() == {"email_address": "payee@example.com"}
