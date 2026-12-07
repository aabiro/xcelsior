"""The payment webhooks are checked where it counts: at the provider.

A webhook registered under the wrong id refuses every real event exactly as it
refuses a forged one, so the synthetic monitor cannot tell the two apart from
outside. GET /api/billing/webhooks/health asks PayPal and Wise themselves and
answers a verdict only. The PayPal REST app is also shared with another
product, whose orders reach this webhook too: only an Xcelsior customer's
order may credit a wallet.
"""

from __future__ import annotations

import os

os.environ["XCELSIOR_ENV"] = "test"
os.environ["XCELSIOR_RATE_LIMIT_REQUESTS"] = "5000"

import httpx
import pytest
from fastapi.testclient import TestClient

from api import app
import routes.billing as billing_mod

client = TestClient(app)
OURS = "https://xcelsior.ca/api/billing/paypal/webhook"
EVENTS = ["CHECKOUT.ORDER.APPROVED", "CHECKOUT.ORDER.COMPLETED", "PAYMENT.CAPTURE.COMPLETED"]


@pytest.fixture
def paypal(monkeypatch):
    """PayPal switched on, with PayPal's webhook API answered locally."""
    monkeypatch.setattr(billing_mod, "_PAYPAL_CLIENT_ID", "client")
    monkeypatch.setattr(billing_mod, "_PAYPAL_CLIENT_SECRET", "secret")
    monkeypatch.setattr(billing_mod, "_PAYPAL_WEBHOOK_ID", "WH-1")
    monkeypatch.setattr(billing_mod, "_paypal_access_token", lambda: "token")
    monkeypatch.setenv("XCELSIOR_BASE_URL", "https://xcelsior.ca")
    monkeypatch.setattr(billing_mod, "_webhook_health_cache", {})
    state = {"status": 200, "hook": {"url": OURS, "event_types": [{"name": e} for e in EVENTS]}}
    state["calls"] = 0

    def fake_get(url, headers=None, timeout=None):
        state["calls"] += 1
        assert url.endswith("/v1/notifications/webhooks/WH-1")
        if state["status"] == "down":
            raise httpx.ConnectError("no route")
        return httpx.Response(state["status"], json=state["hook"])

    monkeypatch.setattr(billing_mod.httpx, "get", fake_get)
    return state


def test_a_webhook_paypal_knows_at_our_url_with_the_top_up_events_is_verified(paypal):
    assert billing_mod._paypal_webhook_health() == "verified"


def test_every_way_the_paypal_webhook_can_be_wrong_is_named(paypal, monkeypatch):
    paypal["status"] = 404
    assert billing_mod._paypal_webhook_health() == "unknown_id"
    paypal["status"] = 200
    paypal["hook"] = {"url": "https://elsewhere.example/hook", "event_types": []}
    assert billing_mod._paypal_webhook_health() == "wrong_url"
    paypal["hook"] = {"url": OURS, "event_types": [{"name": "CHECKOUT.ORDER.APPROVED"}]}
    assert billing_mod._paypal_webhook_health() == "missing_events"
    paypal["hook"] = {"url": OURS, "event_types": [{"name": "*"}]}
    assert billing_mod._paypal_webhook_health() == "verified"
    paypal["status"] = "down"
    assert billing_mod._paypal_webhook_health() == "unreachable"
    monkeypatch.setattr(billing_mod, "_PAYPAL_WEBHOOK_ID", "")
    assert billing_mod._paypal_webhook_health() == "unset"
    monkeypatch.setattr(billing_mod, "_PAYPAL_CLIENT_ID", "")
    assert billing_mod._paypal_webhook_health() == "off"


def test_the_endpoint_is_public_answers_verdicts_only_and_asks_paypal_once_per_ten_minutes(
    paypal, monkeypatch
):
    monkeypatch.setattr(billing_mod, "_wise_webhook_health", lambda: "off")
    first = client.get("/api/billing/webhooks/health")
    assert first.status_code == 200
    assert first.json() == {"paypal": "verified", "wise": "off"}
    assert "WH-1" not in first.text and OURS not in first.text
    for _ in range(5):
        assert client.get("/api/billing/webhooks/health").json()["paypal"] == "verified"
    assert paypal["calls"] == 1


def test_an_unreachable_provider_is_asked_again_within_a_minute_or_so(paypal, monkeypatch):
    paypal["status"] = "down"
    assert billing_mod._cached_health("paypal", billing_mod._paypal_webhook_health) == "unreachable"
    stamp, _ = billing_mod._webhook_health_cache["paypal"]
    import time

    age = time.monotonic() - stamp
    assert billing_mod._WEBHOOK_HEALTH_TTL - 61 <= age <= billing_mod._WEBHOOK_HEALTH_TTL


def test_wise_is_off_until_configured_and_then_must_be_subscribed(monkeypatch):
    import wise_payouts as wise

    monkeypatch.delenv("XCELSIOR_WISE_API_TOKEN", raising=False)
    assert billing_mod._wise_webhook_health() == "off"
    monkeypatch.setenv("XCELSIOR_WISE_API_TOKEN", "t")
    monkeypatch.setenv("XCELSIOR_WISE_PROFILE_ID", "42")
    monkeypatch.setenv("XCELSIOR_BASE_URL", "https://xcelsior.ca")
    subscriptions: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v3/profiles/42/subscriptions"
        return httpx.Response(200, json=subscriptions)

    real = wise.WiseClient.__init__

    def init(self, *, transport=None):
        real(self, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(wise.WiseClient, "__init__", init)
    assert billing_mod._wise_webhook_health() == "not_subscribed"
    subscriptions.append(
        {
            "trigger_on": "transfers#state-change",
            "delivery": {"url": "https://xcelsior.ca/api/billing/wise/webhook"},
        }
    )
    assert billing_mod._wise_webhook_health() == "subscribed"


def test_another_products_order_never_credits_a_wallet(monkeypatch):
    deposits: list[str] = []

    class Engine:
        def deposit(self, customer_id, *_a, **_k):
            deposits.append(customer_id)
            return {"balance_cad": 1.0}

    monkeypatch.setattr(billing_mod, "get_billing_engine", lambda: Engine())
    known = {"cust-abc12345"}
    monkeypatch.setattr(
        billing_mod.UserStore,
        "get_user_by_customer_id",
        staticmethod(lambda cid: {"customer_id": cid} if cid in known else None),
    )
    for foreign in ("4f0c2d1e-77aa|100|payg", "user-9|500|sub:pro", "cust-nobody00", ""):
        result = billing_mod._paypal_credit_capture(foreign, "ORDER-1", 10.0, "CAP-1")
        assert result["skipped"] is True, foreign
    assert deposits == []
    billing_mod._paypal_credit_capture("cust-abc12345", "ORDER-2", 10.0, "CAP-2")
    assert deposits == ["cust-abc12345"]


def test_the_provider_onboarding_event_is_handled_under_paypals_own_name(monkeypatch):
    monkeypatch.setattr(billing_mod, "_PAYPAL_CLIENT_ID", "client")
    monkeypatch.setattr(billing_mod, "_PAYPAL_CLIENT_SECRET", "secret")
    monkeypatch.setattr(billing_mod, "_paypal_verify_webhook_signature", lambda _r, _e: True)
    completed: list[dict] = []

    class Manager:
        def complete_onboarding_from_webhook(self, **kwargs):
            completed.append(kwargs)

    import paypal_connect

    monkeypatch.setattr(paypal_connect, "get_paypal_manager", lambda: Manager())
    r = client.post(
        "/api/billing/paypal/webhook",
        json={
            "event_type": "CUSTOMER.MERCHANT-INTEGRATION.PRODUCT-SUBSCRIPTION-UPDATED",
            "resource": {"tracking_id": "prov-1", "merchant_id": "M1"},
        },
    )
    assert r.status_code == 200, r.text
    assert completed and completed[0]["tracking_id"] == "prov-1"
