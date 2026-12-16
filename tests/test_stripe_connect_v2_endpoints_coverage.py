"""Smoke coverage for the Stripe Connect thin webhook in routes/stripe_connect_v2.py."""

import os

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_STRIPE_SECRET_KEY", "sk_test_ci_placeholder_not_for_production")

import pytest
from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


class _FakeStripeClient:
    """Minimal Stripe client stub — avoids live API calls in CI."""

    class _V2Core:
        class events:
            @staticmethod
            def retrieve(event_id):
                class _Related:
                    id = "acct_cov_fake123"

                class _Event:
                    type = "v2.core.account[requirements].updated"
                    related_object = _Related()

                return _Event()

    def __init__(self):
        self.v2 = type("V2", (), {"core": self._V2Core})()

    def parse_event_notification(self, payload, sig_header, secret):
        class _Thin:
            type = "v2.core.account[requirements].updated"
            id = "evt_cov_fake"

        return _Thin()


@pytest.fixture
def fake_stripe(monkeypatch):
    import routes.stripe_connect_v2 as connect_mod

    fake = _FakeStripeClient()
    monkeypatch.setattr(connect_mod, "_stripe_client", fake)
    monkeypatch.setattr(connect_mod, "_get_stripe_client", lambda: fake)
    monkeypatch.setattr(connect_mod, "STRIPE_WEBHOOK_SECRET", "whsec_cov_test_secret")
    return fake


def test_connect_webhook_missing_signature(fake_stripe):
    r = client.post("/api/connect/webhooks", content=b"{}")
    assert r.status_code == 400


def test_connect_webhook_invalid_signature(monkeypatch):
    import routes.stripe_connect_v2 as connect_mod

    monkeypatch.setattr(connect_mod, "_stripe_client", None)
    monkeypatch.setattr(connect_mod, "STRIPE_WEBHOOK_SECRET", "whsec_cov_test_secret")
    r = client.post(
        "/api/connect/webhooks",
        content=b'{"id":"evt_1"}',
        headers={"stripe-signature": "bad-sig", "Content-Type": "application/json"},
    )
    assert r.status_code in (400, 502)


def test_connect_webhook_handled(fake_stripe, monkeypatch):
    import routes.stripe_connect_v2 as connect_mod

    monkeypatch.setattr(connect_mod, "STRIPE_WEBHOOK_SECRET", "whsec_cov_test_secret")

    class _Thin:
        type = "v2.core.account[requirements].updated"
        id = "evt_cov_fake"

    fake = connect_mod._get_stripe_client()
    monkeypatch.setattr(
        fake,
        "parse_event_notification",
        lambda payload, sig, secret: _Thin(),
    )

    r = client.post(
        "/api/connect/webhooks",
        content=b'{"id":"evt_cov_fake"}',
        headers={
            "stripe-signature": "t=1,v1=fake",
            "Content-Type": "application/json",
        },
    )
    assert r.status_code == 200
    assert r.json().get("ok") is True
