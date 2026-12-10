"""Smoke coverage for routes/providers.py (UNTESTED_ENDPOINTS.md)."""

import os
import time
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest

from tests._stripe_cleanup import account_id_from_registration, delete_connected_account
from fastapi.testclient import TestClient

from api import app

client = TestClient(app)

OK_OR_HANDLED = {200, 400, 401, 403, 404, 422, 502, 503}


@pytest.fixture(scope="module")
def provider_user():
    email = f"provcov-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Prov Cov"},
    )
    login = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    provider_id = f"prov-{uuid.uuid4().hex[:8]}"
    reg_resp = client.post(
        "/api/providers/register",
        json={
            "provider_id": provider_id,
            "email": email,
            "provider_type": "individual",
            "legal_name": "Coverage Provider",
            "province": "ON",
        },
        headers=headers,
    )
    # Registration creates a real Connect account in the Stripe test account.
    # Captured here so teardown can remove it: without this the suite left one
    # behind per module per run, and the test dashboard had passed a hundred.
    stripe_account_id = account_id_from_registration(
        reg_resp.json() if reg_resp.status_code == 200 else {}
    )
    # The **server** decides the provider_id, so take it from the response
    # rather than assuming the one sent above was honoured. A non-admin caller
    # resolves to their existing provider_id or their canonical owner id — the
    # constraint that stops one account minting an unbounded number of Stripe
    # Connect accounts by varying this field, which is what filled the test
    # dashboard with 1,389 of them. A fixture that keeps using the id it
    # invented is asserting against an account that does not exist.
    if reg_resp.status_code == 200:
        provider_id = str(reg_resp.json().get("provider_id") or provider_id)
    if reg_resp.status_code != 200:
        from db import UserStore
        from stripe_connect import get_stripe_manager

        now = time.time()
        mgr = get_stripe_manager()
        with mgr._conn() as conn:
            conn.execute(
                """INSERT INTO provider_accounts
                   (provider_id, provider_type, stripe_account_id, status,
                    corporation_name, business_number, gst_hst_number,
                    email, legal_name, country, province, created_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'CA', %s, %s)
                   ON CONFLICT (provider_id) DO NOTHING""",
                (
                    provider_id,
                    "individual",
                    "",
                    "onboarding",
                    "",
                    "",
                    "",
                    email,
                    "Coverage Provider",
                    "ON",
                    now,
                ),
            )
            conn.commit()
        UserStore.update_user(email, {"provider_id": provider_id, "role": "provider"})

    # Session JWT may predate provider_id on the user row — refresh token.
    login2 = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    headers = {"Authorization": f"Bearer {login2.json()['access_token']}"}
    yield {
        "email": email,
        "provider_id": provider_id,
        "headers": headers,
    }
    delete_connected_account(stripe_account_id)


def test_providers_list(provider_user):
    from db import UserStore

    r = client.get("/api/providers", headers=provider_user["headers"])
    assert r.status_code == 200
    assert r.json().get("ok") is True
    assert "count" in r.json()

    db_user = UserStore.get_user(provider_user["email"]) or {}
    if db_user.get("provider_id"):
        assert (
            r.json()["count"] >= 1
        ), f"user row has provider_id={db_user.get('provider_id')!r} but list returned empty"


def test_providers_get(provider_user, monkeypatch):
    monkeypatch.delenv("XCELSIOR_PAYPAL_PAYOUTS_ENABLED", raising=False)
    pid = provider_user["provider_id"]
    r = client.get(f"/api/providers/{pid}", headers=provider_user["headers"])
    assert r.status_code == 200
    assert r.json().get("ok") is True
    assert r.json()["provider"]["provider_id"] == pid
    # The earnings page reads this to offer PayPal setup only once it is open.
    assert r.json()["provider"]["paypal"]["payouts_open"] is False


def test_providers_earnings(provider_user):
    pid = provider_user["provider_id"]
    r = client.get(
        f"/api/providers/{pid}/earnings",
        headers=provider_user["headers"],
    )
    assert r.status_code == 200
    assert r.json().get("ok") is True


def test_providers_abandon_onboarding(provider_user):
    pid = provider_user["provider_id"]
    r = client.post(
        f"/api/providers/{pid}/abandon-onboarding",
        headers=provider_user["headers"],
    )
    assert r.status_code in OK_OR_HANDLED
    assert r.status_code != 500


def test_providers_resume_onboarding(provider_user):
    pid = provider_user["provider_id"]
    r = client.post(
        f"/api/providers/{pid}/resume-onboarding",
        headers=provider_user["headers"],
    )
    assert r.status_code in OK_OR_HANDLED
    assert r.status_code != 500


def test_providers_incorporation_missing_file(provider_user):
    pid = provider_user["provider_id"]
    r = client.post(
        f"/api/providers/{pid}/incorporation",
        headers=provider_user["headers"],
        json={"file_id": "nonexistent-file-id"},
    )
    assert r.status_code in OK_OR_HANDLED
    assert r.status_code != 500


def test_the_per_job_payout_route_is_gone(provider_user):
    # Provider money leaves only through the balance and its withdrawals.
    pid = provider_user["provider_id"]
    r = client.post(
        f"/api/providers/{pid}/payout",
        headers=provider_user["headers"],
    )
    assert r.status_code == 410
    assert f"/api/providers/{pid}/withdrawals" in r.text


def test_providers_paypal_status(provider_user):
    pid = provider_user["provider_id"]
    r = client.get(
        f"/api/providers/{pid}/paypal",
        headers=provider_user["headers"],
    )
    assert r.status_code == 200
    body = r.json()
    assert body.get("ok") is True
    assert "paypal_enabled" in body
    assert "paypal_payouts_open" in body
    assert body["paypal"]["provider_id"] == pid


def test_providers_paypal_onboard_unconfigured(provider_user, monkeypatch):
    import paypal_connect

    monkeypatch.setattr(paypal_connect, "PAYPAL_ENABLED", False)
    pid = provider_user["provider_id"]
    r = client.post(
        f"/api/providers/{pid}/paypal/onboard",
        headers=provider_user["headers"],
    )
    # Unconfigured PayPal never opens payout setup, so the answer is the plain refusal.
    assert r.status_code == 409, r.text


def test_providers_paypal_refresh(provider_user):
    pid = provider_user["provider_id"]
    r = client.post(
        f"/api/providers/{pid}/paypal/refresh",
        headers=provider_user["headers"],
    )
    assert r.status_code == 200
    body = r.json()
    assert body.get("ok") is True
    assert body["paypal"]["provider_id"] == pid


def test_the_per_job_payout_route_is_gone_on_every_rail(provider_user):
    pid = provider_user["provider_id"]
    for rail in ("stripe", "paypal", "wise"):
        r = client.post(
            f"/api/providers/{pid}/payout",
            params={"job_id": "job-payout-cov", "payment_rail": rail},
            headers=provider_user["headers"],
        )
        assert r.status_code == 410, rail


def test_providers_webhook_no_signature():
    r = client.post(
        "/api/providers/webhook",
        content=b"{}",
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code in OK_OR_HANDLED
    assert r.status_code != 500


def test_providers_register_idempotent_shape(provider_user, request):
    """Register path is exercised at fixture setup; assert route still handles repeat."""
    email = provider_user["email"]
    pid = f"prov-{uuid.uuid4().hex[:8]}"
    r = client.post(
        "/api/providers/register",
        json={
            "provider_id": pid,
            "email": email,
            "provider_type": "individual",
            "legal_name": "Second",
            "province": "ON",
        },
        headers=provider_user["headers"],
    )
    # A **second** registration, which leaked its own Connect account after the
    # fixture's was fixed. Found by counting accounts before and after a run,
    # not by reading the file — which is how it was missed the first time.
    _account = account_id_from_registration(r.json() if r.status_code == 200 else {})
    if _account:
        request.addfinalizer(lambda: delete_connected_account(_account))
    assert r.status_code in OK_OR_HANDLED
    assert r.status_code != 500
