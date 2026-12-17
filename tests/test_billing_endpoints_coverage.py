"""Coverage for previously-untested billing endpoints (see UNTESTED_ENDPOINTS.md).

These 21 routes had no test reference. This suite smoke-tests each one through
the real app + Postgres: the clean ones assert 200 + shape; the optional
subsystems (crypto/Lightning, disabled in test) must degrade gracefully (503,
never an unhandled 500); input validation must return 4xx, never 500.

Regression: DELETE /api/billing/payment-methods/{id} previously let Stripe's
InvalidRequestError propagate (→500) AND detached by id without an ownership
check (IDOR). It must now return a clean 404 for an unknown/foreign id.
"""

import os

os.environ["XCELSIOR_ENV"] = "test"
os.environ["XCELSIOR_RATE_LIMIT_REQUESTS"] = "5000"
os.environ["XCELSIOR_AUTH_RATE_LIMIT_REQUESTS"] = "5000"

import uuid

import pytest
from fastapi.testclient import TestClient

from api import app

client = TestClient(app)

# Statuses that mean "endpoint is reachable and handled the request" — i.e. not
# a crash. 5xx other than a deliberate 503 (feature disabled) is a failure.
OK_OR_HANDLED = {200, 400, 401, 402, 404, 409, 422, 503}


@pytest.fixture(autouse=True)
def stripe_payment_intents_are_isolated(monkeypatch):
    from unittest.mock import Mock
    from routes.billing import get_stripe_manager

    manager = get_stripe_manager()
    create = Mock(
        side_effect=lambda customer, amount, description, **kwargs: {
            "stripe_intent_id": "pi_test_fixture",
            "client_secret": "fixture_only",
            "amount_cad": amount,
        }
    )
    monkeypatch.setattr(manager, "create_credit_deposit", create)


@pytest.fixture(scope="module")
def auth():
    # Billing reads the account from PostgreSQL, as production does, so the user
    # must be written there; without the pin it landed in the in-memory store.
    email = f"billcov-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Bill Cov"},
    )
    r = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    token = r.json()["access_token"]
    return email, {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module")
def two_users():
    """Two distinct accounts for cross-customer access-control tests."""
    users = []
    for label in ("a", "b"):
        email = f"billcov-{label}-{uuid.uuid4().hex[:10]}@xcelsior.ca"
        reg = client.post(
            "/api/auth/register",
            json={"email": email, "password": "StrongPass123!", "name": f"Bill {label}"},
        ).json()
        login = client.post(
            "/api/auth/login", json={"email": email, "password": "StrongPass123!"}
        ).json()
        token = login["access_token"]
        customer_id = reg["user"]["customer_id"]
        users.append(
            {
                "email": email,
                "customer_id": customer_id,
                "headers": {"Authorization": f"Bearer {token}"},
            }
        )
    return users[0], users[1]


# ── Public read endpoints (no auth) — must be 200 with a sane body ──────


def test_pricing_models():
    r = client.get("/api/pricing/models")
    assert r.status_code == 200
    assert r.json().get("ok") is True


def test_pricing_rates():
    r = client.get("/api/pricing/rates")
    assert r.status_code == 200
    assert r.json().get("ok") is True


def test_lightning_enabled_flag():
    r = client.get("/api/billing/lightning/enabled")
    assert r.status_code == 200
    assert "enabled" in r.json()


def test_paypal_enabled_flag():
    r = client.get("/api/billing/paypal/enabled")
    assert r.status_code == 200
    assert "enabled" in r.json()


def test_lightning_rate():
    # Lightning may be disabled in test → graceful 503, never a 500.
    r = client.get("/api/billing/lightning/rate")
    assert r.status_code in (200, 503)


# ── Optional crypto/Lightning subsystems: graceful when disabled ───────


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("GET", "/api/billing/crypto/rate", None),
        ("GET", "/api/billing/crypto/deposit/nonexistent-dep", None),
        ("GET", "/api/billing/lightning/deposit/nonexistent-dep", None),
        ("POST", "/api/billing/crypto/deposit", {"amount_cad": 10}),
        ("POST", "/api/billing/crypto/refresh/nonexistent-dep", {}),
        ("POST", "/api/billing/lightning/deposit", {"amount_cad": 10}),
    ],
)
def test_optional_payment_subsystems_degrade_gracefully(auth, method, path, body):
    _, headers = auth
    r = client.request(method, path, json=body, headers=headers)
    assert r.status_code in OK_OR_HANDLED, f"{method} {path} -> {r.status_code}: {r.text[:200]}"
    assert r.status_code < 500 or r.status_code == 503


# ── Authenticated billing endpoints ────────────────────────────────────


def test_list_payment_methods(auth):
    _, headers = auth
    r = client.get("/api/billing/payment-methods", headers=headers)
    assert r.status_code == 200
    assert isinstance(r.json().get("payment_methods", r.json().get("methods", [])), list)


def test_auto_topup_get(auth):
    _, headers = auth
    r = client.get("/api/v2/billing/auto-topup", headers=headers)
    assert r.status_code == 200


def test_auto_topup_configure(auth):
    _, headers = auth
    r = client.post(
        "/api/v2/billing/auto-topup",
        json={"enabled": True, "threshold_cad": 5, "topup_cad": 20},
        headers=headers,
    )
    # 422 would mean the body never reached the handler, so this endpoint would
    # be "covered" without being exercised at all.
    assert r.status_code != 422, f"auto-topup body was rejected by the model: {r.text[:300]}"
    assert r.status_code in (200, 400), r.text[:300]


def test_usage_summary(auth):
    email, headers = auth
    r = client.get(f"/api/billing/usage/{email}", headers=headers)
    assert r.status_code == 200


def test_generate_invoice(auth):
    email, headers = auth
    r = client.get(f"/api/billing/invoice/{email}", headers=headers)
    assert r.status_code == 200


def test_download_invoice(auth):
    email, headers = auth
    r = client.get(f"/api/billing/invoice/{email}/download", headers=headers)
    assert r.status_code in (200, 404)


def test_setup_intent(auth):
    _, headers = auth
    r = client.post("/api/billing/setup-intent", json={}, headers=headers)
    assert r.status_code in (200, 402, 503)


def test_payment_intent(auth):
    email, headers = auth
    r = client.post(
        "/api/billing/payment-intent",
        json={"customer_id": email, "amount_cad": 10},
        headers=headers,
    )
    # Reachable + handled; must not 500 (422 = validation, 402/503 = stripe state).
    assert r.status_code in OK_OR_HANDLED


def test_payment_intent_requires_auth():
    fresh = TestClient(app)
    r = fresh.post(
        "/api/billing/payment-intent",
        json={"customer_id": "victim@example.com", "amount_cad": 10},
    )
    assert r.status_code == 401


def test_payment_intent_forbidden_cross_account(two_users):
    user_a, user_b = two_users
    r = client.post(
        "/api/billing/payment-intent",
        json={"customer_id": user_b["customer_id"], "amount_cad": 10},
        headers=user_a["headers"],
    )
    assert r.status_code == 403


def test_a_top_up_under_five_dollars_is_refused_for_a_regular_user(auth):
    email, headers = auth
    r = client.post(
        "/api/billing/payment-intent",
        json={"customer_id": email, "amount_cad": 4.99},
        headers=headers,
    )
    assert r.status_code == 400
    body = r.json()
    message = body.get("error", {}).get("message") or body.get("detail") or ""
    assert "The minimum top-up is $5.00 CAD" in str(message)


def test_a_saved_card_charge_under_five_dollars_is_refused_before_any_card_is_looked_up(auth):
    _email, headers = auth
    r = client.post(
        "/api/v2/billing/top-up", json={"amount_cad": 4.99, "preview": True}, headers=headers
    )
    assert r.status_code == 400
    body = r.json()
    message = body.get("error", {}).get("message") or body.get("detail") or ""
    assert "The minimum top-up is $5.00 CAD" in str(message)


def test_topup_minimum_exempt_for_admin(auth):
    from db import UserStore
    from routes import _deps

    email, _headers = auth
    UserStore.set_admin(email, 1)
    UserStore.update_user(email, {"role": "admin"})
    login = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    user = UserStore.get_user(email) or {}
    customer_id = user.get("customer_id") or email
    r = client.post(
        "/api/billing/payment-intent",
        json={"customer_id": customer_id, "amount_cad": 0.25},
        headers=headers,
    )
    assert r.status_code in OK_OR_HANDLED
    if r.status_code == 400:
        body = r.json()
        message = body.get("error", {}).get("message") or body.get("detail") or ""
        assert "minimum top-up" not in str(message)


# ── Regression: detach must verify ownership + handle Stripe errors ────


def test_detach_unknown_payment_method_returns_404_not_500(auth):
    """Unknown/foreign payment method id must yield a clean 404, not a 500.

    Previously the Stripe InvalidRequestError propagated (500) and there was no
    ownership check (a user could detach another customer's card by id).
    """
    _, headers = auth
    r = client.delete("/api/billing/payment-methods/pm_nonexistent_xyz", headers=headers)
    assert r.status_code == 404, f"expected 404, got {r.status_code}: {r.text[:200]}"


def test_detach_requires_auth():
    # Fresh client so no session cookie leaks in from the module-scoped `client`.
    fresh = TestClient(app)
    r = fresh.delete("/api/billing/payment-methods/pm_whatever")
    assert r.status_code == 401


# ── Regression: customer-scoped billing routes require auth + ownership ─


_CUSTOMER_SCOPED_GETS = [
    "/api/billing/wallet/{cid}",
    "/api/billing/wallet/{cid}/history",
    "/api/billing/wallet/{cid}/depletion",
    "/api/billing/usage/{cid}",
    "/api/billing/invoice/{cid}",
    "/api/billing/invoices/{cid}",
    "/api/billing/invoice/{cid}/download",
]


@pytest.mark.parametrize("path_tpl", _CUSTOMER_SCOPED_GETS)
def test_customer_billing_get_requires_auth(path_tpl):
    fresh = TestClient(app)
    r = fresh.get(path_tpl.format(cid="victim@example.com"))
    assert r.status_code == 401


@pytest.mark.parametrize("path_tpl", _CUSTOMER_SCOPED_GETS)
def test_customer_billing_get_forbidden_cross_account(two_users, path_tpl):
    user_a, user_b = two_users
    r = client.get(path_tpl.format(cid=user_b["customer_id"]), headers=user_a["headers"])
    assert r.status_code == 403


def test_wallet_deposit_requires_auth():
    fresh = TestClient(app)
    r = fresh.post(
        "/api/billing/wallet/victim@example.com/deposit",
        json={"amount_cad": 10.0, "description": "probe"},
    )
    assert r.status_code == 401


def test_wallet_deposit_forbidden_cross_account(two_users):
    user_a, user_b = two_users
    r = client.post(
        f"/api/billing/wallet/{user_b['customer_id']}/deposit",
        json={"amount_cad": 10.0, "description": "probe"},
        headers=user_a["headers"],
    )
    assert r.status_code == 403


def test_billing_payment_rate_limit(auth, monkeypatch):
    """Payment-intent spam is throttled per customer."""
    import routes._deps as deps_mod

    monkeypatch.setattr(deps_mod, "_BILLING_PAYMENT_RATE_LIMIT_REQUESTS", 2)
    monkeypatch.setattr(deps_mod, "_BILLING_PAYMENT_RATE_LIMIT_WINDOW_SEC", 300)
    # Other suites can reset the default shared namespace between these calls.
    # Exercise the real shared limiter with a counter owned by this test run.
    monkeypatch.setattr(
        deps_mod,
        "_BILLING_PAYMENT_RATE_STATE_NAMESPACE",
        f"test.billing_payment_rate_limit.{uuid.uuid4().hex}",
    )
    deps_mod._BILLING_PAYMENT_RATE_BUCKETS.clear()

    email, headers = auth
    for _ in range(2):
        r = client.post(
            "/api/billing/payment-intent",
            json={"customer_id": email, "amount_cad": 10},
            headers=headers,
        )
        assert r.status_code in OK_OR_HANDLED
    r = client.post(
        "/api/billing/payment-intent",
        json={"customer_id": email, "amount_cad": 10},
        headers=headers,
    )
    assert r.status_code == 429


def test_wallet_deposit_blocked_in_production(two_users, monkeypatch):
    """Production must not credit wallets without payment proof (Stripe/PayPal/crypto)."""
    import types

    import routes.billing as billing_mod

    # Replaces *billing's reference* to the resolver, not the resolver itself.
    #
    # `monkeypatch.setenv("XCELSIOR_ENV", "production")` looks more honest but
    # tests something else: symmetric JWT verification is now also gated on
    # `is_relaxed_env()`, so a production environment correctly rejects this
    # fixture's dev-signed token and the request 401s before it ever reaches the
    # deposit policy. That is the system working — and it would make this test
    # pass for a reason unrelated to wallet deposits.
    monkeypatch.setattr(
        billing_mod,
        "env_config",
        types.SimpleNamespace(is_relaxed_env=lambda *a, **k: False),
    )
    user_a, _ = two_users
    r = client.post(
        f"/api/billing/wallet/{user_a['customer_id']}/deposit",
        json={"amount_cad": 10.0, "description": "probe"},
        headers=user_a["headers"],
    )
    assert r.status_code == 403
    body = r.json()
    message = body.get("detail") or body.get("error", {}).get("message", "")
    assert "disabled" in str(message).lower()


def test_credit_purchase_requires_current_completed_profile_before_stripe():
    from routes.billing import get_stripe_manager

    email = f"missing-billing-{uuid.uuid4().hex[:10]}@example.test"
    registered = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Billing Test Account"},
    )
    assert registered.status_code == 200
    user = registered.json()["user"]
    headers = {"Authorization": f"Bearer {registered.json()['access_token']}"}
    result = client.post(
        "/api/billing/payment-intent",
        json={"customer_id": user["customer_id"], "amount_cad": 10},
        headers=headers,
    )
    assert result.status_code == 422, result.text
    error = result.json()["error"]
    assert error["code"] == "profile_incomplete"
    assert "country" in error["missing_fields"]
    assert error["completion_url"] == "/onboarding/account"
    get_stripe_manager().create_credit_deposit.assert_not_called()


def test_credit_purchase_sends_the_complete_saved_address_to_stripe(auth):
    from db import UserStore
    from routes.billing import get_stripe_manager

    email, headers = auth
    UserStore.update_user(
        email,
        {
            "account_type": "individual",
            "onboarding_intent": "rent",
            "country": "CA",
            "province": "BC",
            "address_line1": "1 Test Street",
            "address_line2": "Unit Test",
            "city": "Vancouver",
            "postal_code": "V6B 1A1",
        },
    )
    user = UserStore.get_user(email)
    result = client.post(
        "/api/billing/payment-intent",
        json={"customer_id": user["customer_id"], "amount_cad": 10},
        headers=headers,
    )
    assert result.status_code == 200, result.text
    kwargs = get_stripe_manager().create_credit_deposit.call_args.kwargs
    assert kwargs["email"] == email
    assert kwargs["address"] == {
        "country": "CA",
        "province": "BC",
        "state": "BC",
        "line1": "1 Test Street",
        "line2": "Unit Test",
        "city": "Vancouver",
        "postal_code": "V6B 1A1",
    }
    assert kwargs["ip_address"] == ""
