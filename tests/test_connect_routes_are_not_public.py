"""The Stripe Connect sample is gone, and its webhook is the one route left.

`routes/stripe_connect_v2.py` was headed "Sample Integration" but was mounted in
the live app with the platform's real Stripe key. Its account routes were
admin-gated after `GET /api/connect/accounts` was found listing every connected
account's contact email to anyone, but two stayed open to any signed-in
caller: `GET /api/connect/products` returned every row of `connect_products`,
and `POST /api/connect/checkout` opened a Checkout Session on the platform's
Stripe for a destination charge. Nothing called any of it: not the dashboard,
the MCP server, the SDK or the docs. Provider payouts onboard through
`billing/stripe_connect.py`.

The sample was deleted. The thin-event webhook stays, open, because the live
Stripe destination points at it and a signature is the only thing Stripe can
present. Both halves are asserted here.
"""

from __future__ import annotations

import os
import uuid

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("XCELSIOR_ENV", "test")

from api import app

client = TestClient(app)

#: Every route the sample served, each of which must now be gone.
DELETED = [
    ("GET", "/api/connect/accounts", None),
    (
        "POST",
        "/api/connect/accounts",
        {"display_name": "Probe", "contact_email": "p@x.ca", "country": "CA"},
    ),
    ("GET", "/api/connect/accounts/acct_probe/onboarding-link", None),
    ("GET", "/api/connect/accounts/acct_probe/status", None),
    (
        "POST",
        "/api/connect/products",
        {"name": "Probe", "price_cents": 100, "currency": "cad", "account_id": "acct_probe"},
    ),
    ("GET", "/api/connect/products", None),
    ("POST", "/api/connect/checkout", {"product_id": "prod_probe", "quantity": 1}),
    ("GET", "/connect/dashboard", None),
    ("GET", "/connect/storefront", None),
    ("GET", "/connect/success", None),
]


@pytest.fixture
def signed_in_non_admin():
    email = f"connect-probe-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    r = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Connect Probe"},
    )
    token = r.json().get("access_token")
    assert token, f"could not register: {r.status_code} {r.text[:200]}"
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.parametrize("method, path, body", DELETED, ids=[f"{m} {p}" for m, p, _ in DELETED])
def test_the_connect_sample_routes_are_gone(signed_in_non_admin, method, path, body) -> None:
    kw = {"headers": signed_in_non_admin}
    if body is not None:
        kw["json"] = body
    r = client.request(method, path, **kw)
    assert r.status_code in (404, 405), (
        f"{method} {path} answered {r.status_code}; the Stripe Connect sample it "
        "belonged to was deleted"
    )


def test_the_webhook_is_the_only_connect_route_left() -> None:
    from routes.stripe_connect_v2 import router

    served = sorted((sorted(r.methods)[0], r.path) for r in router.routes)
    assert served == [("POST", "/api/connect/webhooks")]


@pytest.mark.parametrize(
    "method, path, body",
    [("POST", "/api/connect/webhooks", {})],
    ids=["POST /api/connect/webhooks"],
)
def test_the_webhook_stays_reachable(method, path, body) -> None:
    """Gating it would break Stripe, which arrives with a signature and no session.

    Not a specific code: without a configured Stripe key it answers 503, and an
    unsigned event is refused with 400. Both are the handler deciding, not a gate.
    """
    kw = {}
    if body is not None:
        kw["json"] = body
    r = client.request(method, path, **kw)
    assert r.status_code not in (401, 403), (
        f"{method} {path} now requires authentication; Stripe's webhook arrives "
        "without a session"
    )
