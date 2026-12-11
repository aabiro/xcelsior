"""A refresh token is accepted only at the token endpoint.

The refresh credential is also the row in `sessions`, so presenting it as a
Bearer token or as the session cookie used to resolve a `legacy_session`
with no scopes: the full account, including the wallet. An access token for
the same grant stays limited to what it was given.
"""

from __future__ import annotations

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_API_TOKEN", "test-token-not-for-production")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient

from psycopg.types.json import Jsonb

from api import app
from db import UserStore, auth_connection
from oauth_service import issue_user_tokens

client = TestClient(app)


@pytest.fixture()
def grant():
    email = f"refresh-not-session-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    password = "RefreshNotSession123!"
    reg = client.post("/api/auth/register", json={"email": email, "password": password})
    assert reg.status_code == 200, reg.text[:400]
    user = dict(UserStore.get_user(email))
    client_id = f"rt-not-session-{uuid.uuid4().hex[:8]}"
    with auth_connection() as conn:
        conn.execute(
            "INSERT INTO oauth_clients (client_id, client_name, client_type, "
            "scopes, created_at, updated_at) VALUES (%s, %s, 'public', %s, 0, 0)",
            (client_id, "Refresh probe", Jsonb(["instances:read", "offline_access"])),
        )
    bundle = issue_user_tokens(
        user,
        None,
        client_id=client_id,
        scopes=["instances:read", "offline_access"],
        session_type="browser",
    )
    yield {
        "user": user,
        "customer_id": user["customer_id"],
        "access_token": bundle["access_token"],
        "refresh_token": bundle["refresh_token"],
    }
    with auth_connection() as conn:
        conn.execute("DELETE FROM oauth_refresh_tokens WHERE client_id = %s", (client_id,))
        conn.execute("DELETE FROM sessions WHERE client_id = %s", (client_id,))
        conn.execute("DELETE FROM oauth_clients WHERE client_id = %s", (client_id,))
        conn.execute("DELETE FROM users WHERE email = %s", (email,))


def _wallet(token: str, customer_id: str, *, cookie: bool = False):
    if cookie:
        return client.get(
            f"/api/billing/wallet/{customer_id}",
            headers={"Cookie": f"xcelsior_session={token}"},
        )
    return client.get(
        f"/api/billing/wallet/{customer_id}",
        headers={"Authorization": f"Bearer {token}"},
    )


def test_a_refresh_token_sent_as_bearer_does_not_open_the_wallet(grant):
    access = _wallet(grant["access_token"], grant["customer_id"])
    assert access.status_code == 403, access.text[:300]
    refresh = _wallet(grant["refresh_token"], grant["customer_id"])
    assert refresh.status_code == 401, refresh.text[:300]


def test_a_refresh_token_sent_as_the_session_cookie_does_not_open_the_wallet(grant):
    refresh = _wallet(grant["refresh_token"], grant["customer_id"], cookie=True)
    assert refresh.status_code == 401, refresh.text[:300]


def test_introspecting_a_refresh_token_never_reports_a_legacy_session(grant):
    r = client.get(
        "/api/auth/introspect",
        headers={"Authorization": f"Bearer {grant['refresh_token']}"},
    )
    assert r.status_code == 401, r.text[:300]
    assert r.json().get("auth_type") != "legacy_session"
