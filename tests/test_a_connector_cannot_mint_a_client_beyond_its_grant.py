"""A connector cannot create an OAuth client that holds more than its own grant.

Creating a client is an account act, so a connector is refused before the
client is stored. The ceiling is also enforced inside scope delegation, so a
caller that reaches the store still cannot hand a client a scope it does not
hold. A browser session can create the same client.
"""

from __future__ import annotations

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_API_TOKEN", "test-token-not-for-production")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from api import app
from db import UserStore, auth_connection
from oauth_service import issue_user_tokens

client = TestClient(app)

_BODY = {
    "client_name": "escalated",
    "redirect_uris": ["https://example.com/cb"],
    "grant_types": ["client_credentials"],
    "scopes": ["billing:write", "instances:write"],
    "client_type": "public",
}


def test_an_instances_read_token_cannot_create_a_client_with_billing_write():
    email = f"grant-ceiling-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "GrantCeiling123!", "name": "Ceiling"},
    )
    assert reg.status_code == 200, reg.text[:300]
    user = dict(UserStore.get_user(email))
    client_id = f"ceil-{uuid.uuid4().hex[:8]}"
    with auth_connection() as conn:
        conn.execute(
            "INSERT INTO oauth_clients (client_id, client_name, client_type, "
            "scopes, created_at, updated_at) VALUES (%s, %s, 'public', %s, 0, 0)",
            (client_id, "Ceiling probe", Jsonb(["instances:read", "offline_access"])),
        )
    token = issue_user_tokens(
        user,
        None,
        client_id=client_id,
        scopes=["instances:read", "offline_access"],
        session_type="browser",
    )["access_token"]
    try:
        refused = client.post(
            "/api/oauth/clients",
            json=_BODY,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert refused.status_code == 403, refused.text[:300]
        allowed = client.post(
            "/api/oauth/clients",
            json=_BODY,
            headers={"Authorization": f"Bearer {reg.json()['access_token']}"},
        )
        assert allowed.status_code == 200, allowed.text[:400]
        assert set(allowed.json()["client"]["scopes"]) >= {"billing:write", "instances:write"}
    finally:
        with auth_connection() as conn:
            conn.execute(
                "DELETE FROM oauth_clients WHERE created_by_user_id = %s",
                (user["user_id"],),
            )
            conn.execute("DELETE FROM oauth_refresh_tokens WHERE client_id = %s", (client_id,))
            conn.execute("DELETE FROM sessions WHERE client_id = %s", (client_id,))
            conn.execute("DELETE FROM oauth_clients WHERE client_id = %s", (client_id,))
            conn.execute("DELETE FROM users WHERE email = %s", (email,))
