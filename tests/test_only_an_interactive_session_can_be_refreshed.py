"""Only a person at a first-party session can be refreshed into a new session.

`POST /api/auth/refresh` used to renew whatever bearer it was given. An agent
key, a user API key, a connector token, a client-credentials token and the
static master token each have to be refused, and none of them may write a
new session row.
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
from oauth_service import (
    get_client,
    issue_agent_api_key,
    issue_client_credentials_jwt,
    issue_user_tokens,
)

client = TestClient(app)


def _session_count(user_id: str) -> int:
    with auth_connection() as conn:
        row = conn.execute(
            "SELECT count(*) AS n FROM sessions WHERE user_id = %s", (user_id,)
        ).fetchone()
    return int(row["n"])


@pytest.fixture()
def account():
    email = f"refresh-gate-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "RefreshGate123!", "name": "Refresh"},
    )
    assert reg.status_code == 200, reg.text[:300]
    user = dict(UserStore.get_user(email))
    connector_id = f"rg-{uuid.uuid4().hex[:8]}"
    with auth_connection() as conn:
        conn.execute(
            "INSERT INTO oauth_clients (client_id, client_name, client_type, "
            "scopes, created_at, updated_at) VALUES (%s, %s, 'public', %s, 0, 0)",
            (connector_id, "Refresh gate", Jsonb(["instances:read", "offline_access"])),
        )
    bundle = issue_user_tokens(
        user,
        None,
        client_id=connector_id,
        scopes=["instances:read", "offline_access"],
        session_type="browser",
    )
    agent = issue_agent_api_key(
        user=user, client_id=connector_id, scopes=["instances:read"], name="refresh gate"
    )
    machine = issue_client_credentials_jwt(get_client(connector_id), ["instances:read"])
    api_key = f"xck_{uuid.uuid4().hex}"
    UserStore.create_api_key({"key": api_key, "name": "legacy", "user_id": user["user_id"]})
    yielded = {
        "email": email,
        "user_id": user["user_id"],
        "connector_id": connector_id,
        "tokens": {
            "agent key": agent["access_token"],
            "user API key": api_key,
            "connector token": bundle["access_token"],
            "connector refresh token": bundle["refresh_token"],
            "client-credentials token": machine["access_token"],
            "master token": os.environ["XCELSIOR_API_TOKEN"],
        },
    }
    yield yielded
    with auth_connection() as conn:
        conn.execute("DELETE FROM api_keys WHERE user_id = %s", (user["user_id"],))
        conn.execute("DELETE FROM agent_api_keys WHERE client_id = %s", (connector_id,))
        conn.execute("DELETE FROM oauth_refresh_tokens WHERE client_id = %s", (connector_id,))
        conn.execute("DELETE FROM sessions WHERE user_id = %s", (user["user_id"],))
        conn.execute("DELETE FROM oauth_clients WHERE client_id = %s", (connector_id,))
        conn.execute("DELETE FROM users WHERE user_id = %s", (user["user_id"],))


@pytest.mark.parametrize(
    "kind",
    [
        "agent key",
        "user API key",
        "connector token",
        "connector refresh token",
        "client-credentials token",
        "master token",
    ],
)
def test_a_non_interactive_credential_cannot_be_refreshed_into_a_session(account, kind):
    before = _session_count(account["user_id"])
    client.cookies.clear()
    r = client.post(
        "/api/auth/refresh",
        headers={"Authorization": f"Bearer {account['tokens'][kind]}"},
    )
    assert r.status_code in (401, 403), (kind, r.status_code, r.text[:300])
    assert _session_count(account["user_id"]) == before, kind
