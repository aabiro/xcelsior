"""Admin routes accept an admin at a first-party session, not an admin's agent key."""

from __future__ import annotations

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from api import app
from db import UserStore, auth_connection
from oauth_service import issue_agent_api_key, issue_user_tokens

client = TestClient(app)


def test_an_admins_agent_key_and_connector_cannot_open_admin_stats():
    email = f"admin-gate-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "AdminGate123!", "name": "Admin"},
    )
    assert reg.status_code == 200, reg.text[:300]
    UserStore.update_user(email, {"is_admin": True})
    user = dict(UserStore.get_user(email) or {})
    client_id = f"admg-{uuid.uuid4().hex[:8]}"
    try:
        with auth_connection() as conn:
            conn.execute(
                "INSERT INTO oauth_clients (client_id, client_name, client_type, scopes, "
                "created_at, updated_at) VALUES (%s, %s, 'public', %s, 0, 0)",
                (client_id, "admin gate", Jsonb(["instances:read", "offline_access"])),
            )
        agent = issue_agent_api_key(
            user=user, client_id=client_id, scopes=["instances:read"], name="admin-agent"
        )
        connector = issue_user_tokens(
            user,
            None,
            client_id=client_id,
            scopes=["instances:read", "offline_access"],
            session_type="browser",
        )
        client.cookies.clear()
        browser = client.get(
            "/api/admin/stats",
            headers={"Authorization": f"Bearer {reg.json()['access_token']}"},
        )
        agent_response = client.get(
            "/api/admin/stats",
            headers={"Authorization": f"Bearer {agent['access_token']}"},
        )
        connector_response = client.get(
            "/api/admin/stats",
            headers={"Authorization": f"Bearer {connector['access_token']}"},
        )
        assert browser.status_code == 200, browser.text[:300]
        assert agent_response.status_code == 403, agent_response.text[:200]
        assert connector_response.status_code == 403, connector_response.text[:200]
    finally:
        with auth_connection() as conn:
            conn.execute("DELETE FROM agent_api_keys WHERE client_id = %s", (client_id,))
            conn.execute("DELETE FROM oauth_refresh_tokens WHERE client_id = %s", (client_id,))
            conn.execute("DELETE FROM oauth_clients WHERE client_id = %s", (client_id,))
            conn.execute("DELETE FROM users WHERE email = %s", (email,))
