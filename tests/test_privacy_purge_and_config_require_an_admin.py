"""Purging records and writing privacy config require an admin who is signed in."""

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
from oauth_service import issue_agent_api_key

client = TestClient(app)


def test_a_customer_and_an_admin_agent_key_cannot_read_privacy_config():
    email = f"privacy-gate-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "PrivacyGate123!", "name": "Privacy"},
    )
    assert reg.status_code == 200, reg.text[:300]
    user = dict(UserStore.get_user(email) or {})
    client_id = f"priv-{uuid.uuid4().hex[:8]}"
    try:
        with auth_connection() as conn:
            conn.execute(
                "INSERT INTO oauth_clients (client_id, client_name, client_type, scopes, "
                "created_at, updated_at) VALUES (%s, %s, 'public', %s, 0, 0)",
                (client_id, "privacy", Jsonb(["privacy:read", "privacy:write"])),
            )
        agent = issue_agent_api_key(
            user=user,
            client_id=client_id,
            scopes=["privacy:read", "privacy:write"],
            name="privacy",
        )
        client.cookies.clear()
        customer = client.get(
            "/api/privacy/config/org-1",
            headers={"Authorization": f"Bearer {reg.json()['access_token']}"},
        )
        UserStore.update_user(email, {"is_admin": True})
        login = client.post(
            "/api/auth/login",
            json={"email": email, "password": "PrivacyGate123!"},
        )
        assert login.status_code == 200, login.text[:200]
        admin = client.get(
            "/api/privacy/config/org-1",
            headers={"Authorization": f"Bearer {login.json()['access_token']}"},
        )
        agent_response = client.post(
            "/api/privacy/purge-expired",
            headers={"Authorization": f"Bearer {agent['access_token']}"},
        )
        assert customer.status_code == 403, customer.text[:200]
        assert admin.status_code == 200, admin.text[:300]
        assert agent_response.status_code == 403, agent_response.text[:200]
    finally:
        with auth_connection() as conn:
            conn.execute("DELETE FROM agent_api_keys WHERE client_id = %s", (client_id,))
            conn.execute("DELETE FROM oauth_clients WHERE client_id = %s", (client_id,))
            conn.execute("DELETE FROM users WHERE email = %s", (email,))
