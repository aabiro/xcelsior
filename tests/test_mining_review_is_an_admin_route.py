"""The mining review routes are admin routes. There is no separate UI for them."""

from __future__ import annotations

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from fastapi.testclient import TestClient

from api import app
from db import UserStore, auth_connection

client = TestClient(app)


def test_a_customer_cannot_list_mining_episodes_and_an_admin_can():
    email = f"mining-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "AccountGate123!", "name": "Mining"},
    )
    assert reg.status_code == 200, reg.text[:300]
    client.cookies.clear()
    customer = client.get(
        "/api/admin/security/mining",
        headers={"Authorization": f"Bearer {reg.json()['access_token']}"},
    )
    UserStore.update_user(email, {"is_admin": True})
    login = client.post("/api/auth/login", json={"email": email, "password": "AccountGate123!"})
    assert login.status_code == 200, login.text[:200]
    client.cookies.clear()
    admin = client.get(
        "/api/admin/security/mining",
        headers={"Authorization": f"Bearer {login.json()['access_token']}"},
    )
    try:
        assert customer.status_code == 403, customer.text[:200]
        assert admin.status_code == 200, admin.text[:300]
        assert "episodes" in admin.json()
    finally:
        with auth_connection() as conn:
            conn.execute("DELETE FROM users WHERE email = %s", (email,))
