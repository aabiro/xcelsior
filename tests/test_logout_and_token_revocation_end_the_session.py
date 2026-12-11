"""Logout and token revocation end the session they name."""

from __future__ import annotations

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from fastapi.testclient import TestClient

from api import app
from db import auth_connection

client = TestClient(app)


def _login() -> tuple[str, str]:
    email = f"revoke-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "AccountGate123!", "name": "Revoke"},
    )
    assert reg.status_code == 200, reg.text[:300]
    login = client.post(
        "/api/auth/login",
        json={"email": email, "password": "AccountGate123!"},
    )
    assert login.status_code == 200, login.text[:300]
    client.cookies.clear()
    return email, login.json()["access_token"]


def test_logout_makes_the_access_token_stop_working():
    email, token = _login()
    headers = {"Authorization": f"Bearer {token}"}
    try:
        assert client.get("/api/auth/me", headers=headers).status_code == 200
        logged_out = client.post("/api/auth/logout", headers=headers)
        assert logged_out.status_code == 200, logged_out.text[:200]
        assert client.get("/api/auth/me", headers=headers).status_code == 401
    finally:
        with auth_connection() as conn:
            conn.execute("DELETE FROM users WHERE email = %s", (email,))


def test_revoking_a_token_succeeds_and_an_unknown_token_also_succeeds():
    email, token = _login()
    headers = {"Authorization": f"Bearer {token}"}
    try:
        unknown = client.post("/oauth/revoke", json={"token": "not-a-real-token"})
        assert unknown.status_code == 200, unknown.text[:200]
        revoked = client.post("/oauth/revoke", json={"token": token})
        assert revoked.status_code == 200, revoked.text[:200]
        assert client.get("/api/auth/me", headers=headers).status_code == 401
    finally:
        with auth_connection() as conn:
            conn.execute("DELETE FROM users WHERE email = %s", (email,))
