"""A social-only account's password login looks like a wrong password."""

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


def test_an_account_with_no_password_gets_the_same_refusal_as_a_wrong_password():
    social = f"social-login-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    password_account = f"password-login-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    password = "RealPassword123!"
    for email in (social, password_account):
        reg = client.post(
            "/api/auth/register",
            json={"email": email, "password": password, "name": "Login"},
        )
        assert reg.status_code == 200, reg.text[:300]
    UserStore.update_user(social, {"password_hash": "", "salt": "", "oauth_provider": "google"})
    client.cookies.clear()
    social_login = client.post(
        "/api/auth/login", json={"email": social, "password": "whatever-password"}
    )
    wrong = client.post(
        "/api/auth/login", json={"email": password_account, "password": "not-the-password"}
    )
    assert social_login.status_code == wrong.status_code == 401
    assert social_login.json() == wrong.json()
    assert "google" not in social_login.text.lower()
    assert "oauth" not in social_login.text.lower()
    with auth_connection() as conn:
        conn.execute("DELETE FROM users WHERE email IN (%s, %s)", (social, password_account))
