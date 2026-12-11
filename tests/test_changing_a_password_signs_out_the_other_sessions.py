"""Changing the password drops every session except the one that changed it."""

from __future__ import annotations

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from fastapi.testclient import TestClient

from api import app
from db import UserStore

client = TestClient(app)


def test_changing_the_password_keeps_only_the_session_that_changed_it():
    email = f"pw-sessions-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    password = "PasswordOne123!"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": password, "name": "Sessions"},
    )
    assert reg.status_code == 200, reg.text[:300]
    first = client.post("/api/auth/login", json={"email": email, "password": password})
    second = client.post("/api/auth/login", json={"email": email, "password": password})
    assert first.status_code == 200 and second.status_code == 200
    client.cookies.clear()
    changed = client.post(
        "/api/auth/change-password",
        json={"current_password": password, "new_password": "PasswordTwo123!"},
        headers={"Authorization": f"Bearer {second.json()['access_token']}"},
    )
    assert changed.status_code == 200, changed.text[:300]
    old = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {first.json()['access_token']}"},
    )
    kept = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {second.json()['access_token']}"},
    )
    assert old.status_code == 401, old.text[:200]
    assert kept.status_code == 200, kept.text[:200]
    from db import auth_connection

    with auth_connection() as conn:
        conn.execute(
            "DELETE FROM oauth_refresh_tokens WHERE user_id = %s",
            (UserStore.get_user(email)["user_id"],),
        )
        conn.execute(
            "DELETE FROM sessions WHERE user_id = %s", (UserStore.get_user(email)["user_id"],)
        )
        conn.execute("DELETE FROM users WHERE email = %s", (email,))
