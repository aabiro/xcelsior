"""A password reset lets the account's owner sign in past the per-account limit.

Handles are public, so anyone can spend an account's password attempts and
lock its owner out of signing in for the window. The way back is the reset
link: it proves the mailbox and sets a password the stranger never tried. A
completed reset therefore clears the attempts counted against the account,
and the owner signs in with the new password at once. Without a reset the
limit still holds, for the right password too.
"""

from __future__ import annotations

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient

from api import app
from db import auth_connection

pytestmark = pytest.mark.needs_db

client = TestClient(app)
PASSWORD = "StrongPass123!"
NEW_PASSWORD = "NewStrongPass456!"


@pytest.fixture()
def account_limit(monkeypatch):
    import routes._deps as deps
    import routes.auth as auth

    namespace = f"test.login_account.{uuid.uuid4().hex}"
    monkeypatch.setattr(deps, "_LOGIN_ACCOUNT_ATTEMPTS", 3)
    monkeypatch.setattr(deps, "_LOGIN_ACCOUNT_STATE_NAMESPACE", namespace)
    monkeypatch.setattr(auth, "_send_team_email", lambda **_kw: None)
    yield 3
    with auth_connection() as conn:
        conn.execute("DELETE FROM state WHERE namespace = %s", (namespace,))


@pytest.fixture()
def account():
    handle = f"reset{uuid.uuid4().hex[:10]}"
    email = f"reset-limit-{uuid.uuid4().hex[:10]}@example.com"
    r = client.post(
        "/api/auth/register",
        json={"email": email, "password": PASSWORD, "name": "Reset Test", "username": handle},
    )
    client.cookies.clear()
    assert r.status_code == 200, r.text
    user_id = r.json()["user"]["user_id"]
    yield {"email": email, "handle": handle, "user_id": user_id}
    with auth_connection() as conn:
        conn.execute("DELETE FROM username_history WHERE user_id = %s", (user_id,))
        conn.execute("DELETE FROM users WHERE user_id = %s", (user_id,))


def _login(identifier: str, password: str):
    r = client.post("/api/auth/login", json={"identifier": identifier, "password": password})
    client.cookies.clear()
    return r


def _spend_attempts(account: dict, limit: int) -> None:
    for _ in range(limit):
        assert _login(account["handle"], "WrongPass123!").status_code == 401
    assert _login(account["handle"], PASSWORD).status_code == 401, "the limit should hold"


def test_a_completed_reset_lets_the_owner_sign_in_with_the_new_password(account_limit, account):
    _spend_attempts(account, account_limit)

    started = client.post("/api/auth/password-reset", json={"identifier": account["email"]})
    assert started.status_code == 200, started.text
    token = started.json()["reset_token"]
    done = client.post(
        "/api/auth/password-reset/confirm", json={"token": token, "new_password": NEW_PASSWORD}
    )
    assert done.status_code == 200, done.text

    r = _login(account["handle"], NEW_PASSWORD)
    assert r.status_code == 200, r.text


def test_a_reset_only_requested_does_not_lift_the_limit(account_limit, account):
    _spend_attempts(account, account_limit)
    started = client.post("/api/auth/password-reset", json={"identifier": account["email"]})
    assert started.status_code == 200, started.text
    assert _login(account["handle"], PASSWORD).status_code == 401
