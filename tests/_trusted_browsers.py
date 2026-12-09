"""Accounts, sign-ins and "Trust this browser" cookies for the trusted-browser tests.

Every request is made with an empty cookie jar and the trusted-browser cookie
sent by hand, so each call is one browser saying exactly what it holds.
"""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

from api import app
from db import auth_connection

COOKIE = "xcelsior_trusted_browser"
PASSWORD = "StrongPass123!"
WRONG = "WrongPass123!"

client = TestClient(app)


@pytest.fixture()
def account_limit(monkeypatch):
    """Three attempts per account (and per trusted browser), in a private namespace."""
    import routes._deps as deps
    import routes.auth as auth

    namespace = f"test.login_account.{uuid.uuid4().hex}"
    monkeypatch.setattr(deps, "_LOGIN_ACCOUNT_ATTEMPTS", 3)
    monkeypatch.setattr(deps, "_LOGIN_ACCOUNT_STATE_NAMESPACE", namespace)
    monkeypatch.setattr(auth, "_send_team_email", lambda *_a, **_kw: None)
    yield 3
    with auth_connection() as conn:
        conn.execute("DELETE FROM state WHERE namespace = %s", (namespace,))


def make_account() -> dict:
    handle = f"trust{uuid.uuid4().hex[:10]}"
    email = f"trusted-browser-{uuid.uuid4().hex[:10]}@example.com"
    r = client.post(
        "/api/auth/register",
        json={"email": email, "password": PASSWORD, "name": "Trust Test", "username": handle},
    )
    client.cookies.clear()
    assert r.status_code == 200, r.text
    return {"email": email, "handle": handle, "user_id": r.json()["user"]["user_id"]}


def remove_account(account: dict) -> None:
    with auth_connection() as conn:
        for table in ("mfa_backup_codes", "mfa_methods", "mfa_challenges"):
            conn.execute(f"DELETE FROM {table} WHERE user_id = %s", (account["user_id"],))
        conn.execute("DELETE FROM username_history WHERE user_id = %s", (account["user_id"],))
        conn.execute("DELETE FROM users WHERE user_id = %s", (account["user_id"],))


@pytest.fixture()
def account():
    made = make_account()
    yield made
    remove_account(made)


def cookie_header(token: str | None) -> dict:
    return {"cookie": f"{COOKIE}={token}"} if token else {}


def set_cookies(response) -> dict[str, str]:
    """The response's Set-Cookie lines for the trusted-browser cookie, by value."""
    found: dict[str, str] = {}
    for line in response.headers.get_list("set-cookie"):
        if line.startswith(f"{COOKIE}="):
            value = line.split(";", 1)[0].split("=", 1)[1].strip('"')
            found[value] = line
    return found


def trusted_token(response) -> str | None:
    """The token a response set, or None when it set none (a delete sets "")."""
    values = [value for value in set_cookies(response) if value]
    assert len(values) <= 1, values
    return values[0] if values else None


def sign_in(
    identifier: str,
    password: str = PASSWORD,
    *,
    token: str | None = None,
    trust: bool | None = None,
):
    body: dict = {"identifier": identifier, "password": password}
    if trust is not None:
        body["trust_browser"] = trust
    r = client.post("/api/auth/login", json=body, headers=cookie_header(token))
    client.cookies.clear()
    return r


def trust_a_browser(account: dict) -> str:
    """Sign in with the box ticked and return the browser's token."""
    r = sign_in(account["handle"], trust=True)
    assert r.status_code == 200, r.text
    token = trusted_token(r)
    assert token, f"a ticked sign-in set no trusted-browser cookie: {r.headers}"
    return token


def lock_the_account(account: dict, limit: int) -> None:
    """A stranger, holding no cookie, spends every attempt the account has."""
    for _ in range(limit):
        assert sign_in(account["handle"], WRONG).status_code == 401


def session_headers(account: dict, token: str | None = None) -> dict:
    """The person's own dashboard session, from a sign-in with the box unticked."""
    r = sign_in(account["handle"], token=None, trust=False)
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}", **cookie_header(token)}


def rows(user_id: str) -> list[dict]:
    with auth_connection() as conn:
        return [
            dict(row)
            for row in conn.execute(
                "SELECT id, token_hash, label, created_at, last_used_at "
                "FROM trusted_browsers WHERE user_id = %s ORDER BY created_at",
                (user_id,),
            ).fetchall()
        ]
