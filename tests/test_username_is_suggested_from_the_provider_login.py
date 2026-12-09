"""An OAuth sign-up is offered the handle it already uses, and tokens carry the handle.

A new GitHub or Hugging Face account has no handle; onboarding asks for one.
The provider login is kept (`users.preferences.username_seed`) and offered on
`/api/auth/me` as `username_suggestion` until a handle is claimed. It is only
offered, never applied. An access token with the `profile` permission names
the person by their handle in `preferred_username`.
"""

from __future__ import annotations

import json
import os
import secrets
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient

from api import app
from db import UserStore, auth_connection

pytestmark = pytest.mark.needs_db

client = TestClient(app)


class _Answer:
    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self._payload


def _github_sign_in(monkeypatch, *, login: str, email: str) -> TestClient:
    """Run the real callback against a GitHub that answers with *login*."""
    import routes.auth as auth
    from oauth_service import store_social_oauth_state

    monkeypatch.setitem(auth._OAUTH_PROVIDERS["github"], "client_id", "test-client")
    monkeypatch.setitem(auth._OAUTH_PROVIDERS["github"], "client_secret", "test-secret")
    monkeypatch.setattr(auth._httpx, "post", lambda *_a, **_k: _Answer({"access_token": "gh-test"}))
    monkeypatch.setattr(
        auth._httpx,
        "get",
        lambda *_a, **_k: _Answer({"login": login, "email": email, "name": "Octo Test"}),
    )
    state = secrets.token_urlsafe(16)
    store_social_oauth_state(state, provider="github", redirect_path="/dashboard")
    browser = TestClient(app)
    response = browser.get(
        "/api/auth/oauth/github/callback",
        params={"code": "test-code", "state": state},
        follow_redirects=False,
    )
    assert response.status_code == 302, response.text
    assert response.headers["location"].startswith("/onboarding/account")
    return browser


def _me(browser: TestClient) -> dict:
    response = browser.get("/api/auth/me")
    assert response.status_code == 200, response.text
    return response.json()["user"]


def test_a_new_github_account_is_offered_its_github_login_until_it_claims_a_handle(monkeypatch):
    email = f"uname-oauth-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    browser = _github_sign_in(monkeypatch, login="Octo.Cat", email=email)
    me = _me(browser)
    assert me["username"] is None, "an OAuth sign-up was given a handle it did not choose"
    assert me["username_suggestion"] == "octo-cat"
    prefs = UserStore.get_user(email)["preferences"]
    prefs = json.loads(prefs) if isinstance(prefs, str) else prefs
    assert prefs["username_seed"] == "Octo.Cat"

    handle = f"octo{uuid.uuid4().hex[:10]}"
    claimed = browser.put("/api/auth/me/username", json={"username": handle})
    assert claimed.status_code == 200, claimed.text
    me = _me(browser)
    assert me["username"] == handle
    assert me["username_suggestion"] is None

    with auth_connection() as conn:
        conn.execute("UPDATE users SET username = NULL WHERE email = %s", (email,))


def test_a_profile_token_names_the_person_by_their_handle():
    from oauth_service import MCP_RESOURCE_AUDIENCE, _base64url_decode, issue_user_tokens

    handle = f"claims{uuid.uuid4().hex[:10]}"
    email = f"uname-claims-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    registered = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "username": handle},
    )
    client.cookies.clear()
    assert registered.status_code == 200, registered.text
    user = UserStore.get_user(email)
    user.pop("username")  # the claim must not depend on the caller passing it

    def claims_for(scopes: list[str]) -> dict:
        bundle = issue_user_tokens(
            user,
            None,
            client_id="xcelsior-connector",
            scopes=["instances:read", *scopes],
            audience=MCP_RESOURCE_AUDIENCE,
        )
        return json.loads(_base64url_decode(bundle["access_token"].split(".")[1]))

    assert claims_for(["profile"])["preferred_username"] == handle
    assert claims_for(["profile", "email"])["preferred_username"] == handle
    assert claims_for(["email"])["preferred_username"] == email

    with auth_connection() as conn:
        conn.execute("UPDATE users SET username = NULL WHERE email = %s", (email,))
