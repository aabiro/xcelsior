"""A social provider that has not verified the address cannot take over an account."""

from __future__ import annotations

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

client = TestClient(app)


class _Answer:
    def __init__(self, payload):
        self.status_code = 200
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _callback(monkeypatch, provider: str, email: str, profile: dict):
    import routes.auth as auth
    from oauth_service import store_social_oauth_state

    monkeypatch.setitem(auth._OAUTH_PROVIDERS[provider], "client_id", "test-client")
    monkeypatch.setitem(auth._OAUTH_PROVIDERS[provider], "client_secret", "test-secret")
    monkeypatch.setattr(auth._httpx, "post", lambda *_a, **_k: _Answer({"access_token": "tok"}))
    monkeypatch.setattr(auth._httpx, "get", lambda *_a, **_k: _Answer(profile))
    state = secrets.token_urlsafe(16)
    store_social_oauth_state(state, provider=provider, redirect_path="/dashboard")
    return client.get(
        f"/api/auth/oauth/{provider}/callback",
        params={"code": "test-code", "state": state},
        follow_redirects=False,
    )


@pytest.fixture
def account():
    email = f"social-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "SocialGate123!", "name": "Social"},
    )
    assert reg.status_code == 200, reg.text[:300]
    yield email
    with auth_connection() as conn:
        conn.execute("DELETE FROM users WHERE email = %s", (email,))


@pytest.mark.parametrize(
    "provider,profile",
    [
        ("google", {"email": None, "verified_email": False, "name": "A"}),
        ("google", {"email": None, "email_verified": False, "name": "A"}),
        ("huggingface", {"email": None, "email_verified": False, "name": "A"}),
        ("huggingface", {"email": None, "name": "A"}),
        ("facebook", {"email": None, "name": "A", "id": "fb-1"}),
    ],
)
def test_an_unverified_provider_email_does_not_sign_in_to_the_account(
    monkeypatch, account, provider, profile
):
    profile = {**profile, "email": account}
    before = dict(UserStore.get_user(account) or {})
    response = _callback(monkeypatch, provider, account, profile)
    assert response.status_code in (302, 307), response.headers.get("location")
    assert "oauth_email_unverified" in response.headers["location"], response.headers.get(
        "location"
    )
    after = dict(UserStore.get_user(account) or {})
    assert after.get("oauth_provider") == before.get("oauth_provider")
    assert int(after.get("email_verified") or 0) == int(before.get("email_verified") or 0)


@pytest.mark.parametrize("claim", ["verified_email", "email_verified"])
def test_a_verified_google_email_can_sign_in_to_the_account(monkeypatch, account, claim):
    # Google's v2 userinfo, the endpoint this app calls, answers with
    # ``verified_email``. The OpenID userinfo name is ``email_verified``.
    UserStore.update_user(account, {"email_verified": 0})
    response = _callback(
        monkeypatch,
        "google",
        account,
        {"email": account, claim: True, "name": "A"},
    )
    assert response.status_code in (302, 307), response.headers.get("location")
    assert "oauth_email_unverified" not in (response.headers.get("location") or "")
    after = dict(UserStore.get_user(account) or {})
    assert int(after.get("email_verified") or 0) == 1
