"""Okta sign-in goes to the org's own issuer and creates the account on first sign-in."""

from __future__ import annotations

import os
import secrets
import uuid
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient

from api import app
from db import UserStore, auth_connection

client = TestClient(app)

ISSUER = "https://example.okta.com/oauth2/default"


class _Answer:
    def __init__(self, payload):
        self.status_code = 200
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


@pytest.fixture
def okta(monkeypatch):
    import routes.auth as auth

    cfg = auth._OAUTH_PROVIDERS["okta"]
    monkeypatch.setitem(cfg, "client_id", "okta-test-client")
    monkeypatch.setitem(cfg, "client_secret", "okta-test-secret")
    monkeypatch.setitem(cfg, "authorize_url", f"{ISSUER}/v1/authorize")
    monkeypatch.setitem(cfg, "token_url", f"{ISSUER}/v1/token")
    monkeypatch.setitem(cfg, "userinfo_url", f"{ISSUER}/v1/userinfo")
    return auth


def _callback(monkeypatch, auth, profile: dict):
    from oauth_service import store_social_oauth_state

    calls: dict = {}

    def post(url, **kwargs):
        calls["token_url"] = url
        return _Answer({"access_token": "tok"})

    def get(url, **kwargs):
        calls["userinfo_url"] = url
        return _Answer(profile)

    monkeypatch.setattr(auth._httpx, "post", post)
    monkeypatch.setattr(auth._httpx, "get", get)
    state = secrets.token_urlsafe(16)
    store_social_oauth_state(state, provider="okta", redirect_path="/dashboard")
    response = client.get(
        "/api/auth/oauth/okta/callback",
        params={"code": "test-code", "state": state},
        follow_redirects=False,
    )
    return response, calls


@pytest.fixture
def new_email():
    email = f"okta-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    yield email
    with auth_connection() as conn:
        conn.execute("DELETE FROM users WHERE email = %s", (email,))


def _authorize_query(url: str) -> dict:
    parsed = urlparse(url)
    assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == f"{ISSUER}/v1/authorize"
    return {k: v[0] for k, v in parse_qs(parsed.query).items()}


def test_okta_is_not_offered_until_an_issuer_and_client_are_configured():
    import routes.auth as auth

    if auth._OAUTH_PROVIDERS["okta"]["client_id"]:
        pytest.skip("Okta is configured in this environment")
    providers = client.get("/api/auth/oauth/providers").json()["providers"]
    assert "okta" not in providers
    assert client.post("/api/auth/oauth/okta", json={}).status_code == 503


def test_okta_sign_in_starts_at_the_orgs_issuer_with_the_xcelsior_callback(okta):
    assert "okta" in client.get("/api/auth/oauth/providers").json()["providers"]
    body = client.post("/api/auth/oauth/okta", json={}).json()
    query = _authorize_query(body["auth_url"])
    assert query["client_id"] == "okta-test-client"
    assert query["redirect_uri"].endswith("/api/auth/oauth/okta/callback")
    assert query["response_type"] == "code"
    assert query["scope"] == "openid email profile"
    assert query["state"]


def test_the_okta_dashboard_tile_goes_straight_to_okta_sign_in(okta):
    response = client.get("/api/auth/oauth/okta/start", follow_redirects=False)
    assert response.status_code in (302, 307)
    query = _authorize_query(response.headers["location"])
    assert query["redirect_uri"].endswith("/api/auth/oauth/okta/callback")
    assert query["state"]


def test_a_first_okta_sign_in_creates_a_verified_account(monkeypatch, okta, new_email):
    profile = {"email": new_email, "email_verified": True, "name": "Okta Person"}
    response, calls = _callback(monkeypatch, okta, profile)
    assert response.status_code in (302, 307), response.headers.get("location")
    assert "error=" not in response.headers.get("location", "")
    assert calls == {"token_url": f"{ISSUER}/v1/token", "userinfo_url": f"{ISSUER}/v1/userinfo"}
    user = UserStore.get_user(new_email)
    assert user and user["oauth_provider"] == "okta"
    assert user["name"] == "Okta Person"
    assert int(user.get("email_verified") or 0) == 1


def test_an_unverified_okta_email_does_not_sign_in_to_an_existing_account(
    monkeypatch, okta, new_email
):
    reg = client.post(
        "/api/auth/register",
        json={
            "email": new_email,
            "password": f"{secrets.token_urlsafe(12)}Aa1!",
            "name": "Existing",
        },
    )
    assert reg.status_code == 200, reg.text[:300]
    profile = {"email": new_email, "email_verified": False, "name": "Okta Person"}
    response, _ = _callback(monkeypatch, okta, profile)
    assert response.status_code in (302, 307)
    assert "error=oauth_email_unverified" in response.headers["location"]
    assert UserStore.get_user(new_email)["oauth_provider"] != "okta"
