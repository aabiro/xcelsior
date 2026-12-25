"""Okta sign-in goes to the org's own issuer and creates the account on first sign-in."""

from __future__ import annotations

import os
import secrets
import time
import uuid
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from jwt.algorithms import RSAAlgorithm

from api import app
from db import UserStore, auth_connection

client = TestClient(app)

ISSUER = "https://example.okta.com/oauth2/default"
CLIENT_ID = "okta-test-client"
_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_KID = "okta-test-key"
_JWKS = {
    "keys": [
        {
            **RSAAlgorithm.to_jwk(_KEY.public_key(), as_dict=True),
            "kid": _KID,
            "use": "sig",
            "alg": "RS256",
        }
    ]
}


class _Answer:
    def __init__(self, payload):
        self.status_code = 200
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _id_token(nonce: str, profile: dict) -> str:
    now = int(time.time())
    claims = {
        "iss": ISSUER,
        "aud": CLIENT_ID,
        "sub": profile.get("sub") or "okta-sub-1",
        "nonce": nonce,
        "iat": now,
        "exp": now + 300,
        "email": profile.get("email"),
        "email_verified": profile.get("email_verified"),
        "name": profile.get("name"),
        "preferred_username": profile.get("preferred_username"),
        "groups": profile.get("groups") or [],
    }
    return jwt.encode(claims, _KEY, algorithm="RS256", headers={"kid": _KID})


@pytest.fixture
def okta(monkeypatch):
    import routes.auth as auth

    cfg = auth._OAUTH_PROVIDERS["okta"]
    monkeypatch.setitem(cfg, "client_id", CLIENT_ID)
    monkeypatch.setitem(cfg, "client_secret", "okta-test-secret")
    monkeypatch.setitem(cfg, "authorize_url", f"{ISSUER}/v1/authorize")
    monkeypatch.setitem(cfg, "token_url", f"{ISSUER}/v1/token")
    monkeypatch.setitem(cfg, "userinfo_url", f"{ISSUER}/v1/userinfo")
    return auth


def _start(okta_mod):
    body = client.post("/api/auth/oauth/okta", json={}).json()
    query = _authorize_query(body["auth_url"])
    return query


def _callback(
    monkeypatch, auth, profile: dict, *, nonce: str | None = None, token_calls: dict | None = None
):
    from oauth_service import consume_social_oauth_state, store_social_oauth_state

    calls: dict = token_calls if token_calls is not None else {}
    started = _start(auth)
    state = started["state"]
    stored = consume_social_oauth_state(state)
    assert stored is not None
    store_social_oauth_state(
        state,
        provider="okta",
        redirect_path="/dashboard",
        code_verifier=stored["code_verifier"],
        nonce=stored["nonce"],
    )
    used_nonce = stored["nonce"] if nonce is None else nonce

    def post(url, **kwargs):
        calls["token_url"] = url
        calls["token_data"] = kwargs.get("data")
        calls["token_headers"] = kwargs.get("headers")
        return _Answer({"access_token": "tok", "id_token": _id_token(used_nonce, profile)})

    def get(url, **kwargs):
        calls.setdefault("gets", []).append(url)
        if url.endswith("/v1/keys"):
            return _Answer(_JWKS)
        calls["userinfo_url"] = url
        return _Answer(profile)

    monkeypatch.setattr(auth._httpx, "post", post)
    monkeypatch.setattr(auth._httpx, "get", get)
    response = client.get(
        "/api/auth/oauth/okta/callback",
        params={"code": "test-code", "state": state},
        follow_redirects=False,
    )
    return response, calls, stored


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
    query = _start(okta)
    assert query["client_id"] == CLIENT_ID
    assert query["redirect_uri"].endswith("/api/auth/oauth/okta/callback")
    assert query["response_type"] == "code"
    assert query["scope"] == "openid email profile address"
    assert query["state"]
    assert query["code_challenge_method"] == "S256"
    assert query["code_challenge"]
    assert query["nonce"]
    assert query["prompt"] == "login"


def test_okta_sign_in_can_prefill_the_email_on_the_okta_page(okta):
    body = client.post("/api/auth/oauth/okta", json={"login_hint": "ada@xcelsior.ca"}).json()
    query = _authorize_query(body["auth_url"])
    assert query["login_hint"] == "ada@xcelsior.ca"


def test_the_okta_dashboard_tile_goes_straight_to_okta_sign_in(okta):
    response = client.get("/api/auth/oauth/okta/start", follow_redirects=False)
    assert response.status_code in (302, 307)
    query = _authorize_query(response.headers["location"])
    assert query["redirect_uri"].endswith("/api/auth/oauth/okta/callback")
    assert query["state"]
    assert query["code_challenge"]


def test_a_first_okta_sign_in_creates_a_verified_account(monkeypatch, okta, new_email):
    profile = {
        "sub": "okta-sub-first",
        "email": new_email,
        "email_verified": True,
        "name": "Okta Person",
        "preferred_username": "okta.person",
        "groups": ["Xcelsior Users"],
        "address": {
            "country": "CA",
            "region": "ON",
            "locality": "London",
            "street_address": "1 Example Street",
            "postal_code": "N6A 1A1",
        },
    }
    response, calls, stored = _callback(monkeypatch, okta, profile)
    assert response.status_code in (302, 307), response.headers.get("location")
    assert "error=" not in response.headers.get("location", "")
    assert calls["token_url"] == f"{ISSUER}/v1/token"
    assert calls["userinfo_url"] == f"{ISSUER}/v1/userinfo"
    assert f"{ISSUER}/v1/keys" in calls["gets"]
    assert calls["token_data"]["code_verifier"] == stored["code_verifier"]
    assert calls["token_headers"]["Authorization"].startswith("Basic ")
    user = UserStore.get_user(new_email)
    assert user and user["oauth_provider"] == "okta"
    assert user["name"] == "Okta Person"
    assert int(user.get("email_verified") or 0) == 1
    assert user["oauth_subject"] == "okta:okta-sub-first"
    assert user["country"] == "CA"
    assert user["province"] == "ON"
    assert user["city"] == "London"
    prefs = user.get("preferences") or {}
    if isinstance(prefs, str):
        import json

        prefs = json.loads(prefs)
    assert prefs.get("username_seed") == "okta.person"
    assert prefs.get("okta_groups") == ["Xcelsior Users"]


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
    profile = {
        "sub": "okta-sub-unverified",
        "email": new_email,
        "email_verified": False,
        "name": "Okta Person",
    }
    response, _, _ = _callback(monkeypatch, okta, profile)
    assert response.status_code in (302, 307)
    assert "error=oauth_email_unverified" in response.headers["location"]
    assert UserStore.get_user(new_email)["oauth_provider"] != "okta"


def test_a_wrong_okta_nonce_does_not_sign_in(monkeypatch, okta, new_email):
    profile = {
        "sub": "okta-sub-nonce",
        "email": new_email,
        "email_verified": True,
        "name": "Okta Person",
    }
    response, _, _ = _callback(monkeypatch, okta, profile, nonce="not-the-nonce")
    assert response.status_code in (302, 307)
    assert response.headers["location"].startswith("/login?error=oauth_profile_failed")
    assert UserStore.get_user(new_email) is None


def test_a_failed_okta_token_exchange_returns_to_login(monkeypatch, okta):
    started = _start(okta)
    state = started["state"]

    def post(url, **kwargs):
        raise RuntimeError("token exchange failed")

    monkeypatch.setattr(okta._httpx, "post", post)
    response = client.get(
        "/api/auth/oauth/okta/callback",
        params={"code": "test-code", "state": state},
        follow_redirects=False,
    )
    assert response.status_code in (302, 307)
    assert response.headers["location"].startswith("/login?error=oauth_token_failed")
