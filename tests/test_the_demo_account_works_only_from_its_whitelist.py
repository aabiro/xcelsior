"""The demo account works only from a whitelisted address, and elsewhere it looks like a wrong password.

The demo account is an admin account with a fixed password whose default is in
public history. Its whitelist used to decide only whether the login page handed
the password out; `/api/auth/login` accepted it from anywhere. Now every way in
checks the caller's address (`demo_account.demo_refused`): password login, token
issuance and refresh, password reset, and every request a credential it already
holds makes.

The whitelist and the addresses here are fakes from the documentation ranges.
"""

from __future__ import annotations

import secrets
import time
import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from api import app
from db import UserStore
import demo_account
from demo_account import DEMO_EMAIL
from oauth_service import OAuthGrantError, issue_user_tokens, rotate_refresh_token
from routes._deps import _hash_password

ALLOWED = "198.51.100.7"
ELSEWHERE = "203.0.113.9"
#: The demo password is configuration with no default; each run sets its own.
DEMO_PASSWORD = secrets.token_urlsafe(18)


@pytest.fixture()
def demo_user(monkeypatch):
    monkeypatch.setenv("XCELSIOR_DEMO_IP_WHITELIST", f"{ALLOWED}/32")
    monkeypatch.delenv("XCELSIOR_DEMO_IP_WHITELIST_EXTRA", raising=False)
    monkeypatch.setenv("XCELSIOR_DEMO_ENABLED", "1")
    monkeypatch.setattr(demo_account, "DEMO_PASSWORD", DEMO_PASSWORD)
    salt = secrets.token_hex(16)
    password_hash, _ = _hash_password(DEMO_PASSWORD, salt)
    if not UserStore.get_user(DEMO_EMAIL):
        UserStore.create_user(
            {
                "email": DEMO_EMAIL,
                "user_id": f"user-demo-{uuid.uuid4().hex[:8]}",
                "name": "Demo Account",
                "password_hash": password_hash,
                "salt": salt,
                "created_at": time.time(),
            }
        )
    UserStore.update_user(
        DEMO_EMAIL,
        {"password_hash": password_hash, "salt": salt, "email_verified": 1, "mfa_enabled": 0},
    )
    return UserStore.get_user(DEMO_EMAIL)


def _client(ip: str) -> TestClient:
    return TestClient(app, client=(ip, 50000))


def _login(ip: str, password: str = DEMO_PASSWORD):
    return _client(ip).post(
        "/api/auth/login", json={"identifier": DEMO_EMAIL, "password": password}
    )


def _request_from(ip: str):
    return SimpleNamespace(client=SimpleNamespace(host=ip, port=50000), headers={}, cookies={})


def test_the_demo_password_signs_in_from_a_whitelisted_address(demo_user):
    response = _login(ALLOWED)
    assert response.status_code == 200, response.text
    assert response.json()["access_token"]


def test_elsewhere_the_demo_password_is_refused_like_a_wrong_one(demo_user):
    refused = _login(ELSEWHERE)
    wrong = _login(ALLOWED, password=secrets.token_urlsafe(16))
    assert refused.status_code == wrong.status_code == 401
    assert refused.json() == wrong.json()
    assert "access_token" not in refused.text


def test_the_kill_switch_refuses_the_demo_account_even_from_the_whitelist(demo_user, monkeypatch):
    monkeypatch.setenv("XCELSIOR_DEMO_ENABLED", "0")
    assert _login(ALLOWED).status_code == 401


def test_a_demo_session_stops_working_away_from_the_whitelist(demo_user):
    token = _login(ALLOWED).json()["access_token"]
    bearer = {"Authorization": f"Bearer {token}"}
    assert _client(ALLOWED).get("/api/auth/me", headers=bearer).status_code == 200
    assert _client(ELSEWHERE).get("/api/auth/me", headers=bearer).status_code == 401


def test_no_token_is_issued_or_refreshed_for_the_demo_account_elsewhere(demo_user):
    with pytest.raises(OAuthGrantError) as refused:
        issue_user_tokens(demo_user, _request_from(ELSEWHERE))
    assert refused.value.status_code == 401

    bundle = issue_user_tokens(demo_user, _request_from(ALLOWED))
    with pytest.raises(OAuthGrantError) as refresh_refused:
        rotate_refresh_token(bundle["refresh_token"], _request_from(ELSEWHERE))
    assert refresh_refused.value.description == "Refresh token is invalid or expired"


def test_a_password_reset_asked_for_elsewhere_sends_nothing(demo_user):
    elsewhere = _client(ELSEWHERE).post("/api/auth/password-reset", json={"identifier": DEMO_EMAIL})
    unknown = _client(ELSEWHERE).post(
        "/api/auth/password-reset", json={"identifier": f"nobody-{uuid.uuid4().hex}@example.com"}
    )
    assert elsewhere.status_code == unknown.status_code == 200
    assert elsewhere.json() == unknown.json()
    assert elsewhere.json()["reset_token"] is None
    # Positive control: from the whitelist the reset goes ahead.
    allowed = _client(ALLOWED).post("/api/auth/password-reset", json={"identifier": DEMO_EMAIL})
    assert allowed.json()["reset_token"]


def test_the_demo_account_cannot_change_the_address_its_whitelist_is_keyed_on(demo_user):
    token = _login(ALLOWED).json()["access_token"]
    response = _client(ALLOWED).post(
        "/api/auth/me/email-change",
        json={"new_email": f"elsewhere-{uuid.uuid4().hex[:8]}@example.com"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 403, response.text


def test_a_reset_link_for_the_demo_account_opened_elsewhere_reads_as_invalid(demo_user):
    token = secrets.token_urlsafe(32)
    UserStore.update_user(
        DEMO_EMAIL, {"reset_token": token, "reset_token_expires": time.time() + 600}
    )
    response = _client(ELSEWHERE).post(
        "/api/auth/password-reset/confirm",
        json={"token": token, "new_password": secrets.token_urlsafe(16)},
    )
    assert response.status_code == 400
    assert "Invalid or expired reset token" in response.text
    assert UserStore.get_user(DEMO_EMAIL)["reset_token"] == token


def test_other_accounts_are_untouched_by_the_demo_whitelist(demo_user):
    from demo_account import demo_refused

    assert demo_refused({"email": DEMO_EMAIL}, ELSEWHERE)
    assert not demo_refused({"email": DEMO_EMAIL}, ALLOWED)
    assert not demo_refused({"email": "someone@example.com"}, ELSEWHERE)


def test_without_a_configured_password_the_demo_account_is_off(monkeypatch):
    monkeypatch.setattr(demo_account, "DEMO_PASSWORD", "")
    monkeypatch.setenv("XCELSIOR_DEMO_ENABLED", "1")
    assert demo_account.demo_enabled() is False
    response = _client("127.0.0.1").get("/api/auth/demo-credentials")
    assert response.json() == {"available": False}
