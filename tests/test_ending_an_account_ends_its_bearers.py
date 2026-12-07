"""Deleting an account, or resetting its password, ends every bearer it holds.

A browser's bearer resolves from the auth cache alone
(``oauth_service.resolve_opaque_access_token``) for up to 12 hours. Account
deletion and a password reset both deleted the ``sessions`` rows, which nothing
on that path reads, so the bearers kept working. The registration canary found
it on production on 2026-12-07: three minutes after its account's deletion had
completed, the account's session still answered ``/api/auth/me``.

As in test_revocation_takes_effect.py, every test here ends the sessions and
then resolves the same bearers again.
"""

from __future__ import annotations

import os
import secrets
import time
import uuid

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ["XCELSIOR_AUTH_RATE_LIMIT_REQUESTS"] = "5000"
os.environ["XCELSIOR_RATE_LIMIT_REQUESTS"] = "5000"

import oauth_service  # noqa: E402
from db import UserStore, auth_connection  # noqa: E402


@pytest.fixture(autouse=True)
def clean_cache():
    oauth_service.reset_auth_cache_for_tests()
    yield
    oauth_service.reset_auth_cache_for_tests()


def _user() -> dict:
    suffix = uuid.uuid4().hex[:12]
    email = f"bearer-end-{suffix}@example.com"
    UserStore.create_user(
        {
            "user_id": f"user-{suffix}",
            "email": email,
            "customer_id": f"cust-{suffix}",
            "name": "Bearer probe",
            "role": "submitter",
            "email_verified": 1,
        }
    )
    return UserStore.get_user(email)


def _three_bearers(user: dict) -> list[str]:
    """Two devices, and one of them refreshed (its first bearer is still live)."""
    laptop = oauth_service.issue_user_tokens(user, None)
    phone = oauth_service.issue_user_tokens(user, None)
    rotated = oauth_service.rotate_refresh_token(phone["refresh_token"], None)
    bearers = [laptop["access_token"], phone["access_token"], rotated["access_token"]]
    for bearer in bearers:
        assert oauth_service.resolve_opaque_access_token(bearer), "the control: a new bearer works"
    return bearers


def test_ending_an_accounts_sessions_ends_every_bearer_including_rotated_ones():
    user = _user()
    bearers = _three_bearers(user)

    assert oauth_service.revoke_user_sessions(user["email"]) >= 3

    alive = [b for b in bearers if oauth_service.resolve_opaque_access_token(b)]
    assert not alive, f"{len(alive)} bearer(s) still work after every session was ended"
    assert not UserStore.list_session_tokens(user["email"]), "the session rows are gone too"


def test_another_accounts_bearers_are_untouched():
    mine, theirs = _user(), _user()
    _three_bearers(mine)
    other = oauth_service.issue_user_tokens(theirs, None)["access_token"]
    oauth_service.revoke_user_sessions(mine["email"])
    assert oauth_service.resolve_opaque_access_token(other)


def test_a_refused_revocation_fails_instead_of_reporting_success(monkeypatch):
    user = _user()
    bearers = _three_bearers(user)
    monkeypatch.setattr(oauth_service, "_cache_set_json", lambda *a, **k: False)
    with pytest.raises(oauth_service.AuthCacheUnavailableError):
        oauth_service.revoke_user_sessions(user["email"])
    assert UserStore.list_session_tokens(user["email"]), "rows kept so a retry can find them"
    monkeypatch.undo()
    assert all(oauth_service.resolve_opaque_access_token(b) for b in bearers)


def test_a_password_reset_ends_the_sessions_it_was_meant_to_end():
    from fastapi.testclient import TestClient

    from api import app

    user = _user()
    bearers = _three_bearers(user)
    reset = secrets.token_urlsafe(24)
    with auth_connection() as conn:
        conn.execute(
            "UPDATE users SET reset_token = %s, reset_token_expires = %s WHERE email = %s",
            (reset, time.time() + 600, user["email"]),
        )
    client = TestClient(app)
    for bearer in bearers:
        assert (
            client.get("/api/auth/me", headers={"Authorization": f"Bearer {bearer}"}).status_code
            == 200
        )

    res = client.post(
        "/api/auth/password-reset/confirm",
        json={"token": reset, "new_password": "a-new-password-123"},
    )
    assert res.status_code == 200, res.text

    for bearer in bearers:
        me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {bearer}"})
        assert me.status_code == 401, "a bearer issued before the reset still works"
