"""Sign-in takes an email address or a username, and every failure looks the same.

`POST /api/auth/login` reads `identifier` (an address when it contains `@`, a
handle otherwise) and still accepts the old `email` field. An unknown handle,
an unknown address, a wrong password and an account that has had too many
attempts all answer one 401 with one text, after the same PBKDF2 work, so
neither the answer nor its timing tells a stranger whether an account exists.

Handles are public, so the per-address limit alone would let a password list
be spread over many addresses against one known handle: attempts are also
limited per account. A password reset by handle answers exactly as one for
nobody, and mails only the account's own address.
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
from db import UserStore, auth_connection

pytestmark = pytest.mark.needs_db

client = TestClient(app)
PASSWORD = "StrongPass123!"
_created: list[str] = []


def _account(*, verified: bool = True) -> dict:
    handle = f"login{uuid.uuid4().hex[:10]}"
    email = f"uname-login-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    response = client.post(
        "/api/auth/register",
        json={"email": email, "password": PASSWORD, "name": "Login Test", "username": handle},
    )
    client.cookies.clear()
    assert response.status_code == 200, response.text
    user_id = response.json()["user"]["user_id"]
    _created.append(user_id)
    if not verified:
        UserStore.update_user(email, {"email_verified": 0})
    return {"email": email, "handle": handle, "user_id": user_id}


def _login(body: dict):
    response = client.post("/api/auth/login", json=body)
    client.cookies.clear()
    return response


@pytest.fixture(scope="module", autouse=True)
def _forget_accounts():
    yield
    with auth_connection() as conn:
        conn.execute("DELETE FROM username_history WHERE user_id = ANY(%s)", (_created,))
        conn.execute("UPDATE users SET username = NULL WHERE user_id = ANY(%s)", (_created,))


@pytest.fixture()
def account_limit(monkeypatch):
    """A small per-account budget in a namespace of this test's own."""
    import routes._deps as deps

    namespace = f"test.login_account.{uuid.uuid4().hex}"
    monkeypatch.setattr(deps, "_LOGIN_ACCOUNT_ATTEMPTS", 3)
    monkeypatch.setattr(deps, "_LOGIN_ACCOUNT_STATE_NAMESPACE", namespace)
    yield 3
    with auth_connection() as conn:
        conn.execute("DELETE FROM state WHERE namespace = %s", (namespace,))


# ── Who signs in ─────────────────────────────────────────────────────


def test_a_username_signs_in_in_any_case_and_with_its_at_sign():
    account = _account()
    for typed in (account["handle"], account["handle"].upper(), f"@{account['handle']}"):
        response = _login({"identifier": typed, "password": PASSWORD})
        assert response.status_code == 200, (typed, response.text)
        assert response.json()["user"]["user_id"] == account["user_id"]
        assert response.json()["user"]["username"] == account["handle"]


def test_an_email_signs_in_through_identifier_and_through_the_old_email_field():
    account = _account()
    for body in (
        {"identifier": account["email"].upper(), "password": PASSWORD},
        {"email": account["email"], "password": PASSWORD},
    ):
        response = _login(body)
        assert response.status_code == 200, (body, response.text)
        assert response.json()["user"]["user_id"] == account["user_id"]


def test_a_request_with_neither_identifier_nor_email_is_malformed():
    assert _login({"password": PASSWORD}).status_code == 422
    assert _login({"identifier": "   ", "password": PASSWORD}).status_code == 422


def test_a_held_old_handle_does_not_sign_anyone_in():
    account = _account()
    headers = {
        "Authorization": "Bearer "
        + _login({"identifier": account["handle"], "password": PASSWORD}).json()["access_token"]
    }
    renamed = client.put(
        "/api/auth/me/username", json={"username": f"new{uuid.uuid4().hex[:10]}"}, headers=headers
    )
    assert renamed.status_code == 200, renamed.text
    assert _login({"identifier": account["handle"], "password": PASSWORD}).status_code == 401


# ── One answer for every failure ─────────────────────────────────────


def test_unknown_username_unknown_email_and_wrong_password_answer_identically():
    account = _account()
    answers = [
        _login({"identifier": f"nobody{uuid.uuid4().hex[:10]}", "password": PASSWORD}),
        _login({"identifier": f"nobody-{uuid.uuid4().hex[:8]}@xcelsior.ca", "password": PASSWORD}),
        _login({"identifier": account["handle"], "password": "WrongPass123!"}),
        _login({"identifier": account["email"], "password": "WrongPass123!"}),
        _login({"identifier": "x!", "password": PASSWORD}),
    ]
    assert {r.status_code for r in answers} == {401}
    assert len({r.text for r in answers}) == 1, [r.text for r in answers]
    assert answers[0].json()["error"]["message"] == "Invalid email, username or password"


def test_an_unknown_account_costs_the_same_password_hash_as_a_known_one(monkeypatch):
    import routes.auth as auth

    calls: list[str] = []
    real = auth._hash_password

    def counting(password, salt=None):
        calls.append(salt or "")
        return real(password, salt)

    monkeypatch.setattr(auth, "_hash_password", counting)
    _login({"identifier": f"nobody{uuid.uuid4().hex[:10]}", "password": PASSWORD})
    unknown = len(calls)
    calls.clear()
    account = _account()
    calls.clear()
    _login({"identifier": account["handle"], "password": "WrongPass123!"})
    assert unknown == len(calls) == 1


# ── The per-account limit ────────────────────────────────────────────


def test_an_account_that_has_had_its_attempts_refuses_even_the_right_password_from_an_untrusted_browser(
    account_limit,
):
    account = _account()
    wrong = [
        _login({"identifier": account["handle"], "password": "WrongPass123!"})
        for _ in range(account_limit)
    ]
    limited = _login({"identifier": account["handle"], "password": PASSWORD})
    assert limited.status_code == 401
    assert (
        limited.text == wrong[0].text
    ), "a limited account answered differently from a wrong password"
    by_email = _login({"identifier": account["email"], "password": PASSWORD})
    assert by_email.status_code == 401, "the limit is per account, whichever name it is reached by"

    other = _account()
    assert _login({"identifier": other["handle"], "password": PASSWORD}).status_code == 200


def test_a_successful_sign_in_clears_the_account_count(account_limit):
    account = _account()
    for _ in range(2):
        for _ in range(account_limit - 1):
            _login({"identifier": account["handle"], "password": "WrongPass123!"})
        response = _login({"identifier": account["handle"], "password": PASSWORD})
        assert response.status_code == 200, response.text


# ── Password reset ───────────────────────────────────────────────────


@pytest.fixture()
def outbox(monkeypatch):
    import routes.auth as auth

    sent: list[str] = []
    monkeypatch.setattr(auth, "_send_team_email", lambda to_email, **_kw: sent.append(to_email))
    return sent


def _reset(body: dict) -> dict:
    response = client.post("/api/auth/password-reset", json=body)
    assert response.status_code == 200, response.text
    data = response.json()
    data.pop("reset_token", None)  # echoed to the test suite only
    return data


def test_a_reset_by_username_answers_as_one_for_nobody_and_mails_the_account(outbox):
    account = _account()
    by_handle = _reset({"identifier": account["handle"]})
    for_nobody = _reset({"identifier": f"nobody{uuid.uuid4().hex[:10]}"})
    for_no_email = _reset({"email": f"nobody-{uuid.uuid4().hex[:8]}@xcelsior.ca"})
    assert by_handle == for_nobody == for_no_email
    assert "account_exists" not in by_handle
    assert outbox == [account["email"]], "the link went somewhere other than the account"


def test_a_reset_by_username_never_mails_an_unverified_address(outbox):
    account = _account(verified=False)
    assert _reset({"identifier": account["handle"]}) == _reset(
        {"identifier": f"nobody{uuid.uuid4().hex[:10]}"}
    )
    assert outbox == []
    # Typing the address itself still reaches it, as before handles existed.
    _reset({"email": account["email"]})
    assert outbox == [account["email"]]
