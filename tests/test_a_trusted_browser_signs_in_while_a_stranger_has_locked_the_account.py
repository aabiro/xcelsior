"""A browser its owner trusts still signs in after a stranger has locked the account.

Handles are public, so anyone can spend an account's password attempts and
keep its owner out for the window. "Trust this browser" on the sign-in page
(OWASP's device cookies) leaves a random token in an httpOnly cookie. A failed
sign-in carrying that account's token counts against that browser alone, with
the same limit and window, and the account-wide limit never refuses it. A
failure without one counts against the account, as before. A token for
another account, or one that matches nothing, is no token.

Every sign-in from the browser renews the cookie with a fresh token. With the
box unticked no cookie is set. Password, OAuth and second-factor sign-ins all
honour the box.
"""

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
from db import auth_connection
from tests._trusted_browsers import (
    WRONG,
    account,
    account_limit,
    lock_the_account,
    make_account,
    remove_account,
    rows,
    set_cookies,
    sign_in,
    trust_a_browser,
    trusted_token,
)

pytestmark = pytest.mark.needs_db

__all__ = ["account", "account_limit"]  # fixtures, used by name

FOUR_HUNDRED_DAYS = 400 * 24 * 60 * 60


def test_with_the_account_locked_by_a_stranger_the_owners_trusted_browser_still_signs_in(
    account_limit, account
):
    token = trust_a_browser(account)
    lock_the_account(account, account_limit)

    r = sign_in(account["handle"], token=token, trust=True)

    assert r.status_code == 200, r.text
    assert sign_in(account["handle"]).status_code == 401, (
        "the owner's success handed the stranger a fresh allowance: "
        "a trusted browser's sign-in must leave the account's count alone"
    )


def test_an_untrusted_browser_is_still_refused_while_the_account_is_locked(account_limit, account):
    trust_a_browser(account)
    lock_the_account(account, account_limit)

    refused = sign_in(account["handle"])
    wrong = sign_in(account["handle"], WRONG)

    assert refused.status_code == 401
    assert refused.text == wrong.text, "a locked account answered differently"


def test_failures_from_a_trusted_browser_lock_only_that_browser(account_limit, account):
    guessed_on = trust_a_browser(account)
    other_browser = trust_a_browser(account)
    for _ in range(account_limit):
        assert sign_in(account["handle"], WRONG, token=guessed_on).status_code == 401

    assert (
        sign_in(account["handle"], token=guessed_on).status_code == 401
    ), "the browser that spent its attempts is refused until its window passes"
    assert sign_in(account["handle"], token=other_browser).status_code == 200
    assert (
        sign_in(account["handle"]).status_code == 200
    ), "a trusted browser's failures were counted against the whole account"


def test_a_trusted_browser_cookie_from_another_account_does_not_exempt(account_limit, account):
    other = make_account()
    try:
        others_token = trust_a_browser(other)
        lock_the_account(account, account_limit)

        assert sign_in(account["handle"], token=others_token).status_code == 401
        assert (
            sign_in(account["handle"], token=secrets.token_urlsafe(32)).status_code == 401
        ), "a cookie that matches nothing must count as no cookie"
        assert len(rows(other["user_id"])) == 1, "a refused sign-in touched the other account"
    finally:
        remove_account(other)


def test_every_sign_in_from_a_trusted_browser_renews_its_cookie(account_limit, account):
    first = trust_a_browser(account)
    (row,) = rows(account["user_id"])
    with auth_connection() as conn:
        conn.execute(
            "UPDATE trusted_browsers SET last_used_at = last_used_at - interval '30 days' "
            "WHERE id = %s",
            (row["id"],),
        )

    r = sign_in(account["handle"], token=first, trust=True)

    assert r.status_code == 200, r.text
    renewed = trusted_token(r)
    assert renewed and renewed != first, "the cookie was not renewed with a fresh token"
    line = set_cookies(r)[renewed].lower()
    assert f"max-age={FOUR_HUNDRED_DAYS}" in line
    assert "httponly" in line and "samesite=lax" in line and "path=/api/auth" in line
    (after,) = rows(account["user_id"])
    assert after["id"] == row["id"], "renewal must keep the browser's place in the list"
    assert after["last_used_at"] > row["last_used_at"]

    lock_the_account(account, account_limit)
    assert sign_in(account["handle"], token=renewed).status_code == 200
    assert (
        sign_in(account["handle"], token=first).status_code == 401
    ), "the replaced token still exempted a sign-in"


@pytest.mark.parametrize("box", [False, None], ids=["unticked", "not_sent"])
def test_signing_in_with_the_box_unticked_sets_no_cookie(account, box):
    other = make_account()
    try:
        assert trusted_token(sign_in(other["handle"], trust=True)), "the box sets the cookie"

        r = sign_in(account["handle"], trust=box)

        assert r.status_code == 200, r.text
        assert set_cookies(r) == {}
        assert rows(account["user_id"]) == []
    finally:
        remove_account(other)


def test_an_unticked_sign_in_from_a_trusted_browser_stops_trusting_it(account_limit, account):
    token = trust_a_browser(account)

    r = sign_in(account["handle"], token=token, trust=False)

    assert r.status_code == 200, r.text
    assert trusted_token(r) is None and set_cookies(r), "the cookie was neither kept nor cleared"
    assert rows(account["user_id"]) == []


# ── The second factor and OAuth finish the sign-in, so they set the cookie ──


@pytest.fixture()
def totp_account(account):
    import pyotp

    from tests._trusted_browsers import client, session_headers

    headers = session_headers(account)
    setup = client.post("/api/auth/mfa/totp/setup", headers=headers)
    assert setup.status_code == 200, setup.text
    secret = setup.json()["secret"]
    verify = client.post(
        "/api/auth/mfa/totp/verify", json={"code": pyotp.TOTP(secret).now()}, headers=headers
    )
    client.cookies.clear()
    assert verify.status_code == 200, verify.text
    return {**account, "totp": secret}


@pytest.mark.parametrize("ticked", [True, False], ids=["ticked", "unticked"])
def test_a_sign_in_finished_by_a_second_factor_follows_the_box(totp_account, ticked):
    import pyotp

    from tests._trusted_browsers import client

    started = sign_in(totp_account["handle"], trust=ticked)
    assert started.status_code == 200, started.text
    assert started.json().get("mfa_required") is True
    assert set_cookies(started) == {}, "trust was granted before the second factor"

    done = client.post(
        "/api/auth/mfa/verify",
        json={
            "challenge_id": started.json()["challenge_id"],
            "method": "totp",
            "code": pyotp.TOTP(totp_account["totp"]).now(),
        },
    )
    client.cookies.clear()

    assert done.status_code == 200, done.text
    assert (trusted_token(done) is not None) is ticked
    assert len(rows(totp_account["user_id"])) == (1 if ticked else 0)


def test_the_oauth_start_carries_the_box_to_its_callback(monkeypatch):
    import routes.auth as auth
    from oauth_service import consume_social_oauth_state

    monkeypatch.setitem(auth._OAUTH_PROVIDERS["github"], "client_id", "test-client")
    browser = TestClient(app)
    for ticked in (True, False):
        r = browser.post("/api/auth/oauth/github", json={"trust_browser": ticked})
        assert r.status_code == 200, r.text
        state = r.json()["auth_url"].split("state=", 1)[1].split("&", 1)[0]
        assert consume_social_oauth_state(state)["trust_browser"] is ticked


class _Answer:
    def __init__(self, payload):
        self._payload = payload
        self.status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self._payload


@pytest.mark.parametrize("ticked", [True, False], ids=["ticked", "unticked"])
def test_an_oauth_sign_in_follows_the_box(monkeypatch, ticked):
    import routes.auth as auth
    from oauth_service import store_social_oauth_state

    email = f"trusted-oauth-{uuid.uuid4().hex[:10]}@example.com"
    monkeypatch.setitem(auth._OAUTH_PROVIDERS["github"], "client_id", "test-client")
    monkeypatch.setitem(auth._OAUTH_PROVIDERS["github"], "client_secret", "test-secret")
    monkeypatch.setattr(auth._httpx, "post", lambda *_a, **_k: _Answer({"access_token": "gh"}))
    monkeypatch.setattr(
        auth._httpx,
        "get",
        lambda *_a, **_k: _Answer({"login": "octo", "email": email, "name": "Octo Trust"}),
    )
    state = secrets.token_urlsafe(16)
    store_social_oauth_state(state, provider="github", trust_browser=ticked)

    r = TestClient(app).get(
        "/api/auth/oauth/github/callback",
        params={"code": "test-code", "state": state},
        follow_redirects=False,
    )

    with auth_connection() as conn:
        row = conn.execute("SELECT user_id FROM users WHERE email = %s", (email,)).fetchone()
    try:
        assert r.status_code == 302, r.text
        assert (trusted_token(r) is not None) is ticked
        assert len(rows(row["user_id"])) == (1 if ticked else 0)
    finally:
        remove_account({"user_id": row["user_id"]})
