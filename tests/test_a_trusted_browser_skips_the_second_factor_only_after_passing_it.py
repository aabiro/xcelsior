"""A trusted browser skips the second factor, but only once it has passed it there.

The standard "remember this device": with "Trust this browser" ticked, a
sign-in that passes the account's second factor records that on the browser
(`trusted_browsers.second_factor_at`). From then on the right password from
that browser, box still ticked, issues the session without the challenge. The
password is asked every time; a wrong one is refused as anywhere else.

Only trust earned by passing the second factor skips it. A browser trusted
while the account had no second factor has earned nothing, so it is asked for
the code once the account turns one on, and passing it earns the skip.

Anything that changes the account's second factor (a method added or removed,
new recovery codes) and any new password (change or reset) ends the skip on
every trusted browser of the account: each must pass the code again. A cookie
for another account, a removed browser and an unticked box never skip. The
OAuth sign-in runs the same challenge, so it skips on the same terms.
"""

from __future__ import annotations

import os
import secrets
import time
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pyotp
import pytest
from fastapi.testclient import TestClient

from api import app
from db import auth_connection
from tests._trusted_browsers import (
    PASSWORD,
    WRONG,
    account,
    client,
    cookie_header,
    make_account,
    remove_account,
    session_headers,
    set_cookies,
    sign_in,
    trust_a_browser,
    trusted_token,
)

pytestmark = pytest.mark.needs_db

__all__ = ["account"]  # fixture, used by name

NEW_PASSWORD = "NewStrongPass456!"
PHONE = "+14165550123"


@pytest.fixture(autouse=True)
def generous_address_limit(monkeypatch):
    import routes._deps as deps

    monkeypatch.setattr(deps, "_AUTH_RATE_LIMIT_REQUESTS", 5000)
    deps._AUTH_RATE_BUCKETS.clear()


def _ok(response) -> dict:
    client.cookies.clear()
    assert response.status_code == 200, response.text
    return response.json()


def enable_totp(headers: dict) -> str:
    setup = _ok(client.post("/api/auth/mfa/totp/setup", headers=headers))
    code = pyotp.TOTP(setup["secret"]).now()
    _ok(client.post("/api/auth/mfa/totp/verify", json={"code": code}, headers=headers))
    return setup["secret"]


def add_sms(headers: dict) -> None:
    setup = _ok(
        client.post("/api/auth/mfa/sms/setup", json={"phone_number": PHONE}, headers=headers)
    )
    _ok(client.post("/api/auth/mfa/sms/verify", json={"code": setup["test_code"]}, headers=headers))


def challenged(response) -> bool:
    """True for "now enter your code", False for a session; anything else fails."""
    assert response.status_code == 200, response.text
    body = response.json()
    if body.get("mfa_required") is True:
        assert "access_token" not in body, "a challenge carried a session"
        return True
    assert body.get("access_token"), body
    return False


def _fresh_totp(secret: str) -> str:
    """The current code, presented as if the last one was a step ago.

    A TOTP code is accepted once per 30 s step: the method records the step it
    last accepted, and a later sign-in in the same step is a replay. These
    tests sign in several times a minute, and waited for the next step each
    time, nine minutes a run. Moving the recorded step back one is what the
    next step would look like to the server, without the wait.
    """
    with auth_connection() as conn:
        conn.execute(
            "UPDATE mfa_methods SET sign_count = sign_count - 1 "
            "WHERE method_type = 'totp' AND secret = %s AND sign_count = %s",
            (secret, int(time.time()) // 30),
        )
    return pyotp.TOTP(secret).now()


def pass_the_code(account: dict, started, token: str | None = None):
    r = client.post(
        "/api/auth/mfa/verify",
        json={
            "challenge_id": started.json()["challenge_id"],
            "method": "totp",
            "code": _fresh_totp(account["totp"]),
        },
        headers=cookie_header(token),
    )
    client.cookies.clear()
    assert r.status_code == 200, r.text
    return r


def earn_the_skip(account: dict, token: str | None = None) -> str:
    """Sign in with the box ticked, pass the code, and return the browser's token."""
    started = sign_in(account["handle"], token=token, trust=True)
    assert challenged(started), "a browser that never passed the code skipped it"
    earned = trusted_token(pass_the_code(account, started, token))
    assert earned, "passing the code with the box ticked set no trusted-browser cookie"
    return earned


def mfa_session(account: dict, token: str | None = None) -> dict:
    """The person's dashboard session, from an untrusted browser that passed the code."""
    started = sign_in(account["handle"], trust=False)
    assert challenged(started)
    done = pass_the_code(account, started)
    return {"Authorization": f"Bearer {done.json()['access_token']}", **cookie_header(token)}


def second_factor_at(user_id: str, token: str):
    import trusted_browsers

    browser_id = trusted_browsers.recognise(token, user_id)
    assert browser_id, "the token names none of the account's browsers"
    with auth_connection() as conn:
        row = conn.execute(
            "SELECT second_factor_at FROM trusted_browsers WHERE id = %s", (browser_id,)
        ).fetchone()
    return row["second_factor_at"]


@pytest.fixture()
def mfa_account(account):
    return {**account, "totp": enable_totp(session_headers(account))}


def test_a_browser_that_passed_the_code_skips_it_and_keeps_skipping(mfa_account):
    token = earn_the_skip(mfa_account)
    assert second_factor_at(mfa_account["user_id"], token) is not None

    first = sign_in(mfa_account["handle"], token=token, trust=True)

    assert not challenged(first), "the browser that passed the code was asked for it again"
    renewed = trusted_token(first)
    assert renewed and renewed != token, "the skipping sign-in did not renew the cookie"
    assert second_factor_at(mfa_account["user_id"], renewed) is not None
    assert not challenged(sign_in(mfa_account["handle"], token=renewed, trust=True))
    assert challenged(
        sign_in(mfa_account["handle"], token=None, trust=True)
    ), "a browser without the cookie skipped the code"


def test_a_wrong_password_is_refused_on_a_browser_that_skips_the_code(mfa_account):
    token = earn_the_skip(mfa_account)

    r = sign_in(mfa_account["handle"], WRONG, token=token, trust=True)

    assert r.status_code == 401, r.text
    assert "access_token" not in r.text
    assert trusted_token(r) is None
    assert not challenged(sign_in(mfa_account["handle"], token=token, trust=True))


def test_trust_given_before_the_account_had_a_code_is_asked_for_it_once(account):
    token = trust_a_browser(account)
    assert second_factor_at(account["user_id"], token) is None
    trusted_first = {**account, "totp": enable_totp(session_headers(account))}

    started = sign_in(account["handle"], token=token, trust=True)

    assert challenged(started), "trust earned without a second factor skipped it"
    earned = trusted_token(pass_the_code(trusted_first, started, token))
    assert earned
    assert not challenged(
        sign_in(account["handle"], token=earned, trust=True)
    ), "passing the code once did not earn the skip"


def _remove_sms(account: dict, headers: dict) -> None:
    _ok(client.delete("/api/auth/mfa/sms", headers=headers))


def _remove_totp(account: dict, headers: dict) -> None:
    _ok(client.delete("/api/auth/mfa/totp", headers=headers))


def _new_recovery_codes(account: dict, headers: dict) -> None:
    _ok(client.post("/api/auth/mfa/backup-codes/regenerate", headers=headers))


def _remove_everything_then_add_totp(account: dict, headers: dict) -> None:
    _ok(client.delete("/api/auth/mfa/all", headers=headers))
    account["totp"] = enable_totp(headers)


def _a_passkey(account: dict, headers: dict) -> None:
    """A registered passkey, stored as registration stores one (the WebAuthn
    ceremony itself is not what this test is about)."""
    from db import MfaStore

    account["passkey"] = MfaStore.create_method(
        {
            "email": account["email"],
            "method_type": "passkey",
            "credential_id": f"cred-{uuid.uuid4().hex}",
            "public_key": "test-public-key",
            "device_name": "Test passkey",
            "enabled": 1,
        }
    )


def _remove_the_passkey(account: dict, headers: dict) -> None:
    _ok(
        client.post(
            "/api/auth/mfa/passkey/delete", json={"method_id": account["passkey"]}, headers=headers
        )
    )


#: name -> (before the browser earns the skip, the change to the second factor)
CHANGES = {
    "an_sms_number_added": (None, lambda account, headers: add_sms(headers)),
    "an_sms_number_removed": (lambda account, headers: add_sms(headers), _remove_sms),
    "the_authenticator_app_removed": (lambda account, headers: add_sms(headers), _remove_totp),
    "a_passkey_removed": (_a_passkey, _remove_the_passkey),
    "new_recovery_codes": (None, _new_recovery_codes),
    "every_factor_removed_then_one_added": (None, _remove_everything_then_add_totp),
}


@pytest.mark.parametrize("change", sorted(CHANGES))
def test_a_change_to_the_second_factor_ends_every_skip(mfa_account, change):
    before, make_change = CHANGES[change]
    if before:
        before(mfa_account, mfa_session(mfa_account))
    token = earn_the_skip(mfa_account)
    other = earn_the_skip(mfa_account)
    skipped = sign_in(mfa_account["handle"], token=token, trust=True)
    assert not challenged(skipped)
    token = trusted_token(skipped)
    assert token

    make_change(mfa_account, mfa_session(mfa_account))

    for browser in (token, other):
        assert second_factor_at(mfa_account["user_id"], browser) is None, change
        assert challenged(
            sign_in(mfa_account["handle"], token=browser, trust=True)
        ), f"a trusted browser skipped the code after {change}"


@pytest.mark.parametrize("how", ["changed", "reset"])
def test_a_new_password_ends_the_skip_on_the_browser_that_set_it(mfa_account, how):
    token = earn_the_skip(mfa_account)

    if how == "changed":
        _ok(
            client.post(
                "/api/auth/change-password",
                json={"current_password": PASSWORD, "new_password": NEW_PASSWORD},
                headers=mfa_session(mfa_account, token),
            )
        )
    else:
        started = _ok(
            client.post("/api/auth/password-reset", json={"identifier": mfa_account["email"]})
        )
        _ok(
            client.post(
                "/api/auth/password-reset/confirm",
                json={"token": started["reset_token"], "new_password": NEW_PASSWORD},
                headers=cookie_header(token),
            )
        )

    assert second_factor_at(mfa_account["user_id"], token) is None, "the browser kept its skip"
    assert challenged(sign_in(mfa_account["handle"], NEW_PASSWORD, token=token, trust=True))


def test_another_accounts_browser_never_skips_the_code(mfa_account):
    other = make_account()
    try:
        other = {**other, "totp": enable_totp(session_headers(other))}
        others_token = earn_the_skip(other)

        assert challenged(sign_in(mfa_account["handle"], token=others_token, trust=True))
        assert challenged(
            sign_in(mfa_account["handle"], token=secrets.token_urlsafe(32), trust=True)
        ), "a cookie that matches nothing skipped the code"
        assert not challenged(sign_in(other["handle"], token=others_token, trust=True))
    finally:
        remove_account(other)


@pytest.mark.parametrize("removal", ["this_one", "all"])
def test_a_removed_trusted_browser_is_asked_for_the_code(mfa_account, removal):
    import trusted_browsers

    token = earn_the_skip(mfa_account)
    headers = mfa_session(mfa_account)
    if removal == "this_one":
        browser_id = trusted_browsers.recognise(token, mfa_account["user_id"])
        _ok(client.delete(f"/api/auth/me/trusted-browsers/{browser_id}", headers=headers))
    else:
        _ok(client.delete("/api/auth/me/trusted-browsers", headers=headers))

    assert challenged(sign_in(mfa_account["handle"], token=token, trust=True))


def test_with_the_box_unticked_a_browser_that_passed_the_code_is_asked_again(mfa_account):
    token = earn_the_skip(mfa_account)

    started = sign_in(mfa_account["handle"], token=token, trust=False)

    assert challenged(started), "the person said not to trust this browser, and it skipped"
    pass_the_code(mfa_account, started, token)
    assert challenged(sign_in(mfa_account["handle"], token=token, trust=True))


# ── OAuth runs the same challenge, so it skips on the same terms ──


class _Answer:
    def __init__(self, payload):
        self._payload = payload
        self.status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self._payload


def _oauth_callback(monkeypatch, account: dict, token: str, *, ticked: bool = True):
    import routes.auth as auth
    from oauth_service import store_social_oauth_state

    monkeypatch.setitem(auth._OAUTH_PROVIDERS["github"], "client_id", "test-client")
    monkeypatch.setitem(auth._OAUTH_PROVIDERS["github"], "client_secret", "test-secret")
    monkeypatch.setattr(auth._httpx, "post", lambda *_a, **_k: _Answer({"access_token": "gh"}))
    monkeypatch.setattr(
        auth._httpx,
        "get",
        lambda *_a, **_k: _Answer({"login": "octo", "email": account["email"], "name": "Octo"}),
    )
    state = secrets.token_urlsafe(16)
    store_social_oauth_state(
        state, provider="github", redirect_path="/dashboard", trust_browser=ticked
    )
    return TestClient(app).get(
        "/api/auth/oauth/github/callback",
        params={"code": "test-code", "state": state},
        headers=cookie_header(token),
        follow_redirects=False,
    )


def _session_cookie(response) -> str:
    for line in response.headers.get_list("set-cookie"):
        if line.startswith("xcelsior_session="):
            return line.split(";", 1)[0].split("=", 1)[1].strip('"')
    return ""


def trust_a_browser_without_the_code(account: dict) -> str:
    """A trusted browser on an MFA account that has not passed the code (as before 189)."""
    import trusted_browsers

    _browser_id, token = trusted_browsers.remember(
        account["user_id"], current_token=None, user_agent=None
    )
    assert second_factor_at(account["user_id"], token) is None
    return token


@pytest.mark.parametrize("earned", [True, False], ids=["passed_the_code", "never_passed_it"])
def test_an_oauth_sign_in_skips_the_code_only_on_a_browser_that_passed_it(
    monkeypatch, mfa_account, earned
):
    token = earn_the_skip(mfa_account) if earned else trust_a_browser_without_the_code(mfa_account)

    r = _oauth_callback(monkeypatch, mfa_account, token)

    assert r.status_code == 302, r.text
    sent_to_the_code = "mfa=1" in r.headers["location"]
    assert sent_to_the_code is not earned, r.headers["location"]
    assert bool(_session_cookie(r)) is earned, r.headers.get_list("set-cookie")
    assert (trusted_token(r) is not None) is earned, set_cookies(r)


def test_an_unticked_oauth_sign_in_is_asked_for_the_code(monkeypatch, mfa_account):
    token = earn_the_skip(mfa_account)

    r = _oauth_callback(monkeypatch, mfa_account, token, ticked=False)

    assert r.status_code == 302, r.text
    assert "mfa=1" in r.headers["location"]


def test_the_row_is_this_accounts_alone(mfa_account):
    """`passed_second_factor` answers only for the account that owns the browser."""
    import trusted_browsers

    token = earn_the_skip(mfa_account)
    browser_id = trusted_browsers.recognise(token, mfa_account["user_id"])

    assert trusted_browsers.passed_second_factor(browser_id, mfa_account["user_id"])
    assert not trusted_browsers.passed_second_factor(browser_id, f"user-{uuid.uuid4().hex[:12]}")
    assert not trusted_browsers.passed_second_factor("not-a-uuid", mfa_account["user_id"])
