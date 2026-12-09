"""A person sees and removes the browsers they trust, and a new password removes the rest.

Settings > Security lists each trusted browser (a label from its User-Agent,
when it was last used, and which one is this browser) with Remove for each and
Remove all. A removed browser's cookie counts as no cookie from then on.

Which browsers may skip the account-wide sign-in limit is the person's own
call, so the routes answer only the person at their own first-party session:
no connector token, agent key or machine credential lists or removes them.

A completed password reset or change removes every trusted browser on the
account except the one that made it: whoever trusted a browser with the old
password does not keep that browser's allowance.
"""

from __future__ import annotations

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest

from tests._trusted_browsers import (
    PASSWORD,
    account,
    account_limit,
    client,
    cookie_header,
    lock_the_account,
    make_account,
    remove_account,
    rows,
    session_headers,
    set_cookies,
    sign_in,
    trust_a_browser,
    trusted_token,
)

pytestmark = pytest.mark.needs_db

__all__ = ["account", "account_limit"]  # fixtures, used by name

ROUTE = "/api/auth/me/trusted-browsers"
NEW_PASSWORD = "NewStrongPass456!"
FIREFOX_ON_WINDOWS = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0"
)


def _listed(headers: dict) -> list[dict]:
    r = client.get(ROUTE, headers=headers)
    client.cookies.clear()
    assert r.status_code == 200, r.text
    return r.json()["browsers"]


def test_the_list_names_each_browser_and_which_one_is_this_one(account):
    r = client.post(
        "/api/auth/login",
        json={"identifier": account["handle"], "password": PASSWORD, "trust_browser": True},
        headers={"user-agent": FIREFOX_ON_WINDOWS},
    )
    client.cookies.clear()
    firefox = trusted_token(r)
    trust_a_browser(account)

    listed = _listed(session_headers(account, firefox))

    assert len(listed) == 2
    (current,) = [b for b in listed if b["current"]]
    assert current["label"] == "Firefox · Windows"
    assert current["last_used_at"] and current["created_at"]
    assert "token_hash" not in current


def test_remove_stops_trusting_one_browser(account_limit, account):
    kept = trust_a_browser(account)
    removed = trust_a_browser(account)
    headers = session_headers(account, kept)
    (target,) = [b for b in _listed(headers) if not b["current"]]

    r = client.delete(f"/api/auth/me/trusted-browsers/{target['id']}", headers=headers)
    client.cookies.clear()

    assert r.status_code == 200, r.text
    assert set_cookies(r) == {}, "removing another browser cleared this browser's cookie"
    assert [b["current"] for b in _listed(headers)] == [True]
    lock_the_account(account, account_limit)
    assert sign_in(account["handle"], token=removed).status_code == 401
    assert sign_in(account["handle"], token=kept).status_code == 200


def test_removing_this_browser_clears_its_cookie(account):
    token = trust_a_browser(account)
    headers = session_headers(account, token)
    (this,) = _listed(headers)

    r = client.delete(f"/api/auth/me/trusted-browsers/{this['id']}", headers=headers)
    client.cookies.clear()

    assert r.status_code == 200, r.text
    assert list(set_cookies(r)) == [""], "the removed browser kept its cookie"
    assert rows(account["user_id"]) == []


def test_remove_all_stops_trusting_every_browser(account_limit, account):
    first = trust_a_browser(account)
    second = trust_a_browser(account)
    headers = session_headers(account, first)

    r = client.delete(ROUTE, headers=headers)
    client.cookies.clear()

    assert r.status_code == 200, r.text
    assert r.json()["removed"] == 2
    assert _listed(headers) == []
    lock_the_account(account, account_limit)
    for token in (first, second):
        assert sign_in(account["handle"], token=token).status_code == 401


def test_a_browser_of_another_account_cannot_be_removed(account):
    other = make_account()
    try:
        trust_a_browser(other)
        (theirs,) = _listed(session_headers(other))

        r = client.delete(
            f"/api/auth/me/trusted-browsers/{theirs['id']}", headers=session_headers(account)
        )
        client.cookies.clear()

        assert r.status_code == 404
        assert len(rows(other["user_id"])) == 1
    finally:
        remove_account(other)


CONNECTORS = {
    "third_party": {"auth_type": "oauth_access_token", "client_id": "a-connector"},
    "third_party_with_profile_scope": {
        "auth_type": "oauth_access_token",
        "client_id": "a-connector",
        "scopes": ["openid", "profile", "email"],
    },
    "first_party_client_off_the_browser": {
        "auth_type": "oauth_access_token",
        "client_id": "xcelsior-web",
        "session_type": "device",
    },
}


@pytest.mark.parametrize("kind", sorted(CONNECTORS))
def test_only_the_person_can_list_or_remove_trusted_browsers(monkeypatch, account, kind):
    import routes._deps as deps

    token = trust_a_browser(account)
    (row,) = rows(account["user_id"])
    principal = {"user_id": account["user_id"], "email": account["email"], **CONNECTORS[kind]}
    monkeypatch.setattr(deps, "_get_current_user", lambda request: principal)

    for method, path in (
        ("GET", ROUTE),
        ("DELETE", f"{ROUTE}/{row['id']}"),
        ("DELETE", ROUTE),
    ):
        r = client.request(method, path, headers=cookie_header(token))
        client.cookies.clear()
        assert r.status_code == 403, f"{method} {path}: {r.text}"
        assert r.json()["error"]["code"] == "person_required"

    assert len(rows(account["user_id"])) == 1, "a refused credential removed a trusted browser"


def test_a_password_reset_revokes_the_other_trusted_browsers(account):
    resetting = trust_a_browser(account)
    trust_a_browser(account)
    trust_a_browser(account)
    (kept,) = [r for r in rows(account["user_id"]) if r["id"] == _row_id_of(account, resetting)]

    started = client.post("/api/auth/password-reset", json={"identifier": account["email"]})
    assert started.status_code == 200, started.text
    done = client.post(
        "/api/auth/password-reset/confirm",
        json={"token": started.json()["reset_token"], "new_password": NEW_PASSWORD},
        headers=cookie_header(resetting),
    )
    client.cookies.clear()

    assert done.status_code == 200, done.text
    assert [r["id"] for r in rows(account["user_id"])] == [kept["id"]]


def test_a_password_change_revokes_the_other_trusted_browsers(account):
    changing = trust_a_browser(account)
    trust_a_browser(account)
    keep_id = _row_id_of(account, changing)

    r = client.post(
        "/api/auth/change-password",
        json={"current_password": PASSWORD, "new_password": NEW_PASSWORD},
        headers=session_headers(account, changing),
    )
    client.cookies.clear()

    assert r.status_code == 200, r.text
    assert [row["id"] for row in rows(account["user_id"])] == [keep_id]


def test_a_reset_from_an_untrusted_browser_revokes_every_trusted_browser(account):
    trust_a_browser(account)

    started = client.post("/api/auth/password-reset", json={"identifier": account["email"]})
    done = client.post(
        "/api/auth/password-reset/confirm",
        json={"token": started.json()["reset_token"], "new_password": NEW_PASSWORD},
    )
    client.cookies.clear()

    assert done.status_code == 200, done.text
    assert rows(account["user_id"]) == []


def _row_id_of(account: dict, token: str):
    import trusted_browsers

    found = trusted_browsers.recognise(token, account["user_id"])
    assert found, "the token names none of the account's browsers"
    return uuid.UUID(found)
