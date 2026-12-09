"""Who may take a handle: nobody else's, nobody's held one, and not too often.

`PUT /api/auth/me/username` claims or changes the caller's handle in one
transaction (`UserStore.set_username`):

* a handle in use, or given up less than `HANDLE_HOLD_DAYS` ago by someone
  else, is `taken` (409), and the unique index settles a race the same way;
* a rename is refused for `RENAME_COOLDOWN_DAYS` after the last one, but a
  first claim is not a rename;
* the handle given up is held for its old owner, who can take it back.
"""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient

import usernames
from api import app
from db import UserStore, auth_connection

pytestmark = pytest.mark.needs_db

client = TestClient(app)
PASSWORD = "StrongPass123!"
_created: list[str] = []


def _handle() -> str:
    return f"hold{uuid.uuid4().hex[:10]}"


def _account(username: str | None = None) -> dict:
    email = f"uname-hold-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    body = {"email": email, "password": PASSWORD, "name": "Hold Test"}
    if username:
        body["username"] = username
    response = client.post("/api/auth/register", json=body)
    client.cookies.clear()
    assert response.status_code == 200, response.text
    data = response.json()
    _created.append(data["user"]["user_id"])
    return {
        "email": email,
        "user_id": data["user"]["user_id"],
        "headers": {"Authorization": f"Bearer {data['access_token']}"},
    }


def _claim(account: dict, handle: str):
    return client.put(
        "/api/auth/me/username", json={"username": handle}, headers=account["headers"]
    )


def _check(handle: str, account: dict | None = None) -> dict:
    headers = account["headers"] if account else {}
    response = client.get("/api/auth/username/check", params={"u": handle}, headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def _renamed_days_ago(account: dict, days: int) -> None:
    with auth_connection() as conn:
        conn.execute(
            "UPDATE users SET username_changed_at = now() - make_interval(days => %s) "
            "WHERE user_id = %s",
            (days, account["user_id"]),
        )


def _held(handle: str) -> dict | None:
    with auth_connection() as conn:
        row = conn.execute(
            "SELECT user_id, held_until FROM username_history WHERE username = %s", (handle,)
        ).fetchone()
    return dict(row) if row else None


@pytest.fixture(scope="module", autouse=True)
def _forget_accounts():
    yield
    with auth_connection() as conn:
        conn.execute("DELETE FROM username_history WHERE user_id = ANY(%s)", (_created,))
        conn.execute("UPDATE users SET username = NULL WHERE user_id = ANY(%s)", (_created,))


# ── Taken ────────────────────────────────────────────────────────────


def test_a_handle_in_use_is_taken_at_sign_up_at_claim_and_in_the_check():
    handle = _handle()
    _account(handle)
    other = _account()

    signup = client.post(
        "/api/auth/register",
        json={
            "email": f"uname-hold-{uuid.uuid4().hex[:10]}@xcelsior.ca",
            "password": PASSWORD,
            "username": handle,
        },
    )
    client.cookies.clear()
    assert signup.status_code == 409, signup.text
    assert signup.json()["error"]["reason"] == "taken"

    claim = _claim(other, handle)
    assert claim.status_code == 409, claim.text
    assert claim.json()["error"]["reason"] == "taken"

    check = _check(handle)
    assert check["available"] is False and check["reason"] == "taken"
    assert 1 <= len(check["suggestions"]) <= 3
    assert handle not in check["suggestions"]
    for suggestion in check["suggestions"]:
        assert _check(suggestion)["available"] is True, suggestion


def test_the_unique_index_decides_a_race_and_the_loser_gets_taken(monkeypatch):
    """Both claimants passed the check; the index refuses the second write."""
    handle = _handle()
    _account(handle)
    loser = _account()
    monkeypatch.setattr(usernames, "taken", lambda *_a, **_k: False)
    with pytest.raises(usernames.UsernameRefused) as refused:
        UserStore.set_username(loser["user_id"], handle)
    assert refused.value.reason == "taken"
    assert UserStore.get_username(loser["user_id"]) is None


# ── First claim, rename, hold ────────────────────────────────────────


def test_a_first_claim_is_not_a_rename_and_starts_no_cooldown():
    account = _account()
    handle = _handle()
    response = _claim(account, handle)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["username"] == handle and body["previous"] is None
    assert body["can_rename_at"] is None
    assert body["username_changed_at"] is None

    me = client.get("/api/auth/me", headers=account["headers"]).json()["user"]
    assert me["username"] == handle
    assert me["can_rename_at"] is None
    assert me["username_suggestion"] is None


def test_a_rename_holds_the_old_handle_for_its_owner_and_nobody_else_can_take_it():
    first, second = _handle(), _handle()
    owner = _account(first)
    stranger = _account()

    renamed = _claim(owner, second)
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["previous"] == first

    hold = _held(first)
    assert hold and hold["user_id"] == owner["user_id"]
    days = (hold["held_until"] - datetime.now(UTC)).days
    assert usernames.HANDLE_HOLD_DAYS - 1 <= days <= usernames.HANDLE_HOLD_DAYS

    taken = _claim(stranger, first)
    assert taken.status_code == 409 and taken.json()["error"]["reason"] == "taken"
    assert _check(first, stranger)["reason"] == "taken"
    with auth_connection() as conn, conn.cursor() as cur:
        assert usernames.resolve(cur, first) == (owner["user_id"], second)


def test_a_rename_within_the_cooldown_is_refused_with_when_it_is_allowed():
    owner = _account(_handle())
    assert _claim(owner, _handle()).status_code == 200

    refused = _claim(owner, _handle())
    assert refused.status_code == 409, refused.text
    error = refused.json()["error"]
    assert error["reason"] == "cooldown"
    allowed_at = datetime.fromisoformat(error["can_rename_at"])
    expected = datetime.now(UTC) + timedelta(days=usernames.RENAME_COOLDOWN_DAYS)
    assert abs((allowed_at - expected).total_seconds()) < 120

    me = client.get("/api/auth/me", headers=owner["headers"]).json()["user"]
    assert me["can_rename_at"] == error["can_rename_at"]
    assert _check(_handle(), owner)["reason"] == "cooldown"


def test_the_owner_can_take_back_a_held_handle_and_the_hold_ends():
    first, second = _handle(), _handle()
    owner = _account(first)
    assert _claim(owner, second).status_code == 200
    # Their own held handle reads as theirs, but the rename still waits.
    assert _check(first, owner)["reason"] == "cooldown"

    _renamed_days_ago(owner, usernames.RENAME_COOLDOWN_DAYS + 1)
    assert _check(first, owner)["available"] is True

    back = _claim(owner, first)
    assert back.status_code == 200, back.text
    assert back.json()["username"] == first
    assert _held(first) is None, "taking a held handle back left its hold behind"
    assert (_held(second) or {}).get("user_id") == owner["user_id"]


def test_a_hold_that_has_run_out_frees_the_handle_for_anyone():
    first = _handle()
    owner = _account(first)
    assert _claim(owner, _handle()).status_code == 200
    with auth_connection() as conn:
        conn.execute(
            "UPDATE username_history SET released_at = now() - interval '100 days', "
            "held_until = now() - interval '1 day' WHERE username = %s",
            (first,),
        )
    newcomer = _account()
    assert _check(first, newcomer)["available"] is True
    assert _claim(newcomer, first).status_code == 200


def test_claiming_your_current_handle_again_changes_nothing():
    handle = _handle()
    owner = _account(handle)
    again = _claim(owner, handle.upper())
    assert again.status_code == 200
    assert again.json()["username"] == handle and again.json()["previous"] == handle
    assert _check(handle, owner)["available"] is True


def test_a_malformed_claim_is_refused_with_its_shape_reason():
    owner = _account()
    response = _claim(owner, "no.dots")
    assert response.status_code == 422
    assert response.json()["error"]["reason"] == "characters"


def test_the_handle_is_written_only_through_its_own_path():
    """`UserStore.update_user` and `PATCH /api/auth/me` do not set it."""
    owner = _account()
    UserStore.update_user(owner["email"], {"username": _handle()})
    client.patch("/api/auth/me", json={"username": _handle()}, headers=owner["headers"])
    assert UserStore.get_username(owner["user_id"]) is None


def test_claiming_requires_a_signed_in_person():
    response = client.put("/api/auth/me/username", json={"username": _handle()})
    assert response.status_code == 401
