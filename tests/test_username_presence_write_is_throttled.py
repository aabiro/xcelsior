"""Being seen is written at most once a minute, and never fails a request.

`_resolve_current_user` records `users.last_seen_at` for a person's own
sign-in. A worker skips the write for an account it wrote in the last minute
(`_note_presence`), and the statement itself only writes a row last seen over
a minute ago (`UserStore.touch_last_seen`), so several workers together still
write about once a minute. Presence is a nicety: a failing write must leave
the request untouched.
"""

from __future__ import annotations

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient

import routes._deps as deps
from api import app
from db import UserStore, auth_connection

pytestmark = pytest.mark.needs_db

client = TestClient(app)


def _account() -> dict:
    response = client.post(
        "/api/auth/register",
        json={
            "email": f"uname-seen-{uuid.uuid4().hex[:10]}@xcelsior.ca",
            "password": "StrongPass123!",
            "name": "Presence Test",
        },
    )
    client.cookies.clear()
    assert response.status_code == 200, response.text
    data = response.json()
    return {
        "user_id": data["user"]["user_id"],
        "headers": {"Authorization": f"Bearer {data['access_token']}"},
    }


def _last_seen(user_id: str):
    with auth_connection() as conn:
        row = conn.execute(
            "SELECT last_seen_at FROM users WHERE user_id = %s", (user_id,)
        ).fetchone()
    return row["last_seen_at"]


@pytest.fixture(autouse=True)
def _fresh_worker_memory():
    deps._PRESENCE_WRITTEN.clear()
    yield
    deps._PRESENCE_WRITTEN.clear()


def test_a_signed_in_request_records_when_the_person_was_seen():
    account = _account()
    deps._PRESENCE_WRITTEN.clear()
    assert client.get("/api/auth/me", headers=account["headers"]).status_code == 200
    assert _last_seen(account["user_id"]) is not None


def test_a_worker_writes_presence_once_a_minute_however_many_requests(monkeypatch):
    account = _account()
    deps._PRESENCE_WRITTEN.clear()
    writes: list[str] = []
    monkeypatch.setattr(UserStore, "touch_last_seen", staticmethod(writes.append))
    for _ in range(5):
        assert client.get("/api/auth/me", headers=account["headers"]).status_code == 200
    assert writes == [account["user_id"]]

    # A minute later, the next request writes again.
    deps._PRESENCE_WRITTEN[account["user_id"]] -= deps._PRESENCE_INTERVAL_SEC + 1
    client.get("/api/auth/me", headers=account["headers"])
    assert writes == [account["user_id"]] * 2


def test_the_statement_itself_writes_a_row_at_most_once_a_minute():
    account = _account()
    with auth_connection() as conn:
        conn.execute(
            "UPDATE users SET last_seen_at = NULL WHERE user_id = %s", (account["user_id"],)
        )
    assert UserStore.touch_last_seen(account["user_id"]) is True
    first = _last_seen(account["user_id"])
    assert UserStore.touch_last_seen(account["user_id"]) is False
    assert _last_seen(account["user_id"]) == first

    with auth_connection() as conn:
        conn.execute(
            "UPDATE users SET last_seen_at = now() - interval '61 seconds' WHERE user_id = %s",
            (account["user_id"],),
        )
    assert UserStore.touch_last_seen(account["user_id"]) is True


def test_a_failing_presence_write_does_not_fail_the_request(monkeypatch):
    account = _account()
    deps._PRESENCE_WRITTEN.clear()

    def broken(_user_id):
        raise RuntimeError("database unavailable for presence")

    monkeypatch.setattr(UserStore, "touch_last_seen", staticmethod(broken))
    response = client.get("/api/auth/me", headers=account["headers"])
    assert response.status_code == 200
    assert response.json()["user"]["user_id"] == account["user_id"]


def test_machine_credentials_are_not_presence():
    """The master token resolves to no person, so nothing is written for it."""
    token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
    client.get("/api/auth/introspect", headers={"Authorization": f"Bearer {token}"})
    assert "api-admin" not in deps._PRESENCE_WRITTEN
