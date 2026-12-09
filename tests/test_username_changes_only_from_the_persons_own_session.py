"""A username is claimed or changed only by the person at their own session.

The handle is the public name on every profile link, review and message, and
a change starts the thirty-day cooldown. A third-party connector token, whatever
scopes it was granted, therefore cannot change it: one that did would leave
the person unable to change it back for a month. The dashboard session can.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api import app
from tests._messages_people import make_person, remove

pytestmark = pytest.mark.needs_db

client = TestClient(app)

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


def _handle_of(user_id: str) -> tuple[str | None, object]:
    from db import auth_connection

    with auth_connection() as conn:
        row = conn.execute(
            "SELECT username, username_changed_at FROM users WHERE user_id = %s", (user_id,)
        ).fetchone()
    return row["username"], row["username_changed_at"]


@pytest.mark.parametrize("kind", sorted(CONNECTORS))
def test_a_connector_token_cannot_change_a_username(monkeypatch, kind):
    import routes._deps as deps

    me = make_person()
    try:
        principal = {"user_id": me["user_id"], "email": me["email"], **CONNECTORS[kind]}
        monkeypatch.setattr(deps, "_get_current_user", lambda request: principal)
        before = _handle_of(me["user_id"])

        r = client.put("/api/auth/me/username", json={"username": f"x{me['handle'][3:]}"})

        assert r.status_code == 403, r.text
        assert r.json()["error"]["code"] == "person_required"
        assert _handle_of(me["user_id"]) == before, "the handle and its cooldown are untouched"
    finally:
        remove(me)


def test_the_person_at_their_own_session_changes_their_username():
    me = make_person()
    try:
        wanted = f"x{me['handle'][3:]}"
        r = client.put("/api/auth/me/username", json={"username": wanted}, headers=me["headers"])
        assert r.status_code == 200, r.text
        assert _handle_of(me["user_id"])[0] == wanted
    finally:
        from db import auth_connection

        with auth_connection() as conn:
            conn.execute("DELETE FROM username_history WHERE user_id = %s", (me["user_id"],))
        remove(me)
