"""The person on the other side is shown by handle; a name and presence only as they allow.

A name appears only for someone with a public profile, so messaging is not a
way to learn a private person's name. Presence is online within two minutes of
being seen, otherwise when they were last seen, and hidden entirely when they
turned it off.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from tests._messages_people import make_person, open_with, remove

from fastapi.testclient import TestClient

from api import app

pytestmark = pytest.mark.needs_db

client = TestClient(app)

NOW = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)


def test_presence_is_online_within_two_minutes_then_last_seen():
    import messages

    assert messages.presence(NOW - timedelta(seconds=119), True, now=NOW)["state"] == "online"
    later = messages.presence(NOW - timedelta(minutes=5), None, now=NOW)
    assert later["state"] == "offline"
    assert later["last_seen_at"] == (NOW - timedelta(minutes=5)).isoformat()
    assert messages.presence(None, True, now=NOW) == {"state": "offline", "last_seen_at": None}


def test_presence_turned_off_shows_nothing():
    import messages

    assert messages.presence(NOW, False, now=NOW) == {"state": "hidden", "last_seen_at": None}


def _peer_as_seen_by(viewer: dict, other: dict) -> dict:
    r = client.post(
        "/api/messages/conversations", json={"handle": other["handle"]}, headers=viewer["headers"]
    )
    assert r.status_code == 200, r.text
    return r.json()["conversation"]["peer"]


def test_a_private_persons_name_is_their_handle():
    viewer = make_person()
    private = make_person(name="Legal Name", public=False)
    try:
        from db import auth_connection

        with auth_connection() as conn:
            conn.execute(
                "INSERT INTO user_avatars (user_id, content_type, data, updated_at) "
                "VALUES (%s, 'image/png', %s, 1765000000)",
                (private["user_id"], b"\x89PNG\r\n\x1a\n"),
            )
        peer = _peer_as_seen_by(viewer, private)
        assert peer["display_name"] == private["handle"]
        assert peer["avatar_url"] is None, "a private profile's photo is not served to others"
        assert peer["public_profile"] is False
        assert "Legal Name" not in str(peer)
    finally:
        remove(viewer, private)


def test_a_public_profiles_name_is_shown_and_hidden_presence_stays_hidden():
    viewer = make_person()
    public = make_person(name="Kestrel", public=True, show_presence=False)
    try:
        from db import auth_connection

        with auth_connection() as conn:
            conn.execute(
                "UPDATE users SET last_seen_at = now() WHERE user_id = %s", (public["user_id"],)
            )
            conn.execute(
                "INSERT INTO user_avatars (user_id, content_type, data, updated_at) "
                "VALUES (%s, 'image/png', %s, 1765000000)",
                (public["user_id"], b"\x89PNG\r\n\x1a\n"),
            )
        peer = _peer_as_seen_by(viewer, public)
        assert peer["display_name"] == "Kestrel"
        assert peer["public_profile"] is True
        assert peer["presence"] == {"state": "hidden", "last_seen_at": None}
        assert peer["avatar_url"] == f"/api/profiles/{public['handle']}/avatar?v=1765000000"
        assert open_with(client, viewer, public)
    finally:
        remove(viewer, public)
