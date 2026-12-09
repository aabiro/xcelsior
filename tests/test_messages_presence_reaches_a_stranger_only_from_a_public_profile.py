"""Messaging does not tell a stranger when a private person is online.

Opening a conversation sends nothing and the person it names never sees it,
so if its summary carried their presence, anyone could watch when a private
account is signed in, to the second, without ever writing to them. Presence
therefore reaches the other person only from someone whose profile is public
(the profile shows it anyway) or who has written in the conversation, and
never when they turned it off.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api import app
from tests._messages_people import make_person, open_with, remove, say

pytestmark = pytest.mark.needs_db

client = TestClient(app)

HIDDEN = {"state": "hidden", "last_seen_at": None}


def _seen_now(person: dict) -> None:
    from db import auth_connection

    with auth_connection() as conn:
        conn.execute(
            "UPDATE users SET last_seen_at = now() WHERE user_id = %s", (person["user_id"],)
        )


def _peer_on_open(viewer: dict, other: dict) -> dict:
    r = client.post(
        "/api/messages/conversations", json={"handle": other["handle"]}, headers=viewer["headers"]
    )
    assert r.status_code == 200, r.text
    return r.json()["conversation"]["peer"]


def _peer_in_thread(viewer: dict, conversation_id: str) -> dict:
    r = client.get(
        f"/api/messages/conversations/{conversation_id}/messages", headers=viewer["headers"]
    )
    assert r.status_code == 200, r.text
    return r.json()["conversation"]["peer"]


@pytest.mark.parametrize("profile", ["none", "private"])
def test_a_stranger_who_opens_a_conversation_learns_nothing_of_a_private_persons_presence(
    profile,
):
    stranger = make_person()
    target = make_person(public=False) if profile == "private" else make_person()
    try:
        _seen_now(target)
        assert _peer_on_open(stranger, target)["presence"] == HIDDEN
        cid = open_with(client, stranger, target)
        assert _peer_in_thread(stranger, cid)["presence"] == HIDDEN
        # Writing to them does not change that: only their own message does.
        say(client, stranger, cid, "hello?")
        assert _peer_in_thread(stranger, cid)["presence"] == HIDDEN
    finally:
        remove(stranger, target)


def test_presence_appears_once_the_private_person_writes_back():
    stranger = make_person()
    target = make_person(public=False)
    try:
        cid = open_with(client, stranger, target)
        say(client, stranger, cid, "hello?")
        say(client, target, cid, "hi")
        _seen_now(target)
        assert _peer_in_thread(stranger, cid)["presence"]["state"] == "online"
        # The writer sees the stranger's presence only if the stranger wrote too.
        assert _peer_in_thread(target, cid)["presence"]["state"] in ("online", "offline")
    finally:
        remove(stranger, target)


def test_a_public_profile_shows_presence_as_its_page_does_and_off_stays_off():
    viewer = make_person()
    public = make_person(public=True)
    quiet = make_person(public=True, show_presence=False)
    try:
        _seen_now(public)
        _seen_now(quiet)
        assert _peer_on_open(viewer, public)["presence"]["state"] == "online"
        assert _peer_on_open(viewer, quiet)["presence"] == HIDDEN
    finally:
        remove(viewer, public, quiet)
