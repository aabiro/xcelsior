"""Unread counts follow a read marker that only moves forward.

Unread means messages from the other person after your marker. The marker
moves to the message you name, never back, and never past the newest message
in that conversation, so a client cannot mark messages read before they exist.
"""

from __future__ import annotations

import pytest

from tests._messages_people import make_person, open_with, remove, say

from fastapi.testclient import TestClient

from api import app

pytestmark = pytest.mark.needs_db

client = TestClient(app)


@pytest.fixture
def pair():
    a, b = make_person(), make_person()
    yield a, b
    remove(a, b)


def _read(person: dict, cid: str, message_id: int) -> dict:
    r = client.post(
        f"/api/messages/conversations/{cid}/read",
        json={"message_id": message_id},
        headers=person["headers"],
    )
    assert r.status_code == 200, r.text
    return r.json()


def _unread(person: dict) -> dict:
    return client.get("/api/messages/unread-count", headers=person["headers"]).json()


def _inbox_row(person: dict, cid: str) -> dict:
    items = client.get("/api/messages/conversations", headers=person["headers"]).json()["items"]
    return next(c for c in items if c["conversation_id"] == cid)


def test_unread_counts_only_the_other_persons_messages_after_the_marker(pair):
    a, b = pair
    cid = open_with(client, a, b)
    say(client, b, cid, "my own message is never unread to me")
    ids = [say(client, a, cid, f"m{i}")["message_id"] for i in range(3)]
    assert _unread(b) == {"messages": 3, "conversations": 1}
    assert _unread(a) == {"messages": 0, "conversations": 0}
    assert _inbox_row(b, cid)["unread_count"] == 3

    assert _read(b, cid, ids[1])["unread_count"] == 1
    assert _unread(b) == {"messages": 1, "conversations": 1}


def test_the_marker_never_moves_back(pair):
    a, b = pair
    cid = open_with(client, a, b)
    ids = [say(client, a, cid)["message_id"] for _ in range(3)]
    assert _read(b, cid, ids[2])["last_read_message_id"] == ids[2]
    back = _read(b, cid, ids[0])
    assert back["last_read_message_id"] == ids[2]
    assert back["unread_count"] == 0


def test_the_marker_stops_at_the_newest_message_in_the_conversation(pair):
    a, b = pair
    cid = open_with(client, a, b)
    last = say(client, a, cid)["message_id"]
    ahead = _read(b, cid, 10**15)
    assert ahead["last_read_message_id"] == last
    later = say(client, a, cid, "sent after the jump")["message_id"]
    assert later > last
    assert _unread(b)["messages"] == 1, "a message sent later must still arrive unread"


def test_a_message_id_from_another_conversation_moves_nothing_past_this_one(pair):
    a, b = pair
    c = make_person()
    try:
        mine = open_with(client, a, b)
        first = say(client, a, mine)["message_id"]
        other = open_with(client, c, b)
        foreign = say(client, c, other)["message_id"]
        assert foreign > first
        assert _read(b, mine, foreign)["last_read_message_id"] == first
        assert _unread(b)["messages"] == 1, "the other conversation stays unread"
    finally:
        remove(c)


def test_replying_reads_what_came_before(pair):
    a, b = pair
    cid = open_with(client, a, b)
    say(client, a, cid, "question")
    reply = say(client, b, cid, "answer")
    assert _inbox_row(b, cid)["last_read_message_id"] == reply["message_id"]
    assert _unread(b)["messages"] == 0
    assert _unread(a)["messages"] == 1
