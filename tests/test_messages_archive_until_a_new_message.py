"""Archiving hides a conversation from your inbox until a new message arrives in it.

The archive is per person: the other side's inbox is unchanged. Archived
conversations are listed with ``archived=1`` and are not counted as unread.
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


def _ids(person: dict, archived: bool = False) -> list[str]:
    q = "?archived=1" if archived else ""
    r = client.get(f"/api/messages/conversations{q}", headers=person["headers"])
    assert r.status_code == 200, r.text
    return [c["conversation_id"] for c in r.json()["items"]]


def test_archiving_moves_a_conversation_out_of_the_inbox_for_you_only(pair):
    a, b = pair
    cid = open_with(client, a, b)
    say(client, a, cid)
    r = client.put(f"/api/messages/conversations/{cid}/archive", headers=b["headers"])
    assert r.status_code == 200 and r.json()["archived"] is True
    assert cid not in _ids(b)
    assert cid in _ids(b, archived=True)
    assert cid in _ids(a), "the other person's inbox does not change"
    unread = client.get("/api/messages/unread-count", headers=b["headers"]).json()
    assert unread["messages"] == 0, "archived conversations are not counted"


def test_a_new_message_brings_an_archived_conversation_back(pair):
    a, b = pair
    cid = open_with(client, a, b)
    say(client, a, cid)
    client.put(f"/api/messages/conversations/{cid}/archive", headers=b["headers"])
    client.put(f"/api/messages/conversations/{cid}/archive", headers=a["headers"])
    say(client, a, cid, "back again")
    assert cid in _ids(b) and cid not in _ids(b, archived=True)
    assert cid in _ids(a), "replying from the archive brings it back for the sender too"
    row = next(
        c
        for c in client.get("/api/messages/conversations", headers=b["headers"]).json()["items"]
        if c["conversation_id"] == cid
    )
    assert row["archived"] is False and row["unread_count"] == 2


def test_unarchiving_brings_it_back_by_hand(pair):
    a, b = pair
    cid = open_with(client, a, b)
    say(client, a, cid)
    client.put(f"/api/messages/conversations/{cid}/archive", headers=b["headers"])
    r = client.delete(f"/api/messages/conversations/{cid}/archive", headers=b["headers"])
    assert r.status_code == 200 and r.json()["archived"] is False
    assert cid in _ids(b)


def test_a_conversation_with_no_messages_is_not_listed(pair):
    a, b = pair
    cid = open_with(client, a, b)
    assert cid not in _ids(a) and cid not in _ids(b)
