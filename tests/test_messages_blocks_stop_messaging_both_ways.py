"""A block stops messaging in both directions, and never says who blocked whom.

The person blocked and the person who blocked get the same refusal, word for
word, whether they try to start a conversation or send in an existing one.
"""

from __future__ import annotations

import pytest

from tests._messages_people import error_code, make_person, open_with, remove, say

from fastapi.testclient import TestClient

from api import app

pytestmark = pytest.mark.needs_db

client = TestClient(app)


@pytest.fixture
def pair():
    a, b = make_person(), make_person()
    yield a, b
    remove(a, b)


def _block(blocker: dict, blocked: dict):
    return client.put(f"/api/messages/blocks/{blocked['handle']}", headers=blocker["headers"])


def _send(sender: dict, cid: str):
    return client.post(
        f"/api/messages/conversations/{cid}/messages",
        json={"body": "still there?"},
        headers=sender["headers"],
    )


def _open(sender: dict, recipient: dict):
    return client.post(
        "/api/messages/conversations",
        json={"handle": recipient["handle"]},
        headers=sender["headers"],
    )


def test_a_block_refuses_both_people_with_the_same_answer(pair):
    a, b = pair
    cid = open_with(client, a, b)
    say(client, b, cid)
    r = _block(a, b)
    assert r.status_code == 200, r.text
    assert r.json() == {"handle": b["handle"], "blocked": True}

    refusals = [_send(a, cid), _send(b, cid), _open(a, b), _open(b, a)]
    for r in refusals:
        assert r.status_code == 403, r.text
        assert error_code(r) == "cannot_message"
    bodies = {r.json()["error"]["message"] for r in refusals}
    assert len(bodies) == 1, f"the refusal differs by side and so tells who blocked: {bodies}"


def test_unblocking_lets_both_people_message_again(pair):
    a, b = pair
    cid = open_with(client, a, b)
    _block(b, a)
    assert _send(a, cid).status_code == 403
    r = client.delete(f"/api/messages/blocks/{a['handle']}", headers=b["headers"])
    assert r.status_code == 200 and r.json()["blocked"] is False
    assert _send(a, cid).status_code == 200
    assert _send(b, cid).status_code == 200


def test_blocking_twice_is_harmless_and_the_list_shows_whom_you_blocked(pair):
    a, b = pair
    assert _block(a, b).status_code == 200
    assert _block(a, b).status_code == 200
    listed = client.get("/api/messages/blocks", headers=a["headers"]).json()
    assert [i["handle"] for i in listed["items"]] == [b["handle"]]
    # The blocked person cannot see that they are on anyone's list.
    theirs = client.get("/api/messages/blocks", headers=b["headers"]).json()
    assert theirs["items"] == []


def test_the_inbox_marks_a_conversation_you_blocked_and_only_yours(pair):
    a, b = pair
    cid = open_with(client, a, b)
    say(client, a, cid)
    _block(a, b)
    mine = client.get("/api/messages/conversations", headers=a["headers"]).json()["items"]
    theirs = client.get("/api/messages/conversations", headers=b["headers"]).json()["items"]
    assert [c["blocked_by_me"] for c in mine if c["conversation_id"] == cid] == [True]
    assert [c["blocked_by_me"] for c in theirs if c["conversation_id"] == cid] == [False]


def test_you_cannot_block_yourself_or_a_handle_nobody_has(pair):
    a, _ = pair
    r = client.put(f"/api/messages/blocks/{a['handle']}", headers=a["headers"])
    assert r.status_code == 400 and error_code(r) == "self"
    r = client.put("/api/messages/blocks/nobody-has-this-handle", headers=a["headers"])
    assert r.status_code == 404
