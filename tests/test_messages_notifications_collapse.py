"""A conversation raises at most one unread notification at a time.

The first message notifies the recipient; further messages add none while that
notification is unread. Reading the conversation reads it, so the next message
notifies again. Someone who turned notifications off gets none.
"""

from __future__ import annotations

import pytest

from tests._messages_people import make_person, open_with, remove, say

from fastapi.testclient import TestClient

from api import app

pytestmark = pytest.mark.needs_db

client = TestClient(app)


def _notices(person: dict, cid: str) -> list[dict]:
    from db import auth_connection

    with auth_connection() as conn:
        rows = conn.execute(
            "SELECT type, title, body, read, action_url, entity_type FROM notifications "
            "WHERE user_id = %s AND entity_id = %s ORDER BY created_at",
            (person["user_id"], cid),
        ).fetchall()
    return [dict(r) for r in rows]


def test_many_messages_raise_one_unread_notification():
    a, b = make_person(), make_person()
    try:
        cid = open_with(client, a, b)
        for i in range(4):
            say(client, a, cid, f"message {i}")
        notices = _notices(b, cid)
        assert len(notices) == 1, notices
        n = notices[0]
        assert n["read"] == 0
        assert n["type"] == "message" and n["entity_type"] == "dm_conversation"
        assert n["action_url"] == f"/dashboard/messages/{cid}"
        assert a["handle"] in n["title"]
        assert _notices(a, cid) == [], "the sender is not notified of their own messages"
    finally:
        remove(a, b)


def test_reading_the_conversation_reads_its_notification_and_the_next_message_notifies_again():
    a, b = make_person(), make_person()
    try:
        cid = open_with(client, a, b)
        last = say(client, a, cid)["message_id"]
        client.post(
            f"/api/messages/conversations/{cid}/read",
            json={"message_id": last},
            headers=b["headers"],
        )
        assert [n["read"] for n in _notices(b, cid)] == [1]
        say(client, a, cid, "one more thing")
        assert [n["read"] for n in _notices(b, cid)] == [1, 0]
    finally:
        remove(a, b)


def test_reading_part_of_a_conversation_keeps_its_notification_unread():
    a, b = make_person(), make_person()
    try:
        cid = open_with(client, a, b)
        first = say(client, a, cid)["message_id"]
        say(client, a, cid)
        client.post(
            f"/api/messages/conversations/{cid}/read",
            json={"message_id": first},
            headers=b["headers"],
        )
        assert [n["read"] for n in _notices(b, cid)] == [0]
    finally:
        remove(a, b)


def test_replying_reads_your_notification_so_the_next_message_notifies_you():
    a, b = make_person(), make_person()
    try:
        cid = open_with(client, a, b)
        say(client, a, cid, "question")
        say(client, b, cid, "answer")
        assert [n["read"] for n in _notices(b, cid)] == [1]
        say(client, a, cid, "follow-up")
        assert [n["read"] for n in _notices(b, cid)] == [1, 0]
    finally:
        remove(a, b)


def test_nobody_is_notified_who_turned_notifications_off():
    a, b = make_person(), make_person(notifications=False)
    try:
        cid = open_with(client, a, b)
        say(client, a, cid)
        assert _notices(b, cid) == []
    finally:
        remove(a, b)
