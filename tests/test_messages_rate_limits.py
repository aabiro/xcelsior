"""Anti-spam: 30 messages a minute per sender, 20 new conversations a day.

Counted in the API's shared rate-limit state, so the budget is the same
however many workers serve the requests. Opening a conversation that already
exists is not a new conversation and costs nothing.
"""

from __future__ import annotations

import pytest

from tests._messages_people import error_code, make_person, open_with, remove

from fastapi.testclient import TestClient

from api import app

pytestmark = pytest.mark.needs_db

client = TestClient(app)


def test_the_limits_are_thirty_a_minute_and_twenty_new_conversations_a_day():
    import messages

    assert messages.SENDS_PER_MINUTE == 30
    assert messages.NEW_CONVERSATIONS_PER_DAY == 20


def test_the_thirty_first_message_in_a_minute_is_refused():
    import messages

    a, b = make_person(), make_person()
    try:
        cid = open_with(client, a, b)
        path = f"/api/messages/conversations/{cid}/messages"
        for i in range(messages.SENDS_PER_MINUTE):
            r = client.post(path, json={"body": f"message {i}"}, headers=a["headers"])
            assert r.status_code == 200, (i, r.text)
        r = client.post(path, json={"body": "one too many"}, headers=a["headers"])
        assert r.status_code == 429, r.text
        assert error_code(r) == "rate_limited"
        assert r.headers.get("retry-after") == "60"
        # The refused message was not stored, and the other person is unaffected.
        page = client.get(path, headers=b["headers"]).json()
        assert "one too many" not in [m["body"] for m in page["items"]]
        assert client.post(path, json={"body": "reply"}, headers=b["headers"]).status_code == 200
    finally:
        remove(a, b)


def test_the_twenty_first_new_conversation_in_a_day_is_refused():
    import messages

    sender = make_person()
    others = [make_person() for _ in range(messages.NEW_CONVERSATIONS_PER_DAY + 1)]
    try:
        for other in others[:-1]:
            open_with(client, sender, other)
        r = client.post(
            "/api/messages/conversations",
            json={"handle": others[-1]["handle"]},
            headers=sender["headers"],
        )
        assert r.status_code == 429, r.text
        assert error_code(r) == "new_conversation_limit"
        # An existing conversation still opens: it is not a new one.
        assert open_with(client, sender, others[0])
        # And someone else may still start one with the sender.
        assert open_with(client, others[-1], sender)
    finally:
        remove(sender, *others)
