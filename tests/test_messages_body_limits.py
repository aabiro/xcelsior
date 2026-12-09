"""A message is plain text of 1 to 4,000 characters after trimming.

The limit lives in ``messages.MAX_BODY_CHARS`` and in the database's
``ck_dm_messages_body``; a test here fails if the two part. The refusal names
the limit, so the client shows it without keeping a copy.
"""

from __future__ import annotations

import re

import pytest

from tests._messages_people import error_code, make_person, open_with, remove

from fastapi.testclient import TestClient

from api import app

pytestmark = pytest.mark.needs_db

client = TestClient(app)


@pytest.fixture
def conversation():
    a, b = make_person(), make_person()
    cid = open_with(client, a, b)
    yield a, cid
    remove(a, b)


def _send(a: dict, cid: str, body):
    return client.post(
        f"/api/messages/conversations/{cid}/messages", json={"body": body}, headers=a["headers"]
    )


def test_the_limit_in_code_is_the_limit_in_the_database():
    import messages
    from db import auth_connection

    with auth_connection() as conn:
        definition = conn.execute(
            "SELECT pg_get_constraintdef(oid) AS d FROM pg_constraint "
            "WHERE conname = 'ck_dm_messages_body'"
        ).fetchone()["d"]
    bounds = [int(n) for n in re.findall(r"\d+", definition)]
    assert bounds == [1, messages.MAX_BODY_CHARS], definition


def test_an_empty_or_blank_message_is_refused(conversation):
    a, cid = conversation
    for body in ("", "   ", "\n\t \n"):
        r = _send(a, cid, body)
        assert r.status_code == 422, (body, r.text)
        assert error_code(r) == "body_length"


def test_four_thousand_characters_are_accepted_and_one_more_is_refused(conversation):
    import messages

    a, cid = conversation
    assert _send(a, cid, "x" * messages.MAX_BODY_CHARS).status_code == 200
    r = _send(a, cid, "x" * (messages.MAX_BODY_CHARS + 1))
    assert r.status_code == 422
    assert error_code(r) == "body_length"
    assert r.json()["error"]["max"] == messages.MAX_BODY_CHARS


def test_the_limit_counts_after_trimming(conversation):
    import messages

    a, cid = conversation
    padded = "   " + "y" * messages.MAX_BODY_CHARS + "\n\n"
    r = _send(a, cid, padded)
    assert r.status_code == 200, r.text
    assert r.json()["message"]["body"] == "y" * messages.MAX_BODY_CHARS


def test_a_message_is_stored_as_plain_text(conversation):
    a, cid = conversation
    r = _send(a, cid, "  <b>bold</b> & <script>x</script>\r\nline two\x00\x07  ")
    assert r.status_code == 200, r.text
    # Markup is kept as the characters typed (the client escapes it); only
    # control characters and the outer space go.
    assert r.json()["message"]["body"] == "<b>bold</b> & <script>x</script>\nline two"
