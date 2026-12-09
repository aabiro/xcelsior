"""Starting a conversation or sending a message needs a username.

The other person is shown who wrote by handle, so an account without one is
asked to claim it first (409 ``username_required``). A person cannot start a
conversation with themselves.
"""

from __future__ import annotations

import pytest

from tests._messages_people import error_code, make_person, remove

from fastapi.testclient import TestClient

from api import app

pytestmark = pytest.mark.needs_db

client = TestClient(app)


@pytest.fixture
def people():
    nameless, host = make_person(handle=False), make_person()
    yield nameless, host
    remove(nameless, host)


def test_an_account_without_a_username_cannot_start_a_conversation(people):
    nameless, host = people
    r = client.post(
        "/api/messages/conversations", json={"handle": host["handle"]}, headers=nameless["headers"]
    )
    assert r.status_code == 409, r.text
    assert error_code(r) == "username_required"


def test_an_account_without_a_username_cannot_send_in_a_conversation(people):
    from db import auth_connection

    nameless, host = people
    low, high = sorted((nameless["user_id"], host["user_id"]))
    with auth_connection() as conn:
        cid = conn.execute(
            "INSERT INTO dm_conversations (user_low, user_high) VALUES (%s, %s) "
            "RETURNING conversation_id",
            (low, high),
        ).fetchone()["conversation_id"]
    r = client.post(
        f"/api/messages/conversations/{cid}/messages",
        json={"body": "hello"},
        headers=nameless["headers"],
    )
    assert r.status_code == 409, r.text
    assert error_code(r) == "username_required"


def test_nobody_can_message_themselves(people):
    _, host = people
    r = client.post(
        "/api/messages/conversations", json={"handle": host["handle"]}, headers=host["headers"]
    )
    assert r.status_code == 400 and error_code(r) == "self"


def test_a_handle_nobody_holds_is_not_found(people):
    _, host = people
    r = client.post(
        "/api/messages/conversations", json={"handle": "no-such-person-x"}, headers=host["headers"]
    )
    assert r.status_code == 404


def test_a_handle_is_found_however_it_was_typed(people):
    _, host = people
    other = make_person()
    try:
        r = client.post(
            "/api/messages/conversations",
            json={"handle": f"  @{other['handle'].upper()} "},
            headers=host["headers"],
        )
        assert r.status_code == 200, r.text
        assert r.json()["conversation"]["peer"]["handle"] == other["handle"]
    finally:
        remove(other)
