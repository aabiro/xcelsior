"""Two people have one conversation, however many times and from whichever side it is opened.

The pair is stored ordered under a unique constraint, so when both people open
it at the same moment the insert that loses finds the winner's row instead of
making a second conversation.
"""

from __future__ import annotations

import threading

import pytest

from tests._messages_people import make_person, open_with, remove

from fastapi.testclient import TestClient

from api import app

pytestmark = pytest.mark.needs_db

client = TestClient(app)


@pytest.fixture
def pair():
    a, b = make_person(), make_person()
    yield a, b
    remove(a, b)


def _rows_for(a: dict, b: dict) -> int:
    from db import auth_connection

    low, high = sorted((a["user_id"], b["user_id"]))
    with auth_connection() as conn:
        return conn.execute(
            "SELECT count(*) AS n FROM dm_conversations WHERE user_low = %s AND user_high = %s",
            (low, high),
        ).fetchone()["n"]


def test_opening_from_either_side_gives_the_same_conversation(pair):
    a, b = pair
    first = open_with(client, a, b)
    assert open_with(client, a, b) == first
    assert open_with(client, b, a) == first
    assert _rows_for(a, b) == 1


def test_both_people_opening_at_once_share_one_conversation(pair):
    """Both requests pass the "no conversation yet" check before either inserts."""
    import messages
    from db import auth_connection

    a, b = pair
    both_checked = threading.Barrier(2, timeout=20)
    results: dict[str, tuple[dict, bool]] = {}
    errors: list[BaseException] = []

    def open_as(me: dict, other: dict) -> None:
        try:
            with auth_connection() as conn:
                with conn.cursor() as cur:
                    results[me["user_id"]] = messages.open_conversation(
                        cur,
                        me["user_id"],
                        me["handle"],
                        other["handle"],
                        before_create=both_checked.wait,
                    )
        except BaseException as exc:  # surfaced below; a thread cannot fail the test
            errors.append(exc)

    threads = [
        threading.Thread(target=open_as, args=(a, b)),
        threading.Thread(target=open_as, args=(b, a)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors, errors
    (sa, created_a), (sb, created_b) = results[a["user_id"]], results[b["user_id"]]
    assert sa["conversation_id"] == sb["conversation_id"]
    assert sorted([created_a, created_b]) == [False, True], "exactly one side created it"
    assert _rows_for(a, b) == 1
