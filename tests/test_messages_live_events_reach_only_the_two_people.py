"""A message's live event reaches the two people in the conversation and nobody else.

``GET /api/stream`` delivers a ``dm.message`` only to the user ids it names.
A platform admin, who sees every job and host event, does not receive it: the
admin bypass is for fleet events, not for people's conversations. The
recipient list is honoured on person-addressed events only, so a recipient
key slipped into any other payload widens nothing.

The stream generator is driven directly, as in
``test_sse_generator_replays_and_keeps_alive.py``.
"""

from __future__ import annotations

import asyncio
import json
import os

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

import routes._deps as deps  # noqa: E402
from routes.health import _dashboard_event_visible, _sse_generator  # noqa: E402

ALICE = {"user_id": "user-dm-alice", "email": "alice@example.com", "role": "submitter"}
BOB = {"user_id": "user-dm-bob", "email": "bob@example.com", "role": "submitter"}
MALLORY = {"user_id": "user-dm-mallory", "email": "mallory@example.com", "role": "submitter"}
ADMIN = {
    "user_id": "user-dm-admin",
    "email": "admin@example.com",
    "role": "admin",
    "is_admin": True,
}


class _FakeRequest:
    def __init__(self, user: dict):
        self.user = user

    async def is_disconnected(self) -> bool:
        return False


async def _take(gen, count: int, timeout: float = 8.0) -> list[str]:
    out: list[str] = []

    async def pump():
        async for chunk in gen:
            if chunk.startswith(":"):
                continue  # keepalive
            out.append(chunk)
            if len(out) >= count:
                return

    await asyncio.wait_for(pump(), timeout=timeout)
    return out


def _event(chunk: str) -> tuple[str, dict]:
    kind = chunk.split("event: ", 1)[1].split("\n", 1)[0]
    return kind, json.loads(chunk.split("data: ", 1)[1].strip())


def _dm(a: dict, b: dict, conversation_id: str = "c-1") -> dict:
    import messages

    return {
        "conversation_id": conversation_id,
        "message_id": 7,
        "sender_id": a["user_id"],
        "preview": "hello",
        messages.RECIPIENTS_KEY: sorted([a["user_id"], b["user_id"]]),
    }


@pytest.fixture(autouse=True)
def streams(monkeypatch):
    monkeypatch.setattr("routes.health._require_auth", lambda request: dict(request.user))
    with deps._sse_lock:
        deps._sse_subscribers.clear()
    yield
    with deps._sse_lock:
        deps._sse_subscribers.clear()


async def _open(user: dict):
    gen = _sse_generator(_FakeRequest(user), last_event_id=None)
    await _take(gen, 2)  # retry hint and "connected"
    return gen


async def test_both_people_receive_the_message_event():
    alice, bob = await _open(ALICE), await _open(BOB)
    deps.broadcast_sse("dm.message", _dm(ALICE, BOB))
    for gen in (alice, bob):
        kind, data = _event((await _take(gen, 1))[0])
        assert kind == "dm.message"
        assert data["conversation_id"] == "c-1" and data["preview"] == "hello"
        await gen.aclose()


async def test_an_admin_and_a_stranger_do_not_receive_it():
    """Each stream's first event after the message is the next one meant for it."""
    admin, mallory = await _open(ADMIN), await _open(MALLORY)
    deps.broadcast_sse("dm.message", _dm(ALICE, BOB))
    # The admin sees fleet events, so a host event is the admin's next one ...
    deps.broadcast_sse("host_update", {"host_id": "h-dm-1", "status": "active"})
    # ... and a message addressed to Mallory is Mallory's.
    deps.broadcast_sse("dm.message", _dm(MALLORY, BOB, conversation_id="c-2"))

    kind, data = _event((await _take(admin, 1))[0])
    assert kind == "host_update", "the admin received someone else's message"
    kind, data = _event((await _take(mallory, 1))[0])
    assert (kind, data["conversation_id"]) == ("dm.message", "c-2")
    await admin.aclose()
    await mallory.aclose()


def test_a_recipient_key_in_any_other_event_widens_nothing():
    import messages

    forged = {"job_id": "job-not-mallorys", messages.RECIPIENTS_KEY: [MALLORY["user_id"]]}
    assert _dashboard_event_visible(MALLORY, forged, "job_log") is False


def test_a_person_addressed_event_without_recipients_reaches_nobody():
    assert _dashboard_event_visible(ADMIN, {"conversation_id": "c-1"}, "dm.message") is False
    assert _dashboard_event_visible(ALICE, {"conversation_id": "c-1"}, "dm.message") is False


def test_a_connector_or_machine_credential_does_not_receive_it():
    data = _dm(ALICE, BOB)
    connector = {**ALICE, "auth_type": "oauth_access_token", "client_id": "third-party"}
    machine = {**ALICE, "auth_type": "agent_api_key"}
    assert _dashboard_event_visible(ALICE, data, "dm.message") is True
    assert _dashboard_event_visible(connector, data, "dm.message") is False
    assert _dashboard_event_visible(machine, data, "dm.message") is False


@pytest.mark.needs_db
def test_sending_publishes_ids_and_a_preview_to_both_people(monkeypatch):
    from fastapi.testclient import TestClient

    import db
    import messages
    from api import app
    from tests._messages_people import make_person, open_with, remove

    published: list[tuple[str, dict]] = []
    monkeypatch.setattr(db, "emit_event", lambda kind, data: published.append((kind, data)))
    client = TestClient(app)
    a, b = make_person(), make_person()
    try:
        cid = open_with(client, a, b)
        long_body = "word " * 400
        r = client.post(
            f"/api/messages/conversations/{cid}/messages",
            json={"body": long_body},
            headers=a["headers"],
        )
        assert r.status_code == 200, r.text
        sent = [d for k, d in published if k == messages.EVENT_MESSAGE]
        assert len(sent) == 1
        event = sent[0]
        assert event[messages.RECIPIENTS_KEY] == sorted([a["user_id"], b["user_id"]])
        assert event["conversation_id"] == cid
        assert len(event["preview"]) <= messages.PREVIEW_CHARS
        assert "body" not in event, "the event carries a preview, never the message"

        client.post(
            f"/api/messages/conversations/{cid}/read",
            json={"message_id": event["message_id"]},
            headers=b["headers"],
        )
        reads = [d for k, d in published if k == messages.EVENT_READ]
        assert reads and reads[-1][messages.RECIPIENTS_KEY] == [b["user_id"]]
    finally:
        remove(a, b)
