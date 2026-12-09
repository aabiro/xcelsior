"""A conversation is visible to its two people and to nobody else.

Anyone else gets the same 404 as for a conversation that does not exist, so a
conversation id reveals nothing. That includes a platform admin: there is no
admin view of anyone's messages. Messages are a person's, so machine
credentials and API keys are refused outright.
"""

from __future__ import annotations

import time
import uuid

import pytest

from tests._messages_people import admin_headers, error_code, make_person, open_with, remove, say

from fastapi.testclient import TestClient  # noqa: E402

from api import app  # noqa: E402

pytestmark = pytest.mark.needs_db

client = TestClient(app)


@pytest.fixture
def trio():
    a, b, outsider = make_person(), make_person(), make_person()
    yield a, b, outsider
    remove(a, b, outsider)


def _paths(cid: str) -> list[tuple[str, str, dict | None]]:
    base = f"/api/messages/conversations/{cid}"
    return [
        ("GET", f"{base}/messages", None),
        ("POST", f"{base}/messages", {"body": "let me in"}),
        ("POST", f"{base}/read", {"message_id": 1}),
        ("PUT", f"{base}/archive", None),
        ("DELETE", f"{base}/archive", None),
    ]


def test_both_people_in_a_conversation_read_it(trio):
    a, b, _ = trio
    cid = open_with(client, a, b)
    say(client, a, cid, "is the 4090 free tonight?")
    for person, from_me in ((a, True), (b, False)):
        r = client.get(f"/api/messages/conversations/{cid}/messages", headers=person["headers"])
        assert r.status_code == 200, r.text
        page = r.json()
        assert [m["body"] for m in page["items"]] == ["is the 4090 free tonight?"]
        assert page["items"][0]["from_me"] is from_me
    assert page["conversation"]["peer"]["handle"] == a["handle"]


def test_anyone_else_gets_not_found_for_every_route(trio):
    a, b, outsider = trio
    cid = open_with(client, a, b)
    say(client, a, cid)
    for method, path, body in _paths(cid):
        r = client.request(method, path, json=body, headers=outsider["headers"])
        assert r.status_code == 404, (method, path, r.status_code, r.text)
        assert error_code(r) == "not_found"
    listed = client.get("/api/messages/conversations", headers=outsider["headers"]).json()
    assert cid not in [c["conversation_id"] for c in listed["items"]]


def test_a_platform_admin_cannot_read_someone_elses_conversation(trio):
    a, b, _ = trio
    cid = open_with(client, a, b)
    say(client, a, cid, "private")
    r = client.get(f"/api/messages/conversations/{cid}/messages", headers=admin_headers())
    assert r.status_code == 404, r.text
    assert "private" not in r.text


def test_an_unknown_or_malformed_conversation_id_is_not_found(trio):
    a, _, _ = trio
    for cid in (str(uuid.uuid4()), "not-a-uuid", "1"):
        r = client.get(f"/api/messages/conversations/{cid}/messages", headers=a["headers"])
        assert r.status_code == 404, (cid, r.text)


def test_every_route_needs_a_signed_in_person(trio):
    a, b, _ = trio
    cid = open_with(client, a, b)
    unauthenticated = [
        ("GET", "/api/messages/conversations", None),
        ("POST", "/api/messages/conversations", {"handle": b["handle"]}),
        ("GET", "/api/messages/unread-count", None),
        ("GET", "/api/messages/blocks", None),
        ("PUT", f"/api/messages/blocks/{b['handle']}", None),
        ("DELETE", f"/api/messages/blocks/{b['handle']}", None),
        *_paths(cid),
    ]
    for method, path, body in unauthenticated:
        r = client.request(method, path, json=body)
        assert r.status_code == 401, (method, path, r.status_code)


def test_an_api_key_cannot_read_or_send_messages(trio):
    from db import UserStore

    a, b, _ = trio
    cid = open_with(client, a, b)
    key = f"xcel-dm-{uuid.uuid4().hex}"
    UserStore.create_api_key({"key": key, "user_id": a["user_id"], "created_at": time.time()})
    headers = {"Authorization": f"Bearer {key}"}
    r = client.get(f"/api/messages/conversations/{cid}/messages", headers=headers)
    assert r.status_code in (401, 403), r.text
    r = client.post(
        f"/api/messages/conversations/{cid}/messages", json={"body": "hi"}, headers=headers
    )
    assert r.status_code in (401, 403), r.text
