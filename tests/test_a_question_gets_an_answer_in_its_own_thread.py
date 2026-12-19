"""Support tickets: a person asks, Xcelsior answers in the same thread, and each
side is told.

* a ticket is its owner's: another account gets "not found" for it;
* a staff reply marks it answered and tells the person; their reply reopens it;
* a closed ticket takes no reply; a person may open a few tickets a day;
* "Report a problem" on a machine attaches what its panel showed;
* only an admin reads the queue.
"""

from __future__ import annotations

import os
import uuid

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from fastapi.testclient import TestClient  # noqa: E402

from api import app  # noqa: E402
from tests._db_helpers import db_now, insert_host_row  # noqa: E402

pytestmark = pytest.mark.needs_db

client = TestClient(app)


def _admin() -> dict:
    token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
    return {"Authorization": f"Bearer {token}"}


def _person() -> tuple[dict, dict]:
    from db import UserStore

    email = f"ticket-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    r = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Ticket Person"},
    )
    token = r.json().get("access_token")
    assert token, r.text[:200]
    user = UserStore.get_user(email)
    assert user
    return {"Authorization": f"Bearer {token}"}, user


def _open(headers: dict, **over) -> dict:
    body = {
        "category": "hosting",
        "subject": "My GPU won't connect",
        "body": "The installer stopped at Docker.\nAuthorization: Bearer abcdef0123456789",
        **over,
    }
    r = client.post("/api/support/tickets", headers=headers, json=body)
    assert r.status_code == 200, r.text
    return r.json()["ticket"]


def test_a_person_asks_and_staff_answer_in_the_same_thread(monkeypatch):
    import support_tickets as st

    told: list[str] = []
    monkeypatch.setattr(st, "notify_owner_of_reply", lambda ticket, **_: told.append("owner"))
    monkeypatch.setattr(st, "notify_staff", lambda ticket, what: told.append(f"staff:{what}"))
    headers, _ = _person()
    ticket = _open(headers)
    assert ticket["status"] == "open" and ticket["number"] > 0
    assert told == ["staff:new"]

    thread = client.get(f"/api/support/tickets/{ticket['ticket_id']}", headers=headers).json()
    assert [m["author"] for m in thread["messages"]] == ["user"]
    assert "abcdef0123456789" not in thread["messages"][0]["body"], "a pasted token was kept"
    assert "\n" in thread["messages"][0]["body"], "the person's line breaks were lost"

    queue = client.get("/api/admin/support/tickets?status=open", headers=_admin()).json()
    assert ticket["ticket_id"] in {t["ticket_id"] for t in queue["tickets"]}
    r = client.post(
        f"/api/admin/support/tickets/{ticket['ticket_id']}/messages",
        headers=_admin(),
        json={"body": "Add your user to the docker group, then run the installer again."},
    )
    assert r.status_code == 200, r.text
    assert r.json()["ticket"]["status"] == "answered" and told[-1] == "owner"

    r = client.post(
        f"/api/support/tickets/{ticket['ticket_id']}/messages",
        headers=headers,
        json={"body": "That worked, thanks."},
    )
    assert r.json()["ticket"]["status"] == "open" and told[-1] == "staff:reply"

    closed = client.post(f"/api/support/tickets/{ticket['ticket_id']}/close", headers=headers)
    assert closed.json()["ticket"]["status"] == "closed"
    again = client.post(
        f"/api/support/tickets/{ticket['ticket_id']}/messages",
        headers=headers,
        json={"body": "one more thing"},
    )
    assert again.status_code == 409
    mine = client.get("/api/support/tickets", headers=headers).json()["tickets"]
    assert [t["ticket_id"] for t in mine] == [ticket["ticket_id"]]


def test_a_ticket_is_its_owners_alone(monkeypatch):
    import support_tickets as st

    monkeypatch.setattr(st, "notify_staff", lambda ticket, what: None)
    headers, _ = _person()
    ticket = _open(headers)
    stranger, _ = _person()
    assert (
        client.get(f"/api/support/tickets/{ticket['ticket_id']}", headers=stranger).status_code
        == 404
    )
    assert (
        client.post(
            f"/api/support/tickets/{ticket['ticket_id']}/messages",
            headers=stranger,
            json={"body": "hi"},
        ).status_code
        == 404
    )
    assert client.get("/api/admin/support/tickets", headers=stranger).status_code == 403


def test_a_person_opens_a_few_tickets_a_day(monkeypatch):
    import support_tickets as st

    monkeypatch.setattr(st, "notify_staff", lambda ticket, what: None)
    headers, _ = _person()
    for _ in range(st.NEW_PER_DAY):
        _open(headers)
    r = client.post(
        "/api/support/tickets",
        headers=headers,
        json={"category": "other", "subject": "again", "body": "again"},
    )
    assert r.status_code == 429


def test_an_unknown_category_is_refused_in_words(monkeypatch):
    import support_tickets as st

    monkeypatch.setattr(st, "notify_staff", lambda ticket, what: None)
    headers, _ = _person()
    r = client.post(
        "/api/support/tickets",
        headers=headers,
        json={"category": "nonsense", "subject": "x", "body": "x"},
    )
    assert r.status_code == 422


def test_reporting_a_problem_on_a_machine_attaches_what_its_panel_showed(monkeypatch):
    import support_tickets as st
    from control_plane.db import control_plane_transaction

    monkeypatch.setattr(st, "notify_staff", lambda ticket, what: None)
    headers, user = _person()
    host_id = f"tkt-{uuid.uuid4().hex[:10]}"
    with control_plane_transaction() as conn:
        insert_host_row(
            conn,
            host_id,
            owner_user_id=str(user["user_id"]),
            payload={"hostname": "ticket-rig", "gpu_model": "RTX 3060"},
            last_observed_at=db_now(),
        )
    try:
        ticket = _open(headers, host_id=host_id, issue_code="network_quality")
        assert ticket["host_id"] == host_id and ticket["issue_code"] == "network_quality"
        staff_view = client.get(
            f"/api/admin/support/tickets/{ticket['ticket_id']}", headers=_admin()
        ).json()
        context = staff_view["ticket"]["context"]
        assert context["host"]["host_id"] == host_id and context["host"]["online"] is True
        mine = client.get(f"/api/support/tickets/{ticket['ticket_id']}", headers=headers).json()
        assert "context" not in mine["ticket"], "staff notes went to the person"
        events = client.get(f"/api/host-panel/hosts/{host_id}/events", headers=headers).json()
        assert any(e["kind"] == "support.ticket" for e in events["events"])

        stranger, _ = _person()
        r = client.post(
            "/api/support/tickets",
            headers=stranger,
            json={"category": "hosting", "subject": "x", "body": "x", "host_id": host_id},
        )
        assert r.status_code == 403, "a ticket attached someone else's machine"
    finally:
        with control_plane_transaction() as conn:
            conn.execute("DELETE FROM host_events WHERE host_id = %s", (host_id,))
            conn.execute("DELETE FROM hosts WHERE host_id = %s", (host_id,))


def test_a_refusal_is_written_in_the_readers_language(monkeypatch):
    import support_tickets as st

    assert set(st.REFUSALS["en"]) == set(st.REFUSALS["fr"])
    monkeypatch.setattr(st, "notify_staff", lambda ticket, what: None)
    headers, _ = _person()
    ticket = _open(headers)
    client.post(f"/api/support/tickets/{ticket['ticket_id']}/close", headers=headers)
    french = client.post(
        f"/api/support/tickets/{ticket['ticket_id']}/messages",
        headers=headers,
        cookies={"xcelsior-locale": "fr"},
        json={"body": "encore une chose"},
    )
    assert french.status_code == 409
    assert french.json()["error"]["message"] == st.REFUSALS["fr"]["closed"]
    english = client.post(
        f"/api/support/tickets/{ticket['ticket_id']}/messages",
        headers=headers,
        cookies={"xcelsior-locale": "en"},
        json={"body": "one more thing"},
    )
    assert english.json()["error"]["message"] == st.REFUSALS["en"]["closed"]
