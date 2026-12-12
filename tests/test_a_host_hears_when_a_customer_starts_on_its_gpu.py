"""A host's owner hears when a customer's rental starts on its GPU, and when it ends.

Before 2026-12-12 nothing told a host: job notices went to the renter alone,
so an owner who also works on the machine could start GPU work on a card a
customer held, which counts as an SLA breach against the host. These tests run
the worker's real fenced status reports through /agent/v2/attempts/status on a
placed rental, and read the notices the host's owner got.
"""

from __future__ import annotations

import uuid

import pytest

import rental_notices
import scheduler
from db import UserStore, auth_connection
from tests.test_agent_v2 import _auth, _place_one, _pool, client

pytestmark = pytest.mark.skipif(_pool is None, reason="no PostgreSQL pool")


@pytest.fixture
def world(monkeypatch):
    """Accounts to own hosts and rent them, and the Telegram messages sent."""
    telegram: list[str] = []
    # Run the notice on the request's thread so the test can read it at once.
    monkeypatch.setattr(rental_notices, "_start", lambda target, *args: target(*args))
    monkeypatch.setattr(scheduler, "send_telegram", lambda text: telegram.append(text) or True)
    users: list[dict] = []
    placed = {"jobs": [], "hosts": []}

    def account(*, role: str = "submitter", notifications: bool = True) -> dict:
        tag = uuid.uuid4().hex[:10]
        user = {
            "email": f"rental-{tag}@xcelsior.ca",
            "user_id": f"user-rental-{tag}",
            "customer_id": f"cust-rental-{tag}",
            "name": "Rental Test",
            "role": role,
        }
        UserStore.create_user(user)
        if not notifications:
            with auth_connection() as conn:
                conn.execute(
                    "UPDATE users SET notifications_enabled = 0 WHERE user_id = %s",
                    (user["user_id"],),
                )
        users.append(user)
        return user

    def rental(host_owner: dict, renter: dict):
        job_id, host_id, refs = _place_one(
            placed, uuid.uuid4().hex[:8], owner=renter["customer_id"]
        )
        with _pool.connection() as conn:
            conn.execute(
                "UPDATE hosts SET owner_user_id = %s WHERE host_id = %s",
                (host_owner["user_id"], host_id),
            )
            conn.commit()
        auth = _auth(job_id, host_id, refs)
        assert client.post("/agent/v2/leases/claim", json=auth).status_code == 200
        base = {k: auth[k] for k in ("job_id", "attempt_id", "host_id", "fencing_token")}

        def report(status: str) -> dict:
            response = client.post("/agent/v2/attempts/status", json={**base, "status": status})
            assert response.status_code == 200, response.text
            return response.json()

        return host_id, refs["attempt_id"], report

    yield account, rental, telegram

    with _pool.connection() as conn:
        for job_id in placed["jobs"]:
            conn.execute("DELETE FROM outbox_events WHERE aggregate_id = %s", (job_id,))
            conn.execute("DELETE FROM agent_commands WHERE job_id = %s", (job_id,))
            conn.execute("DELETE FROM jobs WHERE job_id = %s", (job_id,))
        for host_id in placed["hosts"]:
            conn.execute("DELETE FROM hosts WHERE host_id = %s", (host_id,))
        conn.commit()
    with auth_connection() as conn:
        for user in users:
            conn.execute("DELETE FROM notifications WHERE user_id = %s", (user["user_id"],))
            conn.execute("DELETE FROM users WHERE user_id = %s", (user["user_id"],))


def _notices(user: dict) -> list[dict]:
    with auth_connection() as conn:
        rows = conn.execute(
            "SELECT type, title, body, action_url, entity_type, entity_id, data"
            " FROM notifications WHERE user_id = %s ORDER BY created_at",
            (user["user_id"],),
        ).fetchall()
    keys = ("type", "title", "body", "action_url", "entity_type", "entity_id", "data")
    return [dict(row) if isinstance(row, dict) else dict(zip(keys, row)) for row in rows]


def test_the_host_hears_when_a_rental_starts_and_again_when_it_ends(world):
    account, rental, telegram = world
    host_owner, renter = account(), account()
    host_id, attempt_id, report = rental(host_owner, renter)

    for status in ("lease_claimed", "starting"):
        report(status)
    assert _notices(host_owner) == []

    report("running")
    report("running")  # the worker repeats a report it is unsure arrived
    (started,) = _notices(host_owner)
    assert started["type"] == "host"
    assert started["title"].startswith("Rented now: GPU ")
    assert started["title"].endswith(f" on {host_id}")
    assert "a process of yours on a rented GPU counts as a breach" in started["body"]
    assert started["action_url"] == f"/dashboard/hosts/{host_id}"
    assert (started["entity_type"], started["entity_id"]) == ("host_rental", attempt_id)
    assert started["data"]["kind"] == "rental_started"

    report("succeeded")
    ended = _notices(host_owner)[1]
    assert ended["title"] == started["title"].replace("Rented now:", "Free again:")
    assert ended["data"]["kind"] == "rental_ended"
    assert len(_notices(host_owner)) == 2
    assert all(n["type"] != "host" for n in _notices(renter))
    assert telegram == []  # only the operator's own hosts message the operator


def test_the_operator_s_own_host_also_messages_the_operator_on_telegram(world):
    account, rental, telegram = world
    operator, renter = account(role="admin"), account()
    host_id, _, report = rental(operator, renter)
    report("running")
    report("succeeded")
    assert len(telegram) == 2
    assert telegram[0].startswith("<b>Rented now: GPU ")
    assert f" on {host_id}</b>" in telegram[0]
    assert telegram[1].startswith("<b>Free again: GPU ")


def test_an_owner_renting_their_own_gpu_is_not_told(world):
    account, rental, telegram = world
    owner = account(role="admin")
    _, _, report = rental(owner, owner)
    report("running")
    report("succeeded")
    assert [n for n in _notices(owner) if n["type"] == "host"] == []
    assert telegram == []


def test_an_owner_who_turned_notices_off_gets_none(world):
    account, rental, _ = world
    host_owner, renter = account(notifications=False), account()
    _, _, report = rental(host_owner, renter)
    report("running")
    assert _notices(host_owner) == []


def test_a_rental_that_never_ran_says_nothing_when_it_ends(world):
    account, rental, _ = world
    host_owner, renter = account(), account()
    _, _, report = rental(host_owner, renter)
    report("lease_claimed")
    report("failed")
    assert _notices(host_owner) == []


def test_a_notice_that_cannot_be_sent_never_fails_the_worker_s_report(world, monkeypatch):
    account, rental, _ = world
    host_owner, renter = account(), account()
    _, _, report = rental(host_owner, renter)

    def broken(*_args):
        raise RuntimeError("database went away")

    monkeypatch.setattr(rental_notices, "_rental_facts", broken)
    assert report("running")["changed"] is True
    assert _notices(host_owner) == []


def test_the_notice_names_each_gpu_the_way_a_host_knows_it():
    which = rental_notices.which_gpus
    assert which([(0, "NVIDIA GeForce RTX 3060")]) == "GPU 0 (RTX 3060)"
    assert which([(0, "RTX 3090"), (1, "RTX 3090")]) == "GPUs 0 and 1 (RTX 3090)"
    assert which([(0, "A"), (1, "B"), (2, "B")]) == "GPUs 0, 1 and 2 (A, B)"
    assert which([]) == "a GPU"
