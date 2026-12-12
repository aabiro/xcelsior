"""A renter gets a notice when their instance starts running, completes or fails.

Every API worker hears each job event and hands it to `_deliver_notifications`,
which looked the renter up by the job's ``owner_email``. No job has carried that
key since accounts were keyed by user id (a job's owner is its customer id), so
no renter ever got one of these notices. Now the renter is read from the job's
owner, only the changes a renter acts on make a notice, and the outbox event's
cursor keeps a second worker from making the same notice again.
"""

from __future__ import annotations

import uuid

import pytest

from db import UserStore, auth_connection
from routes import _deps
from tests.test_agent_v2 import _place_one, _pool

pytestmark = pytest.mark.skipif(_pool is None, reason="no PostgreSQL pool")


@pytest.fixture
def renter_job():
    tag = uuid.uuid4().hex[:10]
    renter = {
        "email": f"renter-{tag}@xcelsior.ca",
        "user_id": f"user-renter-{tag}",
        "customer_id": f"cust-renter-{tag}",
        "name": "Renter Test",
    }
    UserStore.create_user(renter)
    placed = {"jobs": [], "hosts": []}
    job_id, host_id, _ = _place_one(placed, tag[:8], owner=renter["customer_id"])
    yield renter, job_id, host_id
    with _pool.connection() as conn:
        for jid in placed["jobs"]:
            conn.execute("DELETE FROM outbox_events WHERE aggregate_id = %s", (jid,))
            conn.execute("DELETE FROM agent_commands WHERE job_id = %s", (jid,))
            conn.execute("DELETE FROM jobs WHERE job_id = %s", (jid,))
        for hid in placed["hosts"]:
            conn.execute("DELETE FROM hosts WHERE host_id = %s", (hid,))
        conn.commit()
    with auth_connection() as conn:
        conn.execute("DELETE FROM notifications WHERE user_id = %s", (renter["user_id"],))
        conn.execute("DELETE FROM users WHERE user_id = %s", (renter["user_id"],))


def _titles(user: dict) -> list[str]:
    with auth_connection() as conn:
        rows = conn.execute(
            "SELECT title FROM notifications WHERE user_id = %s ORDER BY created_at",
            (user["user_id"],),
        ).fetchall()
    return [row["title"] if isinstance(row, dict) else row[0] for row in rows]


def test_the_renter_hears_once_however_many_api_workers_hear_the_event(renter_job):
    renter, job_id, host_id = renter_job
    event = {"job_id": job_id, "status": "running", "host_id": host_id}
    for _worker in range(3):
        _deps._deliver_notifications("job_status", event, "1765500000000:ev-run-1")
    assert _titles(renter) == ["Instance running"]


def test_completion_and_failure_reach_the_renter(renter_job):
    renter, job_id, host_id = renter_job
    _deps._deliver_notifications(
        "job_status", {"job_id": job_id, "status": "completed", "host_id": host_id}, "c:done"
    )
    _deps._deliver_notifications(
        "job_status", {"job_id": job_id, "status": "failed", "host_id": host_id}, "c:failed"
    )
    assert _titles(renter) == ["Instance completed", "Instance failed"]


def test_the_steps_on_the_way_to_running_make_no_notice(renter_job):
    renter, job_id, host_id = renter_job
    for status in ("assigned", "leased", "starting", "queued"):
        _deps._deliver_notifications(
            "job_status", {"job_id": job_id, "status": status, "host_id": host_id}, f"c:{status}"
        )
    _deps._deliver_notifications("job_submitted", {"job_id": job_id, "name": job_id}, "c:sub")
    assert _titles(renter) == []


def test_a_renter_who_turned_notices_off_gets_none(renter_job):
    renter, job_id, host_id = renter_job
    with auth_connection() as conn:
        conn.execute(
            "UPDATE users SET notifications_enabled = 0 WHERE user_id = %s", (renter["user_id"],)
        )
    _deps._deliver_notifications(
        "job_status", {"job_id": job_id, "status": "running", "host_id": host_id}, "c:off"
    )
    assert _titles(renter) == []
