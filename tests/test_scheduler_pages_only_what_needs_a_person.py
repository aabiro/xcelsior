"""The scheduler's Telegram messages are incidents a person must act on, and each one is paired.

Before: every completed job sent JOB COMPLETE, every failed job (a renter's own
crash included) sent JOB FAILED, and every host that missed two minutes of
heartbeats sent HOST DOWN, with nothing when it came back. These tests drive
the real check_hosts across simulated minutes with a stored host row, and the
real alert functions, recording what would be sent.
"""

from __future__ import annotations

import time as real_time

import pytest

import scheduler


class Clock:
    def __init__(self, start: float):
        self.now = start

    def time(self) -> float:
        return self.now

    def __getattr__(self, name):
        return getattr(real_time, name)


@pytest.fixture
def world(monkeypatch):
    clock = Clock(1_800_000_000.0)
    sent: list[tuple[str, str]] = []
    requeued: list[str] = []
    store = {
        "host_id": "rig-1",
        "ip": "192.0.2.10",
        "status": "active",
        "last_seen": clock.now,
        "last_agent_heartbeat": clock.now,
    }

    class _Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(scheduler, "time", clock)
    monkeypatch.setattr(scheduler, "load_hosts", lambda active_only=False: [dict(store)])
    monkeypatch.setattr(scheduler, "_atomic_mutation", lambda: _Conn())
    monkeypatch.setattr(scheduler, "_get_host_by_id_conn", lambda conn, hid: dict(store))
    monkeypatch.setattr(
        scheduler, "_upsert_host_row", lambda conn, row: store.clear() or store.update(row)
    )
    monkeypatch.setattr(
        scheduler, "_requeue_dead_host_jobs", lambda host_id, ip: requeued.append(host_id)
    )
    monkeypatch.setattr(scheduler, "_record_sla_liveness", lambda **k: None)
    monkeypatch.setattr(scheduler, "_host_first_miss", {})
    monkeypatch.setattr(scheduler, "_job_failure_alerted", {})
    monkeypatch.setattr(
        scheduler,
        "alert",
        lambda subject, body=None: sent.append((subject, body or "")) or ["telegram"],
    )
    recorded: list[tuple[str, dict]] = []

    class Ledger:
        """What the scheduler asks the alert ledger to keep (control_plane.ops_alerts)."""

        def record_scheduler_alert(self, conn, **fields):
            recorded.append(("record", fields))

        def end_scheduler_alert(self, conn, **fields):
            recorded.append(("end", fields))

    monkeypatch.setattr(scheduler, "_record_alert_in_ledger", lambda record: record(None, Ledger()))

    class World:
        def __init__(self):
            self.clock, self.sent, self.requeued, self.host = clock, sent, requeued, store
            self.ledger = recorded

        def minutes(self, count: int, *, reporting: bool):
            """Run the 30-second health loop for `count` minutes."""
            for _ in range(count * 2):
                clock.now += 30
                if reporting:
                    store["last_agent_heartbeat"] = clock.now
                scheduler.check_hosts()

    return World()


def test_a_short_outage_requeues_jobs_and_pages_nobody(world):
    world.minutes(10, reporting=False)
    assert world.host["status"] == "dead"
    assert world.requeued == ["rig-1"], "jobs still move after the two-minute grace"
    world.minutes(5, reporting=True)
    assert world.host["status"] == "active"
    assert world.sent == []


def test_a_long_outage_pages_once_and_its_recovery_pages_once(world):
    world.minutes(14, reporting=False)
    assert world.sent == []
    world.minutes(2, reporting=False)
    (down,) = world.sent
    assert down[0] == "HOST DOWN: rig-1"
    assert "has not reported for 15 min" in down[1] and "requeued" in down[1]
    world.minutes(60, reporting=False)
    assert len(world.sent) == 1, "no reminders while it stays down"
    world.minutes(1, reporting=True)
    assert len(world.sent) == 2
    assert world.sent[1][0] == "HOST RECOVERED: rig-1"
    # Last seen ~1 min into the silence (a heartbeat counts for 90 s).
    assert "reporting again after 75 min" in world.sent[1][1]
    world.minutes(30, reporting=True)
    assert len(world.sent) == 2


def test_the_page_survives_a_scheduler_restart_because_it_is_stored_on_the_host(world, monkeypatch):
    world.minutes(20, reporting=False)
    assert len(world.sent) == 1
    monkeypatch.setattr(scheduler, "_host_first_miss", {})  # a restart forgets this
    world.minutes(10, reporting=False)
    assert len(world.sent) == 1
    world.minutes(1, reporting=True)
    assert world.sent[-1][0] == "HOST RECOVERED: rig-1"


def test_a_host_that_was_already_long_dead_is_not_news(world):
    world.host.update(
        status="dead",
        last_seen=world.clock.now - 3 * 86400,
        last_agent_heartbeat=world.clock.now - 3 * 86400,
    )
    world.minutes(30, reporting=False)
    assert world.sent == []
    world.minutes(1, reporting=True)
    assert world.sent == [], "no recovery for an outage that was never paged"


def test_a_failure_on_the_hosts_side_pages_once_per_host_and_cause(world):
    scheduler.alert_job_failed("j1", "train", "rig-1", failure_code="host_disk_full")
    scheduler.alert_job_failed("j2", "train", "rig-1", failure_code="host_disk_full")
    assert [s for s, _ in world.sent] == ["JOB FAILED: train"]
    assert "host_disk_full" in world.sent[0][1]
    scheduler.alert_job_failed("j3", "infer", "rig-1", failure_code="host_gpu_unavailable")
    scheduler.alert_job_failed("j4", "infer", "rig-2", failure_code="host_disk_full")
    assert len(world.sent) == 3
    world.clock.now += 6 * 3600 + 1
    scheduler.alert_job_failed("j5", "train", "rig-1", failure_code="host_disk_full")
    assert len(world.sent) == 4


def test_job_status_pages_host_faults_only_and_never_completions():
    import inspect

    assert not hasattr(scheduler, "alert_job_completed"), "a completed job is not an incident"
    body = inspect.getsource(scheduler.update_job_status)
    assert "if alert_failed and host_fault_code:" in body
    assert "alert_job_failed(*alert_failed, failure_code=host_fault_code)" in body
    # The fault is decided by the same classification that guards host reputation.
    assert body.index("is_host_fault = classify_failure") < body.index("host_fault_code = str(")


def test_every_message_is_kept_in_the_alert_ledger_as_one_episode(world):
    """Each page is one triageable row: an outage opens it and its recovery ends it."""
    world.minutes(16, reporting=False)
    world.minutes(1, reporting=True)
    scheduler.alert_job_failed("j1", "train", "rig-1", failure_code="host_disk_full")
    scheduler.alert_job_failed("j2", "train", "rig-1", failure_code="host_disk_full")
    opened, ended, failed = world.ledger
    assert opened[0] == "record" and opened[1]["kind"] == "host_down"
    assert opened[1]["subject"] == "rig-1" and "has not reported" in opened[1]["summary"]
    # The outage started when the host went quiet, not when it was paged.
    assert opened[1]["started_at"].timestamp() < world.clock.now - 15 * 60
    assert ended == (
        "end",
        {"kind": "host_down", "subject": "rig-1", "ended_at": ended[1]["ended_at"]},
    )
    assert world.clock.now - 60 < ended[1]["ended_at"].timestamp() <= world.clock.now
    assert failed[1]["kind"] == "job_failed" and failed[1]["subject"] == "rig-1:host_disk_full"
    assert failed[1]["started_at"] == failed[1]["ended_at"], "a failure is its own whole episode"


def test_a_ledger_that_cannot_be_written_never_stops_the_page(monkeypatch):
    sent = []
    monkeypatch.setattr(scheduler, "alert", lambda subject, body=None: sent.append(subject))
    monkeypatch.setattr(scheduler, "_job_failure_alerted", {})

    def broken(*args, **kwargs):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr("control_plane.db.control_plane_transaction", broken)
    scheduler.alert_host_dead("rig-9", "192.0.2.9", 1200)
    scheduler.alert_job_failed("j9", "train", "rig-9", failure_code="host_disk_full")
    assert sent == ["HOST DOWN: rig-9", "JOB FAILED: train"]
