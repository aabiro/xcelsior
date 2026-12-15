"""The rollout watchdog rules on a host by what the host last reported.

A rollback restores a host's previous agent. Sent to a host that never took the
upgrade, it has nothing to undo, so the watchdog sends one only to a host that
has been silent since the upgrade command, and never records a rollback it
only asked for.
"""

from __future__ import annotations

import inspect

import bg_worker
from bg_worker import ROLLOUT_GRACE_SEC, ROLLOUT_SETTLE_SEC, rollout_verdict

TARGET = "a" * 64
PREVIOUS = "b" * 64
ENQUEUED = 1_000_000.0


def _verdict(**changes) -> str:
    row = {
        "target_sha": TARGET,
        "current_sha": PREVIOUS,
        "age_sec": ROLLOUT_GRACE_SEC + 1,
        "enqueued_at": ENQUEUED,
        "last_heartbeat": None,
    }
    row.update(changes)
    return rollout_verdict(**row)


def test_a_host_that_reports_the_release_is_complete_once_it_has_settled():
    assert _verdict(current_sha=TARGET, age_sec=ROLLOUT_SETTLE_SEC - 1) == "wait"
    assert _verdict(current_sha=TARGET, age_sec=ROLLOUT_SETTLE_SEC) == "completed"
    assert _verdict(current_sha=TARGET) == "completed"


def test_a_host_inside_the_grace_period_is_left_alone():
    assert _verdict(age_sec=ROLLOUT_GRACE_SEC - 1) == "wait"
    assert _verdict(age_sec=ROLLOUT_GRACE_SEC - 1, last_heartbeat=ENQUEUED + 30) == "wait"


def test_a_host_that_reports_another_release_has_nothing_to_undo():
    assert _verdict(last_heartbeat=ENQUEUED + 120) == "not_applied"
    assert _verdict(last_heartbeat=str(ENQUEUED + 120)) == "not_applied"


def test_only_a_host_silent_since_the_command_is_asked_to_roll_back():
    assert _verdict(last_heartbeat=ENQUEUED - 60) == "rollback_requested"
    assert _verdict(last_heartbeat=None) == "rollback_requested"
    assert _verdict(last_heartbeat="") == "rollback_requested"
    assert _verdict(current_sha=None) == "rollback_requested"


def test_the_watchdog_never_records_a_rollback_it_only_asked_for():
    source = inspect.getsource(bg_worker.main)
    assert "rollout_verdict(" in source
    assert "rolled_back" not in source
    assert '"target_sha": target_sha' in source, "the rollback names the release to undo"
