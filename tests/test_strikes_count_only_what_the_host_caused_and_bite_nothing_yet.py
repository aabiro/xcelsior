"""A strike is an incident the host caused that hurt a customer; nothing acts on it yet.

Step 2 of the host reliability rules (owner approved 2026-12-09): strikes are
counted per host over 30 days, softened as the proposal says, and only
counted. ``hosts/strikes.py`` holds the rules; these tests state them.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import pathlib
import re

import pytest

import strikes
from strikes import DAY, Incident, count

NOW = 1_800_000_000.0
LONG_AGO = NOW - 400 * DAY  # admitted long before: no learning period


def _drop(host: str, job: str, days_ago: float, reason: str = "host_disk_full: disk full"):
    return Incident(host, job, NOW - days_ago * DAY, reason)


def _unreachable(host: str, job: str, days_ago: float):
    return Incident(host, job, NOW - days_ago * DAY, strikes.NETWORK_CODE, network=True)


def _of(incidents, admitted=None, host="h1"):
    return count(incidents, admitted or {"h1": LONG_AGO, "h2": LONG_AGO}, now=NOW)[host]


def test_a_host_fault_is_a_strike_that_expires_thirty_days_after_it():
    h = _of([_drop("h1", "j1", 3), _drop("h1", "j2", 31)])
    [strike] = h.strikes
    assert strike.job_ids == ("j1",)
    assert strike.expires_at == strike.at + 30 * DAY
    assert h.counted == 1 and h.step == "warning"


@pytest.mark.parametrize(
    ("reason", "why"),
    [
        ("host_gpu_unavailable: no GPU", "host_hardware"),
        ("host_nfs_mount_failed: required NFS mount failed", "platform"),
        ("host_volume_mount_failed: required volume mount failed: vol-1", "platform"),
    ],
)
def test_hardware_and_the_platform_s_own_storage_are_never_strikes(reason, why):
    h = _of([_drop("h1", "j1", 2, reason)])
    assert h.strikes == ()
    assert [e.why for e in h.excused] == [why]


def test_the_host_s_own_nfs_client_failing_is_a_strike():
    h = _of([_drop("h1", "j1", 2, "host_nfs_client_failed: mount.nfs: Permission denied")])
    assert h.counted == 1


def test_several_jobs_lost_in_one_outage_are_one_strike():
    h = _of([_drop("h1", "j1", 5), _drop("h1", "j2", 5 - 0.5 / 24), _drop("h1", "j3", 4)])
    assert [s.job_ids for s in h.strikes] == [("j1", "j2"), ("j3",)]
    assert h.counted == 2 and h.step == "progress_paused"


def test_the_same_job_recorded_twice_is_one_incident():
    h = _of([_drop("h1", "j1", 5), _drop("h1", "j1", 5 - 2 / 24)])
    assert h.counted == 1 and h.strikes[0].job_ids == ("j1",)


def test_losing_a_customer_s_data_counts_two():
    workspace = _drop("h1", "j1", 2, "host_workspace_failed: workspace lost")
    encrypted = _drop(
        "h1", "j2", 9, "host_volume_mount_failed: required encrypted volume attach failed: vol-1"
    )
    h = _of([workspace, encrypted])
    assert [s.weight for s in h.strikes] == [2, 2]
    assert h.counted == 4 and h.step == "gpus_reverify"


def test_in_the_first_thirty_days_a_strike_is_a_warning_only():
    admitted = {"h1": NOW - 10 * DAY}
    h = _of([_drop("h1", "j1", 2)], admitted)
    assert h.strikes[0].warning_only
    assert h.counted == 0 and h.warnings == 1 and h.step == "none"


def test_the_first_network_failure_in_thirty_days_is_excused_and_the_second_counts():
    h = _of([_unreachable("h1", "j1", 20), _unreachable("h1", "j2", 5)])
    assert [e.why for e in h.excused] == ["first_network_failure_in_30_days"]
    [strike] = h.strikes
    assert strike.network and strike.job_ids == ("j2",)
    assert h.counted == 1


def test_a_network_failure_thirty_days_after_the_last_is_a_first_again():
    h = _of([_unreachable("h1", "j1", 50), _unreachable("h1", "j2", 5)])
    assert h.strikes == ()
    assert [e.why for e in h.excused] == ["first_network_failure_in_30_days"]


def test_when_another_host_could_not_reach_storage_too_the_server_was_ours():
    both = [
        _unreachable("h1", "j1", 20),
        _unreachable("h1", "j2", 5),
        _unreachable("h2", "j3", 5 - 5 / 1440),  # five minutes later, another host
    ]
    result = count(both, {"h1": LONG_AGO, "h2": LONG_AGO}, now=NOW)
    assert result["h1"].strikes == ()
    assert {e.why for e in result["h1"].excused} == {
        "first_network_failure_in_30_days",
        "our_storage_server",
    }
    assert [e.why for e in result["h2"].excused] == ["our_storage_server"]


def test_nothing_acts_on_a_strike_yet():
    """Counting only: no tier, placement, payout, notification or page reads it."""
    root = pathlib.Path(__file__).resolve().parents[1]
    importing = re.compile(r"^\s*(import strikes\b|from strikes import)", re.MULTILINE)
    readers = []
    for top in ("api", "auth", "billing", "control_plane", "core", "hosts", "privacy", "workers"):
        for folder, dirs, files in os.walk(root / top):
            dirs[:] = [d for d in dirs if d not in {"node_modules", ".next", "__pycache__"}]
            for name in files:
                path = pathlib.Path(folder) / name
                if name.endswith(".py") and importing.search(
                    path.read_text(encoding="utf-8", errors="ignore")
                ):
                    readers.append(path.relative_to(root).as_posix())
    assert readers == ["api/scripts/host_strikes.py"]


@pytest.mark.needs_db
def test_the_reader_finds_drops_in_the_log_and_unreachable_storage_on_attempts():
    import time

    from tests._track_record_world import World, pool

    world = World(time.time())
    try:
        me = world.person()
        young = world.host(me, admitted_days_ago=10)
        old = world.host(me, admitted_days_ago=200)
        renter = world.renter()
        world.job(old, renter, start=world.now - 3 * DAY, seconds=900, failure="container_missing")
        world.job(young, renter, start=world.now - 2 * DAY, seconds=900, failure="host_disk_full")
        for days in (20, 4):
            job = world.job(old, renter, start=world.now - days * DAY, seconds=900, status="failed")
            world.sql(
                "UPDATE job_attempts SET failure_code = %s WHERE job_id = %s",
                (strikes.NETWORK_CODE, job),
            )
        with pool().connection() as conn:
            result = strikes.read(conn, now=world.now)
        assert result[old].counted == 2, "the drop, and the second network failure in 30 days"
        assert [e.why for e in result[old].excused] == ["first_network_failure_in_30_days"]
        assert (result[young].counted, result[young].warnings) == (0, 1)
    finally:
        world.cleanup()
