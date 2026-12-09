"""Only a drop demotes (plan 6.3, D6): never a pause, downtime or a hardware fault.

Every fault class of plan §5.2 is enumerated: only ``host_dropped`` counts
toward demotion. A drop is a host-fault failure in ``job_failure_log``; the GPU
missing when a job starts is hardware and is not one.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import time

import pytest

import ladder
import track_record
from failure_fault import HOST_FAULT_CODES
from tests._track_record_world import DAY, World, history_of, jobs_of, midnight

pytestmark = pytest.mark.needs_db


def test_only_a_dropped_job_is_a_demoting_fault_class():
    assert set(ladder.FAULT_CLASSES) == {
        "customer",
        "renter_cancelled",
        "spot_interrupted",
        "host_dropped",
        "host_hardware",
        "host_environment",
        "network",
        "platform",
        "unknown",
    }
    assert ladder.DEMOTING_FAULT_CLASSES == {"host_dropped"}


@pytest.mark.parametrize("code", sorted(HOST_FAULT_CODES))
def test_every_host_fault_code_is_a_drop_except_a_missing_gpu_and_a_storage_mount(code):
    expected = {
        "host_gpu_unavailable": "host_hardware",
        "host_nfs_mount_failed": "platform",
        # Agent 2.5.3: the host's own NFS client; counted, not demoted until
        # strikes are built (tests/test_a_failed_mount_counts_only_when_the_host_caused_it.py).
        "host_nfs_client_failed": "host_environment",
    }.get(code, "host_dropped")
    assert ladder.fault_class(f"{code}: something went wrong") == expected


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        # Mounting the platform's NFS server, under its export allow-list.
        ("host_nfs_mount_failed: required NFS mount failed", "platform"),
        ("host_volume_mount_failed: required volume mount failed: vol-1, vol-2", "platform"),
        # An older agent sent container_failed with the same fixed message.
        ("container_failed: required NFS mount failed", "platform"),
        ("container_failed: required volume mount failed: vol-1", "platform"),
        # The host's own encrypted volume and model cache are on the host.
        (
            "host_volume_mount_failed: required encrypted volume attach failed: vol-1",
            "host_dropped",
        ),
        (
            "host_volume_mount_failed: the model cache could not be made on this host",
            "host_dropped",
        ),
    ],
)
def test_a_failed_mount_of_the_platform_s_storage_is_not_a_drop(reason, expected):
    assert ladder.fault_class(reason) == expected
    assert (expected in ladder.DEMOTING_FAULT_CLASSES) is (expected == "host_dropped")


def test_the_worker_s_gpu_message_without_a_code_is_hardware():
    assert ladder.fault_class("host_fault: exclusive_gpu acquire failed: busy") == "host_hardware"


@pytest.mark.parametrize("tier", ["veteran", "elite", "zenith"])
@pytest.mark.parametrize(
    "state",
    ["paused_all_month", "down_half_the_month", "hardware_faults", "customer_failures"],
)
def test_no_state_but_a_drop_takes_a_tier_away(tier, state):
    now = time.time()
    if state == "down_half_the_month":
        h = history_of("u", now, hosted_days=400, down={d: DAY // 2 for d in range(30)})
    elif state == "hardware_faults":
        h = history_of("u", now, hosted_days=400, jobs=jobs_of(now, 2, 3, outcome="hardware"))
    elif state == "customer_failures":
        h = history_of("u", now, hosted_days=400, jobs=jobs_of(now, 2, 3, outcome="completed"))
    else:  # nothing hosted, nothing served: the owner paused every GPU
        h = history_of("u", now, hosted_days=0)
    assert ladder.decide(tier, ladder.facts(h)) is None


@pytest.fixture
def world():
    w = World(time.time())
    yield w
    w.cleanup()


def test_an_elite_host_keeps_its_tier_through_hardware_failures_and_an_outage(world):
    """End to end: the records a hardware failure and an outage leave behind."""
    me = world.person()
    host = world.host(me, admitted_days_ago=120)
    world.tier(me, "operator", world.now - 120 * DAY, reason="admitted")
    world.tier(me, "elite", world.now - 20 * DAY)
    renter = world.renter()
    for d in (10, 6, 2):
        world.job(
            host,
            renter,
            start=midnight(d, world.now) + 600,
            seconds=900,
            failure="host_gpu_unavailable",
        )
    world.outage(host, midnight(4, world.now), midnight(4, world.now) + 12 * 3600)
    world.cursor_call(track_record.rollup, host_ids=[host], now=world.now)
    assert world.cursor_call(ladder.evaluate, me, now=world.now) is None
    assert world.cursor_call(ladder.current, me["user_id"]) == ("elite", 1000)
    rows = world.sql(
        "SELECT SUM(jobs_ended) AS ended, SUM(jobs_host_fault) AS drops FROM host_daily_facts "
        "WHERE host_id = %s",
        (host,),
    )
    assert (rows[0]["ended"], rows[0]["drops"]) == (3, 0)
