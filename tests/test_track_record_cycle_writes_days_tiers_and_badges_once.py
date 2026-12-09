"""The hourly task writes the days, then the tier and badges, and a second run
with nothing new changes nothing."""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import time

import pytest

import track_record
from tests._track_record_world import World, midnight

pytestmark = pytest.mark.needs_db


@pytest.fixture
def world():
    w = World(time.time())
    yield w
    w.cleanup()


def test_one_cycle_brings_a_new_host_account_up_to_date(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=45)
    renters = [world.renter() for _ in range(4)]
    for d in range(40, 0, -1):
        world.job(host, renters[d % 4], start=midnight(d, world.now) + 3600, seconds=3600)

    first = track_record.run_cycle(now=world.now, host_ids=[host])
    assert first["accounts"] == 1 and first["days_written"] == 46
    assert first["tier_changes"] == 1 and first["badges_awarded"] >= 3
    tiers = world.sql(
        "SELECT tier, reason FROM provider_tier_history WHERE user_id = %s ORDER BY effective_at",
        (me["user_id"],),
    )
    assert [(t["tier"], t["reason"]) for t in tiers] == [
        ("operator", "admitted"),
        ("veteran", "promoted"),
    ]

    again = track_record.run_cycle(now=world.now + 60, host_ids=[host])
    assert (again["tier_changes"], again["badges_awarded"]) == (0, 0)
    assert again["days_written"] == 2  # yesterday and today
