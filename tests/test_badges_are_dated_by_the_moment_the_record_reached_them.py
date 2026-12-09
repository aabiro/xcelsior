"""A badge's ``earned_at`` is when the record shows it was reached, and it is kept.

Century is the moment served GPU time crossed 100 hours; Clean 30 the end of
the 30th hosted day without a drop; First Light the end of the first renter
job the host completed; Marathon the end of the first 24-hour job it did not
drop; Always On the end of the 30th whole day of a run at 99.5% uptime. A
badge once written is never taken back.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import time

import pytest

import badges
import track_record
from tests._track_record_world import DAY, World, midnight

pytestmark = pytest.mark.needs_db


@pytest.fixture
def world():
    w = World(time.time())
    yield w
    w.cleanup()


def _earned(world: World, user: dict) -> dict:
    rows = world.sql(
        "SELECT badge_key, EXTRACT(EPOCH FROM earned_at) AS at FROM user_badges WHERE user_id = %s",
        (user["user_id"],),
    )
    return {r["badge_key"]: float(r["at"]) for r in rows}


def test_hour_badges_are_dated_by_the_crossing_not_the_job_end():
    # Two GPUs from t=0 for 40 hours, then one GPU from t=50h: 80 GPU-hours by
    # hour 40, so 100 hours are reached 20 hours into the second span.
    spans = [("h", 0.0, 40 * 3600.0, 2.0), ("h", 50 * 3600.0, 100 * 3600.0, 1.0)]
    assert badges._served_crossing(spans, 100 * 3600.0) == pytest.approx(70 * 3600.0)
    assert badges._served_crossing(spans, 200 * 3600.0) is None


def test_awards_carry_the_moment_each_was_reached(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=45)
    renter = world.renter()
    first = world.job(host, renter, start=midnight(40, world.now) + 3600, seconds=1800)
    world.job(host, renter, start=midnight(30, world.now), seconds=25 * 3600)
    world.cursor_call(track_record.rollup, host_ids=[host], now=world.now)
    world.cursor_call(badges.award, me, now=world.now)
    earned = _earned(world, me)

    [first_end] = world.sql(
        "SELECT EXTRACT(EPOCH FROM ended_at) AS at FROM job_attempts WHERE job_id = %s", (first,)
    )
    assert earned["first_light"] == pytest.approx(float(first_end["at"]))
    assert earned["marathon"] == pytest.approx(midnight(30, world.now) + 25 * 3600)
    # Watched from 45 days ago with no drop: the 30th hosted day ends 15 days ago.
    assert earned["clean_30"] == pytest.approx(midnight(15, world.now))
    assert earned["always_on"] == pytest.approx(midnight(15, world.now))
    assert "century" not in earned and "one_year" not in earned


def test_a_dropped_or_hardware_failed_long_job_is_not_a_marathon(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=10)
    renter = world.renter()
    world.job(
        host, renter, start=midnight(8, world.now), seconds=25 * 3600, failure="container_missing"
    )
    world.job(
        host,
        renter,
        start=midnight(5, world.now),
        seconds=25 * 3600,
        failure="host_gpu_unavailable",
    )
    world.cursor_call(track_record.rollup, host_ids=[host], now=world.now)
    world.cursor_call(badges.award, me, now=world.now)
    assert "marathon" not in _earned(world, me)


def test_an_awarded_badge_survives_a_later_drop(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=40)
    world.cursor_call(track_record.rollup, host_ids=[host], now=world.now)
    world.cursor_call(badges.award, me, now=world.now)
    before = _earned(world, me)["clean_30"]

    world.job(
        host, world.renter(), start=midnight(1, world.now), seconds=600, failure="container_missing"
    )
    later = world.now + 60
    world.cursor_call(track_record.rollup, host_ids=[host], now=later)
    world.cursor_call(badges.award, me, now=later)
    assert _earned(world, me)["clean_30"] == before
    view = {b["key"]: b for b in world.cursor_call(badges.badges_view, me, now=later)}
    assert view["clean_30"]["status"] == "earned"
    assert view["clean_60"]["progress"] == {"current": 1, "target": 60, "unit": "days"}


def test_always_on_needs_thirty_whole_days_at_99_5_percent(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=35)
    # 0.6% down across one 30-day stretch breaks every window that holds it.
    for d in range(33, 3, -6):
        world.outage(host, midnight(d, world.now), midnight(d, world.now) + 0.036 * DAY * 5)
    world.cursor_call(track_record.rollup, host_ids=[host], now=world.now)
    world.cursor_call(badges.award, me, now=world.now)
    assert "always_on" not in _earned(world, me)
