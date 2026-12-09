"""``host_daily_facts`` holds one row per host per UTC day, written by the rollup.

The first run for a host writes its whole history, from the first day the
health check watched it. Later runs rewrite yesterday and today, and any
earlier day a record written since the last run touches. Running it twice
writes the same rows.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import datetime as dt
import time

import pytest

import track_record
from tests._track_record_world import DAY, UTC, World, midnight

pytestmark = pytest.mark.needs_db

FIELDS = (
    "day",
    "owner_user_id",
    "observed_seconds",
    "down_seconds",
    "served_seconds",
    "jobs_ended",
    "jobs_completed",
    "jobs_host_fault",
)


@pytest.fixture
def world():
    w = World(time.time())
    yield w
    w.cleanup()


def _rows(world: World, host: str) -> dict:
    rows = world.sql(
        f"SELECT {', '.join(FIELDS)}, EXTRACT(EPOCH FROM computed_at) AS at "
        "FROM host_daily_facts WHERE host_id = %s ORDER BY day",
        (host,),
    )
    return {r["day"]: r for r in rows}


def _rollup(world: World, host: str, now: float) -> dict:
    return world.cursor_call(track_record.rollup, host_ids=[host], now=now)


def test_the_first_run_backfills_every_day_since_the_host_was_first_watched(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=20)
    renter = world.renter()
    world.job(host, renter, start=midnight(15, world.now) + 3600, seconds=7200, gpus=2)
    world.job(
        host, renter, start=midnight(4, world.now) + 600, seconds=600, failure="container_missing"
    )
    world.outage(host, midnight(9, world.now) + 1000, midnight(9, world.now) + 1600)

    _rollup(world, host, world.now)
    rows = _rows(world, host)
    today = dt.datetime.fromtimestamp(world.now, UTC).date()
    assert sorted(rows) == [today - dt.timedelta(days=n) for n in range(20, -1, -1)]
    day15 = rows[today - dt.timedelta(days=15)]
    assert (day15["served_seconds"], day15["jobs_ended"], day15["jobs_completed"]) == (
        14_400,
        1,
        1,
    )
    day4 = rows[today - dt.timedelta(days=4)]
    assert (day4["jobs_ended"], day4["jobs_completed"], day4["jobs_host_fault"]) == (1, 0, 1)
    day9 = rows[today - dt.timedelta(days=9)]
    assert (day9["observed_seconds"], day9["down_seconds"]) == (DAY, 600)
    assert rows[today]["observed_seconds"] == int(round(world.now - midnight(0, world.now)))
    assert {r["owner_user_id"] for r in rows.values()} == {me["user_id"]}


def test_a_day_before_the_host_was_watched_is_neither_up_nor_down(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=10, watched_days_ago=5)
    world.job(host, world.renter(), start=midnight(8, world.now) + 60, seconds=3600)
    _rollup(world, host, world.now)
    rows = _rows(world, host)
    today = dt.datetime.fromtimestamp(world.now, UTC).date()
    early = rows[today - dt.timedelta(days=8)]
    assert (early["observed_seconds"], early["down_seconds"], early["served_seconds"]) == (
        0,
        0,
        3600,
    )


def test_running_it_again_writes_the_same_rows_and_touches_only_recent_days(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=12)
    world.job(host, world.renter(), start=midnight(6, world.now) + 60, seconds=3600)
    _rollup(world, host, world.now)
    first = _rows(world, host)

    later = world.now + 120
    _rollup(world, host, later)
    second = _rows(world, host)
    today = dt.datetime.fromtimestamp(world.now, UTC).date()
    recent = {today, today - dt.timedelta(days=1)}
    for day, row in second.items():
        if day == today:
            continue  # today grew by the two minutes that passed
        assert {k: row[k] for k in FIELDS} == {k: first[day][k] for k in FIELDS}
        rewritten = float(row["at"]) == pytest.approx(later, abs=1)
        assert rewritten == (day in recent), day


def test_a_record_written_after_a_run_rewrites_the_days_it_touches(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=12)
    _rollup(world, host, world.now)
    six = dt.datetime.fromtimestamp(world.now, UTC).date() - dt.timedelta(days=6)
    assert _rows(world, host)[six]["down_seconds"] == 0

    # The health check repairs a missed outage: the row is written now, for six days ago.
    later = world.now + 120
    world.sql(
        """INSERT INTO sla_downtime (host_id, start_ts, end_ts, reason, resolved, created_at)
           VALUES (%s, %s, %s, 'heartbeat_miss', 1, %s)""",
        (host, midnight(6, world.now) + 100, midnight(6, world.now) + 400, later - 60),
    )
    _rollup(world, host, later)
    assert _rows(world, host)[six]["down_seconds"] == 300


def test_an_open_outage_runs_to_now(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=3)
    world.outage(host, world.now - 3600, None)
    _rollup(world, host, world.now)
    today = dt.datetime.fromtimestamp(world.now, UTC).date()
    row = _rows(world, host)[today]
    assert row["down_seconds"] == min(3600, row["observed_seconds"])
