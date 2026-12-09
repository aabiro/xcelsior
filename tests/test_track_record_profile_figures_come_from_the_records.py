"""The profile's figures are counted from the records, never estimated.

Uptime is watched time less outages; success is ended jobs less drops (a
hardware fault is not a drop); hours are renters' GPU-seconds; a clean
streak is hosted days since the last drop. Earnings are shown only when asked
for, from the host's own payout splits.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import time

import pytest

import provider_payouts as payouts
import track_record
from tests._track_record_world import DAY, World, midnight

pytestmark = pytest.mark.needs_db


@pytest.fixture
def world(monkeypatch):
    monkeypatch.setenv("XCELSIOR_PLATFORM_CUT", "0.15")
    monkeypatch.setattr(payouts, "_intro_cut_applies", lambda host_ids, at: False)
    w = World(time.time())
    yield w
    w.cleanup()


def test_stats_are_the_sums_of_the_days(world):
    me = world.person()
    world.provider_account(me)
    host = world.host(me, admitted_days_ago=40)
    a, b = world.renter(), world.renter()
    paid = world.job(host, a, start=midnight(20, world.now) + 60, seconds=3 * 3600, charge="paid")
    world.job(host, a, start=midnight(12, world.now) + 60, seconds=3600)
    world.job(host, b, start=midnight(3, world.now) + 60, seconds=1800, gpus=2)
    world.job(host, b, start=midnight(8, world.now) + 60, seconds=600, failure="host_disk_full")
    world.job(
        host, b, start=midnight(2, world.now) + 60, seconds=600, failure="host_gpu_unavailable"
    )
    world.outage(host, midnight(10, world.now), midnight(10, world.now) + 8640)
    assert payouts.accrue_earnings(job_id=paid).get("accrued") == 1
    world.cursor_call(track_record.rollup, host_ids=[host], now=world.now)

    stats = world.cursor_call(track_record.profile_stats, me, include_earnings=True, now=world.now)
    watched = 29 * DAY + (world.now - midnight(0, world.now))
    assert stats["uptime_30d_pct"] == round(100 * (watched - 8640) / watched, 2)
    assert stats["sla_target_pct"] == 99.0
    assert stats["job_success_pct"] == 80.0  # 5 ended, 1 dropped; hardware is not a drop
    assert stats["hours_served"] == round((3 * 3600 + 3600 + 3600 + 600 + 600) / 3600, 1)
    assert stats["hours_served_7d"] == round((3600 + 600) / 3600, 1)
    assert (stats["jobs_run"], stats["jobs_7d"]) == (5, 2)
    assert (stats["renters"], stats["repeat_renters"]) == (2, 2)
    assert stats["clean_streak_days"] == 8  # the drop was 8 days ago; today counts
    assert stats["best_streak_days"] == 32  # days 40 to 9 ago, before the drop
    [split] = world.sql(
        "SELECT provider_share_micros FROM payout_splits WHERE job_id = %s", (paid,)
    )
    assert stats["earned_micros"] == split["provider_share_micros"]
    # Earned when it reached the balance: accrued just now.
    assert stats["earned_7d_micros"] == split["provider_share_micros"]
    assert stats["success_top_pct"] is None or 0 < stats["success_top_pct"] <= 100

    track_record.clear_cache()
    private = world.cursor_call(
        track_record.profile_stats, me, include_earnings=False, now=world.now
    )
    assert (private["earned_micros"], private["earned_7d_micros"]) == (None, None)


def test_the_record_has_one_entry_per_day_ending_today_and_months_since_the_start(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=70)
    renter = world.renter()
    world.job(host, renter, start=midnight(1, world.now) + 60, seconds=30 * 3600)
    world.job(host, renter, start=midnight(5, world.now) + 60, seconds=1800)
    world.job(host, renter, start=midnight(6, world.now) + 60, seconds=2 * 3600)
    world.cursor_call(track_record.rollup, host_ids=[host], now=world.now)

    record = world.cursor_call(track_record.profile_record, me, days=10, now=world.now)
    assert len(record["days"]) == 10
    assert record["days"][-1]["day"] == time.strftime("%Y-%m-%d", time.gmtime(world.now))
    assert record["days"][-6]["hours"] == 0.5
    assert record["job_lengths"] == {"under_1h": 1, "h1_to_8": 1, "h8_to_24": 0, "multi_day": 1}
    months = [m["month"] for m in record["months"]]
    assert months[0] == time.strftime("%Y-%m", time.gmtime(midnight(70, world.now)))
    assert months[-1] == time.strftime("%Y-%m", time.gmtime(world.now))
    assert round(sum(m["hours"] for m in record["months"]), 1) == round(
        sum(d["hours"] for d in record["days"]), 1
    )


def test_a_day_every_gpu_was_paused_is_marked_paused(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=10)
    gpu = world.gpu(host, racked_by=me)
    world.sql(
        """INSERT INTO pod_events (user_id, gpu_device_id, kind, at) VALUES
           (%s, %s, 'paused', to_timestamp(%s)), (%s, %s, 'resumed', to_timestamp(%s))""",
        (
            me["user_id"],
            gpu,
            midnight(4, world.now) - 60,
            me["user_id"],
            gpu,
            midnight(2, world.now) + 60,
        ),
    )
    world.cursor_call(track_record.rollup, host_ids=[host], now=world.now)
    record = world.cursor_call(track_record.profile_record, me, days=6, now=world.now)
    # Paused from just before day 4 began to just after day 2 began: days 4 and 3 whole.
    assert [d["paused"] for d in record["days"]] == [False, True, True, False, False, False]
