"""A host account climbs to the highest tier whose every criterion holds.

veteran: 30 days hosted, 25 counted jobs, 98% 30-day success, no drop in 30 days;
elite: 90, 150, 99%, none in 60; zenith: 365, 2,500, 99.5%, 99.9% 30-day
uptime, none in 120. The first row is ``admitted``, at the account's real
first admission; a promotion is written with the facts it was decided on.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import time

import pytest

import ladder
from tests._track_record_world import DAY, World, history_of, jobs_of

pytestmark = pytest.mark.needs_db

VETERAN = {
    "days_hosted": 30,
    "counted_jobs": 25,
    "success_pct": 98.0,
    "uptime_30d_pct": 99.0,
    "clean_days": 30,
    "drops_30d": 0,
    "drops_60d": 0,
    "drops_120d": 0,
}
ELITE = {**VETERAN, "days_hosted": 90, "counted_jobs": 150, "success_pct": 99.0, "clean_days": 60}
ZENITH = {
    **ELITE,
    "days_hosted": 365,
    "counted_jobs": 2500,
    "success_pct": 99.5,
    "uptime_30d_pct": 99.9,
    "clean_days": 120,
}


@pytest.mark.parametrize(
    "facts, tier",
    [(VETERAN, "veteran"), (ELITE, "elite"), (ZENITH, "zenith")],
)
def test_meeting_a_tier_exactly_reaches_it_from_operator(facts, tier):
    assert ladder.decide("operator", facts) == (tier, "promoted")


@pytest.mark.parametrize(
    "short",
    [
        {"days_hosted": 29},
        {"counted_jobs": 24},
        {"success_pct": 97.99},
        {"success_pct": None},
        {"clean_days": 29},
    ],
)
def test_one_veteran_criterion_short_stays_operator(short):
    assert ladder.decide("operator", {**VETERAN, **short}) is None


def test_zenith_also_needs_its_thirty_day_uptime():
    assert ladder.decide("elite", {**ZENITH, "uptime_30d_pct": 99.89}) is None
    assert ladder.decide("elite", {**ZENITH, "uptime_30d_pct": None}) is None


def test_requirements_report_where_the_account_stands():
    rows = {r["key"]: r for r in ladder.requirements("zenith", {**ZENITH, "counted_jobs": 2499})}
    assert list(rows) == [
        "days_hosted",
        "counted_jobs",
        "success_pct",
        "uptime_pct",
        "no_drops_days",
    ]
    assert rows["counted_jobs"] == {
        "key": "counted_jobs",
        "target": 2500,
        "current": 2499,
        "met": False,
        "min_minutes": ladder.COUNTED_JOB_MIN_SECONDS // 60,
        "max_renter_pct": ladder.RENTER_SHARE_CAP_PCT,
    }
    assert all(r["met"] for k, r in rows.items() if k != "counted_jobs")


@pytest.fixture
def world():
    w = World(time.time())
    yield w
    w.cleanup()


def test_evaluation_writes_the_admission_then_the_promotion_with_its_facts(world):
    me = world.person()
    world.host(me, admitted_days_ago=45)
    h = history_of(me["user_id"], world.now, hosted_days=45, jobs=jobs_of(world.now, 4, 10))
    assert world.cursor_call(ladder.evaluate, me, now=world.now, history=h) == "veteran"
    rows = world.sql(
        """SELECT tier, reason, facts, EXTRACT(EPOCH FROM effective_at) AS at
             FROM provider_tier_history WHERE user_id = %s ORDER BY effective_at""",
        (me["user_id"],),
    )
    assert [(r["tier"], r["reason"]) for r in rows] == [
        ("operator", "admitted"),
        ("veteran", "promoted"),
    ]
    assert float(rows[0]["at"]) == pytest.approx(world.now - world.now % DAY - 45 * DAY, abs=1)
    assert float(rows[1]["at"]) == pytest.approx(world.now, abs=1)
    # 45 days hosted, today the 45th: 44 of them are over.
    assert rows[1]["facts"]["counted_jobs"] == 40 and rows[1]["facts"]["days_hosted"] == 44

    # Nothing changed: nothing more is written.
    assert world.cursor_call(ladder.evaluate, me, now=world.now + 60, history=h) is None
    assert (
        len(world.sql("SELECT 1 FROM provider_tier_history WHERE user_id = %s", (me["user_id"],)))
        == 2
    )


def test_an_account_with_no_admitted_host_is_not_on_the_ladder(world):
    me = world.person()
    assert world.cursor_call(ladder.evaluate, me, now=world.now) is None
    assert world.cursor_call(ladder.current, me["user_id"]) is None
    assert world.cursor_call(ladder.ladder_view, me, now=world.now) is None


def test_the_ladder_view_marks_earned_current_next_and_ahead(world):
    me = world.person()
    world.host(me, admitted_days_ago=100)
    world.tier(me, "operator", world.now - 100 * DAY, reason="admitted")
    world.tier(me, "veteran", world.now - 50 * DAY)
    view = world.cursor_call(ladder.ladder_view, me, now=world.now)
    assert view["current"] == "veteran"
    steps = {s["key"]: s for s in view["steps"]}
    assert [s["status"] for s in view["steps"]] == ["earned", "current", "next", "ahead"]
    assert [s["payout_weekdays"] for s in view["steps"]] == [
        list(ladder.PAYOUT_WEEKDAYS[key]) for key in ladder.TIER_KEYS
    ]
    assert steps["operator"]["requirements"] == []
    assert steps["zenith"]["unlocks"] == {"backdrop": None, "frame": "zenith"}
    assert steps["elite"]["unlocks"] == {"backdrop": "foil", "frame": "elite"}
    assert steps["elite"]["since"] is None and steps["veteran"]["since"] is not None
    for step in view["steps"]:
        assert "priority_support" not in step["perks"] and "featured" not in step["perks"]
    assert world.cursor_call(ladder.current, me["user_id"]) == "veteran"
