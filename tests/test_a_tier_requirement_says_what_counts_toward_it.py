"""A tier requirement says what counts toward it, from the ladder's own rules.

The profile's journey lists each requirement of a tier with how to meet it:
a counted job runs at least ten minutes and no renter supplies more than a
quarter of them; success and uptime are measured over thirty days. Those
figures come with each row from ``hosts/ladder.py``, the same constants the
ladder decides with, so the profile never carries a second copy of them.
"""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

import ladder

FACTS = {
    "days_hosted": 10,
    "counted_jobs": 3,
    "success_pct": 97.0,
    "uptime_30d_pct": 99.0,
    "clean_days": 10,
    "drops_30d": 0,
    "drops_60d": 0,
    "drops_120d": 0,
}


def _rows(tier: str) -> dict[str, dict]:
    return {r["key"]: r for r in ladder.requirements(tier, FACTS)}


def test_counted_jobs_say_how_long_a_job_runs_and_how_much_one_renter_may_supply():
    for tier in ladder.CRITERIA:
        row = _rows(tier)["counted_jobs"]
        assert row["min_minutes"] * 60 == ladder.COUNTED_JOB_MIN_SECONDS
        assert row["max_renter_pct"] == ladder.RENTER_SHARE_CAP_PCT


def test_a_job_of_the_stated_minutes_counts_and_one_a_second_shorter_does_not():
    minutes = _rows("veteran")["counted_jobs"]["min_minutes"]
    jobs = [SimpleNamespace(renter=f"r{i}", run_seconds=minutes * 60) for i in range(4)]
    short = [SimpleNamespace(renter=f"s{i}", run_seconds=minutes * 60 - 1) for i in range(4)]
    assert ladder.counted_jobs(SimpleNamespace(jobs=jobs + short)) == 4


def test_success_and_uptime_say_the_window_the_ladder_measures_them_over():
    zenith = _rows("zenith")
    assert zenith["success_pct"]["window_days"] == ladder.RATE_WINDOW_DAYS
    assert zenith["uptime_pct"]["window_days"] == ladder.RATE_WINDOW_DAYS

    asked: dict[str, list] = {"success": [], "uptime": []}
    today = dt.date(2026, 12, 9)

    def success_pct(days):
        asked["success"].append(days)
        return 99.0

    def uptime_pct(days):
        asked["uptime"].append(days)
        return 99.0

    history = SimpleNamespace(
        jobs=[],
        days=[],
        today=today,
        hosted_days=lambda completed_only=False: [today],
        success_pct=success_pct,
        uptime_pct=uptime_pct,
        drops_in=lambda days: 0,
    )
    ladder.facts(history)
    assert asked == {"success": [ladder.RATE_WINDOW_DAYS], "uptime": [ladder.RATE_WINDOW_DAYS]}


def test_days_hosted_and_clean_days_carry_no_rule_of_their_own():
    rows = _rows("veteran")
    assert set(rows["days_hosted"]) == {"key", "target", "current", "met"}
    assert set(rows["no_drops_days"]) == {"key", "target", "current", "met"}
