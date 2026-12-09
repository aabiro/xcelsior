"""Each day of a profile's record carries that day's uptime, or a gap.

Uptime for a day is the observed time not down, across the account's hosts
(``host_daily_facts``). A day nothing observed is a gap (None), never 0 or 100.
"""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

import pytest

import profiles


def test_a_days_uptime_is_the_observed_time_not_down():
    assert profiles.daily_uptime_pct(86_400, 0) == 100.0
    assert profiles.daily_uptime_pct(86_400, 864) == 99.0
    assert profiles.daily_uptime_pct(43_200, 43_200) == 0.0
    assert profiles.daily_uptime_pct(3_600, 18) == pytest.approx(99.5)


def test_a_day_with_no_observation_is_a_gap():
    assert profiles.daily_uptime_pct(0, 0) is None
    assert profiles.daily_uptime_pct(0, 60) is None


def test_down_time_never_exceeds_the_observed_time():
    assert profiles.daily_uptime_pct(600, 900) == 0.0
    assert profiles.daily_uptime_pct(600, -5) == 100.0


def test_the_record_carries_each_days_uptime_and_a_gap_where_nothing_was_seen():
    day = dt.date(2026, 12, 1)
    record = {
        "days": [
            {"day": (day + dt.timedelta(days=i)).isoformat(), "hours": 1.0, "paused": False}
            for i in range(3)
        ]
    }
    facts = [
        SimpleNamespace(day=day, observed=86_400, down=0),
        # Two hosts summed: 172,800 s observed, 864 s of it down.
        SimpleNamespace(day=day + dt.timedelta(days=2), observed=172_800, down=864),
    ]
    out = profiles.with_daily_uptime(record, facts)
    assert [d["uptime_pct"] for d in out["days"]] == [100.0, None, 99.5]
