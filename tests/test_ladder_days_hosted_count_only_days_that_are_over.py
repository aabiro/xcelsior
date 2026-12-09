"""The ladder's "days hosted" counts only UTC days that are over, as the badges do.

It once counted today too, so a host admitted at 23:59 UTC met the 30-day
veteran gate 28 days and 2 minutes later (and the 90- and 365-day gates
about two days early).
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import datetime as dt

from ladder import facts, requirements
from track_record import DayFacts, History

UTC = dt.timezone.utc


def _watched(first: dt.datetime, now: dt.datetime) -> History:
    """A host up and watched every second from ``first`` to ``now``."""
    days = []
    d = first.date()
    while d <= now.date():
        start = dt.datetime(d.year, d.month, d.day, tzinfo=UTC)
        lo, hi = max(start, first), min(start + dt.timedelta(days=1), now)
        days.append(DayFacts(day=d, observed=int((hi - lo).total_seconds())))
        d += dt.timedelta(days=1)
    return History(
        user_id="u",
        host_ids=[],
        now=now.timestamp(),
        days=days,
        jobs=[],
        spans=[],
        admitted_at=first.timestamp(),
    )


def _days_hosted(tier: str, history: History) -> dict:
    [row] = [r for r in requirements(tier, facts(history)) if r["key"] == "days_hosted"]
    return row


def test_a_host_admitted_at_2359_is_not_thirty_days_hosted_after_28_days_and_2_minutes():
    first = dt.datetime(2026, 11, 1, 23, 59, tzinfo=UTC)
    now = dt.datetime(2026, 11, 30, 0, 1, tzinfo=UTC)
    assert (now - first) < dt.timedelta(days=28, minutes=3)
    row = _days_hosted("veteran", _watched(first, now))
    assert row["current"] == 29
    assert not row["met"]


def test_a_host_watched_for_thirty_whole_days_is_thirty_days_hosted():
    first = dt.datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
    now = dt.datetime(2026, 12, 1, 0, 1, tzinfo=UTC)
    row = _days_hosted("veteran", _watched(first, now))
    assert row["current"] == 30
    assert row["met"]


def test_today_does_not_count_toward_the_ninety_day_gate():
    first = dt.datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    # 89 whole days and 23 hours of today.
    now = first + dt.timedelta(days=89, hours=23)
    row = _days_hosted("elite", _watched(first, now))
    assert row["current"] == 89
    assert not row["met"]
