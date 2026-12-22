"""The ladder sets only how often a host is paid.

Automatic withdrawals run on the days the provider's tier is paid: operator on
Mondays, veteran on Mondays and Thursdays, elite and zenith every day, at most
once a day. Only the schedule changes: what a host keeps is the same at every
tier, and a withdrawal takes the settled balance, with the same
first-withdrawal hold as one asked for by hand.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import datetime as dt
import time

import pytest

import provider_payouts as payouts
from tests._track_record_world import DAY, World
from ladder import PAYOUT_WEEKDAYS

pytestmark = pytest.mark.needs_db

#: 2026-12-14 is a Monday; the week runs to Sunday the 20th.
WEEK = [dt.datetime(2026, 12, 14 + n, 9, tzinfo=dt.timezone.utc) for n in range(7)]


@pytest.fixture
def world():
    w = World(time.time())
    yield w
    w.cleanup()


@pytest.fixture
def no_withdrawals(monkeypatch):
    """Record which providers a cycle asks to withdraw for, without paying anyone."""
    asked: list[tuple[str, str]] = []

    def request(provider_id, *, method, requested_by, idempotency_key):
        if (provider_id, idempotency_key) in asked:
            raise payouts.PayoutError("duplicate", "already asked")
        asked.append((provider_id, idempotency_key))
        return {}

    monkeypatch.setattr(payouts, "request_withdrawal", request)
    return asked


def _provider(w: World, tier: str | None) -> str:
    me = w.person()
    provider_id = w.provider_account(me, auto_withdraw=True)
    w.host(me, admitted_days_ago=400)
    if tier is not None:
        w.tier(me, tier, w.now - 400 * DAY, reason="admitted" if tier == "operator" else "promoted")
    return provider_id


def test_the_cadence_table_is_the_contract():
    assert PAYOUT_WEEKDAYS == {
        "operator": (0,),
        "veteran": (0, 3),
        "elite": (0, 1, 2, 3, 4, 5, 6),
        "zenith": (0, 1, 2, 3, 4, 5, 6),
    }


@pytest.mark.parametrize(
    "tier, days",
    [
        (None, [0]),
        ("operator", [0]),
        ("veteran", [0, 3]),
        ("elite", [0, 1, 2, 3, 4, 5, 6]),
        ("zenith", [0, 1, 2, 3, 4, 5, 6]),
    ],
)
def test_each_tier_is_asked_for_on_its_own_days(world, no_withdrawals, tier, days):
    provider_id = _provider(world, tier)
    for day in WEEK:
        payouts.auto_withdraw_cycle(now=day)
    asked_on = sorted(
        dt.date.fromisoformat(key.rsplit(":", 1)[1]).weekday()
        for pid, key in no_withdrawals
        if pid == provider_id
    )
    assert asked_on == days
    assert payouts.auto_withdraw_days(provider_id, now=WEEK[0]) == days


def test_a_day_is_asked_for_at_most_once(world, no_withdrawals):
    provider_id = _provider(world, "elite")
    payouts.auto_withdraw_cycle(now=WEEK[1])
    payouts.auto_withdraw_cycle(now=WEEK[1] + dt.timedelta(hours=3))
    assert [key for pid, key in no_withdrawals if pid == provider_id] == [
        f"auto:{provider_id}:2026-12-15"
    ]


def test_the_balance_reports_the_days_its_tier_is_paid(world):
    provider_id = _provider(world, "veteran")
    assert payouts.get_balance(provider_id)["auto_withdraw_days"] == [0, 3]


def test_a_daily_tier_still_waits_for_the_first_withdrawal_hold(world):
    """The first withdrawal's wait is the pricing config's (7 days as seeded);
    an admin's override lowers this provider's minimum below one hour's pay."""
    provider_id = _provider(world, "zenith")
    payouts.set_minimum(provider_id, "0.5")
    host = world.hosts[-1]
    job = world.job(host, world.renter(), start=world.now - 2 * DAY, seconds=3600, charge="paid")
    assert payouts.accrue_earnings(job_id=job).get("accrued") == 1
    tuesday = dt.datetime.now(dt.timezone.utc)
    payouts.auto_withdraw_cycle(now=tuesday)
    [withdrawal] = [
        w for w in payouts.get_balance(provider_id)["withdrawals"] if w["requested_by"] == "auto"
    ]
    assert withdrawal["status"] == "held"


def test_the_payout_settings_route_reads_each_tier_s_days_from_the_ladder():
    """The route's own words state the cadence from ``hosts/ladder.py``; no copy of a day."""
    import re
    from pathlib import Path

    import provider_expectations as pe
    from routes.payouts import router

    [route] = [r for r in router.routes if getattr(r, "path", "").endswith("/payout-settings")]
    description = getattr(route, "description", "")
    for row in pe.ladder_table():
        assert f"{row['label']}: {row['payout_plain']}." in description
    source = (Path(__file__).resolve().parents[1] / "api/routes/payouts.py").read_text()
    assert not re.search(r"Monday|Thursday|weekly|every day", source, re.I)


def test_each_step_of_the_road_says_its_payout_days_and_no_share():
    """The profile's ladder names what a tier changes: its days, never a cut or a keep."""
    import ladder

    for step in ladder.road_ahead()["steps"]:
        assert step["payout_weekdays"] == list(PAYOUT_WEEKDAYS[step["key"]])
        assert not [k for k in step if "keep" in k or "cut" in k], step
        assert not [p for p in step["perks"] if "keep" in p], step["perks"]
