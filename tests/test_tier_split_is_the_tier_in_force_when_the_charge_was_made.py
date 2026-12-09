"""A payout split carries the cut of the tier the host held when the job was charged.

Operator keeps 85%, veteran 87%, elite and zenith 90% (``hosts/ladder.py``).
The cut is read when the split is written and stored on it, so a promotion
never rewrites an earlier split, and the new provider's 0% window still wins.
Everything is real here: the jobs, charges, meters and the accrual the
background cycle runs.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import time

import pytest

import provider_payouts as payouts
from tests._track_record_world import DAY, World

pytestmark = pytest.mark.needs_db


@pytest.fixture
def world(monkeypatch):
    monkeypatch.setenv("XCELSIOR_PLATFORM_CUT", "0.15")
    # No marketplace listing here: the new-provider window applies only where a test says so.
    monkeypatch.setattr(payouts, "_intro_window_end", lambda conn, user_id: None)
    w = World(time.time())
    yield w
    w.cleanup()


def _host(w: World) -> tuple[dict, str, str]:
    me = w.person()
    w.provider_account(me)
    host = w.host(me, admitted_days_ago=200)
    w.tier(me, "operator", w.now - 200 * DAY, reason="admitted")
    return me, host, w.renter()


def _split_cut(w: World, job_id: str) -> int:
    assert payouts.accrue_earnings(job_id=job_id).get("accrued") == 1
    [row] = w.sql("SELECT platform_cut_bps FROM payout_splits WHERE job_id = %s", (job_id,))
    return int(row["platform_cut_bps"])


@pytest.mark.parametrize(
    "tier, cut", [("operator", 1500), ("veteran", 1300), ("elite", 1000), ("zenith", 1000)]
)
def test_each_tier_pays_its_own_cut(world, tier, cut):
    me, host, renter = _host(world)
    if tier != "operator":
        world.tier(me, tier, world.now - 30 * DAY)
    job = world.job(host, renter, start=world.now - 2 * DAY, seconds=3600, charge="paid")
    assert _split_cut(world, job) == cut


def test_a_promotion_leaves_earlier_splits_alone_and_later_charges_carry_the_new_cut(world):
    me, host, renter = _host(world)
    before = world.job(host, renter, start=world.now - 5 * DAY, seconds=3600, charge="paid")
    assert _split_cut(world, before) == 1500

    world.tier(me, "veteran", world.now - 3 * DAY)
    after = world.job(host, renter, start=world.now - 2 * DAY, seconds=3600, charge="paid")
    assert _split_cut(world, after) == 1300
    [row] = world.sql("SELECT platform_cut_bps FROM payout_splits WHERE job_id = %s", (before,))
    assert row["platform_cut_bps"] == 1500


def test_a_charge_made_before_a_promotion_keeps_the_old_cut_when_accrued_after_it(world):
    me, host, renter = _host(world)
    job = world.job(host, renter, start=world.now - 5 * DAY, seconds=3600, charge="paid")
    world.tier(me, "elite", world.now - 1 * DAY)
    assert _split_cut(world, job) == 1500


def test_the_new_provider_zero_cut_still_wins_over_any_tier(world, monkeypatch):
    me, host, renter = _host(world)
    world.tier(me, "zenith", world.now - 30 * DAY)
    monkeypatch.setattr(payouts, "_intro_window_end", lambda conn, user_id: float("inf"))
    job = world.job(host, renter, start=world.now - 2 * DAY, seconds=3600, charge="paid")
    assert _split_cut(world, job) == 0


def test_a_tier_never_pays_a_larger_cut_than_the_base(world, monkeypatch):
    monkeypatch.setenv("XCELSIOR_PLATFORM_CUT", "0.12")
    me, host, renter = _host(world)
    first = world.job(host, renter, start=world.now - 6 * DAY, seconds=3600, charge="paid")
    assert _split_cut(world, first) == 1200
    world.tier(me, "veteran", world.now - 4 * DAY)
    second = world.job(host, renter, start=world.now - 2 * DAY, seconds=3600, charge="paid")
    assert _split_cut(world, second) == 1200


def test_an_account_with_no_tier_recorded_pays_the_base_cut(world):
    me = world.person()
    world.provider_account(me)
    host = world.host(me, admitted_days_ago=10)
    job = world.job(host, world.renter(), start=world.now - DAY, seconds=3600, charge="paid")
    assert _split_cut(world, job) == 1500


def test_a_demotion_takes_the_larger_cut_from_its_moment_on(world):
    me, host, renter = _host(world)
    world.tier(me, "elite", world.now - 40 * DAY)
    elite = world.job(host, renter, start=world.now - 10 * DAY, seconds=3600, charge="paid")
    world.tier(me, "veteran", world.now - 5 * DAY, reason="demoted_for_cause")
    veteran = world.job(host, renter, start=world.now - 2 * DAY, seconds=3600, charge="paid")
    assert (_split_cut(world, elite), _split_cut(world, veteran)) == (1000, 1300)
