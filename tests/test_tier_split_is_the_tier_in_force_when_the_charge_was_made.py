"""A payout split carries the one take rate, whatever tier the host held when charged.

Every ladder tier pays the same cut, 20% so the host keeps 80%
(``hosts/ladder.py``); the ladder changes only how often a host is paid. The
cut is read when the split is written and stored on it, so a later change of
the rate never rewrites an earlier split, and a stored 0% window still wins.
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
    monkeypatch.delenv("XCELSIOR_PLATFORM_CUT", raising=False)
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


BASE = 2000


@pytest.mark.parametrize("tier", ["operator", "veteran", "elite", "zenith"])
def test_every_tier_pays_the_one_take_rate(world, tier):
    me, host, renter = _host(world)
    if tier != "operator":
        world.tier(me, tier, world.now - 30 * DAY)
    job = world.job(host, renter, start=world.now - 2 * DAY, seconds=3600, charge="paid")
    assert _split_cut(world, job) == BASE


def test_a_promotion_changes_no_cut_before_or_after_it(world):
    me, host, renter = _host(world)
    before = world.job(host, renter, start=world.now - 5 * DAY, seconds=3600, charge="paid")
    assert _split_cut(world, before) == BASE

    world.tier(me, "veteran", world.now - 3 * DAY)
    after = world.job(host, renter, start=world.now - 2 * DAY, seconds=3600, charge="paid")
    assert _split_cut(world, after) == BASE
    [row] = world.sql("SELECT platform_cut_bps FROM payout_splits WHERE job_id = %s", (before,))
    assert row["platform_cut_bps"] == BASE


def test_a_split_keeps_the_rate_it_was_written_at(world, monkeypatch):
    me, host, renter = _host(world)
    job = world.job(host, renter, start=world.now - 5 * DAY, seconds=3600, charge="paid")
    assert _split_cut(world, job) == BASE
    monkeypatch.setenv("XCELSIOR_PLATFORM_CUT", "0.12")
    [row] = world.sql("SELECT platform_cut_bps FROM payout_splits WHERE job_id = %s", (job,))
    assert row["platform_cut_bps"] == BASE


def test_a_stored_zero_window_still_wins_over_any_tier(world, monkeypatch):
    me, host, renter = _host(world)
    world.tier(me, "zenith", world.now - 30 * DAY)
    monkeypatch.setattr(payouts, "_intro_window_end", lambda conn, user_id: float("inf"))
    job = world.job(host, renter, start=world.now - 2 * DAY, seconds=3600, charge="paid")
    assert _split_cut(world, job) == 0


def test_every_tier_follows_a_change_to_the_take_rate(world, monkeypatch):
    monkeypatch.setenv("XCELSIOR_PLATFORM_CUT", "0.12")
    me, host, renter = _host(world)
    first = world.job(host, renter, start=world.now - 6 * DAY, seconds=3600, charge="paid")
    assert _split_cut(world, first) == 1200
    world.tier(me, "elite", world.now - 4 * DAY)
    second = world.job(host, renter, start=world.now - 2 * DAY, seconds=3600, charge="paid")
    assert _split_cut(world, second) == 1200


def test_an_account_with_no_tier_recorded_pays_the_take_rate(world):
    me = world.person()
    world.provider_account(me)
    host = world.host(me, admitted_days_ago=10)
    job = world.job(host, world.renter(), start=world.now - DAY, seconds=3600, charge="paid")
    assert _split_cut(world, job) == BASE


def test_a_demotion_changes_no_cut(world):
    me, host, renter = _host(world)
    world.tier(me, "elite", world.now - 40 * DAY)
    elite = world.job(host, renter, start=world.now - 10 * DAY, seconds=3600, charge="paid")
    world.tier(me, "veteran", world.now - 5 * DAY, reason="demoted_for_cause")
    veteran = world.job(host, renter, start=world.now - 2 * DAY, seconds=3600, charge="paid")
    assert (_split_cut(world, elite), _split_cut(world, veteran)) == (BASE, BASE)
