"""Demotion for cause (plan D6): two drops in 30 days loses veteran, one in 60
loses elite and zenith. A demoted account steps down while a cause holds and
is written ``demoted_for_cause`` with its facts.

Abandonment (plan 1.4) is the other cause the plan names; nothing records it
yet, so no account is demoted for it.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import time

import pytest

import ladder
import track_record
from tests._track_record_world import DAY, World, history_of, midnight

pytestmark = pytest.mark.needs_db


@pytest.mark.parametrize(
    "tier, drops, after",
    [
        ("veteran", {5: 1}, None),
        ("veteran", {5: 1, 20: 1}, ("operator", "demoted_for_cause")),
        ("veteran", {5: 1, 40: 1}, None),  # the second drop is outside the 30 days
        ("elite", {50: 1}, ("veteran", "demoted_for_cause")),
        ("elite", {70: 1}, None),
        ("elite", {3: 1, 10: 1}, ("operator", "demoted_for_cause")),
        ("zenith", {59: 1}, ("veteran", "demoted_for_cause")),
        ("zenith", {61: 1}, None),
    ],
)
def test_drops_in_the_window_take_the_tier_away(tier, drops, after):
    h = history_of("u", time.time(), hosted_days=400, drops=drops)
    assert ladder.decide(tier, ladder.facts(h)) == after


@pytest.fixture
def world():
    w = World(time.time())
    yield w
    w.cleanup()


def test_two_drops_write_a_demotion_from_veteran_with_its_facts(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=60)
    world.tier(me, "operator", world.now - 60 * DAY, reason="admitted")
    world.tier(me, "veteran", world.now - 20 * DAY)
    renter = world.renter()
    for d in (8, 3):
        world.job(
            host,
            renter,
            start=midnight(d, world.now) + 600,
            seconds=900,
            failure="container_missing",
        )
    world.cursor_call(track_record.rollup, host_ids=[host], now=world.now)
    assert world.cursor_call(ladder.evaluate, me, now=world.now) == "operator"
    [row] = world.sql(
        "SELECT tier, cut_bps, reason, facts FROM provider_tier_history "
        "WHERE user_id = %s AND reason = 'demoted_for_cause'",
        (me["user_id"],),
    )
    assert (row["tier"], row["cut_bps"]) == ("operator", 1500)
    assert row["facts"]["drops_30d"] == 2
