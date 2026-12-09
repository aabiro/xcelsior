"""Every badge in the catalog comes back, exactly one not yet held is ``next``,
and "held by n%" of host accounts is shown only once there are 20 of them.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import time

import pytest

import badges
import track_record
from tests._track_record_world import DAY, World, midnight

pytestmark = pytest.mark.needs_db

KEYS = [
    "founding",
    "first_light",
    "century",
    "hours_1k",
    "hours_5k",
    "clean_30",
    "clean_60",
    "clean_90",
    "always_on",
    "marathon",
    "one_year",
]


@pytest.fixture
def world():
    w = World(time.time())
    yield w
    w.cleanup()


def test_the_catalog_keys_and_rarities_are_the_contract():
    assert list(badges.BADGE_KEYS) == KEYS
    assert {b.key: b.rarity for b in badges.CATALOG} == {
        "founding": "legendary",
        "first_light": "common",
        "century": "common",
        "hours_1k": "rare",
        "hours_5k": "epic",
        "clean_30": "rare",
        "clean_60": "epic",
        "clean_90": "epic",
        "always_on": "rare",
        "marathon": "epic",
        "one_year": "epic",
    }


def test_the_badge_furthest_along_is_the_one_next(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=50)
    renter = world.renter()
    world.job(host, renter, start=midnight(48, world.now), seconds=20 * 3600)
    world.job(host, renter, start=midnight(2, world.now), seconds=600, failure="container_missing")
    world.cursor_call(track_record.rollup, host_ids=[host], now=world.now)
    view = world.cursor_call(badges.badges_view, me, now=world.now)
    assert [b["key"] for b in view] == KEYS
    nexts = [b for b in view if b["status"] == "next"]
    assert len(nexts) == 1
    # Marathon at 20 of 24 hours is further along than anything else not held.
    assert nexts[0]["key"] == "marathon"
    assert nexts[0]["progress"] == {"current": 20.0, "target": 24, "unit": "hours"}
    for b in view:
        if b["status"] == "earned":
            assert b["earned_at"] and b["progress"] is None
    assert next(b for b in view if b["key"] == "century")["requirement"] == {
        "value": 100,
        "unit": "hours",
    }
    assert next(b for b in view if b["key"] == "founding")["requirement"] is None


def test_held_by_is_null_below_the_threshold_and_a_share_above_it(world, monkeypatch):
    [row] = world.sql("SELECT COUNT(DISTINCT user_id) AS n FROM provider_tier_history")
    existing = int(row["n"])
    monkeypatch.setattr(badges, "MIN_HOSTS_FOR_SHARE", existing + 3)
    people = [world.person() for _ in range(3)]
    for person in people[:2]:
        world.tier(person, "operator", world.now - 10 * DAY, reason="admitted")
    world.sql(
        "INSERT INTO user_badges (user_id, badge_key, earned_at) "
        "VALUES (%s, 'century', to_timestamp(%s))",
        (people[0]["user_id"], world.now - DAY),
    )
    view = world.cursor_call(badges.badges_view, people[0], now=world.now)
    assert {b["held_by_pct"] for b in view} == {None}

    world.tier(people[2], "operator", world.now - 10 * DAY, reason="admitted")
    [held] = world.sql("""SELECT COUNT(*) AS n FROM user_badges b WHERE badge_key = 'century'
             AND EXISTS (SELECT 1 FROM provider_tier_history t WHERE t.user_id = b.user_id)""")
    view = {b["key"]: b for b in world.cursor_call(badges.badges_view, people[0], now=world.now)}
    assert view["century"]["held_by_pct"] == round(100.0 * int(held["n"]) / (existing + 3), 1)
    assert view["century"]["status"] == "earned"
