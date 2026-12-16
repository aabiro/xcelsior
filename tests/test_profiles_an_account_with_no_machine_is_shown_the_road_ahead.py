"""An account with no machine is shown what hosting unlocks, read from the ladder itself.

A profile without a host had nothing after About, which read as a broken page
to its owner (2026-12-09). ``road_ahead`` is the ladder's own tiers with nothing
reached, so the keep shares, requirements and perks it shows are the ones a
host climbs, never a copy.
"""

from __future__ import annotations

import pytest

from tests._profile_world import World, client

pytestmark = pytest.mark.needs_db


@pytest.fixture
def world(monkeypatch):
    w = World(monkeypatch)
    yield w
    w.cleanup()


def test_the_road_ahead_is_the_ladder_with_nothing_reached():
    import ladder

    road = ladder.road_ahead()
    assert [s["key"] for s in road["steps"]] == list(ladder.TIER_KEYS)
    assert [s["status"] for s in road["steps"]] == ["next", "ahead", "ahead", "ahead"]
    for step in road["steps"]:
        assert step["payout_weekdays"] == list(ladder.PAYOUT_WEEKDAYS[step["key"]])
        assert step["perks"] == list(ladder.PERKS[step["key"]])
        assert step["since"] is None
        assert all(not r["met"] for r in step["requirements"])
        backdrop, frame = ladder.UNLOCKS[step["key"]]
        assert step["unlocks"] == {"backdrop": backdrop, "frame": frame}


def test_a_profile_with_no_machine_carries_the_road_ahead(world):
    person = world.person(public=True)
    body = client.get("/api/profiles/me", headers=person["headers"]).json()["profile"]
    assert body["host"] is None and body["ladder"] is None
    import ladder

    assert body["road_ahead"] == ladder.road_ahead()


def test_a_host_has_its_own_ladder_and_no_road_ahead(world):
    person = world.person(public=True)
    world.host(person)
    body = client.get(f"/api/profiles/{person['handle']}").json()
    assert body["host"] is not None
    assert body["road_ahead"] is None
