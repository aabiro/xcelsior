"""Everyone who rented here is in the facepile, and only those with a public profile are named.

The reviews section shows the people who ran jobs on a profile's GPUs, most
runs first, and how many came back (owner, 2026-12-10). The renter counts come
from the track record's counted jobs (the same ones behind ``stats.renters``),
so a renter it leaves out, such as one paying with free credit alone, is in no
count. A renter whose profile is private is counted in ``others`` and never
named.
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


def test_renters_are_named_only_when_their_profile_is_public_once_or_more(world):
    host = world.person(public=True)
    host_id = world.host(host)
    named = world.person(public=True, name="Named Renter")
    private = world.person(public=False, name="Private Renter")
    unopened = world.person(name="Unopened Renter")
    once = world.person(public=True, name="One Time")
    for person, runs in ((named, 3), (private, 2), (unopened, 2), (once, 1)):
        for _ in range(runs):
            world.job(person, host_id)

    r = client.get(f"/api/profiles/{host['handle']}/regulars")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["renters"] == 4
    assert body["returning"] == 3
    assert body["others"] == 2
    assert [p["handle"] for p in body["people"]] == [named["handle"], once["handle"]]
    assert body["people"][1]["runs"] == 1
    person = body["people"][0]
    assert person["display_name"] == "Named Renter" and person["runs"] == 3 and person["since"]
    text = r.text
    for hidden in ("Private Renter", "Unopened Renter", private["handle"], unopened["handle"]):
        assert hidden not in text


def test_a_renter_the_track_record_does_not_count_is_in_no_count(world):
    host = world.person(public=True)
    host_id = world.host(host)
    free_credit = world.person(public=True)
    for _ in range(3):
        world.job(free_credit, host_id, counted=False)
    body = client.get(f"/api/profiles/{host['handle']}/regulars").json()
    assert body == {"renters": 0, "returning": 0, "people": [], "others": 0}
    reviews = client.get(f"/api/profiles/{host['handle']}/reviews").json()
    assert reviews["renters"] == 0 and reviews["repeat_renters"] == 0


def test_the_review_page_counts_renters_the_same_way(world):
    host = world.person(public=True)
    host_id = world.host(host)
    a, b = world.person(), world.person()
    world.job(a, host_id)
    world.job(a, host_id)
    world.job(b, host_id)
    page = client.get(f"/api/profiles/{host['handle']}/reviews").json()
    assert page["renters"] == 2
    assert page["repeat_renters"] == 1


def test_one_person_paying_under_two_ids_is_named_once(world):
    host = world.person(public=True)
    host_id = world.host(host)
    renter = world.person(public=True)
    for key in (renter["customer_id"], renter["customer_id"], renter["user_id"], renter["user_id"]):
        world.job(renter, host_id, owner_id=key)
    body = client.get(f"/api/profiles/{host['handle']}/regulars").json()
    assert body["returning"] == 2
    assert [(p["handle"], p["runs"]) for p in body["people"]] == [(renter["handle"], 4)]
    assert body["others"] == 0


def test_renters_of_a_private_profile_are_not_found(world):
    host = world.person(public=False)
    assert client.get(f"/api/profiles/{host['handle']}/regulars").status_code == 404
