"""A signed-in person stars a public profile and can take the star back.

Nobody stars their own profile, a private profile cannot be starred (it is
not found), and "my stars" lists only public profiles, newest first, with
what a renter checks before coming back: tier, online, free GPUs, models.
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


def test_a_star_is_added_once_and_taken_back(world):
    host = world.person(public=True)
    fan = world.person()
    url = f"/api/profiles/{host['handle']}/star"
    for _ in range(2):
        r = client.put(url, headers=fan["headers"])
        assert r.status_code == 200, r.text
        assert r.json() == {"count": 1, "starred_by_me": True}
    seen = client.get(f"/api/profiles/{host['handle']}", headers=fan["headers"]).json()
    assert seen["stars"] == {"count": 1, "starred_by_me": True}
    assert client.get(f"/api/profiles/{host['handle']}").json()["stars"] == {
        "count": 1,
        "starred_by_me": False,
    }
    r = client.delete(url, headers=fan["headers"])
    assert r.status_code == 200
    assert r.json() == {"count": 0, "starred_by_me": False}


def test_nobody_stars_their_own_profile(world):
    me = world.person(public=True)
    r = client.put(f"/api/profiles/{me['handle']}/star", headers=me["headers"])
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "own_profile"


def test_a_private_profile_cannot_be_starred(world):
    host = world.person(public=False)
    fan = world.person()
    r = client.put(f"/api/profiles/{host['handle']}/star", headers=fan["headers"])
    assert r.status_code == 404


def test_starring_needs_a_session(world):
    host = world.person(public=True)
    assert client.put(f"/api/profiles/{host['handle']}/star").status_code == 401
    assert client.get("/api/profiles/me/stars").status_code == 401


def test_my_stars_list_public_hosts_newest_first_with_what_a_renter_checks(world):
    first = world.person(public=True, name="First Host")
    world.host(first, gpu_model="RTX 3090")
    world.fake.tiers[first["user_id"]] = ("veteran", 1800)
    second = world.person(public=True, name="Second Host")
    hidden = world.person(public=True)
    fan = world.person()
    for person in (first, second, hidden):
        assert (
            client.put(f"/api/profiles/{person['handle']}/star", headers=fan["headers"]).status_code
            == 200
        )
    world.sql(
        "UPDATE user_profiles SET is_public = FALSE WHERE user_id = %(u)s",
        {"u": hidden["user_id"]},
    )
    world.sql(
        """
        UPDATE profile_stars SET created_at = now() - interval '1 hour'
         WHERE user_id = %(f)s AND starred_user_id = %(t)s
        """,
        {"f": fan["user_id"], "t": first["user_id"]},
    )
    r = client.get("/api/profiles/me/stars", headers=fan["headers"])
    assert r.status_code == 200, r.text
    items = r.json()["items"]
    assert [i["handle"] for i in items] == [second["handle"], first["handle"]]
    host = items[1]
    assert host["display_name"] == "First Host"
    assert host["tier"] == "veteran"
    assert host["online"] is True
    assert host["free_gpus"] == 1
    assert host["gpu_models"] == ["RTX 3090"]
    assert host["starred_at"]
    assert items[0]["tier"] is None and items[0]["online"] is False
