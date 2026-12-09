"""Who may see a profile, and what each viewer sees of it.

A private profile, or a handle with no profile at all, is not found for
everyone except its owner, who always gets their own. A held old handle
answers under the current one so the page can redirect. Earnings and presence
follow the owner's choices, and a signed-out visitor still gets the public
profile through the auth middleware.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from tests._profile_world import World, client

pytestmark = pytest.mark.needs_db


@pytest.fixture
def world(monkeypatch):
    w = World(monkeypatch)
    yield w
    w.cleanup()


def test_a_private_profile_is_not_found_by_visitors_or_other_accounts(world):
    owner = world.person(public=False)
    other = world.person()
    assert client.get(f"/api/profiles/{owner['handle']}").status_code == 404
    r = client.get(f"/api/profiles/{owner['handle']}", headers=other["headers"])
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"


def test_a_handle_with_no_profile_row_is_not_found_by_visitors(world):
    owner = world.person()
    assert client.get(f"/api/profiles/{owner['handle']}").status_code == 404


def test_the_owner_sees_their_own_profile_before_it_is_public(world):
    owner = world.person()
    r = client.get(f"/api/profiles/{owner['handle']}", headers=owner["headers"])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["is_owner"] is True
    assert body["is_public"] is False
    assert body["handle"] == owner["handle"]


def test_a_public_profile_is_seen_by_a_signed_out_visitor(world):
    owner = world.person(public=True, name="Kestrel Labs")
    r = client.get(f"/api/profiles/{owner['handle']}")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["is_owner"] is False
    assert body["display_name"] == "Kestrel Labs"
    assert body["viewer"] == {
        "signed_in": False,
        "can_message": False,
        "can_star": False,
        "blocked": False,
    }
    assert body["share"]["url"].endswith(f"/@{owner['handle']}")
    assert body["share"]["badge_svg_url"].endswith(f"/@{owner['handle']}/badge.svg")


def test_every_profile_read_is_public_at_the_auth_middleware():
    from routes._deps import PUBLIC_PATH_PREFIXES

    for path in ("/api/profiles/kestrel", "/api/profiles/kestrel/badge.svg"):
        assert path.startswith(PUBLIC_PATH_PREFIXES)
    assert not "/api/admin/profiles/u-1/kind".startswith(PUBLIC_PATH_PREFIXES)


def test_an_old_handle_answers_under_the_current_one(world):
    owner = world.person(public=True)
    old = f"old-{owner['handle']}"
    world.sql(
        """
        INSERT INTO username_history (username, user_id, released_at, held_until)
        VALUES (%(h)s, %(u)s, now(), now() + interval '90 days')
        """,
        {"h": old, "u": owner["user_id"]},
    )
    r = client.get(f"/api/profiles/{old}")
    assert r.status_code == 200, r.text
    assert r.json()["handle"] == owner["handle"]


def test_earnings_are_hidden_from_everyone_but_the_owner_unless_shown(world):
    owner = world.person(public=True)
    world.host(owner)
    other = world.person()
    for headers in ({}, other["headers"]):
        stats = client.get(f"/api/profiles/{owner['handle']}", headers=headers).json()["stats"]
        assert stats["earned_micros"] is None
        assert stats["earned_7d_micros"] is None
    mine = client.get(f"/api/profiles/{owner['handle']}", headers=owner["headers"]).json()
    assert mine["stats"]["earned_micros"] == 1_819_000_000

    r = client.patch("/api/profiles/me", json={"show_earnings": True}, headers=owner["headers"])
    assert r.status_code == 200, r.text
    shown = client.get(f"/api/profiles/{owner['handle']}").json()
    assert shown["show_earnings"] is True
    assert shown["stats"]["earned_micros"] == 1_819_000_000


def test_a_renter_with_no_host_has_no_stats_and_no_title(world):
    owner = world.person(public=True)
    body = client.get(f"/api/profiles/{owner['handle']}").json()
    assert body["host"] is None
    assert body["stats"] is None
    assert body["tier"] is None
    assert body["title"] is None


def test_presence_is_online_within_two_minutes_and_hidden_when_turned_off(world):
    owner = world.person(public=True)
    seen = datetime.now(timezone.utc) - timedelta(seconds=30)
    world.sql(
        "UPDATE users SET last_seen_at = %(t)s WHERE user_id = %(u)s",
        {"t": seen, "u": owner["user_id"]},
    )
    world.sql(
        "UPDATE user_profiles SET show_presence = TRUE WHERE user_id = %(u)s",
        {"u": owner["user_id"]},
    )
    import profiles

    profiles.clear_cache()
    assert client.get(f"/api/profiles/{owner['handle']}").json()["presence"]["state"] == "online"

    world.sql(
        "UPDATE users SET last_seen_at = %(t)s WHERE user_id = %(u)s",
        {"t": seen - timedelta(minutes=5), "u": owner["user_id"]},
    )
    profiles.clear_cache()
    assert client.get(f"/api/profiles/{owner['handle']}").json()["presence"]["state"] == "offline"

    world.sql(
        "UPDATE user_profiles SET show_presence = FALSE WHERE user_id = %(u)s",
        {"u": owner["user_id"]},
    )
    profiles.clear_cache()
    presence = client.get(f"/api/profiles/{owner['handle']}").json()["presence"]
    assert presence == {"state": "hidden", "last_seen_at": None}


def test_a_business_shows_its_display_name(world):
    owner = world.person(
        public=True,
        name="Ana Person",
        account_type="business",
        business_display_name="Fennick Compute",
    )
    assert client.get(f"/api/profiles/{owner['handle']}").json()["display_name"] == (
        "Fennick Compute"
    )


def test_the_public_index_lists_only_public_profiles(world):
    shown = world.person(public=True)
    hidden = world.person(public=False)
    unopened = world.person()
    r = client.get("/api/profiles/public-index")
    assert r.status_code == 200
    handles = {item["handle"] for item in r.json()["items"]}
    assert shown["handle"] in handles
    assert hidden["handle"] not in handles
    assert unopened["handle"] not in handles
    item = next(i for i in r.json()["items"] if i["handle"] == shown["handle"])
    assert item["kind"] == "member" and item["updated_at"]


def test_a_public_avatar_is_served_and_a_private_one_is_not(world):
    shown = world.person(public=True)
    hidden = world.person(public=False)
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    for person in (shown, hidden):
        world.sql(
            """
            INSERT INTO user_avatars (user_id, content_type, data, updated_at)
            VALUES (%(u)s, 'image/png', %(d)s, 1765000000)
            """,
            {"u": person["user_id"], "d": png},
        )
    body = client.get(f"/api/profiles/{shown['handle']}").json()
    assert body["avatar_url"] == f"/api/profiles/{shown['handle']}/avatar?v=1765000000"
    r = client.get(body["avatar_url"])
    assert r.status_code == 200
    assert r.content == png
    assert r.headers["content-type"] == "image/png"
    assert "public" in r.headers["cache-control"]
    assert client.get(f"/api/profiles/{hidden['handle']}/avatar").status_code == 404
    mine = client.get(f"/api/profiles/{hidden['handle']}/avatar", headers=hidden["headers"])
    assert mine.status_code == 200
    assert "private" in mine.headers["cache-control"]
