"""What the owner may put on their card is what they have unlocked or earned.

Card art and frames unlock with the tier (and the nebula art with a pod: one
verified GPU racked), the title is the held tier and never a badge, and the
showcase holds at most three earned badges. Links are normalised to
usernames, a website is an https address or a bare domain, and an account
without a username has no profile to edit.
"""

from __future__ import annotations

import pytest

from tests._profile_world import World, _cur, client

pytestmark = pytest.mark.needs_db


@pytest.fixture
def world(monkeypatch):
    w = World(monkeypatch)
    yield w
    w.cleanup()


def _patch(person: dict, body: dict):
    return client.patch("/api/profiles/me", json=body, headers=person["headers"])


def _code(r) -> str:
    return r.json()["error"]["code"]


def test_reading_my_profile_writes_nothing(world):
    me = world.person()
    r = client.get("/api/profiles/me", headers=me["headers"])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["handle"] == me["handle"]
    assert body["profile"]["is_public"] is False
    rows = world.sql("SELECT 1 FROM user_profiles WHERE user_id = %(u)s", {"u": me["user_id"]})
    assert rows == []


def test_my_profile_needs_a_session():
    assert client.get("/api/profiles/me").status_code == 401
    assert client.patch("/api/profiles/me", json={"tagline": "x"}).status_code == 401


def test_an_account_without_a_username_cannot_edit_a_profile(world):
    me = world.person(handle=None)
    mine = client.get("/api/profiles/me", headers=me["headers"]).json()
    assert mine["handle"] is None and mine["profile"] is None
    r = _patch(me, {"tagline": "Hello"})
    assert r.status_code == 409
    assert _code(r) == "username_required"


def test_the_first_edit_creates_the_profile_and_publishes_it(world):
    me = world.person()
    r = _patch(me, {"is_public": True, "tagline": "  Two 4090s in a closet  "})
    assert r.status_code == 200, r.text
    assert r.json()["profile"]["tagline"] == "Two 4090s in a closet"
    seen = client.get(f"/api/profiles/{me['handle']}").json()
    assert seen["is_public"] is True and seen["tagline"] == "Two 4090s in a closet"


def test_an_unknown_field_is_refused(world):
    me = world.person()
    assert _patch(me, {"is_admin": True}).status_code == 422


def test_card_art_and_frames_unlock_with_the_tier(world):
    me = world.person()
    world.host(me, pod_count=0)
    world.fake.tiers[me["user_id"]] = ("operator", 2000)
    options = client.get("/api/profiles/me", headers=me["headers"]).json()["options"]
    backdrops = {b["key"]: b["unlocked"] for b in options["backdrops"]}
    assert backdrops == {"grid": True, "aurora": False, "foil": False, "nebula": False}
    frames = {f["key"]: f["unlocked"] for f in options["frames"]}
    assert frames == {"operator": True, "veteran": False, "elite": False, "zenith": False}

    r = _patch(me, {"backdrop": "aurora"})
    assert r.status_code == 422 and _code(r) == "backdrop_locked"
    r = _patch(me, {"frame": "elite"})
    assert r.status_code == 422 and _code(r) == "frame_locked"
    assert _patch(me, {"backdrop": "grid", "frame": "operator"}).status_code == 200

    world.fake.tiers[me["user_id"]] = ("veteran", 1800)
    r = _patch(me, {"backdrop": "aurora", "frame": "veteran"})
    assert r.status_code == 200, r.text
    profile = r.json()["profile"]
    assert profile["backdrop"] == "aurora" and profile["frame"] == "veteran"


def test_the_nebula_art_needs_a_pod_of_one_verified_gpu(world):
    # One verified GPU racked is a pod (owner, 2026-12-10; it was two).
    me = world.person()
    world.host(me, pod_count=0)
    r = _patch(me, {"backdrop": "nebula"})
    assert r.status_code == 422 and _code(r) == "backdrop_locked"
    world.fake.hosts[me["user_id"]]["pod_count"] = 1
    assert _patch(me, {"backdrop": "nebula"}).status_code == 200


def test_unknown_art_is_refused_rather_than_ignored(world):
    me = world.person()
    r = _patch(me, {"backdrop": "plasma"})
    assert r.status_code == 422 and _code(r) == "invalid_backdrop"


def test_the_title_is_the_held_tier_and_never_a_badge(world):
    # A badge is shown or hidden on the card, never worn as a title (owner, 2026-12-10).
    me = world.person()
    world.host(me)
    world.fake.tiers[me["user_id"]] = ("veteran", 1800)
    world.earn(me, "night_owl")
    titles = client.get("/api/profiles/me", headers=me["headers"]).json()["options"]["titles"]
    assert titles == [{"source": "tier", "key": "veteran"}]
    r = _patch(me, {"title": {"source": "badge", "key": "night_owl"}})
    assert r.status_code == 422 and _code(r) == "title_locked"
    r = _patch(me, {"title": {"source": "tier", "key": "elite"}})
    assert r.status_code == 422 and _code(r) == "title_locked"
    r = _patch(me, {"title": {"source": "tier", "key": "veteran"}})
    assert r.status_code == 200, r.text
    assert r.json()["profile"]["title"] == {"source": "tier", "key": "veteran"}


def test_a_badge_title_saved_before_is_no_longer_shown(world):
    me = world.person()
    world.host(me)
    world.fake.tiers[me["user_id"]] = ("veteran", 1800)
    world.earn(me, "night_owl")
    assert _patch(me, {"tagline": "Two cards"}).status_code == 200
    with _cur() as cur:
        cur.execute(
            "UPDATE user_profiles SET title_badge = 'night_owl' WHERE user_id = %s",
            (me["user_id"],),
        )
    with _cur() as cur:
        cur.execute("SELECT title_badge FROM user_profiles WHERE user_id = %s", (me["user_id"],))
        assert cur.fetchone()["title_badge"] == "night_owl"
    profile = client.get("/api/profiles/me", headers=me["headers"]).json()["profile"]
    assert profile["title"] == {"source": "tier", "key": "veteran"}


def test_the_showcase_holds_at_most_three_earned_badges_once_each(world):
    me = world.person()
    world.earn(me, "a_one", "a_two", "a_three", "a_four")
    world.fake.badges[me["user_id"]].append(
        {"key": "not_yet", "status": "locked", "earned_at": None, "progress": 0.2}
    )
    r = _patch(me, {"showcase": ["a_one", "a_two", "a_three", "a_four"]})
    assert r.status_code == 422 and _code(r) == "showcase_too_long"
    r = _patch(me, {"showcase": ["a_one", "a_one"]})
    assert r.status_code == 422 and _code(r) == "showcase_duplicate"
    r = _patch(me, {"showcase": ["a_one", "not_yet"]})
    assert r.status_code == 422 and _code(r) == "showcase_not_earned"
    r = _patch(me, {"showcase": ["a_three", "a_one"]})
    assert r.status_code == 200, r.text
    assert r.json()["profile"]["showcase"] == ["a_three", "a_one"]


def test_a_badge_the_catalog_lists_but_never_recorded_cannot_be_showcased(world):
    me = world.person()
    world.fake.badges.setdefault(me["user_id"], []).append(
        {"key": "claimed", "status": "earned", "earned_at": None, "progress": None}
    )
    r = _patch(me, {"showcase": ["claimed"]})
    assert r.status_code == 422 and _code(r) == "showcase_not_earned"


def test_links_are_kept_as_usernames(world):
    me = world.person()
    r = _patch(
        me,
        {
            "links": {
                "github": "https://github.com/Kestrel-Labs/",
                "huggingface": "huggingface.co/kestrel.ai",
                "website": "kestrel.example",
            }
        },
    )
    assert r.status_code == 200, r.text
    links = r.json()["profile"]["links"]
    assert links == {
        "github": "Kestrel-Labs",
        "huggingface": "kestrel.ai",
        "website": "kestrel.example",
    }


@pytest.mark.parametrize(
    ("links", "code"),
    [
        ({"github": "https://github.com/a/b"}, "invalid_github"),
        ({"github": "not a name"}, "invalid_github"),
        ({"huggingface": "hf.co/has space"}, "invalid_huggingface"),
        ({"website": "http://kestrel.example"}, "invalid_website"),
        ({"website": "javascript:alert(1)"}, "invalid_website"),
        ({"website": "https://"}, "invalid_website"),
    ],
)
def test_a_link_that_is_not_a_username_or_https_site_is_refused(world, links, code):
    me = world.person()
    r = _patch(me, {"links": links})
    assert r.status_code == 422, r.text
    assert _code(r) == code


def test_a_tagline_and_about_have_limits(world):
    me = world.person()
    r = _patch(me, {"tagline": "x" * 121})
    assert r.status_code == 422 and _code(r) == "tagline_too_long"
    r = _patch(me, {"about": "x" * 1201})
    assert r.status_code == 422 and _code(r) == "about_too_long"
