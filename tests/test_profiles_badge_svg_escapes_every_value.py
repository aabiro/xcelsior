"""The embeddable badge is read live, escapes every value, and is not found when private.

A host reports its own GPU model, so the badge treats it as untrusted text:
whatever it holds lands in the SVG escaped. The badge reads in upper-case mono,
as the profile design draws it; its title and label for screen readers keep
the words as written. A private or unknown handle gets a
neutral "not found" badge with a 404, so an embed never breaks and never
confirms that a private profile exists.
"""

from __future__ import annotations

import re

import pytest

from tests._profile_world import World, client

pytestmark = pytest.mark.needs_db


@pytest.fixture
def world(monkeypatch):
    w = World(monkeypatch)
    yield w
    w.cleanup()


def _text(svg: str) -> list[str]:
    return re.findall(r"<text[^>]*>([^<]*)</text>", svg)


def test_a_public_hosts_badge_shows_tier_uptime_and_card(world):
    host = world.person(public=True)
    world.host(host, gpu_model="RTX 4090")
    world.fake.tiers[host["user_id"]] = ("veteran", 1800)
    world.fake.uptime[host["user_id"]] = 99.4
    r = client.get(f"/api/profiles/{host['handle']}/badge.svg")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("image/svg+xml")
    assert "max-age=300" in r.headers["cache-control"]
    assert r.headers["x-content-type-options"] == "nosniff"
    assert _text(r.text) == ["XCELSIOR HOST", "VETERAN · 99.4% UPTIME · RTX 4090"]
    assert "<title>Xcelsior host: Veteran · 99.4% uptime · RTX 4090</title>" in r.text


def test_a_host_reported_model_is_escaped_in_the_badge(world):
    host = world.person(public=True)
    world.host(host, gpu_model="<script>alert(\"x\")</script> & <a href='y'>")
    r = client.get(f"/api/profiles/{host['handle']}/badge.svg")
    assert r.status_code == 200
    assert "<script" not in r.text and "<a " not in r.text
    assert (
        "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt; &amp; &lt;a href=&#x27;y&#x27;&gt;"
        in (r.text)
    )
    assert "&lt;SCRIPT&gt;ALERT(&quot;X&quot;)&lt;/SCRIPT&gt;" in r.text


def test_the_badge_escapes_label_and_message_everywhere_they_appear():
    import profiles

    svg = profiles.badge_svg('a"><b', "c&d")
    assert '"><b' not in svg and '"><B' not in svg
    assert svg.count("a&quot;&gt;&lt;b") == 2
    assert svg.count("A&quot;&gt;&lt;B") == 1
    assert svg.count("c&amp;d") == 2
    assert svg.count("C&amp;D") == 1


@pytest.mark.parametrize("public", [False, None])
def test_a_private_or_unopened_profile_gets_a_neutral_not_found_badge(world, public):
    host = world.person(public=public)
    world.host(host)
    r = client.get(f"/api/profiles/{host['handle']}/badge.svg")
    assert r.status_code == 404
    assert r.headers["content-type"].startswith("image/svg+xml")
    assert _text(r.text) == ["XCELSIOR", "NOT FOUND"]
    assert host["handle"] not in r.text


def test_an_unknown_handle_gets_the_same_badge_as_a_private_one():
    r = client.get("/api/profiles/no-such-handle-anywhere/badge.svg")
    assert r.status_code == 404
    assert _text(r.text) == ["XCELSIOR", "NOT FOUND"]


def test_a_member_without_hosts_gets_a_badge_with_their_handle(world):
    member = world.person(public=True)
    r = client.get(f"/api/profiles/{member['handle']}/badge.svg")
    assert r.status_code == 200
    assert _text(r.text) == ["XCELSIOR", f"@{member['handle'].upper()}"]
