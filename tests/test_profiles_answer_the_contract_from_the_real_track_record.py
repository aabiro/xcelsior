"""Every profile read answers the shape ``profile-api.ts`` promises, from the real track record.

The other profile tests stand in for ``hosts/track_record.py`` so each states
its own facts. This one does not: it reads a host's profile through the real
module and checks each payload's keys against the TypeScript interface the
frontend compiles against, so a field added or dropped on either side fails
here rather than as an ``undefined`` on the page.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tests._profile_world import World, client

pytestmark = pytest.mark.needs_db

CONTRACT = Path(__file__).resolve().parents[1] / "api/frontend/src/lib/profile-api.ts"


def fields(interface: str) -> set[str]:
    """The top-level field names of one exported interface in the contract."""
    text = CONTRACT.read_text(encoding="utf-8")
    match = re.search(rf"^export interface {interface} \{{\n(.*?)^\}}", text, re.M | re.S)
    assert match, f"{interface} is not in {CONTRACT.name}"
    return set(re.findall(r"^  (\w+)\??:", match.group(1), re.M))


@pytest.fixture
def world(monkeypatch):
    w = World(monkeypatch, real_track_record=True)
    yield w
    w.cleanup()


@pytest.fixture
def host(world):
    host = world.person(public=True, name="Real Record Host")
    host_id = world.host(host, gpu_model="RTX 4090")
    renter = world.person(public=True)
    world.job(renter, host_id)
    world.job(renter, host_id)
    return host


def test_the_contract_parser_reads_fields():
    assert {"handle", "stats", "title", "partner"} <= fields("PublicProfile")


def test_a_public_profile_has_every_contract_field_and_no_other(host):
    r = client.get(f"/api/profiles/{host['handle']}")
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == fields("PublicProfile")
    assert body["host"] is not None
    assert set(body["host"]) == fields("HostStatus")
    if body["stats"] is not None:
        assert set(body["stats"]) == fields("ProfileStats")
    assert set(body["facts"]) == fields("ProfileFacts")
    assert body["stats"] is None or body["stats"]["earned_micros"] is None


def test_my_profile_has_every_contract_field(host):
    r = client.get("/api/profiles/me", headers=host["headers"])
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == fields("MyProfile")
    assert set(body["profile"]) == fields("PublicProfile")


def test_the_record_reviews_and_regulars_have_every_contract_field(host):
    handle = host["handle"]
    for path, interface in (
        ("record", "ProfileRecord"),
        ("reviews", "ReviewsPage"),
        ("regulars", "Regulars"),
    ):
        r = client.get(f"/api/profiles/{handle}/{path}")
        assert r.status_code == 200, (path, r.text)
        assert set(r.json()) == fields(interface), path


def test_a_partner_section_has_every_contract_field_and_its_path_reads_the_real_record(world, host):
    admin = world.person(is_admin=1)
    r = client.put(
        f"/api/admin/profiles/{host['user_id']}/kind",
        json={"kind": "partner"},
        headers=admin["headers"],
    )
    assert r.status_code == 200, r.text
    partner = client.get(f"/api/profiles/{host['handle']}").json()["partner"]
    assert set(partner) == fields("PartnerSection")
    assert [set(step) for step in partner["path"]] == [fields("PartnerStep")] * 3
    reached = {step["stage"]: step["reached_at"] for step in partner["path"]}
    # The host fixture's renter jobs completed a day ago and ran an hour each.
    verified = datetime.fromisoformat(reached["verified"].replace("Z", "+00:00"))
    assert abs((datetime.now(timezone.utc) - timedelta(days=1) - verified).total_seconds()) < 60
    assert reached["listed"] is not None and reached["core"] is None


def test_the_badge_reads_the_real_record(host):
    r = client.get(f"/api/profiles/{host['handle']}/badge.svg")
    assert r.status_code == 200
    assert "RTX 4090" in r.text
