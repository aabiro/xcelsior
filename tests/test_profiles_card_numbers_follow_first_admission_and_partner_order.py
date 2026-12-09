"""The number on a profile card (``N° 0007``, ``N° P-003``) is earned, not chosen.

A host's number is its place among outside host accounts by first admission,
with the founding cohort first, so the first ``FOUNDING_COHORT_SIZE`` numbers
are exactly the Founding badge. Xcelsior's own accounts and accounts that never
had a host admitted have none. A partner's number is the order the partners
were listed (when an admin first made each a partner), not when its profile was
created.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import time

import pytest

import badges
import release_facts
from tests import _profile_world
from tests._track_record_world import World as RecordWorld

pytestmark = pytest.mark.needs_db


@pytest.fixture
def record_world():
    w = RecordWorld(time.time())
    yield w
    w.cleanup()
    badges.clear_cache()


@pytest.fixture
def world(monkeypatch):
    w = _profile_world.World(monkeypatch)
    yield w
    w.cleanup()


def test_hosts_are_numbered_by_first_admission_with_the_founding_cohort_first(
    record_world, monkeypatch
):
    [row] = record_world.sql("SELECT COUNT(*) AS n FROM user_badges WHERE badge_key = 'founding'")
    monkeypatch.setattr(release_facts, "FOUNDING_COHORT_SIZE", int(row["n"]) + 2)
    staff = record_world.person(admin=True)
    first, second, third = record_world.person(), record_world.person(), record_world.person()
    renter = record_world.person()
    for n, person in enumerate((staff, first, second, third)):
        record_world.host(person, admitted_days_ago=40_000 - n)

    cohort = record_world.cursor_call(badges.founding_cohort, fresh=True)
    numbers = record_world.cursor_call(badges.host_numbers, fresh=True)

    assert numbers[first["user_id"]] < numbers[second["user_id"]] < numbers[third["user_id"]]
    assert staff["user_id"] not in numbers and renter["user_id"] not in numbers
    # The cohort holds numbers 1..N, so the badge and the number agree.
    assert sorted(numbers[uid] for uid in cohort) == list(range(1, len(cohort) + 1))
    assert first["user_id"] in cohort and second["user_id"] in cohort
    assert numbers[third["user_id"]] == len(cohort) + 1
    assert sorted(numbers.values()) == list(range(1, len(numbers) + 1))


def test_the_card_prints_a_hosts_number_and_a_renter_gets_none(world, monkeypatch):
    host = world.person(public=True)
    renter = world.person(public=True)
    world.host(host)
    monkeypatch.setattr(badges, "host_numbers", lambda cur, fresh=False: {host["user_id"]: 7})

    got = _profile_world.client.get(f"/api/profiles/{host['handle']}").json()
    assert got["card_number"] == "0007"
    got = _profile_world.client.get(f"/api/profiles/{renter['handle']}").json()
    assert got["card_number"] is None


def test_partners_are_numbered_in_the_order_they_were_listed(world):
    admin = world.person(is_admin=1)
    # The older profile becomes a partner second, so creation order would invert the numbers.
    older_profile = world.person(public=True)
    newer_profile = world.person(public=True)
    for person in (newer_profile, older_profile):
        r = _profile_world.client.put(
            f"/api/admin/profiles/{person['user_id']}/kind",
            json={"kind": "partner"},
            headers=admin["headers"],
        )
        assert r.status_code == 200, r.text
    first = _profile_world.client.get(f"/api/profiles/{newer_profile['handle']}").json()
    second = _profile_world.client.get(f"/api/profiles/{older_profile['handle']}").json()
    a, b = first["card_number"], second["card_number"]
    assert a.startswith("P-") and b.startswith("P-") and len(a) == len(b) == 5
    assert int(a[2:]) < int(b[2:])
