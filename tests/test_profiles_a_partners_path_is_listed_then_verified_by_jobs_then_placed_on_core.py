"""A partner's path (LISTED -> VERIFIED BY JOBS -> CORE) is read from what happened.

Listed is the moment an admin first made the account a partner, recorded once:
made a member and a partner again, it keeps that date and its number. Verified
by jobs is never stored: it is the end of the first completed counted job on a
host the partner owns now. Core is an operator's placement, set and cleared by
a platform admin at a first-party session, audited, and only for a partner a
job has verified. The profile read returns every stage in order, each reached
with its moment or unreached with none, so the page draws three steps and
never a made-up date.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import profiles
from tests._profile_world import World, client

pytestmark = pytest.mark.needs_db

CONTRACT = Path(__file__).resolve().parents[1] / "api/frontend/src/lib/profile-api.ts"


@pytest.fixture
def world(monkeypatch):
    w = World(monkeypatch)
    yield w
    w.cleanup()


def _kind(admin: dict, user_id: str, kind: str):
    return client.put(
        f"/api/admin/profiles/{user_id}/kind", json={"kind": kind}, headers=admin["headers"]
    )


def _core(admin: dict, user_id: str, on: bool = True):
    method = client.put if on else client.delete
    return method(f"/api/admin/profiles/{user_id}/core", headers=admin["headers"])


def _path(person: dict) -> dict[str, str | None]:
    r = client.get(f"/api/profiles/{person['handle']}")
    assert r.status_code == 200, r.text
    profiles.clear_cache()
    return {step["stage"]: step["reached_at"] for step in r.json()["partner"]["path"]}


def _at(iso: str | None) -> datetime:
    assert iso is not None
    return datetime.fromisoformat(iso.replace("Z", "+00:00"))


def _row(world: World, person: dict) -> dict:
    [row] = world.sql(
        "SELECT kind, partner_since, core_since FROM user_profiles WHERE user_id = %(u)s",
        {"u": person["user_id"]},
    )
    return row


def _verified_partner(world: World, admin: dict) -> dict:
    partner = world.person(public=True)
    assert _kind(admin, partner["user_id"], "partner").status_code == 200
    world.job(world.person(), world.host(partner), ended_ago=timedelta(days=2))
    return partner


def test_the_listed_date_is_recorded_the_first_time_an_account_becomes_a_partner(world):
    admin = world.person(is_admin=1)
    partner = world.person(public=True)
    before = datetime.now(timezone.utc)
    assert _kind(admin, partner["user_id"], "partner").status_code == 200
    listed = _row(world, partner)["partner_since"]
    assert before - timedelta(seconds=5) <= listed <= datetime.now(timezone.utc)

    assert _kind(admin, partner["user_id"], "member").status_code == 200
    assert _row(world, partner)["partner_since"] == listed
    assert _kind(admin, partner["user_id"], "partner").status_code == 200
    assert _row(world, partner)["partner_since"] == listed
    assert _at(_path(partner)["listed"]) == listed


def test_a_new_partner_has_reached_only_its_listed_step(world):
    admin = world.person(is_admin=1)
    partner = world.person(public=True)
    assert _kind(admin, partner["user_id"], "partner").status_code == 200

    r = client.get(f"/api/profiles/{partner['handle']}")
    path = r.json()["partner"]["path"]
    assert [step["stage"] for step in path] == ["listed", "verified", "core"]
    assert path[0]["reached_at"] is not None
    assert path[1]["reached_at"] is None and path[2]["reached_at"] is None


def test_verified_by_jobs_is_when_the_first_completed_counted_job_on_an_owned_host_ended(world):
    admin = world.person(is_admin=1)
    partner = world.person(public=True)
    assert _kind(admin, partner["user_id"], "partner").status_code == 200
    host_id = world.host(partner)
    renter = world.person()

    world.job(renter, host_id, ended_ago=timedelta(days=3))
    world.job(renter, host_id, ended_ago=timedelta(days=5))
    # Earlier, and none of them verifies anything:
    world.job(renter, host_id, ended_ago=timedelta(days=9), seconds=300)  # under ten minutes
    world.job(renter, host_id, ended_ago=timedelta(days=8), counted=False)  # not a renter's
    dropped = world.job(renter, host_id, ended_ago=timedelta(days=7), counted=False)
    ended = datetime.now(timezone.utc) - timedelta(days=7)
    world.fake.jobs[partner["user_id"]].append(
        SimpleNamespace(
            job_id=dropped,
            host_id=host_id,
            renter=renter["customer_id"],
            started=ended.timestamp() - 3600,
            ended=ended.timestamp(),
            run_seconds=3600.0,
            outcome="drop",
        )
    )

    verified = _at(_path(partner)["verified"])
    first = datetime.now(timezone.utc) - timedelta(days=5)
    assert abs((verified - first).total_seconds()) < 60


def test_a_job_on_a_host_the_partner_no_longer_owns_does_not_verify_it(world):
    admin = world.person(is_admin=1)
    partner = world.person(public=True)
    other = world.person()
    assert _kind(admin, partner["user_id"], "partner").status_code == 200
    host_id = world.host(partner)
    world.job(world.person(), host_id)
    assert _path(partner)["verified"] is not None

    world.sql(
        "UPDATE hosts SET owner_user_id = %(o)s WHERE host_id = %(h)s",
        {"o": other["user_id"], "h": host_id},
    )
    assert _path(partner)["verified"] is None


def test_an_admin_places_a_verified_partner_on_core_and_takes_it_off(world):
    from events import get_event_store

    admin = world.person(is_admin=1)
    partner = _verified_partner(world, admin)

    r = _core(admin, partner["user_id"])
    assert r.status_code == 200, r.text
    placed = r.json()["core_since"]
    assert r.json() == {"ok": True, "user_id": partner["user_id"], "core_since": placed}
    assert _at(placed) == _row(world, partner)["core_since"]
    path = _path(partner)
    assert path["core"] == placed and path["verified"] is not None

    # Placing it again keeps the first date.
    assert _core(admin, partner["user_id"]).json()["core_since"] == placed

    r = _core(admin, partner["user_id"], on=False)
    assert r.status_code == 200, r.text
    assert r.json()["core_since"] is None
    assert _row(world, partner)["core_since"] is None
    assert _path(partner)["core"] is None

    events = [
        e
        for e in get_event_store().get_entity_history("user", partner["user_id"])
        if e.event_type == "admin.profile_core"
    ]
    assert [e.data for e in events] == [
        {"before": None, "after": placed},
        {"before": placed, "after": placed},
        {"before": placed, "after": None},
    ]
    assert all(e.actor == f"user:{admin['user_id']}" for e in events)


def test_a_non_admin_cannot_place_a_partner_on_core_or_take_it_off(world):
    admin = world.person(is_admin=1)
    partner = _verified_partner(world, admin)
    member = world.person()

    assert _core(member, partner["user_id"]).status_code == 403
    assert _core(partner, partner["user_id"]).status_code == 403
    assert _row(world, partner)["core_since"] is None

    assert _core(admin, partner["user_id"]).status_code == 200
    assert _core(member, partner["user_id"], on=False).status_code == 403
    assert _row(world, partner)["core_since"] is not None
    assert client.put(f"/api/admin/profiles/{partner['user_id']}/core").status_code == 401


@pytest.mark.parametrize(
    "credential",
    [
        {"auth_type": "oauth_access_token", "client_id": "a-connector"},
        {"auth_type": "agent_api_key"},
        {"auth_type": "client_credentials", "grant_type": "client_credentials"},
    ],
)
def test_an_admins_agent_credential_cannot_place_a_partner_on_core(world, monkeypatch, credential):
    import routes._deps as deps

    admin = world.person(is_admin=1)
    partner = _verified_partner(world, admin)
    principal = {"user_id": admin["user_id"], "email": admin["email"], "is_admin": 1, **credential}
    monkeypatch.setattr(deps, "_get_current_user", lambda request: principal)

    assert client.put(f"/api/admin/profiles/{partner['user_id']}/core").status_code == 403
    assert _row(world, partner)["core_since"] is None


def test_only_a_partner_a_job_has_verified_goes_on_core(world):
    admin = world.person(is_admin=1)
    member = world.person(public=True)
    r = _core(admin, member["user_id"])
    assert r.status_code == 409 and r.json()["error"]["code"] == "not_a_partner"

    partner = world.person(public=True)
    assert _kind(admin, partner["user_id"], "partner").status_code == 200
    world.host(partner)
    r = _core(admin, partner["user_id"])
    assert r.status_code == 409 and r.json()["error"]["code"] == "not_verified"
    assert _row(world, partner)["core_since"] is None

    assert _core(admin, "u-prof-nobody").status_code == 404


def test_making_a_core_partner_a_member_takes_it_off_core_and_keeps_its_listed_date(world):
    admin = world.person(is_admin=1)
    partner = _verified_partner(world, admin)
    assert _core(admin, partner["user_id"]).status_code == 200
    listed = _row(world, partner)["partner_since"]

    assert _kind(admin, partner["user_id"], "member").status_code == 200
    row = _row(world, partner)
    assert row["core_since"] is None and row["partner_since"] == listed

    assert _kind(admin, partner["user_id"], "partner").status_code == 200
    path = _path(partner)
    assert path["core"] is None and _at(path["listed"]) == listed


def test_the_database_refuses_a_partner_without_a_listed_date_or_a_member_on_core(world):
    import psycopg

    member = world.person(public=True)
    for change in (
        "UPDATE user_profiles SET kind = 'partner' WHERE user_id = %(u)s",
        "UPDATE user_profiles SET core_since = now() WHERE user_id = %(u)s",
    ):
        with pytest.raises(psycopg.errors.CheckViolation):
            world.sql(change, {"u": member["user_id"]})


def test_the_stages_are_the_ones_the_page_draws():
    text = CONTRACT.read_text(encoding="utf-8")
    match = re.search(r"^export type PartnerStage = (.+);$", text, re.M)
    assert match, "PartnerStage is not in profile-api.ts"
    assert tuple(re.findall(r'"(\w+)"', match.group(1))) == profiles.PARTNER_STAGES
