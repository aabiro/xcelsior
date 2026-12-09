"""Only an admin makes an account a partner, and only a partner declares facts.

The switch is audited like every other admin action on an account. A
partner's declared facts replace each other as a set, at most 24, each key
once; the public profile shows them apart from what jobs observed, with the
team members who have public profiles.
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


def _kind(admin: dict, user_id: str, kind: str):
    return client.put(
        f"/api/admin/profiles/{user_id}/kind", json={"kind": kind}, headers=admin["headers"]
    )


def _facts(person: dict, facts: list[dict]):
    return client.put(
        "/api/profiles/me/partner/facts", json={"facts": facts}, headers=person["headers"]
    )


def test_a_member_cannot_declare_facts(world):
    member = world.person(public=True)
    r = _facts(member, [{"key": "datacenter", "value": "Tier III"}])
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "partner_only"


def test_only_an_admin_changes_a_profiles_kind(world):
    member = world.person()
    target = world.person()
    r = _kind(member, target["user_id"], "partner")
    assert r.status_code == 403
    rows = world.sql(
        "SELECT kind FROM user_profiles WHERE user_id = %(u)s", {"u": target["user_id"]}
    )
    assert rows == []


def test_an_admin_makes_a_partner_and_the_change_is_audited(world):
    from events import get_event_store

    admin = world.person(is_admin=1)
    target = world.person(public=True)
    r = _kind(admin, target["user_id"], "partner")
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "user_id": target["user_id"], "kind": "partner"}
    assert client.get(f"/api/profiles/{target['handle']}").json()["kind"] == "partner"
    events = [
        e
        for e in get_event_store().get_entity_history("user", target["user_id"])
        if e.event_type == "admin.profile_kind"
    ]
    assert len(events) == 1
    assert events[0].actor == f"user:{admin['user_id']}"
    assert events[0].data == {"before": "member", "after": "partner"}


@pytest.mark.parametrize(
    "credential",
    [
        {"auth_type": "oauth_access_token", "client_id": "a-connector"},
        {"auth_type": "agent_api_key"},
        {"auth_type": "client_credentials", "grant_type": "client_credentials"},
    ],
)
def test_an_admins_agent_credential_cannot_change_a_profiles_kind(world, monkeypatch, credential):
    import routes._deps as deps

    admin = world.person(is_admin=1)
    target = world.person(public=True)
    principal = {"user_id": admin["user_id"], "email": admin["email"], "is_admin": 1, **credential}
    monkeypatch.setattr(deps, "_get_current_user", lambda request: principal)

    r = client.put(f"/api/admin/profiles/{target['user_id']}/kind", json={"kind": "partner"})
    assert r.status_code == 403
    rows = world.sql(
        "SELECT kind FROM user_profiles WHERE user_id = %(u)s", {"u": target["user_id"]}
    )
    assert rows == [] or rows[0]["kind"] == "member"


def test_an_unknown_kind_or_account_is_refused(world):
    admin = world.person(is_admin=1)
    target = world.person()
    assert _kind(admin, target["user_id"], "sponsor").status_code == 422
    assert _kind(admin, "u-prof-nobody", "partner").status_code == 404


def test_a_partner_declares_facts_that_replace_each_other(world):
    admin = world.person(is_admin=1)
    partner = world.person(public=True)
    assert _kind(admin, partner["user_id"], "partner").status_code == 200
    r = _facts(
        partner,
        [{"key": "datacenter", "value": "Tier III"}, {"key": "power", "value": "Hydro"}],
    )
    assert r.status_code == 200, r.text
    r = _facts(partner, [{"key": "power", "value": "  Hydro and wind  "}])
    assert r.json() == {"declared": [{"key": "power", "value": "Hydro and wind"}]}
    shown = client.get(f"/api/profiles/{partner['handle']}").json()["partner"]
    assert shown["declared"] == [{"key": "power", "value": "Hydro and wind"}]
    assert set(shown["observed"]) == {
        "hosts",
        "gpus",
        "gpus_verified",
        "uptime_30d_pct",
        "job_success_pct",
        "hours_served",
    }


@pytest.mark.parametrize(
    ("facts", "code"),
    [
        ([{"key": f"k{i:02d}", "value": "v"} for i in range(25)], "too_many_facts"),
        ([{"key": "Bad Key", "value": "v"}], "invalid_fact_key"),
        ([{"key": "ok", "value": "   "}], "invalid_fact_value"),
        ([{"key": "ok", "value": "x" * 201}], "invalid_fact_value"),
        ([{"key": "ok", "value": "a"}, {"key": "ok", "value": "b"}], "duplicate_fact_key"),
    ],
)
def test_partner_facts_have_limits(world, facts, code):
    admin = world.person(is_admin=1)
    partner = world.person()
    assert _kind(admin, partner["user_id"], "partner").status_code == 200
    r = _facts(partner, facts)
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == code


def test_a_partners_team_shows_only_members_with_public_profiles(world):
    admin = world.person(is_admin=1)
    partner = world.person(public=True)
    shown = world.person(public=True, name="Shown Member")
    hidden = world.person(public=False, name="Hidden Member")
    world.team(partner, (shown, "admin"), (hidden, "member"))
    assert _kind(admin, partner["user_id"], "partner").status_code == 200
    team = client.get(f"/api/profiles/{partner['handle']}").json()["partner"]["team"]
    assert team == [
        {
            "handle": shown["handle"],
            "display_name": "Shown Member",
            "avatar_url": None,
            "role": "admin",
        }
    ]


def test_a_member_profile_has_no_partner_section(world):
    member = world.person(public=True)
    assert client.get(f"/api/profiles/{member['handle']}").json()["partner"] is None
