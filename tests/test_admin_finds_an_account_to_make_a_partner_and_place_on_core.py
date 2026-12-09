"""An admin finds an account and sees which partner action is open.

Making an account a partner and placing it in core capacity need a platform
admin at a first-party session, so only a page can call them. The page reads
``GET /api/admin/profiles``: with no query, every partner; with ``q``, the one
account an id, an email or a handle names. Each account carries the dates its
partner path reached, so the page offers "make partner" to a member, "place in
core capacity" only to a partner a job has verified, and "take off" to one
already placed.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from tests._profile_world import World, client

pytestmark = pytest.mark.needs_db


@pytest.fixture
def world(monkeypatch):
    w = World(monkeypatch)
    yield w
    w.cleanup()


def _find(admin: dict, q: str | None = None):
    params = {"q": q} if q is not None else {}
    return client.get("/api/admin/profiles", params=params, headers=admin["headers"])


def test_an_admin_finds_one_account_by_id_email_or_handle(world):
    admin = world.person(is_admin=1)
    person = world.person(name="Kestrel Ops")

    for q in (person["user_id"], person["email"].upper(), person["handle"], f"@{person['handle']}"):
        r = _find(admin, q)
        assert r.status_code == 200, r.text
        [account] = r.json()["accounts"]
        assert account == {
            "user_id": person["user_id"],
            "email": person["email"],
            "name": "Kestrel Ops",
            "handle": person["handle"],
            "kind": "member",
            "hosts": 0,
            "listed_at": None,
            "verified_at": None,
            "core_at": None,
        }
    assert _find(admin, "nobody-at-all@example.com").json() == {"accounts": []}


def test_the_partner_list_shows_each_partners_path_so_the_open_action_is_clear(world):
    admin = world.person(is_admin=1)
    listed = world.person()
    verified = world.person()
    for partner in (listed, verified):
        r = client.put(
            f"/api/admin/profiles/{partner['user_id']}/kind",
            json={"kind": "partner"},
            headers=admin["headers"],
        )
        assert r.status_code == 200, r.text
    world.job(world.person(), world.host(verified), ended_ago=timedelta(days=2))
    assert (
        client.put(
            f"/api/admin/profiles/{verified['user_id']}/core", headers=admin["headers"]
        ).status_code
        == 200
    )

    r = _find(admin)
    assert r.status_code == 200, r.text
    accounts = {a["user_id"]: a for a in r.json()["accounts"]}
    assert accounts[listed["user_id"]]["kind"] == "partner"
    assert accounts[listed["user_id"]]["listed_at"] is not None
    assert accounts[listed["user_id"]]["verified_at"] is None
    assert accounts[verified["user_id"]]["verified_at"] is not None
    assert accounts[verified["user_id"]]["core_at"] is not None
    assert accounts[verified["user_id"]]["hosts"] == 1
    assert admin["user_id"] not in accounts, "a member is not listed as a partner"


def test_only_an_admin_at_a_first_party_session_can_look(world, monkeypatch):
    import routes._deps as deps

    admin = world.person(is_admin=1)
    member = world.person()
    assert _find(member).status_code == 403
    assert client.get("/api/admin/profiles").status_code == 401

    principal = {
        "user_id": admin["user_id"],
        "email": admin["email"],
        "is_admin": 1,
        "auth_type": "agent_api_key",
    }
    monkeypatch.setattr(deps, "_get_current_user", lambda request: principal)
    assert client.get("/api/admin/profiles").status_code == 403
