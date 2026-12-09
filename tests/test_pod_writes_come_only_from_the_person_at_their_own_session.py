"""The pod rack, the pause switch and free-GPU notices are written only by a person.

Pausing a GPU stops it earning and resuming offers it for rent again; the rack
is drawn on a public profile; a notice request is a standing instruction in
someone's name. No agent tool previews any of these, so a third-party
connector token (whatever scopes it carries) is refused, as on every other
profile write, and nothing it asked for is recorded. The person's own session
still does all of it.
"""

from __future__ import annotations

import pytest

from tests._db_helpers import postgres_is_reachable

pytestmark = [
    pytest.mark.needs_db,
    pytest.mark.skipif(not postgres_is_reachable(), reason="needs PostgreSQL"),
]

CONNECTORS = {
    "third_party": {"auth_type": "oauth_access_token", "client_id": "a-connector"},
    "third_party_with_scopes": {
        "auth_type": "oauth_access_token",
        "client_id": "a-connector",
        "scopes": ["openid", "profile"],
    },
}


@pytest.fixture
def world():
    from tests._pod_people import World

    import pod

    pod.clear_cache()
    w = World()
    yield w
    w.clean()
    pod.clear_cache()


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from api import app

    return TestClient(app)


def _count(sql: str, *params) -> int:
    from tests._pod_people import pool

    with pool().connection() as conn:
        return int(conn.execute(sql, params).fetchone()[0])


@pytest.mark.parametrize("kind", sorted(CONNECTORS))
def test_a_connector_token_cannot_rack_pause_resume_or_ask_for_notices(
    world, client, monkeypatch, kind
):
    import routes._deps as deps

    owner = world.person(public=True)
    _, gpus = world.host(owner)
    renter = world.person(public=True)

    def act_as(person):
        principal = {"user_id": person["user_id"], "email": person["email"], **CONNECTORS[kind]}
        monkeypatch.setattr(deps, "_get_current_user", lambda request: principal)

    act_as(owner)
    writes = [
        ("PUT", "/api/profiles/me/rack", {"bays": [gpus[0], gpus[1]]}),
        ("PUT", f"/api/profiles/me/gpus/{gpus[0]}/pause", None),
        ("DELETE", f"/api/profiles/me/gpus/{gpus[0]}/pause", None),
    ]
    for method, path, body in writes:
        r = client.request(method, path, json=body)
        assert r.status_code == 403, (method, path, r.status_code, r.text)
    assert _count("SELECT count(*) FROM gpu_rack_bays WHERE user_id=%s", owner["user_id"]) == 0
    assert _count("SELECT count(*) FROM gpu_rent_pauses WHERE paused_by=%s", owner["user_id"]) == 0

    world.rack(owner, {0: gpus[0]})
    act_as(renter)
    for method in ("PUT", "DELETE"):
        r = client.request(method, f"/api/profiles/{owner['handle']}/gpus/{gpus[0]}/notify")
        assert r.status_code == 403, (method, r.status_code, r.text)
    assert _count("SELECT count(*) FROM gpu_free_alerts WHERE user_id=%s", renter["user_id"]) == 0


def test_the_owner_at_their_own_session_still_racks_and_pauses(world, client):
    owner = world.person(public=True)
    _, gpus = world.host(owner)
    r = client.put(
        "/api/profiles/me/rack", json={"bays": [gpus[0], gpus[1]]}, headers=owner["headers"]
    )
    assert r.status_code == 200, r.text
    r = client.put(f"/api/profiles/me/gpus/{gpus[0]}/pause", headers=owner["headers"])
    assert r.status_code == 200, r.text
