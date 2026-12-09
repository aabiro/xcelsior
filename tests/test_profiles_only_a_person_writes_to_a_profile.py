"""Only the person, at a first-party session, writes to a profile.

A card edit, a star, a review, a reply and a partner's facts are said in
public in someone's name, and no agent tool previews any of them. So a
third-party connector token, an agent key or a machine credential is refused,
however faithfully it relays the person's intent; reading stays open.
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


AGENTS = {
    "connector": {"auth_type": "oauth_access_token", "client_id": "a-connector"},
    "agent_key": {"auth_type": "agent_api_key"},
    "machine": {"auth_type": "client_credentials", "grant_type": "client_credentials"},
}


@pytest.mark.parametrize("kind", sorted(AGENTS))
def test_an_agent_credential_cannot_write_to_a_profile(world, monkeypatch, kind):
    import routes._deps as deps

    host = world.person(public=True)
    host_id = world.host(host)
    renter = world.person(public=True)
    job = world.job(renter, host_id)
    principal = {"user_id": renter["user_id"], "email": renter["email"], **AGENTS[kind]}
    monkeypatch.setattr(deps, "_get_current_user", lambda request: principal)

    writes = [
        ("PATCH", "/api/profiles/me", {"tagline": "Written by an agent"}),
        ("PUT", f"/api/profiles/{host['handle']}/star", None),
        ("DELETE", f"/api/profiles/{host['handle']}/star", None),
        ("POST", f"/api/profiles/{host['handle']}/reviews", {"job_id": job, "stars": 5}),
        ("PUT", "/api/profiles/me/reviews/1/reply", {"reply": "Thanks"}),
        ("PUT", "/api/profiles/me/partner/facts", {"facts": []}),
    ]
    for method, path, body in writes:
        r = client.request(method, path, json=body)
        assert r.status_code == 403, (method, path, r.status_code, r.text)

    assert world.sql("SELECT 1 FROM host_reviews WHERE job_id = %(j)s", {"j": job}) == []
    assert (
        world.sql(
            "SELECT 1 FROM user_profiles WHERE user_id = %(u)s AND tagline <> ''",
            {"u": renter["user_id"]},
        )
        == []
    )
    assert client.get(f"/api/profiles/{host['handle']}").status_code == 200


def test_a_connector_is_told_a_person_is_required(world, monkeypatch):
    import routes._deps as deps

    me = world.person()
    principal = {"user_id": me["user_id"], "email": me["email"], **AGENTS["connector"]}
    monkeypatch.setattr(deps, "_get_current_user", lambda request: principal)
    r = client.patch("/api/profiles/me", json={"tagline": "x"})
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "person_required"
