"""A signed-in account reaches only its own consent records and privacy configuration.

The v1 privacy routes took ``entity_id`` and ``org_id`` from the request and
used them as given: any account could read, record and revoke another
account's consent, and read or overwrite another organisation's privacy
configuration (its privacy officer included). The synthetic monitor's exposure
sweep found it on production on 2026-12-06, when an id belonging to nobody
answered 200. Each test here signs in as two real, non-admin accounts.
"""

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def _account() -> tuple[dict, dict]:
    email = f"privown-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    client.post(
        "/api/auth/register", json={"email": email, "password": "StrongPass123!", "name": "Own"}
    )
    login = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text
    body = login.json()
    return body["user"], {"Authorization": f"Bearer {body['access_token']}"}


@pytest.fixture(scope="module")
def owner():
    return _account()


@pytest.fixture(scope="module")
def stranger():
    return _account()


def _subject(user: dict) -> str:
    return user.get("customer_id") or user["user_id"]


def test_an_account_records_reads_and_revokes_its_own_consent(owner):
    user, headers = owner
    me = _subject(user)
    recorded = client.post(
        "/api/privacy/consent",
        json={"entity_id": me, "consent_type": "telemetry"},
        headers=headers,
    )
    assert recorded.status_code == 200, recorded.text
    read = client.get(f"/api/privacy/consent/{me}", headers=headers)
    assert read.status_code == 200
    assert [c["consent_type"] for c in read.json()["consents"]] == ["telemetry"]
    revoked = client.delete(f"/api/privacy/consent/{me}/telemetry", headers=headers)
    assert revoked.status_code == 200


def test_another_account_cannot_read_record_or_revoke_that_consent(owner, stranger):
    victim = _subject(owner[0])
    _, headers = stranger
    assert client.get(f"/api/privacy/consent/{victim}", headers=headers).status_code == 403
    forged = client.post(
        "/api/privacy/consent",
        json={"entity_id": victim, "consent_type": "profiling"},
        headers=headers,
    )
    assert forged.status_code == 403
    assert (
        client.delete(f"/api/privacy/consent/{victim}/telemetry", headers=headers).status_code
        == 403
    )
    # Nothing was recorded on the victim's behalf.
    own = client.get(f"/api/privacy/consent/{victim}", headers=owner[1]).json()["consents"]
    assert "profiling" not in [c["consent_type"] for c in own]


def test_an_organisations_privacy_configuration_is_its_own(owner, stranger):
    org = _subject(owner[0])
    config = {"org_id": org, "privacy_level": "strict", "privacy_officer_name": "Officer"}
    assert client.post("/api/privacy/config", json=config, headers=owner[1]).status_code == 200
    assert client.get(f"/api/privacy/config/{org}", headers=owner[1]).status_code == 200

    hijack = config | {"privacy_officer_name": "Attacker", "privacy_level": "permissive"}
    assert client.post("/api/privacy/config", json=hijack, headers=stranger[1]).status_code == 403
    assert client.get(f"/api/privacy/config/{org}", headers=stranger[1]).status_code == 403
    kept = client.get(f"/api/privacy/config/{org}", headers=owner[1]).json()
    assert kept.get("privacy_officer_name") == "Officer"


def test_an_id_that_belongs_to_nobody_is_refused(stranger):
    _, headers = stranger
    nobody = "00000000-0000-4000-8000-000000000000"
    assert client.get(f"/api/privacy/consent/{nobody}", headers=headers).status_code == 403
    assert client.get(f"/api/privacy/config/{nobody}", headers=headers).status_code == 403


def test_only_a_team_admin_changes_the_teams_privacy_configuration():
    admin_user, admin_headers = _account()
    viewer_user, _ = _account()
    team = client.post(
        "/api/teams",
        json={"name": f"Privacy {uuid.uuid4().hex[:6]}", "plan": "free"},
        headers=admin_headers,
    )
    assert team.status_code == 200, team.text[:300]
    team_id = team.json()["team_id"]
    # Adding a member sends an invitation; seat the viewer directly, as an
    # accepted invitation would.
    from db import UserStore

    assert UserStore.add_team_member(team_id, viewer_user["email"], "viewer")
    # Membership changes the workspace; sign in again so each token carries it.
    relogin = {}
    for who in (admin_user, viewer_user):
        login = client.post(
            "/api/auth/login", json={"email": who["email"], "password": "StrongPass123!"}
        )
        assert login.status_code == 200, login.text[:300]
        relogin[who["email"]] = {"Authorization": f"Bearer {login.json()['access_token']}"}
    admin_headers = relogin[admin_user["email"]]
    viewer_headers = relogin[viewer_user["email"]]
    for headers in (admin_headers, viewer_headers):
        active = client.patch("/api/teams/active", json={"team_id": team_id}, headers=headers)
        assert active.status_code == 200, active.text[:300]

    config = {"org_id": team_id, "privacy_level": "strict", "privacy_officer_name": "Officer"}
    saved = client.post("/api/privacy/config", json=config, headers=admin_headers)
    assert saved.status_code == 200, saved.text[:300]

    hijack = config | {"privacy_officer_name": "Viewer", "privacy_level": "permissive"}
    refused = client.post("/api/privacy/config", json=hijack, headers=viewer_headers)
    assert refused.status_code == 403, refused.text[:300]
    read = client.get(f"/api/privacy/config/{team_id}", headers=viewer_headers)
    assert read.status_code == 200, read.text[:300]
    assert read.json().get("privacy_officer_name") == "Officer"
