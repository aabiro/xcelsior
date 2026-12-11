"""Adding someone who already has an account invites them; it does not join them."""

from __future__ import annotations

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient

from api import app
from db import UserStore, auth_connection

client = TestClient(app)


@pytest.fixture
def owner_and_member(monkeypatch):
    monkeypatch.setattr("routes.teams._send_team_email", lambda *a, **k: None)
    owner_email = f"team-owner-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    member_email = f"team-member-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    password = "TeamInvite123!"
    for email, name in ((owner_email, "Owner"), (member_email, "Member")):
        reg = client.post(
            "/api/auth/register",
            json={"email": email, "password": password, "name": name},
        )
        assert reg.status_code == 200, reg.text[:300]
    owner = client.post("/api/auth/login", json={"email": owner_email, "password": password})
    assert owner.status_code == 200, owner.text[:300]
    headers = {"Authorization": f"Bearer {owner.json()['access_token']}"}
    client.cookies.clear()
    created = client.post("/api/teams", json={"name": "Invite only"}, headers=headers)
    assert created.status_code == 200, created.text[:300]
    team_id = created.json()["team_id"]
    before = dict(UserStore.get_user(member_email) or {})
    yield {
        "headers": headers,
        "team_id": team_id,
        "owner_email": owner_email,
        "member_email": member_email,
        "team_id_before": before.get("team_id"),
    }
    with auth_connection() as conn:
        conn.execute("DELETE FROM team_invites WHERE team_id = %s", (team_id,))
        conn.execute("DELETE FROM team_members WHERE team_id = %s", (team_id,))
        conn.execute("DELETE FROM teams WHERE team_id = %s", (team_id,))
        conn.execute("DELETE FROM users WHERE email IN (%s, %s)", (owner_email, member_email))


def test_a_known_address_is_invited_and_an_unknown_address_gets_the_same_answer(
    owner_and_member,
):
    headers = owner_and_member["headers"]
    team_id = owner_and_member["team_id"]
    known = client.post(
        f"/api/teams/{team_id}/members",
        json={"email": owner_and_member["member_email"], "role": "member"},
        headers=headers,
    )
    unknown_email = f"nobody-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    unknown = client.post(
        f"/api/teams/{team_id}/members",
        json={"email": unknown_email, "role": "member"},
        headers=headers,
    )
    assert known.status_code == unknown.status_code == 200
    assert known.json()["invited"] is True
    assert unknown.json()["invited"] is True
    assert set(known.json()) == set(unknown.json())
    assert "added to team" not in known.json()["message"]

    after = dict(UserStore.get_user(owner_and_member["member_email"]) or {})
    assert after.get("team_id") == owner_and_member["team_id_before"]
    with auth_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM team_members tm JOIN users u ON u.user_id = tm.user_id "
            "WHERE tm.team_id = %s AND u.email = %s",
            (team_id, owner_and_member["member_email"]),
        ).fetchone()
    assert row is None
