"""Smoke coverage for routes/teams.py (UNTESTED_ENDPOINTS.md)."""

import os
import secrets
import time
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient

from api import app
from db import UserStore

client = TestClient(app)


def _login(email: str, password: str = "StrongPass123!") -> dict:
    client.post(
        "/api/auth/register",
        json={"email": email, "password": password, "name": "Team Cov"},
    )
    UserStore.update_user(email, {"email_verified": 1})
    login = client.post("/api/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


@pytest.fixture
def team_ctx():
    leader_email = f"teamlead-{uuid.uuid4().hex[:10]}@xcelsior.ca".lower()
    leader_headers = _login(leader_email)
    cr = client.post(
        "/api/teams",
        json={"name": f"Cov Team {uuid.uuid4().hex[:6]}", "plan": "free"},
        headers=leader_headers,
    )
    assert cr.status_code == 200
    team_id = cr.json()["team_id"]
    return {"leader_email": leader_email, "leader_headers": leader_headers, "team_id": team_id}


def test_teams_invite_pending_user_missing(team_ctx):
    token = secrets.token_urlsafe(32)
    pending_email = f"pending-{uuid.uuid4().hex[:10]}@xcelsior.ca".lower()
    UserStore.create_team_invite(
        {
            "token": token,
            "team_id": team_ctx["team_id"],
            "email": pending_email,
            "role": "member",
            "invited_by": team_ctx["leader_email"],
            "created_at": time.time(),
            "expires_at": time.time() + 86400,
        }
    )
    r = client.get(f"/api/teams/invite/{token}")
    assert r.status_code == 200
    assert r.json().get("ok") is True
    assert r.json().get("pending") is True
    assert r.json().get("email") == pending_email.lower()


def test_teams_invite_accept_existing_user(team_ctx):
    invitee_email = f"invitee-{uuid.uuid4().hex[:10]}@xcelsior.ca".lower()
    invitee_headers = _login(invitee_email)
    token = secrets.token_urlsafe(32)
    UserStore.create_team_invite(
        {
            "token": token,
            "team_id": team_ctx["team_id"],
            "email": invitee_email,
            "role": "viewer",
            "invited_by": team_ctx["leader_email"],
            "created_at": time.time(),
            "expires_at": time.time() + 86400,
        }
    )
    # A GET must not join anyone. It used to: if the invited address already
    # had an account, merely fetching this URL added them to the team and
    # consumed the single-use token — so a link preview or a corporate mail
    # scanner accepted the invitation before the invitee saw it, and they were
    # then told "Invitation Not Found". This assertion encoded that behaviour;
    # it now pins the opposite.
    r = client.get(f"/api/teams/invite/{token}")
    assert r.status_code == 200
    body = r.json()
    assert body.get("ok") is True
    assert body.get("pending") is True, f"the preview accepted the invite: {body}"
    assert body.get("accepted") is not True
    assert body.get("account_exists") is True

    # Still unaccepted, so the POST below is what actually joins.
    r_again = client.get(f"/api/teams/invite/{token}")
    assert r_again.status_code == 200, "the preview consumed the single-use token"

    accept = client.post(f"/api/teams/invite/{token}/accept", headers=invitee_headers)
    assert accept.status_code == 200, accept.text[:300]

    r3 = client.get(
        f"/api/teams/{team_ctx['team_id']}",
        headers=team_ctx["leader_headers"],
    )
    assert r3.status_code == 200
    emails = {m["email"].lower() for m in r3.json().get("members", [])}
    assert invitee_email in emails


def test_teams_invite_accept_authenticated(team_ctx):
    invitee_email = f"accept-{uuid.uuid4().hex[:10]}@xcelsior.ca".lower()
    invitee_headers = _login(invitee_email)
    token = secrets.token_urlsafe(32)
    UserStore.create_team_invite(
        {
            "token": token,
            "team_id": team_ctx["team_id"],
            "email": invitee_email,
            "role": "member",
            "invited_by": team_ctx["leader_email"],
            "created_at": time.time(),
            "expires_at": time.time() + 86400,
        }
    )
    r = client.post(
        f"/api/teams/invite/{token}/accept",
        headers=invitee_headers,
    )
    assert r.status_code == 200
    assert r.json().get("ok") is True
    assert r.json().get("accepted") is True


def test_teams_switch_active_team(team_ctx):
    second_email = f"member2-{uuid.uuid4().hex[:10]}@xcelsior.ca".lower()
    second_headers = _login(second_email)
    team_b = client.post(
        "/api/teams",
        json={"name": f"Second Team {uuid.uuid4().hex[:6]}", "plan": "free"},
        headers=second_headers,
    )
    assert team_b.status_code == 200
    team_b_id = team_b.json()["team_id"]

    me = client.get("/api/teams/me", headers=second_headers)
    assert me.status_code == 200
    assert me.json().get("active_team_id") == team_b_id

    switch = client.patch(
        "/api/teams/active",
        json={"team_id": team_ctx["team_id"]},
        headers=second_headers,
    )
    assert switch.status_code == 403

    leader_invite = client.post(
        f"/api/teams/{team_ctx['team_id']}/members",
        json={"email": second_email, "role": "member"},
        headers=team_ctx["leader_headers"],
    )
    assert leader_invite.status_code == 200
    assert leader_invite.json().get("invited") is True
    pending = [
        row
        for row in UserStore.get_pending_invites_for_email(second_email)
        if row["team_id"] == team_ctx["team_id"]
    ]
    assert len(pending) == 1, pending
    accepted = client.post(
        f"/api/teams/invite/{pending[0]['token']}/accept",
        headers=second_headers,
    )
    assert accepted.status_code == 200, accepted.text[:300]

    switch_ok = client.patch(
        "/api/teams/active",
        json={"team_id": team_ctx["team_id"]},
        headers=second_headers,
    )
    assert switch_ok.status_code == 200
    assert switch_ok.json().get("active_team_id") == team_ctx["team_id"]

    personal = client.patch(
        "/api/teams/active",
        json={"team_id": None},
        headers=second_headers,
    )
    assert personal.status_code == 200
    assert personal.json().get("active_team_id") is None

    user_row = UserStore.get_user(second_email)
    assert user_row.get("team_id") in (None, "")


def test_teams_invite_accept_wrong_email_forbidden(team_ctx):
    token = secrets.token_urlsafe(32)
    UserStore.create_team_invite(
        {
            "token": token,
            "team_id": team_ctx["team_id"],
            "email": f"target-{uuid.uuid4().hex[:8]}@xcelsior.ca".lower(),
            "role": "member",
            "invited_by": team_ctx["leader_email"],
            "created_at": time.time(),
            "expires_at": time.time() + 86400,
        }
    )
    other_headers = _login(f"other-{uuid.uuid4().hex[:10]}@xcelsior.ca".lower())
    r = client.post(
        f"/api/teams/invite/{token}/accept",
        headers=other_headers,
    )
    assert r.status_code == 403
