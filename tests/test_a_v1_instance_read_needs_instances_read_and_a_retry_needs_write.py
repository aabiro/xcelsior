"""v1 instance reads and retries check scope before they look up the instance."""

from __future__ import annotations

import os
import time
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from api import app
from db import UserStore, auth_connection
from oauth_service import issue_agent_api_key

client = TestClient(app)
MISSING = "job-does-not-exist"


@pytest.fixture
def callers():
    email = f"v1scope-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    viewer_email = f"v1view-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    password = "InstanceScope123!"
    for address, name in ((email, "Owner"), (viewer_email, "Viewer")):
        reg = client.post(
            "/api/auth/register",
            json={"email": address, "password": password, "name": name},
        )
        assert reg.status_code == 200, reg.text[:300]
    login = client.post("/api/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200, login.text[:300]
    viewer_login = client.post(
        "/api/auth/login", json={"email": viewer_email, "password": password}
    )
    assert viewer_login.status_code == 200, viewer_login.text[:300]
    client.cookies.clear()
    owner_headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    created = client.post("/api/teams", json={"name": "Scope team"}, headers=owner_headers)
    assert created.status_code == 200, created.text[:300]
    team_id = created.json()["team_id"]
    viewer = dict(UserStore.get_user(viewer_email) or {})
    owner = dict(UserStore.get_user(email) or {})
    with auth_connection() as conn:
        conn.execute(
            "INSERT INTO team_members (team_id, user_id, role, joined_at) VALUES (%s, %s, 'viewer', %s)",
            (team_id, viewer["user_id"], time.time()),
        )
    UserStore.update_user(viewer_email, {"team_id": team_id})
    client_id = f"v1s-{uuid.uuid4().hex[:8]}"
    with auth_connection() as conn:
        conn.execute(
            "INSERT INTO oauth_clients (client_id, client_name, client_type, scopes, "
            "created_at, updated_at) VALUES (%s, %s, 'public', %s, 0, 0)",
            (
                client_id,
                "v1 scope",
                Jsonb(["instances:read", "instances:write", "billing:read"]),
            ),
        )
    read_key = issue_agent_api_key(
        user=owner, client_id=client_id, scopes=["instances:read"], name="read"
    )
    write_key = issue_agent_api_key(
        user=owner, client_id=client_id, scopes=["instances:write"], name="write"
    )
    billing_key = issue_agent_api_key(
        user=owner, client_id=client_id, scopes=["billing:read"], name="billing"
    )
    yield {
        "read": {"Authorization": f"Bearer {read_key['access_token']}"},
        "write": {"Authorization": f"Bearer {write_key['access_token']}"},
        "billing": {"Authorization": f"Bearer {billing_key['access_token']}"},
        "viewer": {"Authorization": f"Bearer {viewer_login.json()['access_token']}"},
        "team_id": team_id,
        "client_id": client_id,
        "emails": (email, viewer_email),
    }
    with auth_connection() as conn:
        conn.execute("DELETE FROM agent_api_keys WHERE client_id = %s", (client_id,))
        conn.execute("DELETE FROM team_members WHERE team_id = %s", (team_id,))
        conn.execute("DELETE FROM teams WHERE team_id = %s", (team_id,))
        conn.execute("DELETE FROM oauth_clients WHERE client_id = %s", (client_id,))
        conn.execute("DELETE FROM users WHERE email IN (%s, %s)", (email, viewer_email))


def test_a_token_without_instances_read_cannot_read_a_v1_instance(callers):
    missing = client.get(f"/api/v1/instances/{MISSING}", headers=callers["billing"])
    allowed = client.get(f"/api/v1/instances/{MISSING}", headers=callers["read"])
    receipt = client.get(f"/api/v1/instances/{MISSING}/receipt", headers=callers["billing"])
    assert missing.status_code == 403, missing.text[:200]
    assert allowed.status_code == 404, allowed.text[:200]
    assert receipt.status_code == 403, receipt.text[:200]


def test_a_read_token_and_a_team_viewer_cannot_retry_a_v1_instance(callers):
    read_only = client.post(f"/api/v1/instances/{MISSING}/retry", headers=callers["read"])
    viewer = client.post(f"/api/v1/instances/{MISSING}/retry", headers=callers["viewer"])
    writer = client.post(f"/api/v1/instances/{MISSING}/retry", headers=callers["write"])
    assert read_only.status_code == 403, read_only.text[:200]
    assert viewer.status_code == 403, viewer.text[:200]
    assert writer.status_code == 404, writer.text[:200]
