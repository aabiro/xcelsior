"""The plan page says whether the agent is still waiting for the approval.

Found 2026-12-09: the owner approved a launch on their phone five minutes after
the agent prepared it. The agent had waited about fifty seconds and ended its
turn, so nothing told it; the page said "Your agent starts it from there" and
the chat sat silent until the owner wrote back.

An agent waiting on a plan reads it every two seconds. Each agent read is
noted, and the person's read of the same plan says whether one happened in
the last half minute, so the page can say "starting it now" or "tell your
agent". Held here through the real route and real PostgreSQL:

- a person's read says no agent is waiting until an agent reads the plan;
- an agent's read is noted and the person's next read says it is waiting;
- the note lapses after half a minute;
- an agent's own read never carries the field.
"""

from __future__ import annotations

import os
import uuid

os.environ["XCELSIOR_ENV"] = "test"
os.environ["XCELSIOR_RATE_LIMIT_REQUESTS"] = "5000"
os.environ["XCELSIOR_AUTH_RATE_LIMIT_REQUESTS"] = "5000"

import pytest
from fastapi.testclient import TestClient

from api import app
from control_plane.db import control_plane_transaction
from control_plane.launch import action_plans as plans_repo
from db import UserStore

pytestmark = pytest.mark.needs_db

client = TestClient(app)


@pytest.fixture
def person():
    email = f"plan-listen-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Plan listen"},
    )
    assert reg.status_code == 200, reg.text[:300]
    user = dict(UserStore.get_user(email) or {})
    made = {
        "tenant": str(user.get("customer_id") or user["user_id"]),
        "headers": {"Authorization": f"Bearer {reg.json()['access_token']}"},
    }
    yield made
    with control_plane_transaction() as conn:
        conn.execute("DELETE FROM action_plans WHERE tenant_id = %s", (made["tenant"],))


def _plan(tenant: str) -> str:
    with control_plane_transaction() as conn:
        plan = plans_repo.create_quoted_plan(
            conn,
            action_type="create_instance",
            principal_id=tenant,
            client_id=None,
            tenant_id=tenant,
            team_id=None,
            canonical_args={"name": "listen", "gpu_model": "RTX 4090", "num_gpus": 1},
            canonical_args_hash=uuid.uuid4().hex,
            spec_hash=uuid.uuid4().hex,
            quote_id=f"listen-test:{uuid.uuid4().hex[:8]}",
            pricing_version="catalog-test:79800:standard",
            estimate_micros=13_300,
            currency="CAD",
            price_tolerance_bps=500,
            required_scopes=["instances:operate"],
            approval_mode="human",
            ttl_sec=3600,
        )
    return str(plan["plan_id"])


def _agent(tenant: str) -> dict:
    return {
        "auth_type": "client_credentials",
        "grant_type": "client_credentials",
        "client_id": "plan-listen-agent",
        "user_id": "client:plan-listen-agent",
        "email": "",
        "role": "machine",
        "scopes": ["instances:read"],
        "customer_id": tenant,
        "tenant_id": tenant,
        "team_id": None,
    }


def _read(plan_id: str, headers: dict | None = None) -> dict:
    r = client.get(f"/api/v1/launch-plans/{plan_id}", headers=headers or {})
    assert r.status_code == 200, r.text[:400]
    return r.json()


def test_the_person_is_told_the_agent_is_waiting_only_after_an_agent_read(person, monkeypatch):
    import routes.action_plans as routes

    plan_id = _plan(person["tenant"])
    assert _read(plan_id, person["headers"])["agent_listening"] is False

    with monkeypatch.context() as patched:
        patched.setattr(routes, "_require_auth", lambda _request: _agent(person["tenant"]))
        agent_view = _read(plan_id)
    assert "agent_listening" not in agent_view

    assert _read(plan_id, person["headers"])["agent_listening"] is True


def test_the_waiting_note_lapses_after_half_a_minute():
    import time

    from oauth_service import (
        AGENT_WATCHING_WITHIN_SEC,
        agent_watching_plan,
        note_agent_read_plan,
    )

    plan_id = f"lapse-{uuid.uuid4().hex}"
    assert agent_watching_plan(plan_id) is False
    note_agent_read_plan(plan_id)
    assert agent_watching_plan(plan_id) is True
    later = time.time() + AGENT_WATCHING_WITHIN_SEC + 1
    assert agent_watching_plan(plan_id, now=later) is False
