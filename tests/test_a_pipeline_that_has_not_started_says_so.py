"""A pipeline that has not started says so.

A plan with no stages has not run. Its status must say that it has not
started and cannot run yet, rather than looking like work still in progress.
"""

from __future__ import annotations

import os
import uuid

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

try:
    from control_plane.db import control_plane_transaction as pg_transaction

    with pg_transaction() as _c:
        _has = _c.execute("SELECT to_regclass('action_plans')").fetchone()[0] is not None
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"no control-plane db: {_e}")
else:
    if not _has:  # pragma: no cover
        pytestmark = pytest.mark.skip("test database has no action_plans")

from fastapi.testclient import TestClient  # noqa: E402

GRAPH = {
    "name": "not-started",
    "stages": [
        {"name": "train", "action_type": "create_instance", "estimate_micros": 1000},
    ],
}
NOT_STARTED = "This pipeline has not started and cannot run yet."


@pytest.fixture
def client(monkeypatch):
    import api as api_mod
    import routes.action_plans as ap
    from routes import _deps

    tag = uuid.uuid4().hex[:10]
    tenant = f"pipe-idle-{tag}"
    principal = {
        "email": "demo@xcelsior.ca",
        "user_id": f"user-{tag}",
        "role": "user",
        "auth_type": "oauth_access_token",
        "session_type": "browser",
        "client_id": "xcelsior-web",
        "customer_id": tenant,
        "scopes": ["instances:write", "instances:read", "instances:operate", "inference:write"],
    }
    monkeypatch.setattr(_deps, "_require_auth", lambda request: dict(principal))
    monkeypatch.setattr(ap, "_require_auth", lambda request: dict(principal))
    monkeypatch.setattr(ap, "_effective_billing_customer_id", lambda user: tenant)
    monkeypatch.setattr(ap, "_canonical_owner_id", lambda user: principal["user_id"])
    monkeypatch.setattr(ap, "_user_team_id", lambda user: None)
    yield TestClient(api_mod.app), tenant
    with pg_transaction() as conn:
        conn.execute("DELETE FROM pipeline_stages WHERE tenant_id = %s", (tenant,))
        conn.execute("DELETE FROM action_plans WHERE tenant_id = %s", (tenant,))


def test_a_pipeline_that_has_not_started_says_so(client):
    c, _tenant = client
    plan_id = c.post("/api/v1/pipelines", json=GRAPH).json()["plan_id"]
    status = c.get(f"/api/v1/pipelines/{plan_id}")
    assert status.status_code == 200, status.text[:300]
    body = status.json()
    assert body["finished"] is False
    assert body["stages"] == []
    assert body["execution_status"] == "not_started"
    assert body["status_detail"] == NOT_STARTED
