"""An approved pipeline runs once, and only while the plan is still valid.

The execute route used to check approval under a lock it then dropped, and it
did not look at expiry. Two callers could both start it, and an expired plan
still ran.
"""

from __future__ import annotations

import os
import threading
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
    "name": "once",
    "stages": [
        {"name": "train", "action_type": "create_instance", "estimate_micros": 1000},
    ],
}


@pytest.fixture
def client(monkeypatch):
    import api as api_mod
    import routes.action_plans as ap
    from routes import _deps

    tag = uuid.uuid4().hex[:10]
    tenant = f"pipe-once-{tag}"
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


def _approve(plan_id: str, *, expired: bool = False) -> None:
    with pg_transaction() as conn:
        if expired:
            conn.execute(
                "UPDATE action_plans SET status = 'approved', "
                "approved_at = clock_timestamp(), "
                "expires_at = clock_timestamp() - interval '1 minute' "
                "WHERE plan_id = %s",
                (plan_id,),
            )
        else:
            conn.execute(
                "UPDATE action_plans SET status = 'approved', approved_at = clock_timestamp() "
                "WHERE plan_id = %s",
                (plan_id,),
            )


def test_an_expired_pipeline_is_refused(client):
    c, _tenant = client
    plan_id = c.post("/api/v1/pipelines", json=GRAPH).json()["plan_id"]
    _approve(plan_id, expired=True)
    response = c.post(f"/api/v1/pipelines/{plan_id}/execute")
    assert response.status_code == 409, response.text
    assert response.json()["code"] == "plan_expired"
    with pg_transaction() as conn:
        status = conn.execute(
            "SELECT status FROM action_plans WHERE plan_id = %s", (plan_id,)
        ).fetchone()[0]
        stages = conn.execute(
            "SELECT count(*) FROM pipeline_stages WHERE plan_id = %s", (plan_id,)
        ).fetchone()[0]
    assert status == "expired"
    assert stages == 0


def test_two_executes_of_one_pipeline_start_it_once(client, monkeypatch):
    import control_plane.pipelines as pipes

    c, _tenant = client
    plan_id = c.post("/api/v1/pipelines", json=GRAPH).json()["plan_id"]
    _approve(plan_id)

    entered: list[int] = []
    blocker = threading.Event()
    real = pipes.run_pipeline

    def _wrapped(*args, **kwargs):
        entered.append(1)
        if len(entered) == 1:
            blocker.wait(timeout=3)
        return real(*args, **kwargs)

    monkeypatch.setattr(pipes, "run_pipeline", _wrapped)

    outcomes: list[int] = []

    def go():
        outcomes.append(c.post(f"/api/v1/pipelines/{plan_id}/execute").status_code)

    threads = [threading.Thread(target=go), threading.Thread(target=go)]
    for thread in threads:
        thread.start()
    threading.Event().wait(0.4)
    during = len(entered)
    blocker.set()
    for thread in threads:
        thread.join(timeout=10)

    assert during == 1, f"both executes started the pipeline: {entered}"
    assert len(entered) == 1
    assert 200 in outcomes
