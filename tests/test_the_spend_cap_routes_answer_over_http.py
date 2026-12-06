"""The spending-limit routes, entered over HTTP rather than called as functions.

`GET /api/v1/instances/{job_id}/spend-cap` is what an agent watches and what the
dashboard's budget panel reads; `POST .../spend-cap/extend` is the only way a
limit grows. Both sit behind the same tenant check as the other v1 instance
routes, and the extend body takes money or time, never both.
"""

from __future__ import annotations

import os
import uuid

from fastapi.testclient import TestClient

os.environ.setdefault("XCELSIOR_ENV", "test")

from api import app

client = TestClient(app)


def _admin_headers() -> dict:
    token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
    return {"Authorization": f"Bearer {token}"}


def test_the_status_route_reports_a_capped_running_instance():
    from billing import get_billing_engine
    from tests.fixtures.native_runtime import running_instance

    owner = f"cap-http-{uuid.uuid4().hex[:10]}"
    get_billing_engine().deposit(owner, 10)
    with running_instance(
        owner=owner, cost_per_hour=3.6, age_sec=120, max_spend_micros=650_000
    ) as native:
        resp = client.get(
            f"/api/v1/instances/{native['job_id']}/spend-cap", headers=_admin_headers()
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["capped"] is True
        assert body["cap_micros"] == 650_000
        assert body["running"] is True
        assert 100_000 <= body["spent_micros"] <= 200_000
        assert body["remaining_micros"] == 650_000 - body["spent_micros"]
        assert body["hourly_burn_micros"] == 3_600_000
        assert body["remaining_seconds"] > 0
        assert body["stop_margin_seconds"] == 60


def test_the_status_route_hides_unknown_instances():
    resp = client.get(
        f"/api/v1/instances/no-such-{uuid.uuid4().hex[:8]}/spend-cap", headers=_admin_headers()
    )
    assert resp.status_code == 404


def test_extend_takes_money_or_time_not_both():
    both = client.post(
        f"/api/v1/instances/any-{uuid.uuid4().hex[:8]}/spend-cap/extend",
        json={"add_micros": 1_000, "add_minutes": 5},
        headers=_admin_headers(),
    )
    neither = client.post(
        f"/api/v1/instances/any-{uuid.uuid4().hex[:8]}/spend-cap/extend",
        json={},
        headers=_admin_headers(),
    )
    assert both.status_code == 422
    assert neither.status_code == 422


def test_a_launch_request_takes_money_or_time_not_both():
    resp = client.post(
        "/api/v1/launch-plans",
        json={"name": "x", "max_spend_micros": 50_000, "max_runtime_minutes": 10},
        headers=_admin_headers(),
    )
    assert resp.status_code == 422
