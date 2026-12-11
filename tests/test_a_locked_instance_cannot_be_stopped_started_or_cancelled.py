"""A locked instance cannot be stopped, started, or cancelled.

The lock already blocks terminate, restart, and reset. Stop, start, and
cancel have to refuse the same way.
"""

from __future__ import annotations

import os
import uuid

from fastapi.testclient import TestClient

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from api import app  # noqa: E402

client = TestClient(app)


def test_a_locked_instance_cannot_be_stopped_started_or_cancelled(monkeypatch):
    email = f"lock-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "LockedInstance123!", "name": "Lock"},
    )
    assert reg.status_code == 200, reg.text[:300]
    login = client.post("/api/auth/login", json={"email": email, "password": "LockedInstance123!"})
    assert login.status_code == 200, login.text[:200]
    body = login.json()
    user = reg.json().get("user") or body.get("user") or {}
    headers = {"Authorization": f"Bearer {body['access_token']}"}
    job = {
        "job_id": "job-locked",
        "status": "running",
        "owner": user["customer_id"],
        "locked": True,
        "payload": {"locked": True},
    }

    def _job(_job_id: str):
        return dict(job)

    monkeypatch.setattr("scheduler.get_job", _job)
    monkeypatch.setattr("routes.instances.get_job", _job)

    stopped = client.post("/instances/job-locked/stop", headers=headers)
    job["status"] = "stopped"
    started = client.post("/instances/job-locked/start", headers=headers)
    job["status"] = "queued"
    cancelled = client.post("/instances/job-locked/cancel", headers=headers)

    for response in (stopped, started, cancelled):
        assert response.status_code == 423, response.text[:300]
        assert "locked" in response.text.lower()
