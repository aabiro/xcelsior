"""Smoke coverage for routes/admin.py (UNTESTED_ENDPOINTS.md)."""

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def _admin_headers() -> dict:
    token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module")
def target_user_email():
    email = f"admincov-target-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Admin Target"},
    )
    return email


def test_admin_users():
    r = client.get("/api/admin/users", headers=_admin_headers())
    assert r.status_code == 200
    assert r.json().get("ok") is True


def test_admin_overview():
    r = client.get("/api/admin/overview", headers=_admin_headers())
    assert r.status_code == 200
    assert r.json().get("ok") is True


def test_admin_teams():
    r = client.get("/api/admin/teams", headers=_admin_headers())
    assert r.status_code == 200
    assert r.json().get("ok") is True


def test_admin_revenue():
    r = client.get("/api/admin/revenue", headers=_admin_headers())
    assert r.status_code == 200
    assert r.json().get("ok") is True


def test_admin_unit_economics():
    r = client.get("/api/admin/unit-economics", headers=_admin_headers())
    assert r.status_code == 200
    body = r.json()
    assert body.get("ok") is True
    assert "serverless" in body
    assert isinstance(body.get("serverless_by_model_size"), list)
    for row in body["serverless_by_model_size"]:
        assert set(row) >= {
            "band",
            "gpu_revenue_cad",
            "token_revenue_cad",
            "gpu_seconds",
            "billed_cycles",
        }


def test_admin_infrastructure():
    r = client.get("/api/admin/infrastructure", headers=_admin_headers())
    assert r.status_code == 200
    body = r.json()
    assert body.get("ok") is True
    volumes = body.get("volumes")
    assert isinstance(volumes, dict)
    assert "nfs" in volumes or "error" in volumes


def test_admin_activity():
    r = client.get("/api/admin/activity", headers=_admin_headers())
    assert r.status_code == 200
    assert r.json().get("ok") is True


def test_admin_verification_queue():
    r = client.get("/api/admin/verification-queue", headers=_admin_headers())
    assert r.status_code == 200
    assert r.json().get("ok") is True


def test_admin_ai_stats():
    r = client.get("/api/admin/ai-stats", headers=_admin_headers())
    assert r.status_code == 200
    assert r.json().get("ok") is True


def test_admin_ai_conversations():
    r = client.get("/api/admin/ai-conversations", headers=_admin_headers())
    assert r.status_code == 200
    assert r.json().get("ok") is True


def test_admin_set_user_role(target_user_email):
    r = client.post(
        f"/api/admin/users/{target_user_email}/role",
        params={"role": "submitter"},
        headers=_admin_headers(),
    )
    assert r.status_code == 200
    assert r.json().get("role") == "submitter"


def test_admin_toggle_admin(target_user_email):
    r = client.post(
        f"/api/admin/users/{target_user_email}/toggle-admin",
        headers=_admin_headers(),
    )
    assert r.status_code == 200
    assert "is_admin" in r.json()


def test_admin_remove_team_member_not_found():
    r = client.delete(
        "/api/admin/teams/nonexistent-team-id/members/nobody@xcelsior.ca",
        headers=_admin_headers(),
    )
    assert r.status_code == 404


def test_admin_agent_rollout_validation():
    r = client.post(
        "/api/admin/agent/rollout",
        headers=_admin_headers(),
        json={},
    )
    assert r.status_code == 400


def _served_release() -> dict:
    from routes.static import served_release

    return served_release()


def test_admin_agent_rollout_refuses_a_version_this_deployment_does_not_serve():
    r = client.post(
        "/api/admin/agent/rollout",
        headers=_admin_headers(),
        json={"version": "0.0.1", "host_ids": ["no-such-host"]},
    )
    assert r.status_code == 409, r.text


def test_admin_agent_rollout_does_not_take_a_url():
    r = client.post(
        "/api/admin/agent/rollout",
        headers=_admin_headers(),
        json={
            "version": _served_release()["version"],
            "url": "https://elsewhere.example/static/worker_agent.py",
            "host_ids": ["no-such-host"],
        },
    )
    assert r.status_code == 400, r.text


def test_admin_agent_rollout_refuses_hashes_that_are_not_the_release():
    release = _served_release()
    wrong_agent = client.post(
        "/api/admin/agent/rollout",
        headers=_admin_headers(),
        json={"version": release["version"], "sha256": "a" * 64, "host_ids": ["no-such-host"]},
    )
    assert wrong_agent.status_code == 409, wrong_agent.text
    wrong_module = client.post(
        "/api/admin/agent/rollout",
        headers=_admin_headers(),
        json={
            "version": release["version"],
            "modules": {"worker_image_cache.py": "b" * 64},
            "host_ids": ["no-such-host"],
        },
    )
    assert wrong_module.status_code == 409, wrong_module.text


def test_admin_agent_rollout_accepts_the_release_and_its_own_hashes():
    release = _served_release()
    files = release["files"]
    r = client.post(
        "/api/admin/agent/rollout",
        headers=_admin_headers(),
        json={
            "version": release["version"],
            "sha256": files["worker_agent.py"],
            "host_ids": ["no-such-host"],
            "modules": {"worker_image_cache.py": files["worker_image_cache.py"]},
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True
    assert body["sha256"] == files["worker_agent.py"]
    # No matching host_ids, so nothing enqueued, but the request itself is accepted.
    assert body["enqueued"] == []


def test_admin_control_plane_endpoints():
    # 1. Test GET /api/admin/reconciler/findings
    r = client.get("/api/admin/reconciler/findings", headers=_admin_headers())
    assert r.status_code == 200
    assert r.json().get("ok") is True
    assert isinstance(r.json().get("findings"), list)

    # 2. Test GET /api/admin/control-plane/jobs
    r = client.get("/api/admin/control-plane/jobs", headers=_admin_headers())
    assert r.status_code == 200
    assert r.json().get("ok") is True
    assert isinstance(r.json().get("jobs"), list)

    # 3. Test GET /api/admin/control-plane/scheduled-tasks
    r = client.get("/api/admin/control-plane/scheduled-tasks", headers=_admin_headers())
    assert r.status_code == 200
    assert r.json().get("ok") is True
    assert isinstance(r.json().get("tasks"), list)

    # 4. Test POST /api/admin/reconciler/reconcile-host/nonexistent-host
    r = client.post("/api/admin/reconciler/reconcile-host/test-host", headers=_admin_headers())
    assert r.status_code == 200
    assert r.json().get("ok") is True
    assert r.json().get("host_id") == "test-host"
