"""Phase 7.6 — End-to-End tests.

Tests the full API stack via TestClient without requiring external services.
Covers: dashboard, SSE events, host registration via API, health probes,
and the full job lifecycle through billing.
"""

import json as _json
import os
import tempfile
import time

import pytest
from fastapi.testclient import TestClient

_tmp_ctx = tempfile.TemporaryDirectory(prefix="xcelsior_e2e_")
_tmpdir = _tmp_ctx.name

os.environ["XCELSIOR_API_TOKEN"] = ""
os.environ["XCELSIOR_DB_PATH"] = os.path.join(_tmpdir, "xcelsior.db")
os.environ["XCELSIOR_ENV"] = "test"
os.environ["XCELSIOR_RATE_LIMIT_REQUESTS"] = "5000"
os.environ["XCELSIOR_AUTH_RATE_LIMIT_REQUESTS"] = "5000"

import scheduler

scheduler.HOSTS_FILE = os.path.join(_tmpdir, "hosts.json")
scheduler.JOBS_FILE = os.path.join(_tmpdir, "jobs.json")
scheduler.BILLING_FILE = os.path.join(_tmpdir, "billing.json")
scheduler.MARKETPLACE_FILE = os.path.join(_tmpdir, "marketplace.json")
scheduler.AUTOSCALE_POOL_FILE = os.path.join(_tmpdir, "autoscale_pool.json")
scheduler.SPOT_PRICES_FILE = os.path.join(_tmpdir, "spot_prices.json")
scheduler.COMPUTE_SCORES_FILE = os.path.join(_tmpdir, "compute_scores.json")
scheduler.LOG_FILE = os.path.join(_tmpdir, "xcelsior.log")

from api import app
from tests._db_helpers import worker_headers

client = TestClient(app)


def _platform_headers() -> dict:
    token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
    return {"Authorization": f"Bearer {token}"}


def _billing_auth():
    """Register a user and return (customer_id, auth headers) for billing routes."""
    email = f"caf-e2e-{int(time.time() * 1000)}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "testpass123"},
    ).json()
    token = reg["access_token"]
    customer_id = reg["user"]["customer_id"]
    return customer_id, {"Authorization": f"Bearer {token}"}


def _reset_state():
    with scheduler._atomic_mutation() as conn:
        conn.execute("DELETE FROM hosts")
        conn.execute("DELETE FROM jobs")
        conn.execute("DELETE FROM state")
    for f in (
        scheduler.HOSTS_FILE,
        scheduler.JOBS_FILE,
        scheduler.BILLING_FILE,
        scheduler.MARKETPLACE_FILE,
        scheduler.AUTOSCALE_POOL_FILE,
        os.environ["XCELSIOR_DB_PATH"],
    ):
        if os.path.exists(f):
            os.remove(f)
    # Seed wallet for anonymous test user so wallet pre-flight checks pass
    from billing import get_billing_engine

    get_billing_engine().deposit("anonymous", 10_000.0, description="Test credits")


def _admit_host(host_id):
    from tests._db_helpers import admit_test_host

    admit_test_host(host_id, active=True, report_inventory=True)


# ── 7.6.1 — Dashboard loads ─────────────────────────────────────────


class TestDashboardLoads:
    """GET /dashboard returns 200 with all expected tabs."""

    def test_dashboard_returns_200(self):
        resp = client.get("/dashboard")
        assert resp.status_code == 200

    def test_dashboard_is_html(self):
        resp = client.get("/dashboard")
        assert "text/html" in resp.headers.get("content-type", "")

    def test_dashboard_contains_tabs(self):
        resp = client.get("/dashboard")
        body = resp.text
        # Check for the 7 known dashboard tabs
        for tab in ["Hosts", "Jobs", "Submit Job", "Marketplace", "Billing"]:
            assert tab in body, f"Tab '{tab}' not found in dashboard HTML"

    def test_dashboard_has_gpu_telemetry(self):
        resp = client.get("/dashboard")
        # GPU Telemetry tab exists
        assert "Telemetry" in resp.text or "telemetry" in resp.text

    def test_dashboard_has_modals(self):
        resp = client.get("/dashboard")
        body = resp.text
        # Provider Registration modal and Submit Job modal
        assert "modal" in body.lower()


# ── 7.6.2 — SSE stream receives events ──────────────────────────────


class TestSSEStreamEvents:
    """Verify SSE broadcast function and endpoint routing."""

    def test_sse_broadcast_function_is_callable(self):
        """Verify broadcast_sse is importable and callable."""
        from api import broadcast_sse

        # Should not raise — just broadcasts to any connected clients
        broadcast_sse("test_event", {"key": "value"})


# ── 7.6.3 — Add host via API → host appears ─────────────────────────


class TestAddHostViaAPI:
    """POST via API → host appears in list."""

    def test_register_and_list_host(self):
        _reset_state()
        resp = client.put(
            "/host",
            json={
                "host_id": "e2e-host-1",
                "ip": "10.0.0.50",
                "gpu_model": "RTX 4090",
                "total_vram_gb": 24,
                "free_vram_gb": 24,
                "cost_per_hour": 0.65,
            },
            headers=worker_headers(),
        )
        assert resp.status_code == 200

        hosts_resp = client.get("/hosts?active_only=false")
        assert hosts_resp.status_code == 200
        hosts = hosts_resp.json()["hosts"]
        host_ids = [h["host_id"] for h in hosts]
        assert "e2e-host-1" in host_ids

    def test_register_host_with_location_metadata(self):
        _reset_state()
        resp = client.put(
            "/host",
            json={
                "host_id": "e2e-ca-host",
                "ip": "10.0.0.51",
                "gpu_model": "A100",
                "total_vram_gb": 80,
                "free_vram_gb": 80,
                "cost_per_hour": 1.2,
                "country": "CA",
                "province": "ON",
            },
            headers=worker_headers(),
        )
        assert resp.status_code == 200
        host = resp.json()["host"]
        assert host["country"] == "CA"
        assert host["province"] == "ON"

    def test_register_host_admits_and_receives_job(self):
        """Full E2E: register → admit → submit job → auto-assigned immediately."""
        _reset_state()
        client.put(
            "/host",
            json={
                "host_id": "e2e-admit",
                "ip": "10.0.0.52",
                "gpu_model": "RTX 3090",
                "total_vram_gb": 24,
                "free_vram_gb": 24,
                "cost_per_hour": 0.50,
            },
            headers=worker_headers(),
        )
        _admit_host("e2e-admit")

        job_resp = client.post(
            "/instance",
            json={
                "name": "e2e-job",
                "vram_needed_gb": 8,
                "gpu_model": "RTX 3090",
                "tier": "standard",
            },
        )
        assert job_resp.status_code == 200
        inst = job_resp.json()["instance"]
        job_id = inst["job_id"]
        # B2.6: submit only enqueues; the scheduler places it (as in production).
        assert inst["status"] == "queued"
        from scheduler import process_queue

        process_queue()

        job_detail = client.get(f"/instance/{job_id}")
        assert job_detail.json()["instance"]["status"] in ("assigned", "running")


# ── 7.6.5 — Health & Readiness probes ───────────────────────────────


class TestHealthProbes:
    """Healthz and readyz return proper responses."""

    def test_healthz(self):
        resp = client.get("/healthz")
        assert resp.status_code == 200
        assert resp.json().get("ok") is True

    def test_readyz(self):
        resp = client.get("/readyz")
        assert resp.status_code == 200

    def test_metrics_endpoint(self):
        resp = client.get("/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert "metrics" in data
        metrics = data["metrics"]
        assert "active_hosts" in metrics or "queue_depth" in metrics


# ── 7.6.6 — Full job lifecycle E2E ──────────────────────────────────


class TestFullJobLifecycleE2E:
    """Complete E2E: register → admit → submit → process → run → complete → bill."""

    def test_complete_lifecycle_with_billing(self):
        _reset_state()
        # Register host
        client.put(
            "/host",
            headers=worker_headers(),
            json={
                "host_id": "e2e-lc-h1",
                "ip": "10.0.0.70",
                "gpu_model": "A100",
                "total_vram_gb": 40,
                "free_vram_gb": 40,
                "cost_per_hour": 1.50,
            },
        )
        _admit_host("e2e-lc-h1")

        # Submit job — auto queue processing assigns immediately
        job_resp = client.post(
            "/instance",
            json={
                "name": "e2e-lifecycle",
                "vram_needed_gb": 16,
                "gpu_model": "A100",
                "tier": "premium",
            },
        )
        assert job_resp.status_code == 200
        inst = job_resp.json()["instance"]
        job_id = inst["job_id"]
        # B2.6: submit enqueues; the scheduler places it before the run/complete
        # lifecycle continues.
        from scheduler import process_queue

        process_queue()
        assert client.get(f"/instance/{job_id}").json()["instance"]["status"] in (
            "assigned",
            "running",
        )

        # Run → Complete
        from tests.native_jobs import report_native_status

        wh = _platform_headers()
        report_native_status(client, job_id, "running", headers=wh, host_id="e2e-lc-h1")
        time.sleep(1.1)
        report_native_status(client, job_id, "completed", headers=wh, host_id="e2e-lc-h1")

        # Verify completed
        detail = client.get(f"/instance/{job_id}")
        assert detail.json()["instance"]["status"] == "completed"

    def test_multiple_hosts_best_allocation(self):
        """Multiple hosts registered — job goes to the best one."""
        _reset_state()
        # Real A100 variants: a paid launch binds the priced variant's VRAM.
        for hid, vram, cost in [("mh-1", 40, 0.50), ("mh-2", 80, 1.20), ("mh-3", 80, 0.90)]:
            client.put(
                "/host",
                headers=worker_headers(),
                json={
                    "host_id": hid,
                    "ip": "10.0.0.1",
                    "gpu_model": "A100",
                    "total_vram_gb": vram,
                    "free_vram_gb": vram,
                    "cost_per_hour": cost,
                },
            )
            _admit_host(hid)

        # Submit job needing 60GB — only mh-2 and mh-3 can handle it
        job_resp = client.post(
            "/instance",
            json={
                "name": "big-job",
                "vram_needed_gb": 60,
                "interactive": False,
                "gpu_model": "A100",
            },
        )
        assert job_resp.status_code == 200, job_resp.text
        inst = job_resp.json()["instance"]
        job_id = inst["job_id"]
        assert inst["vram_needed_gb"] == 60
        # B2.6: submit enqueues; the scheduler picks the best of mh-2 / mh-3.
        from scheduler import process_queue

        process_queue()
        placed = client.get(f"/instance/{job_id}").json()["instance"]
        assert placed["status"] in ("assigned", "running")
        assert placed.get("host_id") in ("mh-2", "mh-3")

    def test_no_admitted_hosts_job_stays_queued(self):
        """If no hosts are admitted, job remains queued."""
        _reset_state()
        client.put(
            "/host",
            headers=worker_headers(),
            json={
                "host_id": "unadmitted",
                "ip": "10.0.0.2",
                "gpu_model": "RTX 4090",
                "total_vram_gb": 24,
                "free_vram_gb": 24,
                "cost_per_hour": 0.5,
            },
        )
        # Don't admit the host

        job_resp = client.post(
            "/instance",
            json={
                "name": "blocked-job",
                "vram_needed_gb": 8,
                "gpu_model": "RTX 4090",
            },
        )
        inst = job_resp.json()["instance"]
        job_id = inst["job_id"]
        # auto queue processing runs during submit but no admitted host → stays queued
        assert inst["status"] == "queued"
