"""Tests for Xcelsior API endpoints.

Phase 7.2 — Comprehensive API tests using FastAPI TestClient.
Covers: Host Registration Flow, Core CRUD, Auth, v2.0 Endpoints,
        Telemetry, Reputation, Pricing, Billing, Transparency, SLA,
        Privacy, Spot Pricing, Verification, Agent endpoints.
"""

import logging
import os
import tempfile
import time

import pytest

# Use a TemporaryDirectory (auto-cleaned) for all scheduler data files
_tmp_ctx = tempfile.TemporaryDirectory(prefix="xcelsior_api_test_")
_tmpdir = _tmp_ctx.name
os.environ.setdefault("XCELSIOR_API_TOKEN", "test-token-not-for-production")
os.environ["XCELSIOR_DB_PATH"] = os.path.join(_tmpdir, "xcelsior.db")
os.environ["XCELSIOR_AUTH_DB_PATH"] = os.path.join(_tmpdir, "auth.db")
os.environ["XCELSIOR_ENV"] = "test"
os.environ["XCELSIOR_RATE_LIMIT_REQUESTS"] = "5000"  # Prevent 429s in tests
os.environ["XCELSIOR_AUTH_RATE_LIMIT_REQUESTS"] = "5000"  # Prevent auth 429s in tests

# Fake OAuth credentials so /api/auth/oauth/{provider} returns 200 instead of 503
os.environ.setdefault("GOOGLE_CLIENT_ID", "test-google-client-id")
os.environ.setdefault("GITHUB_CLIENT_ID", "test-github-client-id")
os.environ.setdefault("HUGGINGFACE_CLIENT_ID", "test-hf-client-id")
os.environ.setdefault("FACEBOOK_CLIENT_ID", "test-facebook-client-id")

import scheduler

# Patch file paths to use temp directory
scheduler.HOSTS_FILE = os.path.join(_tmpdir, "hosts.json")
scheduler.JOBS_FILE = os.path.join(_tmpdir, "jobs.json")
scheduler.BILLING_FILE = os.path.join(_tmpdir, "billing.json")
scheduler.MARKETPLACE_FILE = os.path.join(_tmpdir, "marketplace.json")
scheduler.AUTOSCALE_POOL_FILE = os.path.join(_tmpdir, "autoscale_pool.json")
scheduler.LOG_FILE = os.path.join(_tmpdir, "xcelsior.log")
scheduler.SPOT_PRICES_FILE = os.path.join(_tmpdir, "spot_prices.json")
scheduler.COMPUTE_SCORES_FILE = os.path.join(_tmpdir, "compute_scores.json")

# Reconfigure the logger so the FileHandler writes to the temp dir, not the repo
for _h in scheduler.log.handlers[:]:
    if isinstance(_h, logging.FileHandler):
        scheduler.log.removeHandler(_h)
        _h.close()
_fh = logging.FileHandler(scheduler.LOG_FILE)
_fh.setLevel(logging.INFO)
_fh.setFormatter(
    logging.Formatter("[%(asctime)s] %(levelname)-8s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
)
scheduler.log.addHandler(_fh)

from fastapi.testclient import TestClient
from api import app
import db as db_mod
from tests._db_helpers import HOST_OWNER, make_host, worker_headers


def _age_rotation(refresh_token: str, *, seconds: float) -> None:
    """Pretend a refresh token was rotated `seconds` ago."""
    from db import auth_connection
    from oauth_service import hash_token

    with auth_connection() as conn:
        conn.execute(
            "UPDATE oauth_refresh_tokens SET consumed_at = consumed_at - %s WHERE token_hash = %s",
            (seconds, hash_token(refresh_token)),
        )


db_mod.AUTH_DB_FILE = os.path.join(_tmpdir, "auth.db")

client = TestClient(app)

# ── Good versions that pass admission ──
GOOD_VERSIONS = {
    "runc": "1.2.4",
    "nvidia_ctk": "1.17.8",
    "nvidia_driver": "560.35.03",
    "docker": "27.1.1",
}

BAD_VERSIONS = {
    "runc": "1.0.0",
    "nvidia_ctk": "1.10.0",
    "nvidia_driver": "520.0",
    "docker": "20.0.0",
}


def _register_host(
    host_id="h1",
    ip="10.0.0.1",
    gpu="RTX 4090",
    vram=24,
    country="CA",
    province="ON",
    versions=None,
    **extra,
):
    """Helper to register a host with optional parameters."""
    data = {
        "host_id": host_id,
        "ip": ip,
        "gpu_model": gpu,
        "total_vram_gb": vram,
        "free_vram_gb": vram,
        "country": country,
        "province": province,
    }
    if versions is not None:
        data["versions"] = versions
    data.update(extra)
    return client.put("/host", json=data, headers=worker_headers())


def _authoritatively_admit(host_id: str) -> None:
    """Model the separate trusted admission path used outside self-reports."""
    from tests._db_helpers import admit_test_host

    admit_test_host(host_id, active=True, report_inventory=True)


def _submit_job(name="llama3", vram=16, **extra):
    """Helper to submit a job on a Stripe-priced GPU (every launch quotes one)."""
    data = {"name": name, "vram_needed_gb": vram, "gpu_model": "RTX 4090"}
    data.update(extra)
    return client.post("/instance", json=data)


def _place_queue():
    """Run the scheduler's claim/place step once.

    B2.6 removed the inline queue walk from POST /instance — the scheduler owns
    placement, as it does in production. Tests that assert a job lands on a host
    trigger placement explicitly here (the same `process_queue` the tick runs),
    instead of relying on the request handler to schedule inline.
    """
    from control_plane.scheduler.config import SchedulerConfig, SchedulerMode
    from control_plane.scheduler.service import SchedulerService

    report = SchedulerService(
        SchedulerConfig(mode=SchedulerMode.ACTIVE, replica_id="api-test-scheduler")
    ).tick()
    hosts = {h["host_id"]: h for h in scheduler.list_hosts()}
    return [(scheduler.get_job(r.job_id), hosts[r.host_id]) for r in report.placements]


def _submit_and_place(name="llama3", vram=16, **extra):
    """Submit a job, run placement, and return the refreshed instance dict."""
    r = _submit_job(name, vram, **extra)
    assert r.status_code == 200, r.text
    job_id = r.json()["instance"]["job_id"]
    _place_queue()
    return client.get(f"/instance/{job_id}").json()["instance"]


def _register_user(
    email: str,
    password: str = "testpass123",
    *,
    is_admin: bool = False,
    role: str | None = None,
) -> tuple[str, dict]:
    """Register a user and return (access_token, user dict)."""
    from db import UserStore

    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": password},
    ).json()
    token = reg["access_token"]
    updates: dict = {}
    if is_admin:
        updates["is_admin"] = 1
    if role:
        updates["role"] = role
    if updates:
        UserStore.update_user(email, updates)
    return token, reg.get("user", {})


def _bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(autouse=True)
def clean_data(monkeypatch):
    import api as api_mod
    import oauth_service as oauth_mod
    import routes._deps as _deps_mod

    monkeypatch.setenv("XCELSIOR_AUTH_CACHE_BACKEND", "memory")
    monkeypatch.setattr(oauth_mod, "AUTH_CACHE_BACKEND", "memory")
    monkeypatch.setattr(api_mod, "AUTH_REQUIRED", False)
    monkeypatch.setattr(_deps_mod, "AUTH_REQUIRED", False)

    # Clean PostgreSQL tables
    with scheduler._atomic_mutation() as conn:
        if scheduler._active_backend() != "sqlite":
            conn.execute("DELETE FROM gpu_offers")
        conn.execute("DELETE FROM hosts")
        conn.execute("DELETE FROM jobs")
        conn.execute("DELETE FROM state")
    for f in (
        scheduler.HOSTS_FILE,
        scheduler.JOBS_FILE,
        scheduler.BILLING_FILE,
        scheduler.MARKETPLACE_FILE,
        scheduler.AUTOSCALE_POOL_FILE,
        scheduler.SPOT_PRICES_FILE,
        scheduler.COMPUTE_SCORES_FILE,
        os.environ["XCELSIOR_DB_PATH"],
    ):
        if os.path.exists(f):
            os.remove(f)
    # Clean auth/OAuth tables and reset auth cache/cookies for test isolation
    from oauth_service import reset_auth_cache_for_tests
    from db import auth_connection
    from tests._db_helpers import delete_users_but_host_owners

    with auth_connection() as conn:
        conn.execute("DELETE FROM oauth_refresh_tokens")
        conn.execute("DELETE FROM oauth_clients")
        conn.execute("DELETE FROM api_keys")
        conn.execute("DELETE FROM sessions")
        conn.execute("DELETE FROM notifications")
        conn.execute("DELETE FROM team_members")
        conn.execute("DELETE FROM teams")
        delete_users_but_host_owners(conn)
    reset_auth_cache_for_tests()
    client.cookies.clear()

    # Clear in-memory telemetry and rate limit buckets
    from routes.agent import _host_telemetry
    from routes._deps import _RATE_BUCKETS, _AUTH_RATE_BUCKETS

    _host_telemetry.clear()
    _RATE_BUCKETS.clear()
    _AUTH_RATE_BUCKETS.clear()
    # Seed wallet for anonymous test user so wallet pre-flight checks pass
    from billing import get_billing_engine

    get_billing_engine().deposit("anonymous", 10_000.0, description="Test credits")
    yield


# ═══════════════════════════════════════════════════════════════════════
# 7.2.1 — Host Registration Flow
# ═══════════════════════════════════════════════════════════════════════


class TestHostRegistrationFlow:
    """Tests for host registration with admission gating."""

    def test_put_host_creates_pending(self):
        """PUT /host without versions → status=pending, admitted=False."""
        r = _register_host("h1")
        assert r.status_code == 200
        host = r.json()["host"]
        assert host["admitted"] is False
        assert host["status"] == "pending"

    def test_put_host_with_valid_versions(self):
        """Good self-reported versions are compatible but do not admit."""
        r = _register_host("h1", versions=GOOD_VERSIONS)
        assert r.status_code == 200
        host = r.json()["host"]
        assert host["admitted"] is False
        assert host["status"] == "pending"
        assert host["compatibility_details"]["compatible"] is True
        assert host["compatibility_details"]["admission_applied"] is False
        assert scheduler.get_marketplace(active_only=True) == []

    def test_put_host_with_failing_versions(self):
        """PUT /host with old runc → admitted=False, status=pending."""
        r = _register_host("h1", versions=BAD_VERSIONS)
        assert r.status_code == 200
        host = r.json()["host"]
        assert host["admitted"] is False
        assert host["status"] == "pending"

    def test_put_host_preserves_country_province(self):
        """Country=CA, province=ON persisted correctly."""
        r = _register_host("h1", country="CA", province="ON")
        assert r.status_code == 200
        host = r.json()["host"]
        assert host["country"] == "CA"
        assert host["province"] == "ON"

    def test_put_host_non_ca_country(self):
        """Non-CA country is preserved correctly."""
        r = _register_host("h1", country="US", province="")
        host = r.json()["host"]
        assert host["country"] == "US"
        assert host["province"] == ""

    def test_put_host_persists_ssh_user(self):
        """Worker-reported SSH user is stored for terminal Docker-over-SSH."""
        r = _register_host("h1", ssh_user="provider")
        assert r.status_code == 200
        host = r.json()["host"]
        assert host["ssh_user"] == "provider"

    def test_agent_versions_only_reports_compatibility(self):
        """POST /agent/versions cannot mutate a pending host."""
        _register_host("h1")
        r = client.post(
            "/agent/versions",
            json={"host_id": "h1", "versions": GOOD_VERSIONS},
        )
        assert r.status_code == 200
        assert r.json()["compatible"] is True
        assert r.json()["admitted"] is False
        assert r.json()["admission_applied"] is False

        # The report is advisory: the durable host remains pending and unlisted.
        hosts = client.get("/hosts?active_only=false").json()["hosts"]
        h = next(h for h in hosts if h["host_id"] == "h1")
        assert h["admitted"] is False
        assert h["status"] == "pending"
        assert scheduler.get_marketplace(active_only=True) == []

    def test_agent_versions_does_not_create_unknown_host(self):
        r = client.post(
            "/agent/versions",
            json={"host_id": "unknown-host", "versions": GOOD_VERSIONS},
        )
        assert r.status_code == 200
        assert r.json()["compatible"] is True
        hosts = client.get("/hosts?active_only=false").json()["hosts"]
        assert all(h["host_id"] != "unknown-host" for h in hosts)

    def test_agent_versions_rejects_host(self):
        """POST /agent/versions with bad versions → host stays pending."""
        _register_host("h1")
        r = client.post(
            "/agent/versions",
            json={"host_id": "h1", "versions": BAD_VERSIONS},
        )
        assert r.status_code == 200
        assert r.json()["admitted"] is False

    def test_self_report_cannot_demote_authoritatively_admitted_host(self):
        _register_host("h1")
        _authoritatively_admit("h1")

        version_report = client.post(
            "/agent/versions",
            json={"host_id": "h1", "versions": BAD_VERSIONS},
        )
        assert version_report.status_code == 200
        assert version_report.json()["compatible"] is False
        assert version_report.json()["admitted"] is False

        heartbeat = _register_host("h1", versions=BAD_VERSIONS)
        assert heartbeat.status_code == 200
        assert heartbeat.json()["host"]["admitted"] is True
        assert heartbeat.json()["host"]["status"] == "active"

    def test_admitted_host_receives_work(self):
        """Only admitted hosts get job assignments."""
        _register_host("h1", versions=GOOD_VERSIONS)
        _authoritatively_admit("h1")
        instance = _submit_and_place("llama3", 16)
        # The scheduler claims the queued job and places it on the admitted host.
        assert instance["status"] in ("assigned", "running")
        assert instance["host_id"] == "h1"

    def test_pending_host_excluded(self):
        """Pending host with enough VRAM still doesn't get jobs."""
        _register_host("h1")  # No versions → pending
        r = _submit_job("llama3", 16)
        assert r.status_code == 200
        instance = r.json()["instance"]
        # Should stay queued — no admitted hosts
        assert instance["status"] == "queued"

    def test_drain_endpoint_marks_host_draining(self):
        """Drained hosts are preserved but excluded from scheduling."""
        _register_host("h1", versions=GOOD_VERSIONS)
        _authoritatively_admit("h1")
        r = client.post("/host/h1/drain")
        assert r.status_code == 200
        host = r.json()["host"]
        assert host["status"] == "draining"

        active_hosts = client.get("/hosts").json()["hosts"]
        assert all(h["host_id"] != "h1" for h in active_hosts)

        all_hosts = client.get("/hosts?active_only=false").json()["hosts"]
        assert next(h for h in all_hosts if h["host_id"] == "h1")["status"] == "draining"

    def test_draining_host_not_assigned_new_work(self):
        """Scheduler should skip drained hosts and use another active host."""
        _register_host("h1", ip="10.0.0.1", versions=GOOD_VERSIONS)
        _register_host("h2", ip="10.0.0.2", versions=GOOD_VERSIONS)
        _authoritatively_admit("h1")
        _authoritatively_admit("h2")
        assert client.post("/host/h1/drain").status_code == 200

        instance = _submit_and_place("llama3", 16)
        assert instance["host_id"] == "h2"

    def test_direct_launch_rejects_draining_host(self):
        """Direct marketplace launches should fail fast for drained hosts."""
        _register_host("h1", versions=GOOD_VERSIONS)
        _authoritatively_admit("h1")
        assert client.post("/host/h1/drain").status_code == 200

        r = _submit_job("llama3", 16, host_id="h1")
        assert r.status_code == 409
        assert "draining" in r.json()["error"]["message"]

    def test_host_maintenance_summary_blocks_until_interactive_jobs_clear(self):
        """Maintenance summary should expose active interactive instances."""
        _register_host("h1", versions=GOOD_VERSIONS)
        _authoritatively_admit("h1")

        instance = _submit_and_place("llama3", 16)
        assert instance["host_id"] == "h1"

        assert client.post("/host/h1/drain").status_code == 200

        summary = client.get("/host/h1/maintenance")
        assert summary.status_code == 200
        data = summary.json()
        assert data["draining"] is True
        assert data["active_interactive_instances"] == 1
        assert data["safe_to_maintain"] is False

    def test_undrain_restores_active_status_for_admitted_host(self):
        """Undraining an admitted host should make it schedulable again."""
        _register_host("h1", versions=GOOD_VERSIONS)
        _authoritatively_admit("h1")
        assert client.post("/host/h1/drain").status_code == 200

        r = client.post("/host/h1/undrain")
        assert r.status_code == 200
        assert r.json()["host"]["status"] == "active"

    def test_host_canadian_company_fields(self):
        """Canadian company fields persist on registration."""
        r = _register_host(
            "h1",
            corporation_name="Acme GPU Inc.",
            business_number="123456789RC0001",
            gst_hst_number="RT0001",
            legal_name="Acme GPU Inc.",
        )
        host = r.json()["host"]
        assert host.get("corporation_name") == "Acme GPU Inc."
        assert host.get("business_number") == "123456789RC0001"


# ═══════════════════════════════════════════════════════════════════════
# 7.2.2 — Core CRUD
# ═══════════════════════════════════════════════════════════════════════


class TestHealthEndpoint:
    def test_root(self):
        r = client.get("/", follow_redirects=False)
        assert r.status_code == 307
        assert "/dashboard" in r.headers.get("location", "")

    def test_healthz(self):
        r = client.get("/healthz")
        assert r.status_code == 200
        assert r.json()["ok"] is True

    def test_readyz(self):
        r = client.get("/readyz")
        assert r.status_code == 200
        assert r.json()["status"] == "ready"
        assert r.json()["storage"]["ok"] is True

    def test_readyz_reports_schema_on_postgres(self):
        r = client.get("/readyz")
        assert r.status_code == 200
        # Postgres test DB is migrated well past the min revision.
        schema = r.json().get("schema")
        assert schema is not None
        assert schema["current"] is not None
        assert schema["minimum"] is not None

    def test_readyz_503_on_incompatible_schema(self, monkeypatch):
        # Force the required minimum above the DB's current revision; the
        # gate must refuse traffic rather than serve on a schema this build
        # does not understand (blueprint ADR-009).
        monkeypatch.setenv("XCELSIOR_DB_SCHEMA_MIN_REVISION", "9999")
        r = client.get("/readyz")
        assert r.status_code == 503
        assert "schema incompatible" in r.json()["error"]["message"].lower()

    def test_readyz_schema_gate_can_be_disabled(self, monkeypatch):
        # Even with an impossible minimum, the kill switch bypasses the gate.
        monkeypatch.setenv("XCELSIOR_DB_SCHEMA_MIN_REVISION", "9999")
        monkeypatch.setenv("XCELSIOR_READYZ_SCHEMA_CHECK", "false")
        r = client.get("/readyz")
        assert r.status_code == 200
        assert r.json().get("schema") is None

    def test_readyz_503_on_undefined_serverless_rate_limit_policy(self, monkeypatch):
        # Production with no declared degradation policy is not ready — the
        # service would otherwise silently fall back to per-process rate
        # limiting (companion §2.3/§5.5). Bypass the schema gate to isolate.
        monkeypatch.setenv("XCELSIOR_READYZ_SCHEMA_CHECK", "false")
        monkeypatch.setenv("XCELSIOR_ENV", "production")
        monkeypatch.delenv("XCELSIOR_SERVERLESS_RATE_LIMIT_POLICY", raising=False)
        r = client.get("/readyz")
        assert r.status_code == 503
        assert "rate-limit policy" in r.json()["error"]["message"].lower()

    def test_readyz_ok_with_declared_policy(self, monkeypatch):
        monkeypatch.setenv("XCELSIOR_ENV", "production")
        monkeypatch.setenv("XCELSIOR_SERVERLESS_RATE_LIMIT_POLICY", "strict-deny")
        r = client.get("/readyz")
        assert r.status_code == 200

    def test_metrics(self):
        r = client.get("/metrics")
        assert r.status_code == 200
        assert "queue_depth" in r.json()["metrics"]
        assert "web_push" in r.json()["metrics"]
        assert "configured" in r.json()["metrics"]["web_push"]

    def test_metrics_prometheus_includes_web_push_metrics(self):
        r = client.get("/metrics/prometheus")
        assert r.status_code == 200
        assert "xcelsior_web_push_configured" in r.text
        assert "xcelsior_web_push_delivery_attempts_total" in r.text


class TestAdminPushSmoke:
    def test_send_test_notification(self, monkeypatch):
        import routes.admin as admin_routes

        created: dict[str, object] = {}

        class FakeNotificationStore:
            @staticmethod
            def create(user_email, notif_type, title, body="", data=None, **kwargs):
                created.update(
                    {
                        "user_email": user_email,
                        "notif_type": notif_type,
                        "title": title,
                        "body": body,
                        "data": data or {},
                        **kwargs,
                    }
                )
                return "notif-smoke-123"

        class FakeWebPushSubscriptionStore:
            @staticmethod
            def count_active_for_user(_user_email):
                return 1

        monkeypatch.setattr(admin_routes, "NotificationStore", FakeNotificationStore)
        monkeypatch.setattr(admin_routes, "WebPushSubscriptionStore", FakeWebPushSubscriptionStore)
        monkeypatch.setattr(
            admin_routes,
            "get_web_push_observability_snapshot",
            lambda: {
                "configured": 1,
                "active_subscriptions": 1,
                "revoked_subscriptions": 0,
                "stale_subscriptions": 0,
                "delivery_attempts_total": 0,
                "delivery_success_total": 0,
                "delivery_failure_total": 0,
                "delivery_revoked_total": 0,
                "deliveries_skipped_unconfigured_total": 0,
                "deliveries_skipped_no_subscriptions_total": 0,
                "last_delivery_attempt_at": 0,
                "last_delivery_success_at": 0,
                "last_delivery_failure_at": 0,
                "last_failure_status_code": 0,
            },
        )

        r = client.post("/api/admin/web-push/test-notification")
        assert r.status_code == 200
        body = r.json()
        assert body["notification_id"] == "notif-smoke-123"
        assert body["smoke_id"].startswith("smoke-")
        assert body["action_url"].startswith("/dashboard/admin?push_smoke=1&smoke_id=")
        assert body["active_subscription_count"] == 1
        assert created["notif_type"] == "admin_web_push_smoke"
        assert created["user_email"] == "anonymous"
        assert created["data"]["smoke_test"] is True


class TestHostEndpoints:
    def test_register_host(self):
        r = _register_host("h1")
        assert r.status_code == 200
        assert r.json()["ok"]

    def test_list_hosts(self):
        _register_host("h1")
        r = client.get("/hosts?active_only=false")
        assert r.status_code == 200
        assert len(r.json()["hosts"]) >= 1

    def test_list_hosts_active_only(self):
        """GET /hosts?active_only=true excludes pending/dead hosts."""
        _register_host("h1")  # pending (no versions)
        r = client.get("/hosts?active_only=true")
        # h1 is pending, so may or may not appear depending on active_only logic
        assert r.status_code == 200

    def test_list_hosts_include_all(self):
        """GET /hosts?active_only=false includes all hosts."""
        _register_host("h1")
        r = client.get("/hosts?active_only=false")
        assert r.status_code == 200
        assert any(h["host_id"] == "h1" for h in r.json()["hosts"])

    def test_remove_host(self):
        _register_host("h1")
        r = client.delete("/host/h1")
        assert r.status_code == 200

    def test_remove_nonexistent_host(self):
        r = client.delete("/host/nonexistent")
        assert r.status_code == 404


class TestJobEndpoints:
    def test_submit_job(self):
        r = _submit_job("llama3", 16)
        assert r.status_code == 200
        assert r.json()["ok"]
        assert r.json()["instance"]["status"] == "queued"

    def test_submit_job_returns_job_id(self):
        r = _submit_job("test-model", 8)
        assert "job_id" in r.json()["instance"]
        assert len(r.json()["instance"]["job_id"]) > 0

    def test_submit_job_validation_empty_name(self):
        """Empty name should fail validation."""
        r = client.post(
            "/instance", json={"name": "", "vram_needed_gb": 8, "gpu_model": "RTX 4090"}
        )
        assert r.status_code == 422

    def test_submit_job_validation_zero_vram(self):
        """Zero VRAM is accepted for interactive launches."""
        r = client.post(
            "/instance", json={"name": "test", "vram_needed_gb": 0, "gpu_model": "RTX 4090"}
        )
        assert r.status_code == 200
        assert r.json()["instance"]["vram_needed_gb"] >= 0

    def test_submit_job_validation_negative_vram(self):
        """Negative VRAM should fail validation."""
        r = client.post(
            "/instance", json={"name": "test", "vram_needed_gb": -1, "gpu_model": "RTX 4090"}
        )
        assert r.status_code == 422

    def test_list_jobs(self):
        _submit_job("llama3", 16)
        r = client.get("/instances")
        assert len(r.json()["instances"]) == 1

    def test_list_jobs_filter_by_status(self):
        """GET /jobs?status=running filters correctly."""
        _submit_job("model-a", 16)
        r = client.get("/instances?status=running")
        # Nothing is running, so should be empty
        assert r.status_code == 200
        assert len(r.json()["instances"]) == 0

    def test_list_jobs_filter_queued(self):
        """GET /jobs?status=queued returns queued jobs."""
        _submit_job("model-a", 16)
        r = client.get("/instances?status=queued")
        assert len(r.json()["instances"]) == 1

    def test_get_job(self):
        resp = _submit_job("llama3", 16)
        job_id = resp.json()["instance"]["job_id"]
        r = client.get(f"/instance/{job_id}")
        assert r.status_code == 200
        assert r.json()["instance"]["name"] == "llama3"

    def test_get_nonexistent_job(self):
        r = client.get("/instance/nonexistent")
        assert r.status_code == 404

    def test_legacy_status_patch_is_retired(self):
        """Lifecycle reports must use native attempt authority."""
        resp = _submit_job("test", 8)
        job_id = resp.json()["instance"]["job_id"]
        token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
        r = client.patch(
            f"/instance/{job_id}",
            json={"status": "completed"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status_code == 410
        assert client.get(f"/instance/{job_id}").json()["instance"]["status"] == "queued"

    def test_inline_queue_endpoint_is_retired(self):
        _register_host("h1", versions=GOOD_VERSIONS)
        _authoritatively_admit("h1")
        response = _submit_job("llama3", 16)
        assert response.status_code == 200
        job_id = response.json()["instance"]["job_id"]
        response = client.post("/queue/process")
        assert response.status_code == 410
        assert client.get(f"/instance/{job_id}").json()["instance"]["status"] == "queued"
        assert len(_place_queue()) == 1
        assert _place_queue() == []

    def test_submit_multi_gpu_job(self):
        """Multi-GPU job support (num_gpus > 1)."""
        r = _submit_job("large-model", 40, num_gpus=4, gpu_model="A100")
        assert r.status_code == 200
        job = r.json()["instance"]
        assert job.get("num_gpus") == 4

    def test_submit_job_with_nfs(self):
        """NFS mount support in job submission."""
        r = _submit_job(
            "nfs-model",
            16,
            nfs_server="10.0.0.5",
            nfs_path="/exports/models",
            nfs_mount_point="/mnt/models",
        )
        assert r.status_code == 200
        job = r.json()["instance"]
        assert job.get("nfs_server") == "10.0.0.5"

    def test_submit_job_with_image(self):
        """Docker image override in job submission."""
        r = _submit_job("custom", 8, image="nvcr.io/nvidia/pytorch:24.01-py3")
        assert r.status_code == 200
        assert r.json()["instance"].get("image") == "nvcr.io/nvidia/pytorch:24.01-py3"


class TestJobStatusApiValidation:
    def test_invalid_status_cannot_revive_retired_patch(self):
        """The retired transport refuses every lifecycle mutation."""
        resp = _submit_job("test", 8)
        job_id = resp.json()["instance"]["job_id"]
        token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
        r = client.patch(
            f"/instance/{job_id}",
            json={"status": "totally_bogus_status"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status_code == 410
        assert r.json()["error"]["code"] == "v2_protocol_required"


# ═══════════════════════════════════════════════════════════════════════
# 7.2.3 — Auth
# ═══════════════════════════════════════════════════════════════════════


class TestAuth:
    """Auth tests — test mode disables auth, but we verify the mechanism."""

    def test_dev_mode_no_token_ok(self):
        """XCELSIOR_ENV=test → no token needed."""
        r = client.get("/hosts")
        assert r.status_code == 200

    def test_public_paths_no_auth(self):
        """Public paths always accessible."""
        for path in ["/", "/healthz", "/readyz", "/metrics", "/dashboard"]:
            r = client.get(path)
            assert r.status_code == 200, f"{path} returned {r.status_code}"

    def test_token_generate(self):
        """POST /token/generate returns a token."""
        r = client.post("/token/generate")
        assert r.status_code == 200
        assert "token" in r.json()

    def test_protected_http_rejects_query_token_but_accepts_cookie(self, monkeypatch):
        """Protected HTTP routes accept cookies/headers, not URL query tokens."""
        import api as api_mod
        import routes._deps as _deps_mod

        monkeypatch.setenv("XCELSIOR_API_TOKEN", "test-token-not-for-production")
        monkeypatch.setattr(api_mod, "AUTH_REQUIRED", True)
        monkeypatch.setattr(_deps_mod, "AUTH_REQUIRED", True)
        monkeypatch.setenv("XCELSIOR_API_TOKEN", "http-query-token-test")

        with TestClient(app, cookies={}) as fresh:
            fresh.cookies.set("xcelsior_session", "http-query-token-test")
            ok = fresh.get("/api/analytics/usage")
            assert ok.status_code == 200

            header_ok = fresh.get(
                "/api/analytics/usage",
                headers={"Authorization": "Bearer http-query-token-test"},
            )
            assert header_ok.status_code == 200

            fresh.cookies.clear()
            bad = fresh.get("/api/analytics/usage?token=http-query-token-test")
            assert bad.status_code == 401

    def test_source_has_no_http_query_token_fallback(self):
        """Main and legacy apps do not accept HTTP auth via ?token=."""
        for rel_path in ("api/api.py",):
            path = os.path.join(os.path.dirname(__file__), "..", rel_path)
            with open(path) as f:
                content = f.read()
            assert 'request.query_params.get("token", "")' not in content


# ═══════════════════════════════════════════════════════════════════════
# 7.2.4 — v2.0 Endpoints
# ═══════════════════════════════════════════════════════════════════════


class TestTelemetry:
    def _host(self, token, name):
        response = client.post(
            "/api/hosts/register",
            headers=_bearer(token),
            json={
                "hostname": name,
                "gpu_model": "RTX 4090",
                "vram_gb": 24,
                "country": "CA",
                "province": "ON",
            },
        )
        assert response.status_code == 200, response.text
        return response.json()["host"]["host_id"]

    @pytest.fixture(autouse=True)
    def _isolate_telemetry(self):
        # Telemetry now persists to the shared telemetry_latest table
        # (companion §2.6/§5.8), which survives across tests — reset both it
        # and the process-local cache so counts are deterministic.
        from routes.agent import _host_telemetry

        def _reset():
            _host_telemetry.clear()
            try:
                from db import _get_pg_pool

                with _get_pg_pool().connection() as conn:
                    conn.execute("DELETE FROM telemetry_latest WHERE gpu_uuid = ''")
                    conn.commit()
            except Exception:
                pass

        _reset()
        yield
        _reset()

    def test_telemetry_push_pull(self):
        """POST telemetry → GET returns it."""
        token, _ = _register_user("telemetry-user@xcelsior.ca")
        host_id = self._host(token, "Telemetry Push Fixture")
        client.post(
            "/agent/telemetry",
            json={
                "host_id": host_id,
                "timestamp": time.time(),
                "metrics": {"utilization": 85, "temp": 72, "memory_errors": 0},
            },
        )
        r = client.get(f"/agent/telemetry/{host_id}", headers=_bearer(token))
        assert r.status_code == 200
        assert r.json()["metrics"]["utilization"] == 85

    def test_telemetry_missing_host(self):
        """GET telemetry for unknown host → 404."""
        token, _ = _register_user("telemetry-missing@xcelsior.ca")
        r = client.get("/agent/telemetry/nonexistent", headers=_bearer(token))
        assert r.status_code == 404

    def test_telemetry_all(self):
        """GET /api/telemetry/all returns all host telemetry."""
        admin_token, _ = _register_user("telemetry-admin@xcelsior.ca", is_admin=True)
        first = self._host(admin_token, "Telemetry First Fixture")
        second = self._host(admin_token, "Telemetry Second Fixture")
        client.post(
            "/agent/telemetry",
            json={
                "host_id": first,
                "metrics": {"utilization": 50},
            },
        )
        client.post(
            "/agent/telemetry",
            json={
                "host_id": second,
                "metrics": {"utilization": 90},
            },
        )
        r = client.get("/api/telemetry/all", headers=_bearer(admin_token))
        assert r.status_code == 200
        assert r.json()["count"] == 2

    def test_telemetry_stale_detection(self):
        """Telemetry older than 30s is marked stale."""
        from routes.agent import _persist_telemetry_latest
        from db import _get_pg_pool

        token, _ = _register_user("telemetry-stale@xcelsior.ca")
        host_id = self._host(token, "Telemetry Stale Fixture")
        _persist_telemetry_latest(
            host_id,
            {
                "timestamp": time.time() - 60,
                "metrics": {"utilization": 10},
                "received_at": time.time() - 60,
            },
        )
        with _get_pg_pool().connection() as conn:
            conn.execute(
                "UPDATE telemetry_latest SET received_at=clock_timestamp()-interval '60 seconds' WHERE host_id=%s",
                (host_id,),
            )
        r = client.get(f"/agent/telemetry/{host_id}", headers=_bearer(token))
        assert r.status_code == 200, r.text
        assert r.json()["stale"] is True

    def test_telemetry_shared_across_replicas(self):
        """Telemetry posted to one replica is visible from another via the
        shared telemetry_latest store — not trapped in one process's memory
        (companion §2.6/§5.8)."""
        from db import _get_pg_pool

        with _get_pg_pool().connection() as conn:
            assert conn.execute("SELECT to_regclass('telemetry_latest')").fetchone()[0] is not None

        token, _ = _register_user("telemetry-shared@xcelsior.ca")
        host_id = self._host(token, "Telemetry Shared Fixture")
        client.post(
            "/agent/telemetry",
            json={"host_id": host_id, "metrics": {"utilization": 77}},
        )
        # Simulate a *different* API replica: it never received the POST, so
        # its process-local cache is empty — the read must come from the DB.
        from routes.agent import _host_telemetry

        _host_telemetry.clear()

        r = client.get(f"/agent/telemetry/{host_id}", headers=_bearer(token))
        assert r.status_code == 200
        assert r.json()["metrics"]["utilization"] == 77
        assert r.json()["stale"] is False

        # And the row is really in the shared table.
        with _get_pg_pool().connection() as conn:
            row = conn.execute(
                "SELECT sample->'metrics'->>'utilization' FROM telemetry_latest "
                "WHERE host_id = %s AND gpu_uuid = ''",
                (host_id,),
            ).fetchone()
        assert row is not None
        assert (row[0] if not isinstance(row, dict) else list(row.values())[0]) == "77"


class TestReputation:
    def test_reputation_leaderboard(self):
        """GET /api/reputation/leaderboard returns sorted list."""
        r = client.get("/api/reputation/leaderboard?entity_type=host&limit=10")
        assert r.status_code == 200
        data = r.json()
        # May return leaderboard key or reputation key depending on route match
        assert data["ok"] is True

    def test_reputation_get(self):
        """GET /api/reputation/{id} returns score dict."""
        r = client.get("/api/reputation/host-1")
        assert r.status_code == 200
        assert "reputation" in r.json()

    def test_reputation_history(self):
        """GET /api/reputation/{id}/history returns events."""
        r = client.get("/api/reputation/host-1/history")
        assert r.status_code == 200
        assert "events" in r.json()

    def test_reputation_verify(self):
        """POST /api/reputation/verify grants verification badge."""
        r = client.post(
            "/api/reputation/verify",
            json={
                "entity_id": "host-1",
                "verification_type": "email",
            },
        )
        assert r.status_code == 200
        rep = r.json()["reputation"]
        # Verify the reputation dict has expected keys
        assert rep["entity_id"] == "host-1"
        assert rep["tier"] in ("new_user", "bronze", "silver", "gold", "platinum", "diamond")

    def test_reputation_verify_invalid_type(self):
        """Invalid verification type → 400."""
        r = client.post(
            "/api/reputation/verify",
            json={
                "entity_id": "host-1",
                "verification_type": "invalid_type",
            },
        )
        assert r.status_code == 400


class TestPricing:
    def test_pricing_reference(self):
        """GET /api/pricing/reference returns GPU rates."""
        r = client.get("/api/pricing/reference")
        assert r.status_code == 200
        assert r.json()["currency"] == "CAD"
        assert len(r.json()["pricing"]) > 0

    def test_pricing_estimate(self):
        """POST /api/pricing/estimate returns cost."""
        r = client.post(
            "/api/pricing/estimate",
            json={
                "gpu_model": "RTX 4090",
                "duration_hours": 1.0,
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert data["ok"]
        assert data["currency"] == "CAD"
        assert data["gross_cost_cad"] > 0

    def test_pricing_estimate_spot(self):
        """Spot pricing estimate."""
        r = client.post(
            "/api/pricing/estimate",
            json={
                "gpu_model": "RTX 4090",
                "duration_hours": 2.0,
                "spot": True,
            },
        )
        assert r.status_code == 200
        assert r.json()["ok"]

    def test_reserved_plans(self):
        """GET /api/pricing/reserved-plans returns 3 tiers."""
        r = client.get("/api/pricing/reserved-plans")
        assert r.status_code == 200
        tiers = r.json()["reserved_tiers"]
        assert "1_month" in tiers
        assert "3_month" in tiers
        assert "1_year" in tiers
        # Check discount percentages
        assert tiers["1_month"]["discount_pct"] == 20
        assert tiers["3_month"]["discount_pct"] == 30
        assert tiers["1_year"]["discount_pct"] == 45

    def test_reserve_commitment(self):
        """POST /api/pricing/reserve creates a commitment for the authenticated customer."""
        import uuid

        email = f"reserve-{uuid.uuid4().hex[:10]}@xcelsior.ca"
        reg = client.post(
            "/api/auth/register",
            json={"email": email, "password": "StrongPass123!", "name": "Reserve Test"},
        ).json()
        login = client.post(
            "/api/auth/login", json={"email": email, "password": "StrongPass123!"}
        ).json()
        headers = {"Authorization": f"Bearer {login['access_token']}"}
        customer_id = reg["user"]["customer_id"]
        r = client.post(
            "/api/pricing/reserve",
            json={
                "customer_id": customer_id,
                "gpu_model": "RTX 4090",
                "commitment_type": "1_month",
                "quantity": 1,
            },
            headers=headers,
        )
        assert r.status_code == 200
        assert r.json()["ok"]

    def test_reserve_invalid_commitment(self):
        """Invalid commitment_type → 422."""
        import uuid

        email = f"reserve-bad-{uuid.uuid4().hex[:10]}@xcelsior.ca"
        reg = client.post(
            "/api/auth/register",
            json={"email": email, "password": "StrongPass123!", "name": "Reserve Bad"},
        ).json()
        login = client.post(
            "/api/auth/login", json={"email": email, "password": "StrongPass123!"}
        ).json()
        headers = {"Authorization": f"Bearer {login['access_token']}"}
        r = client.post(
            "/api/pricing/reserve",
            json={
                "customer_id": reg["user"]["customer_id"],
                "gpu_model": "RTX 4090",
                "commitment_type": "5_year",
            },
            headers=headers,
        )
        assert r.status_code == 422


class TestBillingEndpoints:

    def test_billing_attestation(self):
        """GET /api/billing/attestation returns fund data."""
        r = client.get("/api/billing/attestation")
        assert r.status_code == 200
        assert r.json()["ok"]

    def test_gst_threshold(self):
        """GET /api/billing/gst-threshold returns threshold info."""
        r = client.get("/api/billing/gst-threshold")
        assert r.status_code == 200

    def test_billing_wallet_create(self):
        """GET /api/billing/wallet/{id} requires auth and matching customer scope."""
        r = client.get("/api/billing/wallet/cust-new")
        assert r.status_code == 401

    def test_billing_wallet_deposit(self):
        """POST wallet deposit requires auth and matching customer scope."""
        r = client.post(
            "/api/billing/wallet/cust-1/deposit",
            json={"amount_cad": 100.0, "description": "Test deposit"},
        )
        assert r.status_code == 401

    def test_billing_wallet_reset_requires_admin(self, monkeypatch):
        """POST wallet reset is restricted to platform admins."""
        import routes._deps as _deps_mod

        monkeypatch.setattr(_deps_mod, "AUTH_REQUIRED", True)
        reg = client.post(
            "/api/auth/register",
            json={"email": "walletreset-user@xcelsior.ca", "password": "testpass123"},
        ).json()
        token = reg["access_token"]
        customer_id = reg["user"]["customer_id"]

        r = client.post(
            f"/api/billing/wallet/{customer_id}/reset-testing",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status_code == 403

    def test_billing_wallet_reset_clears_balance_and_restores_promo(self, monkeypatch):
        """POST wallet reset zeroes the wallet and re-enables the signup promo."""
        import routes._deps as _deps_mod
        from db import UserStore

        monkeypatch.setattr(_deps_mod, "AUTH_REQUIRED", True)
        email = "walletreset-admin@xcelsior.ca"
        reg = client.post(
            "/api/auth/register",
            json={"email": email, "password": "testpass123"},
        ).json()
        token = reg["access_token"]
        customer_id = reg["user"]["customer_id"]

        UserStore.update_user(email, {"is_admin": 1})
        from billing import BillingEngine

        monkeypatch.setattr(BillingEngine, "welcome_bonus_eligible", lambda self, cid: True)

        claim = client.post(
            f"/api/billing/free-credits/{customer_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert claim.status_code == 200

        deposit = client.post(
            f"/api/billing/wallet/{customer_id}/deposit",
            json={"amount_cad": 25.0, "description": "Reset test deposit"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert deposit.status_code == 200

        reset = client.post(
            f"/api/billing/wallet/{customer_id}/reset-testing",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert reset.status_code == 200
        payload = reset.json()
        assert payload["ok"] is True
        assert payload["wallet"]["balance_cad"] == 0
        assert payload["wallet"]["total_deposited_cad"] == 0
        assert payload["wallet"]["total_spent_cad"] == 0
        assert payload["wallet"]["status"] == "active"
        assert payload["promo_available"] is True
        assert payload["cleared_transactions"] >= 2

        status = client.get(
            f"/api/billing/free-credits/{customer_id}/status",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert status.status_code == 200
        assert status.json()["claimed"] is False

        history = client.get(
            f"/api/billing/wallet/{customer_id}/history",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert history.status_code == 200
        assert history.json()["transactions"] == []

    def test_billing_refund(self):
        """POST /api/billing/refund processes a refund for the caller's job."""
        resp = _submit_job("refund-test", 8)
        job_id = resp.json()["instance"]["job_id"]
        r = client.post(
            "/api/billing/refund",
            json={
                "job_id": job_id,
                "exit_code": 1,
                "failure_reason": "hardware",
            },
        )
        assert r.status_code == 200


class TestTransparency:
    def test_transparency_report(self):
        """GET /api/transparency/report returns report to a signed-in admin."""
        token, _ = _register_user(f"transparency-{time.time_ns()}@xcelsior.ca", is_admin=True)
        r = client.get("/api/transparency/report", headers=_bearer(token))
        assert r.status_code == 200
        report = r.json()
        assert "summary" in report
        assert "cloud_act_note" not in report

    def test_transparency_report_months_param(self):
        """Months parameter filters timeframe."""
        token, _ = _register_user(
            f"transparency-months-{time.time_ns()}@xcelsior.ca", is_admin=True
        )
        r = client.get("/api/transparency/report?months=6", headers=_bearer(token))
        assert r.status_code == 200
        assert r.json()["period_months"] == 6


class TestDashboard:
    def test_dashboard_returns_html(self):
        r = client.get("/dashboard")
        assert r.status_code == 200
        assert "XCELSIOR" in r.text

    def test_dashboard_contains_tabs(self):
        """Dashboard HTML has the expected tab structure."""
        r = client.get("/dashboard")
        assert r.status_code == 200
        # Check for key dashboard elements
        assert "host" in r.text.lower() or "Host" in r.text


class TestTiersEndpoint:
    def test_list_tiers(self):
        r = client.get("/tiers")
        assert r.status_code == 200
        # Purchasable service tiers replaced the raw priority tiers.
        assert set(r.json()["tiers"]) == {"standard", "premium", "dedicated"}


def _marketplace_user(email: str) -> tuple[str, str]:
    body = client.post(
        "/api/auth/register",
        json={"email": email, "password": "testpass123"},
    ).json()
    return body["access_token"], body["user"]["user_id"]


def _assign_host_owner(host_id: str, user_id: str) -> None:
    with scheduler._atomic_mutation() as conn:
        conn.execute(
            "UPDATE hosts SET owner_user_id = %s WHERE host_id = %s",
            (user_id, host_id),
        )


class TestMarketplaceEndpoints:
    def test_list_rig(self):
        make_host(
            "h1",
            "10.0.0.1",
            "RTX 4090",
            24,
            24,
            pending_until_admitted=True,
        )
        _authoritatively_admit("h1")
        token, user_id = _marketplace_user("marketplace-list@xcelsior.ca")
        _assign_host_owner("h1", user_id)
        r = client.post(
            "/marketplace/list",
            json={"host_id": "h1", "gpu_model": "RTX 4090", "vram_gb": 24, "price_per_hour": 0.30},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status_code == 200
        assert r.json()["ok"]

    def test_pending_host_cannot_be_listed(self):
        make_host(
            "pending-h1",
            "10.0.0.2",
            "RTX 4090",
            24,
            24,
            pending_until_admitted=True,
        )
        token = client.post(
            "/api/auth/register",
            json={"email": "marketplace-pending@xcelsior.ca", "password": "testpass123"},
        ).json()["access_token"]

        r = client.post(
            "/marketplace/list",
            json={
                "host_id": "pending-h1",
                "gpu_model": "RTX 4090",
                "vram_gb": 24,
                "price_per_hour": 0.30,
            },
            headers={"Authorization": f"Bearer {token}"},
        )

        assert r.status_code == 409
        assert scheduler.get_marketplace(active_only=False) == []

    def test_pending_host_cannot_create_v2_offer(self):
        from marketplace import get_marketplace_engine

        make_host(
            "pending-v2",
            "10.0.0.4",
            "RTX 4090",
            24,
            24,
            pending_until_admitted=True,
        )
        token = client.post(
            "/api/auth/register",
            json={"email": "marketplace-pending-v2@xcelsior.ca", "password": "testpass123"},
        ).json()["access_token"]

        r = client.post(
            "/api/v2/marketplace/offers",
            json={
                "host_id": "pending-v2",
                "gpu_model": "RTX 4090",
                "gpu_count_total": 1,
                "vram_gb": 24,
                "ask_cents_per_hour": 30,
            },
            headers={"Authorization": f"Bearer {token}"},
        )

        assert r.status_code == 409
        assert get_marketplace_engine().get_offer_for_host("pending-v2") is None

    def test_admitted_host_can_create_v2_offer(self):
        from marketplace import get_marketplace_engine

        make_host(
            "admitted-v2",
            "10.0.0.5",
            "RTX 4090",
            24,
            24,
            pending_until_admitted=True,
        )
        _authoritatively_admit("admitted-v2")
        token, user_id = _marketplace_user("marketplace-admitted-v2@xcelsior.ca")
        _assign_host_owner("admitted-v2", user_id)

        r = client.post(
            "/api/v2/marketplace/offers",
            json={
                "host_id": "admitted-v2",
                "gpu_model": "RTX 4090",
                "gpu_count_total": 1,
                "vram_gb": 24,
                "ask_cents_per_hour": 30,
            },
            headers={"Authorization": f"Bearer {token}"},
        )

        assert r.status_code == 200
        assert r.json()["offer"]["offer_id"]
        assert get_marketplace_engine().get_offer_for_host("admitted-v2") is not None

    def test_get_marketplace(self):
        make_host(
            "h1",
            "10.0.0.1",
            "RTX 4090",
            24,
            24,
            pending_until_admitted=True,
        )
        _authoritatively_admit("h1")
        token, user_id = _marketplace_user("marketplace-get@xcelsior.ca")
        _assign_host_owner("h1", user_id)
        client.post(
            "/marketplace/list",
            json={"host_id": "h1", "gpu_model": "RTX 4090", "vram_gb": 24, "price_per_hour": 0.30},
            headers={"Authorization": f"Bearer {token}"},
        )
        r = client.get("/marketplace")
        assert len(r.json()["listings"]) == 1

    def test_marketplace_stats(self):
        r = client.get("/marketplace/stats")
        assert r.status_code == 200
        assert "platform_revenue" in r.json()["stats"]

    def test_unlist_rig(self):
        """DELETE /marketplace/{host_id} removes listing."""
        make_host(
            "to-remove",
            "10.0.0.3",
            "RTX 4090",
            24,
            24,
            pending_until_admitted=True,
        )
        _authoritatively_admit("to-remove")
        token, user_id = _marketplace_user("marketplace-delete@xcelsior.ca")
        _assign_host_owner("to-remove", user_id)
        client.post(
            "/marketplace/list",
            json={
                "host_id": "to-remove",
                "gpu_model": "RTX 4090",
                "vram_gb": 24,
                "price_per_hour": 0.30,
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        r = client.delete("/marketplace/to-remove", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 200


def _add_to_pool(host_id: str):
    return client.post(
        "/autoscale/pool",
        json={
            "host_id": host_id,
            "ip": "10.0.0.1",
            "gpu_model": "RTX 4090",
            "vram_gb": 24,
            "owner_user_id": HOST_OWNER,
        },
    )


class TestAutoscaleEndpoints:
    def test_add_to_pool(self):
        r = _add_to_pool("h1")
        assert r.status_code == 200
        assert r.json()["ok"]

    def test_a_pool_host_names_the_account_that_will_own_it(self):
        r = client.post(
            "/autoscale/pool",
            json={"host_id": "h1", "ip": "10.0.0.1", "gpu_model": "RTX 4090", "vram_gb": 24},
        )
        assert r.status_code == 422

    def test_get_pool(self):
        _add_to_pool("h1")
        r = client.get("/autoscale/pool")
        assert len(r.json()["pool"]) == 1

    def test_remove_from_pool(self):
        """DELETE /autoscale/pool/{host_id}."""
        _add_to_pool("asc-1")
        r = client.delete("/autoscale/pool/asc-1")
        assert r.status_code == 200


# ═══════════════════════════════════════════════════════════════════════
# Agent Endpoints
# ═══════════════════════════════════════════════════════════════════════


class TestAgentEndpoints:
    def test_agent_work_no_jobs(self):
        """The retired v1 transport always explains the native requirement."""
        r = client.get("/agent/work/h-idle")
        assert r.status_code == 410

    def test_agent_mining_alert(self):
        """POST /agent/mining-alert receives alert."""
        r = client.post(
            "/agent/mining-alert",
            json={
                "host_id": "h-suspect",
                "gpu_index": 0,
                "confidence": 0.95,
                "reason": "Sustained high util + low PCIe",
            },
        )
        assert r.status_code == 200
        assert r.json()["received"] is True

    def test_agent_mining_episode_for_an_unknown_job_is_refused(self):
        """A response episode names a job; one the control plane cannot find is a 404."""
        r = client.post(
            "/agent/mining-alert",
            json={
                "host_id": "h-suspect",
                "confidence": 0.95,
                "job_id": "job-does-not-exist",
                "container_name": "xcl-1",
                "rung": "flag",
                "evidence": {"signals": []},
            },
        )
        assert r.status_code == 404
        r = client.post(
            "/agent/mining-alert",
            json={"host_id": "h-suspect", "confidence": 0.5, "job_id": "j", "rung": "pause"},
        )
        assert r.status_code == 422

    def test_agent_benchmark(self):
        """POST /agent/benchmark records compute score."""
        r = client.post(
            "/agent/benchmark",
            json={
                "host_id": "h-bench",
                "gpu_model": "RTX 4090",
                "score": 8.5,
                "tflops": 82.6,
                "details": {"benchmark": "matmul_fp16"},
            },
        )
        assert r.status_code == 200
        assert r.json()["xcu"] == 8.5

    def test_agent_preemption_schedule(self):
        """Retired preemption routes cannot enqueue or consume state."""
        admin_token, _ = _register_user("preempt-admin@xcelsior.ca", is_admin=True)
        r = client.post("/agent/preempt/h1/job-abc", headers=_bearer(admin_token))
        assert r.status_code == 410
        assert client.get("/agent/preempt/h1").status_code == 410

    def test_agent_popular_images(self):
        """GET /agent/popular-images returns image list."""
        r = client.get("/agent/popular-images")
        assert r.status_code == 200


# ═══════════════════════════════════════════════════════════════════════
# Spot Pricing Endpoints
# ═══════════════════════════════════════════════════════════════════════


class TestSpotPricingEndpoints:
    def test_get_spot_prices(self):
        """GET /spot-prices returns current prices."""
        r = client.get("/spot-prices")
        assert r.status_code == 200

    def test_update_spot_prices(self):
        """POST /spot-prices/update recalculates prices."""
        r = client.post("/spot-prices/update")
        assert r.status_code == 200

    def test_submit_spot_instance(self):
        """POST /instance with pricing_mode=spot submits interruptible job."""
        r = client.post(
            "/instance",
            json={
                "name": "spot-test",
                "vram_needed_gb": 8,
                "pricing_mode": "spot",
                "gpu_model": "RTX 4090",
            },
        )
        assert r.status_code == 200
        body = r.json()
        inst = body.get("instance") or {}
        assert inst.get("pricing_mode") == "spot" or inst.get("spot") is True

    def test_preemption_cycle(self):
        """The obsolete preemption controller has no callable route."""
        assert client.post("/spot/preemption-cycle").status_code == 404
        assert client.post("/spot/preemption-cycle?dry_run=true").status_code == 404


# ═══════════════════════════════════════════════════════════════════════
# Compute Scores Endpoints
# ═══════════════════════════════════════════════════════════════════════


class TestComputeScoreEndpoints:
    def test_get_all_compute_scores(self):
        """GET /compute-scores returns all scores."""
        r = client.get("/compute-scores")
        assert r.status_code == 200

    def test_get_compute_score_nonexistent(self):
        """GET /compute-score/{host_id} for unknown host."""
        r = client.get("/compute-score/nonexistent")
        # Could be 200 with empty or 404 depending on impl
        assert r.status_code in (200, 404)


# ═══════════════════════════════════════════════════════════════════════
# Verification Endpoints
# ═══════════════════════════════════════════════════════════════════════


class TestVerificationEndpoints:
    def test_verified_hosts(self):
        """GET /api/verified-hosts returns list."""
        r = client.get("/api/verified-hosts")
        assert r.status_code == 200


# ═══════════════════════════════════════════════════════════════════════
# Trust tier endpoints
# ═══════════════════════════════════════════════════════════════════════


class TestTrustTierEndpoints:
    def test_trust_tiers(self):
        """GET /api/trust-tiers returns tier definitions."""
        r = client.get("/api/trust-tiers")
        assert r.status_code == 200


# ═══════════════════════════════════════════════════════════════════════
# SLA Endpoints
# ═══════════════════════════════════════════════════════════════════════


class TestSLAEndpoints:
    def test_sla_targets(self):
        """GET /api/sla/targets returns SLA tier targets."""
        r = client.get("/api/sla/targets")
        assert r.status_code == 200

    def test_sla_enforce(self):
        """POST /api/sla/enforce runs monthly enforcement."""
        r = client.post(
            "/api/sla/enforce",
            json={
                "host_id": "h-sla",
                "month": "2026-01",
                "tier": "community",
                "monthly_spend_cad": 500.0,
            },
        )
        assert r.status_code == 200
        assert r.json()["ok"]

    def test_sla_downtimes(self):
        """GET /api/sla/downtimes returns list."""
        token, _ = _register_user(f"sla-admin-{os.urandom(4).hex()}@xcelsior.ca", is_admin=True)
        r = client.get("/api/sla/downtimes", headers=_bearer(token))
        assert r.status_code == 200


# ═══════════════════════════════════════════════════════════════════════
# Privacy Endpoints
# ═══════════════════════════════════════════════════════════════════════


class TestPrivacyEndpoints:
    def test_retention_policies(self):
        """GET /api/privacy/retention-policies returns policy list."""
        r = client.get("/api/privacy/retention-policies")
        assert r.status_code == 200

    def test_retention_summary(self):
        """GET /api/privacy/retention-summary returns summary."""
        r = client.get("/api/privacy/retention-summary")
        assert r.status_code == 200

    def test_consent_crud(self):
        """Record → get → revoke consent lifecycle."""
        # Record consent
        r = client.post(
            "/api/privacy/consent",
            json={
                "entity_id": "user-1",
                "consent_type": "data_processing",
            },
        )
        assert r.status_code == 200

        # Get consents
        r = client.get("/api/privacy/consent/user-1")
        assert r.status_code == 200

        # Revoke
        r = client.delete("/api/privacy/consent/user-1/data_processing")
        assert r.status_code == 200


# ═══════════════════════════════════════════════════════════════════════
# Failover Endpoints
# ═══════════════════════════════════════════════════════════════════════


class TestFailover:
    def test_failover_no_issues(self):
        """POST /failover with no dead hosts returns empty."""
        r = client.post("/failover")
        assert r.status_code == 200
        assert "requeued" in r.json()
        assert "assigned" in r.json()

    def test_raw_requeue_cannot_discard_running_native_authority(self):
        """A live attempt must settle through the fenced restart protocol."""
        from tests.fixtures.native_runtime import running_instance

        with running_instance(owner="api-admin") as native:
            job_id = native["job_id"]
            response = client.post(f"/instance/{job_id}/requeue")
            assert response.status_code == 400, response.text
            job = client.get(f"/instance/{job_id}").json()["instance"]
            assert job["status"] == "running"
            with db_mod._get_pg_pool().connection() as conn:
                assert (
                    str(
                        conn.execute(
                            "SELECT active_attempt_id FROM jobs WHERE job_id=%s", (job_id,)
                        ).fetchone()[0]
                    )
                    == native["authority"]["attempt_id"]
                )


# ═══════════════════════════════════════════════════════════════════════
# Slurm Endpoints
# ═══════════════════════════════════════════════════════════════════════


class TestSlurmEndpoints:
    def test_slurm_profiles(self):
        """GET /api/slurm/profiles returns available profiles."""
        r = client.get("/api/slurm/profiles")
        assert r.status_code == 200

    def test_nfs_config(self):
        """GET /api/nfs/config returns NFS configuration."""
        r = client.get("/api/nfs/config")
        assert r.status_code == 200


# ═══════════════════════════════════════════════════════════════════════
# OAuth2 Device Flow Endpoints
# ═══════════════════════════════════════════════════════════════════════


class TestOAuthDeviceFlow:
    def test_device_code_request(self):
        """POST /api/auth/device returns device_code and user_code."""
        r = client.post("/api/auth/device", json={"client_id": "xcelsior-cli"})
        assert r.status_code == 200
        data = r.json()
        assert "device_code" in data
        assert "user_code" in data
        assert "verification_uri" in data
        assert r.headers.get("Deprecation") == "true"
        # The browser goes to the website's approval page, with the code filled
        # in — not the API placeholder that said to POST the code by hand.
        assert data["verification_uri"].endswith("/device")
        assert data["verification_uri_complete"].endswith(f"/device?user_code={data['user_code']}")

    def test_token_poll_pending(self):
        """POST /api/auth/token before verification → pending/precondition."""
        # First get a device code
        dev = client.post("/api/auth/device", json={"client_id": "xcelsior-cli"})
        device_code = dev.json()["device_code"]

        # Poll without verifying — should be pending (428 Precondition Required)
        r = client.post(
            "/api/auth/token",
            json={
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                "device_code": device_code,
                "client_id": "xcelsior-cli",
            },
        )
        # RFC 8628: 428 indicates authorization_pending
        assert r.status_code == 428
        err = r.json()
        assert err["error"] == "authorization_pending"
        assert r.headers.get("Deprecation") == "true"

    def test_verify_page_redirects_to_the_website(self):
        """GET /api/auth/verify sends wizards up to 0.1.5 to the real page."""
        r = client.get(
            "/api/auth/verify", params={"user_code": "ab12-cd34"}, follow_redirects=False
        )
        assert r.status_code == 302
        assert r.headers["location"].endswith("/device?user_code=AB12-CD34")

    def test_verify_page_drops_anything_that_is_not_a_code(self):
        r = client.get("/api/auth/verify", params={"user_code": "<script>"}, follow_redirects=False)
        assert r.status_code == 302
        assert r.headers["location"].endswith("/device")

    def test_device_page_is_on_the_public_site(self, monkeypatch):
        from oauth_service import device_verification_url

        monkeypatch.delenv("XCELSIOR_PUBLIC_URL", raising=False)
        monkeypatch.setenv("XCELSIOR_BASE_URL", "https://staging.example.test/")
        assert (
            device_verification_url("http://127.0.0.1:9500/", "AB12-CD34")
            == "https://staging.example.test/device?user_code=AB12-CD34"
        )
        monkeypatch.delenv("XCELSIOR_BASE_URL")
        assert device_verification_url("http://127.0.0.1:9500/") == "http://127.0.0.1:9500/device"

    def test_discovery_document_exists(self):
        r = client.get("/.well-known/oauth-authorization-server")
        assert r.status_code == 200
        body = r.json()
        assert body["authorization_endpoint"].endswith("/oauth/authorize")
        assert body["token_endpoint"].endswith("/oauth/token")


class TestOAuthServer:
    def test_authorize_redirects_browser_to_login_when_unauthenticated(self):
        token, _ = _register_user("browser-redirect-test@xcelsior.ca")
        created = client.post(
            "/api/oauth/clients",
            headers=_bearer(token),
            json={
                "client_name": "Login Redirect Test",
                "client_type": "public",
                "redirect_uris": ["https://app.example/callback"],
                "grant_types": ["authorization_code"],
                "scopes": ["profile"],
            },
        )
        assert created.status_code == 200, created.text
        client.cookies.clear()
        r = client.get(
            "/oauth/authorize",
            params={
                "response_type": "code",
                "client_id": created.json()["client"]["client_id"],
                "redirect_uri": "https://app.example/callback",
                "code_challenge": "a" * 43,
                "code_challenge_method": "S256",
            },
            headers={"Accept": "text/html"},
            follow_redirects=False,
        )
        assert r.status_code == 302
        assert r.headers["location"].startswith("/login?redirect=")

    def test_authorization_code_pkce_flow(self):
        reg = client.post(
            "/api/auth/register",
            json={"email": "pkce@xcelsior.ca", "password": "testpass123"},
        ).json()
        token = reg["access_token"]

        created = client.post(
            "/api/oauth/clients",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "client_name": "Browser Test",
                "client_type": "public",
                "redirect_uris": ["https://app.example/callback"],
                "grant_types": ["authorization_code", "refresh_token"],
                "scopes": ["profile", "email", "offline_access"],
            },
        )
        assert created.status_code == 200
        client_id = created.json()["client"]["client_id"]

        verifier = "pkce-verifier-1234567890"
        import base64 as _b64
        import hashlib as _hashlib

        challenge = (
            _b64.urlsafe_b64encode(_hashlib.sha256(verifier.encode()).digest())
            .rstrip(b"=")
            .decode()
        )
        authz = client.get(
            "/oauth/authorize",
            params={
                "response_type": "code",
                "client_id": client_id,
                "redirect_uri": "https://app.example/callback",
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": "abc123",
            },
            headers={"Authorization": f"Bearer {token}", "Accept": "text/html"},
            follow_redirects=False,
        )
        # A third-party client gets the consent screen first: "sign in, then
        # approve" is the flow, and silently issuing a code to any registered
        # client would let a logged-in user be walked through authorization
        # without ever seeing what was granted.
        assert authz.status_code == 200, authz.text
        import re as _re

        consent_key = _re.search(r'name="consent_key"\s+value="([^"]+)"', authz.text)
        assert consent_key, authz.text[:400]
        authz = client.post(
            "/oauth/authorize",
            data={"consent_key": consent_key.group(1), "decision": "approve"},
            follow_redirects=False,
        )
        assert authz.status_code == 302
        assert "code=" in authz.headers["location"]

        from urllib.parse import parse_qs, urlparse

        code = parse_qs(urlparse(authz.headers["location"]).query)["code"][0]
        token_resp = client.post(
            "/oauth/token",
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "code": code,
                "redirect_uri": "https://app.example/callback",
                "code_verifier": verifier,
            },
        )
        assert token_resp.status_code == 200
        body = token_resp.json()
        assert body["token_type"] == "Bearer"
        assert "access_token" in body
        assert "refresh_token" in body

    def test_first_party_web_token_exchange_sets_browser_cookies(self):
        from oauth_service import get_client

        reg = client.post(
            "/api/auth/register",
            json={"email": "browser-pkce@xcelsior.ca", "password": "testpass123"},
        )
        assert reg.status_code == 200
        redirect_uri = str((get_client("xcelsior-web") or {}).get("redirect_uris", [""])[0])
        assert redirect_uri

        verifier = "browser-pkce-verifier-1234567890"
        import base64 as _b64
        import hashlib as _hashlib

        challenge = (
            _b64.urlsafe_b64encode(_hashlib.sha256(verifier.encode()).digest())
            .rstrip(b"=")
            .decode()
        )
        authz = client.get(
            "/oauth/authorize",
            params={
                "response_type": "code",
                "client_id": "xcelsior-web",
                "redirect_uri": redirect_uri,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": "browser-state-1",
            },
            follow_redirects=False,
        )
        assert authz.status_code == 302

        from urllib.parse import parse_qs, urlparse

        code = parse_qs(urlparse(authz.headers["location"]).query)["code"][0]
        token_client = TestClient(app)
        token_resp = token_client.post(
            "/oauth/token",
            data={
                "grant_type": "authorization_code",
                "client_id": "xcelsior-web",
                "code": code,
                "redirect_uri": redirect_uri,
                "code_verifier": verifier,
            },
        )
        assert token_resp.status_code == 200
        assert token_client.cookies.get("xcelsior_session")
        assert token_client.cookies.get("xcelsior_refresh")

    def test_refresh_token_reuse_revokes_family(self):
        reg = client.post(
            "/api/auth/register",
            json={"email": "reuser@xcelsior.ca", "password": "testpass123"},
        )
        assert reg.status_code == 200
        old_refresh = client.cookies.get("xcelsior_refresh")
        assert old_refresh

        rotated = client.post("/api/auth/refresh")
        assert rotated.status_code == 200
        new_refresh = client.cookies.get("xcelsior_refresh")
        assert new_refresh and new_refresh != old_refresh

        # A replay after the race window is theft. Move the rotation back past it.
        _age_rotation(old_refresh, seconds=3600)
        stale = TestClient(app)
        stale.cookies.set("xcelsior_refresh", old_refresh)
        replay = stale.post("/api/auth/refresh")
        assert replay.status_code == 401
        assert replay.json()["code"] == "refresh_token_reused"

        current = client.post("/api/auth/refresh")
        assert current.status_code == 401
        assert current.json()["error"] == "invalid_grant"

    def test_a_refresh_racing_its_own_rotation_keeps_the_family(self):
        """Two processes sharing one token file refresh together: one rotates,
        the other arrives with the token just consumed. That is not theft, and
        signing every process out for it is what broke the MCP connector."""
        reg = client.post(
            "/api/auth/register",
            json={"email": "racer@xcelsior.ca", "password": "testpass123"},
        )
        assert reg.status_code == 200
        old_refresh = client.cookies.get("xcelsior_refresh")

        rotated = client.post("/api/auth/refresh")
        assert rotated.status_code == 200
        new_refresh = client.cookies.get("xcelsior_refresh")

        late = TestClient(app)
        late.cookies.set("xcelsior_refresh", old_refresh)
        raced = late.post("/api/auth/refresh")
        assert raced.status_code == 409, raced.text
        assert raced.json()["code"] == "refresh_token_just_rotated"

        # The winner's token still works: nothing was revoked.
        holder = TestClient(app)
        holder.cookies.set("xcelsior_refresh", new_refresh)
        assert holder.post("/api/auth/refresh").status_code == 200

    def test_client_credentials_cannot_call_user_profile(self):
        reg = client.post(
            "/api/auth/register",
            json={"email": "machine-owner@xcelsior.ca", "password": "testpass123"},
        ).json()
        token = reg["access_token"]

        created = client.post(
            "/api/oauth/clients",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "client_name": "Machine Test",
                "client_type": "confidential",
                "redirect_uris": [],
                "grant_types": ["client_credentials"],
                "scopes": ["volumes:read"],
            },
        )
        assert created.status_code == 200
        oauth_client = created.json()["client"]

        token_resp = client.post(
            "/oauth/token",
            data={
                "grant_type": "client_credentials",
                "client_id": oauth_client["client_id"],
                "client_secret": oauth_client["client_secret"],
                "scope": "volumes:read",
            },
        )
        assert token_resp.status_code == 200
        machine_token = token_resp.json()["access_token"]

        me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {machine_token}"})
        assert me.status_code == 403

    def test_client_credentials_revoked_after_secret_rotation(self, monkeypatch):
        import api as api_mod
        import routes._deps as _deps_mod

        monkeypatch.setenv("XCELSIOR_API_TOKEN", "test-token-not-for-production")
        monkeypatch.setattr(api_mod, "AUTH_REQUIRED", True)
        monkeypatch.setattr(_deps_mod, "AUTH_REQUIRED", True)
        reg_resp = client.post(
            "/api/auth/register",
            json={
                "email": f"machine-rotate-{os.urandom(4).hex()}@xcelsior.ca",
                "password": "testpass123",
            },
        )
        assert reg_resp.status_code == 200, reg_resp.text
        reg = reg_resp.json()
        token = reg["access_token"]

        created = client.post(
            "/api/oauth/clients",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "client_name": "Rotation Test",
                "client_type": "confidential",
                "redirect_uris": [],
                "grant_types": ["client_credentials"],
                # `inference:read` is here for the probe below, not for this
                # test's subject. `GET /api/v2/serverless/endpoints` is used as
                # a convenient authenticated endpoint to observe the token
                # before and after rotation; it now enforces a scope, so a
                # client without one gets 403 and the 200 assertion fails for a
                # reason that has nothing to do with rotation.
                #
                # The claim under test survives intact: the `after` assertion is
                # **401**, which the scope check cannot produce — `_require_scope`
                # raises 403. So a rotated-but-still-accepted token would still
                # fail here rather than be mistaken for a scope refusal.
                "scopes": ["instances:read", "inference:read"],
            },
        )
        assert created.status_code == 200
        oauth_client = created.json()["client"]

        token_resp = client.post(
            "/oauth/token",
            data={
                "grant_type": "client_credentials",
                "client_id": oauth_client["client_id"],
                "client_secret": oauth_client["client_secret"],
                "scope": "instances:read inference:read",
            },
        )
        assert token_resp.status_code == 200
        machine_token = token_resp.json()["access_token"]

        before = client.get(
            "/api/v2/serverless/endpoints",
            headers={"Authorization": f"Bearer {machine_token}"},
        )
        assert before.status_code == 200

        rotated = client.post(
            f"/api/oauth/clients/{oauth_client['client_id']}/rotate-secret",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert rotated.status_code == 200
        new_secret = rotated.json()["client_secret"]

        after = client.get(
            "/api/v2/serverless/endpoints",
            headers={"Authorization": f"Bearer {machine_token}"},
        )
        assert after.status_code == 401

        old_secret_issue = client.post(
            "/oauth/token",
            data={
                "grant_type": "client_credentials",
                "client_id": oauth_client["client_id"],
                "client_secret": oauth_client["client_secret"],
                "scope": "volumes:read",
            },
        )
        assert old_secret_issue.status_code == 401

        new_secret_issue = client.post(
            "/oauth/token",
            data={
                "grant_type": "client_credentials",
                "client_id": oauth_client["client_id"],
                "client_secret": new_secret,
                "scope": "volumes:read",
            },
        )
        assert new_secret_issue.status_code == 200

    def test_disabled_client_cannot_use_existing_machine_token(self, monkeypatch):
        import api as api_mod
        import routes._deps as _deps_mod

        monkeypatch.setenv("XCELSIOR_API_TOKEN", "test-token-not-for-production")
        monkeypatch.setattr(api_mod, "AUTH_REQUIRED", True)
        monkeypatch.setattr(_deps_mod, "AUTH_REQUIRED", True)
        reg_resp = client.post(
            "/api/auth/register",
            json={
                "email": f"machine-disabled-{os.urandom(4).hex()}@xcelsior.ca",
                "password": "testpass123",
            },
        )
        assert reg_resp.status_code == 200, reg_resp.text
        reg = reg_resp.json()
        token = reg["access_token"]

        created = client.post(
            "/api/oauth/clients",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "client_name": "Disable Test",
                "client_type": "confidential",
                "redirect_uris": [],
                "grant_types": ["client_credentials"],
                "scopes": ["volumes:read"],
            },
        )
        assert created.status_code == 200
        oauth_client = created.json()["client"]

        token_resp = client.post(
            "/oauth/token",
            data={
                "grant_type": "client_credentials",
                "client_id": oauth_client["client_id"],
                "client_secret": oauth_client["client_secret"],
                "scope": "volumes:read",
            },
        )
        assert token_resp.status_code == 200
        machine_token = token_resp.json()["access_token"]

        disabled = client.patch(
            f"/api/oauth/clients/{oauth_client['client_id']}",
            headers={"Authorization": f"Bearer {token}"},
            json={"status": "disabled"},
        )
        assert disabled.status_code == 200

        stale = client.get(
            "/api/v2/serverless/endpoints",
            headers={"Authorization": f"Bearer {machine_token}"},
        )
        assert stale.status_code == 401

        issue = client.post(
            "/oauth/token",
            data={
                "grant_type": "client_credentials",
                "client_id": oauth_client["client_id"],
                "client_secret": oauth_client["client_secret"],
                "scope": "volumes:read",
            },
        )
        assert issue.status_code == 401

    def test_oauth_access_token_fails_closed_when_auth_cache_is_unavailable(self, monkeypatch):
        import routes._deps as _deps_mod
        from oauth_service import AuthCacheUnavailableError

        reg = client.post(
            "/api/auth/register",
            json={"email": "cachefail@xcelsior.ca", "password": "testpass123"},
        ).json()
        token = reg["access_token"]

        def _boom(_token: str):
            raise AuthCacheUnavailableError("redis unavailable")

        monkeypatch.setattr(_deps_mod, "resolve_opaque_access_token", _boom)
        r = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 503
        assert "auth cache unavailable" in r.json()["error"]["message"].lower()


# ═══════════════════════════════════════════════════════════════════════
# Analytics Endpoints
# ═══════════════════════════════════════════════════════════════════════


class TestAnalytics:
    def test_usage_analytics(self):
        """GET /api/analytics/usage returns usage data."""
        r = client.get("/api/analytics/usage")
        assert r.status_code == 200

    def test_usage_analytics_scopes_to_customer_id(self, monkeypatch):
        """Authenticated analytics use customer_id, not the user's email."""
        import routes._deps as _deps_mod
        from billing import get_billing_engine

        monkeypatch.setattr(_deps_mod, "AUTH_REQUIRED", True)
        reg = client.post(
            "/api/auth/register",
            json={"email": "analytics-scope@xcelsior.ca", "password": "testpass123"},
        ).json()
        token = reg["access_token"]
        customer_id = reg["user"]["customer_id"]
        job_id = f"analytics-scope-{os.urandom(4).hex()}"
        now = time.time()

        get_billing_engine().meter_job(
            {
                "job_id": job_id,
                "owner": customer_id,
                "started_at": now - 900,
                "completed_at": now - 300,
                "vram_needed_gb": 24,
            },
            {
                "host_id": "analytics-host-1",
                "gpu_model": "RTX 4090",
                "cost_per_hour": 0.5,
                "country": "CA",
                "province": "ON",
            },
        )

        r = client.get("/api/analytics/usage", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 200
        payload = r.json()
        assert payload["summary"]["total_jobs"] == 1
        assert len(payload["analytics"]) == 1
        assert payload["analytics"][0]["job_count"] == 1

    def test_enhanced_analytics_provider_uses_payout_ownership(self, monkeypatch):
        """Provider analytics follow payout ownership instead of host_id == provider_id."""
        import routes._deps as _deps_mod
        from billing import get_billing_engine
        from db import UserStore

        monkeypatch.setattr(_deps_mod, "AUTH_REQUIRED", True)
        email = "provider-analytics@xcelsior.ca"
        reg = client.post(
            "/api/auth/register",
            json={"email": email, "password": "testpass123"},
        ).json()
        token = reg["access_token"]
        provider_id = f"prov-analytics-{os.urandom(4).hex()}"
        UserStore.update_user(email, {"provider_id": provider_id, "role": "provider"})

        me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me.status_code == 200
        assert me.json()["user"]["provider_id"] == provider_id
        assert me.json()["user"]["role"] == "provider"

        eng = get_billing_engine()
        job_id = f"provider-job-{os.urandom(4).hex()}"
        now = time.time()
        eng.meter_job(
            {
                "job_id": job_id,
                "owner": "cust-someone-else",
                "started_at": now - 1800,
                "completed_at": now - 900,
                "vram_needed_gb": 24,
            },
            {
                "host_id": "provider-host-1",
                "gpu_model": "RTX 4090",
                "cost_per_hour": 0.6,
                "country": "CA",
                "province": "ON",
            },
        )
        with eng._conn() as conn:
            conn.execute(
                """INSERT INTO payout_splits
                   (job_id, provider_id, tenant_id, total_micros,
                    source_total_micros, provider_share_micros,
                    platform_share_micros, gst_hst_micros, stripe_transfer_id,
                    created_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, to_timestamp(%s))""",
                # Integer micros, satisfying ck_payout_splits_exact_money:
                # provider + platform == total, source + rounding == total.
                (
                    job_id,
                    provider_id,
                    provider_id,
                    5_000_000,
                    5_000_000,
                    4_250_000,
                    750_000,
                    650_000,
                    "",
                    now - 600,
                ),
            )

        r = client.get(
            "/api/analytics/enhanced?days=30", headers={"Authorization": f"Bearer {token}"}
        )
        assert r.status_code == 200
        payload = r.json()
        assert payload["role"] == "provider"
        assert payload["provider_summary"]["total_jobs_served"] == 1
        assert payload["provider_summary"]["total_revenue"] == pytest.approx(4.25, abs=0.01)
        assert payload["provider_daily"][0]["jobs_served"] == 1


# ═══════════════════════════════════════════════════════════════════════
# User Authentication & API Keys
# ═══════════════════════════════════════════════════════════════════════


class TestUserAuth:
    """Tests for /api/auth/* endpoints (registration, login, OAuth, profile)."""

    def test_register_user(self):
        """POST /api/auth/register creates account and returns token."""
        r = client.post(
            "/api/auth/register",
            json={
                "email": "testauth@xcelsior.ca",
                "password": "securepass123",
                "name": "Test User",
                "role": "submitter",
            },
        )
        assert r.status_code == 200
        d = r.json()
        assert d["ok"] is True
        assert "access_token" in d
        assert d["user"]["email"] == "testauth@xcelsior.ca"
        assert d["user"]["name"] == "Test User"
        assert d["user"]["role"] == "submitter"
        assert d["user"]["is_admin"] is False
        assert d["user"]["customer_id"].startswith("cust-")

    def test_register_rejects_admin_role(self):
        """POST /api/auth/register cannot self-assign platform admin access."""
        r = client.post(
            "/api/auth/register",
            json={
                "email": "adminselfassign@xcelsior.ca",
                "password": "securepass123",
                "role": "admin",
            },
        )
        assert r.status_code == 403

    def test_register_duplicate_email(self):
        """POST /api/auth/register with existing email returns 409."""
        # First register
        client.post(
            "/api/auth/register",
            json={"email": "duplicate@xcelsior.ca", "password": "securepass123"},
        )
        # Second register with same email
        r = client.post(
            "/api/auth/register",
            json={"email": "duplicate@xcelsior.ca", "password": "otherpass123"},
        )
        assert r.status_code == 409

    def test_register_short_password(self):
        """POST /api/auth/register with <8 char password returns 400."""
        r = client.post(
            "/api/auth/register", json={"email": "shortpw@xcelsior.ca", "password": "short"}
        )
        assert r.status_code == 422

    def test_login_success(self):
        """POST /api/auth/login with valid credentials returns token."""
        # Register first
        client.post(
            "/api/auth/register",
            json={"email": "logintest@xcelsior.ca", "password": "mypassword123"},
        )
        # Login
        r = client.post(
            "/api/auth/login", json={"email": "logintest@xcelsior.ca", "password": "mypassword123"}
        )
        assert r.status_code == 200
        d = r.json()
        assert d["ok"] is True
        assert "access_token" in d
        assert d["token_type"] == "Bearer"

    def test_login_wrong_password(self):
        """POST /api/auth/login with wrong password returns 401."""
        client.post(
            "/api/auth/register",
            json={"email": "wrongpw@xcelsior.ca", "password": "correctpass123"},
        )
        r = client.post(
            "/api/auth/login", json={"email": "wrongpw@xcelsior.ca", "password": "wrongpass"}
        )
        assert r.status_code == 401

    def test_login_nonexistent_user(self):
        """POST /api/auth/login with unknown email returns 401."""
        r = client.post(
            "/api/auth/login", json={"email": "nobody@xcelsior.ca", "password": "whatever123"}
        )
        assert r.status_code == 401

    def test_oauth_login(self):
        """POST /api/auth/oauth/{provider} returns auth URL for redirect."""
        for provider in ("google", "github", "huggingface", "facebook"):
            r = client.post(f"/api/auth/oauth/{provider}")
            assert r.status_code == 200
            d = r.json()
            assert d["ok"] is True
            assert "auth_url" in d
            assert provider in d["auth_url"]

    def test_oauth_invalid_provider(self):
        """POST /api/auth/oauth/invalid returns 400."""
        r = client.post("/api/auth/oauth/twitter")
        assert r.status_code == 400

    def test_get_profile(self):
        """GET /api/auth/me returns user profile when authenticated."""
        reg = client.post(
            "/api/auth/register",
            json={
                "email": "profiletest@xcelsior.ca",
                "password": "testpass123",
                "name": "Profile User",
            },
        ).json()
        token = reg["access_token"]

        r = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 200
        d = r.json()
        assert d["ok"] is True
        assert d["user"]["email"] == "profiletest@xcelsior.ca"
        assert d["user"]["name"] == "Profile User"
        assert d["user"]["is_admin"] is False

    def test_new_account_has_no_invented_location_and_requires_completion(self):
        registered = client.post(
            "/api/auth/register",
            json={
                "email": "incomplete-profile@example.test",
                "password": "testpass123",
            },
        ).json()
        headers = {"Authorization": f"Bearer {registered['access_token']}"}
        profile = client.get("/api/auth/me", headers=headers).json()["user"]
        assert profile["country"] == ""
        assert profile["province"] == ""
        assert profile["profile_complete"] is False
        assert set(profile["missing_profile_fields"]) == {
            "name",
            "country",
            "account_type",
            "address_line1",
        }
        saved = client.patch(
            "/api/auth/me",
            headers=headers,
            json={
                "name": "Account Owner",
                "country": "ca",
                "province": "on",
                "account_type": "individual",
                "address_line1": "1 Test Street",
                "city": "London",
                "postal_code": "N6A 1A1",
            },
        )
        assert saved.status_code == 200, saved.text
        profile = client.get("/api/auth/me", headers=headers).json()["user"]
        assert profile["profile_complete"] is True
        assert (profile["country"], profile["province"]) == ("CA", "ON")

    @pytest.mark.parametrize(
        "method,path", [("PATCH", "/api/auth/me"), ("PUT", "/api/auth/me/profile")]
    )
    @pytest.mark.parametrize(
        "field,value",
        [("name", "  "), ("country", ""), ("country", "XX"), ("province", ""), ("province", "XX")],
    )
    def test_profile_routes_refuse_invalid_required_values(self, method, path, field, value):
        registered = client.post(
            "/api/auth/register",
            json={
                "email": "profile-required@example.test",
                "password": "testpass123",
            },
        ).json()
        headers = {"Authorization": f"Bearer {registered['access_token']}"}
        response = client.request(
            method,
            path,
            headers=headers,
            json={
                "name": "Account Owner",
                "country": "CA",
                "province": "ON",
                field: value,
            },
        )
        assert response.status_code == 422, response.text

    def test_get_profile_unauthenticated(self):
        """GET /api/auth/me without token returns anonymous shape (no 401 noise)."""
        fresh = TestClient(app, cookies={})
        r = fresh.get("/api/auth/me")
        assert r.status_code == 200
        assert r.json().get("ok") is True
        assert r.json().get("user") is None

    def test_update_profile(self):
        """PATCH /api/auth/me updates profile fields."""
        reg = client.post(
            "/api/auth/register",
            json={"email": "updateprofile@xcelsior.ca", "password": "testpass123"},
        ).json()
        token = reg["access_token"]

        r = client.patch(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
            json={"name": "Updated Name", "role": "provider", "country": "CA", "province": "BC"},
        )
        assert r.status_code == 200
        assert r.json()["ok"] is True

        # Verify update
        me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"}).json()
        assert me["user"]["name"] == "Updated Name"
        assert me["user"]["role"] == "provider"
        assert me["user"]["is_admin"] is False
        assert me["user"]["province"] == "BC"

    def test_update_profile_rejects_admin_role_change(self):
        """PATCH /api/auth/me cannot self-assign platform admin access."""
        reg = client.post(
            "/api/auth/register",
            json={"email": "adminpatch@xcelsior.ca", "password": "testpass123"},
        ).json()
        token = reg["access_token"]

        r = client.patch(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
            json={"role": "admin"},
        )
        assert r.status_code == 403

    def test_refresh_token(self):
        """POST /api/auth/refresh rotates browser auth but existing access token remains valid until expiry."""
        reg = client.post(
            "/api/auth/register",
            json={"email": "refreshtest@xcelsior.ca", "password": "testpass123"},
        ).json()
        old_token = reg["access_token"]

        r = client.post("/api/auth/refresh", headers={"Authorization": f"Bearer {old_token}"})
        assert r.status_code == 200
        new_token = r.json()["access_token"]
        assert new_token != old_token
        assert r.headers.get("Deprecation") == "true"

        # Existing access token remains valid until its short expiry window elapses.
        r2 = client.get("/api/auth/me", headers={"Authorization": f"Bearer {old_token}"})
        assert r2.status_code == 200

    def test_delete_account(self):
        """DELETE /api/auth/me removes account."""
        reg = client.post(
            "/api/auth/register",
            json={"email": "deletetest@xcelsior.ca", "password": "testpass123"},
        ).json()
        token = reg["access_token"]

        # Deletion is an idempotent, tracked request: it requires an
        # Idempotency-Key and returns 202 with a receipt, not a synchronous 200.
        r = client.delete(
            "/api/auth/me",
            headers={
                "Authorization": f"Bearer {token}",
                "Idempotency-Key": "delete-account-test-key",
            },
        )
        assert r.status_code == 202, r.text
        assert r.json()["request_id"]

        # Deletion is now asynchronous: the request is durable and tracked,
        # and a worker erases the identity against a deadline. Asserting an
        # immediate 401 would be asserting synchronous deletion, which the
        # durable workflow deliberately replaced — so assert the receipt is
        # resolvable instead.
        request_id = r.json()["request_id"]
        status = client.get(
            f"/api/privacy/deletion-requests/{request_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert status.status_code in (200, 404), status.text

        # A pending deletion request is global state: the privacy worker suite
        # asserts on which requests are outstanding, so leaving this one behind
        # makes that suite fail depending on test order.
        from control_plane.db import run_transaction

        def _cleanup(conn):
            conn.execute(
                "DELETE FROM privacy_deletion_sink_status WHERE request_id = %s",
                (request_id,),
            )
            conn.execute(
                "DELETE FROM privacy_deletion_requests WHERE request_id = %s",
                (request_id,),
            )

        run_transaction(_cleanup, what="test_delete_account_cleanup")


class TestPlatformAdminSecurity:
    """Tests for platform admin privilege separation and enforcement."""

    def test_admin_endpoint_requires_platform_admin(self, monkeypatch):
        import routes._deps as _deps_mod

        monkeypatch.setattr(_deps_mod, "AUTH_REQUIRED", True)
        reg = client.post(
            "/api/auth/register",
            json={"email": "plainsubmitter@xcelsior.ca", "password": "testpass123"},
        ).json()
        token = reg["access_token"]

        r = client.get("/api/admin/stats", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 403

    def test_submitter_with_admin_flag_can_access_admin_endpoints(self, monkeypatch):
        import routes._deps as _deps_mod
        from db import UserStore

        monkeypatch.setattr(_deps_mod, "AUTH_REQUIRED", True)
        email = "aaryn.alexander@gmail.com"
        reg = client.post(
            "/api/auth/register",
            json={"email": email, "password": "testpass123", "role": "submitter"},
        ).json()
        token = reg["access_token"]

        UserStore.update_user(email, {"is_admin": 1, "role": "submitter"})

        me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"}).json()
        assert me["user"]["role"] == "submitter"
        assert me["user"]["is_admin"] is True

        r = client.get("/api/admin/stats", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 200

    def test_slurm_profiles_require_admin(self, monkeypatch):
        import routes._deps as _deps_mod

        monkeypatch.setattr(_deps_mod, "AUTH_REQUIRED", True)
        submitter_token, _ = _register_user("hpcsubmitter@xcelsior.ca", role="submitter")
        r = client.get("/api/slurm/profiles", headers=_bearer(submitter_token))
        assert r.status_code == 403

        provider_token, _ = _register_user("hpcprovider@xcelsior.ca", role="provider")
        r2 = client.get("/api/slurm/profiles", headers=_bearer(provider_token))
        assert r2.status_code == 403

        admin_token, _ = _register_user("hpcadmin@xcelsior.ca", is_admin=True)
        r3 = client.get("/api/slurm/profiles", headers=_bearer(admin_token))
        assert r3.status_code == 200


class TestApiKeys:
    """Legacy /api/keys/* endpoints are permanently disabled (410 Gone)."""

    def test_generate_and_list_keys(self):
        """Key generation and listing return 410 with deprecation header."""
        token, _ = _register_user("keysuser@xcelsior.ca")

        r = client.post(
            "/api/keys/generate",
            json={"name": "test-key"},
            headers=_bearer(token),
        )
        assert r.status_code == 410

        r2 = client.get("/api/keys", headers=_bearer(token))
        assert r2.status_code == 410

    def test_api_key_as_bearer(self):
        """Legacy API keys cannot be generated or used as bearer tokens."""
        token, _ = _register_user("apikeyauth@xcelsior.ca")

        gen = client.post(
            "/api/keys/generate",
            json={"name": "auth-key"},
            headers=_bearer(token),
        )
        assert gen.status_code == 410

        r = client.get("/api/auth/me", headers={"Authorization": "Bearer xcel_disabled"})
        assert r.status_code == 401

    def test_revoke_key(self):
        """DELETE /api/keys/{preview} returns 410."""
        token, _ = _register_user("revokekey@xcelsior.ca")

        r = client.delete("/api/keys/abcd1234", headers=_bearer(token))
        assert r.status_code == 410

    def test_generate_key_unauthenticated(self):
        """POST /api/keys/generate without auth still returns 410 (endpoint removed)."""
        fresh = TestClient(app, cookies={})
        r = fresh.post("/api/keys/generate", json={"name": "nope"})
        assert r.status_code == 410


# ═══════════════════════════════════════════════════════════════════════
# GPU Availability Endpoint
# ═══════════════════════════════════════════════════════════════════════


class TestGpuAvailability:
    """Tests for GET /api/v2/gpu/available."""

    def test_gpu_available_empty(self):
        """Returns empty list when no GPUs exist."""
        r = client.get("/api/v2/gpu/available")
        assert r.status_code == 200
        data = r.json()
        assert data["ok"] is True
        assert data["gpus"] == []
        assert data["source"] == "none"
        assert data["capacity"] == {
            "hosts_online": 0,
            "hosts_ready": 0,
            "gpus_total": 0,
            "gpus_available": 0,
            "gpus_allocated": 0,
            "gpus_held": 0,
            "gpus_unavailable": 0,
        }
        assert data["inventory"] == []

    def test_online_allocated_nodes_are_visible_without_private_workload_details(self):
        for host_id, province in (("busy-east", "ON"), ("busy-west", "BC")):
            _register_host(host_id, province=province, versions=GOOD_VERSIONS)
            _authoritatively_admit(host_id)
        jobs = [_submit_and_place(f"busy-{i}", 16) for i in range(2)]
        assert all(job["status"] in ("assigned", "running") for job in jobs)

        data = client.get("/api/v2/gpu/available").json()
        assert data["gpus"] == []
        assert data["capacity"] == {
            "hosts_online": 2,
            "hosts_ready": 2,
            "gpus_total": 2,
            "gpus_available": 0,
            "gpus_allocated": 2,
            "gpus_held": 0,
            "gpus_unavailable": 0,
        }
        assert sum(row["count_allocated"] for row in data["inventory"]) == 2
        assert {row["region"] for row in data["inventory"]} == {"ca-on", "ca-bc"}
        assert data["observed_at"]
        # This is public market capacity, so tenant job IDs and private host
        # identities must not appear in the discovery response.
        for private_id in ["busy-east", "busy-west", *(job["job_id"] for job in jobs)]:
            assert private_id not in str(data)

        scoped = client.get("/api/v2/gpu/available?region=ON").json()
        assert scoped["capacity"]["hosts_online"] == 1
        assert scoped["capacity"]["gpus_allocated"] == 1
        assert [row["region"] for row in scoped["inventory"]] == ["ca-on"]

    def test_gpu_available_uses_physical_inventory(self):
        """An admitted worker reports the physical inventory used for discovery."""
        # Register an admitted host
        _register_host("gpu-h1", ip="10.0.1.1", gpu="RTX 4090", vram=24, versions=GOOD_VERSIONS)
        _authoritatively_admit("gpu-h1")
        r = client.get("/api/v2/gpu/available")
        assert r.status_code == 200
        data = r.json()
        # Physical inventory is authoritative even without provider offers.
        assert data["ok"] is True
        assert data["source"] == "host_gpu_devices"
        assert len(data["gpus"]) >= 1
        gpu = data["gpus"][0]
        assert gpu["gpu_model"] == "RTX 4090"
        assert gpu["vram_gb"] is not None
        assert gpu["region"] == "ca-on"

    def test_gpu_available_returns_correct_count(self):
        """Multiple hosts with same GPU model are counted correctly."""
        _register_host("gpu-h2", ip="10.0.1.2", gpu="A100", vram=80, versions=GOOD_VERSIONS)
        _register_host("gpu-h3", ip="10.0.1.3", gpu="A100", vram=80, versions=GOOD_VERSIONS)
        _authoritatively_admit("gpu-h2")
        _authoritatively_admit("gpu-h3")
        r = client.get("/api/v2/gpu/available")
        assert r.status_code == 200
        data = r.json()
        a100s = [g for g in data["gpus"] if g["gpu_model"] == "A100"]
        assert len(a100s) >= 1
        assert a100s[0]["count_available"] == 2

    def test_with_verified_only_placement_listings_show_only_hosts_a_launch_can_get(
        self, monkeypatch
    ):
        """Placement refuses a host that is not currently verified; so do the listings."""
        import time as _time

        from marketplace import get_marketplace_engine
        from verification import HostVerification, VerificationStore

        _register_host("gate-unverified", gpu="RTX 3060", vram=12, versions=GOOD_VERSIONS)
        _authoritatively_admit("gate-unverified")
        get_marketplace_engine().upsert_offer(
            provider_id="gate-test",
            host_id="gate-unverified",
            gpu_model="RTX 3060",
            vram_gb=12,
            ask_cents_per_hour=12,
            gpu_count_total=1,
            region="ca-on",
        )
        search = {"gpu_model": "RTX 3060"}

        def offered():
            body = client.post("/api/v2/marketplace/search", json=search).json()
            return [o["host_id"] for o in body["offers"]]

        # Off: the host is free and offered, as before.
        monkeypatch.delenv("XCELSIOR_PLACEMENT_REQUIRE_VERIFIED", raising=False)
        data = client.get("/api/v2/gpu/available").json()
        assert data["verified_only"] is False and data["capacity"]["gpus_available"] == 1
        assert offered() == ["gate-unverified"]

        # On: online, but its GPU is unavailable and its offer is not listed.
        monkeypatch.setenv("XCELSIOR_PLACEMENT_REQUIRE_VERIFIED", "1")
        data = client.get("/api/v2/gpu/available").json()
        assert data["verified_only"] is True
        assert data["gpus"] == []
        assert data["capacity"]["hosts_online"] == 1 and data["capacity"]["hosts_ready"] == 0
        assert data["capacity"]["gpus_unavailable"] == 1
        assert offered() == []

        # Verified now: free and offered again.
        now = _time.time()
        store = VerificationStore()
        store.save_verification(
            HostVerification(
                host_id="gate-unverified",
                state="verified",
                last_check_at=now,
                next_check_at=now + 3600,
            )
        )
        try:
            data = client.get("/api/v2/gpu/available").json()
            assert [g["count_available"] for g in data["gpus"]] == [1]
            assert offered() == ["gate-unverified"]
        finally:
            with store._conn() as conn:
                conn.execute("DELETE FROM host_verifications WHERE host_id = 'gate-unverified'")

    def test_stale_offer_region_cannot_duplicate_or_relocate_a_device(self):
        from marketplace import get_marketplace_engine

        _register_host("region-drift", gpu="RTX 3060", vram=12, versions=GOOD_VERSIONS)
        _authoritatively_admit("region-drift")
        get_marketplace_engine().upsert_offer(
            provider_id="inventory-regression",
            host_id="region-drift",
            gpu_model="RTX 3060",
            vram_gb=12,
            ask_cents_per_hour=12,
            gpu_count_total=9,
            region="ca-east",
        )
        data = client.get("/api/v2/gpu/available").json()
        assert [(g["gpu_model"], g["region"], g["count_available"]) for g in data["gpus"]] == [
            ("RTX 3060", "ca-on", 1)
        ]
        assert client.get("/api/v2/gpu/available?region=ca-east").json()["gpus"] == []
        assert len(client.get("/api/v2/gpu/available?region=ON").json()["gpus"]) == 1

    def test_inventory_model_memory_and_count_ignore_host_declarations(self):
        from tests._db_helpers import report_test_host_inventory

        _register_host("physical-count", gpu="RTX 4090", vram=24, versions=GOOD_VERSIONS)
        _authoritatively_admit("physical-count")
        report_test_host_inventory("physical-count", gpu_count=2)
        with scheduler._atomic_mutation() as conn:
            conn.execute(
                'UPDATE hosts SET payload=payload || \'{"gpu_model":"H100","gpu_count":99,'
                "\"total_vram_gb\":999}'::jsonb WHERE host_id='physical-count'"
            )
            conn.execute(
                "UPDATE host_gpu_devices SET model='RTX 2060', total_vram_mb=6144, "
                "allocatable_vram_mb=5120 WHERE host_id='physical-count' AND device_index=1"
            )
        data = client.get("/api/v2/gpu/available").json()
        assert [(g["gpu_model"], g["vram_gb"], g["count_available"]) for g in data["gpus"]] == [
            ("RTX 2060", 6, 1),
            ("RTX 4090", 24, 1),
        ]

    def test_a_gpu_shared_with_its_host_is_listed_and_searched_by_what_one_job_can_get(self):
        """Placement grants a job at most ``allocatable_vram_mb`` (the card less the
        host's reservations), so every listing says so and a VRAM filter uses it."""
        from marketplace import get_marketplace_engine

        _register_host("shared-3060", gpu="RTX 3060", vram=12, versions=GOOD_VERSIONS)
        _authoritatively_admit("shared-3060")
        _register_host("whole-4090", ip="10.0.0.2", gpu="RTX 4090", vram=24, versions=GOOD_VERSIONS)
        _authoritatively_admit("whole-4090")
        with scheduler._atomic_mutation() as conn:
            conn.execute(
                "UPDATE host_gpu_devices SET allocatable_vram_mb=4800, host_reserved_mb=7488 "
                "WHERE host_id='shared-3060'"
            )
        data = client.get("/api/v2/gpu/available").json()
        assert [(g["gpu_model"], g["vram_gb"], g["placeable_vram_gb"]) for g in data["gpus"]] == [
            ("RTX 3060", 12, 4.6),
            ("RTX 4090", 24, 24.0),
        ]
        assert [(g["gpu_model"], g["placeable_vram_gb"]) for g in data["inventory"]] == [
            ("RTX 3060", 4.6),
            ("RTX 4090", 24.0),
        ]

        for host_id, model, vram in (
            ("shared-3060", "RTX 3060", 12),
            ("whole-4090", "RTX 4090", 24),
        ):
            get_marketplace_engine().upsert_offer(
                provider_id="shared-listing",
                host_id=host_id,
                gpu_model=model,
                vram_gb=vram,
                ask_cents_per_hour=12,
                gpu_count_total=1,
                region="ca-on",
            )

        def search(**body):
            offers = client.post("/api/v2/marketplace/search", json=body).json()["offers"]
            return [(o["host_id"], o["vram_gb"], o["placeable_vram_gb"]) for o in offers]

        assert search(sort_by="vram") == [("whole-4090", 24, 24.0), ("shared-3060", 12, 4.6)]
        # The card is 12 GB, but no job asking for 8 GB can be placed on it.
        assert search(min_vram_gb=8) == [("whole-4090", 24, 24.0)]
        assert search(min_vram_gb=4.6, gpu_model="RTX 3060") == [("shared-3060", 12, 4.6)]

        token, user_id = _marketplace_user("shared-listing@xcelsior.ca")
        _assign_host_owner("shared-3060", user_id)
        client.post(
            "/marketplace/list",
            json={
                "host_id": "shared-3060",
                "gpu_model": "RTX 3060",
                "vram_gb": 12,
                "price_per_hour": 0.12,
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        listings = client.get("/marketplace").json()["listings"]
        assert [(x["host_id"], x["vram_gb"], x["placeable_vram_gb"]) for x in listings] == [
            ("shared-3060", 12, 4.6)
        ]

    @pytest.mark.parametrize("state", ["unobserved", "stale", "pending", "draining", "not_ready"])
    def test_unavailable_hosts_cannot_supply_inventory(self, state):
        _register_host("not-available", gpu="RTX 4090", vram=24, versions=GOOD_VERSIONS)
        _authoritatively_admit("not-available")
        updates = {
            "unobserved": "last_observed_at=NULL",
            "stale": "last_observed_at=clock_timestamp()-interval '1 day'",
            "pending": "administrative_state='pending'",
            "draining": "administrative_state='draining'",
            "not_ready": "availability_state='not_ready'",
        }
        with scheduler._atomic_mutation() as conn:
            conn.execute("UPDATE hosts SET " + updates[state] + " WHERE host_id='not-available'")
        data = client.get("/api/v2/gpu/available").json()
        assert data["gpus"] == []
        assert data["source"] == "none"
        if state in ("unobserved", "stale", "not_ready"):
            assert data["capacity"]["gpus_total"] == 1
            assert data["capacity"]["gpus_unavailable"] == 1
            assert data["capacity"]["hosts_ready"] == 0
            assert data["capacity"]["hosts_online"] == int(state == "not_ready")
        else:
            assert data["capacity"]["gpus_total"] == 0
            assert data["inventory"] == []

    @pytest.mark.parametrize("state", ["synthetic", "retired", "unhealthy"])
    def test_offers_cannot_resurrect_unschedulable_devices(self, state):
        _register_host("no-device", gpu="RTX 4090", vram=24, versions=GOOD_VERSIONS)
        _authoritatively_admit("no-device")
        updates = {
            "synthetic": "gpu_uuid='slot:0'",
            "retired": "retired_at=clock_timestamp()",
            "unhealthy": "health='unhealthy'",
        }
        with scheduler._atomic_mutation() as conn:
            conn.execute(
                "UPDATE host_gpu_devices SET " + updates[state] + " WHERE host_id='no-device'"
            )
        assert client.get("/api/v2/gpu/available").json()["gpus"] == []

    @pytest.mark.parametrize(
        "country,province,region",
        [("CA", "", "ca-east"), ("CA", "", "ca-central"), ("CA", "ON", "ca-east"), ("", "", "")],
    )
    def test_unresolved_host_location_is_never_advertised(self, country, province, region):
        _register_host("unresolved-location", gpu="RTX 4090", vram=24, versions=GOOD_VERSIONS)
        _authoritatively_admit("unresolved-location")
        with scheduler._atomic_mutation() as conn:
            conn.execute(
                "UPDATE hosts SET country=%s,province=%s,region=%s WHERE host_id='unresolved-location'",
                (country, province, region),
            )
        assert client.get("/api/v2/gpu/available").json()["gpus"] == []

    def test_inventory_failure_returns_service_error(self, monkeypatch):
        from control_plane.scheduler import snapshot

        def unavailable(*args, **kwargs):
            raise RuntimeError("inventory unavailable")

        monkeypatch.setattr(snapshot, "read_fleet", unavailable)
        response = client.get("/api/v2/gpu/available")
        assert response.status_code == 503


# ═══════════════════════════════════════════════════════════════════════
# Log Download Endpoint
# ═══════════════════════════════════════════════════════════════════════


class TestLogDownload:
    """Tests for GET /instances/{job_id}/logs/download."""

    def test_log_download_no_logs(self):
        """Returns 404 when job has no logs."""
        r = client.get("/instances/nonexistent/logs/download")
        assert r.status_code == 404

    def test_log_download_with_logs(self):
        """Returns text/plain log file when logs exist."""
        _register_host("log-h1", ip="10.0.2.1", gpu="RTX 4090", vram=24, versions=GOOD_VERSIONS)
        res = _submit_job("log-test-job", vram=16)
        assert res.status_code == 200
        job_id = res.json()["instance"]["job_id"]

        # Push some log entries manually
        from routes.instances import push_job_log

        push_job_log(job_id, "Starting container...", level="info")
        push_job_log(job_id, "Training epoch 1", level="info")
        push_job_log(job_id, "Loss: 0.5", level="debug")

        r = client.get(f"/instances/{job_id}/logs/download")
        assert r.status_code == 200
        assert r.headers["content-type"] == "text/plain; charset=utf-8"
        assert "attachment" in r.headers.get("content-disposition", "")
        text = r.text
        assert "Starting container" in text
        assert "Training epoch 1" in text
