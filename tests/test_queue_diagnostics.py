"""Tests for scheduler queue-block diagnostics and renter notification pipeline.

Covers:
- _diagnose_queue_block reason codes for each failure mode
- _persist_queue_reason writing to job payload
- _notify_renter_queue_block throttle + notification creation
- Native queue release atomically persisting reasons and outbox events
- Edge cases: no job, empty hosts, partial admission, GPU model filtering
"""

import os
import time
import tempfile
import uuid
import logging

import pytest

_tmp_ctx = tempfile.TemporaryDirectory(prefix="xcelsior_diag_test_")
_tmpdir = _tmp_ctx.name
os.environ.setdefault("XCELSIOR_API_TOKEN", "")
os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ["XCELSIOR_DB_PATH"] = os.path.join(_tmpdir, "xcelsior.db")

import scheduler
from tests._db_helpers import make_host

# Patch file paths to temp directory
scheduler.HOSTS_FILE = os.path.join(_tmpdir, "hosts.json")
scheduler.JOBS_FILE = os.path.join(_tmpdir, "jobs.json")
scheduler.BILLING_FILE = os.path.join(_tmpdir, "billing.json")
scheduler.MARKETPLACE_FILE = os.path.join(_tmpdir, "marketplace.json")
scheduler.AUTOSCALE_POOL_FILE = os.path.join(_tmpdir, "autoscale_pool.json")
scheduler.SPOT_PRICES_FILE = os.path.join(_tmpdir, "spot_prices.json")
scheduler.COMPUTE_SCORES_FILE = os.path.join(_tmpdir, "compute_scores.json")
scheduler.LOG_FILE = os.path.join(_tmpdir, "xcelsior.log")

# Redirect file handler
for h in scheduler.log.handlers[:]:
    if isinstance(h, logging.FileHandler):
        scheduler.log.removeHandler(h)
        h.close()
_fh = logging.FileHandler(scheduler.LOG_FILE)
_fh.setLevel(logging.INFO)
scheduler.log.addHandler(_fh)


@pytest.fixture(autouse=True)
def clean_data():
    """Clean DB state and throttle caches before each test."""
    with scheduler._atomic_mutation() as conn:
        conn.execute("DELETE FROM hosts")
        conn.execute("DELETE FROM jobs")
        conn.execute("DELETE FROM state")
    # Clear all throttle dicts
    scheduler._job_error_notified.clear()
    scheduler._renter_notified.clear()
    yield


def _admit_host(host_id):
    """Mark a host as admitted so it can receive work."""
    from tests._db_helpers import admit_test_host

    admit_test_host(host_id)


# ── _diagnose_queue_block ────────────────────────────────────────────


class TestDiagnoseQueueBlock:
    """Unit tests for _diagnose_queue_block reason-code logic."""

    def test_none_job_returns_unknown(self):
        reason, detail = scheduler._diagnose_queue_block(None, [])
        assert reason == "unknown"

    def test_no_active_hosts(self):
        job = {"job_id": "j1", "vram_needed_gb": 8}
        reason, detail = scheduler._diagnose_queue_block(job, [])
        assert reason == "no_hosts_online"

    def test_no_active_hosts_all_dead(self):
        job = {"job_id": "j1", "vram_needed_gb": 8}
        hosts = [{"host_id": "h1", "status": "dead", "free_vram_gb": 24}]
        reason, _ = scheduler._diagnose_queue_block(job, hosts)
        assert reason == "no_hosts_online"

    def test_insufficient_vram(self):
        job = {"job_id": "j1", "vram_needed_gb": 48}
        hosts = [{"host_id": "h1", "status": "active", "free_vram_gb": 24, "admitted": True}]
        reason, detail = scheduler._diagnose_queue_block(job, hosts)
        assert reason == "insufficient_vram"
        assert "48" in detail

    def test_no_matching_gpu(self):
        job = {"job_id": "j1", "vram_needed_gb": 8, "gpu_model": "H100"}
        hosts = [
            {
                "host_id": "h1",
                "status": "active",
                "free_vram_gb": 24,
                "gpu_model": "RTX 4090",
                "admitted": True,
            }
        ]
        reason, detail = scheduler._diagnose_queue_block(job, hosts)
        assert reason == "gpu_upgrade_available"
        assert "H100" in detail

    def test_gpu_busy_when_host_fully_utilized(self):
        make_host("tower", "10.0.0.1", "RTX 3060", 12, 12)
        _admit_host("tower")
        running = scheduler.submit_job("busy", 0, gpu_model="RTX 3060")
        scheduler.update_job_status(running["job_id"], "running", host_id="tower")
        hosts = scheduler.list_hosts()
        job = {"job_id": "waiter", "vram_needed_gb": 0, "gpu_model": "RTX 3060"}
        reason, detail = scheduler._diagnose_queue_block(job, hosts)
        assert reason == "gpu_busy"
        assert "fully in use" in detail.lower() or "frees up" in detail.lower()

    def test_hosts_not_admitted(self):
        """Hosts match VRAM+GPU but aren't admitted."""
        job = {"job_id": "j1", "vram_needed_gb": 8}
        hosts = [{"host_id": "h1", "status": "active", "free_vram_gb": 24, "admitted": False}]
        reason, detail = scheduler._diagnose_queue_block(job, hosts)
        assert reason == "hosts_not_admitted"
        assert "provider has been notified" in detail.lower()

    def test_hosts_not_admitted_gpu_scoped(self):
        """Only the GPU-matching host is unadmitted; others are admitted but wrong GPU."""
        job = {"job_id": "j1", "vram_needed_gb": 8, "gpu_model": "A100"}
        hosts = [
            {
                "host_id": "h1",
                "status": "active",
                "free_vram_gb": 80,
                "gpu_model": "A100",
                "admitted": False,
            },
            {
                "host_id": "h2",
                "status": "active",
                "free_vram_gb": 24,
                "gpu_model": "RTX 4090",
                "admitted": True,
            },
        ]
        reason, _ = scheduler._diagnose_queue_block(job, hosts)
        assert reason == "hosts_not_admitted"

    def test_fallback_no_hosts_available(self):
        """Hosts match all criteria but allocate still fails (e.g. volume affinity)."""
        job = {"job_id": "j1", "vram_needed_gb": 8}
        hosts = [{"host_id": "h1", "status": "active", "free_vram_gb": 24, "admitted": True}]
        reason, _ = scheduler._diagnose_queue_block(job, hosts)
        assert reason == "no_hosts_available"

    def test_no_gpu_model_filter_skips_gpu_check(self):
        """Job with no gpu_model preference skips the GPU model filter."""
        job = {"job_id": "j1", "vram_needed_gb": 8}
        hosts = [
            {
                "host_id": "h1",
                "status": "active",
                "free_vram_gb": 24,
                "gpu_model": "A100",
                "admitted": True,
            }
        ]
        reason, _ = scheduler._diagnose_queue_block(job, hosts)
        # Should fall through to "no_hosts_available", not "no_matching_gpu"
        assert reason == "no_hosts_available"

    def test_empty_gpu_model_string_skips_gpu_check(self):
        job = {"job_id": "j1", "vram_needed_gb": 8, "gpu_model": "  "}
        hosts = [{"host_id": "h1", "status": "active", "free_vram_gb": 24, "admitted": True}]
        reason, _ = scheduler._diagnose_queue_block(job, hosts)
        assert reason != "no_matching_gpu"

    def test_zero_vram_passes_vram_check(self):
        """Interactive instances with vram_needed_gb=0 should pass VRAM check."""
        job = {"job_id": "j1", "vram_needed_gb": 0}
        hosts = [{"host_id": "h1", "status": "active", "free_vram_gb": 0, "admitted": True}]
        reason, _ = scheduler._diagnose_queue_block(job, hosts)
        assert reason != "insufficient_vram"


# ── _persist_queue_reason ─────────────────────────────────────────────


class TestPersistQueueReason:
    """Test that queue_reason is written to the job payload in the DB."""

    def test_persists_reason_on_job(self):
        job = scheduler.submit_job("test-persist", 8, priority=1)
        job_id = job["job_id"]
        scheduler._persist_queue_reason(job, "insufficient_vram", "Not enough VRAM")

        # Reload from DB
        jobs = scheduler.list_jobs()
        found = next(j for j in jobs if j["job_id"] == job_id)
        assert found["queue_reason"] == "insufficient_vram"
        assert found["queue_reason_detail"] == "Not enough VRAM"

    def test_updates_existing_reason(self):
        job = scheduler.submit_job("test-update", 8, priority=1)
        scheduler._persist_queue_reason(job, "no_hosts_online", "No hosts")
        scheduler._persist_queue_reason(job, "insufficient_vram", "Not enough VRAM")

        jobs = scheduler.list_jobs()
        found = next(j for j in jobs if j["job_id"] == job["job_id"])
        assert found["queue_reason"] == "insufficient_vram"


# ── _notify_renter_queue_block ──────────────────────────────────────


class TestNotifyRenterQueueBlock:
    """Test renter notification creation and throttle."""

    def _create_test_user(self, name: str) -> tuple[str, str]:
        """A renter of this test's own: (user_id, email).

        Never a shared address. `test@xcelsior.ca` is also used by other test
        files, under other ids, so creating it here could fail ("already
        exists", swallowed) and leave the job's owner without an account; the
        notification then had nowhere to go, depending on which files ran first
        on the same database.
        """
        from db import UserStore

        tag = uuid.uuid4().hex[:8]
        user_id, email = f"{name}-{tag}", f"{name}-{tag}@xcelsior.ca"
        UserStore.create_user(
            {"email": email, "user_id": user_id, "name": "Test User", "role": "renter"}
        )
        return user_id, email

    def test_creates_notification(self):
        user_id, email = self._create_test_user("queue-notify")
        job = {"job_id": "j-notify-1", "name": "test-notif", "owner": user_id}
        scheduler._renter_notified.clear()

        scheduler._notify_renter_queue_block(
            "j-notify-1", job, "no_hosts_online", "No hosts available", time.time()
        )

        from db import NotificationStore

        notifs = NotificationStore.list_for_user(email, limit=10)
        queue_notifs = [n for n in notifs if n.get("type") == "job_queue_blocked"]
        assert len(queue_notifs) >= 1
        assert "test-notif" in queue_notifs[0]["title"]

    def test_throttle_within_15_minutes(self):
        user_id, email = self._create_test_user("queue-throttle")
        job = {"job_id": "j-throttle", "name": "test", "owner": user_id}
        now = time.time()
        scheduler._renter_notified.clear()

        scheduler._notify_renter_queue_block("j-throttle", job, "r", "d", now)
        from db import NotificationStore

        count1 = len(
            [
                n
                for n in NotificationStore.list_for_user(email, limit=50)
                if n.get("type") == "job_queue_blocked"
            ]
        )

        # Second call within 15 min should be throttled
        scheduler._notify_renter_queue_block("j-throttle", job, "r", "d", now + 60)
        count2 = len(
            [
                n
                for n in NotificationStore.list_for_user(email, limit=50)
                if n.get("type") == "job_queue_blocked"
            ]
        )
        assert count2 == count1

    def test_throttle_expires_after_15_minutes(self):
        user_id, email = self._create_test_user("queue-expire")
        job = {"job_id": "j-expire", "name": "test", "owner": user_id}
        now = time.time()
        scheduler._renter_notified.clear()

        scheduler._notify_renter_queue_block("j-expire", job, "r", "d", now)
        from db import NotificationStore

        count1 = len(
            [
                n
                for n in NotificationStore.list_for_user(email, limit=50)
                if n.get("type") == "job_queue_blocked"
            ]
        )

        # After 15+ min, should create another notification
        scheduler._notify_renter_queue_block("j-expire", job, "r", "d2", now + 901)
        count2 = len(
            [
                n
                for n in NotificationStore.list_for_user(email, limit=50)
                if n.get("type") == "job_queue_blocked"
            ]
        )
        assert count2 == count1 + 1

    def test_no_notification_for_missing_owner(self):
        job = {"job_id": "j-no-owner", "name": "test"}
        scheduler._renter_notified.clear()
        # Should not raise
        scheduler._notify_renter_queue_block("j-no-owner", job, "r", "d", time.time())

    def test_no_notification_for_none_job(self):
        scheduler._renter_notified.clear()
        scheduler._notify_renter_queue_block("j-none", None, "unknown", "d", time.time())


# ── process_queue_binpack SSE emission ───────────────────────────────


class TestNativeQueueDiagnostics:
    @pytest.fixture(autouse=True)
    def active_scheduler(self, monkeypatch):
        from control_plane.scheduler.config import SchedulerConfig, SchedulerMode

        monkeypatch.setattr(
            scheduler,
            "_cp_config",
            SchedulerConfig(mode=SchedulerMode.ACTIVE, replica_id="queue-diagnostics"),
        )
        monkeypatch.setattr(scheduler, "_cp_service", None)

    def test_unplaceable_job_persists_native_reason_and_outbox(self):
        job = scheduler.submit_job("stuck-job", 8)
        assert scheduler.process_queue() == []
        from db import _get_pg_pool

        with _get_pg_pool().connection() as conn:
            assert conn.execute(
                "SELECT reason_code,active_attempt_id FROM jobs WHERE job_id=%s", (job["job_id"],)
            ).fetchone() == ("no_hosts", None)
            events = conn.execute(
                "SELECT payload FROM outbox_events WHERE aggregate_id=%s AND event_type='job.v1.queue_blocked'",
                (job["job_id"],),
            ).fetchall()
        assert len(events) == 1
        assert events[0][0]["error"] == "no_hosts"

    def test_backoff_does_not_emit_duplicate_notification(self):
        job = scheduler.submit_job("stuck-job", 8)
        scheduler.process_queue()
        scheduler.process_queue()
        from db import _get_pg_pool

        with _get_pg_pool().connection() as conn:
            assert conn.execute(
                "SELECT count(*) FROM outbox_events WHERE aggregate_id=%s AND event_type='job.v1.queue_blocked'",
                (job["job_id"],),
            ).fetchone() == (1,)

    def test_assigned_native_job_has_no_queue_block_notification(self):
        make_host("h-assign", "10.0.0.1", "RTX 4090", 24, 24)
        from tests._db_helpers import admit_test_host

        admit_test_host("h-assign", active=True, report_inventory=True)
        job = scheduler.submit_job("assign-me", 8)
        assert len(scheduler.process_queue()) == 1
        from db import _get_pg_pool

        with _get_pg_pool().connection() as conn:
            assert conn.execute(
                "SELECT count(*) FROM outbox_events WHERE aggregate_id=%s AND event_type='job.v1.queue_blocked'",
                (job["job_id"],),
            ).fetchone() == (0,)
