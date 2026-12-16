"""Phase 8 — spot feature flag and observability."""

from __future__ import annotations

import os

import pytest
from tests._db_helpers import make_host

os.environ.setdefault("XCELSIOR_API_TOKEN", "")
os.environ.setdefault("XCELSIOR_ENV", "test")


class TestSpotFeatureFlag:
    def test_spot_is_retired_by_default(self, monkeypatch):
        monkeypatch.delenv("XCELSIOR_SPOT_ENABLED", raising=False)
        from spot.feature import spot_feature_status, spot_global_enabled

        assert spot_global_enabled() is False
        status = spot_feature_status()
        assert status["enabled"] is False
        assert "retired" in (status["message"] or "").lower()

    def test_the_switch_still_turns_it_on_for_the_code_that_remains(self, monkeypatch):
        monkeypatch.setenv("XCELSIOR_SPOT_ENABLED", "true")
        from spot.feature import spot_feature_status, spot_global_enabled

        assert spot_global_enabled() is True
        assert spot_feature_status()["message"] is None


class TestSpotMetrics:
    def test_metrics_snapshot_includes_spot(self):
        import scheduler
        from spot_metrics import get_spot_metrics_snapshot, record_spot_preemption

        make_host("m1", "127.0.0.1", "RTX 4090", 24, 24)
        scheduler._set_host_fields("m1", admitted=True)
        job = scheduler.submit_job("spot-m", 8, pricing_mode="spot", gpu_model="RTX 4090")
        scheduler.update_job_status(job["job_id"], "running", host_id="m1")

        snap = get_spot_metrics_snapshot(scheduler.list_jobs())
        assert snap["jobs_running"] >= 1

        before = snap["preemptions_total"]
        record_spot_preemption()
        snap2 = get_spot_metrics_snapshot(scheduler.list_jobs())
        assert snap2["preemptions_total"] == before + 1

    def test_scheduler_metrics_snapshot_has_spot_key(self):
        import scheduler

        snap = scheduler.get_metrics_snapshot()
        assert "spot" in snap
        assert "jobs_running" in snap["spot"]
