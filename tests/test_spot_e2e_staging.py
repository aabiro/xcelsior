"""Phase 10 — staging checklist E2E validation (§10.1).

Maps integration-plan checklist items to automated tests runnable in CI
without a live staging cluster. Live smoke: ``scripts/spot_staging_smoke.py``.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

_tmp_ctx = tempfile.TemporaryDirectory(prefix="xcelsior_spot_e2e_")
_tmpdir = _tmp_ctx.name

os.environ["XCELSIOR_API_TOKEN"] = ""
os.environ["XCELSIOR_DB_PATH"] = os.path.join(_tmpdir, "xcelsior.db")
os.environ["XCELSIOR_ENV"] = "test"
os.environ["XCELSIOR_RATE_LIMIT_REQUESTS"] = "5000"
os.environ.setdefault("XCELSIOR_BILLING_DB", os.path.join(_tmpdir, "billing.db"))

import scheduler
from tests._db_helpers import fund_test_owner, make_host

scheduler.HOSTS_FILE = os.path.join(_tmpdir, "hosts.json")
scheduler.JOBS_FILE = os.path.join(_tmpdir, "jobs.json")
scheduler.BILLING_FILE = os.path.join(_tmpdir, "billing.json")
scheduler.MARKETPLACE_FILE = os.path.join(_tmpdir, "marketplace.json")
scheduler.AUTOSCALE_POOL_FILE = os.path.join(_tmpdir, "autoscale_pool.json")
scheduler.SPOT_PRICES_FILE = os.path.join(_tmpdir, "spot_prices.json")
scheduler.COMPUTE_SCORES_FILE = os.path.join(_tmpdir, "compute_scores.json")
scheduler.LOG_FILE = os.path.join(_tmpdir, "xcelsior.log")

for _h in scheduler.log.handlers[:]:
    if isinstance(_h, logging.FileHandler):
        scheduler.log.removeHandler(_h)
        _h.close()

ROOT = Path(__file__).resolve().parents[1]

try:
    from db import _get_pg_pool

    with _get_pg_pool().connection() as _conn:
        _conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'jobs' AND column_name = 'pricing_mode'"
        )
    _PG_AVAILABLE = True
except Exception:
    _PG_AVAILABLE = False

pg = pytest.mark.skipif(not _PG_AVAILABLE, reason="PostgreSQL not available")


def _admit(host_id: str, **extra):
    scheduler._set_host_fields(host_id, admitted=True, **extra)
    # Since 082 the projection reads admission_state, not payload.admitted, so
    # a payload write alone leaves the host pending and unplaceable.
    from tests._db_helpers import admit_test_host

    admit_test_host(host_id, active=True, report_inventory=True)


def _host(
    host_id: str,
    *,
    spot_enabled: bool = True,
    spot_gpu_slots: int = 1,
    spot_min_cents: int = 0,
    gpu_count: int = 1,
    cost_per_hour: float = 0.55,
):
    make_host(
        host_id,
        "10.0.0.1",
        "RTX 4090",
        24,
        24,
        cost_per_hour=cost_per_hour,
    )
    _admit(
        host_id,
        spot_enabled=spot_enabled,
        spot_gpu_slots=spot_gpu_slots,
        spot_min_cents=spot_min_cents,
        gpu_count=gpu_count,
    )


@pytest.fixture(autouse=True)
def _clean_data():
    with scheduler._atomic_mutation() as conn:
        conn.execute("DELETE FROM hosts")
        conn.execute("DELETE FROM jobs")
        conn.execute("DELETE FROM state")
    for f in (
        scheduler.HOSTS_FILE,
        scheduler.JOBS_FILE,
        scheduler.BILLING_FILE,
        scheduler.MARKETPLACE_FILE,
        os.environ["XCELSIOR_DB_PATH"],
    ):
        if os.path.exists(f):
            os.remove(f)
    yield


class TestStagingChecklistMigration040:
    """10.1 — Migration 040 applied (schema + bid retirement)."""

    def test_migration_040_module_present(self):
        path = ROOT / "api" / "migrations" / "versions" / "040_retire_spot_bidding.py"
        assert path.is_file()
        text = path.read_text()
        assert 'revision = "040"' in text
        assert "pricing_mode" in text
        assert "spot_rate_cad" in text  # 040 added it under this name
        assert "max_bid" in text

    @pg
    def test_jobs_table_has_spot_columns(self):
        pool = _get_pg_pool()
        with pool.connection() as conn:
            rows = conn.execute("""
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = 'jobs'
                  AND column_name IN ('pricing_mode', 'spot_rate_micros')
                """).fetchall()
        cols = {r["column_name"] if isinstance(r, dict) else r[0] for r in rows}
        assert cols == {"pricing_mode", "spot_rate_micros"}


class TestStagingChecklistSpotMetering:
    """10.1 — Spot launch meters wallet at locked spot rate."""

    def test_spot_lock_and_meter_below_on_demand(self):
        from billing import BillingEngine, resolve_compute_rate_cad

        _host("bill-h")
        job = scheduler.submit_job("spot-bill", 8, pricing_mode="spot", gpu_model="RTX 4090")
        assigned = scheduler.process_queue()
        assert len(assigned) == 1
        refreshed = scheduler.get_job(job["job_id"])
        locked = float(refreshed["spot_rate_cad"])
        assert locked > 0
        assert locked < 0.55

        host = scheduler.list_hosts()[0]
        rate, mode = resolve_compute_rate_cad(refreshed, host)
        assert mode == "spot"
        assert rate == pytest.approx(locked, rel=1e-4)

        eng = BillingEngine()
        customer = f"spot-e2e-{uuid.uuid4().hex[:8]}@xcelsior.ca"
        eng.deposit(customer, 100.0, description="staging e2e")
        now = time.time()
        refreshed["owner"] = customer
        refreshed["started_at"] = now - 3600
        refreshed["completed_at"] = now
        meter = eng.meter_job(refreshed, host)
        expected = round((3600 / 3600) * locked, 4)
        assert meter.total_cost_cad == pytest.approx(expected, rel=1e-4)
        assert meter.total_cost_cad < round(0.55, 4)


def _native_report(job_id: str, status: str) -> None:
    """Report a placed attempt the way its worker does (claim, ack start, status)."""
    from control_plane.attempts import report_attempt_status
    from control_plane.db import run_transaction
    from control_plane.leases import claim_lease

    with _get_pg_pool().connection() as conn:
        attempt, host, fence, lease, lease_status = conn.execute(
            "SELECT a.attempt_id::text,a.host_id,a.fencing_token,l.lease_id::text,l.status "
            "FROM jobs j JOIN job_attempts a ON a.attempt_id=j.active_attempt_id "
            "JOIN placement_leases l ON l.attempt_id=a.attempt_id WHERE j.job_id=%s",
            (job_id,),
        ).fetchone()
    auth = dict(job_id=job_id, attempt_id=attempt, host_id=host, fencing_token=fence)
    if lease_status == "offered":
        run_transaction(
            lambda c: claim_lease(c, lease_id=lease, worker_session_id="spot-staging", **auth)
        )
        with _get_pg_pool().connection() as conn:
            conn.execute(
                "UPDATE agent_commands SET status='acknowledged' "
                "WHERE attempt_id=%s AND command='start_attempt'",
                (attempt,),
            )
    run_transaction(lambda c: report_attempt_status(c, status=status, **auth))


def _preempting_owner() -> str:
    """An on-demand tenant whose policy allows preempting (off by default)."""
    from control_plane.scheduler.fairness import TeamPolicy, publish_policy

    owner = "od-" + uuid.uuid4().hex[:8]
    with _get_pg_pool().connection() as conn:
        publish_policy(
            conn,
            TeamPolicy(key="tenant:" + owner, preemption_enabled=True),
            created_by="spot-staging",
        )
    return fund_test_owner(owner)


def _preempt(spot_job_id: str, od: dict) -> None:
    """On-demand contention plans a preemption; the spot worker then stops."""
    assert scheduler.process_queue() == []
    with _get_pg_pool().connection() as conn:
        assert conn.execute(
            "SELECT reason_code FROM jobs WHERE job_id=%s", (od["job_id"],)
        ).fetchone() == ("preemption_waiting",)
        assert conn.execute(
            "SELECT count(*) FROM agent_commands WHERE job_id=%s AND command='stop_attempt'",
            (spot_job_id,),
        ).fetchone() == (1,)
    # Capacity transfers only once the victim's own worker reports the stop.
    _native_report(spot_job_id, "stopped")


class TestStagingChecklistPreemption:
    """10.1 — On-demand preempts spot; spot requeues and reschedules."""

    def test_on_demand_preempts_running_spot(self):
        _host("pre-h", gpu_count=1)
        spot = scheduler.submit_job("spot-run", 8, pricing_mode="spot", gpu_model="RTX 4090")
        scheduler.process_queue()
        _native_report(spot["job_id"], "running")

        od = scheduler.submit_job(
            "od-contend",
            8,
            pricing_mode="on_demand",
            gpu_model="RTX 4090",
            owner=_preempting_owner(),
        )
        _preempt(spot["job_id"], od)
        assigned = scheduler.process_queue()
        assert len(assigned) == 1
        assert assigned[0][0]["job_id"] == od["job_id"]

        spot_after = scheduler.get_job(spot["job_id"])
        assert spot_after["status"] == "queued"
        assert spot_after.get("pricing_mode") == "spot"

    def test_spot_reschedules_after_on_demand_releases_gpu(self):
        _host("resched-h", gpu_count=1)
        spot = scheduler.submit_job("spot-resched", 8, pricing_mode="spot", gpu_model="RTX 4090")
        scheduler.process_queue()
        _native_report(spot["job_id"], "running")

        od = scheduler.submit_job(
            "od-temp", 8, pricing_mode="on_demand", gpu_model="RTX 4090", owner=_preempting_owner()
        )
        _preempt(spot["job_id"], od)
        assert [j["job_id"] for j, _ in scheduler.process_queue()] == [od["job_id"]]
        _native_report(od["job_id"], "running")

        _native_report(od["job_id"], "stopped")
        with _get_pg_pool().connection() as conn:
            # The spot job was tried while the GPU was busy and backed off;
            # model that interval elapsing rather than sleeping through it.
            conn.execute(
                "UPDATE jobs SET next_schedule_at=clock_timestamp() WHERE job_id=%s",
                (spot["job_id"],),
            )
        reassigned = scheduler.process_queue()
        assert len(reassigned) == 1
        assert reassigned[0][0]["job_id"] == spot["job_id"]
        assert reassigned[0][1]["host_id"] == "resched-h"
        assert reassigned[0][0].get("spot_rate_cad") is not None


class TestStagingChecklistMarketplace:
    """10.1 — Marketplace spot_enabled=false and provider floor."""

    def test_scheduler_skips_spot_disabled_host(self):
        _host("spot-off", spot_enabled=False)
        _host("spot-on", spot_enabled=True)
        job = scheduler.submit_job("mkt-spot", 8, pricing_mode="spot", gpu_model="RTX 4090")
        picked = scheduler.allocate(job, scheduler.list_hosts())
        assert picked is not None
        assert picked["host_id"] == "spot-on"

    def test_marketplace_rejects_spot_when_offer_disabled(self):
        from marketplace import MarketplaceEngine

        engine = MarketplaceEngine.__new__(MarketplaceEngine)
        offer = {
            "offer_id": "off-1",
            "available": True,
            "gpu_count_available": 1,
            "ask_cents_per_hour": 55,
            "gpu_model": "RTX 4090",
            "spot_enabled": False,
            "spot_multiplier": 0.6,
            "spot_min_cents": 0,
        }
        mock_cursor = MagicMock()
        mock_cursor.execute.return_value = mock_cursor
        mock_cursor.fetchone.side_effect = [offer, None]
        mock_cm = MagicMock()
        mock_cm.__enter__ = MagicMock(return_value=mock_cursor)
        mock_cm.__exit__ = MagicMock(return_value=False)

        with patch.object(MarketplaceEngine, "_conn", return_value=mock_cm):
            result = engine.allocate_gpu("off-1", "job-1", allocation_type="spot")
        assert result is None

    def test_marketplace_spot_price_respects_provider_floor(self, monkeypatch):
        from marketplace import MarketplaceEngine
        import spot_pricing as sp

        monkeypatch.setattr(
            sp,
            "compute_live_spot_quote",
            lambda gpu_model, supply=0, demand=0: sp.SpotQuote(
                gpu_model=gpu_model,
                rate_cad=0.10,
                on_demand_cad=0.55,
                savings_pct=80,
                supply=supply,
                demand=demand,
                spot_cents=10,
                provider_floor_cents=0,
                as_of=0.0,
            ),
        )
        engine = MarketplaceEngine.__new__(MarketplaceEngine)
        offer = {
            "offer_id": "off-floor",
            "available": True,
            "gpu_count_available": 1,
            "ask_cents_per_hour": 55,
            "gpu_model": "RTX 4090",
            "spot_enabled": True,
            "spot_multiplier": 0.6,
            "spot_min_cents": 25,
        }
        mock_cursor = MagicMock()
        mock_cursor.execute.return_value = mock_cursor
        mock_cursor.fetchone.side_effect = [offer, None]
        mock_cm = MagicMock()
        mock_cm.__enter__ = MagicMock(return_value=mock_cursor)
        mock_cm.__exit__ = MagicMock(return_value=False)

        with patch.object(MarketplaceEngine, "_conn", return_value=mock_cm):
            result = engine.allocate_gpu("off-floor", "job-floor", allocation_type="spot")

        assert result is not None
        assert result["price_cents_per_hour"] >= 25


class TestStagingChecklistApiSurface:
    """10.1 — Public API: spot endpoints and no bid fields."""

    def test_spot_enabled_endpoint(self):
        from fastapi.testclient import TestClient
        from api import app

        with TestClient(app) as client:
            r = client.get("/api/pricing/spot-enabled")
        assert r.status_code == 200
        body = r.json()
        assert body.get("ok") is True
        assert "enabled" in body

    def test_spot_prices_endpoint(self):
        from fastapi.testclient import TestClient
        from api import app

        with TestClient(app) as client:
            r = client.get("/spot-prices")
        assert r.status_code == 200
        body = r.json()
        assert "prices" in body or "spot_prices" in body

    def test_openapi_job_in_has_no_max_bid(self):
        spec = json.loads((ROOT / "api" / "public" / "openapi.json").read_text())
        job_in = spec["components"]["schemas"].get("JobIn", {})
        props = job_in.get("properties", {})
        assert "max_bid" not in props
        assert "pricing_mode" in props

    def test_spot_launch_rejects_max_bid_field(self, monkeypatch):
        # Spot is retired for customers; the switch turns the remaining path on.
        monkeypatch.setenv("XCELSIOR_SPOT_ENABLED", "true")
        from fastapi.testclient import TestClient
        from api import app

        _host("api-h")
        # The request carries no credentials, so it launches as the anonymous
        # principal, whose wallet must cover the hold. Funded here: it was
        # funded only when another file that funds it had run first.
        fund_test_owner("anonymous")
        with TestClient(app) as client:
            r = client.post(
                "/instance",
                json={
                    "name": "spot-no-bid",
                    "vram_needed_gb": 8.0,
                    "pricing_mode": "spot",
                    # Spot admission requires an explicit model.
                    "gpu_model": "RTX 4090",
                    "max_bid": 0.99,
                },
            )
        # The `if` below is the whole point of the test — that a spot request
        # without a bid does not persist `max_bid`. Accepting 422 let the body
        # be rejected by the model and the check be skipped, so the test passed
        # either way.
        assert r.status_code != 422, f"the body never reached the handler: {r.text[:300]}"
        assert r.status_code == 200, r.text[:300]
        job = scheduler.get_job(r.json()["instance"]["job_id"])
        assert "max_bid" not in (job or {})
