"""One priced GPU on one admitted two-GPU host, for tests that place and bill a run.

``paid_fleet`` imports a single published on-demand rate (0.49/hr) for a GPU
model unique to the test, admits a host with two of those GPUs and funds a
customer wallet. ``submit``, ``claim``, ``reserve`` and ``start`` walk a job
through the control plane the way production does. Real PostgreSQL, no Stripe
calls and no real payments. Price snapshots are append-only, so the fixture
deactivates them afterwards.
"""

from __future__ import annotations

import importlib.util
import time
import uuid
from pathlib import Path

import pytest
from psycopg.types.json import Jsonb

from billing import get_billing_engine
from db import _get_pg_pool
from control_plane.attempts import report_attempt_status
from control_plane.db import run_transaction
from control_plane.leases import claim_lease
from control_plane.scheduler.claim import claim_next_job
from control_plane.scheduler.reservation import reserve_and_bind
from tests._db_helpers import db_now, insert_host_row


@pytest.fixture
def paid_fleet(monkeypatch):
    monkeypatch.setenv("XCELSIOR_SCHEDULER_MODE", "active")
    marker = uuid.uuid4().hex[:12]
    model = f"Rate GPU {marker}"
    owner = f"rate-{marker}"
    host_id = f"rate-host-{marker}"
    prices = [
        {
            "variant": {
                "gpu_model": model,
                "vram_gb": 24,
                "form_factor": "pcie",
                "high_frequency": False,
            },
            "mode": "on_demand",
            "tier": "standard",
            "price": {
                "id": f"price_rate_{marker}",
                "product": f"prod_rate_{marker}",
                "currency": "cad",
                "billing_scheme": "per_unit",
                "unit_amount_decimal": "49",
                "livemode": False,
                "lookup_key": f"rate:{marker}:standard:on_demand",
            },
        }
    ]
    script = Path(__file__).resolve().parents[1] / "api/scripts/import_compute_catalog.py"
    spec = importlib.util.spec_from_file_location("rate_catalog_import", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with _get_pg_pool().connection() as conn:
        module.import_catalog(conn, {"catalog_version": f"test:{marker}", "prices": prices})
        payload = {
            "host_id": host_id,
            "gpu_model": model,
            "gpu_count": 2,
            "cost_per_hour": 99,
            "admitted": True,
            "capabilities": {
                "gpu_uuid_binding": True,
                "dedicated_host": True,
            },
            "last_seen": time.time(),
        }
        insert_host_row(
            conn,
            host_id,
            status="active",
            registered_at=time.time(),
            payload=Jsonb(payload),
            capabilities=Jsonb({**payload["capabilities"], "egress_isolation": True}),
            last_observed_at=db_now(),
            admission_state="admitted",
            administrative_state="admitted",
            availability_state="ready",
        )
        for i in range(2):
            conn.execute(
                "INSERT INTO host_gpu_devices(host_id,gpu_uuid,device_index,model,total_vram_mb,allocatable_vram_mb,health) VALUES(%s,%s,%s,%s,24576,24576,'healthy')",
                (host_id, f"GPU-{marker}-{i}", i, model),
            )
    get_billing_engine().deposit(owner, 50, description="isolated launch-rate test")
    fleet = {"model": model, "owner": owner, "host": host_id, "jobs": [], "prices": prices}
    yield fleet
    with _get_pg_pool().connection() as conn:
        for jid in fleet["jobs"]:
            conn.execute("DELETE FROM billing_cycles WHERE job_id=%s", (jid,))
            conn.execute("DELETE FROM usage_meters WHERE job_id=%s", (jid,))
            conn.execute("DELETE FROM agent_commands WHERE job_id=%s", (jid,))
            conn.execute("DELETE FROM outbox_events WHERE aggregate_id=%s", (jid,))
            conn.execute("DELETE FROM jobs WHERE job_id=%s", (jid,))
        conn.execute("DELETE FROM hosts WHERE host_id=%s", (host_id,))
        conn.execute("DELETE FROM gpu_pricing WHERE gpu_model=%s", (model,))
        conn.execute(
            "UPDATE stripe_compute_prices SET active=FALSE WHERE stripe_product_id=%s",
            (f"prod_rate_{marker}",),
        )
        # The ledger is append-only and the owner is unique per run, so the
        # wallet and its ledger rows stay; only the open holds are cleared.
        conn.execute("DELETE FROM wallet_holds WHERE customer_id=%s", (owner,))


def submit(fleet, **kw):
    from scheduler import submit_job

    job = submit_job(
        f"rate-{uuid.uuid4().hex[:8]}",
        8,
        10,
        gpu_model=fleet["model"],
        owner=fleet["owner"],
        **kw,
    )
    fleet["jobs"].append(job["job_id"])
    return job


def claim(fleet):
    return run_transaction(
        lambda conn: claim_next_job(conn, replica_id="paid-test", scope_gpu_models=[fleet["model"]])
    )


def reserve(fleet, claimed, count=1):
    return run_transaction(
        lambda conn: reserve_and_bind(
            conn,
            job_id=claimed.job_id,
            claim_token=claimed.claim_token,
            host_id=fleet["host"],
            replica_id="paid-test",
            num_gpus=count,
        )
    )


def start(fleet, reservation):
    args = dict(
        job_id=reservation.job_id,
        attempt_id=reservation.attempt_id,
        host_id=fleet["host"],
        fencing_token=reservation.fencing_token,
    )
    grant = run_transaction(
        lambda conn: claim_lease(
            conn, lease_id=reservation.lease_id, worker_session_id="rate-test", **args
        )
    )
    run_transaction(lambda conn: report_attempt_status(conn, status="running", **args))
    return grant, args
