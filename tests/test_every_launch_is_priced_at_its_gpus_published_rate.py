"""Every launch is priced at its GPU's one published rate, held, placed and billed exactly.

A launch is quoted the GPU's published rate times its GPU count; renting the
whole machine is the same rate times every GPU on it. The quote is funded
before the job can be claimed, frozen into the job, checked again under the
host lock, and is what billing charges.

Uses isolated per-test GPU variants and real PostgreSQL; no Stripe calls and no
real payments. Price snapshots are append-only, so fixtures deactivate them.
"""

from __future__ import annotations

import importlib.util
import time
import uuid
from pathlib import Path

import pytest
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from billing import get_billing_engine, resolve_compute_rate_cad
from db import _get_pg_pool
from rate_quote import (
    FundingRequired,
    RateUnavailable,
    quote_rate,
    stripe_amount_micros,
    usage_charge_micros,
)
from control_plane.attempts import report_attempt_status
from control_plane.db import run_transaction
from control_plane.leases import claim_lease
from control_plane.scheduler.claim import claim_next_job
from control_plane.scheduler.reservation import CapacityConflict, HostNotEligible, reserve_and_bind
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


def test_a_quote_is_the_rate_times_the_gpu_count_and_refuses_a_changed_price(paid_fleet):
    model = paid_fleet["model"]
    one = quote_rate(model)
    assert one["total_rate_micros"] == one["unit_amount_micros"] == 490000
    assert one["whole_machine"] is False
    assert quote_rate(model, num_gpus=2)["total_rate_micros"] == 980000
    assert quote_rate(model, price_id=one["stripe_price_id"]) == one
    with pytest.raises(RateUnavailable, match="changed"):
        quote_rate(model, price_id="price_stale")
    for count in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive GPU count"):
            quote_rate(model, num_gpus=count)
    assert not {"tier", "priority", "label", "host_exclusive"} & set(one)


def test_a_whole_machine_rental_is_priced_at_the_gpus_rate_times_its_gpu_count(paid_fleet):
    whole = quote_rate(paid_fleet["model"], num_gpus=2, whole_machine=True)
    assert whole["whole_machine"] is True
    assert whole["total_rate_micros"] == 2 * whole["unit_amount_micros"] == 980000
    job = submit(paid_fleet, num_gpus=2, whole_machine=True)
    assert job["host_exclusive"] is True
    with _get_pg_pool().connection() as conn:
        row = conn.execute(
            "SELECT (spec->>'host_exclusive')::boolean,h.amount_micros FROM jobs j JOIN wallet_holds h ON h.hold_id=j.wallet_hold_id WHERE j.job_id=%s",
            (job["job_id"],),
        ).fetchone()
    assert row == (True, 980000)


def test_priced_launches_rank_at_one_priority_in_queue_order(paid_fleet):
    first = submit(paid_fleet)
    whole = submit(paid_fleet, num_gpus=2, whole_machine=True)
    second = submit(paid_fleet, num_gpus=2)
    assert [claim(paid_fleet).job_id for _ in range(3)] == [
        first["job_id"],
        whole["job_id"],
        second["job_id"],
    ]
    # The priority a caller passes (10 here) moves no priced launch.
    assert {first["priority"], whole["priority"], second["priority"]} == {1}


def test_an_unfunded_or_expired_launch_cannot_enter_placement(paid_fleet):
    from scheduler import submit_job

    with pytest.raises(FundingRequired):
        submit_job(
            "unfunded",
            8,
            gpu_model=paid_fleet["model"],
            owner=f"empty-{uuid.uuid4().hex}",
        )
    job = submit(paid_fleet)
    with _get_pg_pool().connection() as conn:
        conn.execute("UPDATE wallet_holds SET expires_at=0 WHERE job_id=%s", (job["job_id"],))
    assert claim(paid_fleet) is None


def test_billing_renews_expired_queue_funding_without_repricing_or_reordering(paid_fleet):
    from rate_quote import refresh_pending_funding

    job = submit(paid_fleet)
    with _get_pg_pool().connection() as conn:
        queued = conn.execute(
            "SELECT queued_at FROM jobs WHERE job_id=%s", (job["job_id"],)
        ).fetchone()[0]
        conn.execute("UPDATE wallet_holds SET expires_at=0 WHERE job_id=%s", (job["job_id"],))
        conn.execute(
            "UPDATE stripe_compute_prices SET active=FALSE WHERE stripe_price_id=%s",
            (job["service_tier_quote"]["stripe_price_id"],),
        )
    refresh_pending_funding(scope_gpu_models=[paid_fleet["model"]])
    assert claim(paid_fleet).job_id == job["job_id"]
    with _get_pg_pool().connection() as conn:
        row = conn.execute(
            "SELECT j.queued_at,h.amount_micros FROM jobs j JOIN wallet_holds h ON h.hold_id=j.wallet_hold_id WHERE j.job_id=%s",
            (job["job_id"],),
        ).fetchone()
    assert row[0] == queued and row[1] == 490000


def test_a_whole_machine_reserves_every_gpu_and_blocks_other_tenants(paid_fleet):
    submit(paid_fleet, num_gpus=2, whole_machine=True)
    reservation = reserve(paid_fleet, claim(paid_fleet), 2)
    grant, _ = start(paid_fleet, reservation)
    assert len(grant.gpu_device_uuids) == 2
    assert set(grant.gpu_device_uuids) == {
        f"GPU-{paid_fleet['host'].removeprefix('rate-host-')}-{i}" for i in range(2)
    }
    submit(paid_fleet)
    with pytest.raises(CapacityConflict, match="exclusively"):
        reserve(paid_fleet, claim(paid_fleet))


def test_a_whole_machine_refuses_a_partial_or_already_occupied_machine(paid_fleet):
    submit(paid_fleet, num_gpus=1, whole_machine=True)
    with pytest.raises(CapacityConflict, match="every GPU"):
        reserve(paid_fleet, claim(paid_fleet))
    submit(paid_fleet)
    reserve(paid_fleet, claim(paid_fleet))
    submit(paid_fleet, num_gpus=2, whole_machine=True)
    with pytest.raises(CapacityConflict, match="occupied"):
        reserve(paid_fleet, claim(paid_fleet), 2)


def test_two_launches_on_one_machine_get_different_gpus(paid_fleet):
    submit(paid_fleet)
    one = reserve(paid_fleet, claim(paid_fleet))
    submit(paid_fleet)
    two = reserve(paid_fleet, claim(paid_fleet))
    assert set(one.gpu_device_ids).isdisjoint(two.gpu_device_ids)


def test_an_unqualified_machine_is_refused_again_under_the_reservation_lock(paid_fleet):
    submit(paid_fleet, num_gpus=2, whole_machine=True)
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE hosts SET capabilities=jsonb_set(capabilities,'{dedicated_host}','false') WHERE host_id=%s",
            (paid_fleet["host"],),
        )
    with pytest.raises(HostNotEligible, match="qualified"):
        reserve(paid_fleet, claim(paid_fleet), 2)


def test_worker_observation_replaces_slots_with_physical_inventory_before_paid_execution(
    paid_fleet, monkeypatch
):
    from api import app
    from fastapi.testclient import TestClient
    import routes.agent_v2 as routes
    from control_plane.physical_inventory import sync_physical_inventory

    with _get_pg_pool().connection() as conn:
        conn.execute("DELETE FROM host_gpu_devices WHERE host_id=%s", (paid_fleet["host"],))
    submit(paid_fleet, num_gpus=2, whole_machine=True)
    claimed = claim(paid_fleet)
    with pytest.raises(CapacityConflict):
        reserve(paid_fleet, claimed, 2)
    monkeypatch.setattr(routes, "_require_agent_auth", lambda request, host_id: None)
    inventory = [
        {
            "gpu_uuid": f"GPU-observed-{i}",
            "device_index": i,
            "model": paid_fleet["model"],
            "total_vram_mb": 24576,
            "free_vram_mb": 24576,
        }
        for i in range(2)
    ]
    response = TestClient(app).post(
        "/agent/v2/observations",
        json={
            "host_id": paid_fleet["host"],
            "worker_session_id": "physical-inventory-test",
            "observation_generation": 1,
            "workloads": [],
            "gpu_inventory": inventory,
            "capabilities": {
                "egress_isolation": True,
                "gpu_uuid_binding": True,
                "dedicated_host": True,
            },
        },
    )
    assert response.status_code == 200, response.text
    assert (
        run_transaction(
            lambda conn: sync_physical_inventory(
                conn, host_id=paid_fleet["host"], inventory=inventory
            )
        )
        is False
    )
    reservation = reserve(paid_fleet, claimed, 2)
    grant, _ = start(paid_fleet, reservation)
    # Exactly the observed physical devices. Their order follows the random
    # gpu_device_id the lease sorts by, not device_index.
    assert sorted(grant.gpu_device_uuids) == ["GPU-observed-0", "GPU-observed-1"]
    with _get_pg_pool().connection() as conn:
        devices = conn.execute(
            "SELECT total_vram_mb FROM host_gpu_devices WHERE host_id=%s AND retired_at IS NULL",
            (paid_fleet["host"],),
        ).fetchall()
    assert len(devices) == 2 and all(row[0] == 24576 for row in devices)


def test_unreadable_observed_inventory_removes_paid_isolation_capability(paid_fleet):
    from control_plane.observations import ingest_observation

    run_transaction(
        lambda conn: ingest_observation(
            conn,
            host_id=paid_fleet["host"],
            session_id="empty-driver",
            observation_generation=1,
            workloads=[],
            gpu_inventory=[],
            capabilities={"gpu_uuid_binding": True, "dedicated_host": True},
        )
    )
    submit(paid_fleet, num_gpus=2, whole_machine=True)
    with pytest.raises(HostNotEligible, match="availability|qualified"):
        reserve(paid_fleet, claim(paid_fleet), 2)


def test_snapshot_and_wallet_cycle_keep_exact_price_after_catalog_retirement(paid_fleet):
    job = submit(paid_fleet)
    reservation = reserve(paid_fleet, claim(paid_fleet))
    _, args = start(paid_fleet, reservation)
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE job_attempts SET started_at=clock_timestamp()-make_interval(secs=>%s) WHERE attempt_id=%s",
            (61, reservation.attempt_id),
        )
        conn.row_factory = dict_row
        snapshot = conn.execute(
            "SELECT placement_explanation->'billing_snapshot' AS s FROM job_attempts WHERE attempt_id=%s",
            (reservation.attempt_id,),
        ).fetchone()["s"]
        started = float(
            conn.execute(
                "SELECT EXTRACT(EPOCH FROM started_at) FROM job_attempts WHERE attempt_id=%s",
                (reservation.attempt_id,),
            ).fetchone()["extract"]
        )
        conn.execute(
            "UPDATE stripe_compute_prices SET active=FALSE WHERE stripe_price_id=%s",
            (job["service_tier_quote"]["stripe_price_id"],),
        )
        conn.execute(
            "UPDATE hosts SET payload=jsonb_set(payload,'{cost_per_hour}','999') WHERE host_id=%s",
            (paid_fleet["host"],),
        )
    assert resolve_compute_rate_cad(snapshot, {"cost_per_hour": 999})[0] == 0.49
    engine = get_billing_engine()
    before = engine.get_wallet(paid_fleet["owner"])["balance_cad"]
    result = engine.bill_running_period(job["job_id"], period_end=started + 61)
    assert result["billed"] is True, result
    expected = usage_charge_micros(490000, 61)
    with _get_pg_pool().connection() as conn:
        cycle = conn.execute(
            "SELECT amount_micros,pricing_snapshot FROM billing_cycles WHERE job_id=%s",
            (job["job_id"],),
        ).fetchone()
        ledger = conn.execute(
            "SELECT amount_micros FROM ledger_transactions WHERE job_id=%s AND tx_type='charge'",
            (job["job_id"],),
        ).fetchone()
    assert cycle[0] == expected == -ledger[0]
    assert cycle[1]["stripe_price_id"] == job["service_tier_quote"]["stripe_price_id"]
    with _get_pg_pool().connection() as conn:
        event = conn.execute(
            "SELECT value FROM stripe_meter_event_outbox WHERE customer_id=%s AND payload_json->>'job_id'=%s",
            (paid_fleet["owner"], job["job_id"]),
        ).fetchone()
    assert event[0] == pytest.approx(61 / 3600)
    assert (
        round((before - engine.get_wallet(paid_fleet["owner"])["balance_cad"]) * 1000000)
        == expected
    )
    # Rollback must undo both money and the cycle; retry must then charge once.
    with pytest.raises(RuntimeError):
        with _get_pg_pool().connection() as conn:
            engine._bill_gpu_period(
                conn,
                {**job, "host_id": paid_fleet["host"]},
                started + 61,
                started + 122,
                min_seconds=0,
            )
            raise RuntimeError("injected cycle transaction failure")
    assert (
        round((before - engine.get_wallet(paid_fleet["owner"])["balance_cad"]) * 1000000)
        == expected
    )
    run_transaction(lambda conn: report_attempt_status(conn, status="succeeded", **args))
    with _get_pg_pool().connection() as conn:
        meter = conn.execute(
            "SELECT pricing_snapshot FROM usage_meters WHERE attempt_id=%s",
            (reservation.attempt_id,),
        ).fetchone()
    assert meter[0]["stripe_price_id"] == job["service_tier_quote"]["stripe_price_id"]


def test_stripe_price_identity_is_immutable_in_the_database(paid_fleet):
    import psycopg

    with pytest.raises(psycopg.errors.RestrictViolation):
        with _get_pg_pool().connection() as conn:
            conn.execute(
                "UPDATE stripe_compute_prices SET unit_amount_micros=1 WHERE stripe_price_id=%s",
                (paid_fleet["prices"][0]["price"]["id"],),
            )


def test_a_multi_gpu_invoice_line_keeps_the_stripe_price_it_was_charged(paid_fleet):
    engine = get_billing_engine()
    quote = quote_rate(paid_fleet["model"], num_gpus=2)
    now = time.time()
    jid = f"invoice-rate-{uuid.uuid4().hex[:8]}"
    paid_fleet["jobs"].append(jid)
    meter = engine.meter_job(
        {
            "job_id": jid,
            "owner": paid_fleet["owner"],
            "started_at": now - 3600,
            "completed_at": now,
            "service_tier_quote": quote,
            "num_gpus": 2,
        },
        {"host_id": paid_fleet["host"], "gpu_model": paid_fleet["model"], "cost_per_hour": 999},
    )
    assert meter.gpu_seconds == 7200
    assert meter.total_cost_cad == 0.98
    invoice = engine.generate_invoice(
        paid_fleet["owner"], "Rate test", now - 3601, now + 1, tax_rate=0, persist=False
    )
    lines = invoice.line_items
    line = next(row for row in lines if row["line_type"] == "compute")
    assert line["quantity"] == 2
    assert line["subtotal_cad"] == 0.98
    assert line["stripe_price_id"] == quote["stripe_price_id"]
    assert not {"service_tier", "gpu_exclusive_price_id"} & set(line)


def _as_customer(monkeypatch, fleet):
    import routes.instances as routes
    import security

    # Authenticate a fixed isolated tenant; financial and queue operations remain real.
    monkeypatch.setattr(
        routes,
        "_require_auth",
        lambda request: {
            "customer_id": fleet["owner"],
            "billing_customer_id": fleet["owner"],
            "role": "customer",
            "scopes": ["*"],
        },
    )
    monkeypatch.setattr(security, "probe_image_exists", lambda image: None)


def test_the_rest_rate_and_the_launch_pin_the_same_funded_price(paid_fleet, monkeypatch):
    from api import app
    from fastapi.testclient import TestClient

    _as_customer(monkeypatch, paid_fleet)
    client = TestClient(app)
    model = paid_fleet["model"]
    launch_rate = client.get("/api/pricing/launch-rate", params={"gpu_model": model}).json()
    assert launch_rate["unit_amount_micros"] == 490000
    assert launch_rate["whole_machines"] == [
        {"host_id": paid_fleet["host"], "num_gpus": 2, "region": None, "available": True}
    ]
    response = client.get(
        "/api/pricing/rates",
        params={"gpu_model": model, "num_gpus": 2, "whole_machine": True},
    )
    assert response.status_code == 200, response.text
    rates = response.json()
    assert rates["total_per_hour"] == 0.98
    assert rates["whole_machine"] is True
    assert rates["total_with_tax"] is None
    assert rates["tax_collection"] == "credit_deposit"
    assert not {"tier", "priority", "service_tier_quote"} & set(rates)
    launch = client.post(
        "/instance",
        json={
            "name": "rate-rest-integration",
            "image": "pytorch/pytorch:latest",
            "gpu_model": model,
            "num_gpus": 2,
            "priority": 10,
            "whole_machine": True,
            "price_id": launch_rate["stripe_price_id"],
        },
    )
    assert launch.status_code == 200, launch.text
    body = launch.json()
    job = body.get("job") or body.get("instance") or body
    jid = job.get("job_id") or body.get("job_id")
    assert jid, body
    paid_fleet["jobs"].append(jid)
    with _get_pg_pool().connection() as conn:
        row = conn.execute(
            "SELECT j.spec,h.amount_micros FROM jobs j JOIN wallet_holds h ON h.hold_id=j.wallet_hold_id WHERE j.job_id=%s",
            (jid,),
        ).fetchone()
    assert row[1] == 980000
    assert row[0]["service_tier_quote"]["total_rate_micros"] == 980000
    assert row[0]["service_tier_quote"]["stripe_price_id"] == launch_rate["stripe_price_id"]
    assert row[0]["host_exclusive"] is True


def test_a_launch_shown_a_rate_that_has_since_moved_is_refused(paid_fleet, monkeypatch):
    from api import app
    from fastapi.testclient import TestClient

    _as_customer(monkeypatch, paid_fleet)
    launch = TestClient(app).post(
        "/instance",
        json={
            "name": "rate-moved",
            "image": "pytorch/pytorch:latest",
            "gpu_model": paid_fleet["model"],
            "price_id": "price_rate_that_moved",
        },
    )
    assert launch.status_code == 409, launch.text
    assert "refresh the launch price" in launch.text


@pytest.mark.parametrize("amount", ["0.00001", "0", "-1", "NaN", "Infinity"])
def test_stripe_import_refuses_unrepresentable_or_invalid_money(amount):
    with pytest.raises(ValueError):
        stripe_amount_micros(
            {"currency": "cad", "billing_scheme": "per_unit", "unit_amount_decimal": amount}
        )


def test_a_mutable_payload_cannot_reprice_or_buy_the_whole_machine(paid_fleet):
    job = submit(paid_fleet)
    with _get_pg_pool().connection() as conn:
        spec, digest = conn.execute(
            "SELECT spec,spec_hash FROM jobs WHERE job_id=%s", (job["job_id"],)
        ).fetchone()
        forged = {
            **job,
            "whole_machine": True,
            "host_exclusive": True,
            "service_tier_quote": {
                **job["service_tier_quote"],
                "whole_machine": True,
                "total_rate_micros": 1,
            },
        }
        conn.execute(
            "UPDATE jobs SET payload=%s,priority=999,effective_priority=999 WHERE job_id=%s",
            (Jsonb(forged), job["job_id"]),
        )
    selected = claim(paid_fleet)
    assert selected.effective_priority == 1
    assert selected.spec == spec
    assert selected.spec_hash == digest
    bound = reserve(paid_fleet, selected)
    with _get_pg_pool().connection() as conn:
        assert conn.execute(
            "SELECT host_exclusive FROM job_attempts WHERE attempt_id=%s", (bound.attempt_id,)
        ).fetchone() == (False,)
        recorded = conn.execute(
            "SELECT placement_explanation->'billing_snapshot'->'service_tier_quote'->>'stripe_price_id' FROM job_attempts WHERE attempt_id=%s",
            (bound.attempt_id,),
        ).fetchone()[0]
    assert recorded == spec["service_tier_quote"]["stripe_price_id"]


def test_hold_renewal_uses_immutable_quote_despite_payload_tampering(paid_fleet):
    from rate_quote import refresh_pending_funding

    job = submit(paid_fleet)
    with _get_pg_pool().connection() as conn:
        conn.execute("UPDATE wallet_holds SET expires_at=0 WHERE job_id=%s", (job["job_id"],))
        conn.execute(
            "UPDATE jobs SET payload=payload||%s::jsonb WHERE job_id=%s",
            (Jsonb({"service_tier_quote": {"total_rate_micros": 1}}), job["job_id"]),
        )
    refresh_pending_funding(scope_gpu_models=[paid_fleet["model"]])
    with _get_pg_pool().connection() as conn:
        held = conn.execute(
            "SELECT h.amount_micros FROM jobs j JOIN wallet_holds h ON h.hold_id=j.wallet_hold_id WHERE j.job_id=%s",
            (job["job_id"],),
        ).fetchone()[0]
    assert held == 490000
    assert claim(paid_fleet).job_id == job["job_id"]


def test_pending_internal_spec_with_json_null_does_not_create_an_instance_hold(paid_fleet):
    from control_plane.job_specs import make_execution_spec, canonical_spec_hash
    from rate_quote import refresh_pending_funding

    job_id = "internal-" + uuid.uuid4().hex
    spec = make_execution_spec(
        {"name": job_id, "gpu_model": paid_fleet["model"], "service_tier_quote": None}
    )
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "INSERT INTO jobs(job_id,status,phase,desired_state,priority,submitted_at,payload,spec,spec_hash,queued_at) VALUES(%s,'queued','pending','running',0,0,'{}',%s,%s,clock_timestamp())",
            (job_id, Jsonb(spec), canonical_spec_hash(spec)),
        )
    paid_fleet["jobs"].append(job_id)
    refresh_pending_funding(scope_gpu_models=[paid_fleet["model"]])
    with _get_pg_pool().connection() as conn:
        assert conn.execute(
            "SELECT count(*) FROM wallet_holds WHERE job_id=%s", (job_id,)
        ).fetchone() == (0,)
