"""Every launch is priced at its GPU type's rate in the live book, held, placed and billed exactly.

A launch is quoted today's rate of its GPU type times its GPU count; renting
the whole machine is the same rate times every GPU on it. The quote is funded
before the job can be claimed, frozen into the job, checked again under the
host lock against the book row it was read from, and placement writes the
rental's rates from it (the lower of the quote and that moment's rate).

Uses isolated per-test GPU types and real PostgreSQL; no Stripe calls and no
real payments. Books are append-only, so fixtures retire their GPU types.
"""

from __future__ import annotations

import time
import uuid

import pytest
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from billing import get_billing_engine
from db import _get_pg_pool
from rate_quote import (
    FundingRequired,
    RateAboveMax,
    quote_rate,
    usage_charge_micros,
)
from control_plane.attempts import report_attempt_status
from control_plane.db import run_transaction
from control_plane.scheduler.reservation import CapacityConflict, HostNotEligible
from tests._paid_fleet import claim, paid_fleet, reserve, start, submit  # noqa: F401  (fixture)
from tests._db_helpers import placed_test_attempt, price_test_gpu


def _live_book_version() -> int:
    with _get_pg_pool().connection() as conn:
        return conn.execute("SELECT book_version FROM live_price_book").fetchone()[0]


def test_a_quote_is_todays_rate_times_the_gpu_count_and_refuses_a_rate_above_the_max(paid_fleet):
    model = paid_fleet["model"]
    one = quote_rate(model)
    assert one["total_rate_micros"] == one["unit_amount_micros"] == 490000
    # Without a max, the most the customer agreed to is the rate quoted.
    assert one["max_rate_micros"] == 490000
    assert (one["policy_version"], one["tier"]) == ("rate-quote-v2", "standard")
    assert one["price_book_version"] == _live_book_version()
    assert one["whole_machine"] is False
    assert quote_rate(model, num_gpus=2)["total_rate_micros"] == 980000
    # At or above today's rate the launch is quoted today's rate.
    assert quote_rate(model, max_rate_micros=490000) == one
    capped = quote_rate(model, max_rate_micros=600000)
    assert (capped["unit_amount_micros"], capped["max_rate_micros"]) == (490000, 600000)
    with pytest.raises(RateAboveMax) as refused:
        quote_rate(model, max_rate_micros=489999)
    assert refused.value.rate_micros == 490000
    assert "$0.49/hr" in str(refused.value)
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="max_rate_micros"):
            quote_rate(model, max_rate_micros=bad)
    for count in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive GPU count"):
            quote_rate(model, num_gpus=count)
    assert not {"priority", "label", "host_exclusive", "stripe_price_id"} & set(one)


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
    # A new book raises the rate; the queued launch keeps the rate it was quoted.
    price_test_gpu(paid_fleet["model"], vram_gb=24, rate_cad=0.59)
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


def test_a_running_rental_keeps_its_rate_when_a_new_book_moves_it(paid_fleet):
    job = submit(paid_fleet)
    reservation = reserve(paid_fleet, claim(paid_fleet))
    _, args = start(paid_fleet, reservation)
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE job_attempts SET started_at=clock_timestamp()-make_interval(secs=>%s) WHERE attempt_id=%s",
            (61, reservation.attempt_id),
        )
        # The host has just renewed its lease: a charge runs to the last renewal.
        conn.execute(
            "UPDATE placement_leases SET last_renewed_at=clock_timestamp() WHERE attempt_id=%s",
            (reservation.attempt_id,),
        )
        conn.row_factory = dict_row
        rate = conn.execute(
            "SELECT customer_rate_micros, billed_gpu_count FROM job_attempts WHERE attempt_id=%s",
            (reservation.attempt_id,),
        ).fetchone()
        started = float(
            conn.execute(
                "SELECT EXTRACT(EPOCH FROM started_at) FROM job_attempts WHERE attempt_id=%s",
                (reservation.attempt_id,),
            ).fetchone()["extract"]
        )
        conn.execute(
            "UPDATE hosts SET payload=jsonb_set(payload,'{cost_per_hour}','999') WHERE host_id=%s",
            (paid_fleet["host"],),
        )
    # A new book triples the rate after the rental started: billing never reads it.
    price_test_gpu(paid_fleet["model"], vram_gb=24, rate_cad=1.47)
    assert (rate["customer_rate_micros"], rate["billed_gpu_count"]) == (490000, 1)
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
    assert cycle[1]["price_book_version"] == job["service_tier_quote"]["price_book_version"]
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
    assert meter[0]["price_book_version"] == job["service_tier_quote"]["price_book_version"]


def test_the_book_row_a_quote_was_read_from_is_immutable_in_the_database(paid_fleet):
    import psycopg

    quote = quote_rate(paid_fleet["model"])
    with pytest.raises(psycopg.errors.InsufficientPrivilege, match="never changed"):
        with _get_pg_pool().connection() as conn:
            conn.execute(
                "UPDATE price_rows SET list_rate_micros=1 "
                "WHERE book_version=%s AND gpu_type_id=%s AND tier=%s",
                (quote["price_book_version"], quote["gpu_type_id"], quote["tier"]),
            )


def test_a_multi_gpu_invoice_line_shows_the_rate_it_was_charged(paid_fleet):
    engine = get_billing_engine()
    quote = quote_rate(paid_fleet["model"], num_gpus=2)
    now = time.time()
    jid = f"invoice-rate-{uuid.uuid4().hex[:8]}"
    paid_fleet["jobs"].append(jid)
    job = {
        "job_id": jid,
        "owner": paid_fleet["owner"],
        "started_at": now - 3600,
        "completed_at": now,
        "service_tier_quote": quote,
        "num_gpus": 2,
    }
    placed_test_attempt(job, paid_fleet["host"])
    meter = engine.meter_job(
        job,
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
    assert line["rate_per_gpu_micros"] == 490000
    assert not {"service_tier", "gpu_exclusive_price_id", "stripe_price_id"} & set(line)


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
    assert launch_rate["price_book_version"] == _live_book_version()
    assert not {"stripe_price_id", "stripe_product_id", "lookup_key"} & set(launch_rate)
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
            "max_rate_micros": launch_rate["unit_amount_micros"],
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
    assert row[0]["service_tier_quote"]["max_rate_micros"] == launch_rate["unit_amount_micros"]
    assert row[0]["service_tier_quote"]["gpu_type_id"] == launch_rate["gpu_type_id"]
    assert row[0]["host_exclusive"] is True


def test_a_launch_shown_a_rate_that_has_since_risen_is_refused_with_the_new_rate(
    paid_fleet, monkeypatch
):
    from api import app
    from fastapi.testclient import TestClient

    _as_customer(monkeypatch, paid_fleet)
    client = TestClient(app)
    shown = client.get("/api/pricing/launch-rate", params={"gpu_model": paid_fleet["model"]})
    # The day's publish lands between the view and the click and raises the rate.
    price_test_gpu(paid_fleet["model"], vram_gb=24, rate_cad=0.55)
    launch = client.post(
        "/instance",
        json={
            "name": "rate-moved",
            "image": "pytorch/pytorch:latest",
            "gpu_model": paid_fleet["model"],
            "max_rate_micros": shown.json()["unit_amount_micros"],
        },
    )
    assert launch.status_code == 409, launch.text
    assert "$0.55/hr" in launch.text
    with _get_pg_pool().connection() as conn:
        assert conn.execute(
            "SELECT count(*) FROM wallet_holds WHERE customer_id=%s", (paid_fleet["owner"],)
        ).fetchone() == (0,)


def test_a_launch_shown_a_rate_that_has_since_fallen_launches_at_the_lower_rate(
    paid_fleet, monkeypatch
):
    from api import app
    from fastapi.testclient import TestClient

    _as_customer(monkeypatch, paid_fleet)
    client = TestClient(app)
    shown = client.get("/api/pricing/launch-rate", params={"gpu_model": paid_fleet["model"]})
    price_test_gpu(paid_fleet["model"], vram_gb=24, rate_cad=0.44)
    launch = client.post(
        "/instance",
        json={
            "name": "rate-fell",
            "image": "pytorch/pytorch:latest",
            "gpu_model": paid_fleet["model"],
            "max_rate_micros": shown.json()["unit_amount_micros"],
        },
    )
    assert launch.status_code == 200, launch.text
    body = launch.json()
    jid = (body.get("instance") or body)["job_id"]
    paid_fleet["jobs"].append(jid)
    with _get_pg_pool().connection() as conn:
        quote, held = conn.execute(
            "SELECT j.spec->'service_tier_quote', h.amount_micros FROM jobs j "
            "JOIN wallet_holds h ON h.hold_id = j.wallet_hold_id WHERE j.job_id = %s",
            (jid,),
        ).fetchone()
    # Quoted, held and bound at the lower rate: placement can only lower it further.
    assert (quote["unit_amount_micros"], quote["max_rate_micros"], held) == (440000, 440000, 440000)


def test_an_interactive_launch_is_held_and_priced_on_the_gpu_type_it_was_quoted(
    paid_fleet, monkeypatch
):
    """An interactive launch hands the scheduler no VRAM, so the GPU type it was
    quoted goes with it: holding or quoting the model's smallest variant instead
    would under-fund it and bind GPUs too small to run it."""
    from api import app
    from fastapi.testclient import TestClient

    _as_customer(monkeypatch, paid_fleet)
    price_test_gpu(paid_fleet["model"], vram_gb=48, rate_cad=0.89)
    launch = TestClient(app).post(
        "/instance",
        json={
            "name": "rate-bigger-variant",
            "image": "pytorch/pytorch:latest",
            "gpu_model": paid_fleet["model"],
            "vram_needed_gb": 40,
            "interactive": True,
        },
    )
    assert launch.status_code == 200, launch.text
    jid = (launch.json().get("instance") or launch.json())["job_id"]
    paid_fleet["jobs"].append(jid)
    with _get_pg_pool().connection() as conn:
        quote, held = conn.execute(
            "SELECT j.spec->'service_tier_quote', h.amount_micros FROM jobs j "
            "JOIN wallet_holds h ON h.hold_id = j.wallet_hold_id WHERE j.job_id = %s",
            (jid,),
        ).fetchone()
    assert (quote["vram_gb"], quote["unit_amount_micros"], held) == (48, 890000, 890000)


def test_interactive_placement_binds_only_the_priced_variant_under_device_locks(paid_fleet):
    from scheduler import submit_job

    model = paid_fleet["model"]
    price_test_gpu(model, vram_gb=48, rate_cad=0.89)
    selected = quote_rate(model, min_vram_gb=40)
    job = submit_job(
        "priced-variant",
        0,
        gpu_model=model,
        gpu_type_id=selected["gpu_type_id"],
        interactive=True,
        owner=paid_fleet["owner"],
    )
    paid_fleet["jobs"].append(job["job_id"])
    claimed = claim(paid_fleet)
    with pytest.raises(CapacityConflict):
        reserve(paid_fleet, claimed)

    # One device is the quoted 48 GB variant; its 24 GB neighbour sorts first.
    with _get_pg_pool().connection() as conn:
        conn.execute(
            """UPDATE host_gpu_devices SET total_vram_mb=49152, allocatable_vram_mb=49152
                 WHERE host_id=%s AND device_index=1""",
            (paid_fleet["host"],),
        )
    placed = reserve(paid_fleet, claimed)
    with _get_pg_pool().connection() as conn:
        sizes = conn.execute(
            """SELECT d.total_vram_mb FROM gpu_device_allocations a
                 JOIN host_gpu_devices d USING (gpu_device_id)
                WHERE a.attempt_id=%s AND a.released_at IS NULL""",
            (placed.attempt_id,),
        ).fetchall()
    assert sizes == [(49152,)]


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
            "SELECT placement_explanation->'billing_snapshot'->'service_tier_quote',"
            " customer_rate_micros, billed_gpu_count FROM job_attempts WHERE attempt_id=%s",
            (bound.attempt_id,),
        ).fetchone()
    assert recorded == (spec["service_tier_quote"], 490000, 1)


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


def _attempt_rates(attempt_id: str) -> tuple:
    with _get_pg_pool().connection() as conn:
        return conn.execute(
            "SELECT billed_gpu_count, max_rate_micros, customer_rate_micros, list_rate_micros,"
            " host_rate_micros, payout_topup_micros, take_rate_bp, price_book_version"
            " FROM job_attempts WHERE attempt_id=%s",
            (attempt_id,),
        ).fetchone()


def test_a_launch_placed_after_a_publish_pays_the_lower_of_its_quote_and_that_moments_rate(
    paid_fleet,
):
    """The rules, "Data model and billing rules" 2: written once, when the rental is placed,
    at the lower of the rate quoted and that day's rate; host pay is worked out from that
    day's rate before any deal, rounded down."""
    from take_rate import terms_in_force

    take = terms_in_force().flat_bp  # the ladder is off: every host pays the flat take
    queued_high = submit(paid_fleet)
    # The day's publish lowers the rate while the launch waits in the queue.
    price_test_gpu(paid_fleet["model"], vram_gb=24, rate_cad=0.44)
    lowered = _live_book_version()
    placed_low = reserve(paid_fleet, claim(paid_fleet))
    assert _attempt_rates(placed_low.attempt_id) == (
        1,
        490000,
        440000,
        440000,
        440000 * (10_000 - take) // 10_000,
        0,
        take,
        lowered,
    )
    assert queued_high["service_tier_quote"]["unit_amount_micros"] == 490000

    submit(paid_fleet)
    # The next publish raises it: the launch keeps the rate it was quoted, and the
    # host is paid from the day's higher rate (the platform pays the difference).
    price_test_gpu(paid_fleet["model"], vram_gb=24, rate_cad=0.59)
    raised = _live_book_version()
    placed_high = reserve(paid_fleet, claim(paid_fleet))
    assert _attempt_rates(placed_high.attempt_id) == (
        1,
        440000,
        440000,
        590000,
        590000 * (10_000 - take) // 10_000,
        0,
        take,
        raised,
    )


def test_a_payout_top_up_in_the_book_goes_into_the_rentals_snapshot(paid_fleet):
    """The rules, "Launch overrides": the top-up goes into the payout snapshot at launch."""
    from datetime import datetime, timezone

    import price_book

    quote = quote_rate(paid_fleet["model"])
    price_book.add_override(
        quote["gpu_type_id"],
        "standard",
        "topup",
        20_000,
        starts_at=datetime(2000, 1, 1, tzinfo=timezone.utc),
        expires_at=datetime(3000, 1, 1, tzinfo=timezone.utc),
        reason="test top-up",
        by="test",
    )
    price_test_gpu(paid_fleet["model"], vram_gb=24, rate_cad=0.49)
    submit(paid_fleet)
    placed = reserve(paid_fleet, claim(paid_fleet))
    rates = _attempt_rates(placed.attempt_id)
    # The customer's rate is untouched; the host's top-up is recorded beside its rate.
    assert (rates[2], rates[3], rates[5]) == (490000, 490000, 20_000)


def test_a_launch_whose_gpu_type_left_the_book_is_not_placed(paid_fleet):
    from tests._db_helpers import retire_test_gpu

    submit(paid_fleet)
    retire_test_gpu(paid_fleet["model"])
    # A publish without the type: the live book no longer prices it.
    price_test_gpu(f"Other GPU {uuid.uuid4().hex[:8]}")
    with pytest.raises(HostNotEligible, match="billable placement evidence is invalid"):
        reserve(paid_fleet, claim(paid_fleet))
