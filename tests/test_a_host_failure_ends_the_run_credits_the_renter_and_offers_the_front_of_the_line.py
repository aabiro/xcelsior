"""A host failure ends the run, credits the renter, and offers the front of the line.

The definitive billing rules, What can go wrong, point 4 (owner decision,
December 16, 2026): when the machine running a rental fails mid-run, the run
ends as a host failure. Billing stops at the last heartbeat the platform
received; the run is never put back in the queue to start again elsewhere; the
renter gets a credit of one hour at the rental's rate, capped at what it had
cost so far, as platform credit for usage only, at most three in 30 days and
once per failed attempt; and the renter gets the front of the Start-now line
for the same GPU model, never on the failed machine, for an hour, or at once
if they chose that at launch. The renter's own program crashing is none of
this.
"""

from __future__ import annotations

import time
import uuid

import pytest

from billing import get_billing_engine
from control_plane.db import run_transaction
from control_plane.leases import expire_stale_leases
from db import _get_pg_pool
from rate_quote import usage_charge_micros
from tests.fixtures.native_runtime import running_instance

pytestmark = pytest.mark.needs_db

#: 3.60 per GPU-hour: 1000 micros a second, so seconds read as money.
RATE_CAD = 3.6
HOUR_MICROS = 3_600_000
#: A relaunch is a launch, so its image passes the launch's registry check.
IMAGE = "nvidia/cuda:12.4.1-base-ubuntu22.04"


def _fail_host(job_id: str, *, renewed_ago: float) -> float:
    """The host's last lease renewal was ``renewed_ago`` seconds ago, then it went silent."""
    with _get_pg_pool().connection() as conn:
        renewed = conn.execute(
            "UPDATE placement_leases SET "
            "last_renewed_at = clock_timestamp() - make_interval(secs => %s), "
            "expires_at = clock_timestamp() - make_interval(secs => %s) "
            "WHERE job_id = %s AND status = 'active' "
            "RETURNING EXTRACT(EPOCH FROM last_renewed_at)::float8",
            (renewed_ago, renewed_ago - 300, job_id),
        ).fetchone()[0]
    expired = run_transaction(
        lambda conn: expire_stale_leases(conn, grace_sec=30, current_job_id=job_id)
    )
    assert expired and expired[0]["job_id"] == job_id
    return float(renewed)


def _started(job_id: str) -> float:
    with _get_pg_pool().connection() as conn:
        return float(
            conn.execute(
                "SELECT EXTRACT(EPOCH FROM started_at)::float8 FROM job_attempts WHERE job_id=%s",
                (job_id,),
            ).fetchone()[0]
        )


def _job(job_id: str) -> dict:
    from psycopg.rows import dict_row

    with _get_pg_pool().connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                "SELECT status, reason_code, next_schedule_at, payload FROM jobs WHERE job_id=%s",
                (job_id,),
            ).fetchone()


def _failure_credits(owner: str) -> list[tuple]:
    with _get_pg_pool().connection() as conn:
        return conn.execute(
            "SELECT tx_id, amount_micros, job_id FROM ledger_transactions "
            "WHERE customer_id=%s AND idempotency_key LIKE 'host-failure-credit:%%'",
            (owner,),
        ).fetchall()


def _cleanup_relaunch(failed_job_id: str) -> None:
    with _get_pg_pool().connection() as conn:
        rows = conn.execute(
            "SELECT job_id FROM jobs WHERE spec->'relaunch_after_host_failure'->>'job_id'=%s",
            (failed_job_id,),
        ).fetchall()
        for (job_id,) in rows:
            conn.execute("DELETE FROM outbox_events WHERE aggregate_id=%s", (job_id,))
            conn.execute("DELETE FROM wallet_holds WHERE job_id=%s", (job_id,))
            conn.execute("DELETE FROM jobs WHERE job_id=%s", (job_id,))
        conn.execute("DELETE FROM job_logs WHERE job_id=%s", (failed_job_id,))


@pytest.fixture
def owner():
    owner = f"hostfail-{uuid.uuid4().hex[:10]}"
    get_billing_engine().deposit(owner, 100)
    return owner


@pytest.fixture
def active_scheduler(monkeypatch):
    # A relaunch is a priced launch, which needs the native scheduler to own it.
    monkeypatch.setenv("XCELSIOR_SCHEDULER_MODE", "active")


def test_billing_stops_at_the_last_heartbeat_the_platform_received(owner):
    from control_plane.attempt_billing import billable_end_sql

    engine = get_billing_engine()
    with running_instance(owner=owner, rate_cad=RATE_CAD, image=IMAGE, age_sec=3600) as native:
        job_id = native["job_id"]
        started = _started(job_id)
        renewed = _fail_host(job_id, renewed_ago=1800)
        with _get_pg_pool().connection() as conn:
            billed_to, ended = conn.execute(
                f"SELECT {billable_end_sql('a')}, EXTRACT(EPOCH FROM a.ended_at)::float8 "
                "FROM job_attempts a WHERE a.job_id=%s",
                (job_id,),
            ).fetchone()
            completed, meter_cost = conn.execute(
                "SELECT completed_at, total_cost_micros FROM usage_meters WHERE job_id=%s",
                (job_id,),
            ).fetchone()
        # The lease granted another 300 s and the sweep noticed 1800 s later:
        # neither is billed. The last renewal is.
        assert ended - renewed >= 1790
        assert billed_to == pytest.approx(renewed, abs=1e-6)
        assert completed == pytest.approx(renewed, abs=1e-6)
        assert meter_cost == usage_charge_micros(HOUR_MICROS, renewed - started)

        before = engine.get_wallet(owner)["balance_micros"]
        assert engine.auto_billing_cycle()["errors"] == 0
        assert before - engine.get_wallet(owner)["balance_micros"] == meter_cost
        _cleanup_relaunch(job_id)


def test_a_running_attempt_is_charged_only_through_its_last_lease_renewal(owner):
    from control_plane.attempt_billing import pinned_period_rate

    with running_instance(owner=owner, rate_cad=RATE_CAD, image=IMAGE, age_sec=3600) as native:
        job_id = native["job_id"]
        with _get_pg_pool().connection() as conn:
            renewed = conn.execute(
                "UPDATE placement_leases SET last_renewed_at=clock_timestamp()-interval '90 seconds' "
                "WHERE job_id=%s AND status='active' "
                "RETURNING EXTRACT(EPOCH FROM last_renewed_at)::float8",
                (job_id,),
            ).fetchone()[0]
            _rate, _mode, _started_at, end_cap = pinned_period_rate(
                conn, job_id, owner, native["host_id"]
            )
            *_, live_cap = pinned_period_rate(
                conn, job_id, owner, native["host_id"], live_estimate=True
            )
        assert end_cap == pytest.approx(renewed, abs=1e-6), "a charge never passes the heartbeat"
        assert live_cap > renewed + 60, "the spend estimate does not wait for the next renewal"


def test_a_run_whose_host_failed_is_not_requeued_without_the_opt_in(owner, active_scheduler):
    from control_plane.leases import release_stopped_attempts
    from host_failures import OFFERED, remedy_host_failures

    with running_instance(owner=owner, rate_cad=RATE_CAD, image=IMAGE, age_sec=3600) as native:
        job_id = native["job_id"]
        try:
            _fail_host(job_id, renewed_ago=600)
            job = _job(job_id)
            assert (job["status"], job["reason_code"]) == ("failed", "lease_renewal_timeout")
            assert job["next_schedule_at"] is None
            with _get_pg_pool().connection() as conn:
                conn.execute(
                    "UPDATE hosts SET administrative_state='disabled' WHERE host_id=%s",
                    (native["host_id"],),
                )
            settled = run_transaction(release_stopped_attempts)
            assert [s["requeued"] for s in settled if s["job_id"] == job_id] == [False]
            assert _job(job_id)["status"] == "failed"

            remedy_host_failures()
            record = _job(job_id)["payload"]["host_failure"]
            assert record["relaunch"]["state"] == OFFERED
            assert record["relaunch"]["automatic"] is False
            assert record["relaunch"]["job_id"] is None
            with _get_pg_pool().connection() as conn:
                assert conn.execute(
                    "SELECT count(*) FROM jobs "
                    "WHERE spec->'relaunch_after_host_failure'->>'job_id'=%s",
                    (job_id,),
                ).fetchone() == (0,), "nothing starts until the renter confirms"
                lines = [
                    r[0]
                    for r in conn.execute(
                        "SELECT line FROM job_logs WHERE job_id=%s", (job_id,)
                    ).fetchall()
                ]
            assert record["message"] in lines
            assert "stopped responding" in record["message"]
            assert "heartbeat" not in record["message"].lower()
        finally:
            _cleanup_relaunch(job_id)


def test_a_rental_an_operator_evicts_ends_as_a_host_failure_and_is_not_moved(owner):
    from psycopg.types.json import Jsonb

    from control_plane.attempts import report_attempt_status
    from host_failures import OFFERED, remedy_host_failures

    with running_instance(owner=owner, rate_cad=RATE_CAD, image=IMAGE, age_sec=3600) as native:
        job_id, plan_id = native["job_id"], str(uuid.uuid4())
        victim = {"job_id": job_id, **native["authority"]}
        try:
            with _get_pg_pool().connection() as conn:
                conn.execute(
                    """INSERT INTO action_plans(plan_id,action_type,principal_id,tenant_id,
                       canonical_args,canonical_args_hash,approval_mode,status,expires_at,
                       approved_at,consumed_at)
                       VALUES(%s,'evict_host_workloads','operator','tenant',%s,'hash',
                              'human','executing',now()+interval '1 hour',now(),now())""",
                    (
                        plan_id,
                        Jsonb(
                            {
                                "host_id": native["host_id"],
                                "policy": "host-eviction/v1",
                                "victims": [victim],
                            }
                        ),
                    ),
                )
            run_transaction(
                lambda conn: report_attempt_status(
                    conn,
                    job_id=job_id,
                    host_id=native["host_id"],
                    status="stopped",
                    **native["authority"],
                )
            )
            job = _job(job_id)
            assert (job["status"], job["reason_code"]) == ("failed", "evicted")

            remedy_host_failures()
            record = _job(job_id)["payload"]["host_failure"]
            assert record["cause"] == "evicted"
            assert record["credit_micros"] == HOUR_MICROS
            assert record["relaunch"]["state"] == OFFERED
            assert "taken out of service" in record["message"]
        finally:
            with _get_pg_pool().connection() as conn:
                conn.execute("DELETE FROM action_plans WHERE plan_id=%s", (plan_id,))
            _cleanup_relaunch(job_id)


def test_an_opted_in_relaunch_goes_to_the_front_same_gpu_model_never_the_failed_host(
    owner, active_scheduler
):
    from control_plane.scheduler.claim import claim_next_job
    from control_plane.scheduler.fairness import PAID_PRIORITY, RELAUNCH_PRIORITY
    from control_plane.scheduler.filters import FilterContext, failed_host
    from control_plane.scheduler.reservation import HostNotEligible, reserve_and_bind
    from host_failures import STARTED, remedy_host_failures
    from psycopg.rows import dict_row
    from scheduler import submit_job

    with running_instance(
        owner=owner,
        rate_cad=RATE_CAD,
        image=IMAGE,
        age_sec=3600,
        restart_elsewhere_on_host_failure=True,
    ) as native:
        job_id = native["job_id"]
        with _get_pg_pool().connection() as conn:
            model, quote = conn.execute(
                "SELECT spec->>'gpu_model', spec->'service_tier_quote' FROM jobs WHERE job_id=%s",
                (job_id,),
            ).fetchone()
        # Someone else joined the line for the same GPU model before the failure.
        rival_owner = f"rival-{uuid.uuid4().hex[:8]}"
        get_billing_engine().deposit(rival_owner, 100)
        rival = submit_job("rival", 0, owner=rival_owner, gpu_model=model, image=IMAGE)
        try:
            _fail_host(job_id, renewed_ago=600)
            remedy_host_failures()
            record = _job(job_id)["payload"]["host_failure"]
            assert record["relaunch"]["state"] == STARTED
            new_job_id = record["relaunch"]["job_id"]
            assert new_job_id and new_job_id != job_id
            with _get_pg_pool().connection() as conn:
                with conn.cursor(row_factory=dict_row) as cur:
                    new = cur.execute(
                        "SELECT status, spec, wallet_hold_id FROM jobs WHERE job_id=%s",
                        (new_job_id,),
                    ).fetchone()
            spec = new["spec"]
            assert new["status"] == "queued" and new["wallet_hold_id"] is not None
            assert spec["gpu_model"] == model
            assert spec["service_tier_quote"]["num_gpus"] == quote["num_gpus"]
            assert spec["service_tier_quote"]["whole_machine"] == quote["whole_machine"]
            assert spec["service_tier_quote"]["unit_amount_micros"] == quote["unit_amount_micros"]
            assert spec["launch_spec"]["restart_elsewhere_on_host_failure"] is True
            assert spec["relaunch_after_host_failure"] == {
                "job_id": job_id,
                "host_id": native["host_id"],
            }

            claimed = run_transaction(
                lambda conn: claim_next_job(conn, replica_id="relaunch", scope_gpu_models=[model])
            )
            assert claimed is not None and claimed.job_id == new_job_id, "it goes first"
            assert claimed.effective_priority == RELAUNCH_PRIORITY > PAID_PRIORITY

            assert failed_host(spec, {"host_id": native["host_id"]}, FilterContext()) is not None
            assert failed_host(spec, {"host_id": "another-host"}, FilterContext()) is None
            with pytest.raises(HostNotEligible):
                run_transaction(
                    lambda conn: reserve_and_bind(
                        conn,
                        job_id=new_job_id,
                        claim_token=claimed.claim_token,
                        replica_id="relaunch",
                        host_id=native["host_id"],
                    ),
                    max_attempts=1,
                )

            # A retried sweep starts nothing twice.
            remedy_host_failures()
            with _get_pg_pool().connection() as conn:
                assert conn.execute(
                    "SELECT count(*) FROM jobs "
                    "WHERE spec->'relaunch_after_host_failure'->>'job_id'=%s",
                    (job_id,),
                ).fetchone() == (1,)
        finally:
            _cleanup_relaunch(job_id)
            with _get_pg_pool().connection() as conn:
                conn.execute("DELETE FROM outbox_events WHERE aggregate_id=%s", (rival["job_id"],))
                conn.execute("DELETE FROM wallet_holds WHERE job_id=%s", (rival["job_id"],))
                conn.execute("DELETE FROM jobs WHERE job_id=%s", (rival["job_id"],))


def test_a_confirmed_relaunch_starts_within_the_hour_and_the_offer_expires_after_it(
    owner, active_scheduler
):
    from host_failures import (
        EXPIRED,
        RelaunchRefused,
        offer_seconds,
        remedy_attempt,
        start_relaunch,
    )

    with (
        running_instance(owner=owner, rate_cad=RATE_CAD, image=IMAGE, age_sec=3600) as late,
        running_instance(owner=owner, rate_cad=RATE_CAD, image=IMAGE, age_sec=3600) as prompt,
    ):
        try:
            now = time.time()
            for native in (late, prompt):
                _fail_host(native["job_id"], renewed_ago=600)
                attempt_id = native["authority"]["attempt_id"]
                record = remedy_attempt(attempt_id, now=now)
                assert record is not None
                assert offer_seconds() == 3600
                assert record["relaunch"]["expires_at"] == pytest.approx(now + 3600)

            with pytest.raises(RelaunchRefused) as refused:
                start_relaunch(late["job_id"], automatic=False, now=now + 3601)
            assert refused.value.code == "relaunch_offer_expired"
            assert _job(late["job_id"])["payload"]["host_failure"]["relaunch"]["state"] == EXPIRED

            started = start_relaunch(prompt["job_id"], automatic=False, now=now + 3599)
            assert started is not None and started["replayed"] is False
            again = start_relaunch(prompt["job_id"], automatic=False, now=now + 3599)
            assert again == {"job_id": started["job_id"], "replayed": True}
        finally:
            _cleanup_relaunch(late["job_id"])
            _cleanup_relaunch(prompt["job_id"])


def test_relaunch_and_failure_credit_use_the_failed_attempt_rate(owner, active_scheduler):
    from host_failures import STARTED, remedy_attempt
    from tests._db_helpers import price_test_gpu

    with running_instance(
        owner=owner,
        rate_cad=0.49,
        placement_rate_cad=0.44,
        age_sec=5400,
        image=IMAGE,
        restart_elsewhere_on_host_failure=True,
    ) as native:
        job_id = native["job_id"]
        try:
            with _get_pg_pool().connection() as conn:
                model = conn.execute(
                    "SELECT spec->>'gpu_model' FROM jobs WHERE job_id=%s", (job_id,)
                ).fetchone()[0]
                actual_rate = conn.execute(
                    "SELECT customer_rate_micros FROM job_attempts WHERE attempt_id=%s",
                    (native["authority"]["attempt_id"],),
                ).fetchone()[0]
            assert actual_rate == 440_000
            # Today's rate rises after placement. Neither the credit nor the
            # relaunch may exceed the rate this attempt actually captured.
            price_test_gpu(model, rate_cad=0.59)
            _fail_host(job_id, renewed_ago=600)
            record = remedy_attempt(native["authority"]["attempt_id"])
            assert record is not None
            assert record["credit_micros"] == pytest.approx(440_000, abs=2_000)
            stored = _job(job_id)["payload"]["host_failure"]
            assert stored["relaunch"]["state"] == STARTED
            with _get_pg_pool().connection() as conn:
                relaunched_quote = conn.execute(
                    "SELECT spec->'service_tier_quote'->>'unit_amount_micros' "
                    "FROM jobs WHERE job_id=%s",
                    (stored["relaunch"]["job_id"],),
                ).fetchone()[0]
            assert int(relaunched_quote) == 440_000
        finally:
            _cleanup_relaunch(job_id)


@pytest.mark.parametrize(
    "ran_sec, expected",
    [
        # Ran 30 minutes: the credit is what the rental cost, not a full hour.
        (1800, 1_800_000),
        # Ran 90 minutes: the credit is one hour at its rate.
        (5400, HOUR_MICROS),
    ],
)
def test_the_failure_credit_is_one_hour_at_the_rate_capped_at_the_cost_so_far(
    owner, ran_sec, expected
):
    from billing import double_entry
    from host_failures import remedy_attempt

    with running_instance(
        owner=owner, rate_cad=RATE_CAD, image=IMAGE, age_sec=ran_sec + 600
    ) as native:
        job_id = native["job_id"]
        try:
            _fail_host(job_id, renewed_ago=600)
            before = get_billing_engine().get_wallet(owner)
            record = remedy_attempt(native["authority"]["attempt_id"])
            assert record is not None
            assert record["credit_micros"] == pytest.approx(expected, abs=2_000)
            credits = _failure_credits(owner)
            assert [(amount, job) for _tx, amount, job in credits] == [
                (record["credit_micros"], job_id)
            ]
            after = get_billing_engine().get_wallet(owner)
            assert (
                after["platform_credit_micros"] - before["platform_credit_micros"]
                == record["credit_micros"]
            )
            with _get_pg_pool().connection() as conn:
                postings = dict(
                    conn.execute(
                        "SELECT account, amount_micros FROM ledger_postings WHERE tx_id=%s",
                        (credits[0][0],),
                    ).fetchall()
                )
            assert postings == {
                double_entry.CUSTOMER_PLATFORM: record["credit_micros"],
                double_entry.PLATFORM_PROMOTIONS: -record["credit_micros"],
            }
        finally:
            _cleanup_relaunch(job_id)


def test_a_customer_gets_at_most_three_failure_credits_in_thirty_days(owner):
    from billing import double_entry
    from host_failures import CREDIT_KEY_PREFIX, credits_per_window, remedy_attempt

    assert credits_per_window() == 3
    with _get_pg_pool().connection() as conn:
        for _ in range(3):
            double_entry.post_credit(
                conn,
                owner,
                1_000,
                kind="platform",
                description="earlier failure credit",
                idempotency_key=f"{CREDIT_KEY_PREFIX}{uuid.uuid4()}",
                now=time.time() - 86_400,
            )
        # One older than the window does not count.
        double_entry.post_credit(
            conn,
            owner,
            1_000,
            kind="platform",
            description="a failure credit from long ago",
            idempotency_key=f"{CREDIT_KEY_PREFIX}{uuid.uuid4()}",
            now=time.time() - 31 * 86_400,
        )
        conn.commit()
    with running_instance(owner=owner, rate_cad=RATE_CAD, image=IMAGE, age_sec=3600) as native:
        try:
            _fail_host(native["job_id"], renewed_ago=600)
            record = remedy_attempt(native["authority"]["attempt_id"])
            assert record is not None
            assert record["credit_micros"] == 0
            assert record["credit_withheld"] == "limit_reached"
            assert len(_failure_credits(owner)) == 4
            assert "at most 3 failure credits in 30 days" in record["message"]
        finally:
            _cleanup_relaunch(native["job_id"])


def test_the_failure_credit_is_posted_once_however_often_the_sweep_runs(owner):
    from host_failures import remedy_attempt, remedy_host_failures

    with running_instance(owner=owner, rate_cad=RATE_CAD, image=IMAGE, age_sec=3600) as native:
        job_id = native["job_id"]
        try:
            _fail_host(job_id, renewed_ago=600)
            first = remedy_attempt(native["authority"]["attempt_id"])
            assert first is not None and first["credit_micros"] > 0
            assert remedy_attempt(native["authority"]["attempt_id"]) is None
            remedy_host_failures()
            remedy_host_failures()
            assert len(_failure_credits(owner)) == 1
            assert _job(job_id)["payload"]["host_failure"]["credit_tx_id"] == first["credit_tx_id"]
        finally:
            _cleanup_relaunch(job_id)


def test_the_failure_credit_pays_for_usage_after_paid_credit_and_is_never_cash(owner):
    from billing import double_entry
    from host_failures import remedy_attempt

    with running_instance(owner=owner, rate_cad=RATE_CAD, image=IMAGE, age_sec=3600) as native:
        try:
            _fail_host(native["job_id"], renewed_ago=600)
            record = remedy_attempt(native["authority"]["attempt_id"])
            assert record is not None
            credit = record["credit_micros"]
            wallet = get_billing_engine().get_wallet(owner)
            # A credit is not money paid in: no deposit total, nothing in clearing.
            with _get_pg_pool().connection() as conn:
                accounts = {
                    r[0]
                    for r in conn.execute(
                        "SELECT account FROM ledger_postings WHERE tx_id=%s",
                        (record["credit_tx_id"],),
                    ).fetchall()
                }
                tx_type = conn.execute(
                    "SELECT tx_type FROM ledger_transactions WHERE tx_id=%s",
                    (record["credit_tx_id"],),
                ).fetchone()[0]
            assert tx_type == "credit"
            assert double_entry.PAYMENTS_CLEARING not in accounts
            # Spent on usage: paid credit first, then this platform credit.
            paid = int(wallet["paid_credit_micros"])
            with _get_pg_pool().connection() as conn:
                charge = double_entry.post_charge(
                    conn,
                    owner,
                    paid + credit,
                    description="usage after a host failure",
                    job_id=native["job_id"],
                )
                conn.commit()
            assert charge.by_kind == {
                **({double_entry.CUSTOMER_PAID: -paid} if paid else {}),
                double_entry.CUSTOMER_PLATFORM: -credit,
            }
            assert (
                get_billing_engine().get_wallet(owner)["platform_credit_micros"]
                == int(wallet["platform_credit_micros"]) - credit
            )
        finally:
            _cleanup_relaunch(native["job_id"])


def test_a_renters_own_crash_is_not_a_host_failure(owner):
    from control_plane.attempts import report_attempt_status
    from host_failures import host_failure_cause, remedy_host_failures

    assert host_failure_cause("failed", "container_exited") is None
    assert host_failure_cause("failed", "container_failed", {"error": "exit 1"}) is None
    assert host_failure_cause("succeeded", None) is None
    assert host_failure_cause("cancelled", None) is None
    assert host_failure_cause("failed", "host_gpu_unavailable") == "host_fault"
    assert host_failure_cause("lost", "lease_renewal_timeout") == "stopped_responding"
    assert host_failure_cause("lost", "automatic_resume_pause_limit") == "restart_limit"
    assert host_failure_cause("lost", "automatic_resume_restore_failed") == "restore_failed"
    assert host_failure_cause("cancelled", None, None, "evicted") == "evicted"
    assert host_failure_cause("cancelled", None) is None

    with running_instance(owner=owner, rate_cad=RATE_CAD, image=IMAGE, age_sec=3600) as native:
        job_id = native["job_id"]
        try:
            run_transaction(
                lambda conn: report_attempt_status(
                    conn,
                    job_id=job_id,
                    host_id=native["host_id"],
                    status="failed",
                    failure_code="container_exited",
                    detail={"error": "exit status 1", "exit_code": 1},
                    **native["authority"],
                )
            )
            assert _job(job_id)["status"] == "failed"
            remedy_host_failures()
            assert "host_failure" not in (_job(job_id)["payload"] or {})
            assert _failure_credits(owner) == []
        finally:
            _cleanup_relaunch(job_id)


def test_the_instance_shows_an_expired_offer_as_expired():
    from host_failures import EXPIRED, OFFERED, present

    record = {
        "cause": "stopped_responding",
        "credit_micros": 420_000,
        "gpu_model": "RTX 4090",
        "relaunch": {
            "state": OFFERED,
            "automatic": False,
            "expires_at": 1_000.0,
            "offer_seconds": 3600,
        },
    }
    open_offer = present(record, now=999.0)
    assert open_offer is not None and open_offer["relaunch"]["state"] == OFFERED
    assert "A credit of $0.42 was added to your balance" in open_offer["message"]
    assert "within the next hour" in open_offer["message"]
    expired = present(record, now=1_001.0)
    assert expired is not None and expired["relaunch"]["state"] == EXPIRED
    assert "has expired" in expired["message"]


def test_only_the_renter_takes_the_relaunch_offer_and_a_repeat_returns_the_same_rental(
    active_scheduler,
):
    from fastapi.testclient import TestClient

    from api import app

    client = TestClient(app)

    def account() -> tuple[str, dict]:
        email = f"hostfail-{uuid.uuid4().hex[:10]}@xcelsior.ca"
        reg = client.post(
            "/api/auth/register",
            json={"email": email, "password": "StrongPass123!", "name": "Host failure"},
        ).json()
        login = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
        return reg["user"]["customer_id"], {
            "Authorization": f"Bearer {login.json()['access_token']}"
        }

    renter, headers = account()
    _stranger, stranger_headers = account()
    get_billing_engine().deposit(renter, 100)
    with running_instance(owner=renter, rate_cad=RATE_CAD, image=IMAGE, age_sec=3600) as native:
        job_id = native["job_id"]
        try:
            refused = client.post(f"/instances/{job_id}/relaunch", headers=headers)
            assert refused.status_code == 404, refused.text  # nothing failed yet
            _fail_host(job_id, renewed_ago=600)
            from host_failures import remedy_host_failures

            remedy_host_failures()
            shown = client.get(f"/instance/{job_id}", headers=headers)
            assert shown.status_code == 200, shown.text
            failure = shown.json()["instance"]["host_failure"]
            assert failure["relaunch"]["state"] == "offered"

            other = client.post(f"/instances/{job_id}/relaunch", headers=stranger_headers)
            assert other.status_code in (403, 404), other.text
            first = client.post(f"/instances/{job_id}/relaunch", headers=headers)
            assert first.status_code == 200, first.text
            assert first.json()["replayed"] is False
            again = client.post(f"/instances/{job_id}/relaunch", headers=headers)
            assert again.json() == {**first.json(), "replayed": True}
        finally:
            _cleanup_relaunch(job_id)


def test_the_dashboard_and_the_log_line_say_the_same_sentences():
    import json
    import re
    from pathlib import Path

    from host_failures import RENTER_SENTENCES

    source = (
        Path(__file__).resolve().parents[1] / "api" / "frontend" / "src" / "lib" / "i18n" / "en.ts"
    ).read_text()
    for key, sentence in RENTER_SENTENCES.items():
        found = re.search(rf'"dash\.instances\.host_failure_{key}":\s*("(?:[^"\\]|\\.)*")', source)
        assert found, f"dash.instances.host_failure_{key} is missing from en.ts"
        assert json.loads(found.group(1)) == sentence, key
    assert not any("heartbeat" in sentence.lower() for sentence in RENTER_SENTENCES.values())


def test_the_restart_choice_is_frozen_into_the_approved_launch_and_is_off_by_default():
    from control_plane.launch.canonicalize import canonicalize, spec_hash
    from routes.instances import JobIn

    base = {"name": "train", "gpu_model": "RTX 4090", "image": IMAGE}
    assert JobIn(**base).restart_elsewhere_on_host_failure is False
    off = canonicalize(JobIn(**base).model_dump())
    on = canonicalize(JobIn(**base, restart_elsewhere_on_host_failure=True).model_dump())
    assert (
        "restart_elsewhere_on_host_failure" not in off
    ), "a plan made before the choice keeps its hash"
    assert on["restart_elsewhere_on_host_failure"] is True
    assert spec_hash(on) != spec_hash(off), "an approval covers the choice"


@pytest.mark.parametrize("opted_in", [False, True])
def test_the_renter_is_told_once_why_the_rental_ended_and_what_happens_next(
    owner, active_scheduler, opted_in
):
    """The bell and a push, once per failed attempt, beyond the instance log's one line."""
    from db import NotificationStore, UserStore, auth_connection
    from host_failures import OFFERED, STARTED, remedy_host_failures

    email = f"{owner}@xcelsior.ca"
    user_id = f"user-{owner}"
    UserStore.create_user(
        {
            "user_id": user_id,
            "email": email,
            "name": "Failure Renter",
            "customer_id": owner,
            "created_at": time.time(),
        }
    )
    try:
        with running_instance(
            owner=owner,
            rate_cad=RATE_CAD,
            image=IMAGE,
            age_sec=3600,
            restart_elsewhere_on_host_failure=opted_in,
        ) as native:
            job_id = native["job_id"]
            try:
                _fail_host(job_id, renewed_ago=600)
                remedy_host_failures()
                remedy_host_failures()
                record = _job(job_id)["payload"]["host_failure"]
                told = [
                    n
                    for n in NotificationStore.list_for_user(email, limit=200)
                    if (n.get("data") or {}).get("kind") == "host_failure"
                ]
                assert len(told) == 1, "the renter was told twice, or not at all"
                notice = told[0]
                assert "stopped responding" in notice["body"]
                assert "not billed" in notice["body"]
                if opted_in:
                    assert record["relaunch"]["state"] == STARTED
                    assert "a new" in notice["title"] and "starting" in notice["title"]
                    new_job = record["relaunch"]["job_id"]
                    assert notice["action_url"] == f"/dashboard/instances/{new_job}"
                else:
                    assert record["relaunch"]["state"] == OFFERED
                    assert "relaunch at the front of the line" in notice["title"]
                    assert "front of the line" in notice["body"]
                    assert notice["action_url"] == f"/dashboard/instances/{job_id}"
            finally:
                _cleanup_relaunch(job_id)
    finally:
        with auth_connection() as conn:
            conn.execute("DELETE FROM notifications WHERE user_id = %s", (user_id,))
            conn.execute("DELETE FROM users WHERE user_id = %s", (user_id,))
