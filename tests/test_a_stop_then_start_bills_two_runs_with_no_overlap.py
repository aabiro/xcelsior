"""A stop then a start bills two runs, and no second of the first is billed again.

Phase 0 of the definitive build plan pins today's billing before anything on the
billing path changes (invariant I12: a restarted run never overlaps its previous
run's billed time). A start after a stop places a new attempt with its own
snapshot; periodic billing charges each attempt "owed so far minus already
paid" over that attempt's own window, so the second attempt must never see the
first one's seconds as unpaid, nor its charges as paid.

The assertions read the wallet balance, the billing cycles and the usage
meters, never the wallet's row table, so the test holds unchanged when the
ledger replaces those rows.
"""

from __future__ import annotations

import time
import uuid

from billing import get_billing_engine
from control_plane.attempts import report_attempt_status
from control_plane.db import run_transaction
from control_plane.leases import claim_lease
from control_plane.scheduler.claim import claim_next_job
from control_plane.scheduler.reservation import reserve_and_bind
from db import _get_pg_pool
from rate_quote import refresh_pending_funding
from tests.fixtures.native_runtime import running_instance


def _attempt_window(attempt_id: str) -> tuple[float, float | None]:
    with _get_pg_pool().connection() as conn:
        started, ended = conn.execute(
            "SELECT EXTRACT(EPOCH FROM started_at)::float8, EXTRACT(EPOCH FROM ended_at)::float8 "
            "FROM job_attempts WHERE attempt_id=%s",
            (attempt_id,),
        ).fetchone()
    return float(started), None if ended is None else float(ended)


def _meter(attempt_id: str) -> int:
    with _get_pg_pool().connection() as conn:
        row = conn.execute(
            "SELECT total_cost_micros FROM usage_meters WHERE attempt_id=%s AND completed_at>0",
            (str(attempt_id),),
        ).fetchone()
    assert row is not None, f"attempt {attempt_id} has no closed meter"
    return int(row[0])


def _charged_between(job_id: str, start: float, end: float) -> int:
    with _get_pg_pool().connection() as conn:
        return int(
            conn.execute(
                "SELECT COALESCE(SUM(amount_micros),0) FROM billing_cycles "
                "WHERE job_id=%s AND resource_type='gpu' AND status='charged' "
                "AND period_start>=%s AND period_end<=%s",
                (job_id, start, end),
            ).fetchone()[0]
        )


def _place_again(job_id: str, host_id: str) -> dict:
    """Run the requeued job's next attempt on the same host, as the scheduler would."""

    model = f"Rate GPU {job_id}"
    # The requeued run is funded again before it can be claimed, as each billing cycle funds it.
    refresh_pending_funding(scope_gpu_models=[model])

    def reserve(conn):
        claim = claim_next_job(conn, replica_id=job_id, scope_gpu_models=[model])
        assert claim and claim.job_id == job_id
        return reserve_and_bind(
            conn, job_id=job_id, claim_token=claim.claim_token, replica_id=job_id, host_id=host_id
        )

    r = run_transaction(reserve)
    auth = dict(
        job_id=job_id, host_id=host_id, attempt_id=r.attempt_id, fencing_token=r.fencing_token
    )
    run_transaction(
        lambda conn: claim_lease(
            conn, lease_id=r.lease_id, worker_session_id="restart-test", **auth
        )
    )
    run_transaction(lambda conn: report_attempt_status(conn, status="running", **auth))
    return auth


def test_a_stop_then_start_bills_two_attempts_whose_charges_do_not_overlap():
    owner = f"stop-start-{uuid.uuid4().hex[:10]}"
    engine = get_billing_engine()
    engine.deposit(owner, 100)
    before = engine.get_wallet(owner)["balance_micros"]
    with running_instance(owner=owner, rate_cad=3.6, age_sec=1800) as native:
        job_id, host_id = native["job_id"], native["host_id"]
        first = {"job_id": job_id, "host_id": host_id, **native["authority"]}
        with _get_pg_pool().connection() as conn:
            conn.execute(
                "UPDATE usage_meters SET started_at=("
                "SELECT EXTRACT(EPOCH FROM started_at)::float8 FROM job_attempts "
                "WHERE attempt_id=%s) WHERE job_id=%s",
                (first["attempt_id"], job_id),
            )
        assert engine.bill_running_period(job_id, period_end=time.time() - 900)["billed"]

        run_transaction(lambda conn: report_attempt_status(conn, status="stopped", **first))
        assert engine.auto_billing_cycle()["errors"] == 0
        first_start, first_end = _attempt_window(first["attempt_id"])
        first_meter = _meter(first["attempt_id"])
        assert first_meter > 0
        assert _charged_between(job_id, first_start, first_end) == first_meter

        started = engine.start_instance(job_id)
        assert started["started"] is True, started
        second = _place_again(job_id, host_id)
        assert second["attempt_id"] != first["attempt_id"]
        second_start, _ = _attempt_window(second["attempt_id"])
        assert second_start >= first_end, "the second attempt started inside the first"

        # Bill the second attempt, then end it the way a finished run ends.
        time.sleep(1.1)
        engine.bill_running_period(job_id, period_end=time.time())
        run_transaction(lambda conn: report_attempt_status(conn, status="succeeded", **second))
        assert engine.auto_billing_cycle()["errors"] == 0
        _, second_end = _attempt_window(second["attempt_id"])
        second_meter = _meter(second["attempt_id"])
        assert second_meter > 0

        # The first attempt's charges are what they were; the second's are its own.
        assert _charged_between(job_id, first_start, first_end) == first_meter
        assert _charged_between(job_id, second_start, second_end) == second_meter
        with _get_pg_pool().connection() as conn:
            straddling = conn.execute(
                "SELECT count(*) FROM billing_cycles WHERE job_id=%s AND resource_type='gpu' "
                "AND status='charged' AND period_start<%s AND period_end>%s",
                (job_id, second_start, first_end),
            ).fetchone()[0]
        assert straddling == 0, "a charged cycle spans both attempts"
        after = engine.get_wallet(owner)["balance_micros"]
        assert before - after == first_meter + second_meter
