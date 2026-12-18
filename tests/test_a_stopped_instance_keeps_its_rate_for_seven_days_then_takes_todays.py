"""A stopped instance keeps its rate for 7 days from the stop; then a start takes that day's rate.

The definitive billing rules ("Rate locks and quotes") and the owner's Phase 5
decisions (2026-12-18): an instance is one record and each start is a new run
under it. Come back within a week of the stop and nothing changes, whatever
the book did in between. After that, a start takes that day's rate, which the
customer is shown and accepts first; the run is written at the lower of the
accepted rate and the book's rate when it is placed.

``paid_fleet`` publishes the test GPU at 0.49/hr. Real PostgreSQL and the
real app; no Stripe calls and no real payments.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")

from fastapi.testclient import TestClient

from api import app
from billing import get_billing_engine
from control_plane.attempts import report_attempt_status
from control_plane.db import run_transaction
from db import _get_pg_pool
from rate_quote import refresh_pending_funding
from tests._db_helpers import price_test_gpu
from tests._paid_fleet import claim, paid_fleet, reserve, start, submit  # noqa: F401  (fixture)

client = TestClient(app, raise_server_exceptions=False)

LAUNCH = 490_000
TAKE_BP = 2000
RATE_COLUMNS = (
    "customer_rate_micros, list_rate_micros, host_rate_micros, payout_topup_micros, "
    "take_rate_bp, price_book_version, max_rate_micros, billed_gpu_count"
)


def _runs(job_id: str) -> list[tuple]:
    with _get_pg_pool().connection() as conn:
        return conn.execute(
            f"SELECT attempt_number, job_id, {RATE_COLUMNS} FROM job_attempts "
            "WHERE job_id = %s ORDER BY attempt_number",
            (job_id,),
        ).fetchall()


def _publish(fleet, rate_cad: float) -> int:
    price_test_gpu(fleet["model"], vram_gb=24, rate_cad=rate_cad)
    with _get_pg_pool().connection() as conn:
        return int(conn.execute("SELECT book_version FROM live_price_book").fetchone()[0])


def _first_run(fleet) -> tuple[str, dict]:
    job = submit(fleet)
    _, args = start(fleet, reserve(fleet, claim(fleet)))
    return job["job_id"], args


def _stop(args: dict) -> None:
    run_transaction(lambda conn: report_attempt_status(conn, status="stopped", **args))


def _run_again(fleet) -> dict:
    refresh_pending_funding(scope_gpu_models=[fleet["model"]])
    _, args = start(fleet, reserve(fleet, claim(fleet)))
    return args


def _stopped_days_ago(attempt_id: str, days: float) -> datetime:
    with _get_pg_pool().connection() as conn:
        return conn.execute(
            "UPDATE job_attempts SET ended_at = clock_timestamp() - make_interval(secs => %s) "
            "WHERE attempt_id = %s RETURNING ended_at",
            (days * 86400, attempt_id),
        ).fetchone()[0]


def test_a_start_within_seven_days_of_the_stop_keeps_every_rate_whatever_the_book_did(
    paid_fleet,  # noqa: F811
):
    job_id, first = _first_run(paid_fleet)
    (one,) = _runs(job_id)
    assert one[2] == LAUNCH

    _stop(first)
    _stopped_days_ago(first["attempt_id"], 6.9)
    _publish(paid_fleet, 0.60)  # the price rose while it was stopped
    quote = client.get(f"/instances/{job_id}/start-quote").json()["quote"]
    assert quote["locked"] is True and quote["requires_acceptance"] is False
    assert quote["rate_micros_per_gpu_hour"] == LAUNCH
    started = client.post(f"/instances/{job_id}/start")
    assert started.status_code == 200, started.text[:300]
    second = _run_again(paid_fleet)

    _stop(second)
    _publish(paid_fleet, 0.40)  # and fell before the next start
    assert get_billing_engine().start_instance(job_id)["started"] is True
    _run_again(paid_fleet)

    runs = _runs(job_id)
    assert [run[0] for run in runs] == [1, 2, 3], "one instance, a new run per start"
    assert {run[1] for run in runs} == {job_id}
    assert runs[1][2:] == runs[0][2:] and runs[2][2:] == runs[0][2:], "nothing changes"


def test_a_start_after_the_lock_must_accept_todays_rate_and_is_written_at_the_lower(
    paid_fleet,  # noqa: F811
):
    job_id, first = _first_run(paid_fleet)
    _stop(first)
    ended = _stopped_days_ago(first["attempt_id"], 7.1)
    today = _publish(paid_fleet, 0.60)

    quote = client.get(f"/instances/{job_id}/start-quote").json()["quote"]
    assert quote["locked"] is False and quote["requires_acceptance"] is True
    assert quote["rate_micros_per_gpu_hour"] == 600_000
    assert quote["hourly_micros"] == 600_000 and quote["gpu_count"] == 1
    assert quote["book_version"] == today
    assert datetime.fromisoformat(quote["lock_ends_at"]) == ended + timedelta(days=7)

    for body in (None, {"accept_rate_micros": 590_000}):
        refused = client.post(f"/instances/{job_id}/start", json=body)
        assert refused.status_code == 409, refused.text[:300]
        error = refused.json()["error"]
        assert error["code"] == "rate_not_accepted"
        assert error["quote"]["rate_micros_per_gpu_hour"] == 600_000
    with _get_pg_pool().connection() as conn:
        status = conn.execute("SELECT status FROM jobs WHERE job_id = %s", (job_id,)).fetchone()
    assert status[0] == "stopped", "a refused start leaves the instance stopped"

    accepted = client.post(f"/instances/{job_id}/start", json={"accept_rate_micros": 600_000})
    assert accepted.status_code == 200, accepted.text[:300]
    placed_book = _publish(paid_fleet, 0.55)  # the book fell before the run was placed
    second = _run_again(paid_fleet)
    _, run = _runs(job_id)
    assert run[2:] == (550_000, 550_000, 440_000, 0, TAKE_BP, placed_book, 600_000, 1)

    # The new run starts a new lock: a start within 7 days of it keeps its rates.
    _stop(second)
    _publish(paid_fleet, 0.70)
    assert get_billing_engine().start_instance(job_id)["started"] is True
    _run_again(paid_fleet)
    runs = _runs(job_id)
    assert runs[2][2:] == runs[1][2:]


def test_a_restart_of_a_stopped_instance_follows_the_same_lock(paid_fleet):  # noqa: F811
    job_id, first = _first_run(paid_fleet)
    _stop(first)
    _stopped_days_ago(first["attempt_id"], 8)
    _publish(paid_fleet, 0.60)
    engine = get_billing_engine()
    refused = engine.restart_instance(job_id)
    assert refused["restarted"] is False and refused["reason"] == "rate_not_accepted"
    assert refused["quote"]["rate_micros_per_gpu_hour"] == 600_000
    assert engine.restart_instance(job_id, accept_rate_micros=650_000)["restarted"] is True
    _run_again(paid_fleet)
    _, run = _runs(job_id)
    assert run[2] == 600_000 and run[8] == 650_000, "today's rate, under the most accepted"


def test_an_instance_that_has_not_run_has_no_start_quote(paid_fleet):  # noqa: F811
    job = submit(paid_fleet)
    response = client.get(f"/instances/{job['job_id']}/start-quote")
    assert response.status_code == 200, response.text[:300]
    assert response.json()["quote"] is None
