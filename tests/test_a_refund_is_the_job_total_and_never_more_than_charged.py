"""A refund is the whole job, and never more than the wallet was charged."""

from __future__ import annotations

import time
import uuid

import pytest

from billing import BillingEngine

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _c:
        _c.execute("SELECT 1 FROM usage_meters LIMIT 0")
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"no pg pool: {_e}")
    _pool = None


def _meter(job_id: str, owner: str, micros: int, suffix: str) -> None:
    now = time.time()
    with _pool.connection() as conn:
        conn.execute(
            """INSERT INTO usage_meters
                 (meter_id, job_id, host_id, owner, started_at, completed_at,
                  duration_sec, gpu_seconds, total_cost_micros, created_at)
               VALUES (%s, %s, 'h', %s, %s, %s, 60, 60, %s, %s)""",
            (f"meter-{suffix}", job_id, owner, now - 60, now, micros, now),
        )
        conn.commit()


def _charge(job_id: str, owner: str, micros: int) -> None:
    with _pool.connection() as conn:
        conn.execute(
            """INSERT INTO wallet_transactions
                 (tx_id, customer_id, tx_type, amount_micros, balance_after_micros,
                  description, job_id, created_at)
               VALUES (%s, %s, 'charge', %s, 0, 'charge', %s, %s)""",
            (f"tx-{uuid.uuid4().hex[:8]}", owner, -micros, job_id, time.time()),
        )
        conn.commit()


@pytest.fixture
def job():
    tag = uuid.uuid4().hex[:10]
    owner = f"refund-{tag}"
    job_id = f"job-refund-{tag}"
    BillingEngine().get_wallet(owner)
    yield owner, job_id
    if _pool is None:
        return
    with _pool.connection() as conn:
        conn.execute("DELETE FROM wallet_transactions WHERE customer_id = %s", (owner,))
        conn.execute("DELETE FROM usage_meters WHERE job_id = %s", (job_id,))
        conn.execute("DELETE FROM wallets WHERE customer_id = %s", (owner,))
        conn.commit()


def test_two_attempts_refund_their_sum_when_nothing_else_was_charged(job):
    owner, job_id = job
    _meter(job_id, owner, 4_000_000, f"{job_id}-a")
    _meter(job_id, owner, 6_000_000, f"{job_id}-b")
    result = BillingEngine().process_refund(job_id, exit_code=-1, failure_reason="hardware")
    assert result["refund"] is True
    assert result["refund_amount_cad"] == pytest.approx(10.0)


def test_a_refund_stops_at_what_the_wallet_was_charged(job):
    owner, job_id = job
    _meter(job_id, owner, 5_000_000, f"{job_id}-a")
    _meter(job_id, owner, 5_000_000, f"{job_id}-b")
    _charge(job_id, owner, 4_000_000)
    result = BillingEngine().process_refund(job_id, exit_code=-1, failure_reason="hardware")
    assert result["refund_amount_cad"] == pytest.approx(4.0)
