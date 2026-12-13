"""A refund is the whole job, and never more than the wallet was charged.

Money reaches each wallet through the ledger (``tests/_ledger.py``). A refund
goes back to the credit kinds the job's charges spent, last-spent first, so a
refund of free credit never turns into paid credit. Wallet and ledger rows stay
behind, because the ledger is append-only; each test uses a new customer id.
"""

from __future__ import annotations

import time
import uuid

import pytest

from billing import BillingEngine
from tests._ledger import charge, fund, unique_customer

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


def _fund_and_charge(owner: str, job_id: str, kinds: dict[str, int]) -> None:
    """Put each kind of credit in the wallet, then charge the job all of it."""
    with BillingEngine()._conn() as conn:
        for kind, micros in kinds.items():
            fund(conn, owner, micros, kind=kind)
        charge(conn, owner, sum(kinds.values()), job_id=job_id)


def _kinds(owner: str) -> tuple[int, int, int]:
    with BillingEngine()._conn() as conn:
        row = conn.execute(
            """SELECT paid_credit_micros, platform_credit_micros, unfunded_credit_micros
                 FROM wallets WHERE customer_id = %s""",
            (owner,),
        ).fetchone()
    return (
        int(row["paid_credit_micros"]),
        int(row["platform_credit_micros"]),
        int(row["unfunded_credit_micros"]),
    )


@pytest.fixture
def job():
    owner = unique_customer("refund")
    job_id = f"job-{owner}"
    BillingEngine().get_wallet(owner)
    yield owner, job_id
    if _pool is None:
        return
    with _pool.connection() as conn:
        conn.execute("DELETE FROM usage_meters WHERE job_id = %s", (job_id,))
        conn.commit()


def test_two_attempts_refund_their_sum_when_the_wallet_was_charged_for_both(job):
    owner, job_id = job
    _meter(job_id, owner, 4_000_000, f"{job_id}-a")
    _meter(job_id, owner, 6_000_000, f"{job_id}-b")
    _fund_and_charge(owner, job_id, {"paid": 10_000_000})
    result = BillingEngine().process_refund(job_id, exit_code=-1, failure_reason="hardware")
    assert result["refund"] is True
    assert result["refund_amount_cad"] == pytest.approx(10.0)
    assert _kinds(owner) == (10_000_000, 0, 0)


def test_a_refund_stops_at_what_the_wallet_was_charged(job):
    owner, job_id = job
    _meter(job_id, owner, 5_000_000, f"{job_id}-a")
    _meter(job_id, owner, 5_000_000, f"{job_id}-b")
    _fund_and_charge(owner, job_id, {"paid": 4_000_000})
    result = BillingEngine().process_refund(job_id, exit_code=-1, failure_reason="hardware")
    assert result["refund_amount_cad"] == pytest.approx(4.0)
    assert _kinds(owner) == (4_000_000, 0, 0)


def test_a_metered_job_that_was_never_charged_refunds_nothing(job):
    owner, job_id = job
    _meter(job_id, owner, 5_000_000, f"{job_id}-a")
    result = BillingEngine().process_refund(job_id, exit_code=-1, failure_reason="hardware")
    assert result["refund"] is False
    assert result["refund_amount_cad"] == 0
    assert _kinds(owner) == (0, 0, 0)


def test_a_refund_goes_back_to_the_kinds_the_job_spent_last_spent_first(job):
    """The charge spends paid, then platform, then unfunded credit.

    A refund of 6 out of 10 returns the 5 of unfunded credit spent last, then 1
    of platform credit, and gives back no paid credit at all.
    """
    owner, job_id = job
    _meter(job_id, owner, 6_000_000, f"{job_id}-{uuid.uuid4().hex[:6]}")
    _fund_and_charge(
        owner, job_id, {"paid": 2_000_000, "platform": 3_000_000, "unfunded": 5_000_000}
    )
    assert _kinds(owner) == (0, 0, 0)
    result = BillingEngine().process_refund(job_id, exit_code=-1, failure_reason="hardware")
    assert result["refund_amount_cad"] == pytest.approx(6.0)
    assert _kinds(owner) == (0, 1_000_000, 5_000_000)
