"""An active hold is released when its job has ended or was never placed.

A hold for a job that is still running stays held.
"""

from __future__ import annotations

import json
import time
import uuid

import pytest
from psycopg.rows import dict_row

from billing import BillingEngine
from control_plane.state import initial_desired_state, job_phase

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _c:
        _c.execute("SELECT 1 FROM wallet_holds LIMIT 0")
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"no pg pool: {_e}")
    _pool = None


def _job(job_id: str, status: str) -> None:
    now = time.time()
    with _pool.connection() as conn:
        conn.execute(
            """INSERT INTO jobs
                 (job_id, status, priority, submitted_at, host_id, payload, phase,
                  desired_state, effective_priority, queued_at)
               VALUES (%s, %s, 0, %s, %s, %s, %s, %s, 0,
                       CASE WHEN %s IN ('queued','preempted') THEN to_timestamp(%s) ELSE NULL END)""",
            (
                job_id,
                status,
                now,
                f"host-{job_id}",
                json.dumps({"owner": job_id}),
                job_phase(status),
                initial_desired_state(status),
                status,
                now,
            ),
        )
        conn.commit()


def _hold(customer: str, job_id: str | None, *, age_sec: float) -> str:
    hold_id = str(uuid.uuid4())
    created = time.time() - age_sec
    with _pool.connection() as conn:
        conn.execute(
            """INSERT INTO wallet_holds
                 (hold_id, customer_id, job_id, amount_micros, status,
                  created_at, updated_at, expires_at)
               VALUES (%s, %s, %s, 1000000, 'held', %s, %s, %s)""",
            (hold_id, customer, job_id, created, created, created + 86400),
        )
        conn.commit()
    return hold_id


def _status(hold_id: str) -> str:
    with _pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            row = cur.execute(
                "SELECT status FROM wallet_holds WHERE hold_id = %s::uuid", (hold_id,)
            ).fetchone()
    return row["status"]


@pytest.fixture
def world():
    tag = uuid.uuid4().hex[:10]
    customer = f"orphan-{tag}"
    ended = f"job-ended-{tag}"
    live = f"job-live-{tag}"
    BillingEngine().get_wallet(customer)
    _job(ended, "failed")
    _job(live, "running")
    yield customer, ended, live
    if _pool is None:
        return
    with _pool.connection() as conn:
        conn.execute("DELETE FROM wallet_holds WHERE customer_id = %s", (customer,))
        conn.execute("DELETE FROM jobs WHERE job_id IN (%s, %s)", (ended, live))
        conn.execute("DELETE FROM wallets WHERE customer_id = %s", (customer,))
        conn.commit()


def test_an_orphaned_hold_is_released_and_a_live_jobs_hold_is_not(world):
    customer, ended, live = world
    orphan = _hold(customer, ended, age_sec=3600)
    missing = _hold(customer, None, age_sec=3600)
    kept = _hold(customer, live, age_sec=3600)
    fresh = _hold(customer, ended, age_sec=10)
    result = BillingEngine().release_orphaned_wallet_holds(grace_sec=900)
    released = {item["hold_id"] for item in result["released"]}
    assert orphan in released
    assert missing in released
    assert kept not in released
    assert fresh not in released
    assert _status(orphan) == "released"
    assert _status(kept) == "held"
    assert _status(fresh) == "held"
