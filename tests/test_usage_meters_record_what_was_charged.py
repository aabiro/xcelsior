"""A usage meter records what its customer was charged, so its provider can be paid.

A host's earning accrues only when the job's usage meter equals its wallet
charges. A serverless worker's meter was priced like a VM's, from the attempt's
running report at the host's list rate, while the serverless biller charges
from the worker's allocation (model download and load included: the GPU was
held) at the endpoint's price. On production every serverless job was refused
(b27ea01e, 2026-12-08: $0.0728 charged, $0.0012 metered), and every page that
reads usage meters showed the smaller number. Jobs billed before per-attempt
meters had charged cycles and no meter at all. Migration 179 repairs both.
"""

import time
import uuid

import pytest
from psycopg.rows import dict_row

from billing import get_billing_engine
from control_plane.attempt_billing import billable_end_sql
from provider_settlement import SettlementNotEligible, reconciled_charge
from serverless.metering import bill_active_serverless_workers
from tests.test_serverless_native_lifecycle import native, report, start  # noqa: F401


def _load_then_run(x, *, load_seconds: float, run_seconds: float) -> tuple[float, float]:
    """The worker held the GPU from its allocation; its health check passed later."""
    now = time.time()
    with x.pool.connection() as conn:
        conn.execute(
            "UPDATE job_attempts SET reserved_at=to_timestamp(%s), started_at=to_timestamp(%s)"
            " WHERE attempt_id=%s",
            (now - load_seconds - run_seconds, now - run_seconds, x.r.attempt_id),
        )
        allocated, started = conn.execute(
            "SELECT EXTRACT(EPOCH FROM reserved_at)::float8, EXTRACT(EPOCH FROM started_at)::float8"
            " FROM job_attempts WHERE attempt_id=%s",
            (x.r.attempt_id,),
        ).fetchone()
        # The attempt path opened the meter at the running report.
        conn.execute("UPDATE usage_meters SET started_at=%s WHERE job_id=%s", (started, x.jid))
    x.repo.update_worker(x.wid, allocated_at=allocated)
    return allocated, started


def _ledger(x) -> dict:
    with x.pool.connection() as conn:
        conn.row_factory = dict_row
        meter = conn.execute("SELECT * FROM usage_meters WHERE job_id=%s", (x.jid,)).fetchone()
        charged = conn.execute(
            "SELECT -COALESCE(SUM(amount_micros), 0)::bigint AS micros FROM ledger_transactions"
            " WHERE job_id=%s AND tx_type='charge'",
            (x.jid,),
        ).fetchone()["micros"]
        ended = conn.execute(
            f"SELECT {billable_end_sql('a')} AS ended FROM job_attempts a WHERE a.attempt_id=%s",
            (x.r.attempt_id,),
        ).fetchone()["ended"]
        marker = conn.execute(
            "SELECT 1 FROM billing_cycles WHERE cycle_id=%s",
            (f"serverless-settlement:{x.wid}",),
        ).fetchone()
    return {"meter": meter, "charged": int(charged), "ended": ended, "settled": bool(marker)}


@pytest.fixture
def provider(native):  # noqa: F811
    """The fixture host belongs to a CAD provider account, as production's hosts do."""
    provider_id = f"prov-meter-{uuid.uuid4().hex[:12]}"
    with native.pool.connection() as conn:
        conn.execute(
            """INSERT INTO provider_accounts (
                   provider_id, provider_type, stripe_account_id, status, email, legal_name,
                   country, province, created_at, default_currency)
               VALUES (%s, 'individual', '', 'active', %s, 'Meter Provider', 'CA', 'ON', %s,
                       'cad')""",
            (provider_id, f"{provider_id}@example.test", time.time()),
        )
        conn.execute("UPDATE hosts SET provider_id=%s WHERE host_id=%s", (provider_id, native.hid))
    yield provider_id
    with native.pool.connection() as conn:
        conn.execute("DELETE FROM payout_splits WHERE job_id=%s", (native.jid,))
        conn.execute("UPDATE hosts SET provider_id=NULL WHERE host_id=%s", (native.hid,))
        conn.execute("DELETE FROM provider_accounts WHERE provider_id=%s", (provider_id,))


def _settle(x, provider_id):
    """What the host's earning would be accrued from: the job's exact, reconciled charge."""
    with x.pool.connection() as conn:
        conn.row_factory = dict_row
        job = conn.execute(
            """SELECT j.job_id, j.host_id, j.spec->>'job_type' AS job_type,
                      NULLIF(j.owner_id, '') AS job_owner, h.provider_id
                 FROM jobs j JOIN hosts h ON h.host_id = j.host_id
                WHERE j.job_id = %s FOR UPDATE OF j""",
            (x.jid,),
        ).fetchone()
        assert job["provider_id"] == provider_id
        _customer, charged = reconciled_charge(
            conn, job_id=x.jid, auth=dict(job), allow_attempt_hosts=True
        )
        conn.rollback()
    return {"source_total_micros": charged}


def test_a_serverless_worker_is_metered_and_paid_on_what_it_charged(native, provider):  # noqa: F811
    start(native)
    billing = get_billing_engine()
    billing.deposit(native.owner, 50)
    allocated, started = _load_then_run(native, load_seconds=540, run_seconds=60)

    bill_active_serverless_workers(billing, now=allocated + 570)
    running = _ledger(native)
    assert running["charged"] > 0
    assert running["meter"]["total_cost_micros"] == running["charged"]

    report(native, "succeeded")
    released = native.repo.get_worker(native.wid)["released_at"]
    bill_active_serverless_workers(billing, now=released + 1)
    done = _ledger(native)

    assert done["settled"]
    assert done["charged"] > running["charged"]
    meter = done["meter"]
    assert meter["total_cost_micros"] == done["charged"]
    assert meter["started_at"] == pytest.approx(allocated)
    assert meter["completed_at"] == pytest.approx(done["ended"])
    # The nine minutes of model load were charged, so they are metered.
    assert meter["duration_sec"] == pytest.approx(done["ended"] - allocated, abs=0.01)
    assert meter["base_rate_per_hour"] == pytest.approx(3.6)

    split = _settle(native, provider)
    assert split["source_total_micros"] == done["charged"]


def test_settlement_waits_for_a_serverless_workers_last_slice(native, provider):  # noqa: F811
    start(native)
    billing = get_billing_engine()
    billing.deposit(native.owner, 50)
    _load_then_run(native, load_seconds=540, run_seconds=60)
    bill_active_serverless_workers(billing)
    report(native, "succeeded")

    # The meter follows the slices charged so far, so it agrees with the
    # wallet before the last slice too; one settlement per job means paying
    # now would leave that slice's share unpaid.
    before = _ledger(native)
    assert not before["settled"]
    assert before["meter"]["total_cost_micros"] == before["charged"]
    with pytest.raises(SettlementNotEligible) as refused:
        _settle(native, provider)
    assert refused.value.reason == "billing_in_progress"

    released = native.repo.get_worker(native.wid)["released_at"]
    bill_active_serverless_workers(billing, now=released + 1)
    assert _settle(native, provider)["source_total_micros"] == _ledger(native)["charged"]


def test_a_worker_whose_budget_ran_out_is_marked_billed(native):  # noqa: F811
    """A reusable endpoint's worker stopped by its budget was retried every tick."""
    start(native)
    get_billing_engine().deposit(native.owner, 50)
    _load_then_run(native, load_seconds=60, run_seconds=60)
    with native.pool.connection() as conn:
        conn.execute(
            "UPDATE serverless_endpoints SET spend_limit_micros=1000, total_cost_micros=1000"
            " WHERE endpoint_id=%s",
            (native.ep["endpoint_id"],),
        )
    report(native, "succeeded")
    released = native.repo.get_worker(native.wid)["released_at"]
    bill_active_serverless_workers(get_billing_engine(), now=released + 1)
    done = _ledger(native)
    assert done["settled"]
    assert done["charged"] == 0 and done["meter"]["total_cost_micros"] == 0
