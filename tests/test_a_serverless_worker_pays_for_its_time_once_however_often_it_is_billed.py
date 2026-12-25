"""A serverless worker pays for its time once, however often the biller comes round.

The biller charges a running worker in slices. Each slice used to round its own
length up to a whole second, so a worker billed often paid for seconds it never
ran. A finished worker whose wallet was suspended was charged again on every
pass: each one failed, wrote another failed record, and could send the customer
another low balance notice, without end.

Real PostgreSQL and a real placement; no Stripe calls and no real payments.
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock

import pytest

from billing import get_billing_engine
from rate_quote import usage_charge_micros
from serverless.metering import bill_active_serverless_workers, charge_serverless_execution
from tests.fixtures.serverless_billing import charge_priced_fixture_slice
from tests.test_serverless_billing_authority import backdate_execution
from tests.test_serverless_native_lifecycle import native, report, start  # noqa: F401

#: What the native fixture's worker is admitted at, in micros per GPU-hour.
RATE = 3_600_000


@pytest.fixture(autouse=True)
def _gpu_time_only(monkeypatch):
    monkeypatch.setenv("XCELSIOR_SERVERLESS_BLENDED_BILLING", "0")


def _cycles(x, status):
    with x.pool.connection() as conn:
        return conn.execute(
            "SELECT duration_seconds, amount_micros FROM billing_cycles WHERE job_id=%s "
            "AND resource_type='serverless_gpu' AND status=%s ORDER BY period_end",
            (x.jid, status),
        ).fetchall()


def _notices(x):
    with x.pool.connection() as conn:
        return conn.execute(
            "SELECT count(*) FROM outbox_events WHERE aggregate_id=%s "
            "AND event_type='billing.v1.wallet_notice_requested'",
            (x.owner,),
        ).fetchone()[0]


def _six_hours_pass(x):
    """The limit on low balance notices has run out."""
    with x.pool.connection() as conn:
        conn.execute("UPDATE wallets SET low_balance_warned_at=1 WHERE customer_id=%s", (x.owner,))


def _finished_and_unpaid(x):
    """A worker that ran 130 seconds and ended on a wallet that cannot pay for them."""
    start(x)
    billing = get_billing_engine()
    billing.deposit(x.owner, 0.05)
    backdate_execution(x, time.time() - 130)
    report(x, "succeeded")
    return billing


def test_slices_add_up_to_the_whole_run_rounded_up_once(native):  # noqa: F811
    start(native)
    billing = get_billing_engine()
    billing.deposit(native.owner, 50)
    allocated = backdate_execution(native, time.time() - 400)
    worker = native.repo.get_worker(native.wid)
    before = billing.get_wallet(native.owner)["balance_micros"]

    for end in (60.4, 120.8, 181.2, 241.6, 301.7):
        assert charge_serverless_execution(
            billing, native.repo, worker, native.ep, period_end=allocated + end
        )["charged"]

    slices = _cycles(native, "charged")
    assert sum(seconds for seconds, _ in slices) == 302
    paid = before - billing.get_wallet(native.owner)["balance_micros"]
    assert paid == sum(micros for _, micros in slices) == usage_charge_micros(RATE, 302)
    endpoint = native.repo.get_endpoint(native.ep["endpoint_id"])
    assert (endpoint["total_gpu_seconds"], endpoint["total_cost_micros"]) == (302, paid)


def test_a_last_slice_inside_a_second_already_paid_for_costs_nothing(native):  # noqa: F811
    start(native)
    billing = get_billing_engine()
    billing.deposit(native.owner, 50)
    allocated = backdate_execution(native, time.time() - 400)
    worker = native.repo.get_worker(native.wid)

    for end in (60.2, 60.9):
        charge_serverless_execution(
            billing, native.repo, worker, native.ep, period_end=allocated + end, final=True
        )
    assert _cycles(native, "charged") == [(61, usage_charge_micros(RATE, 61))]


def test_a_single_runs_slices_never_add_up_to_more_than_its_approved_price():
    rate = 1_234_564  # 605 seconds of it end in a third of a micro
    endpoint = {
        "endpoint_id": "ep-single",
        "owner_id": "cust-single",
        "gpu_tier": "RTX 4090",
        "gpu_count": 1,
        "name": "single",
        "single_run": True,
        "single_run_rate_micros": rate,
    }
    worker = {"scheduler_job_id": "job-single", "host_id": "h-1", "allocated_at": 1_000.0}
    charged = []
    billing = MagicMock()
    billing.charge.side_effect = lambda _owner, cad, **_kw: (
        charged.append(round(cad * 1_000_000)) or {"charged": True, "tx_id": "tx"}
    )
    ends = [1_000 + n * 60.5 for n in range(1, 11)]
    for paid_end, end in zip([None, *ends], ends):
        charge_priced_fixture_slice(
            billing, MagicMock(), worker, endpoint, period_end=end, paid_end=paid_end, final=True
        )
    assert sum(charged) == (605 * rate + 3599) // 3600


def test_an_unpaid_finished_worker_is_recorded_once_and_its_customer_told_once(
    native,  # noqa: F811
):
    billing = _finished_and_unpaid(native)
    ended = native.repo.get_worker(native.wid)["released_at"]

    bill_active_serverless_workers(billing, now=ended + 300)
    assert billing.get_wallet(native.owner)["status"] == "suspended"
    assert len(_cycles(native, "failed")) == 1
    told = _notices(native)
    for n in range(2, 5):
        _six_hours_pass(native)
        bill_active_serverless_workers(billing, now=ended + n * 300)

    assert len(_cycles(native, "failed")) == 1
    assert _notices(native) == told


def test_an_unpaid_finished_worker_is_charged_once_when_its_customer_pays(native):  # noqa: F811
    billing = _finished_and_unpaid(native)
    ended = native.repo.get_worker(native.wid)["released_at"]
    bill_active_serverless_workers(billing, now=ended + 300)
    bill_active_serverless_workers(billing, now=ended + 600)
    [(seconds, owed)] = _cycles(native, "failed")
    assert owed == usage_charge_micros(RATE, seconds)

    billing.deposit(native.owner, 10)
    before = billing.get_wallet(native.owner)["balance_micros"]
    for n in range(3, 6):
        bill_active_serverless_workers(billing, now=ended + n * 300)
    assert _cycles(native, "charged") == [(seconds, owed)]
    assert before - billing.get_wallet(native.owner)["balance_micros"] == owed


def test_a_top_up_too_small_for_an_unpaid_worker_does_not_free_the_wallet(native):  # noqa: F811
    billing = _finished_and_unpaid(native)
    ended = native.repo.get_worker(native.wid)["released_at"]
    bill_active_serverless_workers(billing, now=ended + 300)

    billing.deposit(native.owner, 0.01)
    assert billing.get_wallet(native.owner)["status"] == "active"
    for n in range(2, 6):
        bill_active_serverless_workers(billing, now=ended + n * 300)
    assert billing.get_wallet(native.owner)["status"] == "suspended"
    assert len(_cycles(native, "failed")) == 2  # once for each time the wallet could be tried
    assert _cycles(native, "charged") == []
