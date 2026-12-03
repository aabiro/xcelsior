"""A managed single run that fails on the platform's side costs the customer nothing.

The run's request is built from input validated before approval, so a failure is ours
unless the model refused that input. Slices debited while it ran are refunded at
settlement, once; a run the model refused, or one that succeeded, settles as before.
"""

import time
from unittest import mock

import pytest

from billing import get_billing_engine
from serverless.metering import (
    MODEL_REJECTED_INPUT,
    charge_serverless_execution,
)
from serverless.service import ServerlessService
from tests.test_serverless_billing_authority import backdate_execution
from tests.test_serverless_native_lifecycle import native, report, start  # noqa: F401

CAP = 500_000


def single_run(x):
    """A running single-run worker with an approved request and one debited slice."""
    from control_plane.launch.service import Principal
    from serverless.job_plans import prepare

    endpoint_id = x.ep["endpoint_id"]
    start(x)
    billing = get_billing_engine()
    billing.deposit(x.owner, 100)
    funded = billing.get_wallet(x.owner)["balance_micros"]
    backdate_execution(x, time.time() - 120)
    plan = prepare(
        Principal(x.owner, x.owner),
        x.ep,
        payload={"prompt": "Say hello"},
        webhook_url=None,
        max_cost_micros=CAP,
        request_key=None,
    )
    with x.pool.connection() as conn:
        conn.execute(
            """UPDATE serverless_endpoints SET spend_limit_micros=%s, single_run=true,
               single_run_rate_micros=3600000, max_workers=1, action_plan_id=%s
               WHERE endpoint_id=%s""",
            (CAP, plan["plan_id"], endpoint_id),
        )
    job = x.repo.enqueue_job(endpoint_id, x.owner, {"prompt": "Say hello"})
    endpoint = x.repo.get_endpoint(endpoint_id)
    slice_ = charge_serverless_execution(billing, x.repo, x.repo.get_worker(x.wid), endpoint)
    assert slice_["charged"] and 0 < funded - billing.get_wallet(x.owner)["balance_micros"] < CAP
    return billing, job, endpoint, funded


def end_run(x, job, status, error=None):
    with x.pool.connection() as conn:
        conn.execute(
            "UPDATE serverless_jobs SET status=%s, error=%s, finished_at=%s WHERE job_id=%s",
            (status, error, time.time(), job["job_id"]),
        )


def release(x):
    assert x.svc.reconcile_endpoint(x.ep["endpoint_id"])["state"] == "run_finished"
    report(x, "stopped")
    worker = x.repo.get_worker(x.wid)
    assert worker["released_at"] is not None
    return worker


def cycles(x):
    with x.pool.connection() as conn:
        return conn.execute(
            "SELECT status, amount_micros FROM billing_cycles WHERE job_id=%s "
            "AND resource_type='serverless_gpu' ORDER BY created_at",
            (x.jid,),
        ).fetchall()


def refunds(x):
    with x.pool.connection() as conn:
        return conn.execute(
            "SELECT amount_micros, job_id FROM wallet_transactions "
            "WHERE customer_id=%s AND tx_type='refund'",
            (x.owner,),
        ).fetchall()


def test_a_run_that_fails_on_our_side_refunds_every_slice_once(native):
    billing, job, endpoint, funded = single_run(native)
    debited = funded - billing.get_wallet(native.owner)["balance_micros"]
    end_run(native, job, "FAILED", "managed inference failed")
    worker = release(native)

    settled = charge_serverless_execution(billing, native.repo, worker, endpoint, final=True)

    assert settled["charged"] is False
    assert settled["reason"] == "platform_fault"
    assert settled["refunded_micros"] == debited
    assert billing.get_wallet(native.owner)["balance_micros"] == funded
    assert [row[0] for row in cycles(native)] == ["refunded"]
    assert refunds(native) == [(debited, native.jid)]
    assert native.repo.single_run_billing(endpoint["endpoint_id"]) == {
        "approved_max_micros": CAP,
        "charged_micros": 0,
        "settlement_pending": False,
    }

    again = charge_serverless_execution(billing, native.repo, worker, endpoint, final=True)
    assert again["charged"] is False and again["refunded_micros"] == 0
    assert billing.get_wallet(native.owner)["balance_micros"] == funded
    assert len(refunds(native)) == 1


def test_a_run_the_model_refused_settles_as_a_charge(native):
    billing, job, endpoint, funded = single_run(native)
    end_run(native, job, "FAILED", f"{MODEL_REJECTED_INPUT} (HTTP 400)")
    worker = release(native)

    settled = charge_serverless_execution(billing, native.repo, worker, endpoint, final=True)

    assert settled.get("reason") != "platform_fault"
    assert refunds(native) == []
    assert "refunded" not in [row[0] for row in cycles(native)]
    assert billing.get_wallet(native.owner)["balance_micros"] < funded
    assert native.repo.single_run_billing(endpoint["endpoint_id"])["settlement_pending"] is False


def test_settlement_waits_for_the_run_to_finish_before_deciding(native):
    billing, job, endpoint, funded = single_run(native)
    balance = billing.get_wallet(native.owner)["balance_micros"]
    native.svc.deprovision_worker(native.wid)
    report(native, "stopped")
    worker = native.repo.get_worker(native.wid)
    assert worker["released_at"] is not None

    waiting = charge_serverless_execution(billing, native.repo, worker, endpoint, final=True)
    assert waiting == {"charged": False, "reason": "awaiting_run_outcome"}
    assert billing.get_wallet(native.owner)["balance_micros"] == balance
    assert native.repo.single_run_billing(endpoint["endpoint_id"])["settlement_pending"] is True

    end_run(native, job, "FAILED", "request timeout exceeded")
    settled = charge_serverless_execution(billing, native.repo, worker, endpoint, final=True)
    assert settled["reason"] == "platform_fault"
    assert billing.get_wallet(native.owner)["balance_micros"] == funded


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (400, f"{MODEL_REJECTED_INPUT} (HTTP 400)"),
        (422, f"{MODEL_REJECTED_INPUT} (HTTP 422)"),
        (404, "managed inference failed"),
        (500, "managed inference failed"),
        (503, "managed inference failed"),
    ],
)
def test_only_the_model_refusing_the_input_is_recorded_as_the_customers(status, error):
    service = ServerlessService(mock.Mock())
    service.repo.get_worker_job_row.return_value = {
        "released_at": None,
        "state": "ready",
        "host_id": "host",
        "scheduler_host_id": "host",
        "attempt_id": "attempt",
        "scheduler_attempt_id": "attempt",
        "lease_active": True,
    }
    completed = []
    service.worker_complete_job = lambda worker_id, job_id, **kw: completed.append(kw)
    service._managed_run_slots.acquire()
    endpoint = {"endpoint_id": "sep-x", "request_timeout_sec": 5}
    job = {"worker_id": "w", "job_id": "j", "payload": {"prompt": "hi"}}
    with (
        mock.patch("serverless.job_plans.managed_request", return_value=("chat/completions", {})),
        mock.patch(
            "serverless.openai_proxy.proxy_request",
            return_value=mock.Mock(status_code=status),
        ),
    ):
        service._execute_managed_run(endpoint, job)
    assert completed == [{"error": error}]
