"""Actual native execution and a captured quote are required to debit a wallet."""

import time
from unittest import mock

import pytest

from billing import get_billing_engine
from serverless.metering import charge_serverless_execution
from tests.test_serverless_native_lifecycle import native, start, report  # noqa: F401


def backdate_execution(x, allocated):
    """Age the native allocation/start evidence together, never observations alone."""
    with x.pool.connection() as conn:
        conn.execute(
            "UPDATE job_attempts SET reserved_at=to_timestamp(%s),started_at=to_timestamp(%s) "
            "WHERE attempt_id=%s",
            (allocated, allocated, x.r.attempt_id),
        )
        allocated = conn.execute(
            "SELECT EXTRACT(EPOCH FROM started_at)::float8 FROM job_attempts WHERE attempt_id=%s",
            (x.r.attempt_id,),
        ).fetchone()[0]
        conn.execute("UPDATE usage_meters SET started_at=%s WHERE job_id=%s", (allocated, x.jid))
    x.repo.update_worker(x.wid, allocated_at=allocated)
    return allocated


def test_serverless_future_period_is_capped_at_server_execution(native):
    start(native)
    billing = get_billing_engine()
    billing.deposit(native.owner, 100)
    backdate_execution(native, time.time() - 120)
    before = billing.get_wallet(native.owner)["balance_micros"]
    result = charge_serverless_execution(
        billing,
        native.repo,
        native.repo.get_worker(native.wid),
        native.ep,
        period_end=time.time() + 3600,
        final=True,
    )
    assert result["charged"]
    assert 120_000 <= before - billing.get_wallet(native.owner)["balance_micros"] < 180_000
    with native.pool.connection() as conn:
        assert conn.execute(
            "SELECT max(period_end)<=EXTRACT(EPOCH FROM clock_timestamp()) FROM billing_cycles WHERE job_id=%s",
            (native.jid,),
        ).fetchone() == (True,)


def test_serverless_cannot_bill_a_corrupt_allocation_before_native_reservation(native):
    start(native)
    billing = get_billing_engine()
    billing.deposit(native.owner, 100)
    native.repo.update_worker(native.wid, allocated_at=time.time() - 180)
    result = charge_serverless_execution(
        billing, native.repo, native.repo.get_worker(native.wid), native.ep, final=True
    )
    assert result == {"charged": False, "reason": "native_running_evidence_missing"}
    assert billing.get_wallet(native.owner)["balance_cad"] == 100


def test_endpoint_cap_bounds_debits_and_releases_capacity(native):
    start(native)
    billing = get_billing_engine()
    billing.deposit(native.owner, 100)
    allocated = backdate_execution(native, time.time() - 180)
    endpoint_id = native.ep["endpoint_id"]
    cap_micros = 80_037
    with native.pool.connection() as conn:
        conn.execute(
            "UPDATE serverless_endpoints SET spend_limit_micros=%s WHERE endpoint_id=%s",
            (cap_micros, endpoint_id),
        )
    before = billing.get_wallet(native.owner)["balance_micros"]
    worker = native.repo.get_worker(native.wid)

    for seconds in (60, 120):
        assert charge_serverless_execution(
            billing, native.repo, worker, native.ep, period_end=allocated + seconds, final=True
        )["charged"]
    rejected = charge_serverless_execution(
        billing, native.repo, worker, native.ep, period_end=allocated + 150, final=True
    )
    assert not rejected["charged"] and rejected["reason"] == "endpoint_budget_exhausted"
    assert before - billing.get_wallet(native.owner)["balance_micros"] == cap_micros
    assert native.repo.get_endpoint(endpoint_id)["total_cost_micros"] == cap_micros
    with native.pool.connection() as conn:
        assert conn.execute(
            "SELECT sum(amount_micros) FROM billing_cycles WHERE job_id=%s AND status='charged'",
            (native.jid,),
        ).fetchone() == (cap_micros,)

    native.repo.enqueue_job(endpoint_id, native.owner, {})
    assert native.repo.claim_next_job(endpoint_id, native.wid) is None
    assert native.svc.warm_endpoint(endpoint_id)["state"] == "budget_exhausted"
    assert native.svc.reconcile_endpoint(endpoint_id)["state"] == "budget_exhausted"
    assert native.repo.get_worker(native.wid)["state"] == "draining"


@pytest.mark.parametrize("real_gpu", [False, True], ids=["fixture", "local-gpu"])
def test_managed_single_run_collects_its_result_and_settlement(native, real_gpu):
    from contextlib import nullcontext
    import json
    import os
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from control_plane.launch.service import Principal
    from serverless.job_plans import prepare

    endpoint_id = native.ep["endpoint_id"]
    cap = 70_037
    received = []
    gpu_port = int(os.environ.get("XCELSIOR_TEST_MANAGED_GPU_PORT", "0")) if real_gpu else 0
    if real_gpu and not gpu_port:
        pytest.skip("Set XCELSIOR_TEST_MANAGED_GPU_PORT to a loopback Qwen3-8B-GGUF server")
    if gpu_port:
        native.ep["model_ref"] = "Qwen/Qwen3-8B-GGUF"

    class ModelHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, body))
            answer = json.dumps(
                {
                    "choices": [{"message": {"content": "model fixture answer"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

    upstream = nullcontext() if gpu_port else ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler)
    with upstream as worker_http:
        if worker_http:
            thread = threading.Thread(target=worker_http.serve_forever, daemon=True)
            thread.start()
        try:
            start(native)
            billing = get_billing_engine()
            billing.deposit(native.owner, 100)
            backdate_execution(native, time.time() - 120)
            payload = {"prompt": "Say hello"}
            if gpu_port:
                payload = {
                    "prompt": "Reply with only the capital of France. /no_think",
                    "temperature": 0,
                    "max_tokens": 20,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            plan = prepare(
                Principal(native.owner, native.owner),
                native.ep,
                payload=payload,
                webhook_url=None,
                max_cost_micros=cap,
                request_key=None,
            )
            with native.pool.connection() as conn:
                conn.execute(
                    """UPDATE serverless_endpoints SET spend_limit_micros=%s,
                       single_run=true, single_run_rate_micros=3600000, max_workers=1,
                       action_plan_id=%s, model_ref=%s WHERE endpoint_id=%s""",
                    (cap, plan["plan_id"], native.ep["model_ref"], endpoint_id),
                )
                conn.execute(
                    'UPDATE hosts SET payload=payload||\'{"ip":"127.0.0.1"}\'::jsonb WHERE host_id=%s',
                    (native.hid,),
                )
                conn.execute(
                    "UPDATE jobs SET payload=payload||jsonb_build_object('http_ports',jsonb_build_object('8080',%s::int)) WHERE job_id=%s",
                    (gpu_port or worker_http.server_port, native.jid),
                )
            job = native.repo.enqueue_job(endpoint_id, native.owner, payload)
            native.svc.reconcile_endpoint(endpoint_id)
            deadline = time.monotonic() + (90 if gpu_port else 5)
            while time.monotonic() < deadline:
                observed = native.repo.get_job(job["job_id"])
                if observed["status"] in ("COMPLETED", "FAILED"):
                    break
                time.sleep(0.03)
            assert observed["status"] == "COMPLETED", observed
            content = observed["output"]["choices"][0]["message"]["content"]
            if gpu_port:
                assert content.strip().casefold() == "paris"
                assert observed["output"]["usage"]["completion_tokens"] > 0
            else:
                assert content == "model fixture answer"
                assert received == [
                    (
                        "/v1/chat/completions",
                        {
                            "model": native.ep["model_ref"],
                            "messages": [{"role": "user", "content": "Say hello"}],
                        },
                    )
                ]
            assert native.repo.single_run_billing(endpoint_id)["settlement_pending"] is True
            assert native.svc.reconcile_endpoint(endpoint_id)["state"] == "run_finished"
            report(native, "stopped")
            worker = native.repo.get_worker(native.wid)
            balance = billing.get_wallet(native.owner)["balance_micros"]
            charged = charge_serverless_execution(
                billing, native.repo, worker, native.ep, final=True
            )
            assert charged["charged"]
            assert balance - billing.get_wallet(native.owner)["balance_micros"] == cap
            assert native.repo.single_run_billing(endpoint_id) == {
                "approved_max_micros": cap,
                "charged_micros": cap,
                "settlement_pending": False,
            }
        finally:
            if worker_http:
                worker_http.shutdown()
                thread.join(timeout=3)


def test_serverless_expired_lease_has_no_periodic_billing_authority(native):
    start(native)
    billing = get_billing_engine()
    billing.deposit(native.owner, 100)
    backdate_execution(native, time.time() - 120)
    with native.pool.connection() as conn:
        conn.execute(
            "UPDATE placement_leases SET expires_at=clock_timestamp()-interval '1 second' WHERE attempt_id=%s",
            (native.r.attempt_id,),
        )
    result = charge_serverless_execution(
        billing, native.repo, native.repo.get_worker(native.wid), native.ep, final=True
    )
    assert result == {"charged": False, "reason": "native_running_evidence_missing"}
    assert billing.get_wallet(native.owner)["balance_cad"] == 100


def test_serverless_price_and_gpu_count_are_frozen_at_admission(native, monkeypatch):
    start(native)
    billing = get_billing_engine()
    billing.deposit(native.owner, 100)
    allocated = time.time() - 180
    allocated = backdate_execution(native, allocated)
    monkeypatch.setattr(
        "serverless.metering.get_gpu_rate_per_hour",
        mock.Mock(side_effect=AssertionError("billing reconstructed a live price")),
    )
    with native.pool.connection() as conn:
        conn.execute(
            "UPDATE serverless_endpoints SET gpu_count=2 WHERE endpoint_id=%s",
            (native.ep["endpoint_id"],),
        )
    for seconds in (60, 120):
        result = charge_serverless_execution(
            billing,
            native.repo,
            native.repo.get_worker(native.wid),
            native.ep,
            period_end=allocated + seconds,
            final=True,
        )
        assert result["charged"] and result["amount_cad"] == pytest.approx(0.06)
    assert billing.get_wallet(native.owner)["balance_cad"] == pytest.approx(99.88)


def test_unclaimed_worker_cannot_be_billed_from_an_observed_allocation_time(native):
    native.reserve()
    billing = get_billing_engine()
    billing.deposit(native.owner, 100)
    native.repo.update_worker(native.wid, allocated_at=time.time() - 180)
    result = charge_serverless_execution(
        billing,
        native.repo,
        native.repo.get_worker(native.wid),
        native.ep,
        final=True,
    )
    assert result == {"charged": False, "reason": "native_running_evidence_missing"}
    assert billing.get_wallet(native.owner)["balance_cad"] == 100


def test_missing_worker_cannot_gain_billing_authority_from_caller_fields(native):
    billing = get_billing_engine()
    billing.deposit(native.owner, 100)
    result = charge_serverless_execution(
        billing,
        native.repo,
        {
            "worker_id": "missing",
            "scheduler_job_id": native.jid,
            "allocated_at": 1000,
            "host_id": native.hid,
        },
        native.ep,
        final=True,
    )
    assert result == {"charged": False, "reason": "native_worker_missing"}
    assert billing.get_wallet(native.owner)["balance_cad"] == 100


def test_serverless_invoice_does_not_charge_the_provider_usage_meter_again(native):
    start(native)
    billing = get_billing_engine()
    billing.deposit(native.owner, 100)
    allocated = time.time() - 120
    allocated = backdate_execution(native, allocated)
    with native.pool.connection() as conn:
        conn.execute(
            "UPDATE usage_meters SET started_at=%s WHERE job_id=%s", (allocated, native.jid)
        )
        conn.execute(
            "UPDATE job_attempts SET started_at=to_timestamp(%s) WHERE attempt_id=%s",
            (allocated, native.r.attempt_id),
        )
    report(native, "succeeded")
    with native.pool.connection() as conn:
        assert conn.execute(
            "UPDATE usage_meters SET total_cost_micros=7000000 WHERE job_id=%s RETURNING meter_id",
            (native.jid,),
        ).fetchone()
    worker = native.repo.get_worker(native.wid)
    result = charge_serverless_execution(
        billing,
        native.repo,
        worker,
        native.ep,
        final=True,
    )
    assert result["charged"]
    invoice = billing.generate_invoice(
        native.owner,
        "Test",
        allocated - 1,
        time.time() + 1,
        tax_rate=0,
        persist=False,
    )
    assert invoice.line_items and all(
        line["line_type"] == "serverless" for line in invoice.line_items
    )
    assert len(invoice.line_items) == 1
    assert invoice.line_items[0]["subtotal_cad"] == pytest.approx(result["amount_cad"])
    assert invoice.subtotal_cad == round(result["amount_cad"], 2)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, "wrong_resource"])
def test_invalid_slice_cannot_debit_or_advance_serverless_billing(native, bad):
    start(native)
    billing = get_billing_engine()
    billing.deposit(native.owner, 100)
    backdate_execution(native, time.time() - 120)
    kwargs = {"resource_type": "gpu"} if bad == "wrong_resource" else {"period_end": bad}
    with pytest.raises(ValueError, match="invalid native serverless billing"):
        charge_serverless_execution(
            billing,
            native.repo,
            native.repo.get_worker(native.wid),
            native.ep,
            final=True,
            **kwargs,
        )
    assert billing.get_wallet(native.owner)["balance_cad"] == 100
    with native.pool.connection() as conn:
        assert conn.execute(
            "SELECT count(*) FROM billing_cycles WHERE job_id=%s", (native.jid,)
        ).fetchone() == (0,)
