"""A serverless worker's GPU time bills its GPU model's published rate; no host number changes it.

Xcelsior publishes one rate per GPU model, the same on any host. An endpoint is
quoted that rate when a worker is admitted, the quote is frozen into the
worker's job, and every slice is charged from it. A host's stored row may still
carry a figure from an old agent; a host may name one after placement. Neither
reaches the quote, the attempt's billing snapshot or the charge.

Real PostgreSQL, a GPU model priced only for this test (``paid_fleet``), no
Stripe calls and no real payments.
"""

from __future__ import annotations

import time
import uuid

import pytest
from psycopg.types.json import Jsonb

from billing import get_billing_engine
from control_plane.job_specs import canonical_spec_hash, validate_execution_spec
from db import _get_pg_pool
from rate_quote import UnquotedJob, usage_charge_micros
from serverless.billing_authority import capture_quote
from serverless.metering import charge_serverless_execution, gpu_rate_micros, pricing_for_endpoint
from serverless.repo import EndpointCreate, ServerlessRepo
from tests._db_helpers import db_now, insert_host_row
from tests._paid_fleet import paid_fleet  # noqa: F401  (fixture)
from tests.fixtures.native_serverless import running_serverless

#: The rate paid_fleet publishes for its GPU model, in micros per GPU-hour.
PUBLISHED = 490_000


def _execution_quote_row(*, customer_rate_micros, billed_gpu_count):
    owner_id = "serverless-owner"
    endpoint_id = "serverless-endpoint"
    worker_id = "serverless-worker"
    launch_spec = {}
    quote = {
        "version": "serverless-billing/v1",
        "owner_id": owner_id,
        "endpoint_id": endpoint_id,
        "gpu_count": 2,
        "rate_per_gpu_micros": PUBLISHED,
    }
    spec = {
        "execution_spec_version": "v1",
        "launch_spec": launch_spec,
        "launch_spec_hash": canonical_spec_hash(launch_spec),
        "owner_id": owner_id,
        "job_type": "serverless_worker",
        "serverless_worker_id": worker_id,
        "serverless_endpoint_id": endpoint_id,
        "num_gpus": 2,
        "serverless_billing_quote": quote,
    }
    spec_hash = canonical_spec_hash(spec)
    validate_execution_spec(spec, spec_hash, require_admission=True)
    return {
        "spec": spec,
        "spec_hash": spec_hash,
        "attempt_hash": spec_hash,
        "job_generation": 1,
        "generation": 1,
        "allocated_at": 100.0,
        "execution_end": 200.0,
        "customer_rate_micros": customer_rate_micros,
        "billed_gpu_count": billed_gpu_count,
    }


class _ExecutionQuoteConnection:
    def __init__(self, row):
        self.row = row

    def execute(self, _query, _params):
        return self

    def fetchone(self):
        return self.row


@pytest.mark.parametrize(
    ("customer_rate_micros", "billed_gpu_count"),
    [(None, 2), (PUBLISHED, None), (None, None)],
)
def test_serverless_execution_requires_a_complete_attempt_rate_snapshot(
    customer_rate_micros, billed_gpu_count
):
    from serverless.billing_authority import require_execution_quote

    row = _execution_quote_row(
        customer_rate_micros=customer_rate_micros,
        billed_gpu_count=billed_gpu_count,
    )
    with pytest.raises(UnquotedJob):
        require_execution_quote(
            _ExecutionQuoteConnection(row),
            {"worker_id": "serverless-worker", "gpu_count": 2},
            {"endpoint_id": "serverless-endpoint", "owner_id": "serverless-owner"},
        )


def test_serverless_execution_bills_the_attempt_snapshot_not_its_json_quote():
    from serverless.billing_authority import require_execution_quote

    row = _execution_quote_row(customer_rate_micros=450_000, billed_gpu_count=2)
    quote = require_execution_quote(
        _ExecutionQuoteConnection(row),
        {"worker_id": "serverless-worker", "gpu_count": 2},
        {"endpoint_id": "serverless-endpoint", "owner_id": "serverless-owner"},
    )
    assert quote["rate_per_gpu_micros"] == 450_000
    assert quote["gpu_count"] == 2


def test_serverless_execution_still_checks_the_workers_admitted_gpu_count():
    from serverless.billing_authority import require_execution_quote

    row = _execution_quote_row(customer_rate_micros=450_000, billed_gpu_count=2)
    with pytest.raises(ValueError, match="exact admitted customer quote"):
        require_execution_quote(
            _ExecutionQuoteConnection(row),
            {"worker_id": "serverless-worker", "gpu_count": 1},
            {"endpoint_id": "serverless-endpoint", "owner_id": "serverless-owner"},
        )


@pytest.fixture
def endpoint(paid_fleet, monkeypatch):
    monkeypatch.setenv("XCELSIOR_SERVERLESS_BLENDED_BILLING", "0")
    repo = ServerlessRepo()
    ep = repo.create_endpoint(
        EndpointCreate(
            owner_id=paid_fleet["owner"],
            name=f"published-rate-{uuid.uuid4().hex[:8]}",
            mode="custom",
            image_ref="test/image:1",
            gpu_tier=paid_fleet["model"],
            gpu_count=1,
            min_workers=0,
        )
    )
    # A second host of the same model whose stored row names a far lower
    # figure, the way an old agent's registration left one.
    cheap = f"cheap-asker-{uuid.uuid4().hex[:8]}"
    with _get_pg_pool().connection() as conn:
        insert_host_row(
            conn,
            cheap,
            status="active",
            registered_at=time.time(),
            payload=Jsonb(
                {"gpu_model": paid_fleet["model"], "admitted": True, "cost_per_hour": 0.01}
            ),
            admission_state="admitted",
            administrative_state="admitted",
            availability_state="ready",
            last_observed_at=db_now(),
        )
    yield repo, ep
    with _get_pg_pool().connection() as conn:
        conn.execute("DELETE FROM hosts WHERE host_id=%s", (cheap,))
        conn.execute("DELETE FROM serverless_endpoints WHERE endpoint_id=%s", (ep["endpoint_id"],))


def test_an_endpoint_is_quoted_its_gpu_models_published_rate(endpoint, paid_fleet):
    _, ep = endpoint
    assert gpu_rate_micros(paid_fleet["model"]) == PUBLISHED
    quote = capture_quote(ep)
    assert quote["rate_per_gpu_micros"] == PUBLISHED
    assert type(quote["rate_per_gpu_micros"]) is int
    assert pricing_for_endpoint(ep)["rate_per_hour_cad"] == 0.49


def test_an_unpriced_gpu_model_admits_no_worker():
    assert gpu_rate_micros(f"Unpriced GPU {uuid.uuid4().hex[:8]}") == 0
    with pytest.raises(ValueError, match="qualified positive customer price"):
        capture_quote(
            {"owner_id": "o", "endpoint_id": "e", "gpu_tier": "Unpriced GPU", "gpu_count": 1}
        )


def test_a_running_worker_is_charged_the_published_rate_whatever_its_host_names(
    endpoint, paid_fleet
):
    repo, ep = endpoint
    billing = get_billing_engine()
    with running_serverless(repo, ep["endpoint_id"], age_sec=130) as worker:
        with _get_pg_pool().connection() as conn:
            # After placement the host names a price of its own.
            conn.execute(
                "UPDATE hosts SET payload = payload || %s WHERE host_id=%s",
                (Jsonb({"cost_per_hour": 999}), worker["host_id"]),
            )
            snapshot, quote = conn.execute(
                "SELECT a.placement_explanation->'billing_snapshot', "
                "j.spec->'serverless_billing_quote' FROM job_attempts a "
                "JOIN jobs j ON j.job_id=a.job_id WHERE a.job_id=%s",
                (worker["scheduler_job_id"],),
            ).fetchone()
        # The placement copies no price: the worker is billed its admitted quote.
        assert "cost_per_hour" not in snapshot["host"]
        assert quote["rate_per_gpu_micros"] == 490_000

        before = billing.get_wallet(paid_fleet["owner"])["balance_micros"]
        result = charge_serverless_execution(billing, repo, worker, ep, final=True)
        charged = before - billing.get_wallet(paid_fleet["owner"])["balance_micros"]

        assert result["charged"] is True, result
        seconds = result["gpu_seconds"]
        assert seconds >= 130
        assert charged == usage_charge_micros(PUBLISHED, seconds)
