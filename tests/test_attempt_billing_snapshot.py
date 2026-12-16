"""A placement is billed only from its job's own frozen quote, never from the host."""

import uuid

import pytest

from control_plane.attempt_billing import capture_billing_snapshot
from rate_quote import UnquotedJob
from tests._db_helpers import quote_test_launch


def _launch(rate_cad=1.0, num_gpus=1, **spec):
    model = f"Snapshot GPU {uuid.uuid4().hex[:10]}"
    quote = quote_test_launch(model, rate_cad=rate_cad, num_gpus=num_gpus)
    return {"owner": "owner", "num_gpus": num_gpus, "service_tier_quote": quote, **spec}, {
        "host_id": "host",
        "gpu_model": model,
    }


@pytest.mark.parametrize("host_price", [None, 0, 1, 99])
def test_a_billable_placement_without_a_quote_is_refused_whatever_the_host_names(host_price):
    with pytest.raises(UnquotedJob):
        capture_billing_snapshot(
            {"owner": "owner"}, "owner", {"host_id": "host", "cost_per_hour": host_price}
        )


@pytest.mark.needs_db
def test_a_snapshot_keeps_the_launch_quote_and_copies_no_host_price():
    spec, host = _launch(num_gpus=2)
    snapshot = capture_billing_snapshot(spec, "owner", {**host, "cost_per_hour": 99})
    assert snapshot["service_tier_quote"] == spec["service_tier_quote"]
    assert snapshot["num_gpus"] == 2
    assert "cost_per_hour" not in snapshot["host"]


def test_a_serverless_worker_is_captured_from_its_admitted_quote():
    quote = {"rate_per_gpu_micros": 700_000, "gpu_count": 1}
    snapshot = capture_billing_snapshot(
        {"owner": "owner", "serverless_billing_quote": quote}, "owner", {"host_id": "host"}
    )
    assert snapshot["host"] == {"host_id": "host"}


@pytest.mark.parametrize("rate", [0, -1, True, "1"])
def test_a_serverless_quote_without_a_positive_integer_rate_is_refused(rate):
    with pytest.raises(ValueError):
        capture_billing_snapshot(
            {"owner": "owner", "serverless_billing_quote": {"rate_per_gpu_micros": rate}},
            "owner",
            {"host_id": "host"},
        )


@pytest.mark.needs_db
def test_snapshot_rejects_owner_mismatch_and_price_above_approval():
    spec, host = _launch(rate_cad=1.0)
    with pytest.raises(ValueError, match="owner"):
        capture_billing_snapshot({**spec, "owner": "wrong"}, "owner", host)
    with pytest.raises(ValueError, match="ceiling"):
        capture_billing_snapshot({**spec, "max_price_per_hour": 0.5}, "owner", host)


def test_unowned_historical_proof_does_not_manufacture_a_payer():
    assert capture_billing_snapshot({}, None, {"cost_per_hour": 1}) is None
