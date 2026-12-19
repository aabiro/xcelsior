"""A placement is billed only from its job's own frozen quote, never from the host."""

import uuid

import pytest

from control_plane.attempt_billing import capture_billing_snapshot, snapshot_rates
from rate_quote import UnquotedJob, frozen_rate_micros, validate_quote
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


def test_already_admitted_v1_launch_billing_and_placement_are_preserved():
    quote = {
        "policy_version": "rate-quote-v1",
        "currency": "CAD",
        "stripe_price_id": "price_test",
        "stripe_product_id": "prod_test",
        "lookup_key": "a100-80gb-sxm-on-demand",
        "gpu_model": "A100",
        "mode": "on_demand",
        "vram_gb": 80,
        "form_factor": "SXM",
        "high_frequency": True,
        "catalog_version": "rate-quote-v1:test",
        "rate_per_gpu_cad": 1.75,
        "total_per_hour_cad": 3.5,
        "num_gpus": 2,
        "unit_amount_micros": 1_750_000,
        "total_rate_micros": 3_500_000,
        "whole_machine": False,
    }
    spec = {"owner": "owner", "num_gpus": 2, "service_tier_quote": quote}
    assert frozen_rate_micros(spec) == (1_750_000, 3_500_000)
    assert validate_quote(quote) == 3_500_000
    snapshot = capture_billing_snapshot(
        spec,
        "owner",
        {
            "host_id": "host",
            "gpu_model": "A100",
        },
    )
    assert snapshot["service_tier_quote"] == quote
    assert snapshot_rates(None, snapshot, spec) == {
        "billed_gpu_count": 2,
        "max_rate_micros": 1_750_000,
        "customer_rate_micros": 1_750_000,
        "list_rate_micros": 1_750_000,
        "host_rate_micros": 1_400_000,  # 80% of the rate it was sold at
        "payout_topup_micros": 0,
        "take_rate_bp": 2000,
        "price_book_version": None,
        "take_ladder_on": False,  # the take ladder is off: the flat take, no level
        "take_level": None,
    }
    with pytest.raises(ValueError, match="Host GPU"):
        capture_billing_snapshot(spec, "owner", {"host_id": "host", "gpu_model": "H100"})


def test_v1_quote_still_requires_its_stripe_price_identity():
    quote = {
        "policy_version": "rate-quote-v1",
        "currency": "CAD",
        "stripe_price_id": "not-a-stripe-price",
        "gpu_model": "A100",
        "num_gpus": 1,
        "unit_amount_micros": 1_750_000,
        "total_rate_micros": 1_750_000,
        "whole_machine": False,
    }
    with pytest.raises(ValueError, match="Stripe Price"):
        validate_quote(quote)
