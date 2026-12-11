"""A price ceiling is the rate of one GPU, on demand and on spot.

Placement already compares a host's per-GPU price to the approved maximum.
A four-GPU job at the ceiling is allowed, just under is allowed, and just
over is refused, on both paths.
"""

import pytest

from control_plane.attempt_billing import capture_billing_snapshot


def _capture(mode: str, rate: float, ceiling: float):
    payload = {
        "owner": "owner",
        "pricing_mode": mode,
        "num_gpus": 4,
        "max_price_per_hour": ceiling,
    }
    host = {"host_id": "host", "cost_per_hour": rate, "gpu_model": "RTX 4090"}
    if mode == "spot":
        payload["spot_rate_cad"] = rate
    return capture_billing_snapshot(payload, "owner", host)


@pytest.mark.parametrize("mode", ["on_demand", "spot"])
@pytest.mark.parametrize("rate", [1.0, 0.99])
def test_a_four_gpu_job_at_or_under_the_per_gpu_ceiling_is_captured(mode, rate):
    snap = _capture(mode, rate, 1.0)
    assert snap["num_gpus"] == 4


@pytest.mark.parametrize("mode", ["on_demand", "spot"])
def test_a_four_gpu_job_just_over_the_per_gpu_ceiling_is_refused(mode):
    with pytest.raises(ValueError, match="ceiling"):
        _capture(mode, 1.01, 1.0)
