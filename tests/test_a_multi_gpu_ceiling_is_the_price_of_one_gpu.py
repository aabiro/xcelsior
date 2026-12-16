"""A price ceiling is the rate of one GPU.

Placement already compares a host's per-GPU price to the approved maximum.
A four-GPU job at the ceiling is allowed, just under is allowed, and just
over is refused.
"""

import pytest

from control_plane.attempt_billing import capture_billing_snapshot


def _capture(rate: float, ceiling: float):
    payload = {
        "owner": "owner",
        "pricing_mode": "on_demand",
        "num_gpus": 4,
        "max_price_per_hour": ceiling,
    }
    host = {"host_id": "host", "cost_per_hour": rate, "gpu_model": "RTX 4090"}
    return capture_billing_snapshot(payload, "owner", host)


@pytest.mark.parametrize("rate", [1.0, 0.99])
def test_a_four_gpu_job_at_or_under_the_per_gpu_ceiling_is_captured(rate):
    snap = _capture(rate, 1.0)
    assert snap["num_gpus"] == 4


def test_a_four_gpu_job_just_over_the_per_gpu_ceiling_is_refused():
    with pytest.raises(ValueError, match="ceiling"):
        _capture(1.01, 1.0)
