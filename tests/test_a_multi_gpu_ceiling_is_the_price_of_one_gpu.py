"""A price ceiling is the rate of one GPU.

Placement compares the per-GPU rate of a launch's quote to the approved
maximum. A four-GPU job at the ceiling is allowed, just under is allowed, and
just over is refused.
"""

import uuid

import pytest

from control_plane.attempt_billing import capture_billing_snapshot
from tests._db_helpers import quote_test_launch

pytestmark = pytest.mark.needs_db


def _capture(rate: float, ceiling: float):
    model = f"Ceiling GPU {uuid.uuid4().hex[:10]}"
    payload = {
        "owner": "owner",
        "pricing_mode": "on_demand",
        "num_gpus": 4,
        "max_price_per_hour": ceiling,
        "service_tier_quote": quote_test_launch(model, rate_cad=rate, num_gpus=4),
    }
    host = {"host_id": "host", "gpu_model": model}
    return capture_billing_snapshot(payload, "owner", host)


@pytest.mark.parametrize("rate", [1.0, 0.99])
def test_a_four_gpu_job_at_or_under_the_per_gpu_ceiling_is_captured(rate):
    snap = _capture(rate, 1.0)
    assert snap["num_gpus"] == 4


def test_a_four_gpu_job_just_over_the_per_gpu_ceiling_is_refused():
    with pytest.raises(ValueError, match="ceiling"):
        _capture(1.01, 1.0)
