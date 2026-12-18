"""A priced interactive launch filters and reserves the same GPU variant."""

import pytest

from control_plane.scheduler.filters import FilterContext, device_fits, gpu_count
from control_plane.scheduler.reservation import _device_matches_quote


@pytest.mark.parametrize(
    ("model", "vram_mb", "matches"),
    [
        ("A100", 40 * 1024, False),
        ("A100", 80 * 1024, True),
        ("A100", 78 * 1024, True),
        ("A100", 96 * 1024, False),
        ("H100", 80 * 1024, False),
        ("A100", 0, False),
    ],
)
def test_scoring_and_locked_reservation_agree_on_the_priced_variant(model, vram_mb, matches):
    quote = {"gpu_model": "A100", "vram_gb": 80, "gpu_type_id": 123}
    job = {"gpu_model": "A100", "vram_needed_gb": 0, "service_tier_quote": quote}
    device = {"model": model, "total_vram_mb": vram_mb, "allocatable_vram_mb": vram_mb}
    row = ("device", "GPU-id", "exclusive", "healthy", vram_mb, model, vram_mb)
    assert device_fits(job, device) is matches
    assert _device_matches_quote(row, quote) is matches


def test_only_free_gpus_of_the_priced_variant_count_for_multi_gpu_placement():
    quote = {"gpu_model": "A100", "vram_gb": 80, "gpu_type_id": 123}
    job = {
        "gpu_model": "A100",
        "num_gpus": 2,
        "vram_needed_gb": 0,
        "service_tier_quote": quote,
    }

    def device(vram_gb, free):
        return {
            "model": "A100",
            "total_vram_mb": vram_gb * 1024,
            "allocatable_vram_mb": vram_gb * 1024,
            "free": free,
        }

    host = {"gpu_devices": [device(40, True), device(80, True), device(80, False)]}
    reason = gpu_count(job, host, FilterContext())
    assert reason is not None
    assert reason.code == "insufficient_gpus"
    assert reason.details["free"] == 1
    host["gpu_devices"][2]["free"] = True
    assert gpu_count(job, host, FilterContext()) is None


def test_unpriced_jobs_keep_their_existing_minimum_vram_rule():
    job = {"gpu_model": "A100", "vram_needed_gb": 40}
    device = {"model": "A100", "allocatable_vram_mb": 80 * 1024}
    assert device_fits(job, device)
