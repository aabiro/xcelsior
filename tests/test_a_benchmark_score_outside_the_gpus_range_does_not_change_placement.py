"""A benchmark score outside the GPU's range does not change placement."""

import os

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")

from fastapi.testclient import TestClient

from api import app
from scheduler import load_compute_scores

client = TestClient(app, raise_server_exceptions=False)

HOST = "bench-bound-host"
MODEL = "RTX 4090"


def _stored() -> float | None:
    for row in load_compute_scores():
        if row.get("host_id") == HOST:
            return float(row["score"])
    return None


def test_an_absurd_or_negative_score_is_refused_and_a_normal_score_is_kept():
    before = _stored()
    huge = client.post(
        "/agent/benchmark",
        json={"host_id": HOST, "gpu_model": MODEL, "score": 1e9, "tflops": 1e9},
    )
    assert huge.status_code == 422, huge.text[:300]
    assert _stored() == before
    negative = client.post(
        "/agent/benchmark",
        json={"host_id": HOST, "gpu_model": MODEL, "score": -1, "tflops": 0},
    )
    assert negative.status_code == 422, negative.text[:300]
    assert _stored() == before
    normal = client.post(
        "/agent/benchmark",
        json={"host_id": HOST, "gpu_model": MODEL, "score": 8.5, "tflops": 82.6},
    )
    assert normal.status_code == 200, normal.text[:300]
    assert _stored() == 8.5
