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


def test_a_real_benchmark_above_the_table_figure_is_kept():
    # The RTX 3060 tower measures an FP16 matmul of about 26 TFLOPS against a
    # table figure of 12.7, so its honest score is 2.61 XCU.
    host = "bench-bound-3060"
    response = client.post(
        "/agent/benchmark",
        json={
            "host_id": host,
            "gpu_model": "NVIDIA GeForce RTX 3060",
            "score": 2.61,
            "tflops": 26.1,
        },
    )
    assert response.status_code == 200, response.text[:300]
    stored = [r for r in load_compute_scores() if r.get("host_id") == host]
    assert stored and float(stored[0]["score"]) == 2.61


def test_a_card_the_table_does_not_list_is_held_only_to_the_hard_maximum():
    from routes.agent import _BENCHMARK_SCORE_HARD_MAX, _benchmark_score_ceiling

    assert _benchmark_score_ceiling("NVIDIA GeForce RTX 5090") == _BENCHMARK_SCORE_HARD_MAX
    response = client.post(
        "/agent/benchmark",
        json={
            "host_id": "bench-bound-5090",
            "gpu_model": "NVIDIA GeForce RTX 5090",
            "score": 20.9,
            "tflops": 209.0,
        },
    )
    assert response.status_code == 200, response.text[:300]


def test_a_table_name_matches_only_as_whole_words_and_the_longest_wins():
    from scheduler import reference_tflops

    assert reference_tflops("NVIDIA GeForce RTX 3060 Ti") == 16.2
    assert reference_tflops("NVIDIA GeForce RTX 3060") == 12.7
    assert reference_tflops("NVIDIA L40S") is None
    assert reference_tflops("NVIDIA L4") == 30.3
    assert reference_tflops("Tesla T4") == 8.1
    assert reference_tflops("NVIDIA A100-SXM4-80GB") == 312.0
