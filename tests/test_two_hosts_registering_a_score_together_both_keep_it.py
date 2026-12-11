"""Two hosts registering a score at the same time both keep their score."""

import threading
import uuid

import pytest

import scheduler

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"no pg pool: {_e}")
    _pool = None


def test_two_hosts_registering_together_both_keep_their_score(monkeypatch, tmp_path):
    path = tmp_path / "compute_scores.json"
    monkeypatch.setattr(scheduler, "COMPUTE_SCORES_FILE", str(path))
    a = f"host-score-a-{uuid.uuid4().hex[:8]}"
    b = f"host-score-b-{uuid.uuid4().hex[:8]}"
    barrier = threading.Barrier(2)
    errors = []

    def _save(host_id, score):
        try:
            barrier.wait(timeout=10)
            scheduler.register_compute_score(host_id, "RTX 4090", score)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [
        threading.Thread(target=_save, args=(a, 8.3)),
        threading.Thread(target=_save, args=(b, 4.1)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    scores = {row["host_id"]: row["score"] for row in scheduler.load_compute_scores()}
    assert scores[a] == 8.3
    assert scores[b] == 4.1
