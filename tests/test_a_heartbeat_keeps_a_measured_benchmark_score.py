"""A heartbeat keeps a measured benchmark score."""

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")

from fastapi.testclient import TestClient

from api import app
from db import _get_pg_pool
from scheduler import load_compute_scores, register_compute_score
from tests._db_helpers import HOST_OWNER, insert_host_row, worker_headers

client = TestClient(app, raise_server_exceptions=False)


def _stored(host_id: str) -> float | None:
    for row in load_compute_scores():
        if row.get("host_id") == host_id:
            return float(row["score"])
    return None


def test_a_heartbeat_does_not_replace_a_measured_score_with_the_table_estimate():
    host_id = f"hb-{uuid.uuid4().hex[:8]}"
    pool = _get_pg_pool()
    with pool.connection() as conn:
        insert_host_row(
            conn,
            host_id,
            owner_user_id=HOST_OWNER,
            status="active",
            payload={"host_id": host_id, "admitted": True, "gpu_model": "RTX 4090"},
            admission_state="admitted",
            administrative_state="admitted",
            availability_state="ready",
        )
        conn.commit()
    register_compute_score(host_id, "RTX 4090", 12.0, {"benchmark": "matmul"})
    try:
        heartbeat = client.put(
            "/host",
            json={
                "host_id": host_id,
                "ip": "203.0.113.10",
                "gpu_model": "RTX 4090",
                "total_vram_gb": 24,
                "free_vram_gb": 24,
            },
            headers=worker_headers(HOST_OWNER),
        )
        assert heartbeat.status_code == 200, heartbeat.text[:400]
        assert _stored(host_id) == 12.0
    finally:
        with pool.connection() as conn:
            conn.execute("DELETE FROM hosts WHERE host_id = %s", (host_id,))
            conn.commit()
