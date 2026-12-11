"""A host with active work cannot be deleted."""

import json
import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")

from fastapi.testclient import TestClient

from api import app
from db import _get_pg_pool
from tests._db_helpers import insert_host_row

client = TestClient(app, raise_server_exceptions=False)


def test_delete_is_refused_while_a_job_is_running_and_allowed_after_it_ends():
    email = f"hostdel-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Host Delete"},
    )
    assert reg.status_code == 200, reg.text[:300]
    user_id = reg.json()["user"]["user_id"]
    login = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text[:300]
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    host_id = f"del-{uuid.uuid4().hex[:8]}"
    job_id = f"j-del-{uuid.uuid4().hex[:12]}"
    pool = _get_pg_pool()
    with pool.connection() as conn:
        insert_host_row(
            conn,
            host_id,
            owner_user_id=user_id,
            status="active",
            payload={"host_id": host_id, "admitted": True, "gpu_count": 1},
            admission_state="admitted",
            administrative_state="admitted",
            availability_state="ready",
        )
        conn.execute(
            """INSERT INTO jobs
                   (job_id, status, priority, submitted_at, payload, owner_id, host_id,
                    phase, desired_state, effective_priority)
               VALUES (%s, 'running', 0, extract(epoch from now()), %s, %s, %s,
                       'running', 'running', 0)""",
            (job_id, json.dumps({"name": "still-running"}), user_id, host_id),
        )
        conn.commit()
    try:
        refused = client.delete(f"/api/hosts/{host_id}", headers=headers)
        assert refused.status_code == 409, refused.text[:400]
        assert job_id in refused.text
        with pool.connection() as conn:
            still = conn.execute("SELECT 1 FROM hosts WHERE host_id = %s", (host_id,)).fetchone()
        assert still is not None
        with pool.connection() as conn:
            conn.execute(
                "UPDATE jobs SET status = 'stopped', phase = 'stopped', desired_state = 'stopped' WHERE job_id = %s",
                (job_id,),
            )
            conn.commit()
        removed = client.delete(f"/api/hosts/{host_id}", headers=headers)
        assert removed.status_code == 200, removed.text[:400]
        with pool.connection() as conn:
            gone = conn.execute("SELECT 1 FROM hosts WHERE host_id = %s", (host_id,)).fetchone()
        assert gone is None
    finally:
        with pool.connection() as conn:
            conn.execute("DELETE FROM jobs WHERE job_id = %s", (job_id,))
            conn.execute("DELETE FROM hosts WHERE host_id = %s", (host_id,))
            conn.commit()
