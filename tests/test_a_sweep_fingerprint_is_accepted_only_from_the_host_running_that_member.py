"""A sweep fingerprint is accepted only from the host running that member."""

import json
import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient

from api import app
from control_plane import agent_tokens
from db import _get_pg_pool
from tests._db_helpers import insert_host_row

client = TestClient(app, raise_server_exceptions=False)

FINGERPRINT = {
    "hash": "a" * 64,
    "manifest": {"python": "3.12.16", "cuda": "12.8"},
}


def _register(label: str) -> dict:
    email = f"sweepfp-{label}-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": f"Sweep {label}"},
    )
    assert reg.status_code == 200, reg.text[:300]
    login = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text[:300]
    user = reg.json()["user"]
    return {
        "user_id": user["user_id"],
        "headers": {"Authorization": f"Bearer {login.json()['access_token']}"},
    }


def _stored_hash(sweep_id: str) -> str | None:
    with _get_pg_pool().connection() as conn:
        row = conn.execute(
            "SELECT fingerprint_hash FROM image_sweep_members WHERE sweep_id = %s AND member_index = 0",
            (sweep_id,),
        ).fetchone()
    return None if row is None else row[0]


@pytest.fixture
def sweep(monkeypatch):
    monkeypatch.setenv("XCELSIOR_AGENT_HOST_TOKENS", "allow")
    owner = _register("owner")
    other = _register("other")
    customer = _register("customer")
    marker = uuid.uuid4().hex[:8]
    host_a = f"sweepfp-{marker}-a"
    host_b = f"sweepfp-{marker}-b"
    job_id = f"j-sweep-{uuid.uuid4().hex[:12]}"
    sweep_id = f"swp-{uuid.uuid4().hex[:12]}"
    digest = "reg.example/tenant/img@sha256:" + "c" * 64
    pool = _get_pg_pool()
    with pool.connection() as conn:
        for host_id, user_id in ((host_a, owner["user_id"]), (host_b, other["user_id"])):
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
            (job_id, json.dumps({"name": "sweep-member"}), owner["user_id"], host_a),
        )
        conn.execute(
            """INSERT INTO image_sweeps
                   (sweep_id, tenant_id, owner_id, image_id, image_digest, requested_count, state)
               VALUES (%s, %s, %s, 'img-sweep-fp', %s, 1, 'running')""",
            (sweep_id, owner["user_id"], owner["user_id"], digest),
        )
        conn.execute(
            """INSERT INTO image_sweep_members
                   (sweep_id, member_index, tenant_id, job_id, host_id, state)
               VALUES (%s, 0, %s, %s, %s, 'launched')""",
            (sweep_id, owner["user_id"], job_id, host_a),
        )
        token_a = agent_tokens.issue_token(conn, host_a)
        token_b = agent_tokens.issue_token(conn, host_b)
        conn.commit()
    path = f"/api/v1/image-sweeps/{sweep_id}/members/0/fingerprint"
    yield {
        "path": path,
        "sweep_id": sweep_id,
        "token_a": {"Authorization": f"Bearer {token_a.secret}"},
        "token_b": {"Authorization": f"Bearer {token_b.secret}"},
        "customer": customer["headers"],
    }
    with pool.connection() as conn:
        conn.execute("DELETE FROM image_sweeps WHERE sweep_id = %s", (sweep_id,))
        conn.execute("DELETE FROM jobs WHERE job_id = %s", (job_id,))
        conn.execute("DELETE FROM hosts WHERE host_id = ANY(%s)", ([host_a, host_b],))
        conn.commit()


def test_another_host_cannot_store_a_sweep_fingerprint(sweep):
    response = client.post(sweep["path"], json=FINGERPRINT, headers=sweep["token_b"])
    assert response.status_code == 403, response.text[:400]
    assert _stored_hash(sweep["sweep_id"]) is None


def test_a_signed_in_customer_cannot_store_a_sweep_fingerprint(sweep):
    response = client.post(sweep["path"], json=FINGERPRINT, headers=sweep["customer"])
    assert response.status_code == 403, response.text[:400]
    assert _stored_hash(sweep["sweep_id"]) is None


def test_the_host_running_the_member_can_store_its_fingerprint(sweep):
    response = client.post(sweep["path"], json=FINGERPRINT, headers=sweep["token_a"])
    assert response.status_code == 200, response.text[:400]
    assert _stored_hash(sweep["sweep_id"]) == FINGERPRINT["hash"]
