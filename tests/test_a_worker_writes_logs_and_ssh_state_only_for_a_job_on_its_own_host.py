"""A worker writes logs and SSH state only for a job on its own host."""

import json
import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient

from api import app
from control_plane import agent_tokens
from db import UserStore, _get_pg_pool
from tests._db_helpers import insert_host_row, worker_headers

client = TestClient(app, raise_server_exceptions=False)

PUBLIC_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIJobHostBindingTestKeyOnly tenant-key"


def _register(label: str) -> dict:
    email = f"jobhost-{label}-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": f"Job Host {label}"},
    )
    assert reg.status_code == 200, reg.text[:300]
    login = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text[:300]
    user = reg.json()["user"]
    return {
        "email": email,
        "user_id": user["user_id"],
        "headers": {"Authorization": f"Bearer {login.json()['access_token']}"},
    }


def _shared_bearer() -> dict:
    token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def world(monkeypatch):
    monkeypatch.setenv("XCELSIOR_AGENT_HOST_TOKENS", "allow")
    owner = _register("owner")
    other = _register("other")
    customer = _register("customer")
    marker = uuid.uuid4().hex[:8]
    host_a = f"jobhost-{marker}-a"
    host_b = f"jobhost-{marker}-b"
    job_id = f"j-host-{uuid.uuid4().hex[:12]}"
    UserStore.add_ssh_key(
        {
            "id": f"ssh-{uuid.uuid4().hex[:12]}",
            "user_id": owner["user_id"],
            "name": "tenant",
            "public_key": PUBLIC_KEY,
            "fingerprint": f"SHA256:{uuid.uuid4().hex}",
        }
    )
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
            (job_id, json.dumps({"name": job_id}), owner["user_id"], host_a),
        )
        conn.commit()
        issued_a = agent_tokens.issue_token(conn, host_a)
        issued_b = agent_tokens.issue_token(conn, host_b)
        conn.commit()
    try:
        yield {
            "job_id": job_id,
            "host_a": host_a,
            "host_b": host_b,
            "owner": owner,
            "other": other,
            "customer": customer,
            "token_a": {"Authorization": f"Bearer {issued_a.secret}"},
            "token_b": {"Authorization": f"Bearer {issued_b.secret}"},
            "oauth_a": worker_headers(owner["user_id"]),
            "oauth_b": worker_headers(other["user_id"]),
        }
    finally:
        with pool.connection() as conn:
            conn.execute("DELETE FROM job_logs WHERE job_id = %s", (job_id,))
            conn.execute("DELETE FROM jobs WHERE job_id = %s", (job_id,))
            conn.execute(
                "DELETE FROM host_agent_tokens WHERE host_id = ANY(%s)",
                ([host_a, host_b],),
            )
            conn.execute("DELETE FROM hosts WHERE host_id = ANY(%s)", ([host_a, host_b],))
            conn.execute("DELETE FROM user_ssh_keys WHERE public_key = %s", (PUBLIC_KEY,))
            conn.commit()


def _log_rows(job_id: str) -> int:
    pool = _get_pg_pool()
    with pool.connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM job_logs WHERE job_id = %s AND line = %s",
            (job_id, "from-the-wrong-host"),
        ).fetchone()
    return int(row[0] if not isinstance(row, dict) else row["n"])


def _ssh_summary(job_id: str) -> str | None:
    pool = _get_pg_pool()
    with pool.connection() as conn:
        row = conn.execute(
            "SELECT payload->'ssh_status'->>'summary' FROM jobs WHERE job_id = %s",
            (job_id,),
        ).fetchone()
    if row is None:
        return None
    return row[0] if not isinstance(row, dict) else row["summary"]


def _post_logs(job_id: str, headers: dict, message: str):
    return client.post(
        f"/agent/logs/{job_id}",
        json={"lines": [{"message": message, "level": "info"}]},
        headers=headers,
    )


def _ssh_status(job_id: str, headers: dict, summary: str):
    return client.post(
        f"/agent/ssh-status/{job_id}",
        json={
            "ok": True,
            "sshd_present": True,
            "sshd_started": True,
            "key_count": 1,
            "summary": summary,
        },
        headers=headers,
    )


def test_another_host_cannot_write_logs_keys_or_ssh_status(world):
    job_id = world["job_id"]
    for headers in (world["token_b"], world["oauth_b"]):
        logs = _post_logs(job_id, headers, "from-the-wrong-host")
        assert logs.status_code == 403, logs.text[:300]
        keys = client.get(f"/agent/ssh-keys/{job_id}", headers=headers)
        assert keys.status_code == 403, keys.text[:300]
        assert PUBLIC_KEY not in keys.text
        status = _ssh_status(job_id, headers, "written-by-the-wrong-host")
        assert status.status_code == 403, status.text[:300]
    assert _log_rows(job_id) == 0
    assert _ssh_summary(job_id) in (None, "")


def test_a_signed_in_customer_cannot_write_logs_keys_or_ssh_status(world):
    job_id = world["job_id"]
    headers = world["customer"]["headers"]
    logs = _post_logs(job_id, headers, "from-the-wrong-host")
    assert logs.status_code == 403, logs.text[:300]
    keys = client.get(f"/agent/ssh-keys/{job_id}", headers=headers)
    assert keys.status_code == 403, keys.text[:300]
    assert PUBLIC_KEY not in keys.text
    status = _ssh_status(job_id, headers, "written-by-a-customer")
    assert status.status_code == 403, status.text[:300]
    assert _log_rows(job_id) == 0
    assert _ssh_summary(job_id) in (None, "")


def test_the_host_running_the_job_can_report_with_each_worker_credential(world):
    job_id = world["job_id"]
    modes = (
        ("host-token", world["token_a"]),
        ("oauth", world["oauth_a"]),
        ("shared-bearer", _shared_bearer()),
    )
    for name, headers in modes:
        logs = _post_logs(job_id, headers, f"hello-from-{name}")
        assert logs.status_code == 200, (name, logs.text[:300])
        assert logs.json()["accepted"] == 1
        keys = client.get(f"/agent/ssh-keys/{job_id}", headers=headers)
        assert keys.status_code == 200, (name, keys.text[:300])
        assert PUBLIC_KEY in keys.json()["keys"]
        status = _ssh_status(job_id, headers, f"ready-{name}")
        assert status.status_code == 200, (name, status.text[:300])
        assert _ssh_summary(job_id) == f"ready-{name}"
