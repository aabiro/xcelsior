"""A marketplace write names only a host the caller owns."""

import json
import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient

from api import app
from db import _get_pg_pool
from tests._db_helpers import insert_host_row

client = TestClient(app, raise_server_exceptions=False)


def _register(label: str) -> dict:
    email = f"mktoffer-{label}-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": f"Market {label}"},
    )
    assert reg.status_code == 200, reg.text[:300]
    body = reg.json()
    login = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text[:300]
    user_id = body["user"]["user_id"]
    from db import UserStore

    stored = UserStore.get_user_by_id(user_id) or {}
    return {
        "user_id": user_id,
        "customer_id": str(stored.get("customer_id") or user_id),
        "headers": {"Authorization": f"Bearer {login.json()['access_token']}"},
    }


@pytest.fixture
def hosts():
    owner = _register("owner")
    other = _register("other")
    marker = uuid.uuid4().hex[:8]
    host_id = f"mkt-{marker}"
    job_id = f"j-mkt-{uuid.uuid4().hex[:12]}"
    pool = _get_pg_pool()
    with pool.connection() as conn:
        insert_host_row(
            conn,
            host_id,
            owner_user_id=owner["user_id"],
            status="active",
            payload={"host_id": host_id, "admitted": True, "gpu_count": 1, "gpu_model": "RTX 4090"},
            admission_state="admitted",
            administrative_state="admitted",
            availability_state="ready",
        )
        conn.execute(
            """INSERT INTO jobs
                   (job_id, status, priority, submitted_at, payload, owner_id,
                    phase, desired_state, effective_priority)
               VALUES (%s, 'running', 0, extract(epoch from now()), %s, %s,
                       'running', 'running', 0)""",
            (job_id, json.dumps({"name": "market-job"}), owner["customer_id"]),
        )
        conn.commit()
    listing = {
        "host_id": host_id,
        "gpu_model": "RTX 4090",
        "vram_gb": 24,
        "price_per_hour": 0.4,
        "owner": other["user_id"],
    }
    offer = {
        "host_id": host_id,
        "gpu_model": "RTX 4090",
        "gpu_count_total": 1,
        "vram_gb": 24,
        "ask_cents_per_hour": 40,
    }
    yield {
        "owner": owner,
        "other": other,
        "host_id": host_id,
        "job_id": job_id,
        "listing": listing,
        "offer": offer,
    }
    with pool.connection() as conn:
        conn.execute("DELETE FROM gpu_allocations WHERE job_id = %s", (job_id,))
        conn.execute("DELETE FROM gpu_offers WHERE host_id = %s", (host_id,))
        conn.execute("DELETE FROM jobs WHERE job_id = %s", (job_id,))
        conn.execute("DELETE FROM hosts WHERE host_id = %s", (host_id,))
        conn.commit()


def test_another_user_cannot_list_unlist_or_offer_someone_elses_host(hosts):
    other = hosts["other"]["headers"]
    listed = client.post("/marketplace/list", json=hosts["listing"], headers=other)
    assert listed.status_code == 403, listed.text[:300]
    offered = client.post("/api/v2/marketplace/offers", json=hosts["offer"], headers=other)
    assert offered.status_code == 403, offered.text[:300]
    owner = hosts["owner"]["headers"]
    created = client.post("/api/v2/marketplace/offers", json=hosts["offer"], headers=owner)
    assert created.status_code == 200, created.text[:400]
    removed = client.delete(f"/marketplace/{hosts['host_id']}", headers=other)
    assert removed.status_code == 403, removed.text[:300]
    listed_by_owner = client.post("/marketplace/list", json=hosts["listing"], headers=owner)
    assert listed_by_owner.status_code == 200, listed_by_owner.text[:400]
    assert listed_by_owner.json()["listing"]["owner"] == hosts["owner"]["user_id"]
    still = client.get("/marketplace")
    assert any(row.get("host_id") == hosts["host_id"] for row in still.json()["listings"])
    client.delete(f"/marketplace/{hosts['host_id']}", headers=owner)


def test_allocating_gpus_needs_a_real_job_the_caller_owns(hosts):
    owner = hosts["owner"]["headers"]
    created = client.post("/api/v2/marketplace/offers", json=hosts["offer"], headers=owner)
    assert created.status_code == 200, created.text[:400]
    offer_id = created.json()["offer"]["offer_id"]
    foreign = client.post(
        "/api/v2/marketplace/allocate",
        json={"offer_id": offer_id, "job_id": hosts["job_id"], "gpu_count": 1},
        headers=hosts["other"]["headers"],
    )
    assert foreign.status_code == 403, foreign.text[:300]
    missing = client.post(
        "/api/v2/marketplace/allocate",
        json={"offer_id": offer_id, "job_id": "job-does-not-exist", "gpu_count": 1},
        headers=owner,
    )
    assert missing.status_code == 404, missing.text[:300]
    allocated = client.post(
        "/api/v2/marketplace/allocate",
        json={"offer_id": offer_id, "job_id": hosts["job_id"], "gpu_count": 1},
        headers=owner,
    )
    assert allocated.status_code == 200, allocated.text[:400]
    allocation_id = allocated.json()["allocation"]["allocation_id"]
    released = client.post(f"/api/v2/marketplace/release/{allocation_id}", headers=owner)
    assert released.status_code == 200, released.text[:300]
