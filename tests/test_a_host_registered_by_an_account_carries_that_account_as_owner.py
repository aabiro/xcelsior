"""A host registered by an account carries that account as its owner.

``hosts.owner_user_id`` (migration 185) is set from the authenticated account
when a host is registered, by the web form or by a worker credential the
account created, and never re-assigned afterwards. A principal that is no
account (the master token) cannot register a new host.
"""

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient

from api import app
from tests._db_helpers import HOST_OWNER, postgres_is_reachable

pytestmark = pytest.mark.skipif(not postgres_is_reachable(), reason="needs PostgreSQL")

client = TestClient(app)


def _account() -> dict:
    email = f"owner-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    registered = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Host Owner"},
    )
    assert registered.status_code == 200, registered.text
    login = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text
    return {
        "user_id": registered.json()["user"]["user_id"],
        "headers": {"Authorization": f"Bearer {login.json()['access_token']}"},
    }


def _machine_token(account: dict) -> str:
    created = client.post(
        "/api/oauth/clients",
        headers=account["headers"],
        json={
            "client_name": "Worker Host Agent",
            "client_type": "confidential",
            "redirect_uris": [],
            "grant_types": ["client_credentials"],
            "scopes": ["hosts:read", "hosts:write"],
        },
    )
    assert created.status_code == 200, created.text
    oauth_client = created.json()["client"]
    token = client.post(
        "/oauth/token",
        data={
            "grant_type": "client_credentials",
            "client_id": oauth_client["client_id"],
            "client_secret": oauth_client["client_secret"],
            "scope": "hosts:read hosts:write",
        },
    )
    assert token.status_code == 200, token.text
    return token.json()["access_token"]


def _owner_of(host_id: str) -> str | None:
    from db import _get_pg_pool

    with _get_pg_pool().connection() as conn:
        row = conn.execute(
            "SELECT owner_user_id FROM hosts WHERE host_id = %s", (host_id,)
        ).fetchone()
    assert row is not None, f"no row for {host_id}"
    return row[0]


def _heartbeat(host_id: str) -> dict:
    return {
        "host_id": host_id,
        "ip": "192.168.1.50",
        "gpu_model": "RTX 4090",
        "total_vram_gb": 24,
        "free_vram_gb": 24,
        "country": "CA",
        "province": "ON",
    }


def test_a_host_registered_from_the_dashboard_is_owned_by_the_signed_in_account():
    account = _account()
    registered = client.post(
        "/api/hosts/register",
        json={
            "hostname": f"own-{uuid.uuid4().hex[:6]}",
            "gpu_model": "RTX 4090",
            "vram_gb": 24,
            "cost_per_hour": 0.5,
            "country": "CA",
            "province": "ON",
        },
        headers=account["headers"],
    )
    assert registered.status_code == 200, registered.text

    assert _owner_of(registered.json()["host"]["host_id"]) == account["user_id"]


def test_a_host_a_worker_credential_registers_is_owned_by_the_account_that_created_it():
    account = _account()
    host_id = f"own-worker-{uuid.uuid4().hex[:8]}"

    put = client.put(
        "/host",
        json=_heartbeat(host_id),
        headers={"Authorization": f"Bearer {_machine_token(account)}"},
    )

    assert put.status_code == 200, put.text
    assert _owner_of(host_id) == account["user_id"]


def test_another_account_cannot_take_over_a_host_by_registering_it_again():
    owner, other = _account(), _account()
    host_id = f"own-keep-{uuid.uuid4().hex[:8]}"
    first = client.put(
        "/host",
        json=_heartbeat(host_id),
        headers={"Authorization": f"Bearer {_machine_token(owner)}"},
    )
    assert first.status_code == 200, first.text

    again = client.put(
        "/host",
        json=_heartbeat(host_id),
        headers={"Authorization": f"Bearer {_machine_token(other)}"},
    )

    assert again.status_code == 403
    assert _owner_of(host_id) == owner["user_id"]


def test_the_master_token_cannot_register_a_new_host_because_it_is_no_account():
    token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
    host_id = f"own-master-{uuid.uuid4().hex[:8]}"

    put = client.put(
        "/host", json=_heartbeat(host_id), headers={"Authorization": f"Bearer {token}"}
    )

    assert put.status_code == 403
    assert "has no owner" in put.json()["error"]["message"]
    from db import _get_pg_pool

    with _get_pg_pool().connection() as conn:
        assert conn.execute("SELECT 1 FROM hosts WHERE host_id = %s", (host_id,)).fetchone() is None


def test_re_registering_keeps_the_owner_the_host_was_registered_with():
    import scheduler

    host_id = f"own-sched-{uuid.uuid4().hex[:8]}"
    scheduler.register_host(host_id, "127.0.0.1", "RTX 4090", 24, 24, owner_user_id=HOST_OWNER)
    other = _account()

    scheduler.register_host(
        host_id, "127.0.0.1", "RTX 4090", 24, 24, owner_user_id=other["user_id"]
    )

    assert _owner_of(host_id) == HOST_OWNER
