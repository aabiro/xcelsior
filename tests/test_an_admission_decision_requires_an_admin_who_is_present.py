"""An admission decision requires an admin who is present."""

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")

from fastapi.testclient import TestClient

from api import app
from db import UserStore, _get_pg_pool
from tests._db_helpers import insert_host_row, worker_headers

client = TestClient(app, raise_server_exceptions=False)


def _person(label: str, *, admin: bool) -> dict:
    email = f"admit-{label}-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": label},
    )
    assert reg.status_code == 200, reg.text[:300]
    if admin:
        UserStore.update_user(email, {"is_admin": True})
    login = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text[:300]
    return {
        "user_id": reg.json()["user"]["user_id"],
        "headers": {"Authorization": f"Bearer {login.json()['access_token']}"},
    }


def test_the_queue_and_a_decision_are_refused_to_anyone_but_a_signed_in_admin():
    owner = _person("owner", admin=False)
    stranger = _person("stranger", admin=False)
    admin = _person("admin", admin=True)
    host_id = f"adm-{uuid.uuid4().hex[:8]}"
    pool = _get_pg_pool()
    with pool.connection() as conn:
        insert_host_row(
            conn,
            host_id,
            owner_user_id=owner["user_id"],
            status="pending",
            payload={"host_id": host_id, "admitted": False},
            admission_state="pending",
            administrative_state="pending",
            availability_state="not_ready",
        )
        conn.commit()
    decision = {
        "action": "reject",
        "reason": "not ready",
        "idempotency_key": uuid.uuid4().hex,
    }
    try:
        assert (
            client.get("/api/admin/admission-queue", headers=stranger["headers"]).status_code == 403
        )
        assert (
            client.get(
                "/api/admin/admission-queue", headers=worker_headers(owner["user_id"])
            ).status_code
            == 403
        )
        queued = client.get("/api/admin/admission-queue", headers=admin["headers"])
        assert queued.status_code == 200, queued.text[:300]

        for headers in (stranger["headers"], worker_headers(owner["user_id"])):
            decided = client.post(
                f"/api/admin/hosts/{host_id}/admission-decisions",
                json=decision,
                headers=headers,
            )
            assert decided.status_code == 403, decided.text[:300]
        opened = client.post(
            f"/api/hosts/{host_id}/compatibility-sessions",
            json={
                "helper_public_key_spki": "not-a-real-key",
                "idempotency_key": uuid.uuid4().hex,
            },
            headers=stranger["headers"],
        )
        assert opened.status_code == 403, opened.text[:300]
    finally:
        with pool.connection() as conn:
            conn.execute("DELETE FROM hosts WHERE host_id = %s", (host_id,))
            conn.commit()
