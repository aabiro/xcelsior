"""A checkpoint key is released only to the host running its attempt, and dies with it.

Automatic Resume (phase 1) saves a running GPU job to the host's disk when the
host shuts down and restores it there when the agent comes back. The saved image
is the job's whole memory, so it is encrypted with a key the control plane
issues for that one attempt (spec §5): only the host holding the attempt's
current fence and a live lease may fetch it, the same key comes back until it is
erased, it is stored encrypted, and it never reaches ``jobs.payload``. The host
erases it when it deletes its image, and the control plane erases it when the
attempt ends, whether by a terminal report or by lease expiry.
"""

from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient

from api import app
from control_plane.attempts import report_attempt_status
from control_plane.db import run_transaction
from db import _get_pg_pool
from tests.fixtures.native_runtime import running_instance

pytestmark = pytest.mark.needs_db

client = TestClient(app)

KEY = "/agent/v2/attempts/checkpoint-key"
ERASE = "/agent/v2/attempts/checkpoint-key/erase"


def _body(native: dict, **overrides) -> dict:
    return {
        "host_id": native["host_id"],
        "job_id": native["job_id"],
        **native["authority"],
        **overrides,
    }


def _key_row(attempt_id: str):
    with _get_pg_pool().connection() as conn:
        return conn.execute(
            "SELECT key_ciphertext, tenant_id, erased_at, erase_reason "
            "FROM attempt_checkpoint_keys WHERE attempt_id=%s",
            (attempt_id,),
        ).fetchone()


def _expire_lease(attempt_id: str) -> None:
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE placement_leases SET expires_at=clock_timestamp()-interval '1 hour' "
            "WHERE attempt_id=%s",
            (attempt_id,),
        )


def test_the_running_attempt_gets_one_key_and_the_same_key_again():
    from security import decrypt_secret

    with running_instance(owner="ckpt-key-owner") as native:
        first = client.post(KEY, json=_body(native))
        assert first.status_code == 200, first.text
        assert first.headers["cache-control"] == "no-store"
        assert set(first.json()) == {"key"}
        key = first.json()["key"]
        assert len(base64.b64decode(key, validate=True)) == 32

        again = client.post(KEY, json=_body(native))
        assert again.status_code == 200 and again.json()["key"] == key

        ciphertext, tenant, erased_at, reason = _key_row(native["authority"]["attempt_id"])
        assert key not in ciphertext, "the key must be stored encrypted"
        assert decrypt_secret(ciphertext) == key
        assert tenant == "ckpt-key-owner"
        assert erased_at is None and reason is None
        with _get_pg_pool().connection() as conn:
            payload = conn.execute(
                "SELECT payload::text FROM jobs WHERE job_id=%s", (native["job_id"],)
            ).fetchone()[0]
        assert key not in payload


@pytest.mark.parametrize("wrong", ["fence", "host", "job"])
def test_a_stale_fence_another_host_or_another_job_gets_no_key(wrong):
    with running_instance() as native:
        if wrong == "fence":
            body = _body(native, fencing_token=native["authority"]["fencing_token"] + 1)
        elif wrong == "host":
            body = _body(native, host_id=native["host_id"] + "-other")
        else:
            body = _body(native, job_id=native["job_id"] + "-other")
        response = client.post(KEY, json=body)
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "fencing_violation"
        assert _key_row(native["authority"]["attempt_id"]) is None


def test_an_attempt_whose_lease_has_expired_gets_no_key():
    with running_instance() as native:
        _expire_lease(native["authority"]["attempt_id"])
        response = client.post(KEY, json=_body(native))
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "checkpoint_key_refused"
        assert _key_row(native["authority"]["attempt_id"]) is None


def test_an_attempt_that_is_not_running_gets_no_key():
    with running_instance() as native:
        with _get_pg_pool().connection() as conn:
            conn.execute(
                "UPDATE job_attempts SET status='starting' WHERE attempt_id=%s",
                (native["authority"]["attempt_id"],),
            )
        response = client.post(KEY, json=_body(native))
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "checkpoint_key_refused"


def test_an_erased_key_is_gone_and_the_next_request_gets_a_new_one():
    with running_instance() as native:
        attempt_id = native["authority"]["attempt_id"]
        old = client.post(KEY, json=_body(native)).json()["key"]
        erased = client.post(ERASE, json=_body(native, reason="r" * 300, blob_sha256="ab" * 32))
        assert erased.status_code == 200, erased.text
        assert erased.json() == {"erased": True}
        ciphertext, _tenant, erased_at, reason = _key_row(attempt_id)
        assert ciphertext is None and erased_at is not None
        assert reason == "r" * 200, "the reason is kept to 200 characters"

        new = client.post(KEY, json=_body(native))
        assert new.status_code == 200, new.text
        assert new.json()["key"] != old
        ciphertext, _tenant, erased_at, reason = _key_row(attempt_id)
        assert ciphertext is not None and erased_at is None and reason is None


def test_erasing_is_idempotent_and_needs_no_live_lease():
    with running_instance() as native:
        attempt_id = native["authority"]["attempt_id"]
        assert client.post(KEY, json=_body(native)).status_code == 200
        _expire_lease(attempt_id)
        first = client.post(ERASE, json=_body(native, reason="image_deleted"))
        assert first.status_code == 200, first.text
        _ciphertext, _tenant, erased_at, _reason = _key_row(attempt_id)
        second = client.post(ERASE, json=_body(native, reason="again"))
        assert second.status_code == 200 and second.json() == {"erased": True}
        assert _key_row(attempt_id) == (None, "alice", erased_at, "image_deleted")


def test_erasing_needs_the_attempts_own_host_and_fence():
    with running_instance() as native:
        attempt_id = native["authority"]["attempt_id"]
        assert client.post(KEY, json=_body(native)).status_code == 200
        stale = _body(
            native, fencing_token=native["authority"]["fencing_token"] + 1, reason="deleted"
        )
        response = client.post(ERASE, json=stale)
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "fencing_violation"
        other_host = _body(native, host_id=native["host_id"] + "-other", reason="deleted")
        assert client.post(ERASE, json=other_host).status_code == 409
        assert _key_row(attempt_id)[0] is not None


def test_a_finished_attempt_has_its_key_erased():
    with running_instance() as native:
        attempt_id = native["authority"]["attempt_id"]
        assert client.post(KEY, json=_body(native)).status_code == 200
        run_transaction(
            lambda conn: report_attempt_status(
                conn,
                job_id=native["job_id"],
                host_id=native["host_id"],
                status="succeeded",
                **native["authority"],
            )
        )
        ciphertext, _tenant, erased_at, reason = _key_row(attempt_id)
        assert ciphertext is None and erased_at is not None and reason == "attempt_ended"
        assert client.post(KEY, json=_body(native)).status_code == 409


def test_an_attempt_lost_to_lease_expiry_has_its_key_erased():
    from control_plane.leases import expire_stale_leases

    # Started two hours ago, so the lease (expired an hour ago) ran out after
    # the start, as a real one does. A lease expiring before the start clamps
    # the billable end to the start itself, and the float comparison of meter
    # and attempt start then decides the result by rounding.
    with running_instance(age_sec=7200) as native:
        attempt_id = native["authority"]["attempt_id"]
        assert client.post(KEY, json=_body(native)).status_code == 200
        _expire_lease(attempt_id)
        expired = run_transaction(
            lambda conn: expire_stale_leases(conn, current_job_id=native["job_id"])
        )
        assert [row["attempt_id"] for row in expired] == [attempt_id]
        ciphertext, _tenant, erased_at, reason = _key_row(attempt_id)
        assert ciphertext is None and erased_at is not None and reason == "attempt_ended"


def test_negotiation_advertises_checkpoint_keys(monkeypatch):
    monkeypatch.setenv("XCELSIOR_AGENT_V2_HOSTS", "*")
    features = client.get("/agent/v2/negotiate/any-host").json()["features"]
    assert "attempts.checkpoint_key" in features
