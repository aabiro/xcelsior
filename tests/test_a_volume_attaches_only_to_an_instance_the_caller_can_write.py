"""A volume attaches only to a running instance the caller can write."""

import json
import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_NFS_SERVER", "")

import pytest
from fastapi.testclient import TestClient

from api import app
from db import _get_pg_pool

client = TestClient(app, raise_server_exceptions=False)


def _register(label: str) -> dict:
    email = f"vol-own-{label}-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": f"Vol Own {label}"},
    )
    assert reg.status_code == 200, reg.text[:300]
    login = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text[:300]
    user = reg.json().get("user") or {}
    return {
        "email": email,
        "customer_id": user.get("customer_id") or "",
        "headers": {"Authorization": f"Bearer {login.json()['access_token']}"},
    }


def _create_volume(headers: dict) -> dict:
    name = f"own-{uuid.uuid4().hex[:8]}"
    created = client.post(
        "/api/v2/volumes",
        json={"name": name, "size_gb": 1, "encrypted": False},
        headers=headers,
    )
    assert created.status_code == 200, created.text[:300]
    return created.json()["volume"]


def _insert_job(owner_id: str, status: str) -> str:
    job_id = f"j-vol-{uuid.uuid4().hex[:12]}"
    phase = "running" if status == "running" else "stopped"
    desired = "running" if status == "running" else "stopped"
    pool = _get_pg_pool()
    with pool.connection() as conn:
        conn.execute(
            """INSERT INTO jobs
                   (job_id, status, priority, submitted_at, payload, owner_id,
                    phase, desired_state, effective_priority)
               VALUES (%s, %s, 0, extract(epoch from now()), %s, %s, %s, %s, 0)""",
            (job_id, status, json.dumps({"name": job_id}), owner_id, phase, desired),
        )
        conn.commit()
    return job_id


def _attachment_count(volume_id: str) -> int:
    pool = _get_pg_pool()
    with pool.connection() as conn:
        row = conn.execute(
            """SELECT COUNT(*) AS n FROM volume_attachments
                WHERE volume_id = %s AND detached_at = 0""",
            (volume_id,),
        ).fetchone()
    return int(row[0] if not isinstance(row, dict) else row["n"])


def _mount_commands(volume_id: str) -> int:
    pool = _get_pg_pool()
    with pool.connection() as conn:
        row = conn.execute(
            """SELECT COUNT(*) AS n FROM agent_commands
                WHERE command = 'mount_volume' AND args->>'volume_id' = %s""",
            (volume_id,),
        ).fetchone()
    return int(row[0] if not isinstance(row, dict) else row["n"])


def _cleanup(volume_ids: list[str], job_ids: list[str]) -> None:
    pool = _get_pg_pool()
    with pool.connection() as conn:
        for vid in volume_ids:
            conn.execute(
                "DELETE FROM agent_commands WHERE command = 'mount_volume' AND args->>'volume_id' = %s",
                (vid,),
            )
            conn.execute("DELETE FROM volume_attachments WHERE volume_id = %s", (vid,))
            conn.execute("DELETE FROM volumes WHERE volume_id = %s", (vid,))
        for job_id in job_ids:
            conn.execute("DELETE FROM jobs WHERE job_id = %s", (job_id,))
        conn.commit()


def test_another_customers_running_instance_is_refused_and_nothing_is_written():
    owner = _register("owner")
    stranger = _register("stranger")
    volume = _create_volume(owner["headers"])
    volume_id = volume["volume_id"]
    job_id = _insert_job(stranger["customer_id"], "running")
    try:
        refused = client.post(
            f"/api/v2/volumes/{volume_id}/attach",
            json={"instance_id": job_id, "mount_path": "/workspace"},
            headers=owner["headers"],
        )
        assert refused.status_code in (403, 404), refused.text[:300]
        assert _attachment_count(volume_id) == 0
        assert _mount_commands(volume_id) == 0
    finally:
        _cleanup([volume_id], [job_id])


def test_the_owner_attaches_and_detaches_their_own_running_instance():
    owner = _register("self")
    volume = _create_volume(owner["headers"])
    volume_id = volume["volume_id"]
    job_id = _insert_job(volume["owner_id"], "running")
    try:
        attached = client.post(
            f"/api/v2/volumes/{volume_id}/attach",
            json={"instance_id": job_id, "mount_path": "/workspace"},
            headers=owner["headers"],
        )
        assert attached.status_code == 200, attached.text[:400]
        assert _attachment_count(volume_id) == 1

        detached = client.post(
            f"/api/v2/volumes/{volume_id}/detach",
            headers=owner["headers"],
        )
        assert detached.status_code == 200, detached.text[:400]
        assert _attachment_count(volume_id) == 0
    finally:
        _cleanup([volume_id], [job_id])


def test_a_stopped_instance_cannot_take_a_volume():
    owner = _register("stopped")
    volume = _create_volume(owner["headers"])
    volume_id = volume["volume_id"]
    job_id = _insert_job(volume["owner_id"], "stopped")
    try:
        refused = client.post(
            f"/api/v2/volumes/{volume_id}/attach",
            json={"instance_id": job_id, "mount_path": "/workspace"},
            headers=owner["headers"],
        )
        assert refused.status_code == 409, refused.text[:300]
        assert _attachment_count(volume_id) == 0
        assert _mount_commands(volume_id) == 0
    finally:
        _cleanup([volume_id], [job_id])


def test_detach_of_someone_elses_instance_is_refused_and_the_attachment_stays():
    owner = _register("detach-owner")
    stranger = _register("detach-stranger")
    volume = _create_volume(owner["headers"])
    volume_id = volume["volume_id"]
    job_id = _insert_job(stranger["customer_id"], "running")
    pool = _get_pg_pool()
    with pool.connection() as conn:
        conn.execute(
            """INSERT INTO volume_attachments
                   (attachment_id, volume_id, instance_id, mount_path, mode, attached_at)
               VALUES (%s, %s, %s, '/workspace', 'rw', extract(epoch from now()))""",
            (f"att-{uuid.uuid4().hex[:12]}", volume_id, job_id),
        )
        conn.execute(
            "UPDATE volumes SET status = 'attached' WHERE volume_id = %s",
            (volume_id,),
        )
        conn.commit()
    try:
        refused = client.post(
            f"/api/v2/volumes/{volume_id}/detach",
            headers=owner["headers"],
        )
        assert refused.status_code in (403, 404), refused.text[:300]
        assert _attachment_count(volume_id) == 1
    finally:
        _cleanup([volume_id], [job_id])


def test_a_team_member_attaches_and_a_viewer_does_not():
    admin = _register("team-admin")
    member = _register("team-member")
    viewer = _register("team-viewer")
    team = client.post(
        "/api/teams",
        json={"name": f"Vol Own {uuid.uuid4().hex[:6]}", "plan": "free"},
        headers=admin["headers"],
    )
    assert team.status_code == 200, team.text[:300]
    team_id = team.json()["team_id"]
    for person, role in ((member, "member"), (viewer, "viewer")):
        added = client.post(
            f"/api/teams/{team_id}/members",
            json={"email": person["email"], "role": role},
            headers=admin["headers"],
        )
        assert added.status_code == 200, added.text[:300]

    # Membership changes the billing identity; sign in again so the token
    # carries the team workspace the volume and the instance belong to.
    def _relogin(person: dict) -> dict:
        login = client.post(
            "/api/auth/login",
            json={"email": person["email"], "password": "StrongPass123!"},
        )
        assert login.status_code == 200, login.text[:300]
        return {**person, "headers": {"Authorization": f"Bearer {login.json()['access_token']}"}}

    member = _relogin(member)
    viewer = _relogin(viewer)
    volume = _create_volume(member["headers"])
    volume_id = volume["volume_id"]
    # The session still bills the member's own customer after they join.
    # The instance has to be that same customer or the attach is a cross-tenant write.
    job_id = _insert_job(volume["owner_id"], "running")
    try:
        blocked = client.post(
            f"/api/v2/volumes/{volume_id}/attach",
            json={"instance_id": job_id, "mount_path": "/workspace"},
            headers=viewer["headers"],
        )
        assert blocked.status_code in (403, 404), blocked.text[:300]
        assert _attachment_count(volume_id) == 0

        allowed = client.post(
            f"/api/v2/volumes/{volume_id}/attach",
            json={"instance_id": job_id, "mount_path": "/workspace"},
            headers=member["headers"],
        )
        assert allowed.status_code == 200, allowed.text[:400]
        assert _attachment_count(volume_id) == 1
    finally:
        _cleanup([volume_id], [job_id])


def test_the_volume_engine_refuses_a_volume_owned_by_someone_else(monkeypatch):
    from volumes import VolumeEngine

    engine = VolumeEngine()
    mounted: list[tuple] = []

    def _record_mount(*args, **kwargs):
        mounted.append(args)
        return True

    monkeypatch.setattr(engine, "_mount_on_host", _record_mount)
    monkeypatch.setattr(engine, "_emit_event", lambda *a, **k: None)
    monkeypatch.setattr(engine, "_provision_volume_storage", lambda *a, **k: True)

    owner = f"eng-owner-{uuid.uuid4().hex[:8]}"
    stranger = f"eng-stranger-{uuid.uuid4().hex[:8]}"
    volume = engine.create_volume(owner, f"eng-{uuid.uuid4().hex[:8]}", 1, encrypted=False)
    volume_id = volume["volume_id"]
    job_id = _insert_job(stranger, "running")
    own_job = _insert_job(owner, "running")
    try:
        with pytest.raises(PermissionError):
            engine.attach_volume(volume_id, job_id)
        assert mounted == []
        assert _attachment_count(volume_id) == 0
        assert _mount_commands(volume_id) == 0

        attached = engine.attach_volume(volume_id, own_job)
        assert attached["instance_id"] == own_job
        assert _attachment_count(volume_id) == 1
    finally:
        _cleanup([volume_id], [job_id, own_job])
