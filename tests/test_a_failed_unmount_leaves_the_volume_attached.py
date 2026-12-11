"""A failed unmount leaves the volume attached."""

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")

import pytest

from db import _get_pg_pool
from volumes import VolumeEngine


def _job(conn, job_id: str, owner: str) -> None:
    conn.execute(
        """INSERT INTO jobs
               (job_id, status, priority, submitted_at, payload, owner_id,
                phase, desired_state, effective_priority)
           VALUES (%s, 'running', 0, extract(epoch from now()), %s, %s,
                   'running', 'running', 0)""",
        (job_id, '{"name":"vol"}', owner),
    )


def _attached(volume_id: str) -> str | None:
    with _get_pg_pool().connection() as conn:
        row = conn.execute(
            """SELECT instance_id FROM volume_attachments
               WHERE volume_id = %s AND detached_at = 0""",
            (volume_id,),
        ).fetchone()
    return None if row is None else row[0]


def test_a_failed_unmount_keeps_the_attachment_and_blocks_another_instance(monkeypatch):
    owner = f"user-{uuid.uuid4().hex[:8]}"
    volume_id = f"vol-{uuid.uuid4().hex[:12]}"
    first = f"j-um-{uuid.uuid4().hex[:8]}"
    second = f"j-um-{uuid.uuid4().hex[:8]}"
    pool = _get_pg_pool()
    with pool.connection() as conn:
        _job(conn, first, owner)
        _job(conn, second, owner)
        conn.execute(
            """INSERT INTO volumes
                   (volume_id, owner_id, name, storage_type, size_gb, region, province,
                    encrypted, status, created_at)
               VALUES (%s, %s, 'data', 'network', 10, '', '', false, 'available',
                       extract(epoch from now()))""",
            (volume_id, owner),
        )
        conn.commit()
    engine = VolumeEngine()
    try:
        attached = engine.attach_volume(volume_id, first)
        assert attached["instance_id"] == first
        monkeypatch.setattr(engine, "_unmount_from_host", lambda *args, **kwargs: False)
        with pytest.raises(ValueError, match="still attached"):
            engine.detach_volume(volume_id, first)
        assert _attached(volume_id) == first
        with pytest.raises(ValueError, match="already attached"):
            engine.attach_volume(volume_id, second)
        assert _attached(volume_id) == first
    finally:
        with pool.connection() as conn:
            conn.execute("DELETE FROM volume_attachments WHERE volume_id = %s", (volume_id,))
            conn.execute("DELETE FROM volumes WHERE volume_id = %s", (volume_id,))
            conn.execute("DELETE FROM jobs WHERE job_id = ANY(%s)", ([first, second],))
            conn.commit()
