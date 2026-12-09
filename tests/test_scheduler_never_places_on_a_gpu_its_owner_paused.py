"""A GPU its owner paused from the pod rack takes no new work; its running job finishes.

``gpu_rent_pauses`` (migration 182) is written from the owner's rack
(``PUT /api/profiles/me/gpus/{id}/pause``). The fleet snapshot, the
reservation (re-read under the device lock) and preemption all honour it, the
way they honour a GPU draining for its host's own work.
"""

from __future__ import annotations

import json
import time
import uuid

import pytest

from tests.native_jobs import admit_fixture_job, insert_schedulable_host

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _c:
        _c.execute("SELECT 1").fetchone()
except Exception as _e:  # pragma: no cover - skip path
    pytestmark = pytest.mark.skip(f"no pg pool available: {_e}")
    _pool = None
else:
    pytestmark = pytest.mark.needs_db

from control_plane.db import run_transaction  # noqa: E402
from control_plane.scheduler.claim import claim_next_job  # noqa: E402
from control_plane.scheduler.config import SchedulerConfig, SchedulerMode  # noqa: E402
from control_plane.scheduler.filters import device_rent_paused  # noqa: E402
from control_plane.scheduler.reservation import (  # noqa: E402
    ReservationConflict,
    reserve_and_bind,
)
from control_plane.scheduler.service import SchedulerService  # noqa: E402
from control_plane.scheduler.snapshot import read_fleet  # noqa: E402


@pytest.fixture
def fleet():
    ids = {"jobs": [], "hosts": [], "users": []}
    yield ids
    with _pool.connection() as conn:
        for jid in ids["jobs"]:
            conn.execute("DELETE FROM outbox_events WHERE aggregate_id=%s", (jid,))
            conn.execute("DELETE FROM agent_commands WHERE job_id=%s", (jid,))
            conn.execute("DELETE FROM jobs WHERE job_id=%s", (jid,))
        for hid in ids["hosts"]:
            conn.execute("DELETE FROM hosts WHERE host_id=%s", (hid,))
        for uid in ids["users"]:
            conn.execute("DELETE FROM users WHERE user_id=%s", (uid,))
        conn.commit()


def _owner(fleet):
    user_id = f"u-pause-{uuid.uuid4().hex[:10]}"
    with _pool.connection() as conn:
        conn.execute(
            "INSERT INTO users (email, user_id, created_at) VALUES (%s, %s, %s)",
            (f"{user_id}@example.test", user_id, time.time()),
        )
        conn.commit()
    fleet["users"].append(user_id)
    return user_id


def _host(fleet, model, gpus):
    host_id = f"h-pause-{uuid.uuid4().hex[:10]}"
    with _pool.connection() as conn:
        insert_schedulable_host(conn, host_id, model=model, gpus=gpus, payload={"gpu_model": model})
        devices = [
            str(r[0])
            for r in conn.execute(
                "SELECT gpu_device_id FROM host_gpu_devices WHERE host_id=%s ORDER BY gpu_uuid",
                (host_id,),
            ).fetchall()
        ]
        conn.commit()
    fleet["hosts"].append(host_id)
    return host_id, devices


def _job(fleet, model):
    job_id = f"j-pause-{uuid.uuid4().hex[:10]}"
    with _pool.connection() as conn:
        conn.execute(
            """INSERT INTO jobs (job_id, status, priority, submitted_at, payload,
                                 phase, desired_state, queued_at, effective_priority)
               VALUES (%s, 'queued', 0, %s, %s, 'pending', 'running', now(), 0)""",
            (job_id, time.time(), json.dumps({"name": job_id, "gpu_model": model})),
        )
        admit_fixture_job(conn, job_id)
        conn.commit()
    fleet["jobs"].append(job_id)
    return job_id


def _pause(device_id, owner):
    with _pool.connection() as conn:
        conn.execute(
            "INSERT INTO gpu_rent_pauses (gpu_device_id, paused_by) VALUES (%s::uuid, %s)",
            (device_id, owner),
        )
        conn.commit()


def _resume(device_id):
    with _pool.connection() as conn:
        conn.execute("DELETE FROM gpu_rent_pauses WHERE gpu_device_id=%s::uuid", (device_id,))
        conn.commit()


def _tick(model, hosts):
    cfg = SchedulerConfig(
        mode=SchedulerMode.CANARY,
        replica_id=f"pause-{uuid.uuid4().hex[:8]}",
        canary_gpu_models=frozenset({model.lower()}),
        canary_host_ids=frozenset(h.lower() for h in hosts),
    )
    return SchedulerService(cfg).tick()


def _fleet_host(host_id):
    with _pool.connection() as conn:
        with conn.transaction():
            fleet = read_fleet(conn)
    return next(h for h in fleet.hosts if h["host_id"] == host_id)


def _allocated_devices(job_id):
    with _pool.connection() as conn:
        return [
            str(r[0])
            for r in conn.execute(
                "SELECT gpu_device_id FROM gpu_device_allocations WHERE job_id=%s",
                (job_id,),
            ).fetchall()
        ]


def test_a_pause_is_a_reason_and_no_pause_is_none():
    assert device_rent_paused(True) == "rent_paused"
    assert device_rent_paused(False) is None
    assert device_rent_paused(None) is None


def test_the_fleet_snapshot_counts_a_paused_gpu_but_never_as_free(fleet):
    model = f"RTX 4090 pause-snap-{uuid.uuid4().hex[:6]}"
    owner = _owner(fleet)
    host_id, devices = _host(fleet, model, 2)
    _pause(devices[0], owner)

    host = _fleet_host(host_id)
    assert host["gpu_count"] == 2
    assert host["free_gpu_count"] == 1
    by_id = {d["gpu_device_id"]: d for d in host["gpu_devices"]}
    assert by_id[devices[0]]["rent_paused"] == "rent_paused"
    assert by_id[devices[0]]["free"] is False
    assert by_id[devices[1]]["free"] is True


def test_placement_skips_the_paused_gpu_and_uses_the_other(fleet):
    model = f"RTX 4090 pause-other-{uuid.uuid4().hex[:6]}"
    owner = _owner(fleet)
    host_id, devices = _host(fleet, model, 2)
    _pause(devices[0], owner)
    job_id = _job(fleet, model.lower())

    report = _tick(model, [host_id])
    assert [r.job_id for r in report.placements] == [job_id]
    assert _allocated_devices(job_id) == [devices[1]]


def test_a_host_whose_only_gpu_is_paused_takes_nothing_until_it_is_offered_again(fleet):
    model = f"RTX 4090 pause-only-{uuid.uuid4().hex[:6]}"
    owner = _owner(fleet)
    host_id, devices = _host(fleet, model, 1)
    _pause(devices[0], owner)
    job_id = _job(fleet, model.lower())

    report = _tick(model, [host_id])
    assert report.placements == []
    assert dict(report.released) == {job_id: "no_eligible_host"}

    _resume(devices[0])
    with _pool.connection() as conn:
        # The release backs the job off; bring it due again for the next tick.
        conn.execute("UPDATE jobs SET next_schedule_at=NULL WHERE job_id=%s", (job_id,))
        conn.commit()
    report = _tick(model, [host_id])
    assert [r.job_id for r in report.placements] == [job_id]
    assert _allocated_devices(job_id) == [devices[0]]


def test_a_pause_made_after_the_snapshot_still_holds_at_reservation(fleet):
    """The candidate list is stale by the time the reservation runs; the device
    lock re-reads the pause, so the job is not bound to the paused GPU."""
    model = f"RTX 4090 pause-late-{uuid.uuid4().hex[:6]}"
    owner = _owner(fleet)
    host_id, devices = _host(fleet, model, 1)
    job_id = _job(fleet, model.lower())
    _pause(devices[0], owner)

    def place(conn):
        claimed = claim_next_job(conn, replica_id="pause-test", scope_gpu_models=[model.lower()])
        assert claimed is not None and claimed.job_id == job_id
        return reserve_and_bind(
            conn,
            job_id=job_id,
            claim_token=claimed.claim_token,
            replica_id="pause-test",
            host_id=host_id,
        )

    with pytest.raises(ReservationConflict):
        run_transaction(place)
    assert _allocated_devices(job_id) == []


def test_pausing_a_busy_gpu_leaves_its_running_job_where_it_is(fleet):
    model = f"RTX 4090 pause-busy-{uuid.uuid4().hex[:6]}"
    owner = _owner(fleet)
    host_id, devices = _host(fleet, model, 1)
    first = _job(fleet, model.lower())
    assert [r.job_id for r in _tick(model, [host_id]).placements] == [first]

    _pause(devices[0], owner)
    second = _job(fleet, model.lower())
    report = _tick(model, [host_id])
    assert report.placements == []
    assert dict(report.released) == {second: "no_eligible_host"}
    with _pool.connection() as conn:
        live = conn.execute(
            """SELECT count(*) FROM gpu_device_allocations
                WHERE job_id=%s AND released_at IS NULL""",
            (first,),
        ).fetchone()[0]
    assert live == 1
