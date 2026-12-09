"""A renter who launches one exact GPU from a pod rack gets that GPU or waits for it.

``POST /instance`` takes ``gpu_device_id`` with the ``host_id`` it is on.
Admission freezes it in the job's spec (``pinned_gpu_device_id``, hash
protected like the host pin) and in ``jobs.pinned_gpu_device_id``; the
filters, the reservation and preemption then place the job on that device or
not at all.
"""

from __future__ import annotations

import json
import time
import uuid
from unittest import mock

import pytest

import scheduler
from tests._db_helpers import fund_test_owner, price_test_gpu
from tests.native_jobs import admit_fixture_job, insert_schedulable_host

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _c:
        _c.execute("SELECT 1").fetchone()
    _native = scheduler._active_backend() == "postgres"
except Exception:  # pragma: no cover - skip path
    _pool, _native = None, False

pytestmark = [
    pytest.mark.needs_db,
    pytest.mark.skipif(not _native, reason="native admission needs PostgreSQL"),
]

from control_plane.db import run_transaction  # noqa: E402
from control_plane.scheduler.claim import claim_next_job  # noqa: E402
from control_plane.scheduler.config import SchedulerConfig, SchedulerMode  # noqa: E402
from control_plane.scheduler.reservation import HostNotEligible, reserve_and_bind  # noqa: E402
from control_plane.scheduler.service import SchedulerService  # noqa: E402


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


def _host(fleet, model, gpus):
    host_id = f"h-pin-{uuid.uuid4().hex[:10]}"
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


def _fixture_job(fleet, model, **fields):
    job_id = f"j-pin-{uuid.uuid4().hex[:10]}"
    with _pool.connection() as conn:
        conn.execute(
            """INSERT INTO jobs (job_id, status, priority, submitted_at, payload,
                                 phase, desired_state, queued_at, effective_priority)
               VALUES (%s, 'queued', 0, %s, %s, 'pending', 'running', now(), 0)""",
            (job_id, time.time(), json.dumps({"name": job_id, "gpu_model": model, **fields})),
        )
        admit_fixture_job(conn, job_id)
        conn.commit()
    fleet["jobs"].append(job_id)
    return job_id


def _submit(fleet, model, host_id, device_id):
    job = scheduler.submit_job(
        name=f"pin-{uuid.uuid4().hex[:8]}",
        vram_needed_gb=0,
        gpu_model=model,
        owner=fund_test_owner(f"pin-owner-{uuid.uuid4().hex[:8]}"),
        preferred_host_id=host_id,
        pinned_gpu_device_id=device_id,
    )
    fleet["jobs"].append(job["job_id"])
    return job["job_id"]


def _tick(model, hosts):
    cfg = SchedulerConfig(
        mode=SchedulerMode.CANARY,
        replica_id=f"pin-{uuid.uuid4().hex[:8]}",
        canary_gpu_models=frozenset({model.lower()}),
        canary_host_ids=frozenset(h.lower() for h in hosts),
    )
    return SchedulerService(cfg).tick()


def _allocated_devices(job_id):
    with _pool.connection() as conn:
        return [
            str(r[0])
            for r in conn.execute(
                "SELECT gpu_device_id FROM gpu_device_allocations WHERE job_id=%s",
                (job_id,),
            ).fetchall()
        ]


# ── Admission ───────────────────────────────────────────────────────────


def test_admission_freezes_the_pin_in_the_spec_and_the_jobs_column(fleet):
    model = price_test_gpu(f"RTX 4090 pin-adm-{uuid.uuid4().hex[:6]}")
    host_id, devices = _host(fleet, model, 2)
    job_id = _submit(fleet, model, host_id, devices[1])

    with _pool.connection() as conn:
        spec, column = conn.execute(
            "SELECT spec, pinned_gpu_device_id FROM jobs WHERE job_id=%s", (job_id,)
        ).fetchone()
    assert spec["pinned_gpu_device_id"] == devices[1]
    assert spec["preferred_host_id"] == host_id
    assert str(column) == devices[1]


@pytest.mark.parametrize(
    "fields",
    [{"preferred_host_id": None}, {"num_gpus": 2}],
    ids=["no-host", "two-gpus"],
)
def test_submit_refuses_a_pin_without_its_host_or_for_more_than_one_gpu(fields):
    kwargs = {"preferred_host_id": "h-pin-any", "num_gpus": 1, **fields}
    with pytest.raises(ValueError, match="pinned GPU needs its host"):
        scheduler.submit_job(
            name="pin-refused",
            vram_needed_gb=0,
            gpu_model="RTX 4090",
            pinned_gpu_device_id=str(uuid.uuid4()),
            **kwargs,
        )


# ── Placement ───────────────────────────────────────────────────────────


def test_a_pinned_job_is_placed_on_its_gpu_even_when_another_sorts_first(fleet):
    model = price_test_gpu(f"RTX 4090 pin-place-{uuid.uuid4().hex[:6]}")
    host_id, devices = _host(fleet, model, 2)
    job_id = _submit(fleet, model, host_id, devices[1])

    report = _tick(model, [host_id])
    assert [r.job_id for r in report.placements] == [job_id]
    assert _allocated_devices(job_id) == [devices[1]]


def test_a_pinned_job_waits_while_its_gpu_is_busy_and_never_takes_another(fleet):
    model = price_test_gpu(f"RTX 4090 pin-wait-{uuid.uuid4().hex[:6]}")
    host_id, devices = _host(fleet, model, 2)
    first = _submit(fleet, model, host_id, devices[0])
    assert [r.job_id for r in _tick(model, [host_id]).placements] == [first]

    second = _submit(fleet, model, host_id, devices[0])
    report = _tick(model, [host_id])
    assert report.placements == []
    assert dict(report.released) == {second: "no_eligible_host"}
    # The other GPU stayed free: the pinned job did not take it.
    assert _allocated_devices(second) == []
    with _pool.connection() as conn:
        taken = conn.execute(
            """SELECT count(*) FROM gpu_device_allocations
                WHERE gpu_device_id=%s::uuid AND released_at IS NULL""",
            (devices[1],),
        ).fetchone()[0]
    assert taken == 0


def test_reservation_refuses_a_pin_to_another_hosts_gpu(fleet):
    model = f"RTX 4090 pin-other-{uuid.uuid4().hex[:6]}"
    _, devices_a = _host(fleet, model, 1)
    host_b, _ = _host(fleet, model, 1)
    job_id = _fixture_job(fleet, model.lower(), pinned_gpu_device_id=devices_a[0])

    def place(conn):
        claimed = claim_next_job(conn, replica_id="pin-test", scope_gpu_models=[model.lower()])
        assert claimed is not None and claimed.job_id == job_id
        return reserve_and_bind(
            conn,
            job_id=job_id,
            claim_token=claimed.claim_token,
            replica_id="pin-test",
            host_id=host_b,
        )

    with pytest.raises(HostNotEligible, match="pinned to a GPU on another host"):
        run_transaction(place)
    assert _allocated_devices(job_id) == []


def test_the_filters_name_why_a_host_without_the_pinned_gpu_is_refused(fleet):
    model = f"RTX 4090 pin-filter-{uuid.uuid4().hex[:6]}"
    _, devices_a = _host(fleet, model, 1)
    host_b, _ = _host(fleet, model, 1)
    job_id = _fixture_job(fleet, model.lower(), pinned_gpu_device_id=devices_a[0])

    report = _tick(model, [host_b])
    assert report.placements == []
    assert dict(report.released) == {job_id: "no_eligible_host"}

    from control_plane.scheduler.filters import device_pin

    reason = device_pin(
        {"pinned_gpu_device_id": devices_a[0]},
        {"host_id": host_b, "gpu_devices": [{"gpu_device_id": str(uuid.uuid4())}]},
        None,  # type: ignore[arg-type]
    )
    assert reason is not None and reason.code == "gpu_pin_mismatch"


# ── The launch route ────────────────────────────────────────────────────


@pytest.fixture
def launch(monkeypatch):
    from fastapi.testclient import TestClient

    import routes.instances as instances
    from api import app

    customer = {"email": "pin@example.test", "user_id": "user-pin", "role": "submitter"}
    monkeypatch.setattr(instances, "_require_auth", lambda request: customer)
    monkeypatch.setattr(instances, "_require_scope", lambda *a, **k: None)
    monkeypatch.setattr(instances, "_require_team_instance_write", lambda *a, **k: None)
    monkeypatch.setattr("abuse_policy.account_suspended", lambda user: False)
    hosts: list[dict] = []
    monkeypatch.setattr(instances, "list_hosts", lambda active_only=True: list(hosts))
    client = TestClient(app)

    def post(host_id, body):
        hosts[:] = [{"host_id": host_id, "status": "active"}] if host_id else []
        base = {"name": "pin", "interactive": True, "image": "nvidia/cuda:12.4.1-base-ubuntu22.04"}
        return client.post("/instance", json={**base, **body})

    return post


def test_the_route_refuses_a_gpu_id_without_its_host(launch):
    r = launch(None, {"gpu_device_id": str(uuid.uuid4())})
    assert r.status_code == 422, r.text
    assert "host_id" in r.text


def test_the_route_refuses_a_gpu_that_is_not_on_the_named_host(launch, fleet):
    model = f"RTX 4090 pin-route-{uuid.uuid4().hex[:6]}"
    _, devices_a = _host(fleet, model, 1)
    host_b, _ = _host(fleet, model, 1)
    r = launch(host_b, {"host_id": host_b, "gpu_device_id": devices_a[0]})
    assert r.status_code == 404, r.text


def test_the_route_refuses_a_gpu_its_owner_paused(launch, fleet):
    model = f"RTX 4090 pin-paused-{uuid.uuid4().hex[:6]}"
    host_id, devices = _host(fleet, model, 1)
    owner = f"u-pin-{uuid.uuid4().hex[:8]}"
    with _pool.connection() as conn:
        conn.execute(
            "INSERT INTO users (email, user_id, created_at) VALUES (%s, %s, %s)",
            (f"{owner}@example.test", owner, time.time()),
        )
        conn.execute(
            "INSERT INTO gpu_rent_pauses (gpu_device_id, paused_by) VALUES (%s::uuid, %s)",
            (devices[0], owner),
        )
        conn.commit()
    fleet["users"].append(owner)
    r = launch(host_id, {"host_id": host_id, "gpu_device_id": devices[0]})
    assert r.status_code == 409, r.text


@pytest.mark.parametrize(
    "extra",
    [{"num_gpus": 2}, {"tier": "dedicated"}, {"gpu_model": "H100"}],
    ids=["two-gpus", "dedicated", "other-model"],
)
def test_the_route_refuses_a_pin_that_asks_for_more_or_other_than_the_card(launch, fleet, extra):
    model = f"RTX 4090 pin-shape-{uuid.uuid4().hex[:6]}"
    host_id, devices = _host(fleet, model, 1)
    r = launch(host_id, {"host_id": host_id, "gpu_device_id": devices[0], **extra})
    assert r.status_code == 422, r.text


def test_the_route_prices_and_places_a_pinned_launch_as_the_card_itself(launch, fleet):
    raw = f"NVIDIA GeForce RTX 4090 pin-quote-{uuid.uuid4().hex[:6]}"
    host_id, devices = _host(fleet, raw, 2)
    quoted = RuntimeError("quoted")
    with (
        mock.patch("security.probe_image_exists", return_value=None),
        mock.patch("scheduler.host_can_run_egress", return_value=True),
        mock.patch("service_tier_pricing.quote_tier", side_effect=quoted) as quote,
    ):
        with pytest.raises(RuntimeError, match="quoted"):
            # The renter names the model as the page shows it.
            launch(
                host_id,
                {"host_id": host_id, "gpu_device_id": devices[1], "gpu_model": "RTX 4090"},
            )
    assert quote.call_args.args[0] == raw
