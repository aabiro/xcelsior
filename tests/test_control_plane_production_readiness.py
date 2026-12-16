"""Failure and replica races discovered in the final cutover audit."""

import threading
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import pytest
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from db import DatabaseOps
from control_plane.db import run_transaction
from control_plane.host_lifecycle import set_draining
from tests.test_control_plane_reservation import fleet, _mkhost, _pool, _reserve  # noqa: F401
from tests.test_durable_fairness import policies  # noqa: F401
from tests.test_serverless_native_lifecycle import native  # noqa: F401
from tests._db_helpers import PRICED_GPU, fund_test_owner, upsert_host_row


def test_native_submission_cannot_commit_without_its_durable_event(native, monkeypatch):
    import scheduler

    with native.pool.connection() as conn:
        conn.execute("DELETE FROM jobs WHERE job_id=%s", (native.jid,))
    emit = mock.Mock()
    monkeypatch.setattr(scheduler, "emit_event", emit)
    with mock.patch("control_plane.outbox.append_event", side_effect=RuntimeError("outbox down")):
        with pytest.raises(RuntimeError, match="outbox"):
            scheduler.submit_job(
                "atomic",
                0,
                gpu_model=PRICED_GPU,
                owner=fund_test_owner(native.owner),
                job_id=native.jid,
            )
    with native.pool.connection() as conn:
        assert conn.execute("SELECT 1 FROM jobs WHERE job_id=%s", (native.jid,)).fetchone() is None
    emit.assert_not_called()


def test_exact_submission_retry_repairs_event_from_admission_not_observations(native):
    import scheduler

    with native.pool.connection() as conn:
        conn.execute("DELETE FROM jobs WHERE job_id=%s", (native.jid,))
    args = dict(
        name="original",
        vram_needed_gb=0,
        gpu_model=PRICED_GPU,
        owner=fund_test_owner(native.owner),
        job_id=native.jid,
    )
    scheduler.submit_job(**args)
    with native.pool.connection() as conn:
        original = conn.execute(
            "SELECT payload FROM outbox_events WHERE aggregate_id=%s AND event_type='job.v1.submitted'",
            (native.jid,),
        ).fetchone()[0]
        conn.execute(
            "DELETE FROM outbox_events WHERE aggregate_id=%s AND event_type='job.v1.submitted'",
            (native.jid,),
        )
        conn.execute(
            "UPDATE jobs SET payload=payload||%s, status='running',phase='running' WHERE job_id=%s",
            (Jsonb(dict(name="mutable observation", tier="urgent")), native.jid),
        )
    for _ in range(2):
        assert scheduler.submit_job(**args)["status"] == "running"
    with native.pool.connection() as conn:
        assert conn.execute(
            "SELECT payload FROM outbox_events WHERE aggregate_id=%s AND event_type='job.v1.submitted'",
            (native.jid,),
        ).fetchall() == [(original,)]


@pytest.mark.parametrize("administrative", ["draining", "disabled"])
def test_stale_host_observation_cannot_reopen_operator_placement(fleet, administrative):
    host = _mkhost(fleet)
    stale = dict(host_id=host, status="active", registered_at=1, free_vram_gb=24)
    drained = run_transaction(lambda c: set_draining(c, host_id=host, draining=True))
    if administrative == "disabled":
        with _pool.connection() as conn:
            conn.execute(
                "UPDATE hosts SET status='disabled',administrative_state='disabled' WHERE host_id=%s",
                (host,),
            )
    with _pool.connection() as conn:
        upsert_host_row(conn, stale)
        row = conn.execute(
            "SELECT status,administrative_state,version,payload->>'status' FROM hosts WHERE host_id=%s",
            (host,),
        ).fetchone()
        assert row == (administrative, administrative, drained["version"], administrative)


@pytest.mark.parametrize("config", [None, {}])
def test_unbound_serverless_submission_cannot_start_unpriced_work(native, config):
    import scheduler

    with pytest.raises(ValueError, match="server-selected binding"):
        scheduler.submit_job("unpriced", 0, job_type="serverless_worker", serverless_config=config)
