"""Audit-delivery receipt retention deletes a backlog larger than one batch.

The retention job used to delete one batch of 1,000 receipts once a day while
about 16,000 were written, so the table only grew. A run now deletes batch after
batch until a batch comes back short or the run's batch budget is spent, and
the job runs hourly.
"""

from __future__ import annotations

import inspect
import uuid

import pytest

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _conn:
        _ready = _conn.execute("SELECT to_regclass('projection_deliveries')").fetchone()[0]
except Exception as _exc:  # pragma: no cover - environment gate
    pytestmark = pytest.mark.skip(f"no pg pool: {_exc}")
    _pool = None
else:
    if _ready is None:  # pragma: no cover
        pytestmark = pytest.mark.skip("projection_deliveries missing")

import bg_worker
from control_plane.projection_runtime import projection_retention_task


@pytest.fixture
def sink():
    name = f"test_retention_{uuid.uuid4().hex[:12]}"
    yield name
    with _pool.connection() as conn:
        conn.execute("DELETE FROM projection_deliveries WHERE sink = %s", (name,))
        conn.commit()


def _receipts(sink: str, *, status: str, age_days: int, count: int) -> None:
    with _pool.connection() as conn:
        for _ in range(count):
            conn.execute(
                """
                INSERT INTO projection_deliveries
                    (event_id, sink, status, prepared_at, available_at, delivered_at)
                VALUES (%s, %s, %s,
                        clock_timestamp() - make_interval(days => %s),
                        clock_timestamp() - make_interval(days => %s),
                        CASE WHEN %s = 'delivered'
                             THEN clock_timestamp() - make_interval(days => %s) END)
                """,
                (str(uuid.uuid4()), sink, status, age_days, age_days, status, age_days),
            )
        conn.commit()


def _left(sink: str) -> dict[str, int]:
    with _pool.connection() as conn:
        rows = conn.execute(
            """
            SELECT status || ':' || (delivered_at IS NOT NULL
                   AND delivered_at < clock_timestamp() - interval '30 days')::text,
                   count(*)
              FROM projection_deliveries WHERE sink = %s GROUP BY 1
            """,
            (sink,),
        ).fetchall()
        conn.rollback()
    return {key: int(n) for key, n in rows}


def test_a_backlog_of_several_batches_is_cleared_in_one_run(sink, monkeypatch):
    monkeypatch.setenv("XCELSIOR_PROJECTION_RETENTION_BATCH_SIZE", "2")
    monkeypatch.setenv("XCELSIOR_PROJECTION_RETENTION_MAX_BATCHES", "50")
    _receipts(sink, status="delivered", age_days=40, count=7)
    _receipts(sink, status="delivered", age_days=1, count=2)
    _receipts(sink, status="dead_lettered", age_days=40, count=1)

    projection_retention_task()

    # Every expired delivered receipt is gone; recent receipts and dead-letter
    # evidence stay.
    assert _left(sink) == {"delivered:false": 2, "dead_lettered:false": 1}


def test_a_run_stops_after_its_batch_budget(sink, monkeypatch):
    monkeypatch.setenv("XCELSIOR_PROJECTION_RETENTION_BATCH_SIZE", "2")
    monkeypatch.setenv("XCELSIOR_PROJECTION_RETENTION_MAX_BATCHES", "2")
    _receipts(sink, status="delivered", age_days=40, count=7)

    projection_retention_task()

    # Other tests' expired receipts may share the batches, so at most 4 of
    # these go, and never all of them: the run is bounded.
    remaining = _left(sink).get("delivered:true", 0)
    assert 3 <= remaining < 7


def test_the_retention_job_runs_hourly():
    source = inspect.getsource(bg_worker.main)
    assert 'register_task("projection_delivery_retention", _projection_retention, 3_600)' in source
