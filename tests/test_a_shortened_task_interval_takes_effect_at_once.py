"""A scheduled task whose interval is shortened runs within the new interval.

``register_task`` updated a task's interval but kept its next run. When the
audit-delivery receipt retention went from daily to hourly, its next run on
production stayed almost a day away. Registering now pulls the next run in to
at most one new interval, and never pushes a sooner run later.
"""

from __future__ import annotations

import pytest

from control_plane.scheduled_tasks import register_task
from db import pg_connection

TASK = "test_shortened_interval"


@pytest.fixture
def task():
    def _purge():
        with pg_connection() as conn:
            conn.execute("DELETE FROM scheduled_tasks WHERE task_name = %s", (TASK,))
            conn.commit()

    _purge()
    yield TASK
    _purge()


def _seconds_to_next_run() -> float:
    with pg_connection() as conn:
        row = conn.execute(
            "SELECT EXTRACT(EPOCH FROM next_run_at - clock_timestamp()) "
            "FROM scheduled_tasks WHERE task_name = %s",
            (TASK,),
        ).fetchone()
        conn.rollback()
    return float(row[0])


def _set_next_run_in(seconds: int) -> None:
    with pg_connection() as conn:
        conn.execute(
            "UPDATE scheduled_tasks SET next_run_at = clock_timestamp() + make_interval(secs => %s) "
            "WHERE task_name = %s",
            (seconds, TASK),
        )
        conn.commit()


def test_a_daily_task_made_hourly_runs_within_the_hour(task):
    register_task(task, lambda: None, 86_400)
    _set_next_run_in(80_000)  # ran a little while ago, on the daily schedule

    register_task(task, lambda: None, 3_600)

    assert _seconds_to_next_run() <= 3_600


def test_registering_again_never_delays_a_sooner_run(task):
    register_task(task, lambda: None, 3_600)
    _set_next_run_in(600)

    register_task(task, lambda: None, 3_600)
    register_task(task, lambda: None, 86_400)

    assert _seconds_to_next_run() <= 600
