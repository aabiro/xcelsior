"""Time an attempt spends paused by Automatic Resume is never billed, by meter or wallet.

While a host restarts, its agent has saved the job and stopped the container;
the attempt stays ``running`` and its lease window bounds the pause. The agent
reports each pause as a window in ``jobs.payload->'automatic_resume'``. The rate
does not change; the paused seconds are taken out.

Provider settlement pays only when a job's wallet charges equal its terminal
meter to the micro, so the meter and every wallet slice take out exactly the
same seconds, from one function: ``billable_attempt_seconds``.
"""

from __future__ import annotations

import uuid

import pytest

from control_plane.attempt_billing import billable_attempt_seconds

ATTEMPT = "00000000-0000-4000-8000-0000000000aa"
START, END = 1_000_000.0, 1_003_600.0


def _resume(*windows, attempt_id: str = ATTEMPT) -> dict:
    return {
        "attempt_id": attempt_id,
        "protected": True,
        "reason": "protected",
        "state": "resumed",
        "pause_windows": [list(w) for w in windows],
    }


def test_with_no_windows_an_attempt_bills_its_whole_running_time():
    assert billable_attempt_seconds(None, ATTEMPT, START, END) == END - START
    assert billable_attempt_seconds(_resume(), ATTEMPT, START, END) == END - START


def test_a_closed_window_inside_the_attempt_is_taken_out():
    assert billable_attempt_seconds(_resume((START + 600, START + 900)), ATTEMPT, START, END) == (
        3300.0
    )


def test_a_window_that_began_before_the_attempt_counts_only_from_its_start():
    assert billable_attempt_seconds(_resume((START - 500, START + 100)), ATTEMPT, START, END) == (
        3500.0
    )


def test_an_open_window_counts_until_the_end_of_the_period():
    report = _resume((START + 3000, None))
    assert billable_attempt_seconds(report, ATTEMPT, START, END) == 3000.0
    assert billable_attempt_seconds(report, ATTEMPT, START, START + 3300) == 3000.0


def test_a_window_reported_for_another_attempt_is_ignored():
    report = _resume((START + 600, START + 900), attempt_id=str(uuid.uuid4()))
    assert billable_attempt_seconds(report, ATTEMPT, START, END) == 3600.0


def test_overlapping_windows_are_not_taken_out_twice():
    report = _resume(
        (START + 100, START + 400), (START + 300, START + 700), (START + 700, START + 800)
    )
    assert billable_attempt_seconds(report, ATTEMPT, START, END) == 2900.0


def test_billable_time_never_goes_below_zero():
    report = _resume((START - 10, END + 10))
    assert billable_attempt_seconds(report, ATTEMPT, START, END) == 0.0


def test_a_malformed_stored_report_takes_nothing_out():
    report = _resume((START + 900, START + 600))  # ends before it starts
    assert billable_attempt_seconds(report, ATTEMPT, START, END) == 3600.0


def _report_pause(native: dict, windows: list) -> None:
    from control_plane.attempts import report_attempt_status
    from control_plane.db import run_transaction

    report = {
        "attempt_id": native["authority"]["attempt_id"],
        "protected": True,
        "reason": "protected",
        "state": "paused" if windows and windows[-1][1] is None else "resumed",
        "pause_windows": windows,
    }
    run_transaction(
        lambda conn: report_attempt_status(
            conn,
            job_id=native["job_id"],
            host_id=native["host_id"],
            status="running",
            runtime_metadata={"automatic_resume": report},
            **native["authority"],
        )
    )


@pytest.mark.needs_db
@pytest.mark.parametrize("still_paused", [False, True])
def test_the_wallet_charges_exactly_what_the_meter_says_for_a_paused_attempt(still_paused):
    from billing import get_billing_engine
    from db import _get_pg_pool
    from tests.fixtures.native_runtime import running_instance
    from tests.test_data_layer_readiness import finish_compute
    from tests.test_gpu_slices_sum_to_the_meter import _charged_and_metered, _exact_meter_start

    owner = f"paused-bill-{uuid.uuid4().hex[:10]}"
    engine = get_billing_engine()
    engine.deposit(owner, 100)
    # 3.6/h is 0.001 CAD a second, so the paused seconds are easy to see.
    with running_instance(owner=owner, cost_per_hour=3.6, age_sec=3600) as native:
        job_id = native["job_id"]
        started = _exact_meter_start(job_id)
        windows: list = [[started + 600.0, started + 1200.0]]
        if still_paused:
            windows.append([started + 3000.0, None])
        _report_pause(native, windows)
        billed = [
            engine.bill_running_period(job_id, period_end=started + k * 300.04)["billed"]
            for k in range(1, 11)
        ]
        # The third slice falls wholly inside the pause and owes nothing new.
        assert billed[:3] == [True, True, False]
        finish_compute(native)
        assert engine.auto_billing_cycle()["errors"] == 0
        charged, metered = _charged_and_metered(job_id)
        with _get_pg_pool().connection() as conn:
            duration, completed = conn.execute(
                "SELECT duration_sec, completed_at FROM usage_meters WHERE job_id=%s",
                (job_id,),
            ).fetchone()
    paused = 600.0 + ((completed - (started + 3000.0)) if still_paused else 0.0)
    assert duration == pytest.approx(completed - started - paused, abs=0.01)
    assert metered > 0
    assert charged == metered, (
        f"slices charged {charged} micros but the meter says {metered}; provider "
        "settlement refuses any job whose charges and meter differ"
    )
