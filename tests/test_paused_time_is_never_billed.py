"""Time an attempt spends paused by Automatic Resume is never billed, by meter or wallet.

While a host restarts, its agent has saved the job and stopped the container;
the attempt stays ``running`` and its lease window bounds the pause. The agent
reports whether the job is paused; the control plane times each pause itself
and keeps the windows on the attempt (``job_attempts.pause_windows``). The rate
does not change; the paused seconds are taken out.

Provider settlement pays only when a job's wallet charges equal its terminal
meter to the micro, so the meter and every wallet slice take out exactly the
same seconds, from one function: ``billable_attempt_seconds``. That is also why
a host's own times are never used: a window it moved back into time a slice
already charged would leave the charges above the meter.
"""

from __future__ import annotations

import time
import uuid

import pytest

from control_plane.attempt_billing import billable_attempt_seconds
from control_plane.automatic_resume import (
    MAX_PAUSE_WINDOWS,
    PAUSE_LIMIT_FAILURE_CODE,
    PAUSE_LIMIT_LOG_LINE,
    RENTER_LOG_LINES,
    RESTORE_FAILED_FAILURE_CODE,
    pause_limit_reached,
    record_pause_windows,
)

START, END = 1_000_000.0, 1_003_600.0


def test_with_no_windows_an_attempt_bills_its_whole_running_time():
    assert billable_attempt_seconds(None, START, END) == END - START
    assert billable_attempt_seconds([], START, END) == END - START


def test_a_closed_window_inside_the_attempt_is_taken_out():
    assert billable_attempt_seconds([[START + 600, START + 900]], START, END) == 3300.0


def test_a_window_that_began_before_the_attempt_counts_only_from_its_start():
    assert billable_attempt_seconds([[START - 500, START + 100]], START, END) == 3500.0


def test_an_open_window_counts_until_the_end_of_the_period():
    windows = [[START + 3000, None]]
    assert billable_attempt_seconds(windows, START, END) == 3000.0
    assert billable_attempt_seconds(windows, START, START + 3300) == 3000.0


def test_overlapping_windows_are_not_taken_out_twice():
    windows = [[START + 100, START + 400], [START + 300, START + 700], [START + 700, START + 800]]
    assert billable_attempt_seconds(windows, START, END) == 2900.0


def test_billable_time_never_goes_below_zero():
    assert billable_attempt_seconds([[START - 10, END + 10]], START, END) == 0.0


def test_a_malformed_stored_list_takes_nothing_out():
    assert billable_attempt_seconds([[START + 900, START + 600]], START, END) == 3600.0
    assert billable_attempt_seconds({"pause_windows": []}, START, END) == 3600.0


# The control plane's clock, not the host's, times each window.
NOW = 2_000_000.0


def test_a_pause_starts_when_the_control_plane_hears_of_it_not_when_the_host_says():
    assert record_pause_windows(None, [[NOW - 3600, None]], NOW) == [[NOW, None]]


def test_a_repeated_pause_report_changes_nothing():
    assert record_pause_windows([[NOW, None]], [[1.0, None]], NOW + 60) == [[NOW, None]]


def test_a_pause_ends_when_the_control_plane_hears_the_job_runs_again():
    assert record_pause_windows([[NOW, None]], [[1.0, 2.0]], NOW + 60) == [[NOW, NOW + 60]]


def test_a_host_cannot_remove_or_move_a_window():
    stored = [[NOW, NOW + 60]]
    assert record_pause_windows(stored, [], NOW + 600) == stored
    assert record_pause_windows(stored, [[NOW - 900, NOW + 900]], NOW + 600) == stored


def test_a_second_pause_is_a_second_window():
    stored = [[NOW, NOW + 60]]
    reported = [[1.0, 2.0], [3.0, None]]
    assert record_pause_windows(stored, reported, NOW + 600) == [[NOW, NOW + 60], [NOW + 600, None]]


def test_a_host_that_does_not_know_it_paused_is_running_again():
    # The response to its pause report was lost, so the host gave up the pause.
    assert record_pause_windows([[NOW, None]], [], NOW + 5) == [[NOW, NOW + 5]]


def test_a_pause_past_the_limit_is_never_opened_and_ends_the_run_instead():
    full = [[NOW + i, NOW + i] for i in range(MAX_PAUSE_WINDOWS)]
    assert pause_limit_reached(full, [[1.0, None]])
    assert record_pause_windows(full, [[1.0, None]], NOW + 900) == full


def test_the_last_pause_inside_the_limit_is_allowed_and_closing_one_never_ends_a_run():
    almost = [[NOW + i, NOW + i] for i in range(MAX_PAUSE_WINDOWS - 1)]
    assert not pause_limit_reached(almost, [[1.0, None]])
    full_and_open = [*almost, [NOW + 900, None]]
    assert not pause_limit_reached(full_and_open, [[1.0, 2.0]]), "a return is never a failure"
    assert not pause_limit_reached(full_and_open, [[1.0, None]]), "a repeat of the open pause"


def test_a_window_never_ends_before_it_started():
    assert record_pause_windows([[NOW, None]], [], NOW - 1) == [[NOW, NOW]]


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
    from psycopg.types.json import Jsonb

    from billing import get_billing_engine
    from db import _get_pg_pool
    from tests.fixtures.native_runtime import running_instance
    from tests.test_data_layer_readiness import finish_compute
    from tests.test_gpu_slices_sum_to_the_meter import _charged_and_metered, _exact_meter_start

    owner = f"paused-bill-{uuid.uuid4().hex[:10]}"
    engine = get_billing_engine()
    engine.deposit(owner, 100)
    # 3.6/h is 0.001 CAD a second, so the paused seconds are easy to see.
    with running_instance(owner=owner, rate_cad=3.6, age_sec=3600) as native:
        job_id = native["job_id"]
        started = _exact_meter_start(job_id)
        windows: list = [[started + 600.0, started + 1200.0]]
        if still_paused:
            windows.append([started + 3000.0, None])
        # Windows the control plane timed an hour ago, as a report then would
        # have left them. Then the job's stored report names another attempt
        # with no pauses, as a later attempt's first report does: the attempt's
        # bill must not change.
        with _get_pg_pool().connection() as conn:
            conn.execute(
                "UPDATE job_attempts SET pause_windows=%s WHERE attempt_id=%s",
                (Jsonb(windows), native["authority"]["attempt_id"]),
            )
            later = {
                "attempt_id": str(uuid.uuid4()),
                "protected": False,
                "reason": "off",
                "state": "running",
                "pause_windows": [],
            }
            conn.execute(
                "UPDATE jobs SET payload=payload||%s WHERE job_id=%s",
                (Jsonb({"automatic_resume": later}), job_id),
            )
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


@pytest.mark.needs_db
def test_a_report_leaves_the_control_planes_windows_on_the_attempt():
    from db import _get_pg_pool
    from tests.fixtures.native_runtime import running_instance

    with running_instance(age_sec=7200) as native:
        attempt_id = native["authority"]["attempt_id"]
        before = time.time()
        # Backdated an hour by the host: the control plane uses its own clock.
        _report_pause(native, [[before - 3600, None]])
        heard = time.time()
        _report_pause(native, [[before - 3600, before - 3000]])
        # A later report that drops the window changes nothing.
        _report_pause(native, [])
        with _get_pg_pool().connection() as conn:
            stored, report = conn.execute(
                "SELECT a.pause_windows, j.payload->'automatic_resume' FROM job_attempts a "
                "JOIN jobs j ON j.job_id=a.job_id WHERE a.attempt_id=%s",
                (attempt_id,),
            ).fetchone()
    assert len(stored) == 1
    start, end = stored[0]
    assert before - 1 <= start <= heard + 1, "the pause starts when the control plane heard"
    assert start <= end <= time.time() + 1
    assert report["pause_windows"] == stored, "the renter sees the windows billing uses"


@pytest.mark.needs_db
def test_a_run_paused_past_the_limit_ends_as_a_host_failure_and_the_pause_is_not_billed():
    """The 51st pause is not billed: the run ends as its host's failure, at that moment.

    It ends the way a run whose host stopped answering ends: the lease expires
    now, the attempt is ``lost``, billing stops at its last renewal, the job
    ends ``failed`` instead of going back in the queue, and the worker is
    answered as a fenced worker so it stops the container. The renter's log
    says what happened.
    """
    import json

    from fastapi.testclient import TestClient
    from psycopg.types.json import Jsonb

    from api import app
    from db import _get_pg_pool
    from tests.fixtures.native_runtime import running_instance

    with running_instance(age_sec=3600) as native:
        attempt_id = native["authority"]["attempt_id"]
        job_id = native["job_id"]
        past = time.time() - 3000
        full = [[past + i, past + i + 1] for i in range(MAX_PAUSE_WINDOWS)]
        with _get_pg_pool().connection() as conn:
            conn.execute(
                "UPDATE job_attempts SET pause_windows=%s WHERE attempt_id=%s",
                (Jsonb(full), attempt_id),
            )
        heard_from = time.time()
        body = {
            "job_id": job_id,
            "host_id": native["host_id"],
            **native["authority"],
            "status": "running",
            "runtime_metadata": {
                "automatic_resume": {
                    "attempt_id": attempt_id,
                    "protected": True,
                    "reason": "protected",
                    "state": "paused",
                    "pause_windows": [*full[1:], [time.time(), None]],
                }
            },
        }
        response = TestClient(app).post(
            "/agent/v2/attempts/status",
            content=json.dumps(body),
            headers={"Content-Type": "application/json"},
        )
        heard_until = time.time()
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "fencing_violation"
        assert response.json()["error"]["details"]["reason"] == PAUSE_LIMIT_FAILURE_CODE
        with _get_pg_pool().connection() as conn:
            status, code, windows, ended, held = conn.execute(
                "SELECT status, failure_code, pause_windows, EXTRACT(EPOCH FROM ended_at), "
                "failure_details->>'awaiting_stop_evidence' FROM job_attempts "
                "WHERE attempt_id=%s",
                (attempt_id,),
            ).fetchone()
            lease_end = conn.execute(
                "SELECT EXTRACT(EPOCH FROM expires_at), status FROM placement_leases "
                "WHERE attempt_id=%s",
                (attempt_id,),
            ).fetchone()
            job_status, active = conn.execute(
                "SELECT status, active_attempt_id FROM jobs WHERE job_id=%s", (job_id,)
            ).fetchone()
            lines = [
                r[0]
                for r in conn.execute(
                    "SELECT line FROM job_logs WHERE job_id=%s", (job_id,)
                ).fetchall()
            ]
            conn.execute("DELETE FROM job_logs WHERE job_id=%s", (job_id,))
    assert (status, code) == ("lost", PAUSE_LIMIT_FAILURE_CODE)
    assert windows == full, "no 51st window: nothing past the limit is paused"
    assert held == "true", "its GPU stays held until the stop is proven, as for any lost run"
    assert heard_from - 1 <= float(lease_end[0]) <= heard_until + 1
    assert lease_end[1] == "expired"
    assert float(ended) >= float(lease_end[0]), "billing stops where the lease ended"
    assert active is None and job_status == "failed", "a host failure is never requeued"
    assert PAUSE_LIMIT_LOG_LINE[1] in lines


@pytest.mark.needs_db
@pytest.mark.parametrize("agent", ["2.6.2", "2.6.1"])
def test_a_run_its_machine_could_not_continue_ends_as_a_host_failure_billed_to_the_pause(agent):
    """A failed restore ends the run as its host's failure; nothing from the pause on is billed.

    An agent from 2.6.2 reports the job still paused and never starts it
    again. An older one has already started it again from the beginning and
    reports the pause closed. Either way the control plane keeps its own
    window open, so the attempt bills only to where the pause began, ends
    ``lost``, and the worker is answered as a fenced worker so it stops the
    container.
    """
    import json

    from fastapi.testclient import TestClient
    from psycopg.types.json import Jsonb

    from api import app
    from control_plane.attempt_billing import billable_end_sql
    from db import _get_pg_pool
    from tests.fixtures.native_runtime import running_instance

    with running_instance(age_sec=3600) as native:
        attempt_id = native["authority"]["attempt_id"]
        job_id = native["job_id"]
        paused_at = time.time() - 1200  # the control plane heard the pause then
        with _get_pg_pool().connection() as conn:
            conn.execute(
                "UPDATE job_attempts SET pause_windows=%s WHERE attempt_id=%s",
                (Jsonb([[paused_at, None]]), attempt_id),
            )
        host_t = time.time() - 1300
        reported = [[host_t, None]] if agent == "2.6.2" else [[host_t, host_t + 60]]
        body = {
            "job_id": job_id,
            "host_id": native["host_id"],
            **native["authority"],
            "status": "running",
            "runtime_metadata": {
                "automatic_resume": {
                    "attempt_id": attempt_id,
                    "protected": False,
                    "reason": "restore_failed",
                    "state": "restore_failed",
                    "pause_windows": reported,
                }
            },
        }
        response = TestClient(app).post(
            "/agent/v2/attempts/status",
            content=json.dumps(body),
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "fencing_violation"
        assert response.json()["error"]["details"]["reason"] == RESTORE_FAILED_FAILURE_CODE
        with _get_pg_pool().connection() as conn:
            status, code, windows, started, billed_to, held = conn.execute(
                "SELECT a.status, a.failure_code, a.pause_windows, "
                "EXTRACT(EPOCH FROM a.started_at)::float8, "
                f"{billable_end_sql('a')}, "
                "a.failure_details->>'awaiting_stop_evidence' "
                "FROM job_attempts a WHERE a.attempt_id=%s",
                (attempt_id,),
            ).fetchone()
            job_status, active, stored = conn.execute(
                "SELECT status, active_attempt_id, payload->'automatic_resume' FROM jobs "
                "WHERE job_id=%s",
                (job_id,),
            ).fetchone()
            lines = [
                r[0]
                for r in conn.execute(
                    "SELECT line FROM job_logs WHERE job_id=%s", (job_id,)
                ).fetchall()
            ]
            conn.execute("DELETE FROM job_logs WHERE job_id=%s", (job_id,))
    assert (status, code) == ("lost", RESTORE_FAILED_FAILURE_CODE)
    assert windows == [[paused_at, None]], "the host's report never closes the pause"
    assert held == "true", "its GPU stays held until the stop is proven, as for any lost run"
    assert billed_to > paused_at
    assert billable_attempt_seconds(windows, started, billed_to) == pytest.approx(
        paused_at - started, abs=0.01
    ), "nothing from the pause on is billed"
    assert active is None and job_status == "failed", "a host failure is never requeued"
    assert stored["state"] == "restore_failed" and stored["pause_windows"] == windows
    assert RENTER_LOG_LINES["restore_failed"][1] in lines
