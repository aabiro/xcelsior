"""A resource-abuse suspend is never billed: the bill covers the seconds before it and after the resume.

The definitive billing rules (What can go wrong, Decided December 13): a
resource-abuse suspend is the same family as a host failure, so billing covers
the seconds between the start and the suspend and never the suspended gap.
Periodic billing skipped a suspended run, but every slice bills its attempt
cumulatively from the start, so the first slice after a resume charged the whole
gap and the meter counted it too. The control plane now keeps each suspend as a
window on the attempt (``job_attempts.suspend_windows``), timed by its own
clock, and the slices and the meter take those seconds out.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from control_plane.attempt_billing import billable_attempt_seconds, record_suspend_windows

NOW = 2_000_000.0


def test_a_suspend_opens_a_window_when_the_control_plane_hears_of_it():
    assert record_suspend_windows(None, True, NOW) == [[NOW, None]]


def test_a_repeated_suspend_report_changes_nothing():
    assert record_suspend_windows([[NOW, None]], True, NOW + 60) == [[NOW, None]]


def test_the_window_closes_when_the_control_plane_hears_the_run_is_back():
    assert record_suspend_windows([[NOW, None]], False, NOW + 1200) == [[NOW, NOW + 1200]]


def test_a_report_that_is_not_a_suspend_opens_nothing():
    assert record_suspend_windows(None, False, NOW) == []


def test_no_suspend_is_billed_however_many_came_before():
    many = [[NOW + i, NOW + i + 1] for i in range(0, 200, 2)]
    windows = record_suspend_windows(many, True, NOW + 900)
    assert windows == [*many, [NOW + 900, None]]
    end = NOW + 1000
    assert billable_attempt_seconds(None, NOW, end, windows) == (end - NOW) - len(many) - 100


def test_a_suspend_and_a_pause_that_overlap_are_taken_out_once():
    start, end = NOW, NOW + 3600
    pauses = [[NOW + 600, NOW + 1200]]
    suspends = [[NOW + 900, NOW + 1800]]
    assert billable_attempt_seconds(pauses, start, end, suspends) == 3600 - 1200


def test_a_run_terminated_while_suspended_bills_nothing_after_the_suspend():
    assert billable_attempt_seconds(None, NOW, NOW + 3600, [[NOW + 600, None]]) == 600


def _report(native: dict, rung: str, **evidence) -> dict:
    import mining_review

    return mining_review.record_episode(
        host_id=native["host_id"],
        job_id=native["job_id"],
        container_name="xcl-suspend-test",
        rung=rung,
        confidence=0.9,
        evidence={"signals": [{"family": "S1", "detail": "test"}], **evidence},
    )


def _cleanup_episode(job_id: str, owner: str) -> None:
    from db import _get_pg_pool

    with _get_pg_pool().connection() as conn:
        conn.execute("DELETE FROM state WHERE namespace LIKE %s", (f"security.%{owner}%",))
        conn.execute("DELETE FROM state WHERE namespace LIKE %s", (f"security.%{job_id}%",))


@pytest.mark.needs_db
def test_a_run_suspended_for_1200_seconds_is_billed_2400_of_its_3600_seconds(monkeypatch):
    import mining_review
    from billing import get_billing_engine
    from db import _get_pg_pool
    from tests.fixtures.native_runtime import running_instance
    from tests.test_data_layer_readiness import finish_compute
    from tests.test_gpu_slices_sum_to_the_meter import _charged_and_metered, _exact_meter_start

    owner = f"suspend-bill-{uuid.uuid4().hex[:10]}"
    engine = get_billing_engine()
    engine.deposit(owner, 100)
    monkeypatch.setattr(mining_review, "_emit", lambda *_args: None)
    # 3.6/h is 1,000 micros a second, so the billed seconds read off the total.
    with running_instance(owner=owner, cost_per_hour=3.6, age_sec=3700) as native:
        job_id = native["job_id"]
        attempt_id = native["authority"]["attempt_id"]
        started = _exact_meter_start(job_id)
        try:
            # Suspended 600 s in, resumed 1200 s later, by the control plane's
            # clock. The host claims it suspended at the start: ignored.
            monkeypatch.setattr(mining_review, "time", SimpleNamespace(time=lambda: started + 600))
            assert _report(native, "suspend", suspended_at=started)["ok"]
            monkeypatch.setattr(mining_review, "time", SimpleNamespace(time=lambda: started + 1800))
            assert _report(native, "throttle", resumed_at=started + 1800.0)["ok"]
            monkeypatch.undo()

            with _get_pg_pool().connection() as conn:
                windows = conn.execute(
                    "SELECT suspend_windows FROM job_attempts WHERE attempt_id=%s", (attempt_id,)
                ).fetchone()[0]
            assert windows == [[started + 600.0, started + 1800.0]]

            for period_end in (started + 2700.0, started + 3600.0):
                assert engine.bill_running_period(job_id, period_end=period_end)["billed"]
            with _get_pg_pool().connection() as conn:
                rows = conn.execute(
                    "SELECT attempt_id::text, amount_micros FROM billing_cycles "
                    "WHERE job_id=%s AND resource_type='gpu' AND status='charged'",
                    (job_id,),
                ).fetchall()
            total = sum(micros for _attempt, micros in rows)
            assert {attempt for attempt, _micros in rows} == {str(attempt_id)}
            assert total == 2400 * 1000, (
                f"charged {total} micros for an hour with a 1200 s suspend; the rules bill "
                "2400 s of rate (2,400,000 micros), never the suspended gap (3,600,000)"
            )

            # The meter takes out the same seconds, so settlement accepts the job.
            finish_compute(native)
            assert engine.auto_billing_cycle()["errors"] == 0
            charged, metered = _charged_and_metered(job_id)
            assert charged == metered
        finally:
            _cleanup_episode(job_id, owner)


@pytest.mark.needs_db
def test_an_attempt_that_owes_less_than_it_paid_is_refused_not_clamped():
    from psycopg.types.json import Jsonb

    from billing import BillingInvariantError, get_billing_engine
    from db import _get_pg_pool
    from tests.fixtures.native_runtime import running_instance
    from tests.test_gpu_slices_sum_to_the_meter import _exact_meter_start

    owner = f"suspend-refuse-{uuid.uuid4().hex[:10]}"
    engine = get_billing_engine()
    engine.deposit(owner, 100)
    with running_instance(owner=owner, cost_per_hour=3.6, age_sec=3700) as native:
        job_id = native["job_id"]
        started = _exact_meter_start(job_id)
        assert engine.bill_running_period(job_id, period_end=started + 1800.0)["billed"]
        # A window written into seconds already charged, as no control-plane
        # writer does: the attempt now owes less than it paid.
        with _get_pg_pool().connection() as conn:
            conn.execute(
                "UPDATE job_attempts SET suspend_windows=%s WHERE attempt_id=%s",
                (Jsonb([[started + 100.0, started + 1000.0]]), native["authority"]["attempt_id"]),
            )
        with pytest.raises(BillingInvariantError, match="owes .* but has paid"):
            engine.bill_running_period(job_id, period_end=started + 2400.0)
