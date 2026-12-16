"""An Automatic Resume report is checked, stored, and told to the renter once per change.

The agent sends ``automatic_resume`` as runtime metadata on
``POST /agent/v2/attempts/status``: whether the job is protected and why, where
it is in the pause/restore cycle, and the windows it was paused. The control
plane refuses a report that breaks the shape (unknown reason or state, more than
50 windows, a window that ends before it starts, an open window that is not the
last, another attempt's id), merges a good one into ``jobs.payload`` with the
pause windows the control plane timed itself, and on a change of state appends
one outbox event and writes one plain line to the renter's instance log. A
report that the job could not continue ends the run as a host failure. The
instance response carries ``resume_protection``.
"""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from api import app
from control_plane.automatic_resume import (
    EVENT_TYPES,
    MAX_PAUSE_WINDOWS,
    PROTECTION_MESSAGES,
    PAUSE_LIMIT_LOG_LINE,
    REASONS,
    RENTER_LOG_LINES,
    restart_window_minutes,
    validate_automatic_resume,
)
from db import _get_pg_pool
from routes.instances import _enrich_instance
from tests.fixtures.native_runtime import running_instance

client = TestClient(app)

STATUS = "/agent/v2/attempts/status"
ATTEMPT = "00000000-0000-4000-8000-000000000001"


def _report(attempt_id: str, **overrides) -> dict:
    return {
        "attempt_id": attempt_id,
        "protected": True,
        "reason": "protected",
        "state": "running",
        "pause_windows": [],
        **overrides,
    }


def _post(native: dict, report: dict):
    body = {
        "job_id": native["job_id"],
        "host_id": native["host_id"],
        **native["authority"],
        "status": "running",
        "runtime_metadata": {"automatic_resume": report},
    }
    # Encoded here, not by the client, so a non-finite number reaches the server
    # as Python's json writes it ("Infinity"), which the server's parser accepts.
    return client.post(
        STATUS, content=json.dumps(body), headers={"Content-Type": "application/json"}
    )


def _told(job_id: str) -> tuple[list[tuple[str, dict]], list[tuple[str, str]]]:
    with _get_pg_pool().connection() as conn:
        events = conn.execute(
            "SELECT event_type, payload FROM outbox_events WHERE aggregate_id=%s "
            "AND event_type LIKE 'job.v1.automatic_resume_%%' ORDER BY created_at, event_id",
            (job_id,),
        ).fetchall()
        lines = conn.execute(
            "SELECT level, line FROM job_logs WHERE job_id=%s AND line = ANY(%s) ORDER BY ts, id",
            (job_id, [line for _level, line in RENTER_LOG_LINES.values()]),
        ).fetchall()
    return [(e[0], e[1]) for e in events], [(r[0], r[1]) for r in lines]


@pytest.mark.needs_db
def test_each_change_of_state_is_told_once_and_a_repeat_is_not():
    from routes.instances import _job_log_buffers

    with running_instance() as native:
        job_id, attempt_id = native["job_id"], native["authority"]["attempt_id"]
        try:
            _tell_each_change(native, job_id, attempt_id, _job_log_buffers)
        finally:
            with _get_pg_pool().connection() as conn:
                conn.execute("DELETE FROM job_logs WHERE job_id=%s", (job_id,))


def _tell_each_change(native: dict, job_id: str, attempt_id: str, live_buffers) -> None:
    """Pause, repeat the pause, resume, pause again, then fail to restore."""
    from control_plane.automatic_resume import RESTORE_FAILED_FAILURE_CODE

    t = time.time() - 600  # the host's times; the control plane keeps its own
    heard_from = time.time()
    assert _post(native, _report(attempt_id)).status_code == 200
    paused = _report(attempt_id, state="paused", pause_windows=[[t, None]])
    for _ in range(2):
        response = _post(native, paused)
        assert response.status_code == 200, response.text
    resumed = _report(attempt_id, state="resumed", pause_windows=[[t, t + 60]])
    assert _post(native, resumed).status_code == 200
    again = _report(attempt_id, state="paused", pause_windows=[[t, t + 60], [t + 120, None]])
    assert _post(native, again).status_code == 200
    # As an agent before 2.6.2 reports it: the last window closed, because it
    # had already started the job again from the beginning.
    failed = _report(
        attempt_id,
        protected=False,
        reason="restore_failed",
        state="restore_failed",
        pause_windows=[[t, t + 60], [t + 120, t + 180]],
    )
    response = _post(native, failed)
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "fencing_violation", "the worker stops it"
    assert response.json()["error"]["details"]["reason"] == RESTORE_FAILED_FAILURE_CODE

    heard_until = time.time()

    with _get_pg_pool().connection() as conn:
        windows, status, code = conn.execute(
            "SELECT pause_windows, status, failure_code FROM job_attempts WHERE attempt_id=%s",
            (attempt_id,),
        ).fetchone()
    assert (status, code) == ("lost", RESTORE_FAILED_FAILURE_CODE), "a host failure"
    assert len(windows) == 2, "two pauses, each timed by the control plane"
    assert windows[1][1] is None, "the last pause never closes: nothing after it is billed"
    flat = [moment for window in windows for moment in window if moment is not None]
    assert flat == sorted(flat) and heard_from - 1 <= flat[0] and flat[-1] <= heard_until + 1

    events, lines = _told(job_id)
    assert [e[0] for e in events] == [
        "job.v1.automatic_resume_paused",
        "job.v1.automatic_resume_resumed",
        "job.v1.automatic_resume_paused",
        "job.v1.automatic_resume_failed",
    ]
    assert events[0][1] == {
        "attempt_id": attempt_id,
        "reason": "protected",
        "last_window": [windows[0][0], None],
    }
    assert events[3][1] == {
        "attempt_id": attempt_id,
        "reason": "restore_failed",
        "last_window": windows[1],
    }
    assert lines == [
        RENTER_LOG_LINES["paused"],
        RENTER_LOG_LINES["resumed"],
        RENTER_LOG_LINES["paused"],
        RENTER_LOG_LINES["restore_failed"],
    ]
    resume_lines = {line for _level, line in RENTER_LOG_LINES.values()}
    live = [e["line"] for e in live_buffers.get(job_id, []) if e["line"] in resume_lines]
    assert live == [line for _level, line in lines], "open viewers hear each line too"

    with _get_pg_pool().connection() as conn:
        stored = conn.execute(
            "SELECT payload->'automatic_resume' FROM jobs WHERE job_id=%s", (job_id,)
        ).fetchone()[0]
    assert stored == {**failed, "pause_windows": windows}


@pytest.mark.needs_db
@pytest.mark.parametrize(
    "change",
    [
        {"reason": "maybe"},
        {"state": "sleeping"},
        {"protected": "yes"},
        {"pause_windows": [[1.0, 2.0]] * (MAX_PAUSE_WINDOWS + 1)},
        {"pause_windows": [[10.0, None], [20.0, 30.0]]},
        {"pause_windows": [[20.0, 10.0]]},
        {"pause_windows": [[0.0, 10.0]]},
        {"pause_windows": [[True, None]]},
        {"pause_windows": [[float("inf"), None]]},
        {"pause_windows": [[10.0]]},
        {"extra": 1},
    ],
)
def test_a_report_that_breaks_the_shape_is_refused(change):
    with running_instance() as native:
        response = _post(native, _report(native["authority"]["attempt_id"], **change))
        assert response.status_code == 422, response.text


@pytest.mark.needs_db
def test_a_report_naming_another_attempt_is_refused():
    with running_instance() as native:
        response = _post(native, _report(ATTEMPT))
        assert response.status_code == 400, response.text
        assert response.json()["error"]["code"] == "invalid_runtime_metadata"
        with _get_pg_pool().connection() as conn:
            stored = conn.execute(
                "SELECT payload->'automatic_resume' FROM jobs WHERE job_id=%s",
                (native["job_id"],),
            ).fetchone()[0]
        assert stored is None


def test_the_control_plane_checks_the_attempt_id_itself():
    """report_attempt_status is called without the route too, so it checks again."""
    good = _report(ATTEMPT, state="paused", pause_windows=[[5, None]])
    assert validate_automatic_resume(good, attempt_id=ATTEMPT.upper())["attempt_id"] == ATTEMPT
    with pytest.raises(ValueError):
        validate_automatic_resume(good, attempt_id="00000000-0000-4000-8000-000000000002")


def test_the_instance_shows_protection_only_for_its_newest_attempt():
    report = _report(ATTEMPT)
    current = {"job_id": "j1", "status": "running", "automatic_resume": report}
    _enrich_instance(current, {}, billed={}, attempts={"j1": ATTEMPT})
    minutes = restart_window_minutes()
    assert current["resume_protection"] == {
        "protected": True,
        "reason": "protected",
        "message": PROTECTION_MESSAGES["protected"].replace("{minutes}", str(minutes)),
        "restart_window_minutes": minutes,
    }
    stale = {"job_id": "j1", "status": "running", "automatic_resume": report}
    _enrich_instance(stale, {}, billed={}, attempts={"j1": "another-attempt"})
    assert stale["resume_protection"] == {
        "protected": False,
        "reason": "off",
        "message": PROTECTION_MESSAGES["off"],
    }


def test_an_instance_with_no_report_is_not_protected():
    j = {"job_id": "j1", "status": "running"}
    _enrich_instance(j, {}, billed={}, attempts={})
    assert j["resume_protection"]["protected"] is False
    assert j["resume_protection"]["reason"] == "off"


def test_the_live_estimate_leaves_out_paused_time():
    started = 1_000_000.0
    report = _report(ATTEMPT, state="resumed", pause_windows=[[started + 600, started + 1200]])
    j = {
        "job_id": "j1",
        "status": "running",
        "started_at": started,
        "elapsed_sec": 3600.0,
        "rate_per_hour_cad": 3.6,
        "automatic_resume": report,
    }
    _enrich_instance(j, {}, billed={}, attempts={"j1": ATTEMPT})
    assert j["cost_cad"] == 3.0
    assert j["elapsed_sec"] == 3600.0, "elapsed time is still wall-clock time"


def test_an_attempt_lookup_that_fails_keeps_the_stored_report_and_its_pauses(monkeypatch):
    import routes.instances as instances

    class Unreachable:
        def connection(self):
            raise OSError("database unreachable")

    monkeypatch.setattr("db._get_pg_pool", lambda: Unreachable())
    assert instances._latest_attempts(["j1"]) == {"j1": instances._ATTEMPT_UNKNOWN}
    started = 1_000_000.0
    report = _report(ATTEMPT, state="resumed", pause_windows=[[started + 600, started + 1200]])
    j = {
        "job_id": "j1",
        "status": "running",
        "started_at": started,
        "elapsed_sec": 3600.0,
        "rate_per_hour_cad": 3.6,
        "automatic_resume": report,
    }
    _enrich_instance(j, {}, billed={}, attempts=instances._latest_attempts(["j1"]))
    assert j["resume_protection"]["protected"] is True
    assert j["cost_cad"] == 3.0


def test_the_protected_sentence_names_the_restart_window_from_the_lease_setting(monkeypatch):
    """The window is the run's lease, one setting, so the sentence can never promise more."""
    from control_plane.automatic_resume import resume_protection
    from control_plane.scheduler.config import SchedulerConfig

    monkeypatch.delenv("XCELSIOR_SCHEDULER_LEASE_RENEWAL_TTL_SEC", raising=False)
    assert restart_window_minutes() * 60 == SchedulerConfig.from_env().lease_renewal_ttl_sec
    monkeypatch.setenv("XCELSIOR_SCHEDULER_LEASE_RENEWAL_TTL_SEC", "659")
    protection = resume_protection(_report(ATTEMPT))
    assert protection["restart_window_minutes"] == 10, "rounded down, never up"
    assert "within 10 minutes, the run ends as a host failure" in protection["message"]
    assert "not billed" in protection["message"]
    assert "{minutes}" in PROTECTION_MESSAGES["protected"], "the number is never copied in"


def test_every_reason_has_one_renter_message_and_every_event_is_registered():
    from analytics.contracts import CONTRACTS

    assert set(PROTECTION_MESSAGES) == REASONS
    registered = {c.event_type for c in CONTRACTS}
    assert set(EVENT_TYPES.values()) <= registered
    lines = [*(l for _lvl, l in RENTER_LOG_LINES.values()), PAUSE_LIMIT_LOG_LINE[1]]
    for message in [*PROTECTION_MESSAGES.values(), *lines]:
        assert "—" not in message and "–" not in message, message


def test_the_agent_and_the_control_plane_name_the_same_reasons():
    """The agent ships separately and keeps its own copy; this fails on drift."""
    import criu_hosts

    assert criu_hosts.RESUME_REASONS == REASONS


def test_the_dashboard_says_what_the_api_says_about_protection_in_both_languages():
    import json
    import re
    from pathlib import Path

    i18n = Path(__file__).resolve().parents[1] / "api" / "frontend" / "src" / "lib" / "i18n"
    entry = re.compile(r'^\s*"dash\.instances\.resume_([a-z_]+)":\s*(".*"),\s*$', re.M)
    for name in ("en.ts", "en-dashboard.ts", "fr.ts", "fr-dashboard.ts"):
        found = {k: json.loads(v) for k, v in entry.findall((i18n / name).read_text())}
        assert set(found) - {"title"} == set(PROTECTION_MESSAGES), name
        if name.startswith("en"):
            assert {k: found[k] for k in PROTECTION_MESSAGES} == PROTECTION_MESSAGES, name


@pytest.mark.needs_db
def test_each_finished_pause_counts_against_the_machines_uptime():
    """A restart too short for the health check to notice is still downtime.

    Each pause the control plane closes is logged in ``sla_downtime``, so a
    ``docker.service`` stop or a quick reboot counts against the machine like
    any other outage, and overlap with what the health check saw is counted once.
    """
    from sla import AUTOMATIC_RESUME_PAUSE, get_sla_engine

    with running_instance() as native:
        host_id, attempt_id = native["host_id"], native["authority"]["attempt_id"]
        t = time.time()
        assert (
            _post(
                native, _report(attempt_id, state="paused", pause_windows=[[t, None]])
            ).status_code
            == 200
        )
        with _get_pg_pool().connection() as conn:
            assert (
                conn.execute(
                    "SELECT count(*) FROM sla_downtime WHERE host_id=%s", (host_id,)
                ).fetchone()[0]
                == 0
            ), "an open pause is not logged until it ends"
        resumed = _report(attempt_id, state="resumed", pause_windows=[[t, t + 60]])
        assert _post(native, resumed).status_code == 200
        assert _post(native, resumed).status_code == 200, "a repeat logs nothing more"
        with _get_pg_pool().connection() as conn:
            window = conn.execute(
                "SELECT pause_windows->0 FROM job_attempts WHERE attempt_id=%s", (attempt_id,)
            ).fetchone()[0]
            rows = conn.execute(
                "SELECT start_ts, end_ts, reason, resolved FROM sla_downtime WHERE host_id=%s",
                (host_id,),
            ).fetchall()
            assert [tuple(r) for r in rows] == [
                (window[0], window[1], AUTOMATIC_RESUME_PAUSE, 1)
            ], "the window billing took out, as the host's downtime"
            # The health check saw part of the same outage: counted once.
            conn.execute(
                "INSERT INTO sla_downtime (host_id, start_ts, end_ts, reason, resolved, created_at) "
                "VALUES (%s, %s, %s, 'heartbeat_miss', 1, %s)",
                (host_id, window[0], window[1], window[1]),
            )
        uptime = get_sla_engine().get_host_uptime_pct(host_id, window_sec=86400)
        assert uptime == pytest.approx(100.0 * (1 - (window[1] - window[0]) / 86400), abs=1e-6)
        with _get_pg_pool().connection() as conn:
            conn.execute("DELETE FROM sla_downtime WHERE host_id=%s", (host_id,))
