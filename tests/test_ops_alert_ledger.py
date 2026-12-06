"""The alert ledger keeps every alert episode until someone says what it was.

Before it, an alert reached Telegram or the daily digest and was gone: nothing
recorded which alerts anyone had looked at, so the next person (or agent) had
no queue to start from, and a pattern of alerts nobody acted on stayed
invisible. These tests drive `control_plane.ops_alerts` against the real
PostgreSQL schema (migration 177) with Alertmanager's own JSON shapes, each
inside a transaction that is rolled back.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

from control_plane import ops_alerts  # noqa: E402

try:
    from db import _get_pg_pool

    with _get_pg_pool().connection() as _probe:
        _probe.execute("SELECT 1")
except Exception as _exc:  # pragma: no cover - no database in this environment
    pytestmark = pytest.mark.skip(f"no control-plane database: {_exc}")

T0 = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def conn():
    with _get_pg_pool().connection() as connection:
        # Rows other runs left would be ended by every sync below, and the
        # scheduler's tests commit theirs (job_failed): on a database the full
        # suite has run against, those showed up here. Rolled back below.
        connection.execute("DELETE FROM ops_alerts")
        try:
            yield connection
        finally:
            connection.rollback()


def _am(name, *, at=T0, severity="warning", inhibited_by=(), silenced_by=(), **labels):
    """One alert as Alertmanager's /api/v2/alerts returns it."""
    labels = {"alertname": name, "severity": severity, **labels}
    fingerprint = uuid.uuid5(uuid.NAMESPACE_URL, repr(sorted(labels.items()))).hex[:16]
    return {
        "fingerprint": fingerprint,
        "labels": labels,
        "annotations": {"summary": f"{name} summary", "description": f"{name} description"},
        # Go writes nanoseconds; Python reads six digits.
        "startsAt": at.strftime("%Y-%m-%dT%H:%M:%S.123456789Z"),
        "status": {
            "state": "suppressed" if inhibited_by or silenced_by else "active",
            "inhibitedBy": list(inhibited_by),
            "silencedBy": list(silenced_by),
        },
    }


def _rows(conn):
    return {row["alertname"]: row for row in ops_alerts.list_alerts(conn, view="all", limit=1000)}


def test_each_alert_is_one_episode_from_start_to_end(conn):
    disk = _am("TowerDiskHigh", instance="tower")
    ops_alerts.sync_alertmanager(conn, [disk], T0 + timedelta(minutes=1))
    ops_alerts.sync_alertmanager(conn, [disk], T0 + timedelta(minutes=2))
    (row,) = _rows(conn).values()
    assert row["triage_state"] == "untriaged" and row["ended_at"] is None
    assert row["last_seen_at"].startswith("2026-12-06T12:02")
    assert row["started_at"].startswith("2026-12-06T12:00:00.123456")
    assert row["summary"] == "TowerDiskHigh summary" and row["labels"]["instance"] == "tower"

    counts = ops_alerts.sync_alertmanager(conn, [], T0 + timedelta(minutes=3))
    assert counts == {"held": 0, "ended": 1}
    assert _rows(conn)["TowerDiskHigh"]["ended_at"].startswith("2026-12-06T12:03")

    # Alertmanager restarted and Prometheus re-sent the same episode: reopened, not doubled.
    ops_alerts.sync_alertmanager(conn, [disk], T0 + timedelta(minutes=4))
    assert len(ops_alerts.list_alerts(conn, view="all")) == 1
    assert _rows(conn)["TowerDiskHigh"]["ended_at"] is None

    # It fires again later: a new episode, back in the queue.
    ops_alerts.sync_alertmanager(conn, [], T0 + timedelta(minutes=5))
    again = _am("TowerDiskHigh", at=T0 + timedelta(hours=2), instance="tower")
    ops_alerts.sync_alertmanager(conn, [again], T0 + timedelta(hours=2, minutes=1))
    assert [a["ended_at"] is None for a in ops_alerts.list_alerts(conn, view="all")] == [
        True,
        False,
    ]


def test_an_inhibited_alert_is_explained_by_the_alert_that_inhibits_it(conn):
    down = _am("TowerHostDown", severity="critical", host="tower")
    exporter = _am("TowerGPUExporterDown", host="tower", inhibited_by=[down["fingerprint"]])
    ops_alerts.sync_alertmanager(conn, [down, exporter], T0 + timedelta(minutes=1))
    rows = _rows(conn)
    assert rows["TowerHostDown"]["triage_state"] == "untriaged"
    assert rows["TowerGPUExporterDown"]["triage_state"] == "explained"
    assert rows["TowerGPUExporterDown"]["triage_note"] == "inhibited by TowerHostDown"
    assert rows["TowerGPUExporterDown"]["triaged_by"] == ops_alerts.LEDGER
    assert rows["TowerGPUExporterDown"]["explained_by"] == rows["TowerHostDown"]["alert_id"]
    queue = ops_alerts.list_alerts(conn)
    assert [a["alertname"] for a in queue] == ["TowerHostDown"], "one outage, one item"

    # The host came back but the exporter stayed down: that is news of its own.
    exporter["status"] = {"state": "active", "inhibitedBy": [], "silencedBy": []}
    ops_alerts.sync_alertmanager(conn, [exporter], T0 + timedelta(minutes=30))
    rows = _rows(conn)
    assert rows["TowerGPUExporterDown"]["triage_state"] == "untriaged"
    assert rows["TowerGPUExporterDown"]["explained_by"] is None
    assert rows["TowerHostDown"]["ended_at"] is not None


def test_a_silence_marks_an_alert_expected_and_a_persons_triage_is_never_overwritten(conn):
    reboot = _am("TowerRebooted", host="tower", silenced_by=["5e1"])
    disk = _am("XcelsiorProdDiskFillsWithin24h", instance="prod")
    ops_alerts.sync_alertmanager(conn, [reboot, disk], T0 + timedelta(minutes=1))
    assert _rows(conn)["TowerRebooted"]["triage_state"] == "expected"
    assert "silenced in Alertmanager (5e1)" == _rows(conn)["TowerRebooted"]["triage_note"]

    alert_id = _rows(conn)["XcelsiorProdDiskFillsWithin24h"]["alert_id"]
    ops_alerts.triage(conn, alert_id, state="noise", note="rule reads a flat disk", by="owner")
    disk["status"] = {"state": "suppressed", "inhibitedBy": [], "silencedBy": ["9f2"]}
    ops_alerts.sync_alertmanager(conn, [reboot, disk], T0 + timedelta(minutes=2))
    row = _rows(conn)["XcelsiorProdDiskFillsWithin24h"]
    assert (row["triage_state"], row["triage_note"], row["triaged_by"]) == (
        "noise",
        "rule reads a flat disk",
        "owner",
    )


def test_triage_says_what_it_was_and_who_said_so(conn):
    ops_alerts.sync_alertmanager(conn, [_am("XcelsiorApiUnavailable")], T0)
    alert_id = _rows(conn)["XcelsiorApiUnavailable"]["alert_id"]
    with pytest.raises(ValueError, match="note is required"):
        ops_alerts.triage(conn, alert_id, state="fixed", note=" ", by="owner")
    with pytest.raises(ValueError, match="who triaged"):
        ops_alerts.triage(conn, alert_id, state="fixed", note="restarted", by=ops_alerts.LEDGER)
    with pytest.raises(ValueError, match="not an alert id"):
        ops_alerts.triage(conn, "not-a-uuid", state="fixed", note="x", by="owner")
    with pytest.raises(ValueError, match="state must be one of"):
        ops_alerts.triage(conn, alert_id, state="ignored", note="x", by="owner")
    assert ops_alerts.triage(conn, str(uuid.uuid4()), state="fixed", note="x", by="o") is None

    done = ops_alerts.triage(conn, alert_id, state="fixed", note="restarted api", by="agent")
    assert done is not None
    assert (done["triage_state"], done["triaged_by"]) == ("fixed", "agent")
    assert done["triaged_at"] is not None
    assert ops_alerts.list_alerts(conn) == []
    assert [a["alert_id"] for a in ops_alerts.list_alerts(conn, view="fixed")] == [alert_id]

    reopened = ops_alerts.triage(conn, alert_id, state="untriaged", note="", by="")
    assert reopened is not None
    assert (reopened["triage_note"], reopened["triaged_by"], reopened["triaged_at"]) == (
        None,
        None,
        None,
    )
    assert [a["alert_id"] for a in ops_alerts.list_alerts(conn)] == [alert_id]


def test_the_queue_lists_critical_alerts_first(conn):
    ops_alerts.sync_alertmanager(
        conn,
        [
            _am("TowerDiskHigh", at=T0 + timedelta(minutes=5)),
            _am("XcelsiorReconciliationCriticalFindings", severity="critical"),
        ],
        T0 + timedelta(minutes=6),
    )
    assert [a["alertname"] for a in ops_alerts.list_alerts(conn, view="open")] == [
        "XcelsiorReconciliationCriticalFindings",
        "TowerDiskHigh",
    ]
    with pytest.raises(ValueError):
        ops_alerts.list_alerts(conn, view="everything")


def test_scheduler_messages_open_and_end_their_own_episodes(conn):
    host = f"rig-{uuid.uuid4().hex[:6]}"
    ops_alerts.record_scheduler_alert(
        conn,
        kind="host_down",
        subject=host,
        started_at=T0,
        summary=f"Host {host} has not reported for 15 min.",
        labels={"host": host},
    )
    assert ops_alerts.end_scheduler_alert(conn, kind="host_down", subject=host, ended_at=T0) == 1
    assert ops_alerts.end_scheduler_alert(conn, kind="host_down", subject=host, ended_at=T0) == 0
    failed = ops_alerts.record_scheduler_alert(
        conn,
        kind="job_failed",
        subject=f"{host}:host_disk_full",
        started_at=T0,
        ended_at=T0,
        summary="Job j1 failed",
    )
    rows = [
        a
        for a in ops_alerts.list_alerts(conn, view="all")
        if a["labels"]["subject"] in (host, f"{host}:host_disk_full")
    ]
    assert {(a["alertname"], a["source"], a["severity"]) for a in rows} == {
        ("host_down", "scheduler", "critical"),
        ("job_failed", "scheduler", "critical"),
    }
    assert all(a["ended_at"] is not None and a["triage_state"] == "untriaged" for a in rows)
    # Alertmanager's sync never ends what the scheduler opened.
    ops_alerts.record_scheduler_alert(
        conn, kind="host_down", subject=host, started_at=T0 + timedelta(hours=1), summary="again"
    )
    ops_alerts.sync_alertmanager(conn, [], T0 + timedelta(hours=2))
    assert ops_alerts.get_alert(conn, failed)["source"] == "scheduler"  # type: ignore[index]
    assert any(
        a["ended_at"] is None and a["labels"]["subject"] == host
        for a in ops_alerts.list_alerts(conn, view="open")
    )


def test_a_failed_alertmanager_read_ends_nothing(monkeypatch):
    def unreachable(*args, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr(ops_alerts.urllib.request, "urlopen", unreachable)
    with pytest.raises(OSError):
        ops_alerts.run_ledger_sync(T0)


def test_the_untriaged_count_reaches_the_metrics_for_the_digest():
    from control_plane.operational_metrics import (
        collect_operational_snapshot,
        render_operational_metrics,
    )

    with _get_pg_pool().connection() as connection:
        snapshot = collect_operational_snapshot(connection)
        connection.rollback()
    assert isinstance(snapshot["ops_alerts_untriaged"], int)
    rendered = "\n".join(render_operational_metrics(snapshot))
    assert f"xcelsior_ops_alerts_untriaged {snapshot['ops_alerts_untriaged']}" in rendered


def test_admins_read_the_queue_and_triage_it_over_the_api():
    from fastapi.testclient import TestClient

    from api import app
    from control_plane.db import control_plane_transaction

    client = TestClient(app)
    admin = {
        "Authorization": "Bearer "
        + (os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production")
    }
    subject = f"api-{uuid.uuid4().hex[:8]}"
    with control_plane_transaction() as tx:
        alert_id = ops_alerts.record_scheduler_alert(
            tx, kind="host_down", subject=subject, started_at=T0, summary="down"
        )
    try:
        queue = client.get("/api/admin/ops/alerts", headers=admin)
        assert queue.status_code == 200
        assert alert_id in [a["alert_id"] for a in queue.json()["alerts"]]
        assert client.get("/api/admin/ops/alerts?view=bogus", headers=admin).status_code == 400

        url = f"/api/admin/ops/alerts/{alert_id}/triage"
        refused = client.post(url, json={"state": "fixed"}, headers=admin)
        assert refused.status_code == 400 and "note is required" in str(refused.json())
        missing = f"/api/admin/ops/alerts/{uuid.uuid4()}/triage"
        assert (
            client.post(missing, json={"state": "fixed", "note": "x"}, headers=admin).status_code
            == 404
        )
        assert (
            client.post(
                "/api/admin/ops/alerts/nope/triage",
                json={"state": "fixed", "note": "x"},
                headers=admin,
            ).status_code
            == 404
        )

        done = client.post(url, json={"state": "expected", "note": "planned reboot"}, headers=admin)
        assert done.status_code == 200
        alert = done.json()["alert"]
        assert (alert["triage_state"], alert["triage_note"]) == ("expected", "planned reboot")
        assert alert["triaged_by"]
        queue = client.get("/api/admin/ops/alerts", headers=admin).json()["alerts"]
        assert alert_id not in [a["alert_id"] for a in queue]
    finally:
        with control_plane_transaction() as tx:
            tx.execute("DELETE FROM ops_alerts WHERE alert_id = %s", (alert_id,))


# ── The synthetic monitor (migration 178) ────────────────────────────


def _lane(lane="vital", soak=False, **checks):
    """One run's report, as api/scripts/synthetic_alerts.py publishes it."""
    rows = []
    for name, state in checks.items():
        status, _, parent = state.partition(":")
        rows.append(
            {
                "check": name,
                "title": f"{name} title",
                "severity": "warning" if name == "pages" else "critical",
                "status": status,
                "since": "2026-12-06T12:00:00Z" if status == "down" else None,
                "detail": f"{name} observed" if status == "down" else "",
                "parent_down": parent or None,
                "runbook": f"https://example.invalid/RUNBOOK.md#{name}",
            }
        )
    return {
        "lane": lane,
        "observed_at": "2026-12-06T12:10:00Z",
        "run_url": "u",
        "soak": soak,
        "checks": rows,
    }


def _synthetic(conn):
    return {
        row["fingerprint"]: row
        for row in ops_alerts.list_alerts(conn, view="all", limit=1000)
        if row["source"] == "synthetic"
    }


@pytest.fixture
def synthetic(conn):
    conn.execute("DELETE FROM ops_alerts WHERE source = 'synthetic'")
    return conn


def test_a_monitor_outage_is_one_row_from_first_failure_to_recovery(synthetic):
    conn = synthetic
    for minute in (10, 20, 30):
        ops_alerts.record_synthetic_episodes(
            conn, _lane(billing="down", login="up"), T0 + timedelta(minutes=minute)
        )
    (row,) = _synthetic(conn).values()
    assert (row["fingerprint"], row["severity"], row["ended_at"]) == ("billing", "critical", None)
    assert row["alertname"] == "Synthetic: billing title"
    assert row["started_at"].startswith("2026-12-06T12:00:00")
    assert row["description"] == "billing observed"
    assert row["labels"]["lane"] == "vital" and row["labels"]["runbook"].endswith("#billing")
    assert row["triage_state"] == "untriaged"
    ended = ops_alerts.record_synthetic_episodes(conn, _lane(billing="up"), T0 + timedelta(hours=1))
    assert ended == {"open": 0, "ended": 1}
    assert _synthetic(conn)["billing"]["ended_at"] is not None


def test_a_check_failing_under_a_down_parent_is_explained_by_the_parents_row(synthetic):
    conn = synthetic
    ops_alerts.record_synthetic_episodes(
        conn, _lane(login="down", console="down:login"), T0 + timedelta(minutes=10)
    )
    rows = _synthetic(conn)
    assert rows["console"]["triage_state"] == "explained"
    assert rows["console"]["explained_by"] == rows["login"]["alert_id"]
    assert rows["login"]["triage_state"] == "untriaged"
    # The other lane's child names a parent this lane does not report.
    ops_alerts.record_synthetic_episodes(
        conn, _lane("sweep", dashboard="down:login"), T0 + timedelta(minutes=15)
    )
    assert _synthetic(conn)["dashboard"]["explained_by"] == rows["login"]["alert_id"]
    # Parent back, child still down: the child is the queue's again.
    ops_alerts.record_synthetic_episodes(
        conn, _lane(login="up", console="down"), T0 + timedelta(minutes=40)
    )
    assert _synthetic(conn)["console"]["triage_state"] == "untriaged"


def test_a_lane_never_ends_the_other_lanes_rows_or_anyone_elses(synthetic):
    conn = synthetic
    ops_alerts.record_synthetic_episodes(conn, _lane("sweep", pages="down"), T0)
    host = f"rig-{uuid.uuid4().hex[:6]}"
    ops_alerts.record_scheduler_alert(
        conn, kind="host_down", subject=host, started_at=T0, summary="down"
    )
    ops_alerts.record_synthetic_episodes(
        conn, _lane("vital", billing="up"), T0 + timedelta(hours=1)
    )
    assert _synthetic(conn)["pages"]["ended_at"] is None
    assert _synthetic(conn)["pages"]["severity"] == "warning"
    assert any(
        a["labels"].get("subject") == host for a in ops_alerts.list_alerts(conn, view="open")
    )


def test_the_monitor_records_its_runs_over_the_api_with_its_own_secret(monkeypatch):
    from fastapi.testclient import TestClient

    from api import app
    from control_plane.db import control_plane_transaction

    client = TestClient(app)
    url = "/api/ops/synthetic/episodes"
    check = f"probe-{uuid.uuid4().hex[:8]}"
    body = _lane(**{check: "down"})

    monkeypatch.delenv("XCELSIOR_SYNTHETIC_INGEST_TOKEN", raising=False)
    assert client.post(url, json=body).status_code == 503, "not configured"
    monkeypatch.setenv("XCELSIOR_SYNTHETIC_INGEST_TOKEN", "short")
    assert client.post(url, json=body, headers={"Authorization": "Bearer short"}).status_code == 503

    secret = "s" * 40
    monkeypatch.setenv("XCELSIOR_SYNTHETIC_INGEST_TOKEN", secret)
    assert client.post(url, json=body).status_code == 401
    assert (
        client.post(url, json=body, headers={"Authorization": "Bearer " + "t" * 40}).status_code
        == 401
    )
    admin = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
    assert (
        client.post(url, json=body, headers={"Authorization": f"Bearer {admin}"}).status_code == 401
    )
    bad = body | {"checks": [body["checks"][0] | {"check": "Not A Check!"}]}
    assert (
        client.post(url, json=bad, headers={"Authorization": f"Bearer {secret}"}).status_code == 422
    )
    try:
        done = client.post(url, json=body, headers={"Authorization": f"Bearer {secret}"})
        assert done.status_code == 200, done.text
        assert done.json() == {"ok": True, "open": 1, "ended": 0}
        with control_plane_transaction() as tx:
            row = tx.execute(
                "SELECT source, severity FROM ops_alerts WHERE fingerprint = %s", (check,)
            ).fetchone()
        assert tuple(row.values() if isinstance(row, dict) else row) == ("synthetic", "critical")
    finally:
        with control_plane_transaction() as tx:
            tx.execute("DELETE FROM ops_alerts WHERE fingerprint = %s", (check,))
