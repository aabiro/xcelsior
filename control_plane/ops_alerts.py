"""The operations alert ledger: every alert episode, kept, with what was decided about it.

Telegram and the daily digest say that an alert fired, and nothing more. This
ledger (`ops_alerts`, migration 177) keeps each episode, meaning one alert from
when it started firing until it stopped:

* the bg worker's ``ops_alert_ledger`` task copies Alertmanager's alerts into
  it every minute (``sync_alertmanager``);
* the scheduler records its own HOST DOWN / RECOVERED and JOB FAILED messages,
  which never pass through Alertmanager (``record_scheduler_alert``);
* the synthetic monitor publishes every check's state after each run
  (``record_synthetic_episodes``, migration 178), warnings included, so an
  outage it found is a row here as well as a Telegram message.

A row is ``untriaged`` until someone records what it was:

``fixed``      something was wrong and has been put right (say what);
``expected``   planned or known: a planned reboot, a deploy, a silence;
``noise``      nothing was wrong, so the rule must change (say which);
``explained``  another alert accounts for it. The ledger sets this itself while
               Alertmanager inhibits the alert, with ``explained_by`` pointing
               at the alert that does, and sets ``expected`` while a silence
               covers it. A person's triage is never overwritten.

Untriaged rows are the queue. ``api/scripts/alert_queue.py``, the admin
control-plane page and ``GET /api/admin/ops/alerts`` read it, and agents start
operations work there (AGENTS.md).
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

log = logging.getLogger("xcelsior.ops_alerts")

TRIAGE_STATES = ("untriaged", "fixed", "expected", "noise", "explained")
#: What `triaged_by` says when the ledger triaged a row itself. Rows triaged by
#: anyone else are a person's (or an agent's) decision and are never changed.
LEDGER = "alertmanager"

_COLUMNS = (
    "alert_id",
    "source",
    "fingerprint",
    "alertname",
    "severity",
    "labels",
    "summary",
    "description",
    "started_at",
    "last_seen_at",
    "ended_at",
    "triage_state",
    "triage_note",
    "triaged_by",
    "triaged_at",
    "explained_by",
)
_SELECT = f"SELECT {', '.join(_COLUMNS)} FROM ops_alerts"
_FRACTION = re.compile(r"(\.\d{6})\d+")


def alertmanager_url() -> str:
    return os.environ.get("XCELSIOR_ALERTMANAGER_URL", "http://127.0.0.1:9093").rstrip("/")


def fetch_alertmanager_alerts(url: str | None = None, timeout: float = 10) -> list[dict]:
    """Every alert Alertmanager holds now, inhibited and silenced ones included.

    Raises when Alertmanager cannot be read: an empty answer would end every
    open episode, and a failed read must not.
    """
    query = "active=true&silenced=true&inhibited=true&unprocessed=true"
    with urllib.request.urlopen(  # noqa: S310 - operator-configured local URL
        f"{url or alertmanager_url()}/api/v2/alerts?{query}", timeout=timeout
    ) as response:
        alerts = json.load(response)
    if not isinstance(alerts, list):
        raise ValueError("Alertmanager answered something other than a list of alerts")
    return alerts


def _time(value: str) -> datetime:
    # Alertmanager writes Go's RFC 3339 with up to nine fractional digits.
    parsed = datetime.fromisoformat(_FRACTION.sub(r"\1", value).replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _episode(alert: Mapping[str, Any]) -> dict[str, Any]:
    labels = dict(alert.get("labels") or {})
    annotations = alert.get("annotations") or {}
    status = alert.get("status") or {}
    return {
        "fingerprint": str(alert["fingerprint"]),
        "alertname": str(labels.get("alertname") or "unnamed"),
        "severity": str(labels.get("severity") or "none"),
        "labels": labels,
        "summary": str(annotations.get("summary") or ""),
        "description": str(annotations.get("description") or ""),
        "started_at": _time(str(alert["startsAt"])),
        "inhibited_by": [str(f) for f in status.get("inhibitedBy") or []],
        "silenced_by": [str(s) for s in status.get("silencedBy") or []],
    }


def _upsert(conn, source: str, episode: Mapping[str, Any], now: datetime) -> str:
    row = conn.execute(
        """
        INSERT INTO ops_alerts (source, fingerprint, alertname, severity, labels,
                                summary, description, started_at, last_seen_at)
        VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s)
        ON CONFLICT (source, fingerprint, started_at) DO UPDATE
           SET last_seen_at = GREATEST(ops_alerts.last_seen_at, EXCLUDED.last_seen_at),
               ended_at = NULL,
               severity = EXCLUDED.severity,
               labels = EXCLUDED.labels,
               summary = EXCLUDED.summary,
               description = EXCLUDED.description
        RETURNING alert_id
        """,
        (
            source,
            episode["fingerprint"],
            episode["alertname"],
            episode["severity"],
            json.dumps(episode["labels"], sort_keys=True),
            episode["summary"],
            episode["description"],
            episode["started_at"],
            max(now, episode["started_at"]),
        ),
    ).fetchone()
    return str(row[0])


def _auto_triage(conn, alert_id: str, state: str, note: str | None, explained_by: str | None):
    """Set the ledger's own triage, unless a person has triaged the row."""
    conn.execute(
        """
        UPDATE ops_alerts
           SET triage_state = %(state)s,
               triage_note = %(note)s,
               explained_by = %(explained_by)s::uuid,
               triaged_by = CASE WHEN %(state)s = 'untriaged' THEN NULL ELSE %(ledger)s END,
               triaged_at = CASE WHEN %(state)s = 'untriaged' THEN NULL
                                 ELSE COALESCE(triaged_at, clock_timestamp()) END
         WHERE alert_id = %(alert_id)s
           AND (triage_state = 'untriaged' OR triaged_by = %(ledger)s)
           AND (triage_state, triage_note, explained_by)
               IS DISTINCT FROM (%(state)s, %(note)s, %(explained_by)s::uuid)
        """,
        {
            "state": state,
            "note": note,
            "explained_by": explained_by,
            "ledger": LEDGER,
            "alert_id": alert_id,
        },
    )


def sync_alertmanager(conn, alerts: Iterable[Mapping[str, Any]], now: datetime) -> dict[str, int]:
    """Make the ledger's Alertmanager rows match what Alertmanager holds at `now`.

    Each alert's episode is opened or refreshed; an inhibited one is marked
    ``explained`` by its inhibitor and a silenced one ``expected``, for as long
    as that lasts and only while no person has triaged it; and every open
    episode Alertmanager no longer holds is ended. An episode that comes back
    with the same start (Alertmanager restarted, say) is reopened, not
    duplicated.
    """
    episodes = [_episode(alert) for alert in alerts]
    ids = {
        episode["fingerprint"]: _upsert(conn, "alertmanager", episode, now) for episode in episodes
    }
    names = {episode["fingerprint"]: episode["alertname"] for episode in episodes}
    for episode in episodes:
        alert_id = ids[episode["fingerprint"]]
        if episode["inhibited_by"]:
            sources = [f for f in episode["inhibited_by"] if f in ids]
            inhibitors = sorted({names[f] for f in sources}) or ["an alert no longer held"]
            _auto_triage(
                conn,
                alert_id,
                "explained",
                "inhibited by " + ", ".join(inhibitors),
                ids[sources[0]] if sources else None,
            )
        elif episode["silenced_by"]:
            _auto_triage(
                conn,
                alert_id,
                "expected",
                "silenced in Alertmanager (" + ", ".join(sorted(episode["silenced_by"])) + ")",
                None,
            )
        else:
            _auto_triage(conn, alert_id, "untriaged", None, None)
    ended = conn.execute(
        """
        UPDATE ops_alerts
           SET ended_at = GREATEST(%s, started_at)
         WHERE source = 'alertmanager' AND ended_at IS NULL
           AND NOT (alert_id = ANY(%s::uuid[]))
        """,
        (now, list(ids.values())),
    ).rowcount
    return {"held": len(episodes), "ended": int(ended or 0)}


def record_scheduler_alert(
    conn,
    *,
    kind: str,
    subject: str,
    started_at: datetime,
    ended_at: datetime | None = None,
    summary: str,
    labels: Mapping[str, str] | None = None,
    severity: str = "critical",
) -> str:
    """Record a scheduler message as an episode; `subject` names what it is about.

    ``kind`` and ``subject`` make the fingerprint (``host_down:<host>``), so a
    recovery ends the outage's episode with ``end_scheduler_alert``. A message
    that is its own whole episode (a job failure) passes ``ended_at``.
    """
    episode = {
        "fingerprint": f"{kind}:{subject}",
        "alertname": kind,
        "severity": severity,
        "labels": {"alertname": kind, "subject": subject, **(labels or {})},
        "summary": summary,
        "description": "",
        "started_at": started_at,
    }
    alert_id = _upsert(conn, "scheduler", episode, ended_at or started_at)
    if ended_at is not None:
        conn.execute(
            "UPDATE ops_alerts SET ended_at = GREATEST(%s, started_at) WHERE alert_id = %s",
            (ended_at, alert_id),
        )
    return alert_id


def end_scheduler_alert(conn, *, kind: str, subject: str, ended_at: datetime) -> int:
    """End the open episode the scheduler opened for `kind`/`subject`, if any."""
    return int(
        conn.execute(
            """
            UPDATE ops_alerts
               SET ended_at = GREATEST(%s, started_at), last_seen_at = GREATEST(last_seen_at, %s)
             WHERE source = 'scheduler' AND fingerprint = %s AND ended_at IS NULL
            """,
            (ended_at, ended_at, f"{kind}:{subject}"),
        ).rowcount
        or 0
    )


def record_synthetic_episodes(conn, report: Mapping[str, Any], now: datetime) -> dict[str, int]:
    """Make the ledger's rows for one monitor lane match the lane's state at `now`.

    ``report`` is what ``api/scripts/synthetic_alerts.py`` sends after every run:
    each check of the lane with ``status`` (``down`` or ``up``), when it went
    down, what was observed, and ``parent_down`` when a parent check being down
    explains it. Each down check's episode is opened or refreshed (its start is
    the first failed run, so one outage stays one row); one under a parent that
    is down is marked ``explained`` by the parent's row, as Alertmanager's
    inhibitions are, and only while no person has triaged it; every check the
    report lists as up has its open episode ended. Checks the report does not
    list are left alone: the other lane reports those.
    """
    lane = str(report.get("lane") or "")
    checks = list(report.get("checks") or [])
    labels_common = {"lane": lane, "soak": "true" if report.get("soak") else "false"}
    ids: dict[str, str] = {}
    opened = ended = 0
    for check in checks:
        name = str(check["check"])
        if check.get("status") != "down":
            continue
        started = _time(str(check.get("since") or report.get("observed_at") or now.isoformat()))
        ids[name] = _upsert(
            conn,
            "synthetic",
            {
                "fingerprint": name,
                "alertname": f"Synthetic: {check.get('title') or name}",
                "severity": str(check.get("severity") or "critical"),
                "labels": {
                    **labels_common,
                    "check": name,
                    "runbook": str(check.get("runbook") or ""),
                    "run_url": str(report.get("run_url") or ""),
                },
                "summary": f"{check.get('title') or name} failed on consecutive monitor runs",
                "description": str(check.get("detail") or "")[:4000],
                "started_at": started,
            },
            now,
        )
        opened += 1
    for check in checks:
        name = str(check["check"])
        if name not in ids:
            continue
        parent = str(check.get("parent_down") or "")
        if not parent:
            _auto_triage(conn, ids[name], "untriaged", None, None)
            continue
        parent_id = ids.get(parent)
        if parent_id is None:
            row = conn.execute(
                "SELECT alert_id FROM ops_alerts WHERE source = 'synthetic' AND fingerprint = %s"
                " AND ended_at IS NULL ORDER BY started_at DESC LIMIT 1",
                (parent,),
            ).fetchone()
            parent_id = (
                str(row[0] if not isinstance(row, Mapping) else row["alert_id"]) if row else None
            )
        _auto_triage(conn, ids[name], "explained", f"the {parent} check is down", parent_id)
    up = [str(c["check"]) for c in checks if c.get("status") != "down"]
    if up:
        ended = int(
            conn.execute(
                """
                UPDATE ops_alerts
                   SET ended_at = GREATEST(%s, started_at), last_seen_at = GREATEST(last_seen_at, %s)
                 WHERE source = 'synthetic' AND ended_at IS NULL AND fingerprint = ANY(%s)
                """,
                (now, now, up),
            ).rowcount
            or 0
        )
    return {"open": opened, "ended": ended}


def _row(row: Any) -> dict[str, Any]:
    values = dict(row) if isinstance(row, Mapping) else dict(zip(_COLUMNS, row))
    out: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, datetime):
            out[key] = value.astimezone(timezone.utc).isoformat()
        elif key in ("alert_id", "explained_by"):
            out[key] = str(value) if value is not None else None
        else:
            out[key] = value
    return out


def list_alerts(conn, *, view: str = "untriaged", limit: int = 200) -> list[dict[str, Any]]:
    """The queue (``untriaged``), what is firing (``open``), one triage state, or ``all``.

    Newest first, critical before the rest.
    """
    if view == "all":
        where, params = "", ()
    elif view == "open":
        where, params = " WHERE ended_at IS NULL", ()
    elif view in TRIAGE_STATES:
        where, params = " WHERE triage_state = %s", (view,)
    else:
        raise ValueError(f"unknown view {view!r}")
    rows = conn.execute(
        f"{_SELECT}{where} ORDER BY (severity = 'critical') DESC, started_at DESC LIMIT %s",
        (*params, max(1, min(int(limit), 1000))),
    ).fetchall()
    return [_row(row) for row in rows]


def _uuid(alert_id: str) -> str:
    try:
        return str(uuid.UUID(str(alert_id)))
    except (ValueError, AttributeError, TypeError):
        raise ValueError(f"{alert_id!r} is not an alert id") from None


def get_alert(conn, alert_id: str) -> dict[str, Any] | None:
    try:
        alert_id = _uuid(alert_id)
    except ValueError:
        return None
    row = conn.execute(f"{_SELECT} WHERE alert_id = %s", (alert_id,)).fetchone()
    return _row(row) if row is not None else None


def triage(conn, alert_id: str, *, state: str, note: str, by: str) -> dict[str, Any] | None:
    """Record a person's (or an agent's) decision about one episode.

    Every state but ``untriaged`` needs a note: the ledger exists so the next
    reader knows what was decided and why. ``untriaged`` puts a row back in the
    queue. Returns None when there is no such row.
    """
    if state not in TRIAGE_STATES:
        raise ValueError(f"state must be one of {', '.join(TRIAGE_STATES)}")
    alert_id = _uuid(alert_id)
    note = (note or "").strip()
    by = (by or "").strip()
    if state != "untriaged" and not note:
        raise ValueError("say what it was: a note is required")
    if state != "untriaged" and (not by or by == LEDGER):
        raise ValueError("say who triaged it")
    reopen = state == "untriaged"
    row = conn.execute(
        f"""
        UPDATE ops_alerts
           SET triage_state = %(state)s,
               triage_note = %(note)s,
               triaged_by = %(by)s,
               triaged_at = %(at)s,
               explained_by = CASE WHEN %(reopen)s THEN NULL ELSE explained_by END
         WHERE alert_id = %(alert_id)s
     RETURNING {', '.join(_COLUMNS)}
        """,
        {
            "state": state,
            "note": None if reopen else note,
            "by": None if reopen else by,
            "at": None if reopen else datetime.now(timezone.utc),
            "reopen": reopen,
            "alert_id": alert_id,
        },
    ).fetchone()
    return _row(row) if row is not None else None


def run_ledger_sync(now: datetime | None = None) -> dict[str, int]:
    """One pass of the bg worker's task: read Alertmanager, then write the ledger."""
    from control_plane.db import control_plane_transaction

    alerts = fetch_alertmanager_alerts()
    with control_plane_transaction() as conn:
        return sync_alertmanager(conn, alerts, now or datetime.now(timezone.utc))
