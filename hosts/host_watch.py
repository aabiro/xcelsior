"""What changes on a machine when nobody reports it: it goes quiet, it comes
back, an update lands or does not.

A worker reports its checks and its own steps (``/agent/verify``,
``/agent/events``), but a machine that loses power says nothing, and the
watchdog that rules on an update (``agent_rollout_watchdog``) writes only its
own table. This pass, run by the bg worker every minute, turns those into the
machine's log and its owner's notices:

- **offline**: a machine past the scheduler's freshness window gets a
  ``host.offline`` line at once, and its owner a notice once it has been
  quiet ``OFFLINE_NOTICE_SEC`` (a reboot is not news);
- **online**: it reports again: a ``host.online`` line, and a "ready again"
  notice when the owner was told it was offline;
- **update outcome**: each rollout the watchdog closed becomes an
  ``agent.update.applied`` or ``agent.update.failed`` line, and a failure a
  notice (``upgrade_failed``).

Each line is written once: the pass reads the last line it wrote for the
machine (or the rollout id in the line's data) before writing another.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any

import host_events
import host_notices

log = logging.getLogger("xcelsior.host_watch")

#: Rollouts the watchdog closed within this long are reported.
ROLLOUT_LOOKBACK_SEC = 6 * 3600


def _rows(conn, sql: str, params: tuple) -> list[dict]:
    cur = conn.execute(sql, params)
    names = [d.name for d in cur.description]
    return [dict(r) if isinstance(r, dict) else dict(zip(names, r)) for r in cur.fetchall()]


def _hostname(payload: Any, host_id: str) -> str:
    import json

    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            payload = {}
    return str((payload or {}).get("hostname") or host_id)


def run(now: float | None = None) -> dict[str, int]:
    """One pass. Returns the lines and notices it wrote."""
    from control_plane.db import control_plane_transaction
    from host_health import freshness_window_sec

    current = now if now is not None else time.time()
    window = freshness_window_sec()
    counts = {"offline": 0, "online": 0, "notified": 0, "updates": 0}
    with control_plane_transaction() as conn:
        hosts = _rows(
            conn,
            """SELECT host_id, status, payload,
                      EXTRACT(EPOCH FROM last_observed_at) AS observed_at
                 FROM hosts
                WHERE status <> 'dead' AND owner_user_id IS NOT NULL""",
            (),
        )
        last = {
            r["host_id"]: r
            for r in _rows(
                conn,
                """SELECT DISTINCT ON (host_id) host_id, event_id, kind,
                          EXTRACT(EPOCH FROM at) AS at
                     FROM host_events
                    WHERE host_id = ANY(%s) AND kind IN ('host.online', 'host.offline')
                    ORDER BY host_id, event_id DESC""",
                ([h["host_id"] for h in hosts],),
            )
        }
    for host in hosts:
        host_id = str(host["host_id"])
        seen = float(host["observed_at"] or 0)
        online = seen > 0 and current - seen <= window
        previous = last.get(host_id)
        try:
            if not online and seen > 0:
                if previous is None or previous["kind"] != "host.offline":
                    minutes = max(1, int((current - seen) // 60))
                    event_id = host_events.record(
                        host_id,
                        "host.offline",
                        f"No word from the worker for {minutes} minutes; the machine takes no "
                        "rentals until it reports again.",
                        level="error",
                        issue_code="offline",
                        data={"last_seen_at": seen},
                    )
                    counts["offline"] += 1
                    previous = {"kind": "host.offline", "event_id": event_id, "at": current}
                if current - seen >= host_notices.OFFLINE_NOTICE_SEC and previous.get("event_id"):
                    sent = host_notices.notify_issue(
                        host_id,
                        "offline",
                        key=f"offline:{previous['event_id']}",
                        facts={"minutes": int((current - seen) // 60)},
                        now=current,
                    )
                    counts["notified"] += int(sent)
            elif online and previous is not None and previous["kind"] == "host.offline":
                host_events.record(
                    host_id,
                    "host.online",
                    f"{_hostname(host['payload'], host_id)} is reporting again.",
                    data={"offline_since": previous.get("at")},
                )
                counts["online"] += 1
                if previous.get("event_id"):
                    sent = host_notices.notify_ready(
                        host_id, after=f"offline:{previous['event_id']}", now=current
                    )
                    counts["notified"] += int(sent)
        except Exception:
            log.warning("host watch: %s skipped", host_id, exc_info=True)
    counts["updates"], notified = _rollouts(current)
    counts["notified"] += notified
    return counts


def _rollouts(now: float) -> tuple[int, int]:
    """Lines (and failure notices) for rollouts the watchdog closed since the last pass."""
    from control_plane.db import control_plane_transaction

    since = now - ROLLOUT_LOOKBACK_SEC
    with control_plane_transaction() as conn:
        rows = _rows(
            conn,
            """SELECT r.id, r.host_id, r.status, r.error, r.target_sha, r.completed_at
                 FROM agent_rollouts r
                WHERE r.status IN ('completed', 'not_applied', 'rollback_requested')
                  AND COALESCE(r.completed_at, r.last_check_at, r.enqueued_at) >= %s
                  AND NOT EXISTS (
                      SELECT 1 FROM host_events e
                       WHERE e.host_id = r.host_id
                         AND e.kind IN ('agent.update.applied', 'agent.update.failed')
                         AND e.data->>'rollout_id' = r.id::text)""",
            (since,),
        )
    written = notified = 0
    for r in rows:
        host_id = str(r["host_id"])
        ok = r["status"] == "completed"
        reason = str(r.get("error") or r["status"]).replace("_", " ")
        host_events.record(
            host_id,
            "agent.update.applied" if ok else "agent.update.failed",
            (
                "The machine took the worker update and is running it."
                if ok
                else f"The worker update did not take ({reason}); the machine kept the release "
                "it had."
            ),
            level="info" if ok else "warn",
            issue_code=None if ok else "upgrade_failed",
            data={"rollout_id": str(r["id"]), "status": r["status"]},
        )
        written += 1
        if not ok:
            notified += int(
                host_notices.notify_issue(
                    host_id,
                    "upgrade_failed",
                    key=f"rollout:{r['id']}",
                    facts={"details": reason},
                    now=now,
                )
            )
    return written, notified


def prune(now: datetime | None = None) -> dict[str, int]:
    """The daily retention pass over the machine logs and finished install sessions."""
    return host_events.prune(now or datetime.now(timezone.utc))
