"""The admins' bell for what the alert queue holds.

An alert that fired pages the on-call channel, and the alert ledger
(``ops_alerts``) keeps it until someone records what it was. A reconciliation
finding (``reconciliation_findings``) is kept until it is resolved or
dismissed. Neither reached the dashboard: an admin who was not watching the
pager found the finding only by opening the control-plane page. This pass, run
every minute, leaves each admin one in-app notice (and a web push) for:

- each untriaged alert the ledger holds that started in the last day;
- each open ``error`` or ``critical`` reconciliation finding of the last day.

A notice is the admin's once: before writing, the pass reads which admins
already have a notice for that alert or finding (``notifications.entity_type``
and ``entity_id``), so a restart or a second worker writes no duplicate.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

log = logging.getLogger("xcelsior.admin_notices")

LOOKBACK = timedelta(days=1)
PAGE = "/dashboard/admin/control-plane"
ALERT_ENTITY = "ops_alert"
FINDING_ENTITY = "reconciliation_finding"


def _rows(conn, sql: str, params: tuple) -> list[dict[str, Any]]:
    cur = conn.execute(sql, params)
    names = [d.name for d in cur.description]
    return [dict(r) if isinstance(r, dict) else dict(zip(names, r)) for r in cur.fetchall()]


def pending_items(now: datetime) -> list[dict[str, Any]]:
    """The alerts and findings an admin should be told about, as notices."""
    from control_plane.db import control_plane_transaction

    since = now - LOOKBACK
    with control_plane_transaction() as conn:
        alerts = _rows(
            conn,
            """SELECT alert_id::text AS id, alertname, severity, summary
                 FROM ops_alerts
                WHERE triage_state = 'untriaged' AND started_at >= %s
                ORDER BY started_at""",
            (since,),
        )
        findings = _rows(
            conn,
            """SELECT finding_id::text AS id, finding_type, severity, summary, resource_type,
                      resource_id
                 FROM reconciliation_findings
                WHERE resolved_at IS NULL AND severity IN ('error', 'critical')
                  AND created_at >= %s
                ORDER BY created_at""",
            (since,),
        )
    items = []
    for a in alerts:
        severity = str(a.get("severity") or "warning")
        items.append(
            {
                "entity_type": ALERT_ENTITY,
                "entity_id": a["id"],
                "title": f"Alert: {a['alertname']} ({severity})",
                "body": str(a.get("summary") or "Open the alert queue to triage it.")[:500],
                "priority": 2 if severity == "critical" else 1,
                "action_url": f"{PAGE}?alert={a['id']}",
            }
        )
    for f in findings:
        what = str(f["finding_type"]).replace("_", " ")
        items.append(
            {
                "entity_type": FINDING_ENTITY,
                "entity_id": f["id"],
                "title": f"Reconciliation finding: {what} ({f['severity']})",
                "body": str(
                    f.get("summary") or f"{f['resource_type']} {f['resource_id']} needs a look."
                )[:500],
                "priority": 2 if f["severity"] == "critical" else 1,
                "action_url": f"{PAGE}?finding={f['id']}",
            }
        )
    return items


def run(now: datetime | None = None) -> int:
    """One pass. Returns the notices written."""
    from db import NotificationStore, auth_connection

    current = now or datetime.now(timezone.utc)
    items = pending_items(current)
    if not items:
        return 0
    with auth_connection() as conn:
        admins = _rows(
            conn,
            "SELECT user_id, email FROM users WHERE (is_admin = 1 OR role = 'admin')"
            " AND email <> ''",
            (),
        )
        told = {
            (str(r["user_id"]), str(r["entity_type"]), str(r["entity_id"]))
            for r in _rows(
                conn,
                """SELECT user_id, entity_type, entity_id FROM notifications
                    WHERE entity_type IN (%s, %s) AND entity_id = ANY(%s)""",
                (ALERT_ENTITY, FINDING_ENTITY, [i["entity_id"] for i in items]),
            )
        }
    written = 0
    for item in items:
        for admin in admins:
            key = (str(admin["user_id"]), item["entity_type"], item["entity_id"])
            if key in told:
                continue
            try:
                nid = NotificationStore.create(
                    str(admin["email"]),
                    "ops_alert",
                    item["title"],
                    item["body"],
                    {"entity": item["entity_type"], "id": item["entity_id"]},
                    action_url=item["action_url"],
                    entity_type=item["entity_type"],
                    entity_id=item["entity_id"],
                    priority=item["priority"],
                )
                written += int(bool(nid))
            except Exception:
                log.warning("admin notice for %s failed", item["entity_id"], exc_info=True)
    return written
