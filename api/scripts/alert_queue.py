#!/usr/bin/env python3
"""Read and triage the alert ledger (`ops_alerts`): the queue of alerts nobody has looked at.

Run it where the database credentials are, inside the bg worker's container on
the production host:

    docker exec xcelsior-bg-worker-1 python api/scripts/alert_queue.py list
    docker exec xcelsior-bg-worker-1 python api/scripts/alert_queue.py list --view open
    docker exec xcelsior-bg-worker-1 python api/scripts/alert_queue.py show <alert_id>
    docker exec xcelsior-bg-worker-1 python api/scripts/alert_queue.py triage <alert_id> \\
        --state fixed --note "freed 40 GiB of old images" --by <you>
    docker exec xcelsior-bg-worker-1 python api/scripts/alert_queue.py triage \\
        --alertname TowerRebooted --state expected --note "planned driver window" --by <you>

States: fixed (something was wrong and is put right), expected (planned or
known), noise (nothing was wrong: change the rule), explained (another alert
accounts for it), untriaged (back in the queue). Every state but untriaged
needs a note. See control_plane/ops_alerts.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "api"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from control_plane import ops_alerts  # noqa: E402


def _when(value: str | None) -> str:
    return value[:16].replace("T", " ") if value else "—"


def _where(labels: dict) -> str:
    for key in ("instance", "host", "service", "mountpoint", "subject"):
        if labels.get(key):
            return f"{key}={labels[key]}"
    return ""


def _line(alert: dict) -> str:
    ended = "firing" if alert["ended_at"] is None else f"ended {_when(alert['ended_at'])}"
    state = alert["triage_state"]
    if state != "untriaged":
        state += f" ({alert['triage_note']})"
    return (
        f"{alert['alert_id']}  {alert['severity']:<8} {alert['alertname']}"
        f"  {_where(alert['labels'])}\n"
        f"    {_when(alert['started_at'])} → {ended}  [{state}]\n"
        f"    {alert['summary']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="the queue, or another view of the ledger")
    listing.add_argument(
        "--view",
        default="untriaged",
        choices=(*ops_alerts.TRIAGE_STATES, "open", "all"),
        help="untriaged (the queue, default), open (firing now), a triage state, or all",
    )
    listing.add_argument("--limit", type=int, default=100)
    listing.add_argument("--json", action="store_true")
    show = commands.add_parser("show", help="one alert in full")
    show.add_argument("alert_id")
    mark = commands.add_parser("triage", help="record what one or more alerts were")
    mark.add_argument("alert_ids", nargs="*", help="alert ids; or use --alertname")
    mark.add_argument(
        "--alertname", help="every untriaged alert with this name, instead of listing ids"
    )
    mark.add_argument("--state", required=True, choices=ops_alerts.TRIAGE_STATES)
    mark.add_argument("--note", default="", help="what it was and what was done")
    mark.add_argument("--by", default="", help="who decided: a person, or an agent and its run")
    args = parser.parse_args(argv)

    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        if args.command == "list":
            alerts = ops_alerts.list_alerts(conn, view=args.view, limit=args.limit)
            if args.json:
                print(json.dumps(alerts, indent=2, default=str))
            elif not alerts:
                print(f"Nothing in view {args.view!r}.")
            else:
                print(f"{len(alerts)} alert(s), view {args.view!r}:\n")
                print("\n\n".join(_line(alert) for alert in alerts))
            return 0
        if args.command == "show":
            alert = ops_alerts.get_alert(conn, args.alert_id)
            if alert is None:
                print(f"No alert {args.alert_id}", file=sys.stderr)
                return 1
            print(json.dumps(alert, indent=2, default=str))
            return 0
        ids = list(args.alert_ids)
        if args.alertname:
            ids += [
                alert["alert_id"]
                for alert in ops_alerts.list_alerts(conn, view="untriaged", limit=1000)
                if alert["alertname"] == args.alertname
            ]
        if not ids:
            print("No alerts to triage.", file=sys.stderr)
            return 1
        try:
            for alert_id in ids:
                alert = ops_alerts.triage(
                    conn, alert_id, state=args.state, note=args.note, by=args.by
                )
                if alert is None:
                    raise ValueError(f"no alert {alert_id}")
                print(f"{alert_id}: {alert['triage_state']}")
        except ValueError as exc:
            # Nothing is recorded unless every one is: the transaction rolls back.
            print(f"Not recorded: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
