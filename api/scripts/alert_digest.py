#!/usr/bin/env python3
"""Send the day's non-urgent alerts as one Telegram message, or nothing.

Alertmanager pages only `severity="critical"` alerts (configure_native_alerts.py).
Everything else is something to look at when convenient, so it goes to a
receiver with no integrations, and this script, run once a day by
xcelsior-alert-digest.timer, sends one summary of it:

* warnings firing now, with what each one says and since when;
* warnings that fired in the last 24 hours and have cleared;
* critical alerts still firing (already paged; listed so the digest is the
  complete picture, never re-paged).

Silenced and inhibited alerts are left out: someone already decided, or a
bigger alert explains them. When there is nothing to say, nothing is sent.

Environment: TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID (EnvironmentFile
/etc/xcelsior/alert-digest.env). Prometheus and Alertmanager are read on
loopback.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

TELEGRAM_API = "https://api.telegram.org"
LIMIT = 4000


def get_json(url: str, timeout: float = 30) -> object:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def active_alerts(alertmanager: str) -> list[dict]:
    query = urllib.parse.urlencode(
        {"active": "true", "silenced": "false", "inhibited": "false", "unprocessed": "false"}
    )
    alerts = get_json(f"{alertmanager}/api/v2/alerts?{query}")
    if not isinstance(alerts, list):
        raise ValueError("Alertmanager answered without an alert list")
    return alerts


def fired_today(prometheus: str, hours: int) -> list[dict[str, str]]:
    """Label sets of non-critical alerts that fired at any point in the window."""
    expr = f'max_over_time(ALERTS{{alertstate="firing",severity!="critical"}}[{hours}h])'
    body = get_json(f"{prometheus}/api/v1/query?" + urllib.parse.urlencode({"query": expr}))
    if not isinstance(body, dict) or body.get("status") != "success":
        raise ValueError("Prometheus did not answer the ALERTS query")
    return [series["metric"] for series in body["data"]["result"]]


def _when(value: str) -> str:
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _where(labels: dict[str, str]) -> str:
    parts = [labels[k] for k in ("instance", "mountpoint", "service", "host") if labels.get(k)]
    return f" ({', '.join(parts)})" if parts else ""


def build(active: list[dict], fired: list[dict[str, str]], hours: int) -> str | None:
    warnings = [a for a in active if a.get("labels", {}).get("severity") != "critical"]
    criticals = [a for a in active if a.get("labels", {}).get("severity") == "critical"]
    firing_names = {
        (a["labels"].get("alertname"), _where(a["labels"])) for a in active if a.get("labels")
    }
    cleared = sorted(
        {
            (m.get("alertname", "?"), _where(m))
            for m in fired
            if (m.get("alertname"), _where(m)) not in firing_names
        }
    )
    if not (warnings or criticals or cleared):
        return None
    lines = [
        f"Xcelsior alert digest: {len(warnings)} warning(s) firing, {len(cleared)} cleared in {hours} h.",
        "Nothing here pages. Look when convenient.",
    ]
    if warnings:
        lines += ["", "Firing now:"]
        for alert in sorted(warnings, key=lambda a: a.get("startsAt", "")):
            labels, notes = alert.get("labels", {}), alert.get("annotations", {})
            lines.append(
                f"- {labels.get('alertname', '?')}{_where(labels)}, since {_when(alert.get('startsAt', ''))}: "
                f"{notes.get('summary', '')}"
            )
    if cleared:
        lines += ["", f"Fired and cleared in the last {hours} h:"]
        lines += [f"- {name}{where}" for name, where in cleared]
    if criticals:
        lines += ["", "Critical, still firing (already paged):"]
        for alert in criticals:
            labels = alert.get("labels", {})
            lines.append(
                f"- {labels.get('alertname', '?')}{_where(labels)}, since {_when(alert.get('startsAt', ''))}"
            )
    text = "\n".join(lines)
    return text if len(text) <= LIMIT else text[: LIMIT - 20] + "\n… (truncated)"


def send(text: str, token: str, chat_id: str) -> bool:
    request = urllib.request.Request(
        f"{TELEGRAM_API}/bot{token}/sendMessage",
        data=json.dumps(
            {"chat_id": chat_id, "text": text, "disable_web_page_preview": True}
        ).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return bool(json.load(response).get("ok"))
    except urllib.error.HTTPError as exc:
        print(f"alert digest: Telegram refused the message (HTTP {exc.code})", file=sys.stderr)
    except (OSError, ValueError) as exc:
        print(
            f"alert digest: Telegram could not be reached ({type(exc).__name__})", file=sys.stderr
        )
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--alertmanager", default="http://127.0.0.1:9093")
    parser.add_argument("--prometheus", default="http://127.0.0.1:9091")
    parser.add_argument("--hours", type=int, default=24)
    parser.add_argument(
        "--dry-run", action="store_true", help="print the digest instead of sending it"
    )
    args = parser.parse_args(argv)

    started = time.monotonic()
    try:
        text = build(
            active_alerts(args.alertmanager), fired_today(args.prometheus, args.hours), args.hours
        )
    except (OSError, ValueError, KeyError) as exc:
        print(
            f"alert digest: could not read the alert state ({type(exc).__name__}: {exc})",
            file=sys.stderr,
        )
        return 1
    if text is None:
        print("alert digest: nothing fired; no message sent")
        return 0
    if args.dry_run:
        print(text)
        return 0
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("alert digest: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is not set", file=sys.stderr)
        return 1
    if not send(text, token, chat_id):
        return 1
    print(f"alert digest: sent ({len(text)} characters, {time.monotonic() - started:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
