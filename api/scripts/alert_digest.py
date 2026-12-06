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
bigger alert explains them. That holds for the cleared list too, which comes
from Prometheus's alert history rather than Alertmanager: Alertmanager's own
inhibit rules (read from its /api/v2/status) are applied to that history, so on
a tower-outage day the exporter-down warnings TowerHostDown explains are not
listed. A warning counts as explained when every minute it fired was inhibited
or within EXPLAINED_GRACE of an inhibited minute: a symptom is often seen a few
minutes before its cause fires, and clears a few minutes after it.

When the digest is sent, it also says how many alerts in the alert ledger
(control_plane/ops_alerts.py) nobody has triaged yet. A non-empty queue alone
sends nothing. When there is nothing to say, nothing is sent.

Environment: TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID (EnvironmentFile
/etc/xcelsior/alert-digest.env). Prometheus and Alertmanager are read on
loopback.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

TELEGRAM_API = "https://api.telegram.org"
LIMIT = 4000
#: Uninhibited minutes this close to an inhibited one are the same incident.
EXPLAINED_GRACE = 15 * 60
#: Prometheus refuses a range query of more than 11,000 points per series.
MAX_POINTS = 10_000
_MATCHER = re.compile(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*(=~|!~|!=|=)\s*(.*?)\s*$")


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


def fired_today(prometheus: str, hours: int, end: float | None = None) -> list[dict]:
    """Every alert that fired in the window, critical ones included, with when.

    Each item is ``{"labels": ..., "times": [...]}``: the alert's labels, and
    the evaluation steps at which it was firing. Critical alerts are here as
    the possible causes of warnings; only warnings are listed as cleared.
    """
    end = math.floor(time.time() if end is None else end)
    step = max(30, math.ceil(hours * 3600 / MAX_POINTS))
    params = {
        "query": 'ALERTS{alertstate="firing"}',
        "start": str(end - hours * 3600),
        "end": str(end),
        "step": f"{step}s",
    }
    body = get_json(f"{prometheus}/api/v1/query_range?" + urllib.parse.urlencode(params))
    if not isinstance(body, dict) or body.get("status") != "success":
        raise ValueError("Prometheus did not answer the ALERTS query")
    fired = []
    for series in body["data"]["result"]:
        labels = {k: v for k, v in series["metric"].items() if k not in ("__name__", "alertstate")}
        fired.append(
            {"labels": labels, "times": sorted(int(float(t)) for t, _ in series["values"])}
        )
    return fired


def _matcher(text: str):
    found = _MATCHER.match(text.strip().strip("{}"))
    if not found:
        raise ValueError(f"unreadable matcher {text!r}")
    name, op, value = found.groups()
    if value.startswith('"') and value.endswith('"') and len(value) >= 2:
        value = json.loads(value)
    return name, op, value


def _rule_side(rule: dict, side: str) -> list[tuple[str, str, str]]:
    matchers = [_matcher(m) for m in rule.get(f"{side}_matchers") or []]
    matchers += [(k, "=", str(v)) for k, v in (rule.get(f"{side}_match") or {}).items()]
    matchers += [(k, "=~", str(v)) for k, v in (rule.get(f"{side}_match_re") or {}).items()]
    return matchers


def inhibit_rules(alertmanager: str) -> list[dict]:
    """Alertmanager's inhibit rules, from the configuration it is running."""
    import yaml  # PyYAML; the host's python3 has it (python3-yaml)

    status = get_json(f"{alertmanager}/api/v2/status")
    if not isinstance(status, dict):
        raise ValueError("Alertmanager answered without a status")
    config = yaml.safe_load(status["config"]["original"]) or {}
    return [
        {
            "source": _rule_side(rule, "source"),
            "target": _rule_side(rule, "target"),
            "equal": list(rule.get("equal") or []),
        }
        for rule in config.get("inhibit_rules") or []
    ]


def _matches(matchers: list[tuple[str, str, str]], labels: dict[str, str]) -> bool:
    for name, op, value in matchers:
        actual = labels.get(name, "")
        if op == "=" and actual != value:
            return False
        if op == "!=" and actual == value:
            return False
        if op in ("=~", "!~") and bool(re.fullmatch(value, actual)) != (op == "=~"):
            return False
    return True


def explained(fired: list[dict], rules: list[dict]) -> set[int]:
    """Indexes of the alerts in `fired` that another firing alert explains throughout."""
    firing_at: dict[int, list[dict[str, str]]] = {}
    for alert in fired:
        for moment in alert["times"]:
            firing_at.setdefault(moment, []).append(alert["labels"])
    out = set()
    for index, alert in enumerate(fired):
        target = alert["labels"]
        relevant = [rule for rule in rules if _matches(rule["target"], target)]
        if not relevant:
            continue
        inhibited = [
            moment
            for moment in alert["times"]
            if any(
                source is not target
                and _matches(rule["source"], source)
                and all(source.get(name, "") == target.get(name, "") for name in rule["equal"])
                for rule in relevant
                for source in firing_at.get(moment, [])
            )
        ]
        if not inhibited:
            continue

        def near(moment: int) -> bool:
            at = bisect.bisect_left(inhibited, moment)
            return any(
                abs(inhibited[i] - moment) <= EXPLAINED_GRACE
                for i in (at - 1, at)
                if 0 <= i < len(inhibited)
            )

        if all(near(moment) for moment in alert["times"]):
            out.add(index)
    return out


def untriaged_count(prometheus: str) -> int | None:
    """Alerts in the alert ledger nobody has triaged, or None when unknown."""
    try:
        body = get_json(
            f"{prometheus}/api/v1/query?"
            + urllib.parse.urlencode({"query": "max(xcelsior_ops_alerts_untriaged)"}),
            timeout=10,
        )
        (sample,) = body["data"]["result"]  # type: ignore[index]
        return int(float(sample["value"][1]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _when(value: str) -> str:
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _where(labels: dict[str, str]) -> str:
    parts = [labels[k] for k in ("instance", "mountpoint", "service", "host") if labels.get(k)]
    return f" ({', '.join(parts)})" if parts else ""


def build(
    active: list[dict],
    fired: list[dict],
    hours: int,
    rules: list[dict] | None = None,
    untriaged: int | None = None,
) -> str | None:
    warnings = [a for a in active if a.get("labels", {}).get("severity") != "critical"]
    criticals = [a for a in active if a.get("labels", {}).get("severity") == "critical"]
    firing_names = {
        (a["labels"].get("alertname"), _where(a["labels"])) for a in active if a.get("labels")
    }
    skip = explained(fired, rules or [])
    cleared = sorted(
        {
            (alert["labels"].get("alertname", "?"), _where(alert["labels"]))
            for index, alert in enumerate(fired)
            if index not in skip
            and alert["labels"].get("severity") != "critical"
            and (alert["labels"].get("alertname"), _where(alert["labels"])) not in firing_names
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
    if untriaged:
        lines += [
            "",
            f"Alert ledger: {untriaged} alert(s) nobody has triaged yet"
            " (api/scripts/alert_queue.py list).",
        ]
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
        rules = inhibit_rules(args.alertmanager)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        # Better a digest with a redundant line than no digest.
        print(
            f"alert digest: inhibit rules unreadable, cleared list unfiltered ({type(exc).__name__})",
            file=sys.stderr,
        )
        rules = []
    try:
        text = build(
            active_alerts(args.alertmanager),
            fired_today(args.prometheus, args.hours),
            args.hours,
            rules,
            untriaged_count(args.prometheus),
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
