#!/usr/bin/env python3
"""Turn synthetic-monitor results into alerts a person can trust.

The synthetic suite (api/synthetic) runs every ten minutes and writes a
Playwright JSON report. This script carries state from one run to the next and
decides whether anyone is told. The rules, which the tests in
tests/test_synthetic_alerts_*.py hold:

* No single failure alerts. Each run already retries a failing check once;
  a check must then fail on ``fail_after_runs`` consecutive runs to go DOWN.
* State changes only: one message when a check goes down, one when it has
  passed ``recover_after_runs`` runs in a row. Nothing in between.
* One incident, one message. Everything that changed in a run goes in one
  message, and a check whose parent is down (console under login, login under
  site) is listed under the parent instead of alerting on its own.
* A run the runner could not make (no report, no network) changes no check.
  Only a monitor that keeps failing to run is reported, as its own incident.
* Soak: until ``soak_until`` the would-be alerts are recorded and summarised
  in the daily digest instead of sent, so they can be reviewed for false
  positives before anyone relies on them. The drill check is never soaked.
* Everything below an alert (single failures, flaky passes, soak entries)
  goes into at most one digest a day, and only when there is something in it.

Telegram is the delivery channel: XCELSIOR_TG_MONITOR_TOKEN and
XCELSIOR_TG_MONITOR_CHAT_ID (falling back to XCELSIOR_TG_CHAT_ID). A message
that cannot be delivered is kept and retried on the next run, never dropped.

Commands:
  evaluate  advance the state with one scheduled run's report (exit 0 unless
            this script itself fails: alerting is its job, not the run colour)
  gate      judge a single run, as after a deploy: exit 1 and alert if any
            check failed (there is no "next run" to wait for)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

STATE_VERSION = 1
HISTORY_HOURS = 26
OUTBOX_LIMIT = 20
TELEGRAM_LIMIT = 4000
TELEGRAM_API = "https://api.telegram.org"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
MONITOR = "monitor"


# ── Results ──────────────────────────────────────────────────────────


@dataclass
class Result:
    outcome: str  # "pass" | "fail" | "skip"
    flaky: bool = False
    errors: list[str] = field(default_factory=list)


def check_id(file: str) -> str:
    name = Path(file).name
    for suffix in (".spec.ts", ".setup.ts", ".spec.js", ".setup.js"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem


def first_lines(message: str, limit: int = 300) -> str:
    lines = [line.strip() for line in ANSI.sub("", message or "").splitlines() if line.strip()]
    return " / ".join(lines[:2])[:limit]


def _walk_specs(suite: dict, inherited_file: str = ""):
    file = suite.get("file") or inherited_file
    for spec in suite.get("specs") or []:
        yield spec.get("file") or file, spec
    for child in suite.get("suites") or []:
        yield from _walk_specs(child, file)


def check_results(report: dict) -> dict[str, Result]:
    """One outcome per check (spec file): fail if any test failed after its retry."""
    results: dict[str, Result] = {}
    for top in report.get("suites") or []:
        for file, spec in _walk_specs(top):
            cid = check_id(file)
            result = results.setdefault(cid, Result("skip"))
            for test in spec.get("tests") or []:
                status = test.get("status")
                if status == "unexpected":
                    result.outcome = "fail"
                    runs = test.get("results") or []
                    last = runs[-1] if runs else {}
                    error = (last.get("error") or {}).get("message") or ""
                    if not error and last.get("errors"):
                        error = (last["errors"][0] or {}).get("message") or ""
                    title = spec.get("title", "")
                    result.errors.append(
                        f"{title}: {first_lines(error) or last.get('status', 'failed')}"
                    )
                elif status in ("expected", "flaky"):
                    if result.outcome == "skip":
                        result.outcome = "pass"
                    result.flaky = result.flaky or status == "flaky"
    return results


def load_report(path: Path) -> tuple[dict[str, Result] | None, str]:
    """The results, or None and why the run produced nothing usable."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "the run produced no report (the suite did not start)"
    except (OSError, ValueError) as exc:
        return None, f"the report could not be read ({type(exc).__name__})"
    results = check_results(report)
    if not any(r.outcome != "skip" for r in results.values()):
        errors = [first_lines(e.get("message", "")) for e in report.get("errors") or []]
        return None, "no check ran" + (f": {errors[0]}" if errors else "")
    return results, ""


# ── State machine ────────────────────────────────────────────────────


@dataclass
class Event:
    kind: str  # "down" | "recovered"
    check: str
    title: str
    detail: str = ""
    since: str = ""
    children: list[str] = field(default_factory=list)


def iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def human(value: str | None) -> str:
    moment = parse_iso(value)
    return moment.strftime("%Y-%m-%d %H:%M UTC") if moment else "unknown"


def empty_state() -> dict[str, Any]:
    return {
        "version": STATE_VERSION,
        "checks": {},
        "history": [],
        "outbox": [],
        "digest_day": "",
        "soak": {"would_have_sent": [], "runs": 0, "started": "", "ended": False},
    }


def load_state(path: Path | None) -> dict[str, Any]:
    if not path or not path.exists():
        return empty_state()
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return empty_state()
    if state.get("version") != STATE_VERSION:
        return empty_state()
    base = empty_state()
    base.update(state)
    return base


def _check(state: dict, cid: str) -> dict:
    return state["checks"].setdefault(
        cid,
        {
            "status": "unknown",
            "fails": 0,
            "passes": 0,
            "first_fail_at": "",
            "down_since": "",
            "last_error": "",
            "notified": False,
        },
    )


def _title(config: dict, cid: str) -> str:
    if cid == MONITOR:
        return "The synthetic monitor itself"
    return (config.get("checks", {}).get(cid) or {}).get("title") or cid


def _parent(config: dict, cid: str) -> str | None:
    return (config.get("checks", {}).get(cid) or {}).get("parent")


def _ancestor_down(state: dict, config: dict, cid: str) -> str | None:
    seen = set()
    parent = _parent(config, cid)
    while parent and parent not in seen:
        seen.add(parent)
        if state["checks"].get(parent, {}).get("status") == "down":
            return parent
        parent = _parent(config, parent)
    return None


def _step(
    entry: dict, outcome: str, error: str, now: datetime, fail_after: int, recover_after: int
) -> str | None:
    """Advance one check by one outcome; return "down", "recovered" or None."""
    if outcome == "fail":
        entry["fails"] += 1
        entry["passes"] = 0
        if entry["fails"] == 1:
            entry["first_fail_at"] = iso(now)
        entry["last_error"] = error
        if entry["status"] != "down" and entry["fails"] >= fail_after:
            entry["status"] = "down"
            entry["down_since"] = entry["first_fail_at"] or iso(now)
            return "down"
    elif outcome == "pass":
        entry["passes"] += 1
        entry["fails"] = 0
        if entry["status"] == "down" and entry["passes"] >= recover_after:
            entry["status"] = "up"
            return "recovered"
        if entry["status"] == "unknown":
            entry["status"] = "up"
    return None


def advance(
    state: dict,
    results: dict[str, Result] | None,
    config: dict,
    now: datetime,
    *,
    why_void: str = "",
) -> list[Event]:
    """Fold one run into the state. Returns the events a person must hear about."""
    fail_after = int(config.get("fail_after_runs", 2))
    recover_after = int(config.get("recover_after_runs", 2))
    raw: list[Event] = []

    monitor = _check(state, MONITOR)
    if results is None:
        change = _step(
            monitor, "fail", why_void, now, int(config.get("monitor_broken_after_runs", 3)), 1
        )
        if change:
            raw.append(
                Event("down", MONITOR, _title(config, MONITOR), why_void, monitor["down_since"])
            )
        state["history"].append({"at": iso(now), "void": why_void, "results": {}, "flaky": []})
        return _notify(state, config, raw)
    change = _step(monitor, "pass", "", now, 1, 1)
    if change == "recovered":
        raw.append(
            Event("recovered", MONITOR, _title(config, MONITOR), since=monitor["down_since"])
        )

    order = list(config.get("checks", {}))
    by_catalogue = sorted(
        results.items(),
        key=lambda item: (order.index(item[0]) if item[0] in order else len(order), item[0]),
    )
    for cid, result in by_catalogue:
        entry = _check(state, cid)
        error = "; ".join(result.errors)[:600]
        since_before = entry["down_since"]
        change = _step(entry, result.outcome, error, now, fail_after, recover_after)
        if change == "down":
            raw.append(Event("down", cid, _title(config, cid), error, entry["down_since"]))
        elif change == "recovered":
            raw.append(Event("recovered", cid, _title(config, cid), since=since_before))

    state["history"].append(
        {
            "at": iso(now),
            "results": {cid: r.outcome for cid, r in results.items()},
            "flaky": sorted(cid for cid, r in results.items() if r.flaky),
        }
    )
    return _notify(state, config, raw)


def _notify(state: dict, config: dict, raw: list[Event]) -> list[Event]:
    """Apply one-incident-one-message: fold children under a down parent."""
    events: list[Event] = []
    by_check = {e.check: e for e in raw}
    for event in raw:
        entry = _check(state, event.check)
        ancestor = _ancestor_down(state, config, event.check)
        if event.kind == "down":
            if ancestor:
                entry["notified"] = False
                parent_event = by_check.get(ancestor)
                if parent_event and parent_event.kind == "down":
                    parent_event.children.append(event.title)
                continue
            entry["notified"] = True
            events.append(event)
        else:
            if entry.get("notified"):
                events.append(event)
            entry["notified"] = False
    # A parent that recovered releases children still down on their own.
    for event in list(events):
        if event.kind != "recovered":
            continue
        for cid, entry in state["checks"].items():
            if (
                entry.get("status") == "down"
                and not entry.get("notified")
                and _parent(config, cid) == event.check
                and not _ancestor_down(state, config, cid)
            ):
                entry["notified"] = True
                events.append(
                    Event(
                        "down",
                        cid,
                        _title(config, cid),
                        entry.get("last_error", ""),
                        entry.get("down_since", ""),
                    )
                )
    return events


# ── Messages ─────────────────────────────────────────────────────────


def _duration(since: str | None, now: datetime) -> str:
    start = parse_iso(since)
    if not start:
        return "an unknown time"
    minutes = max(1, int((now - start).total_seconds() // 60))
    if minutes < 120:
        return f"{minutes} min"
    return f"{minutes / 60:.1f} h"


def render(events: list[Event], now: datetime, run_url: str, label: str = "") -> str:
    tag = f" [{label}]" if label else ""
    downs = [e for e in events if e.kind == "down"]
    ups = [e for e in events if e.kind == "recovered"]
    lines: list[str] = []
    if downs:
        names = ", ".join(e.title for e in downs)
        lines.append(f"Xcelsior DOWN{tag}: {names}")
        for e in downs:
            lines.append("")
            lines.append(f"What: {e.title} ({e.check}) failed on consecutive runs.")
            if e.detail:
                lines.append(f"Observed: {e.detail}")
            lines.append(f"Since: {human(e.since)} (first failure)")
            if e.children:
                lines.append(f"Also failing, same cause: {', '.join(e.children)}")
    if ups:
        if lines:
            lines.append("")
        lines.append(f"Xcelsior RECOVERED{tag}: {', '.join(e.title for e in ups)}")
        for e in ups:
            lines.append(
                f"{e.title} was down for {_duration(e.since, now)} (since {human(e.since)})."
            )
    lines.append("")
    lines.append(f"When: {now.strftime('%Y-%m-%d %H:%M UTC')}")
    if run_url:
        lines.append(f"Logs: {run_url}")
    return "\n".join(lines)[:TELEGRAM_LIMIT]


# ── Digest ───────────────────────────────────────────────────────────


def prune_history(state: dict, now: datetime) -> None:
    cutoff = now - timedelta(hours=HISTORY_HOURS)
    state["history"] = [h for h in state["history"] if (parse_iso(h.get("at")) or now) >= cutoff]
    soak = state["soak"]
    soak["would_have_sent"] = [
        w for w in soak["would_have_sent"] if (parse_iso(w.get("at")) or now) >= cutoff
    ]


def build_digest(state: dict, config: dict, now: datetime) -> str | None:
    """Yesterday's noise, in one message, or None when there was none."""
    since = now - timedelta(hours=24)
    window = [h for h in state["history"] if (parse_iso(h.get("at")) or now) >= since]
    runs = [h for h in window if not h.get("void")]
    void = len(window) - len(runs)
    failures: dict[str, int] = {}
    flaky: dict[str, int] = {}
    for h in runs:
        for cid, outcome in (h.get("results") or {}).items():
            if outcome == "fail":
                failures[cid] = failures.get(cid, 0) + 1
        for cid in h.get("flaky") or []:
            flaky[cid] = flaky.get(cid, 0) + 1
    down = [_title(config, cid) for cid, e in state["checks"].items() if e.get("status") == "down"]
    soaked = [
        w for w in state["soak"]["would_have_sent"] if (parse_iso(w.get("at")) or now) >= since
    ]
    if not (failures or flaky or down or soaked or void):
        return None
    lines = [
        f"Xcelsior synthetic monitor, daily digest ({len(runs)} runs in 24 h). Nothing here needs action now."
    ]
    if down:
        lines.append(f"Still down (already alerted): {', '.join(down)}")
    if failures:
        lines.append(
            "Failed then passed again (below the alert threshold): "
            + ", ".join(f"{_title(config, c)} x{n}" for c, n in sorted(failures.items()))
        )
    if flaky:
        lines.append(
            "Passed only on retry: "
            + ", ".join(f"{_title(config, c)} x{n}" for c, n in sorted(flaky.items()))
        )
    if void:
        lines.append(f"Runs that could not check anything: {void}")
    if soaked:
        lines.append(
            f"Soak (alerts not yet live, until {human(config.get('soak_until'))}): {len(soaked)} would-be alert(s):"
        )
        lines.extend(f"- {human(w['at'])}: {w['text'].splitlines()[0]}" for w in soaked[-10:])
    return "\n".join(lines)[:TELEGRAM_LIMIT]


# ── Delivery ─────────────────────────────────────────────────────────


def deliver(text: str, *, token: str, chat_id: str, timeout: float = 15) -> bool:
    if not token or not chat_id:
        print(
            "telegram: XCELSIOR_TG_MONITOR_TOKEN or the chat id is not set; message kept",
            file=sys.stderr,
        )
        return False
    request = urllib.request.Request(
        f"{TELEGRAM_API}/bot{token}/sendMessage",
        data=json.dumps(
            {"chat_id": chat_id, "text": text, "disable_web_page_preview": True}
        ).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.load(response)
    except urllib.error.HTTPError as exc:
        # Never print the URL: it carries the bot token.
        print(f"telegram: delivery refused (HTTP {exc.code})", file=sys.stderr)
        return False
    except (OSError, ValueError) as exc:
        print(f"telegram: delivery failed ({type(exc).__name__})", file=sys.stderr)
        return False
    return bool(body.get("ok"))


def telegram_from_env() -> tuple[str, str]:
    token = os.environ.get("XCELSIOR_TG_MONITOR_TOKEN", "").strip()
    chat = (
        os.environ.get("XCELSIOR_TG_MONITOR_CHAT_ID") or os.environ.get("XCELSIOR_TG_CHAT_ID") or ""
    ).strip()
    return token, chat


# ── Commands ─────────────────────────────────────────────────────────


def in_soak(config: dict, now: datetime) -> bool:
    until = config.get("soak_until")
    if not until:
        return False
    return now < datetime.fromisoformat(until.replace("Z", "+00:00"))


def evaluate(args: argparse.Namespace) -> int:
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    now = (
        datetime.fromisoformat(args.now.replace("Z", "+00:00"))
        if args.now
        else datetime.now(timezone.utc)
    )
    state = load_state(Path(args.state_in) if args.state_in else None)
    restored = bool(args.state_in and Path(args.state_in).exists())

    if args.void:
        results, why = None, f"the runner could not reach the internet ({args.void})"
    else:
        results, why = load_report(Path(args.report))
    events = advance(state, results, config, now, why_void=why)

    drill_checks = {cid for cid, c in config.get("checks", {}).items() if c.get("drill")}
    window = in_soak(config, now)
    soak = window and not args.live
    to_send: list[str] = []
    soaked: list[str] = []
    live = [e for e in events if e.check in drill_checks or not soak]
    held = [e for e in events if e not in live]
    if live:
        to_send.append(
            render(
                live,
                now,
                args.run_url,
                "drill" if all(e.check in drill_checks for e in live) else "",
            )
        )
    if held:
        text = render(held, now, args.run_url, "soak")
        soaked.append(text)
        state["soak"]["would_have_sent"].append({"at": iso(now), "text": text})

    if window:
        if soak:
            state["soak"]["runs"] += 1
            state["soak"]["started"] = state["soak"]["started"] or iso(now)
    elif state["soak"]["started"] and not state["soak"]["ended"]:
        state["soak"]["ended"] = True
        to_send.append(
            "Xcelsior synthetic monitor: the soak is over and alerts are live.\n"
            f"Soak: {state['soak']['runs']} runs since {human(state['soak']['started'])}; "
            "would-be alerts were in the daily digests.\n"
            "From now on a message here means a customer-facing check has failed on consecutive runs."
        )

    prune_history(state, now)
    today = now.strftime("%Y-%m-%d")
    if now.hour >= int(config.get("digest_hour_utc", 13)) and state["digest_day"] != today:
        state["digest_day"] = today
        digest = build_digest(state, config, now)
        if digest:
            to_send.append(digest)

    token, chat = telegram_from_env()
    outbox = list(state.get("outbox") or []) + to_send
    unsent: list[str] = []
    for text in outbox:
        if args.dry_run:
            print("--- would send ---\n" + text)
        elif not deliver(text, token=token, chat_id=chat):
            unsent.append(text)
    state["outbox"] = unsent[-OUTBOX_LIMIT:]

    if args.state_out:
        Path(args.state_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.state_out).write_text(
            json.dumps(state, indent=1, sort_keys=True), encoding="utf-8"
        )
    write_summary(args.summary, state, results, events, why, soak, soaked, restored, unsent, config)
    for text in to_send:
        print(text, end="\n\n")
    return 0


def write_summary(
    path, state, results, events, why, soak, soaked, restored, unsent, config
) -> None:
    lines = ["## Synthetic monitor", ""]
    if not restored:
        lines.append(
            "> No previous state was restored: consecutive-failure counts start from this run."
        )
    if soak:
        lines.append(
            f"> Soak until {human(config.get('soak_until'))}: alerts are recorded, not sent."
        )
    if why:
        lines.append(f"**This run checked nothing:** {why}")
    if results:
        lines += ["", "| Check | This run | State | Consecutive fails |", "|---|---|---|---|"]
        for cid, r in sorted(results.items()):
            entry = state["checks"].get(cid, {})
            mark = r.outcome + (" (flaky)" if r.flaky else "")
            lines.append(
                f"| {_title(config, cid)} (`{cid}`) | {mark} | {entry.get('status')} | {entry.get('fails', 0)} |"
            )
        failing = [(cid, r) for cid, r in sorted(results.items()) if r.errors]
        if failing:
            lines += ["", "### Failures this run", ""]
            lines += [f"- `{cid}`: {err}" for cid, r in failing for err in r.errors]
    if events:
        lines += ["", "### State changes", ""] + [f"- {e.kind.upper()}: {e.title}" for e in events]
    if soaked:
        lines += ["", "### Would have alerted (soak)", "", "```", *soaked, "```"]
    if unsent:
        lines += [
            "",
            f"**{len(unsent)} message(s) could not be delivered; kept for the next run.**",
        ]
    text = "\n".join(lines) + "\n"
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text)
    else:
        print(text)


def gate(args: argparse.Namespace) -> int:
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    now = datetime.now(timezone.utc)
    results, why = load_report(Path(args.report))
    label = args.label or "post-deploy smoke"
    if results is None:
        text = f"Xcelsior DEPLOY FAILED [{label}]: the smoke test could not run: {why}\nWhen: {now:%Y-%m-%d %H:%M UTC}"
        failed = True
    else:
        bad = {cid: r for cid, r in results.items() if r.outcome == "fail" and cid != "drill"}
        failed = bool(bad)
        lines = [
            f"Xcelsior DEPLOY FAILED [{label}]: {', '.join(_title(config, c) for c in sorted(bad))}"
        ]
        for cid, r in sorted(bad.items()):
            lines.append(f"- {_title(config, cid)}: {'; '.join(r.errors)[:400]}")
        lines.append(f"When: {now:%Y-%m-%d %H:%M UTC}")
        if args.run_url:
            lines.append(f"Logs: {args.run_url}")
        lines.append(
            "The deploy is marked failed. Roll back with: api/scripts/deploy.sh --rollback"
        )
        text = "\n".join(lines)
        for cid, r in sorted(results.items()):
            print(
                f"{'FAIL' if r.outcome == 'fail' else r.outcome.upper():5} {cid}"
                + (f": {r.errors[0]}" if r.errors else "")
            )
    if not failed:
        print(f"{label}: every check passed")
        return 0
    print(text, file=sys.stderr)
    if not args.dry_run:
        token, chat = telegram_from_env()
        if not deliver(text, token=token, chat_id=chat):
            print("the deploy failure alert could not be delivered", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    default_config = str(Path(__file__).resolve().parents[1] / "synthetic" / "alerting.json")

    ev = sub.add_parser("evaluate", help="advance alert state with one scheduled run")
    ev.add_argument("--report", default="api/synthetic/results/report.json")
    ev.add_argument("--config", default=default_config)
    ev.add_argument("--state-in")
    ev.add_argument("--state-out")
    ev.add_argument("--run-url", default="")
    ev.add_argument("--summary", default=os.environ.get("GITHUB_STEP_SUMMARY", ""))
    ev.add_argument("--void", default="", help="the runner's own connectivity check failed: reason")
    ev.add_argument("--now", default="", help="ISO time, for tests")
    ev.add_argument("--live", action="store_true", help="ignore the soak window")
    ev.add_argument("--dry-run", action="store_true", help="print messages instead of sending them")
    ev.set_defaults(func=evaluate)

    gt = sub.add_parser("gate", help="fail (and alert) if any check failed in this one run")
    gt.add_argument("--report", default="api/synthetic/results/report.json")
    gt.add_argument("--config", default=default_config)
    gt.add_argument("--label", default="")
    gt.add_argument("--run-url", default="")
    gt.add_argument("--dry-run", action="store_true")
    gt.set_defaults(func=gate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
