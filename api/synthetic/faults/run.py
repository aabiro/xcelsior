#!/usr/bin/env python3
"""The fault drill: does the synthetic monitor catch what it exists to catch?

Runs the monitor through proxy.py against production, first with no fault
(the baseline: production as it is right now), then once per fault in
catalogue.json, and scores each fault:

  caught         the fault's check failed, and the failure is new: the check
                 passed in the baseline, or the fault's marker is among the
                 problems it reported (for a check production already fails)
  escaped        the fault fired and the check still passed
  not exercised  the fault never fired: the monitor never made the call the
                 fault breaks. That is an escape too.
  inconclusive   the check failed although the fault never fired

For each caught fault it also replays what the alerting would do now: the
baseline twice (production's steady state), then the fault's report twice,
through api/scripts/synthetic_alerts.py. A critical check must produce a
DOWN or WORSE message; a warning only its row in the alert ledger.

Production is never changed (proxy.py answers every write a fault is about
itself). The drill signs in, though: the login check, the session check and
the sign-up probes count against the API's 10 sign-ins per five minutes per
IP, so runs are paced to --sign-ins per five minutes.

  set -a; . ./.env.audit; set +a        # AUDIT_EMAIL, AUDIT_PASSWORD
  python3 api/synthetic/faults/run.py --out /tmp/drill            # everything
  python3 api/synthetic/faults/run.py --out /tmp/drill --only ledger_broken,mcp_down --reuse-baseline

Needs mitmdump (by default through `uv tool run --from mitmproxy`; set
MITMDUMP to use another) and the monitor's npm packages.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

HERE = Path(__file__).resolve().parent
SYNTHETIC = HERE.parent
ROOT = SYNTHETIC.parents[1]
CATALOGUE = json.loads((HERE / "catalogue.json").read_text(encoding="utf-8"))["faults"]
ALERTING = json.loads((SYNTHETIC / "alerting.json").read_text(encoding="utf-8"))
ANSI = re.compile(r"\x1b\[[0-9;]*m")
PORTS = (8899, 8898)

_spec = importlib.util.spec_from_file_location(
    "synthetic_alerts", ROOT / "api/scripts/synthetic_alerts.py"
)
assert _spec is not None and _spec.loader is not None
alerts = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = alerts
_spec.loader.exec_module(alerts)

#: Which Playwright project runs each check file (site runs in both lanes; the vital one is used).
PROJECT = {
    "console": "console",
    "dashboard": "sweep-console",
    **{f: "sweep" for f in ("exposure", "payments", "api", "pages", "hardening")},
}
NEEDS_LOGIN = {"console", "sweep-console"}
#: Sign-ins a run spends, worst case (the API counts registrations as sign-ins).
SIGN_INS = {"login": 1, "session": 1, "signup": 2}


def projects_for(files: list[str]) -> tuple[list[str], list[str]]:
    projects = sorted({PROJECT.get(f, "outside") for f in files})
    filters = [rf"checks/{f}\.spec\.ts" for f in files]
    if NEEDS_LOGIN & set(projects):
        filters.append(r"checks/login\.setup\.ts")
    return projects, filters


def sign_ins(files: list[str], projects: list[str]) -> int:
    cost = sum(SIGN_INS.get(f, 0) for f in files)
    return cost + (SIGN_INS["login"] if NEEDS_LOGIN & set(projects) else 0)


class Pacer:
    """At most `budget` sign-ins in any five minutes."""

    def __init__(self, budget: int):
        self.budget = budget
        self.spent: collections.deque[tuple[float, int]] = collections.deque()

    def wait_for(self, cost: int) -> None:
        while True:
            now = time.monotonic()
            while self.spent and now - self.spent[0][0] > 305:
                self.spent.popleft()
            if sum(c for _, c in self.spent) + cost <= self.budget or not self.spent:
                break
            pause = 306 - (now - self.spent[0][0])
            print(f"   (pacing sign-ins: waiting {pause:.0f} s)", flush=True)
            time.sleep(max(1.0, pause))
        if cost:
            self.spent.append((time.monotonic(), cost))


def port_open(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def run_monitor(
    label: str, faults: list[str], files: list[str], grep: str, out: Path, temp: Path
) -> Path:
    """One monitor run through the proxy; returns its output directory."""
    directory = out / label
    directory.mkdir(parents=True, exist_ok=True)
    for stale in ("report.json", "hits.tsv"):
        (directory / stale).unlink(missing_ok=True)
    if any(port_open(p) for p in PORTS):
        raise SystemExit(f"ports {PORTS} are in use: is another drill (or mitmdump) running?")
    mitmdump = shlex.split(os.environ.get("MITMDUMP", "uv tool run --from mitmproxy mitmdump"))
    proxy = subprocess.Popen(
        [
            *mitmdump,
            "-q",
            "--mode",
            "reverse:https://xcelsior.ca@8899",
            "--mode",
            "reverse:https://mcp.xcelsior.ca@8898",
            "--set",
            "keep_host_header=false",
            "-s",
            str(HERE / "proxy.py"),
        ],
        env={**os.environ, "FAULTS": ",".join(faults), "FAULT_LOG": str(directory / "hits.tsv")},
        stdout=open(directory / "proxy.log", "w"),  # noqa: SIM115 - closed with the process
        stderr=subprocess.STDOUT,
    )
    try:
        for _ in range(120):
            if all(port_open(p) for p in PORTS):
                break
            time.sleep(0.5)
        else:
            raise SystemExit(f"the proxy did not start; see {directory / 'proxy.log'}")
        projects, filters = projects_for(files)
        command = [
            "npx",
            "playwright",
            "test",
            "--retries=0",
            *(f"--project={p}" for p in projects),
            *filters,
        ]
        if grep:
            command += ["--grep", grep]
        env = {
            **os.environ,
            "SYNTHETIC_BASE_URL": "http://localhost:8899",
            "SYNTHETIC_MCP_URL": "http://localhost:8898/mcp",
            "SYNTHETIC_OUTPUT_DIR": str(directory),
            "RUNNER_TEMP": str(temp),
            "CI": "",
        }
        with open(directory / "stdout.log", "w") as log:
            subprocess.run(
                command, cwd=SYNTHETIC, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1500
            )
    finally:
        proxy.terminate()
        try:
            proxy.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proxy.kill()
    return directory


def tests_of(report_path: Path) -> dict[tuple[str, str], dict]:
    """(check, title) → {status, message, problems} for every test in a report."""
    if not report_path.exists():
        return {}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    found = {}
    for top in report.get("suites") or []:
        for file, spec in alerts._walk_specs(top):
            for test in spec.get("tests") or []:
                runs = test.get("results") or []
                last = runs[-1] if runs else {}
                message = ANSI.sub("", ((last.get("error") or {}).get("message") or ""))
                problems = [
                    a.get("description", "")
                    for a in (last.get("annotations") or test.get("annotations") or [])
                    if a.get("type") == "problem"
                ]
                found[(alerts.check_id(file), spec.get("title", ""))] = {
                    "status": test.get("status"),
                    "message": message,
                    "problems": problems,
                }
    return found


def fired(directory: Path, fault: str) -> int:
    try:
        return sum(1 for line in open(directory / "hits.tsv") if line.split("\t")[0] == fault)
    except FileNotFoundError:
        return 0


def newly_failed(tests: dict, baseline: dict, check: str, marker: str = "") -> list[str]:
    """Titles of the check's tests that fail now and did not, or fail now with the marker."""
    out = []
    for (cid, title), t in tests.items():
        if cid != check or t["status"] != "unexpected":
            continue
        before = baseline.get((cid, title), {})
        if before.get("status") != "unexpected":
            out.append(title)
        elif marker and (marker in t["message"] or any(marker in p for p in t["problems"])):
            out.append(title)
    return out


def replay_alerts(baseline_report: Path, report: Path, check: str) -> str:
    """What the check's lane would send if production went from the baseline to this run."""
    lane = ALERTING["checks"][check]["lane"]
    state = alerts.empty_state()
    now = datetime(2027, 1, 4, 9, 0, tzinfo=timezone.utc)
    step = timedelta(minutes=15 if lane == "sweep" else 10)
    for path in (baseline_report, baseline_report):
        alerts.advance(state, alerts.load_report(path)[0], ALERTING, now)
        now += step
    sent = []
    for _ in range(2):
        results, why = alerts.load_report(report)
        events = alerts.advance(state, results, ALERTING, now, why_void=why)
        events = [
            e
            for e in events
            if (e.check == alerts.MONITOR or alerts._lane(ALERTING, e.check) == lane)
            and alerts._severity(ALERTING, e.check) == "critical"
        ]
        if events:
            sent.append(alerts.render(events, now, "", "", ALERTING))
        now += step
    mine = [m for m in sent if f"({check})" in m or ALERTING["checks"][check]["title"] in m]
    if mine:
        return mine[-1].splitlines()[0]
    if alerts._severity(ALERTING, check) == "warning":
        payload = alerts.ledger_payload(state, ALERTING, lane, now, "")
        row = next((c for c in payload["checks"] if c["check"] == check), None)
        return (
            "ledger row: down (warning, no message)"
            if row and row["status"] == "down"
            else "NOTHING recorded"
        )
    return "NO MESSAGE"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--only", default="", help="comma-separated fault names")
    parser.add_argument("--reuse-baseline", action="store_true")
    parser.add_argument(
        "--sign-ins", type=int, default=7, help="per five minutes (the API allows 10)"
    )
    args = parser.parse_args(argv)

    os.environ.setdefault("SYNTHETIC_EMAIL", os.environ.get("AUDIT_EMAIL", ""))
    os.environ.setdefault("SYNTHETIC_PASSWORD", os.environ.get("AUDIT_PASSWORD", ""))
    if not (os.environ["SYNTHETIC_EMAIL"] and os.environ["SYNTHETIC_PASSWORD"]):
        raise SystemExit(
            "set SYNTHETIC_EMAIL and SYNTHETIC_PASSWORD (or AUDIT_EMAIL and AUDIT_PASSWORD)"
        )
    out: Path = args.out.resolve()
    temp = out / "runner-temp"
    temp.mkdir(parents=True, exist_ok=True)
    pacer = Pacer(args.sign_ins)
    chosen = [f for f in args.only.split(",") if f] or list(CATALOGUE)
    unknown = sorted(set(chosen) - set(CATALOGUE))
    if unknown:
        raise SystemExit(f"not in catalogue.json: {unknown}")

    # The baseline runs what the chosen faults run (all of it for a full drill).
    every_file = sorted({f for name in chosen for f in CATALOGUE[name]["files"]} | {"site"})
    if not (args.reuse_baseline and (out / "baseline" / "report.json").exists()):
        projects, _ = projects_for(every_file)
        pacer.wait_for(sign_ins(every_file, projects) + 1)
        started = time.monotonic()
        print("baseline: every check, no fault ...", flush=True)
        run_monitor("baseline", [], every_file, "", out, temp)
        print(f"   {time.monotonic() - started:.0f} s", flush=True)
    baseline = tests_of(out / "baseline" / "report.json")
    if not baseline:
        raise SystemExit("the baseline produced no report; see its stdout.log")
    failing = sorted({f"{c}: {t}" for (c, t), v in baseline.items() if v["status"] == "unexpected"})

    rows = []
    for name in chosen:
        fault = CATALOGUE[name]
        projects, _ = projects_for(fault["files"])
        pacer.wait_for(sign_ins(fault["files"], projects))
        started = time.monotonic()
        directory = run_monitor(name, [name], fault["files"], fault.get("grep", ""), out, temp)
        tests = tests_of(directory / "report.json")
        hits = fired(directory, name)
        caught = newly_failed(tests, baseline, fault["check"], fault.get("marker", ""))
        if not tests:
            verdict = "harness error"
        elif caught:
            verdict = "caught" if hits else "inconclusive"
        else:
            verdict = "escaped" if hits else "not exercised"
        collateral = sorted(
            {
                c
                for c in {cid for cid, _ in tests}
                if c != fault["check"] and newly_failed(tests, baseline, c)
            }
        )
        alert = (
            replay_alerts(
                out / "baseline" / "report.json", directory / "report.json", fault["check"]
            )
            if caught
            else ""
        )
        failure = next(
            (tests[(fault["check"], t)]["message"].strip().splitlines()[0][:200] for t in caught),
            "",
        )
        rows.append(
            {
                "fault": name,
                "check": fault["check"],
                "verdict": verdict,
                "fired": hits,
                "alert": alert,
                "collateral": collateral,
                "failure": failure,
                "stands_for": fault["stands_for"],
                "seconds": round(time.monotonic() - started),
            }
        )
        print(f"{verdict:14} {name:34} {fault['check']:12} fired={hits:<3} {alert}", flush=True)

    score = collections.Counter(r["verdict"] for r in rows)
    (out / "scorecard.json").write_text(
        json.dumps({"baseline_failing": failing, "faults": rows, "score": score}, indent=1),
        encoding="utf-8",
    )
    lines = [
        "# Fault drill",
        "",
        f"{score['caught']} of {len(rows)} faults caught"
        + "".join(f", {n} {v}" for v, n in sorted(score.items()) if v != "caught")
        + ".",
        "",
        "Production was already failing these in the baseline (they are real, and a fault in the same "
        "check counts only if its marker shows up among the problems):",
        "",
        *(f"- {f}" for f in failing or ["nothing"]),
        "",
        "| Fault | Stands for | Check | Verdict | What would be sent | Also failed |",
        "|---|---|---|---|---|---|",
        *(
            f"| `{r['fault']}` | {r['stands_for']} | {r['check']} | {r['verdict']} | {r['alert'] or '-'} "
            f"| {', '.join(r['collateral']) or '-'} |"
            for r in rows
        ),
    ]
    (out / "scorecard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{lines[2]}\nScorecard: {out / 'scorecard.md'}")
    return 0 if score["caught"] == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
