#!/usr/bin/env python3
"""Record when the synthetic monitor last ran, so Prometheus notices if it stops.

The synthetic monitor watches production from GitHub's runners in three
lanes, each its own workflow (.github/workflows/synthetic.yml, the journeys
every ten minutes; synthetic-sweep.yml, every page and route every fifteen;
synthetic-canary.yml, real resources made and removed every thirty). This is
the other half: production watches the monitor. A systemd timer runs this every
five minutes; it asks GitHub's public API when the last scheduled run of each
workflow finished successfully and writes the oldest of those times to node
exporter's textfile directory, so any lane falling silent is noticed. The rule
XcelsiorSyntheticMonitorSilent fires when it is over an hour old. A lane that
runs less often is given its extra interval as grace (``WORKFLOWS``): its time
counts that much later, so it is silent after an hour plus the grace.

A successful run is the monitor working, whatever the site's state: the
workflow stays green when checks fail and goes red only when the monitor
itself broke. A run skipped because the switch is off is not a run.

The check time is written separately, so "GitHub could not be asked" (a rate
limit, a network fault on this host) is never mistaken for "the monitor is
silent".
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
import tempfile
import time
import urllib.error
import urllib.request

REPOSITORY = "aabiro/xcelsior"
#: Each lane's workflow, and the seconds of grace its cadence needs beyond the
#: rule's hour (the canary runs every thirty minutes, the others every ten or fifteen).
WORKFLOWS = {"synthetic.yml": 0, "synthetic-sweep.yml": 0, "synthetic-canary.yml": 1800}
TEXTFILE = Path("/var/lib/node_exporter/textfile_collector/xcelsior_synthetic.prom")
USER_AGENT = "XcelsiorSyntheticHeartbeat/1.0 (+https://github.com/aabiro/xcelsior)"


def last_successful_run(
    repository: str, workflow: str, *, api: str, timeout: float
) -> float | None:
    """Finish time of the newest successful scheduled run, or None if there is none."""
    url = (
        f"{api}/repos/{repository}/actions/workflows/{workflow}/runs"
        "?event=schedule&status=success&per_page=1"
    )
    request = urllib.request.Request(
        url, headers={"Accept": "application/vnd.github+json", "User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.load(response)
    runs = body.get("workflow_runs")
    if not isinstance(runs, list):
        raise ValueError("GitHub answered without workflow_runs")
    if not runs:
        return None
    finished = runs[0].get("updated_at")
    return datetime.fromisoformat(str(finished).replace("Z", "+00:00")).timestamp()


def render(last_run: float | None, checked_at: float | None, previous: dict[str, float]) -> str:
    lines = [
        "# HELP xcelsior_synthetic_last_run_timestamp_seconds When the last scheduled synthetic-monitor run finished successfully.",
        "# TYPE xcelsior_synthetic_last_run_timestamp_seconds gauge",
    ]
    run = (
        last_run
        if last_run is not None
        else previous.get("xcelsior_synthetic_last_run_timestamp_seconds")
    )
    if run is not None:
        lines.append(f"xcelsior_synthetic_last_run_timestamp_seconds {run:.0f}")
    lines += [
        "# HELP xcelsior_synthetic_heartbeat_check_timestamp_seconds When GitHub last answered the heartbeat's question.",
        "# TYPE xcelsior_synthetic_heartbeat_check_timestamp_seconds gauge",
    ]
    check = (
        checked_at
        if checked_at is not None
        else previous.get("xcelsior_synthetic_heartbeat_check_timestamp_seconds")
    )
    if check is not None:
        lines.append(f"xcelsior_synthetic_heartbeat_check_timestamp_seconds {check:.0f}")
    return "\n".join(lines) + "\n"


def read_previous(path: Path) -> dict[str, float]:
    values: dict[str, float] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return values
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 2 and not line.startswith("#"):
            try:
                values[fields[0]] = float(fields[1])
            except ValueError:
                pass
    return values


def write_atomically(path: Path, text: str) -> None:
    """node exporter must never read a half-written file."""
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(name, 0o644)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--textfile", type=Path, default=TEXTFILE)
    parser.add_argument("--repository", default=REPOSITORY)
    parser.add_argument(
        "--workflow", action="append", help="a workflow file to watch (default: every lane)"
    )
    parser.add_argument("--api", default="https://api.github.com")
    parser.add_argument("--timeout", type=float, default=20)
    args = parser.parse_args(argv)

    previous = read_previous(args.textfile)
    try:
        runs = []
        for workflow in args.workflow or list(WORKFLOWS):
            finished = last_successful_run(
                args.repository, workflow, api=args.api, timeout=args.timeout
            )
            runs.append(None if finished is None else finished + WORKFLOWS.get(workflow, 0))
        # The quieter lane decides: a lane that has never succeeded keeps the
        # previous value, which then ages until the rule speaks.
        last_run = None if None in runs else min(r for r in runs if r is not None)
        checked_at: float | None = time.time()
        outcome = 0
    except (OSError, ValueError, urllib.error.URLError) as exc:
        # Keep both previous values: the check time then ages, and only the
        # heartbeat's own staleness rule (a warning) speaks.
        print(f"synthetic heartbeat: GitHub could not be asked ({type(exc).__name__}: {exc})")
        last_run, checked_at, outcome = None, None, 1
    write_atomically(args.textfile, render(last_run, checked_at, previous))
    if last_run is not None:
        age = (time.time() - last_run) / 60
        print(f"synthetic heartbeat: last successful scheduled run finished {age:.0f} min ago")
    elif outcome == 0:
        print("synthetic heartbeat: a lane's workflow has no successful scheduled run yet")
    return outcome


if __name__ == "__main__":
    raise SystemExit(main())
