#!/usr/bin/env python3
"""Each host's strikes over the last 30 days, for the operator. Reads only.

Run it where the database credentials are, inside the bg worker's container on
the production host:

    docker exec xcelsior-bg-worker-1 python api/scripts/host_strikes.py
    docker exec xcelsior-bg-worker-1 python api/scripts/host_strikes.py --json

A strike is an incident the host caused that hurt a customer (rules in
``hosts/strikes.py``). Nothing acts on strikes yet: the step a host's count
reaches is printed as what it would be, and no tier, placement, payout or
notification follows from it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "api", ROOT / "hosts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import strikes  # noqa: E402


def _day(epoch: float) -> str:
    return dt.datetime.fromtimestamp(epoch, dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        hosts = strikes.read(conn)
    if args.json:
        print(
            json.dumps(
                {
                    h.host_id: {
                        **asdict(h),
                        "counted": h.counted,
                        "warnings": h.warnings,
                        "would_be": h.step,
                    }
                    for h in hosts.values()
                },
                indent=2,
            )
        )
        return 0
    if not hosts:
        print("No host has a strike or an excused incident in the last 30 days.")
        return 0
    for h in hosts.values():
        print(
            f"{h.host_id}: {h.counted} counted, {h.warnings} warning-only; "
            f"would be: {h.step} (not applied)"
        )
        for s in h.strikes:
            kind = "warning only" if s.warning_only else f"weight {s.weight}"
            print(
                f"  strike {_day(s.at)}, expires {_day(s.expires_at)}, {kind}"
                f"{', network' if s.network else ''}: jobs {', '.join(s.job_ids)}"
            )
            for reason in s.reasons:
                print(f"    {reason[:160]}")
        for e in h.excused:
            print(f"  excused {_day(e.at)} ({e.why}): jobs {', '.join(e.job_ids)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
