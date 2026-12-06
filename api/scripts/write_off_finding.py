#!/usr/bin/env python3
"""Write off a missing-meter finding: the attempt is never to be billed, and the reason is kept.

For runs nobody should pay for, such as an internal proof run on the
operator's own host. Run it where the database credentials are:

    docker exec xcelsior-bg-worker-1 python api/scripts/write_off_finding.py \\
        <finding_id> --note "internal proof run on the owner's host" --by <you>

Dismissing such a finding does not stick: the meter sweep reopens it as a new
finding five minutes later. See control_plane/billing_controller.py,
`write_off_missing_meter`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "api"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("finding_ids", nargs="+")
    parser.add_argument("--note", required=True, help="why it is never to be billed")
    parser.add_argument("--by", required=True, help="who decided")
    args = parser.parse_args(argv)

    from control_plane.billing_controller import write_off_missing_meter
    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        for finding_id in args.finding_ids:
            done = write_off_missing_meter(conn, finding_id, note=args.note, by=args.by)
            if done is None:
                # Nothing is recorded unless every one is: the transaction rolls back.
                print(f"Not recorded: no open missing-meter finding {finding_id}", file=sys.stderr)
                raise SystemExit(1)
            print(f"{done['finding_id']}: attempt {done['attempt_id']} written off")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
