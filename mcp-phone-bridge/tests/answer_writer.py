#!/usr/bin/env python3
"""Scripted answer writer for the elicitation bridge tests.

Polls a bridge pending directory; when a pending file appears, records what
it saw to a log file and writes the matching answer file (atomically, the
same way the hosting agent is expected to). The answer JSON is supplied with
--answer-json.
"""

import argparse
import json
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pending-dir", required=True)
    parser.add_argument("--answer-json", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()

    pending_dir = Path(args.pending_dir)
    answer = json.loads(args.answer_json)
    deadline = time.monotonic() + args.timeout
    seen = set()
    while time.monotonic() < deadline:
        if pending_dir.exists():
            for path in sorted(pending_dir.glob("*.json")):
                if path.name.endswith(".answer.json") or path.name in seen:
                    continue
                seen.add(path.name)
                try:
                    record = json.loads(path.read_text())
                except ValueError:
                    continue
                with open(args.log, "a") as log:
                    log.write(json.dumps({"saw_pending": record}) + "\n")
                target = pending_dir / f"{record['id']}.answer.json"
                temporary = pending_dir / f".{record['id']}.answer.tmp"
                temporary.write_text(json.dumps(answer))
                temporary.replace(target)
                return 0
        time.sleep(0.1)
    print("answer writer timed out waiting for a pending file", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
