"""Split the suite into N shards of whole test files, balanced by recorded time.

Hosted CI runs the suite as a matrix of jobs, each on its own runner and its
own Postgres, and each selects its shard with ``--shard K/N`` (``tests/
conftest.py``). The split is by file, as the parallel scheduler is: a module's
tests stay in one process, in order, with their module fixtures built once.

It is deterministic. Every shard collects the same files from the same
checkout and computes the same assignment: the files, heaviest first (ties by
name), each go to the shard with the least time so far (ties to the lowest
number). So every file lands in exactly one shard and none is run twice or
skipped. Weights are the seconds each file took, from ``file_durations.json``;
a file it does not know weighs the median, so a new file is placed as an
average one until the next refresh. A stale weight costs balance, never
coverage.

Refresh the weights from the JUnit reports of a run (CI uploads one per
shard, ``junit-K``)::

    python -m tests._shards durations junit-*.xml > tests/file_durations.json
"""

from __future__ import annotations

import json
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

DURATIONS = Path(__file__).resolve().parent / "file_durations.json"


def parse(spec: str) -> tuple[int, int]:
    """``"K/N"`` as (K, N), with 1 <= K <= N."""
    try:
        k, n = (int(part) for part in spec.split("/"))
    except ValueError:
        raise ValueError(f"--shard takes K/N, such as 2/6, not {spec!r}") from None
    if not 1 <= k <= n:
        raise ValueError(f"--shard {spec}: K must be between 1 and N")
    return k, n


def load_weights(path: Path = DURATIONS) -> dict[str, float]:
    try:
        return {str(k): float(v) for k, v in json.loads(path.read_text()).items()}
    except FileNotFoundError:
        return {}


def assign(files: list[str], shards: int, weights: dict[str, float]) -> dict[str, int]:
    """{file: shard number (1-based)} for every file."""
    known = [weights[f] for f in files if f in weights]
    default = statistics.median(known) if known else 1.0
    load = [0.0] * shards
    placed: dict[str, int] = {}
    for f in sorted(set(files), key=lambda f: (-weights.get(f, default), f)):
        target = min(range(shards), key=lambda i: (load[i], i))
        load[target] += weights.get(f, default)
        placed[f] = target + 1
    return placed


def durations(reports: list[str]) -> dict[str, float]:
    """Seconds per test file, summed from JUnit XML reports."""
    total: dict[str, float] = defaultdict(float)
    for report in reports:
        for case in ET.parse(report).iter("testcase"):
            classname = case.get("classname") or ""
            # pytest writes "tests.test_x" (or "tests.test_x.TestClass").
            parts = classname.split(".")
            for end in range(len(parts), 0, -1):
                candidate = "/".join(parts[:end]) + ".py"
                if (DURATIONS.parent.parent / candidate).is_file():
                    total[candidate] += float(case.get("time") or 0.0)
                    break
    return {f: round(s, 2) for f, s in sorted(total.items())}


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] != "durations":
        print("usage: python -m tests._shards durations <junit.xml>...", file=sys.stderr)
        return 2
    json.dump(durations(argv[1:]), sys.stdout, indent=0, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
