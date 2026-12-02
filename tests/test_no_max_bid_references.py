"""CI guard: max_bid bidding model must not reappear in application code."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Paths allowed to mention max_bid (historical migration + this guard).
ALLOWED_FRAGMENTS = (
    "api/migrations/versions/040_retire_spot_bidding.py",
    "tests/test_no_max_bid_references.py",
    "tests/test_spot_e2e_staging.py",
    "api/docs/SPOT_INSTANCE_INTEGRATION_PLAN.md",
    "api/frontend/src/__tests__/launch-instance-modal-spot.test.tsx",
    "api/scripts/spot_staging_smoke.py",
    "CHANGELOG.md",
    "SPOT_ROLLOUT.md",
    "api/fern/pages/",
    "README.md",
)

SCAN_DIRS = (
    "api/routes",
    "workers/scheduler.py",
    "billing/marketplace.py",
    "billing/billing.py",
    "core/db.py",
    "api/api.py",
    "api/templates",
    "api/frontend/src",
    "api/frontend/sdk",
    "api/public/openapi.json",
    "api/fern",
    "llms.txt",
    "api/scripts",
)


def test_no_max_bid_in_application_code():
    # With --untracked, `git grep` searches every file .gitignore does not
    # exclude, as ripgrep did, and needs nothing a checkout lacks.
    proc = subprocess.run(
        ["git", "grep", "--untracked", "-l", "max_bid", "--", *SCAN_DIRS],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode not in (0, 1):  # 1 means no match
        raise RuntimeError(proc.stderr or proc.stdout)
    hits = [
        path
        for path in proc.stdout.splitlines()
        if not any(frag in path for frag in ALLOWED_FRAGMENTS)
    ]
    assert not hits, "max_bid found outside allowed paths:\n" + "\n".join(sorted(hits))
