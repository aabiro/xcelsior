"""An instance launched through a launch plan gets an SSH port the worker and the gateway agree on.

Both derive an interactive instance's port from the first four characters of
its job id, read as hex. A plan's job id once began with ``job-``, so every
interactive launch through a plan (how agents launch, and the console's
approval flow) failed on the host before its container started:
"pulling image: invalid literal for int() with base 16: 'job-'" (prod,
2026-12-07). Had the worker survived it, the gateway would have refused to
route the instance anyway.
"""

from __future__ import annotations

from pathlib import Path
import random
import uuid

import pytest

from control_plane.launch.service import _deterministic_job_id
from ssh_gateway import expected_public_ssh_port

ROOT = Path(__file__).resolve().parent.parent


#: Twenty plan ids shaped like the real ones, the same on every collection: a
#: parallel run collects on every worker and refuses to start when the test
#: ids differ, and a failure names an id that reproduces.
_PLAN_IDS = [
    str(uuid.UUID(int=random.Random(seed).getrandbits(128), version=4)) for seed in range(20)
]


@pytest.mark.parametrize("plan_id", _PLAN_IDS + ["plan-1", ""])
def test_a_plan_job_id_derives_the_port_the_gateway_routes(plan_id):
    job_id = _deterministic_job_id(plan_id)
    assert job_id == _deterministic_job_id(plan_id), "a replayed execute must upsert one job"
    # What the worker computes (workers/worker_agent.py), which must not raise.
    worker_port = 10000 + (int(job_id[:4], 16) % 55000)
    assert expected_public_ssh_port(job_id) == worker_port


def test_the_worker_still_derives_the_port_from_the_ids_hex_prefix():
    """If the worker's mapping changes, the plan id format above must be revisited with it."""
    source = (ROOT / "workers" / "worker_agent.py").read_text(encoding="utf-8")
    assert "host_port = 10000 + (int(job_id[:4], 16) % 55000)" in source
