"""A launch never stops a running job.

Once a run starts, no host and no other customer can take its GPU away. A
higher-priority launch from another customer that finds every GPU busy waits
in the queue; the scheduler sends no stop to the run that holds the GPU, and
there is no spot pricing mode to make a run interruptible.
"""

from __future__ import annotations

import uuid

import pytest
from psycopg.types.json import Jsonb

from control_plane.contracts import (
    JOB_PRICING_MODES,
    LAUNCH_PRICING_MODES,
    PRICING_MODE_REFUSED,
    require_job_pricing_mode,
)
from tests._running_attempt import running
from tests.test_control_plane_reservation import fleet, _claim, _mkhost, _mkjob, _pool  # noqa: F401

pytestmark = pytest.mark.needs_db


def _tick(models: list[str], host_id: str):
    from control_plane.scheduler.config import SchedulerConfig, SchedulerMode
    from control_plane.scheduler.service import SchedulerService

    cfg = SchedulerConfig(
        mode=SchedulerMode.CANARY,
        replica_id=f"never-stops-{uuid.uuid4().hex[:8]}",
        canary_gpu_models=frozenset(models),
        canary_host_ids=frozenset({host_id}),
    )
    return SchedulerService(cfg).tick()


def test_another_customers_launch_waits_and_the_running_job_keeps_its_gpu(fleet):
    host = _mkhost(fleet, gpus=1)
    holder = _mkjob(fleet, owner="renter-holding-" + host)
    newcomer = _mkjob(fleet, owner="renter-arriving-" + host)
    with _pool.connection() as conn:
        conn.execute(
            "UPDATE hosts SET last_observed_at=statement_timestamp(), payload=payload||%s "
            "WHERE host_id=%s",
            (
                Jsonb(
                    dict(
                        gpu_model=" ".join([holder, newcomer]),
                        gpu_count=1,
                        capabilities=dict(egress_isolation=True),
                    )
                ),
                host,
            ),
        )
        # The newcomer outranks the running job in every way the queue knows.
        conn.execute(
            "UPDATE jobs SET priority=100, effective_priority=100 WHERE job_id=%s", (newcomer,)
        )
        conn.commit()
    active = running(_claim(holder), host)

    report = _tick([newcomer], host)

    # The scheduler looked at the newcomer, found no free GPU, and queued it.
    assert newcomer not in {p.job_id for p in report.placements}
    assert [job for job, _ in report.released] == [newcomer], report
    with _pool.connection() as conn:
        assert conn.execute(
            "SELECT status FROM job_attempts WHERE attempt_id=%s", (active.attempt_id,)
        ).fetchone() == ("running",)
        assert conn.execute(
            "SELECT count(*) FROM agent_commands WHERE attempt_id=%s AND command='stop_attempt'",
            (active.attempt_id,),
        ).fetchone() == (0,)
        assert conn.execute(
            "SELECT count(*) FROM gpu_device_allocations "
            "WHERE attempt_id=%s AND released_at IS NULL",
            (active.attempt_id,),
        ).fetchone() == (1,)
        assert conn.execute(
            "SELECT status, active_attempt_id FROM jobs WHERE job_id=%s", (newcomer,)
        ).fetchone() == ("queued", None)


def test_a_launch_is_priced_on_demand_and_nothing_else():
    assert LAUNCH_PRICING_MODES == ("on_demand",)
    assert "spot" not in JOB_PRICING_MODES
    assert require_job_pricing_mode(None, allowed=LAUNCH_PRICING_MODES) == "on_demand"
    assert require_job_pricing_mode(" On_Demand ", allowed=LAUNCH_PRICING_MODES) == "on_demand"
    with pytest.raises(ValueError, match="Launch with pricing_mode on_demand"):
        require_job_pricing_mode("reserved", allowed=LAUNCH_PRICING_MODES)


def test_the_modes_the_price_list_and_the_assistant_quote_are_the_modes_a_launch_may_name():
    import ai_assistant
    import pricing_reference

    assert pricing_reference.PRICING_MODES is LAUNCH_PRICING_MODES
    assert ai_assistant.LAUNCH_PRICING_MODES is LAUNCH_PRICING_MODES


@pytest.mark.parametrize("mode", ["spot", "preemptible", "interruptible"])
def test_a_launch_naming_any_other_pricing_mode_is_refused_with_what_xcelsior_offers(mode):
    with pytest.raises(ValueError) as refused:
        require_job_pricing_mode(mode)
    assert str(refused.value) == PRICING_MODE_REFUSED
    assert "no host and no other customer can take its GPU away" in PRICING_MODE_REFUSED


def test_launch_validation_refuses_a_spot_spec_instead_of_running_it_on_demand():
    from control_plane.launch.canonicalize import _normalize_pricing_mode
    from control_plane.launch.validation import validate_canonical_spec

    spec = {"pricing_mode": _normalize_pricing_mode("spot"), "num_gpus": 1, "ssh_port": 22}
    problems = [p for p in validate_canonical_spec(spec) if p.field == "pricing_mode"]
    assert [(p.code, p.detail) for p in problems] == [
        ("pricing_mode_invalid", PRICING_MODE_REFUSED)
    ]


def test_submit_job_refuses_spot():
    import scheduler

    with pytest.raises(ValueError, match="no host and no other customer can take its GPU away"):
        scheduler.submit_job("spot-refused", 8, pricing_mode="spot")
