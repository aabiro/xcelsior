"""A run is charged its rate times its seconds once, however its billing passes fall.

Phase 0 of the definitive build plan pins today's billing before anything on the
billing path changes (invariant I2: a run's billed total only ever equals rate
x seconds so far, rounded once, minus what was already charged, and repeating
a pass charges nothing more). Periodic billing charges each run every five
minutes as "owed so far minus already paid", so where the passes land, and how
often one is repeated, must not move the total by a micro.

The assertions read the wallet balance, the billing cycles and the usage meter,
never the wallet's row table, so the test holds unchanged when the ledger
replaces those rows.
"""

from __future__ import annotations

import random
import uuid

import pytest

from billing import get_billing_engine
from db import _get_pg_pool
from tests.fixtures.native_runtime import running_instance
from tests.test_data_layer_readiness import finish_compute


def _exact_meter_start(job_id: str) -> float:
    """The fixture writes the meter start as a Python float; production uses the attempt's."""
    with _get_pg_pool().connection() as conn:
        started = conn.execute(
            "SELECT EXTRACT(EPOCH FROM a.started_at)::float8 FROM jobs j "
            "JOIN job_attempts a ON a.attempt_id=j.active_attempt_id WHERE j.job_id=%s",
            (job_id,),
        ).fetchone()[0]
        conn.execute("UPDATE usage_meters SET started_at=%s WHERE job_id=%s", (started, job_id))
    return started


def _charged_cycles_and_meter(job_id: str) -> tuple[int, int]:
    with _get_pg_pool().connection() as conn:
        charged = conn.execute(
            "SELECT COALESCE(SUM(amount_micros),0) FROM billing_cycles "
            "WHERE job_id=%s AND resource_type='gpu' AND status='charged'",
            (job_id,),
        ).fetchone()[0]
        metered = conn.execute(
            "SELECT total_cost_micros FROM usage_meters WHERE job_id=%s AND completed_at>0",
            (job_id,),
        ).fetchone()[0]
    return int(charged), int(metered)


@pytest.mark.parametrize("seed", [1, 7, 42, 2026])
def test_any_split_of_billing_passes_charges_the_run_once(seed):
    rng = random.Random(seed)
    owner = f"split-once-{uuid.uuid4().hex[:10]}"
    engine = get_billing_engine()
    engine.deposit(owner, 100)
    before = engine.get_wallet(owner)["balance_micros"]
    # 3.6/h is 1000 micros a second; odd fractional boundaries make any
    # per-pass rounding show up as drift.
    with running_instance(owner=owner, cost_per_hour=3.6, age_sec=3600) as native:
        job_id = native["job_id"]
        started = _exact_meter_start(job_id)
        boundaries = sorted(started + rng.uniform(60.0, 3500.0) for _ in range(rng.randint(1, 12)))
        for period_end in boundaries:
            engine.bill_running_period(job_id, period_end=period_end)
            # The same pass again moves nothing.
            balance = engine.get_wallet(owner)["balance_micros"]
            repeat = engine.bill_running_period(job_id, period_end=period_end)
            assert repeat["billed"] is False, repeat
            assert engine.get_wallet(owner)["balance_micros"] == balance
        finish_compute(native)
        assert engine.auto_billing_cycle()["errors"] == 0
        # A pass after the run ended charges nothing either.
        settled = engine.get_wallet(owner)["balance_micros"]
        assert engine.auto_billing_cycle()["errors"] == 0
        assert engine.get_wallet(owner)["balance_micros"] == settled

        charged, metered = _charged_cycles_and_meter(job_id)
        assert metered > 0
        assert charged == metered, (
            f"seed {seed}: passes at {len(boundaries)} boundaries charged {charged} micros "
            f"but the meter says {metered}"
        )
        assert before - settled == metered, "the wallet moved by something other than the meter"
