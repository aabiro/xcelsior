"""A heartbeat gap at a billing period boundary is billed once, and never past the heartbeat.

The definitive billing rules (Data model and billing rules, point 7): each pass
charges a run's total so far, rate x billable seconds rounded once, less what
it has paid, and never bills past the last heartbeat the platform received, so
nothing already charged lies beyond where a failed host's final bill stops.
"A heartbeat gap right at a period boundary" is on the rules' list of cases to
test before launch, and the build plan makes it a Phase 4 gate.

A pass that lands while the host is between heartbeats charges only to its last
lease renewal. If the host comes back before its lease runs out, the next pass
charges the gap and the rest, with no second charged twice. If it never comes
back, the run ends as a host failure and its final bill adds nothing: the run
is charged exactly its rate times the seconds to its last heartbeat.

Real PostgreSQL; the rate is the rental's own snapshot. No Stripe calls.
"""

from __future__ import annotations

import uuid

import pytest

from billing import get_billing_engine
from control_plane.db import run_transaction
from control_plane.leases import expire_stale_leases, renew_lease
from db import _get_pg_pool
from rate_quote import usage_charge_micros
from tests.fixtures.native_runtime import running_instance

pytestmark = pytest.mark.needs_db

#: 3.60 per GPU-hour: 1000 micros a second, so seconds read as money.
RATE_CAD = 3.6
HOUR_MICROS = 3_600_000
#: How long before the boundary the host was last heard from: one missed
#: heartbeat and a half, inside its lease.
HEARD_AGO = 45


@pytest.fixture
def owner():
    owner = f"hbgap-{uuid.uuid4().hex[:10]}"
    get_billing_engine().deposit(owner, 100)
    return owner


def _started(job_id: str) -> float:
    with _get_pg_pool().connection() as conn:
        return float(
            conn.execute(
                "SELECT EXTRACT(EPOCH FROM started_at)::float8 FROM job_attempts WHERE job_id=%s",
                (job_id,),
            ).fetchone()[0]
        )


def _gap(job_id: str) -> float:
    """The host was last heard ``HEARD_AGO`` seconds ago; its lease has not run out."""
    with _get_pg_pool().connection() as conn:
        return float(
            conn.execute(
                "UPDATE placement_leases SET "
                "last_renewed_at = clock_timestamp() - make_interval(secs => %s), "
                "expires_at = clock_timestamp() + make_interval(secs => %s) "
                "WHERE job_id = %s AND status = 'active' "
                "RETURNING EXTRACT(EPOCH FROM last_renewed_at)::float8",
                (HEARD_AGO, HEARD_AGO, job_id),
            ).fetchone()[0]
        )


def _boundary() -> float:
    """The period boundary, by the database's clock: now, inside the gap."""
    with _get_pg_pool().connection() as conn:
        return float(
            conn.execute("SELECT EXTRACT(EPOCH FROM clock_timestamp())::float8").fetchone()[0]
        )


def _periods(job_id: str) -> list[tuple[float, float, int]]:
    with _get_pg_pool().connection() as conn:
        return [
            (float(start), float(end), int(amount))
            for start, end, amount in conn.execute(
                "SELECT period_start, period_end, amount_micros FROM billing_cycles "
                "WHERE job_id=%s AND resource_type='gpu' AND status='charged' "
                "ORDER BY period_end",
                (job_id,),
            ).fetchall()
        ]


def _charged(job_id: str) -> int:
    """What the run's charges took from the wallet; failure credits are not charges."""
    with _get_pg_pool().connection() as conn:
        return int(
            conn.execute(
                "SELECT COALESCE(-SUM(amount_micros), 0) FROM ledger_transactions "
                "WHERE job_id=%s AND tx_type='charge'",
                (job_id,),
            ).fetchone()[0]
        )


def test_a_host_back_before_its_lease_ran_out_pays_the_gap_once_in_the_next_pass(owner):
    engine = get_billing_engine()
    with running_instance(owner=owner, rate_cad=RATE_CAD, age_sec=3600) as native:
        job_id = native["job_id"]
        started = _started(job_id)
        heard = _gap(job_id)

        first = engine.bill_running_period(job_id, period_end=_boundary())
        assert first["billed"] is True, first
        assert _periods(job_id) == [
            (
                pytest.approx(started),
                pytest.approx(heard),
                usage_charge_micros(HOUR_MICROS, heard - started),
            )
        ], "a pass inside the gap stops at the last heartbeat"
        paid = _charged(job_id)

        # Another pass before the host is heard again charges nothing.
        again = engine.bill_running_period(job_id, period_end=_boundary())
        assert again["billed"] is False
        assert _charged(job_id) == paid

        with _get_pg_pool().connection() as conn:
            lease_id, attempt_id, host_id, fence = conn.execute(
                "SELECT lease_id, attempt_id, host_id, fencing_token FROM placement_leases "
                "WHERE job_id=%s AND status='active'",
                (job_id,),
            ).fetchone()
        run_transaction(
            lambda conn: renew_lease(
                conn,
                lease_id=str(lease_id),
                attempt_id=str(attempt_id),
                host_id=host_id,
                fencing_token=fence,
                worker_session_id="auto-launch-test",
            )
        )
        with _get_pg_pool().connection() as conn:
            back = float(
                conn.execute(
                    "SELECT EXTRACT(EPOCH FROM last_renewed_at)::float8 FROM placement_leases "
                    "WHERE lease_id=%s",
                    (lease_id,),
                ).fetchone()[0]
            )

        nxt = engine.bill_running_period(job_id, period_end=back + 60)
        assert nxt["billed"] is True, nxt
        periods = _periods(job_id)
        assert [(p[0], p[1]) for p in periods] == [
            (pytest.approx(started), pytest.approx(heard)),
            (pytest.approx(heard), pytest.approx(back)),
        ], "the gap is billed once, from where the last pass stopped"
        assert _charged(job_id) == sum(p[2] for p in periods)
        assert _charged(job_id) == usage_charge_micros(HOUR_MICROS, back - started)


def test_a_host_that_never_comes_back_is_billed_nothing_past_its_last_heartbeat(owner):
    engine = get_billing_engine()
    with running_instance(owner=owner, rate_cad=RATE_CAD, age_sec=3600) as native:
        job_id = native["job_id"]
        started = _started(job_id)
        heard = _gap(job_id)
        assert engine.bill_running_period(job_id, period_end=_boundary())["billed"] is True
        owed = usage_charge_micros(HOUR_MICROS, heard - started)
        assert _charged(job_id) == owed

        # The host stays silent until the lease its last heartbeat granted runs
        # out (here 10 s after it, already past), and the sweep ends the run.
        with _get_pg_pool().connection() as conn:
            conn.execute(
                "UPDATE placement_leases SET expires_at = last_renewed_at + interval '10 seconds' "
                "WHERE job_id=%s AND status='active'",
                (job_id,),
            )
        expired = run_transaction(
            lambda conn: expire_stale_leases(conn, grace_sec=0, current_job_id=job_id)
        )
        assert expired and expired[0]["job_id"] == job_id
        with _get_pg_pool().connection() as conn:
            status, failure, meter = conn.execute(
                "SELECT a.status, a.failure_code, m.total_cost_micros FROM job_attempts a "
                "JOIN usage_meters m ON m.attempt_id = a.attempt_id::text WHERE a.job_id=%s",
                (job_id,),
            ).fetchone()
        assert (status, failure) == ("lost", "lease_renewal_timeout")
        assert meter == owed, "the meter closes at the last heartbeat"

        assert engine.auto_billing_cycle()["errors"] == 0
        assert engine.auto_billing_cycle()["errors"] == 0
        assert _charged(job_id) == owed, "the final bill adds nothing past the heartbeat"
        assert max(p[1] for p in _periods(job_id)) == pytest.approx(heard)
        with _get_pg_pool().connection() as conn:
            conn.execute("DELETE FROM job_logs WHERE job_id=%s", (job_id,))
