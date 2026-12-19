"""A rental keeps the rates it started at, and billing reads nothing else.

The definitive billing rules, "Data model and billing rules" 1 to 3: an
attempt's customer rate, host rate and the GPU count it is billed for are
written once, in the transaction that places it (migration 213's columns on
``job_attempts``), and every meter, slice and settlement reads them from that
row. A rate in the job's spec, in the caller's dict or in a catalog changes
nothing; an attempt without the columns is refused, never billed at a guess.
"""

from __future__ import annotations

import importlib.util
import json
import os
import time
import uuid
from pathlib import Path

import psycopg
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from control_plane.attempt_billing import RATE_SNAPSHOT_COLUMNS as PLACED_COLUMNS
from control_plane.attempt_billing import (
    attempt_hourly_micros,
    host_rate_micros,
)
from rate_quote import UnquotedJob, usage_charge_micros
from tests.test_from_empty_bootstrap import empty_db  # noqa: F401
from tests.test_migration_from_production_snapshot import _alembic

ROOT = Path(__file__).resolve().parents[1]
MIGRATION = ROOT / "api/migrations/versions/213_a_rental_keeps_the_rates_it_started_at.py"
DOLLAR = 1_000_000


#: Migration 213's rate columns: what placement writes before 221's take terms
#: (``take_ladder_on``, ``take_level``), which
#: ``tests/test_the_take_rate_and_its_ladder_are_config.py`` holds.
RATE_SNAPSHOT_COLUMNS = PLACED_COLUMNS[:8]


def _migration():
    spec = importlib.util.spec_from_file_location("migration_213", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# ── Without a database ────────────────────────────────────────────────


def test_the_migration_and_placement_name_the_same_rate_columns_in_the_same_order():
    assert tuple(name for name, _kind in _migration().SNAPSHOT_COLUMNS) == RATE_SNAPSHOT_COLUMNS
    assert PLACED_COLUMNS == (*RATE_SNAPSHOT_COLUMNS, "take_ladder_on", "take_level")


def test_a_host_rate_is_the_list_rate_less_the_take_rate_rounded_down():
    assert host_rate_micros(2 * DOLLAR, 2000) == 1_600_000
    # 1.234567 * 0.80 = 0.9876536, rounded down to the micro.
    assert host_rate_micros(1_234_567, 2000) == 987_653
    assert host_rate_micros(1_234_567, 0) == 1_234_567
    for list_rate, take in ((0, 2000), (DOLLAR, 10_000), (DOLLAR, -1), (True, 2000), (1.5, 2000)):
        with pytest.raises(ValueError):
            host_rate_micros(list_rate, take)


def test_billing_refuses_an_attempt_without_a_whole_rate_snapshot():
    assert attempt_hourly_micros(2 * DOLLAR, 3) == 6 * DOLLAR
    for rate, count in ((None, 1), (DOLLAR, None), (0, 1), (DOLLAR, 0), (True, 1), (1.5, 1)):
        with pytest.raises(UnquotedJob):
            attempt_hourly_micros(rate, count)


@settings(max_examples=300, deadline=None)
@given(
    rate=st.integers(min_value=1, max_value=50 * DOLLAR),
    gpus=st.integers(min_value=1, max_value=8),
    cuts=st.lists(st.floats(min_value=0, max_value=30 * 86_400, allow_nan=False), max_size=40),
    end=st.floats(min_value=0, max_value=30 * 86_400, allow_nan=False),
)
def test_however_a_rental_is_sliced_its_charges_add_up_to_its_meter(rate, gpus, cuts, end):
    """Each slice bills what the attempt owes from its start less what it paid.

    Rounded once over the whole run, so the slices of any split add up to the
    meter to the micro (provider settlement refuses a job that differs by one).
    """
    from billing import BillingEngine

    hourly = attempt_hourly_micros(rate, gpus)
    points = sorted({0.0, end, *(cut for cut in cuts if cut <= end)})
    paid = 0
    for point in points:
        owed = BillingEngine._gpu_owed_micros(hourly, point)
        assert owed >= paid
        paid = owed
    assert paid == usage_charge_micros(hourly, end)


# ── In PostgreSQL ─────────────────────────────────────────────────────

needs_db = pytest.mark.skipif(
    not os.environ.get("XCELSIOR_POSTGRES_DSN"), reason="needs the test database"
)


def _fence() -> int:
    """A fencing token no other attempt holds (they are unique across attempts)."""
    return uuid.uuid4().int % 2**62


def _connect():
    return psycopg.connect(os.environ["XCELSIOR_POSTGRES_DSN"], autocommit=True)


@pytest.fixture
def attempt():
    """A placed attempt with no rates yet; its job is deleted when the test ends."""
    made: list[str] = []

    def make(**rates) -> str:
        job_id = f"rates-{uuid.uuid4().hex[:12]}"
        attempt_id = str(uuid.uuid4())
        made.append(job_id)
        columns = ", ".join(rates)
        values = ", ".join(["%s"] * len(rates))
        with _connect() as conn:
            conn.execute(
                """INSERT INTO jobs (job_id, status, priority, submitted_at, payload,
                       desired_state, phase)
                   VALUES (%s, 'running', 0, %s, '{}', 'running', 'running')""",
                (job_id, time.time()),
            )
            conn.execute(
                f"""INSERT INTO job_attempts (attempt_id, job_id, attempt_number, status,
                        host_id, fencing_token{", " + columns if rates else ""})
                    VALUES (%s, %s, 1, 'succeeded', 'rates-host', %s{", " + values if rates else ""})""",
                (attempt_id, job_id, _fence(), *rates.values()),
            )
        return attempt_id

    yield make
    with _connect() as conn:
        conn.execute("DELETE FROM usage_meters WHERE job_id = ANY(%s)", (made,))
        conn.execute("DELETE FROM jobs WHERE job_id = ANY(%s)", (made,))


CUSTOMER = {
    "billed_gpu_count": 2,
    "max_rate_micros": 2 * DOLLAR,
    "customer_rate_micros": 2 * DOLLAR,
    "list_rate_micros": 2 * DOLLAR,
}
HOST = {"host_rate_micros": 1_600_000, "payout_topup_micros": 0, "take_rate_bp": 2000}


def _set(attempt_id: str, **values) -> None:
    assignments = ", ".join(f"{column} = %s" for column in values)
    with _connect() as conn:
        conn.execute(
            f"UPDATE job_attempts SET {assignments} WHERE attempt_id = %s",
            (*values.values(), attempt_id),
        )


@needs_db
@pytest.mark.parametrize("column", RATE_SNAPSHOT_COLUMNS[:-1])
def test_a_rate_once_written_can_be_neither_changed_nor_cleared(attempt, column):
    attempt_id = attempt(**CUSTOMER, **HOST)
    for value in (7, None):
        with pytest.raises(psycopg.errors.CheckViolation, match="rates are written once"):
            _set(attempt_id, **{column: value})
    with _connect() as conn:
        row = conn.execute(
            f"SELECT {', '.join(RATE_SNAPSHOT_COLUMNS[:-1])} FROM job_attempts "
            "WHERE attempt_id = %s",
            (attempt_id,),
        ).fetchone()
    assert row == (*CUSTOMER.values(), *HOST.values())


@needs_db
def test_an_empty_rate_is_written_once_and_then_holds(attempt):
    attempt_id = attempt()
    _set(attempt_id, **CUSTOMER)
    _set(attempt_id, **HOST)
    with pytest.raises(psycopg.errors.CheckViolation, match="rates are written once"):
        _set(attempt_id, customer_rate_micros=DOLLAR)
    # Writing the same value again is no change.
    _set(attempt_id, customer_rate_micros=2 * DOLLAR)


@needs_db
@pytest.mark.parametrize(
    "rates",
    [
        pytest.param({**CUSTOMER, "customer_rate_micros": 3 * DOLLAR}, id="above-the-rate-shown"),
        pytest.param(
            {**CUSTOMER, "max_rate_micros": 3 * DOLLAR, "customer_rate_micros": 3 * DOLLAR},
            id="above-the-list-rate",
        ),
        pytest.param({**CUSTOMER, "customer_rate_micros": 0}, id="free"),
        pytest.param({**CUSTOMER, "billed_gpu_count": 0}, id="no-gpus"),
        pytest.param({"customer_rate_micros": DOLLAR}, id="customer-rate-alone"),
        pytest.param(
            {**CUSTOMER, "host_rate_micros": DOLLAR, "payout_topup_micros": 0},
            id="host-rate-without-take",
        ),
        pytest.param(
            {**CUSTOMER, "host_rate_micros": DOLLAR, "take_rate_bp": 2000},
            id="host-rate-without-top-up",
        ),
        pytest.param({**CUSTOMER, **HOST, "payout_topup_micros": -1}, id="negative-top-up"),
        pytest.param({**CUSTOMER, **HOST, "host_rate_micros": 3 * DOLLAR}, id="host-over-list"),
        pytest.param({**CUSTOMER, **HOST, "take_rate_bp": 10_000}, id="take-all-of-it"),
        pytest.param(HOST, id="host-rate-without-customer-rate"),
    ],
)
def test_rates_that_do_not_hang_together_are_refused(attempt, rates):
    with pytest.raises(psycopg.errors.CheckViolation, match="ck_job_attempts_rate_snapshot"):
        attempt(**rates)


@needs_db
def test_a_rate_must_name_a_published_book(attempt):
    with pytest.raises(psycopg.errors.ForeignKeyViolation, match="fk_job_attempts_price_book"):
        attempt(**CUSTOMER, price_book_version=-1)


@needs_db
def test_a_meter_bills_the_attempts_own_rate_and_ignores_every_other(attempt):
    from billing import BillingEngine

    attempt_id = attempt(**CUSTOMER)
    with _connect() as conn:
        (job_id,) = conn.execute(
            "SELECT job_id FROM job_attempts WHERE attempt_id = %s", (attempt_id,)
        ).fetchone()
    now = time.time()
    meter = BillingEngine().meter_job(
        {
            "job_id": job_id,
            "attempt_id": attempt_id,
            "owner": "rates-owner",
            "started_at": now - 1800,
            "completed_at": now,
            # None of these is read: the rate is the attempt's.
            "service_tier_quote": {"unit_amount_micros": 9 * DOLLAR, "num_gpus": 8},
            "customer_rate_micros": 9 * DOLLAR,
            "billed_gpu_count": 8,
            "num_gpus": 8,
        },
        {"host_id": "rates-host", "gpu_model": "A100"},
    )
    # Two GPUs at $2.00 for half an hour.
    assert meter.total_cost_cad == 2.0
    assert meter.gpu_seconds == 3600.0
    with _connect() as conn:
        stored = conn.execute(
            "SELECT total_cost_micros FROM usage_meters WHERE attempt_id = %s", (attempt_id,)
        ).fetchone()
    assert stored == (2 * DOLLAR,)


@needs_db
def test_a_meter_refuses_an_attempt_with_no_rates_and_records_nothing(attempt):
    from billing import BillingEngine

    attempt_id = attempt()
    with _connect() as conn:
        (job_id,) = conn.execute(
            "SELECT job_id FROM job_attempts WHERE attempt_id = %s", (attempt_id,)
        ).fetchone()
    now = time.time()
    with pytest.raises(UnquotedJob):
        BillingEngine().meter_job(
            {
                "job_id": job_id,
                "attempt_id": attempt_id,
                "owner": "rates-owner",
                "started_at": now - 60,
                "completed_at": now,
                "service_tier_quote": {"unit_amount_micros": DOLLAR, "num_gpus": 1},
            },
            {"host_id": "rates-host", "gpu_model": "A100"},
        )
    with _connect() as conn:
        assert conn.execute(
            "SELECT count(*) FROM usage_meters WHERE job_id = %s", (job_id,)
        ).fetchone() == (0,)


# ── The migration, from 212 and back ──────────────────────────────────

LAUNCH_QUOTE = {
    "policy_version": "rate-quote-v1",
    "currency": "CAD",
    "stripe_price_id": "price_test",
    "stripe_product_id": "prod_test",
    "lookup_key": "a100-80gb-sxm-on-demand",
    "gpu_model": "A100",
    "mode": "on_demand",
    "vram_gb": 80,
    "form_factor": "SXM",
    "high_frequency": True,
    "catalog_version": "rate-quote-v1:test",
    "rate_per_gpu_cad": 1.75,
    "total_per_hour_cad": 3.5,
    "num_gpus": 2,
    "unit_amount_micros": 1_750_000,
    "total_rate_micros": 3_500_000,
    "whole_machine": False,
}
SERVERLESS_QUOTE = {"gpu_count": 1, "rate_per_gpu_micros": 900_000}


def _job(conn, job_id: str, spec: dict | None, explanation: dict | None) -> str:
    attempt_id = str(uuid.uuid4())
    conn.execute(
        """INSERT INTO jobs (job_id, status, priority, submitted_at, payload, spec,
               desired_state, phase)
           VALUES (%s, 'completed', 0, 0, '{}', %s, 'running', 'succeeded')""",
        (job_id, json.dumps(spec) if spec is not None else None),
    )
    conn.execute(
        """INSERT INTO job_attempts (attempt_id, job_id, attempt_number, status, host_id,
               fencing_token, placement_explanation)
           VALUES (%s, %s, 1, 'succeeded', 'h', %s, %s)""",
        (
            attempt_id,
            job_id,
            _fence(),
            json.dumps(explanation) if explanation is not None else None,
        ),
    )
    return attempt_id


def _rates(conn, attempt_id: str) -> tuple:
    return conn.execute(
        f"SELECT {', '.join(RATE_SNAPSHOT_COLUMNS)} FROM job_attempts WHERE attempt_id = %s",
        (attempt_id,),
    ).fetchone()


def test_earlier_rentals_take_their_rates_from_their_own_quote_and_the_columns_go_back(
    empty_db,  # noqa: F811
):
    _alembic(empty_db, "upgrade", "212")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        launch = _job(
            conn,
            "launch",
            {"service_tier_quote": LAUNCH_QUOTE},
            {"billing_snapshot": {"owner": "o", "service_tier_quote": LAUNCH_QUOTE}},
        )
        serverless = _job(
            conn,
            "serverless",
            {"serverless_billing_quote": SERVERLESS_QUOTE},
            {"billing_snapshot": {"owner": "o", "num_gpus": 1}},
        )
        unowned = _job(conn, "unowned", {"serverless_billing_quote": SERVERLESS_QUOTE}, {})
        fractional = _job(
            conn,
            "fractional",
            None,
            {"billing_snapshot": {"service_tier_quote": {**LAUNCH_QUOTE, "num_gpus": 1.5}}},
        )
        overflow = []
        for field, value in (("num_gpus", 2**31), ("unit_amount_micros", 2**63)):
            quote = {**LAUNCH_QUOTE, field: value}
            overflow.append(
                _job(
                    conn,
                    f"launch-overflow-{field}",
                    None,
                    {"billing_snapshot": {"service_tier_quote": quote}},
                )
            )
        for field, value in (("gpu_count", 2**31), ("rate_per_gpu_micros", 2**63)):
            quote = {**SERVERLESS_QUOTE, field: value}
            overflow.append(
                _job(
                    conn,
                    f"serverless-overflow-{field}",
                    {"serverless_billing_quote": quote},
                    {"billing_snapshot": {"owner": "o"}},
                )
            )
        limit_launch = _job(
            conn,
            "launch-at-limits",
            None,
            {
                "billing_snapshot": {
                    "service_tier_quote": {
                        **LAUNCH_QUOTE,
                        "num_gpus": 2**31 - 1,
                        "unit_amount_micros": 2**63 - 1,
                    }
                }
            },
        )
        limit_serverless = _job(
            conn,
            "serverless-at-limits",
            {
                "serverless_billing_quote": {
                    "gpu_count": 2**31 - 1,
                    "rate_per_gpu_micros": 2**63 - 1,
                }
            },
            {"billing_snapshot": {"owner": "o"}},
        )

    _alembic(empty_db, "upgrade", "213")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        launch_rates = _rates(conn, launch)
        serverless_rates = _rates(conn, serverless)
        assert launch_rates == (2, 1_750_000, 1_750_000, 1_750_000, None, None, None, None)
        assert serverless_rates == (1, 900_000, 900_000, 900_000, None, None, None, None)
        assert attempt_hourly_micros(launch_rates[2], launch_rates[0]) == 3_500_000
        assert attempt_hourly_micros(serverless_rates[2], serverless_rates[0]) == 900_000
        assert _rates(conn, unowned) == (None,) * len(RATE_SNAPSHOT_COLUMNS)
        assert _rates(conn, fractional) == (None,) * len(RATE_SNAPSHOT_COLUMNS)
        for attempt_id in overflow:
            assert _rates(conn, attempt_id) == (None,) * len(RATE_SNAPSHOT_COLUMNS)
        maximum_rates = (2**31 - 1, *(2**63 - 1 for _ in range(3)), None, None, None, None)
        assert _rates(conn, limit_launch) == maximum_rates
        assert _rates(conn, limit_serverless) == maximum_rates

        # The old scheduler is still live during the staged 213 deploy. Its
        # INSERT omits the typed columns, so the migration trigger must bridge
        # its frozen launch and serverless quotes until that scheduler restarts.
        legacy_launch = _job(
            conn,
            "legacy-launch-after-213",
            {"service_tier_quote": LAUNCH_QUOTE},
            {"billing_snapshot": {"owner": "o", "service_tier_quote": LAUNCH_QUOTE}},
        )
        legacy_serverless = _job(
            conn,
            "legacy-serverless-after-213",
            {"serverless_billing_quote": SERVERLESS_QUOTE},
            {"billing_snapshot": {"owner": "o", "num_gpus": 1}},
        )
        assert _rates(conn, legacy_launch) == (
            2,
            1_750_000,
            1_750_000,
            1_750_000,
            None,
            None,
            None,
            None,
        )
        assert _rates(conn, legacy_serverless) == (
            1,
            900_000,
            900_000,
            900_000,
            None,
            None,
            None,
            None,
        )

        # Runtime grants still converge at revision 213, before migration 214
        # drops the legacy catalog and its sequence.
        from control_plane.db_roles import SERVICE_ROLES
        from scripts.provision_db_roles import sequence_grants

        grants = sequence_grants(conn, SERVICE_ROLES["migrator"])
        assert any("gpu_pricing_id_seq" in grant for grant in grants)

        with pytest.raises(psycopg.errors.CheckViolation, match="rates are written once"):
            conn.execute(
                "UPDATE job_attempts SET customer_rate_micros = 1 WHERE attempt_id = %s",
                (launch,),
            )

    _alembic(empty_db, "downgrade", "212")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        left = conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'job_attempts' AND column_name = ANY(%s)",
            (list(RATE_SNAPSHOT_COLUMNS),),
        ).fetchall()
        assert left == []
        assert conn.execute(
            "SELECT to_regprocedure('job_attempt_rates_written_once()')"
        ).fetchone() == (None,)

    _alembic(empty_db, "upgrade", "213")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        assert _rates(conn, launch) == (2, 1_750_000, 1_750_000, 1_750_000, None, None, None, None)
