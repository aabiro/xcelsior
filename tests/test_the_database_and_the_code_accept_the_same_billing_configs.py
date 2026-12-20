"""The database and the code accept the same billing settings, and refuse the same.

Every billing number is a ``pricing_configs`` column with a CHECK (migration
224), and every reader builds ``core/billing_terms.BillingTerms`` from the
config in force, whose guards refuse a value they cannot decide with. A config
the database holds and the code refuses would stop every withdrawal, top-up and
hold the moment it came into force; one the code takes and the database refuses
could never be saved. So each boundary of each setting is tried on both: a new
config row copying the newest with the one change, inside a transaction that is
rolled back, and ``BillingTerms`` with the same values. They must agree.
"""

from __future__ import annotations

import os

import psycopg
import pytest
from psycopg.types.json import Jsonb

os.environ.setdefault("XCELSIOR_ENV", "test")

from billing_terms import FIELDS, MAX_TOPUP_MICROS, BillingTerms, BillingTermsError  # noqa: E402

pytestmark = pytest.mark.needs_db

DAY = 86_400
INTEGER_PAST = 2**31
#: setting -> values on both sides of each boundary its guards draw.
BOUNDARIES = {
    "payout_minimum_micros": (
        11_990_000,
        12_000_000,
        15_000_001,
        15_010_000,
        20_000_000,
        20_010_000,
    ),
    "payout_first_hold_s": (-1, 0, 1, 7 * DAY, INTEGER_PAST),
    "payout_review_floor_micros": (-10_000, 0, 1, 10_000, 250_000_000),
    "payout_review_multiple_bp": (0, 9_999, 10_000, 30_000, INTEGER_PAST),
    "zero_balance_hold_s": (0, DAY - 1, DAY, DAY + 1, 7 * DAY, INTEGER_PAST - INTEGER_PAST % DAY),
    "zero_balance_second_email_s": (0, DAY, DAY + 1, 4 * DAY, 7 * DAY, 8 * DAY),
    "volume_storage_rate_micros": (-1, 0, 1, 30_000),
    "min_credit_purchase_micros": (
        0,
        1,
        10_000,
        5_000_000,
        MAX_TOPUP_MICROS,
        MAX_TOPUP_MICROS + 10_000,
    ),
    "failure_credit_hours": (-1, 0, 1, 24, INTEGER_PAST),
}


def _dsn() -> str:
    return os.environ.get("XCELSIOR_POSTGRES_DSN") or os.environ["DATABASE_URL"]


def _newest(conn) -> dict:
    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        return cur.execute(
            "SELECT * FROM pricing_configs ORDER BY config_version DESC LIMIT 1"
        ).fetchone()


def _database_takes(conn, newest: dict, setting: str, value: int) -> bool:
    columns = [name for name in newest if name != "config_version"]
    row = {**newest, setting: value}
    try:
        with conn.transaction():  # a savepoint: each try leaves nothing behind
            conn.execute(
                f"INSERT INTO pricing_configs ({', '.join(columns)})"
                f" VALUES ({', '.join(f'%({name})s' for name in columns)})",
                {
                    name: Jsonb(row[name]) if isinstance(row[name], (dict, list)) else row[name]
                    for name in columns
                },
            )
    except (psycopg.errors.CheckViolation, psycopg.errors.NumericValueOutOfRange):
        return False
    return True


def _code_takes(newest: dict, setting: str, value: int) -> bool:
    try:
        BillingTerms(**{name: (value if name == setting else newest[name]) for name in FIELDS})
    except BillingTermsError:
        return False
    return True


def test_every_boundary_of_every_billing_setting_is_decided_the_same_by_both():
    assert set(BOUNDARIES) == set(FIELDS), "a setting with no boundaries tried"
    disagree = []
    with psycopg.connect(_dsn()) as conn:
        try:
            newest = _newest(conn)
            for setting, values in BOUNDARIES.items():
                for value in values:
                    database = _database_takes(conn, newest, setting, value)
                    code = _code_takes(newest, setting, value)
                    if database != code:
                        disagree.append(f"{setting}={value}: database {database}, code {code}")
        finally:
            conn.rollback()
    assert not disagree, "\n".join(disagree)


def test_the_boundaries_include_values_each_side_takes_and_refuses():
    """The table above is not all refusals or all acceptances: each setting has both."""
    with psycopg.connect(_dsn()) as conn:
        newest = _newest(conn)
        conn.rollback()
    for setting, values in BOUNDARIES.items():
        decided = {_code_takes(newest, setting, value) for value in values}
        assert decided == {True, False}, setting
