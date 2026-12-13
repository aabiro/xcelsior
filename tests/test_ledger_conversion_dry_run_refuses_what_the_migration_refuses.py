"""The pre-deploy dry run says whether migration 202 will convert a database, and changes nothing.

The wallet reconciler only checks that each balance equals its rows' sum, so a
database it calls clean can still be refused by the migration's replay (a
charge replayed before the money that paid for it, an unknown row type, a
notice with no amount). ``api/scripts/ledger_conversion_dry_run.py`` runs the
migration's own ``check_conversion`` on a read-only snapshot. These tests give
it old-style tables in the session's temporary schema, which a session's
search path reads before the real tables.
"""

from __future__ import annotations

import contextlib
import importlib.util
import uuid
from pathlib import Path

import pytest
from psycopg.rows import dict_row

from db import _get_pg_pool

SCRIPT = Path(__file__).resolve().parent.parent / "api" / "scripts" / "ledger_conversion_dry_run.py"


def _script():
    spec = importlib.util.spec_from_file_location("ledger_conversion_dry_run", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def _autocommit_connection():
    """A pooled connection set up as the script sets up its own, put back as it was found.

    The pool hands the same connection to later tests; one left in autocommit
    makes the ledger's commit-time balance check fire after each statement.
    """
    with _get_pg_pool().connection() as conn:
        autocommit, row_factory = conn.autocommit, conn.row_factory
        conn.row_factory = dict_row
        conn.autocommit = True
        try:
            yield conn
        finally:
            conn.autocommit, conn.row_factory = autocommit, row_factory


@pytest.fixture
def old_tables():
    """A connection whose ``wallets`` and ``wallet_transactions`` are pre-ledger, temporary copies."""
    with _autocommit_connection() as conn:
        conn.execute(
            "CREATE TEMP TABLE wallet_transactions (tx_id TEXT PRIMARY KEY, customer_id TEXT, "
            "tx_type TEXT, description TEXT DEFAULT '', job_id TEXT DEFAULT '', "
            "created_at DOUBLE PRECISION, idempotency_key TEXT DEFAULT '', "
            "amount_micros BIGINT, balance_after_micros BIGINT)"
        )
        conn.execute(
            "CREATE TEMP TABLE wallets (customer_id TEXT PRIMARY KEY, balance_micros BIGINT)"
        )
        try:
            yield conn
        finally:
            conn.execute("DROP TABLE IF EXISTS pg_temp.wallet_transactions")
            conn.execute("DROP TABLE IF EXISTS pg_temp.wallets")


def _insert(conn, customer, rows, balance):
    conn.execute("INSERT INTO wallets VALUES (%s, %s)", (customer, balance))
    for tx_id, tx_type, amount, at, after, key in rows:
        conn.execute(
            "INSERT INTO wallet_transactions (tx_id, customer_id, tx_type, created_at, "
            "idempotency_key, amount_micros, balance_after_micros) VALUES (%s,%s,%s,%s,%s,%s,%s)",
            (tx_id, customer, tx_type, at, key, amount, after),
        )


def test_a_history_that_converts_is_reported_convertible_and_nothing_is_written(old_tables):
    script = _script()
    customer = f"dry-{uuid.uuid4().hex[:8]}"
    _insert(
        old_tables,
        customer,
        [
            ("TX-1-a", "deposit", 2_000_000, 1.0, 2_000_000, "stripe:evt_dry"),
            ("TX-2-b", "charge", -500_000, 2.0, 1_500_000, ""),
        ],
        1_500_000,
    )
    verdict = script.check(old_tables, script._load_migration())
    assert verdict["convertible"] is True, verdict
    assert verdict["ledger_transactions"] == 2
    assert verdict["credit_by_kind_micros"] == {"customer_paid": 1_500_000}
    assert old_tables.execute("SELECT count(*) AS n FROM wallet_transactions").fetchone()["n"] == 2


def test_rows_sharing_a_timestamp_are_ordered_by_their_balance_chain_not_refused(old_tables):
    script = _script()
    customer = f"dry-{uuid.uuid4().hex[:8]}"
    _insert(
        old_tables,
        customer,
        [
            ("TX-7-0000", "charge", -1_000_000, 7.0, 0, ""),
            ("TX-7-ffff", "deposit", 1_000_000, 7.0, 1_000_000, "stripe:evt_tie"),
        ],
        0,
    )
    verdict = script.check(old_tables, script._load_migration())
    assert verdict["convertible"] is True, verdict
    assert verdict["rows_sharing_a_timestamp"] == 2


def test_a_wallet_the_old_rows_took_below_zero_converts_with_its_shortfall_written_off(
    old_tables,
):
    script = _script()
    customer = f"dry-{uuid.uuid4().hex[:8]}"
    _insert(
        old_tables,
        customer,
        [
            ("TX-8-a", "credit", 1_000_000, 8.0, 1_000_000, "admin"),
            ("TX-8-b", "charge", -1_250_000, 9.0, -250_000, ""),
            ("TX-8-c", "charge", -100_000, 10.0, -350_000, ""),
        ],
        -350_000,
    )
    verdict = script.check(old_tables, script._load_migration())
    assert verdict["convertible"] is True, verdict
    assert verdict["write_offs"] == 2
    assert verdict["written_off_micros"] == 350_000
    assert verdict["customers_written_off"] == 1
    assert verdict["wallets_below_zero"] == 1


@pytest.mark.parametrize(
    "rows, balance, reason",
    [
        # An overdraw the wallet does not show: written off, the sums still differ.
        ([("TX-1-a", "charge", -1, 1.0, None, "")], 0, "differ from their replayed rows"),
        ([("TX-1-a", "mystery", 5, 1.0, 5, "")], 5, "unknown type"),
        ([("TX-1-a", "deposit", 5, 1.0, 5, "stripe:evt_x")], 6, "differ from their replayed rows"),
    ],
)
def test_a_history_the_migration_would_refuse_is_reported_with_the_reason(
    old_tables, rows, balance, reason
):
    script = _script()
    customer = f"dry-{uuid.uuid4().hex[:8]}"
    _insert(old_tables, customer, [(f"{r[0]}-{customer}", *r[1:]) for r in rows], balance)
    verdict = script.check(old_tables, script._load_migration())
    assert verdict["convertible"] is False
    assert reason in verdict["reason"]


def test_a_converted_database_is_reported_as_nothing_to_convert():
    script = _script()
    with _autocommit_connection() as conn:
        verdict = script.check(conn, script._load_migration())
    assert verdict["convertible"] is None
    assert "already converted" in verdict["reason"]
