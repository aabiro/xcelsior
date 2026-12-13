"""A wallet's balance is the sum of its ledger rows, and a sweep says when it is not.

Every test drives the real sweep against real PostgreSQL. The test database is
shared with other suites, some of which set balances by hand, so each test
looks only at the customers it made and sweeps with a limit above anything the
shared database holds.
"""

from __future__ import annotations

import time
import uuid

import pytest

from billing import get_billing_engine
from control_plane.wallet_reconcile import (
    FINDING_BALANCE_NOT_LEDGER_SUM,
    RESOURCE_TYPE,
    reconcile_wallet_balances,
)
from db import pg_transaction

SWEEP_LIMIT = 1_000_000


def _sweep():
    with pg_transaction() as conn:
        return reconcile_wallet_balances(conn, limit=SWEEP_LIMIT)


def _findings(customer_id: str) -> list[dict]:
    with pg_transaction() as conn:
        rows = conn.execute(
            """
            SELECT finding_id, severity, observed, desired, resolved_at, action_taken
              FROM reconciliation_findings
             WHERE resource_type = %s AND resource_id = %s AND finding_type = %s
             ORDER BY created_at
            """,
            (RESOURCE_TYPE, customer_id, FINDING_BALANCE_NOT_LEDGER_SUM),
        ).fetchall()
    keys = ("finding_id", "severity", "observed", "desired", "resolved_at", "action_taken")
    return [dict(zip(keys, row)) for row in rows]


def _money(customer_id: str) -> tuple[int, list[tuple[str, int]]]:
    with pg_transaction() as conn:
        balance = conn.execute(
            "SELECT balance_micros FROM wallets WHERE customer_id = %s", (customer_id,)
        ).fetchone()
        rows = conn.execute(
            "SELECT tx_id, amount_micros FROM wallet_transactions "
            "WHERE customer_id = %s ORDER BY tx_id",
            (customer_id,),
        ).fetchall()
    return int(balance[0]) if balance else 0, [(str(r[0]), int(r[1])) for r in rows]


@pytest.fixture
def customer():
    """A customer with a $25 deposit, made through the real deposit path."""

    customer_id = f"wrec-{uuid.uuid4().hex[:12]}"
    get_billing_engine().deposit(
        customer_id, 25.0, description="test deposit", idempotency_key=f"test:{customer_id}"
    )
    yield customer_id
    with pg_transaction() as conn:
        conn.execute(
            "DELETE FROM reconciliation_findings WHERE resource_type = %s AND resource_id = %s",
            (RESOURCE_TYPE, customer_id),
        )
        conn.execute("DELETE FROM wallet_transactions WHERE customer_id = %s", (customer_id,))
        conn.execute("DELETE FROM wallets WHERE customer_id = %s", (customer_id,))


def _move_balance_without_a_row(customer_id: str, micros: int) -> None:
    with pg_transaction() as conn:
        conn.execute(
            "UPDATE wallets SET balance_micros = balance_micros + %s WHERE customer_id = %s",
            (micros, customer_id),
        )


def test_deposits_and_charges_leave_the_balance_equal_to_the_ledger_sum(customer):
    get_billing_engine().charge(customer, 1.25, job_id=f"job-{customer}", description="test")
    _sweep()
    balance, rows = _money(customer)
    assert balance == sum(amount for _, amount in rows) == 23_750_000
    assert _findings(customer) == []


def test_a_balance_moved_without_a_ledger_row_is_recorded_as_an_error(customer):
    _move_balance_without_a_row(customer, 4_000_000)
    result = _sweep()
    (finding,) = _findings(customer)
    assert finding["finding_id"] is not None
    assert str(finding["finding_id"]) in result.opened
    assert finding["severity"] == "error"
    assert finding["action_taken"] == "report_only"
    assert finding["observed"] == {
        "has_wallet": True,
        "balance_micros": 29_000_000,
        "ledger_micros": 25_000_000,
        "ledger_rows": 1,
    }
    assert finding["desired"] == {"balance_micros": 25_000_000}
    assert finding["resolved_at"] is None


def test_ledger_rows_for_a_customer_with_no_wallet_are_recorded():
    customer_id = f"wrec-{uuid.uuid4().hex[:12]}"
    with pg_transaction() as conn:
        conn.execute(
            "INSERT INTO wallet_transactions (tx_id, customer_id, tx_type, amount_micros, "
            "balance_after_micros, description, created_at) "
            "VALUES (%s, %s, 'credit', 5000000, 5000000, 'orphan', %s)",
            (f"TX-{customer_id}", customer_id, time.time()),
        )
    try:
        _sweep()
        (finding,) = _findings(customer_id)
        assert finding["observed"]["has_wallet"] is False
        assert finding["observed"]["ledger_micros"] == 5_000_000
    finally:
        with pg_transaction() as conn:
            conn.execute(
                "DELETE FROM reconciliation_findings "
                "WHERE resource_type = %s AND resource_id = %s",
                (RESOURCE_TYPE, customer_id),
            )
            conn.execute("DELETE FROM wallet_transactions WHERE customer_id = %s", (customer_id,))


def test_sweeping_again_keeps_one_open_finding_per_wallet(customer):
    _move_balance_without_a_row(customer, -1)
    _sweep()
    second = _sweep()
    assert len(_findings(customer)) == 1
    assert all(
        finding_id not in second.opened
        for finding_id in (f["finding_id"] for f in _findings(customer))
    )


def test_the_finding_resolves_once_the_balance_and_ledger_agree_again(customer):
    _move_balance_without_a_row(customer, 2_500_000)
    _sweep()
    _move_balance_without_a_row(customer, -2_500_000)
    result = _sweep()
    (finding,) = _findings(customer)
    assert finding["resolved_at"] is not None
    assert result.resolved >= 1


def test_a_finding_whose_wallet_still_disagrees_stays_open_when_the_sweep_is_truncated(
    customer,
):
    _move_balance_without_a_row(customer, 7)
    _sweep()
    with pg_transaction() as conn:
        reconcile_wallet_balances(conn, limit=1)
    (finding,) = _findings(customer)
    assert finding["resolved_at"] is None


def test_the_sweep_never_changes_a_balance_or_a_ledger_row(customer):
    _move_balance_without_a_row(customer, 3_000_000)
    before = _money(customer)
    _sweep()
    _sweep()
    assert _money(customer) == before
