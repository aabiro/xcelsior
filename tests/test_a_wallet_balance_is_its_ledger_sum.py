"""Each of a wallet's credit balances is its ledger postings, and a sweep says when it is not.

Every test drives the real sweep against real PostgreSQL. The test database is
shared with other suites and the ledger is append-only, so each test uses a
customer of its own, looks only at that customer, and sweeps with a limit
above anything the shared database holds. A test that moves a kind column by
hand moves it back before it ends, so the shared database still agrees.
"""

from __future__ import annotations

import uuid

import pytest

from billing import get_billing_engine
from control_plane.wallet_reconcile import (
    FINDING_KINDS_NOT_POSTINGS,
    RESOURCE_TYPE,
    reconcile_wallet_balances,
)
from db import pg_transaction

SWEEP_LIMIT = 1_000_000
KINDS = ("paid_credit_micros", "platform_credit_micros", "unfunded_credit_micros")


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
            (RESOURCE_TYPE, customer_id, FINDING_KINDS_NOT_POSTINGS),
        ).fetchall()
    keys = ("finding_id", "severity", "observed", "desired", "resolved_at", "action_taken")
    return [dict(zip(keys, row)) for row in rows]


def _wallet(customer_id: str) -> dict[str, int]:
    with pg_transaction() as conn:
        row = conn.execute(
            f"SELECT balance_micros, {', '.join(KINDS)} FROM wallets WHERE customer_id = %s",
            (customer_id,),
        ).fetchone()
    return dict(zip(("balance_micros", *KINDS), (int(v) for v in row)))


def _ledger_rows(customer_id: str) -> int:
    with pg_transaction() as conn:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM ledger_transactions WHERE customer_id = %s",
                (customer_id,),
            ).fetchone()[0]
        )


def _move_paid_credit_by_hand(customer_id: str, micros: int) -> None:
    with pg_transaction() as conn:
        conn.execute(
            "UPDATE wallets SET paid_credit_micros = paid_credit_micros + %s "
            "WHERE customer_id = %s",
            (micros, customer_id),
        )


@pytest.fixture
def customer():
    """A customer with $25 of paid credit, made through the real deposit path.

    Whatever a test moved by hand is moved back, and its findings are removed;
    the wallet and its ledger stay, because the ledger cannot be deleted.
    """

    customer_id = f"wrec-{uuid.uuid4().hex[:12]}"
    get_billing_engine().deposit(
        customer_id, 25.0, description="test deposit", idempotency_key=f"stripe:{customer_id}"
    )
    moved: list[int] = []
    yield customer_id, moved
    if sum(moved):
        _move_paid_credit_by_hand(customer_id, -sum(moved))
    with pg_transaction() as conn:
        conn.execute(
            "DELETE FROM reconciliation_findings WHERE resource_type = %s AND resource_id = %s",
            (RESOURCE_TYPE, customer_id),
        )


def _move(customer, micros: int) -> str:
    customer_id, moved = customer
    _move_paid_credit_by_hand(customer_id, micros)
    moved.append(micros)
    return customer_id


def test_deposits_credits_and_charges_leave_every_kind_equal_to_its_postings(customer):
    customer_id, _ = customer
    engine = get_billing_engine()
    engine.grant_credit(customer_id, 2.0, "welcome", kind="platform")
    engine.charge(customer_id, 26.25, job_id=f"job-{customer_id}", description="test")
    _sweep()
    assert _wallet(customer_id) == {
        "balance_micros": 750_000,
        "paid_credit_micros": 0,
        "platform_credit_micros": 750_000,
        "unfunded_credit_micros": 0,
    }
    assert _findings(customer_id) == []


def test_a_kind_moved_without_a_posting_is_recorded_as_an_error(customer):
    customer_id = _move(customer, 4_000_000)
    result = _sweep()
    (finding,) = _findings(customer_id)
    assert str(finding["finding_id"]) in result.opened
    assert finding["severity"] == "error"
    assert finding["action_taken"] == "report_only"
    assert finding["observed"] == {
        "paid_credit_micros": 29_000_000,
        "platform_credit_micros": 0,
        "unfunded_credit_micros": 0,
    }
    assert finding["desired"] == {
        "paid_credit_micros": 25_000_000,
        "platform_credit_micros": 0,
        "unfunded_credit_micros": 0,
    }
    assert finding["resolved_at"] is None


def test_sweeping_again_keeps_one_open_finding_per_wallet(customer):
    customer_id = _move(customer, -1)
    _sweep()
    second = _sweep()
    (finding,) = _findings(customer_id)
    assert str(finding["finding_id"]) not in second.opened


def test_the_finding_resolves_once_the_kinds_and_postings_agree_again(customer):
    customer_id = _move(customer, 2_500_000)
    _sweep()
    _move(customer, -2_500_000)
    result = _sweep()
    (finding,) = _findings(customer_id)
    assert finding["resolved_at"] is not None
    assert result.resolved >= 1


def test_a_finding_whose_wallet_still_disagrees_stays_open_when_the_sweep_is_truncated(
    customer,
):
    customer_id = _move(customer, 7)
    _sweep()
    with pg_transaction() as conn:
        reconcile_wallet_balances(conn, limit=1)
    (finding,) = _findings(customer_id)
    assert finding["resolved_at"] is None


def test_the_sweep_never_changes_a_wallet_or_the_ledger(customer):
    customer_id = _move(customer, 3_000_000)
    before = (_wallet(customer_id), _ledger_rows(customer_id))
    _sweep()
    _sweep()
    assert (_wallet(customer_id), _ledger_rows(customer_id)) == before
