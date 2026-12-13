"""Test helpers for money: every balance a test needs is put there through the ledger.

Migration 202 made the ledger append-only and ``wallets.balance_micros`` a
generated column, so a test can no longer write a balance or a wallet row by
hand, or delete either afterwards. A test that needs money opens a wallet under
a customer id of its own, posts what it needs through ``billing/double_entry.py``
(the same writer production uses) and leaves the rows behind. A fresh id per
run keeps one run's rows from changing what the next run sees.
"""

from __future__ import annotations

import uuid

import double_entry
from psycopg.rows import dict_row


def unique_customer(prefix: str) -> str:
    """A customer id no earlier run has used."""
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def open_wallet(conn, customer_id: str) -> None:
    """Create an empty, active wallet on ``conn``'s transaction if there is none."""
    from billing import get_billing_engine

    get_billing_engine().get_wallet(customer_id, conn=conn)


def fund(conn, customer_id: str, amount_micros: int, *, kind: str = "paid", now=None):
    """Put ``amount_micros`` of one credit kind in a wallet, opening it if needed.

    ``paid`` is a deposit under a payment rail's key, as a Stripe webhook
    writes it; ``platform`` and ``unfunded`` are grants.
    """
    open_wallet(conn, customer_id)
    if kind == "paid":
        return double_entry.post_deposit(
            conn,
            customer_id,
            amount_micros,
            description="Test deposit",
            idempotency_key=f"stripe:test-{uuid.uuid4().hex}",
            now=now,
        )
    if kind in ("platform", "unfunded"):
        return double_entry.post_credit(
            conn,
            customer_id,
            amount_micros,
            kind=kind,
            description=f"Test {kind} credit",
            idempotency_key=f"test-{kind}-{uuid.uuid4().hex}",
            now=now,
        )
    raise ValueError(f"unknown credit kind {kind!r}")


def charge(conn, customer_id: str, amount_micros: int, *, job_id: str = "", now=None):
    """Spend from a wallet the way the billing loop does."""
    return double_entry.post_charge(
        conn,
        customer_id,
        amount_micros,
        description=f"Test charge {job_id}".strip(),
        job_id=job_id,
        now=now,
    )


def ledger_sum(
    conn, customer_id: str, *, tx_type: str | None = None, job_id: str | None = None
) -> int:
    """The sum of a customer's ledger transactions, optionally of one type or job."""
    clauses, params = ["customer_id = %s"], [customer_id]
    if tx_type is not None:
        clauses.append("tx_type = %s")
        params.append(tx_type)
    if job_id is not None:
        clauses.append("job_id = %s")
        params.append(job_id)
    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(
            "SELECT COALESCE(SUM(amount_micros), 0)::bigint AS total FROM ledger_transactions "
            f"WHERE {' AND '.join(clauses)}",
            params,
        ).fetchone()
    return int(row["total"])
