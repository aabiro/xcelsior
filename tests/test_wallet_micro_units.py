"""Wallet ledger in integer minor units (Track B B9.5a, companion §4.4 r6).

The defect these tests pin is measured, not theoretical. Against this
database, 1000 postings of $0.07 accumulate to 69.99999999999966 rather
than 70.00. Per operation that is negligible; what breaks is that
`sum(amount)` over the ledger stops equalling the stored balance — which
is the comparison `DA§8.7`'s finance reconciliation makes, so the drift
turns a reconciliation report permanently noisy.

Migration 068 made the minor column authoritative, and migration 087 removed
the float twins. Migration 202 replaced the wallet's own transaction rows with
a double-entry ledger (`ledger_transactions`, `ledger_postings`) and split the
balance into three kinds of credit, with `wallets.balance_micros` generated as
their sum. Money now moves only through `billing/double_entry.py`, so these
tests move it through `tests/_ledger.py` under a new customer id each run, and
leave the rows behind because the ledger is append-only.
"""

from __future__ import annotations

import random
import uuid

import pytest

import double_entry
from db import pg_transaction
from money import cad_to_micros, micros_to_cad
from tests._ledger import charge, fund, open_wallet, unique_customer

WALLET_MINOR_TABLES = {
    "wallets": (
        "paid_credit_micros",
        "platform_credit_micros",
        "unfunded_credit_micros",
        "balance_micros",
        "total_deposited_micros",
        "total_spent_micros",
        "total_refunded_micros",
    ),
    "ledger_transactions": ("amount_micros", "balance_after_micros"),
    "ledger_postings": ("amount_micros",),
    "payment_notices": ("amount_micros",),
    "wallet_holds": ("amount_micros",),
}

LEDGER_TABLES = ("ledger_transactions", "ledger_postings")


@pytest.fixture
def wallet():
    """An open wallet under a new id, with an optional opening paid balance."""

    def _make(balance_micros: int = 0) -> str:
        customer_id = unique_customer("wtest")
        with pg_transaction() as conn:
            open_wallet(conn, customer_id)
            if balance_micros:
                fund(conn, customer_id, balance_micros, kind="paid")
        return customer_id

    return _make


def _row(customer_id: str):
    with pg_transaction() as conn:
        return conn.execute(
            "SELECT balance_micros FROM wallets WHERE customer_id = %s",
            (customer_id,),
        ).fetchone()


# ───────────────────── conversion helpers ─────────────────────


@pytest.mark.parametrize(
    "dollars,cents",
    [(0.07, 70_000), (19.99, 19_990_000), (0.0073, 7_300), (0.000001, 1), ("12.34", 12_340_000)],
)
def test_cad_to_micros_is_exact(dollars, cents):
    assert cad_to_micros(dollars) == cents


def test_naive_float_conversion_is_wrong():
    """Why the Decimal path exists. Ordinary value, wrong answer."""
    assert int(1.15 * 100) == 114
    assert cad_to_micros(1.15) == 1_150_000


def test_micros_to_cad_round_trips():
    for cents in (1, 7, 1999, 2500, 100_000, 99_999_999):
        assert cad_to_micros(micros_to_cad(cents)) == cents


# ───────────────────── the drift itself ─────────────────────


def test_integer_accumulation_does_not_drift(wallet):
    """The regression, driven through the real ledger.

    A float balance incremented 1000 times by $0.07 lands on
    69.99999999999966. The integer balance must land on exactly $70.
    """
    customer_id = wallet(0)

    with pg_transaction() as conn:
        for _ in range(1000):
            fund(conn, customer_id, 70_000, kind="platform")

    row = _row(customer_id)
    assert row is not None
    assert row[0] == 70_000_000, f"integer balance drifted: {row[0]}"


def test_ledger_sum_equals_stored_balance(wallet):
    """The equality finance reconciliation depends on (`DA§8.7`).

    Two hundred random credits and charges: the ledger rows, the customer
    postings and the stored balance must all come to the same integer.
    """
    customer_id = wallet(0)
    postings = [1_000_000] + [random.choice((-1, 1)) * random.randint(1, 5000) for _ in range(199)]

    with pg_transaction() as conn:
        for i, amount in enumerate(postings):
            if amount > 0:
                fund(conn, customer_id, amount, kind="paid")
            else:
                charge(conn, customer_id, -amount, job_id=f"job-{customer_id}-{i}")

    with pg_transaction() as conn:
        ledger_sum = conn.execute(
            "SELECT sum(amount_micros) FROM ledger_transactions WHERE customer_id = %s",
            (customer_id,),
        ).fetchone()
        customer_postings = conn.execute(
            """SELECT sum(p.amount_micros) FROM ledger_postings p
                 JOIN ledger_transactions t ON t.tx_id = p.tx_id
                WHERE t.customer_id = %s AND p.account LIKE 'customer_%%'""",
            (customer_id,),
        ).fetchone()
        stored = conn.execute(
            "SELECT balance_micros FROM wallets WHERE customer_id = %s",
            (customer_id,),
        ).fetchone()

    assert ledger_sum is not None and customer_postings is not None and stored is not None
    assert ledger_sum[0] == customer_postings[0] == stored[0] == sum(postings), (
        "the ledger sum and the stored balance disagree; this is exactly "
        "the discrepancy a finance reconciliation would report"
    )


# ───────────── rolling-deploy safety: both writer generations ─────────────


def test_micros_columns_are_integers():
    with pg_transaction() as conn:
        for table, columns in WALLET_MINOR_TABLES.items():
            for column in columns:
                row = conn.execute(
                    "SELECT data_type FROM information_schema.columns "
                    "WHERE table_name = %s AND column_name = %s",
                    (table, column),
                ).fetchone()
                assert row is not None and row[0] == "bigint", (
                    f"{table}.{column} is {row[0] if row else 'missing'}, not "
                    f"bigint — money must not be a binary float"
                )


def test_accumulating_totals_cannot_go_negative(wallet):
    import psycopg

    customer_id = wallet(0)
    with pytest.raises(psycopg.errors.CheckViolation):
        with pg_transaction() as conn:
            conn.execute(
                "UPDATE wallets SET total_spent_micros = -1 WHERE customer_id = %s",
                (customer_id,),
            )


def test_no_kind_of_credit_and_so_no_balance_can_go_negative(wallet):
    """Overdraft is gone: each kind of credit has a floor of zero.

    The wallet once allowed a negative balance as a grace period. With prepaid
    credit split by kind, the database refuses a negative kind and the ledger
    refuses a charge the balance cannot cover, writing nothing.
    """
    with pg_transaction() as conn:
        checks = {r[0] for r in conn.execute("""SELECT pg_get_constraintdef(oid) FROM pg_constraint
                    WHERE conrelid = 'wallets'::regclass AND contype = 'c'""").fetchall()}
    for kind in ("paid", "platform", "unfunded"):
        assert f"CHECK (({kind}_credit_micros >= 0))" in checks

    customer_id = wallet(1_000_000)
    with pytest.raises(double_entry.InsufficientBalance):
        with pg_transaction() as conn:
            charge(conn, customer_id, 1_000_001, job_id=f"job-{customer_id}")
    assert _row(customer_id) == (1_000_000,)


def test_no_float_money_column_survives_on_wallets():
    """Migration 087 removed the float twins; only integers remain.

    The dual-write era is over: there is one representation, so the class of
    bug where a reader picked the lossy column cannot recur.
    """
    from db import _get_pg_pool

    with _get_pg_pool().connection() as conn:
        rows = conn.execute("""SELECT column_name FROM information_schema.columns
                WHERE table_schema = 'public'
                  AND table_name IN ('wallets', 'ledger_transactions',
                                     'ledger_postings', 'payment_notices',
                                     'wallet_holds', 'usage_meters',
                                     'payout_splits')
                  AND column_name LIKE '%_cad'""").fetchall()
    assert not [r[0] for r in rows], f"float money columns still present: {rows}"


#: The one trigger these tables may carry, and it is not a projection: the
#: zero-balance clock (migration 218) records when a wallet was suspended for
#: its balance, in ``wallets.zero_since``, and writes no money column.
NOT_A_PROJECTION = {"wallets_zero_balance_clock": "wallet_zero_balance_clock"}


def test_no_projection_trigger_survives():
    """The triggers existed only to keep the float twins in step."""
    import re

    from db import _get_pg_pool

    with _get_pg_pool().connection() as conn:
        rows = conn.execute("""SELECT tg.tgname, p.proname, pg_get_functiondef(p.oid)
                 FROM pg_trigger tg
                 JOIN pg_class cl ON cl.oid = tg.tgrelid
                 JOIN pg_proc p ON p.oid = tg.tgfoid
                WHERE NOT tg.tgisinternal
                  AND cl.relname IN ('wallets', 'payment_notices',
                                     'wallet_holds', 'usage_meters')""").fetchall()
    assert {r[0]: r[1] for r in rows} == NOT_A_PROJECTION, f"projection triggers: {rows}"
    (body,) = [r[2] for r in rows]
    assert set(re.findall(r"NEW\.(\w+)\s*:=", body)) == {"zero_since"}, "it writes only its clock"


def test_the_ledger_tables_carry_only_their_integrity_triggers():
    """Each ledger table refuses rewrites and truncation and must balance at commit.

    These are the only triggers on the ledger. None of them computes or copies
    a money value, so none of them can be a float projection.
    """
    from db import _get_pg_pool

    with _get_pg_pool().connection() as conn:
        rows = conn.execute(
            """SELECT cl.relname, tg.tgname FROM pg_trigger tg
                 JOIN pg_class cl ON cl.oid = tg.tgrelid
                WHERE NOT tg.tgisinternal AND cl.relname = ANY(%s)""",
            (list(LEDGER_TABLES),),
        ).fetchall()
    assert sorted(rows) == sorted(
        (table, f"{table}_{suffix}")
        for table in LEDGER_TABLES
        for suffix in ("append_only", "balanced", "no_truncate")
    )
