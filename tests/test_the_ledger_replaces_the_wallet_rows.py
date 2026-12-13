"""The ledger is the only record of a customer's money, and it always balances.

``billing/double_entry.py`` writes every deposit, credit, charge and refund as
a balanced ledger transaction and moves the wallet's credit columns with it.
Migration 202 created the tables and converted the old wallet rows with its
own copy of the same rules. These tests drive both against real PostgreSQL.
The test database is shared and the ledger is append-only, so each test uses
customers it made and never cleans up money rows.
"""

from __future__ import annotations

import importlib.util
import uuid
from pathlib import Path

import psycopg
import pytest

import double_entry
import payment_notices
from billing import get_billing_engine
from db import pg_transaction

MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "api"
    / "migrations"
    / "versions"
    / "202_double_entry_ledger.py"
)
DOLLAR = 1_000_000


def _migration():
    spec = importlib.util.spec_from_file_location("migration_202", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def customer() -> str:
    customer_id = f"ldg-{uuid.uuid4().hex[:12]}"
    get_billing_engine().get_wallet(customer_id)
    return customer_id


def _postings(tx_id: str) -> dict[str, int]:
    with pg_transaction() as conn:
        rows = conn.execute(
            "SELECT account, amount_micros FROM ledger_postings WHERE tx_id = %s", (tx_id,)
        ).fetchall()
    return dict(rows)


def _kinds(customer_id: str) -> tuple[int, int, int, int]:
    with pg_transaction() as conn:
        row = conn.execute(
            "SELECT paid_credit_micros, platform_credit_micros, unfunded_credit_micros, "
            "balance_micros FROM wallets WHERE customer_id = %s",
            (customer_id,),
        ).fetchone()
    return tuple(row)


def _count(customer_id: str) -> int:
    with pg_transaction() as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM ledger_transactions WHERE customer_id = %s", (customer_id,)
        ).fetchone()[0]


# -- one source for every constant -------------------------------------------


def test_the_migration_converts_with_the_same_rules_the_ledger_writes_with():
    migration = _migration()
    assert migration.PAID_DEPOSIT_KEY_PREFIXES == double_entry.PAID_DEPOSIT_KEY_PREFIXES
    assert migration.SPEND_ORDER == double_entry.SPEND_ORDER
    assert migration.ACCOUNTS == double_entry.ACCOUNTS
    assert migration.KIND_COLUMNS == double_entry.KIND_COLUMNS
    assert set(migration.NOTICE_KINDS) == set(payment_notices.NOTICE_KINDS)


def test_the_database_allows_exactly_the_named_accounts():
    with pg_transaction() as conn:
        definition = conn.execute(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
            "WHERE conname = 'ck_ledger_postings_account'"
        ).fetchone()[0]
    named = {part.split("'")[1] for part in definition.split("ARRAY[")[1].split(",")}
    assert named == set(double_entry.ACCOUNTS)


# -- what each kind of money posts -------------------------------------------


def test_a_paid_deposit_credits_paid_credit_and_books_the_tax_it_collected(customer):
    tx = get_billing_engine().deposit(
        customer, 10.0, "top-up", idempotency_key=f"stripe:evt_{customer}", tax_micros=1_300_000
    )
    assert _postings(tx["tx_id"]) == {
        "customer_paid": 10 * DOLLAR,
        "tax_payable": 1_300_000,
        "payments_clearing": -11_300_000,
    }
    assert _kinds(customer) == (10 * DOLLAR, 0, 0, 10 * DOLLAR)


def test_a_deposit_with_no_payment_rail_is_unfunded_and_collects_no_tax(customer):
    tx = get_billing_engine().deposit(customer, 4.0, "seed")
    assert _postings(tx["tx_id"]) == {
        "customer_unfunded": 4 * DOLLAR,
        "unfunded_grants": -4 * DOLLAR,
    }
    with pytest.raises(double_entry.LedgerError):
        get_billing_engine().deposit(customer, 1.0, "seed", tax_micros=1)
    assert _kinds(customer) == (0, 0, 4 * DOLLAR, 4 * DOLLAR)


@pytest.mark.parametrize(
    ("kind", "account", "funding"),
    [
        ("platform", "customer_platform", "platform_promotions"),
        ("unfunded", "customer_unfunded", "unfunded_grants"),
    ],
)
def test_a_credit_is_funded_by_the_kind_it_names(customer, kind, account, funding):
    tx = get_billing_engine().grant_credit(customer, 2.5, "credit", kind=kind)
    assert _postings(tx["tx_id"]) == {account: 2_500_000, funding: -2_500_000}


def test_a_credit_must_name_its_kind(customer):
    with pytest.raises(TypeError):
        get_billing_engine().grant_credit(customer, 1.0, "credit")  # type: ignore[call-arg]
    with pytest.raises(double_entry.LedgerError):
        get_billing_engine().grant_credit(customer, 1.0, "credit", kind="paid")  # type: ignore[arg-type]


def test_a_charge_spends_paid_then_platform_then_unfunded_credit(customer):
    engine = get_billing_engine()
    engine.deposit(customer, 1.0, "paid", idempotency_key=f"paypal-{customer}")
    engine.grant_credit(customer, 2.0, "welcome", kind="platform")
    engine.grant_credit(customer, 3.0, "admin", kind="unfunded")
    charged = engine.charge(customer, 4.0, job_id=f"job-{customer}", description="GPU")
    assert charged["charged"] is True
    assert _postings(charged["tx_id"]) == {
        "customer_paid": -1 * DOLLAR,
        "customer_platform": -2 * DOLLAR,
        "customer_unfunded": -1 * DOLLAR,
        "usage_revenue": 4 * DOLLAR,
    }
    assert _kinds(customer) == (0, 0, 2 * DOLLAR, 2 * DOLLAR)


def test_a_charge_the_balance_cannot_cover_writes_nothing(customer):
    get_billing_engine().deposit(customer, 1.0, "seed")
    with pg_transaction() as conn:
        with pytest.raises(double_entry.InsufficientBalance):
            double_entry.post_charge(conn, customer, DOLLAR + 1, description="too much")
    assert _count(customer) == 1
    assert _kinds(customer)[3] == DOLLAR


def test_a_refund_goes_back_to_the_kinds_its_job_spent_last_spent_first(customer):
    engine = get_billing_engine()
    job = f"job-{customer}"
    engine.deposit(customer, 1.0, "paid", idempotency_key=f"btc-deposit:{customer}")
    engine.grant_credit(customer, 1.0, "welcome", kind="platform")
    engine.grant_credit(customer, 5.0, "admin", kind="unfunded")
    engine.charge(customer, 3.0, job_id=job, description="GPU")  # 1 paid, 1 platform, 1 unfunded
    first = engine.refund_micros(customer, 1_500_000, description="partial", job_id=job)
    assert _postings(first["tx_id"]) == {
        "customer_unfunded": DOLLAR,
        "customer_platform": 500_000,
        "usage_refunds": -1_500_000,
    }
    second = engine.refund_micros(customer, 1_500_000, description="rest", job_id=job)
    assert _postings(second["tx_id"]) == {
        "customer_platform": 500_000,
        "customer_paid": DOLLAR,
        "usage_refunds": -1_500_000,
    }
    assert _kinds(customer) == (DOLLAR, DOLLAR, 5 * DOLLAR, 7 * DOLLAR)


def test_a_refund_never_returns_more_than_its_job_was_charged(customer):
    engine = get_billing_engine()
    job = f"job-{customer}"
    engine.deposit(customer, 5.0, "seed")
    engine.charge(customer, 1.0, job_id=job, description="GPU")
    with pytest.raises(double_entry.RefundExceedsCharges):
        engine.refund_micros(customer, DOLLAR + 1, description="too much", job_id=job)
    with pytest.raises(double_entry.RefundExceedsCharges):
        engine.refund_micros(customer, 1, description="no charge", job_id=f"other-{customer}")
    with pytest.raises(double_entry.LedgerError):
        engine.refund_micros(customer, 1, description="no job", job_id="")
    assert _count(customer) == 2


def test_a_repeated_key_returns_the_first_transaction_and_a_different_amount_is_refused(customer):
    engine = get_billing_engine()
    key = f"stripe:evt_repeat_{customer}"
    first = engine.deposit(customer, 5.0, "top-up", idempotency_key=key)
    again = engine.deposit(customer, 5.0, "top-up (redelivered)", idempotency_key=key)
    assert again["dedup"] is True and again["tx_id"] == first["tx_id"]
    with pytest.raises(double_entry.IdempotencyConflict):
        engine.deposit(customer, 6.0, "top-up", idempotency_key=key)
    assert _kinds(customer)[3] == 5 * DOLLAR
    assert _count(customer) == 1


def test_a_wallet_with_no_row_takes_no_money():
    with pg_transaction() as conn:
        with pytest.raises(double_entry.WalletMissing):
            double_entry.post_credit(
                conn, f"ldg-none-{uuid.uuid4().hex[:8]}", 1, kind="unfunded", description="x"
            )


# -- what the database refuses -----------------------------------------------


def test_no_writer_can_set_a_balance_by_hand(customer):
    with pytest.raises(psycopg.errors.GeneratedAlways):
        with pg_transaction() as conn:
            conn.execute(
                "UPDATE wallets SET balance_micros = 1 WHERE customer_id = %s", (customer,)
            )
    with pytest.raises(psycopg.errors.CheckViolation):
        with pg_transaction() as conn:
            conn.execute(
                "UPDATE wallets SET unfunded_credit_micros = -1 WHERE customer_id = %s",
                (customer,),
            )


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE ledger_postings SET amount_micros = amount_micros WHERE tx_id = %(tx)s",
        "DELETE FROM ledger_postings WHERE tx_id = %(tx)s",
        "UPDATE ledger_transactions SET description = 'x' WHERE tx_id = %(tx)s",
        "DELETE FROM ledger_transactions WHERE tx_id = %(tx)s",
        "TRUNCATE ledger_postings",
        "TRUNCATE ledger_transactions CASCADE",
    ],
)
def test_the_ledger_refuses_every_rewrite(customer, statement):
    tx = get_billing_engine().deposit(customer, 1.0, "seed")["tx_id"]
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with pg_transaction() as conn:
            conn.execute(statement, {"tx": tx})
    assert len(_postings(tx)) == 2


@pytest.mark.parametrize(
    "postings",
    [
        [("customer_unfunded", 5)],
        [("customer_unfunded", 5), ("unfunded_grants", -4)],
        [("customer_unfunded", 4), ("customer_paid", 1)],
        [("customer_unfunded", 3), ("unfunded_grants", -3)],
    ],
    ids=["one-line", "unbalanced", "nothing-funds-it", "customer-side-not-the-amount"],
)
def test_a_transaction_that_does_not_balance_cannot_commit(customer, postings):
    tx_id = f"TX-test-{uuid.uuid4().hex}"
    with pytest.raises(psycopg.errors.CheckViolation):
        with pg_transaction() as conn:
            conn.execute(
                "INSERT INTO ledger_transactions (tx_id, customer_id, tx_type, amount_micros, "
                "balance_after_micros, created_at) VALUES (%s, %s, 'credit', 5, 5, 0)",
                (tx_id, customer),
            )
            for account, micros in postings:
                conn.execute(
                    "INSERT INTO ledger_postings (tx_id, account, amount_micros) "
                    "VALUES (%s, %s, %s)",
                    (tx_id, account, micros),
                )
    assert _count(customer) == 0


# -- the one-time conversion -------------------------------------------------


def _row(customer, tx_type, amount, *, at, key="", job="", description=""):
    return {
        "tx_id": f"TX-{at}-{tx_type}",
        "customer_id": customer,
        "tx_type": tx_type,
        "amount_micros": amount,
        "balance_after_micros": None,
        "description": description,
        "job_id": job,
        "idempotency_key": key,
        "created_at": float(at),
    }


def test_the_conversion_posts_old_rows_as_the_ledger_would_post_them(customer):
    """The same history replayed by the migration and written by the ledger agrees line for line."""
    job = f"job-{customer}"
    history = [
        ("deposit", 2 * DOLLAR, {"key": f"stripe:evt_{customer}"}),
        ("credit", DOLLAR, {"key": f"free-credits-{customer}"}),
        ("credit", 3 * DOLLAR, {"key": f"admin-credit:{customer}:1"}),
        ("deposit", DOLLAR, {}),
        ("charge", -4 * DOLLAR, {"job": job}),
        ("refund", 1_500_000, {"job": job}),
        ("charge", -DOLLAR, {"job": f"{job}-b"}),
    ]
    rows = [
        _row(customer, tx_type, amount, at=n, **options)
        for n, (tx_type, amount, options) in enumerate(history, start=1)
    ]
    transactions, notices, balances = _migration().replay(rows)
    assert notices == []

    engine = get_billing_engine()
    written = []
    for tx_type, amount, options in history:
        key = options.get("key", "")
        if tx_type == "deposit":
            written.append(engine.deposit(customer, amount / DOLLAR, "x", idempotency_key=key))
        elif tx_type == "credit":
            kind = "platform" if key.startswith("free-credits-") else "unfunded"
            written.append(engine.grant_credit(customer, amount / DOLLAR, "x", key, kind=kind))
        elif tx_type == "charge":
            written.append(engine.charge(customer, -amount / DOLLAR, job_id=options["job"]))
        else:
            written.append(
                engine.refund_micros(customer, amount, description="x", job_id=options["job"])
            )
    assert [tx["postings"] for tx in transactions] == [_postings(w["tx_id"]) for w in written]
    assert sum(balances[customer].values()) == _kinds(customer)[3]
    assert tuple(balances[customer][a] for a in double_entry.SPEND_ORDER) == _kinds(customer)[:3]


def test_a_charge_the_history_cannot_cover_is_preceded_by_a_labelled_write_off_of_the_shortfall():
    """The old wallet let a charge go below zero; no unpaid usage survives the conversion."""
    migration = _migration()
    rows = [
        _row("c", "deposit", DOLLAR, at=1, key="stripe:evt_paid"),
        _row("c", "charge", -DOLLAR - 7, at=2),
        _row("c", "credit", 5, at=3, key="admin-credit:c:1"),
        _row("c", "charge", -9, at=4),
    ]
    transactions, _notices, balances = migration.check_conversion(rows, {"c": -11})
    assert [tx["tx_type"] for tx in transactions] == [
        "deposit",
        "credit",
        "charge",
        "credit",
        "credit",
        "charge",
    ]
    write_offs = [tx for tx in transactions if tx["tx_id"].endswith("-write-off")]
    assert [tx["postings"] for tx in write_offs] == [
        {"customer_unfunded": 7, "unfunded_grants": -7},
        {"customer_unfunded": 4, "unfunded_grants": -4},
    ]
    assert all(tx["description"] == migration.WRITE_OFF_DESCRIPTION for tx in write_offs)
    assert [tx["idempotency_key"] for tx in write_offs] == [
        "conversion-write-off:TX-2-charge",
        "conversion-write-off:TX-4-charge",
    ]
    # Paid money pays first and is never written off; the wallet ends at zero.
    assert transactions[2]["postings"] == {
        "customer_paid": -DOLLAR,
        "customer_unfunded": -7,
        "usage_revenue": DOLLAR + 7,
    }
    assert migration.written_off(transactions) == {"c": 11}
    assert balances["c"] == {"customer_paid": 0, "customer_platform": 0, "customer_unfunded": 0}
    assert all(tx["balance_after_micros"] >= 0 for tx in transactions)


def test_a_write_off_the_wallet_does_not_show_is_refused():
    """Only a wallet the rows really took below zero may be written off."""
    migration = _migration()
    rows = [_row("c", "charge", -5, at=1)]
    with pytest.raises(migration.ConversionRefused, match="differ"):
        migration.check_conversion(rows, {"c": 0})


def test_the_conversion_skips_rows_that_moved_nothing_and_moves_notices_out_of_the_ledger():
    migration = _migration()
    rows = [
        _row("c", "deposit", 0, at=1),
        _row("c", "deposit", None, at=2),
        _row(
            "c",
            "dispute_created",
            0,
            at=3,
            key="stripe:dp_1",
            description="Stripe dispute dp_1 (12.34; balance not changed)",
        ),
    ]
    transactions, notices, _balances = migration.replay(rows)
    assert transactions == []
    assert [(n["kind"], n["amount_micros"]) for n in notices] == [("dispute_created", 12_340_000)]


def test_the_conversion_books_a_refund_with_no_charge_behind_it_as_platform_credit():
    transactions, _notices, balances = _migration().replay([_row("c", "refund", 700, at=1)])
    assert transactions[0]["postings"] == {"customer_platform": 700, "usage_refunds": -700}
    assert transactions[0]["job_id"] == transactions[0]["tx_id"]
    assert balances["c"]["customer_platform"] == 700


def test_rows_sharing_a_timestamp_replay_in_the_order_their_balance_chain_shows():
    """A random tx_id must not put a charge before the deposit that paid for it."""
    deposit = {**_row("c", "deposit", DOLLAR, at=5, key="stripe:evt_tie"), "tx_id": "TX-5-ffff"}
    charge = {**_row("c", "charge", -DOLLAR, at=5), "tx_id": "TX-5-0000"}
    deposit["balance_after_micros"], charge["balance_after_micros"] = DOLLAR, 0
    assert sorted([deposit, charge], key=lambda r: r["tx_id"])[0] is charge
    transactions, _notices, balances = _migration().replay([charge, deposit])
    assert [tx["tx_type"] for tx in transactions] == ["deposit", "charge"]
    assert balances["c"] == {"customer_paid": 0, "customer_platform": 0, "customer_unfunded": 0}


def test_a_refused_conversion_rolls_the_new_schema_back_with_it(monkeypatch):
    """Schema and conversion are one unit: a refusal cannot leave empty ledger tables behind."""
    migration = _migration()
    units = []
    monkeypatch.setattr(
        migration, "apply_in_own_transactions", lambda u, **_kw: units.extend(list(u))
    )
    migration.upgrade()
    assert len(units) == 1, [label for label, _apply in units]
