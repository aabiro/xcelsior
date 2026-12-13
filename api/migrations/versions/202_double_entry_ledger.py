"""The double-entry ledger replaces the wallet rows: every micro has a source and a destination.

``wallet_transactions`` was single-entry: a signed amount per customer whose sum
is the balance. It said that money arrived or left, never where it came from or
went, and nothing stopped a writer from changing ``wallets.balance_micros``
without a row. The definitive billing rules ("Every cent is in a ledger",
"Credit") need both sides, and three kinds of credit spent in a fixed order.
This revision replaces the old table outright. It is a clean cutover: no code
writes or reads ``wallet_transactions`` after it, and the table is dropped.

**`ledger_transactions`**: one row per movement of a customer's money, with the
fields the wallet rows had (``tx_id``, ``tx_type``, signed ``amount_micros``,
``balance_after_micros``, ``description``, ``job_id``, ``idempotency_key``,
``created_at``). ``tx_type`` is ``deposit``, ``credit``, ``charge`` or
``refund``; the sign of the amount follows from it, and a refund names its job.

**`ledger_postings`**: the lines of a transaction, one per account, summing to
zero. The customer's side is split across ``customer_paid``,
``customer_platform`` and ``customer_unfunded``, and those lines sum to the
transaction's amount. A deferred constraint trigger checks both at commit, so
a half-written or unbalanced transaction cannot commit. Both tables refuse
``UPDATE``, ``DELETE`` and ``TRUNCATE`` for every role.

**`payment_notices`**: disputes, card refunds and PayPal reversals, which were
zero-amount wallet rows. They move no money, so they are not ledger rows.

**`wallets`** gains ``paid_credit_micros``, ``platform_credit_micros`` and
``unfunded_credit_micros`` (never negative), and ``balance_micros`` becomes a
column generated from their sum: no writer can set a balance by hand.

The rules for each transaction (accounts, spending order, where a refund goes)
live in ``billing/double_entry.py``, the only writer from here on. A migration
does not import application code, so the conversion below applies the same
rules to the old rows, and ``tests/test_the_ledger_replaces_the_wallet_rows.py``
fails if the two ever disagree.

**Conversion**, in the same transaction that creates the schema, holding
``wallets`` and ``wallet_transactions`` exclusively (there are no live
customers; the maintainer runs this deploy with billing stopped), so a refusal
leaves nothing behind. Each customer's rows are replayed in the order they were
written: by ``created_at``, and rows sharing a ``created_at`` in the order their
``balance_after_micros`` chain shows (:func:`history_order`).
``api/scripts/ledger_conversion_dry_run.py`` runs the same replay read-only
against a database before the deploy:

* a zero or NULL amount on a money row moves nothing and is skipped; a
  payment-notice row moves to ``payment_notices`` with the amount its
  description records, and the description loses that amount suffix
  (downgrade writes it back);
* a deposit under a payment rail's key is paid credit (tax was not recorded
  before this revision, so none is posted); any other deposit is unfunded;
* a credit under a ``free-credits-`` (welcome) or ``sla:`` key is platform
  credit; any other credit (admin, test-mode top-up) is unfunded;
* a charge spends paid, then platform, then unfunded credit. The old wallet let
  a charge take the balance below zero; the rules allow no unpaid usage, so a
  charge the replayed balance cannot cover is preceded by a write-off: a credit
  of exactly the shortfall, as unfunded credit against ``unfunded_grants``,
  under a ``conversion-write-off:<charge tx_id>`` key and labelled as such. No
  paid money is touched, and a wallet that was below zero converts at the
  balance its later rows leave;
* a refund goes back to the kinds that job's charges spent, last-spent first.
  A refund larger than its job's charges, or with no job, could not be written
  after this revision; the part with no charge behind it is posted as platform
  credit against ``usage_refunds``, which is what it was: credit Xcelsior gave.

``balance_after_micros`` is recomputed from the replay. The migration refuses
to run, and changes nothing, if a customer has rows but no wallet, or if any
wallet's balance differs from its replay less its write-offs. Then
``billing_history_dispositions.credit_tx_id`` is pointed at
``ledger_transactions`` and ``wallet_transactions`` is dropped.

Downgrade rebuilds ``wallet_transactions`` from the ledger and the notices,
makes ``balance_micros`` an ordinary column again, and drops the rest. A
write-off comes back as the credit row it is, so a wallet that was below zero
stays at its converted balance.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "202"
down_revision = "201"
branch_labels = None
depends_on = None

log = logging.getLogger("alembic.migration_200")

#: Must equal ``PAID_DEPOSIT_KEY_PREFIXES`` in ``billing/double_entry.py``.
PAID_DEPOSIT_KEY_PREFIXES = ("stripe:", "paypal-", "btc-deposit:", "ln-deposit:")
#: Credits the platform paid for, by the keys their writers used.
PLATFORM_CREDIT_KEY_PREFIXES = ("free-credits-", "sla:")
#: Must equal ``SPEND_ORDER`` in ``billing/double_entry.py``.
SPEND_ORDER = ("customer_paid", "customer_platform", "customer_unfunded")
#: Must equal ``ACCOUNTS`` in ``billing/double_entry.py``.
ACCOUNTS = (
    *SPEND_ORDER,
    "payments_clearing",
    "tax_payable",
    "platform_promotions",
    "unfunded_grants",
    "usage_revenue",
    "usage_refunds",
)
KIND_COLUMNS = {
    "customer_paid": "paid_credit_micros",
    "customer_platform": "platform_credit_micros",
    "customer_unfunded": "unfunded_credit_micros",
}
#: Must equal ``NOTICE_KINDS`` in ``billing/payment_notices.py``.
NOTICE_KINDS = (
    "dispute_created",
    "dispute_won",
    "dispute_lost",
    "charge_refunded",
    "paypal_refund",
    "paypal_reversal",
)
TX_TYPES = ("deposit", "credit", "charge", "refund")
#: How ``record_payment_notice`` wrote the amount into a notice row's description.
NOTICE_AMOUNT = re.compile(r"\((\d+)\.(\d{2}); balance not changed\)$")

TABLES = (
    "wallets",
    "wallet_transactions",
    "ledger_transactions",
    "ledger_postings",
    "payment_notices",
    "billing_history_dispositions",
)


def _quoted(values) -> str:
    return ", ".join(f"'{value}'" for value in values)


# The statements below are written out in full, not built from the tuples
# above, so no SQL here is assembled from strings. ``_check_statements`` at the
# end of this module fails at import if a statement and its tuple drift apart.

CREATE_TRANSACTIONS = """
    CREATE TABLE IF NOT EXISTS ledger_transactions (
        tx_id                 TEXT PRIMARY KEY,
        customer_id           TEXT NOT NULL REFERENCES wallets (customer_id),
        tx_type               TEXT NOT NULL,
        amount_micros         BIGINT NOT NULL,
        balance_after_micros  BIGINT NOT NULL,
        description           TEXT NOT NULL DEFAULT '',
        job_id                TEXT NOT NULL DEFAULT '',
        idempotency_key       TEXT NOT NULL DEFAULT '',
        created_at            DOUBLE PRECISION NOT NULL,
        CONSTRAINT ck_ledger_transactions_type
            CHECK (tx_type IN ('deposit', 'credit', 'charge', 'refund')),
        CONSTRAINT ck_ledger_transactions_sign
            CHECK ((tx_type = 'charge') = (amount_micros < 0) AND amount_micros <> 0),
        CONSTRAINT ck_ledger_transactions_balance CHECK (balance_after_micros >= 0),
        CONSTRAINT ck_ledger_transactions_refund_job CHECK (tx_type <> 'refund' OR job_id <> '')
    )
"""

CREATE_POSTINGS = """
    CREATE TABLE IF NOT EXISTS ledger_postings (
        tx_id          TEXT NOT NULL REFERENCES ledger_transactions (tx_id),
        account        TEXT NOT NULL,
        amount_micros  BIGINT NOT NULL,
        PRIMARY KEY (tx_id, account),
        CONSTRAINT ck_ledger_postings_account CHECK (account IN (
            'customer_paid', 'customer_platform', 'customer_unfunded', 'payments_clearing',
            'tax_payable', 'platform_promotions', 'unfunded_grants', 'usage_revenue',
            'usage_refunds'
        )),
        CONSTRAINT ck_ledger_postings_nonzero CHECK (amount_micros <> 0)
    )
"""

CREATE_NOTICES = """
    CREATE TABLE IF NOT EXISTS payment_notices (
        notice_id        TEXT PRIMARY KEY,
        customer_id      TEXT NOT NULL,
        kind             TEXT NOT NULL,
        amount_micros    BIGINT NOT NULL,
        description      TEXT NOT NULL DEFAULT '',
        idempotency_key  TEXT NOT NULL,
        created_at       DOUBLE PRECISION NOT NULL,
        CONSTRAINT ck_payment_notices_kind CHECK (kind IN (
            'dispute_created', 'dispute_won', 'dispute_lost', 'charge_refunded',
            'paypal_refund', 'paypal_reversal'
        )),
        CONSTRAINT ck_payment_notices_amount CHECK (amount_micros >= 0),
        CONSTRAINT ck_payment_notices_key CHECK (idempotency_key <> ''),
        CONSTRAINT uq_payment_notices_key UNIQUE (idempotency_key)
    )
"""

CREATE_INDEXES = (
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_ledger_tx_idempotency "
    "ON ledger_transactions (idempotency_key) WHERE idempotency_key <> ''",
    "CREATE INDEX IF NOT EXISTS idx_ledger_tx_customer_created "
    "ON ledger_transactions (customer_id, created_at DESC, tx_id DESC)",
    "CREATE INDEX IF NOT EXISTS idx_ledger_tx_customer_type "
    "ON ledger_transactions (customer_id, tx_type, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_ledger_tx_customer_job "
    "ON ledger_transactions (customer_id, job_id) WHERE job_id <> ''",
    "CREATE INDEX IF NOT EXISTS idx_ledger_tx_time ON ledger_transactions (created_at)",
    "CREATE INDEX IF NOT EXISTS idx_ledger_postings_account ON ledger_postings (account)",
    "CREATE INDEX IF NOT EXISTS idx_payment_notices_customer "
    "ON payment_notices (customer_id, created_at)",
)

BALANCED_FUNCTION = """
    CREATE OR REPLACE FUNCTION ledger_transaction_must_balance() RETURNS trigger
    LANGUAGE plpgsql
    SET search_path = pg_catalog, public
    AS $$
    DECLARE
        v_tx_id TEXT := NEW.tx_id;
        v_lines INTEGER;
        v_sum NUMERIC;
        v_customer NUMERIC;
        v_amount BIGINT;
    BEGIN
        SELECT COUNT(*), COALESCE(SUM(amount_micros), 0),
               COALESCE(SUM(amount_micros) FILTER (WHERE account IN (
                   'customer_paid', 'customer_platform', 'customer_unfunded'
               )), 0)
          INTO v_lines, v_sum, v_customer
          FROM ledger_postings WHERE tx_id = v_tx_id;
        SELECT amount_micros INTO v_amount FROM ledger_transactions WHERE tx_id = v_tx_id;
        IF v_amount IS NULL OR v_lines < 2 OR v_sum <> 0 OR v_customer <> v_amount THEN
            RAISE EXCEPTION 'ledger transaction % does not balance: % postings summing to %, '
                            '% to the customer against an amount of %',
                            v_tx_id, v_lines, v_sum, v_customer, v_amount
                USING ERRCODE = 'check_violation';
        END IF;
        RETURN NULL;
    END
    $$
"""

APPEND_ONLY_FUNCTION = """
    CREATE OR REPLACE FUNCTION ledger_append_only() RETURNS trigger
    LANGUAGE plpgsql
    SET search_path = pg_catalog
    AS $$
    BEGIN
        RAISE EXCEPTION '% is append-only: correct it with a new transaction, not %',
                        TG_TABLE_NAME, TG_OP
            USING ERRCODE = 'insufficient_privilege';
    END
    $$
"""

TRIGGERS = (
    (
        "ledger_transactions_balanced",
        "ledger_transactions",
        "CREATE CONSTRAINT TRIGGER ledger_transactions_balanced AFTER INSERT "
        "ON ledger_transactions DEFERRABLE INITIALLY DEFERRED FOR EACH ROW "
        "EXECUTE FUNCTION ledger_transaction_must_balance()",
    ),
    (
        "ledger_postings_balanced",
        "ledger_postings",
        "CREATE CONSTRAINT TRIGGER ledger_postings_balanced AFTER INSERT "
        "ON ledger_postings DEFERRABLE INITIALLY DEFERRED FOR EACH ROW "
        "EXECUTE FUNCTION ledger_transaction_must_balance()",
    ),
    (
        "ledger_transactions_append_only",
        "ledger_transactions",
        "CREATE TRIGGER ledger_transactions_append_only BEFORE UPDATE OR DELETE "
        "ON ledger_transactions FOR EACH ROW EXECUTE FUNCTION ledger_append_only()",
    ),
    (
        "ledger_transactions_no_truncate",
        "ledger_transactions",
        "CREATE TRIGGER ledger_transactions_no_truncate BEFORE TRUNCATE "
        "ON ledger_transactions FOR EACH STATEMENT EXECUTE FUNCTION ledger_append_only()",
    ),
    (
        "ledger_postings_append_only",
        "ledger_postings",
        "CREATE TRIGGER ledger_postings_append_only BEFORE UPDATE OR DELETE "
        "ON ledger_postings FOR EACH ROW EXECUTE FUNCTION ledger_append_only()",
    ),
    (
        "ledger_postings_no_truncate",
        "ledger_postings",
        "CREATE TRIGGER ledger_postings_no_truncate BEFORE TRUNCATE "
        "ON ledger_postings FOR EACH STATEMENT EXECUTE FUNCTION ledger_append_only()",
    ),
)

#: ``DROP TRIGGER`` for each trigger above, so a re-run replaces them.
DROP_TRIGGERS = (
    "DROP TRIGGER IF EXISTS ledger_transactions_balanced ON ledger_transactions",
    "DROP TRIGGER IF EXISTS ledger_postings_balanced ON ledger_postings",
    "DROP TRIGGER IF EXISTS ledger_transactions_append_only ON ledger_transactions",
    "DROP TRIGGER IF EXISTS ledger_transactions_no_truncate ON ledger_transactions",
    "DROP TRIGGER IF EXISTS ledger_postings_append_only ON ledger_postings",
    "DROP TRIGGER IF EXISTS ledger_postings_no_truncate ON ledger_postings",
)

ADD_KIND_COLUMNS = (
    "ALTER TABLE wallets ADD COLUMN IF NOT EXISTS paid_credit_micros BIGINT NOT NULL DEFAULT 0 "
    "CONSTRAINT ck_wallets_paid_credit_micros_non_negative CHECK (paid_credit_micros >= 0)",
    "ALTER TABLE wallets ADD COLUMN IF NOT EXISTS platform_credit_micros BIGINT NOT NULL "
    "DEFAULT 0 CONSTRAINT ck_wallets_platform_credit_micros_non_negative "
    "CHECK (platform_credit_micros >= 0)",
    "ALTER TABLE wallets ADD COLUMN IF NOT EXISTS unfunded_credit_micros BIGINT NOT NULL "
    "DEFAULT 0 CONSTRAINT ck_wallets_unfunded_credit_micros_non_negative "
    "CHECK (unfunded_credit_micros >= 0)",
)

DROP_KIND_COLUMNS = (
    "ALTER TABLE wallets DROP COLUMN IF EXISTS paid_credit_micros",
    "ALTER TABLE wallets DROP COLUMN IF EXISTS platform_credit_micros",
    "ALTER TABLE wallets DROP COLUMN IF EXISTS unfunded_credit_micros",
)


def _check_statements() -> None:
    """Each list a statement spells out is exactly the tuple it stands for."""
    lists = (
        (CREATE_TRANSACTIONS, "tx_type", TX_TYPES),
        (CREATE_POSTINGS, "account", ACCOUNTS),
        (CREATE_NOTICES, "kind", NOTICE_KINDS),
        (BALANCED_FUNCTION, "account", SPEND_ORDER),
    )
    for statement, column, names in lists:
        pattern = re.compile(r"\b" + re.escape(column) + r" IN \(([^)]*)\)")
        listed = pattern.search(" ".join(statement.split()))
        if listed is None or listed.group(1).strip() != _quoted(names):
            raise RuntimeError("migration 200 lists other values than " + repr(names))
    # "ALTER TABLE wallets ADD COLUMN IF NOT EXISTS <column> ..." and
    # "ALTER TABLE wallets DROP COLUMN IF EXISTS <column>".
    added = tuple(statement.split()[8] for statement in ADD_KIND_COLUMNS)
    dropped = tuple(statement.split()[7] for statement in DROP_KIND_COLUMNS)
    if added != tuple(KIND_COLUMNS.values()) or dropped != added:
        raise RuntimeError("migration 200 changes other wallet columns than " + repr(KIND_COLUMNS))
    if {name for name, _table, _definition in TRIGGERS} != {s.split()[4] for s in DROP_TRIGGERS}:
        raise RuntimeError("migration 200 drops other triggers than it creates")


_check_statements()


class ConversionRefused(RuntimeError):
    """The wallet rows do not convert cleanly; nothing was changed."""


def _kind_of_credit(tx_type: str, key: str) -> str:
    if tx_type == "deposit":
        return "customer_paid" if key.startswith(PAID_DEPOSIT_KEY_PREFIXES) else "customer_unfunded"
    return (
        "customer_platform" if key.startswith(PLATFORM_CREDIT_KEY_PREFIXES) else "customer_unfunded"
    )


_FUNDING = {
    "customer_paid": "payments_clearing",
    "customer_platform": "platform_promotions",
    "customer_unfunded": "unfunded_grants",
}

#: The idempotency-key prefix and description of a conversion write-off.
WRITE_OFF_KEY_PREFIX = "conversion-write-off:"
WRITE_OFF_DESCRIPTION = (
    "Written off at the ledger conversion: usage this wallet could not cover "
    "(the rules allow no unpaid usage)"
)


def written_off(transactions: list[dict]) -> dict[str, int]:
    """Each customer's total conversion write-off, in micros."""
    totals: dict[str, int] = defaultdict(int)
    for tx in transactions:
        if tx["idempotency_key"].startswith(WRITE_OFF_KEY_PREFIX):
            totals[tx["customer_id"]] += tx["amount_micros"]
    return dict(totals)


def _moves_money(row) -> bool:
    return row["tx_type"] in TX_TYPES and int(row["amount_micros"] or 0) != 0


def _next_in_chain(candidates: list[dict], before: int) -> dict:
    """The row written next: the one whose balance before it is ``before``."""
    for row in candidates:
        if not _moves_money(row):
            return row  # a notice or zero row moves nothing; its place is immaterial
    for row in candidates:
        after = row["balance_after_micros"]
        if after is not None and int(after) - int(row["amount_micros"]) == before:
            return row
    return candidates[0]


def history_order(rows) -> list[dict]:
    """Each customer's wallet rows in the order they were written.

    Rows sort by ``created_at``. Every writer recorded the balance it left in
    ``balance_after_micros`` while holding the wallet row lock, so for rows of
    one customer that share a ``created_at`` the chain says which came first:
    the next row is the one whose balance before it (``balance_after_micros``
    minus its amount) is the balance the previous row left. Ordering such ties
    by ``tx_id``, which is random, could replay a charge before the deposit
    that paid for it and write off a shortfall that never happened. Rows the
    chain cannot place keep ``tx_id`` order.
    """
    by_customer: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_customer[row["customer_id"]].append(row)
    ordered: list[dict] = []
    for customer in sorted(by_customer):
        mine = sorted(
            by_customer[customer], key=lambda r: (float(r["created_at"] or 0), r["tx_id"])
        )
        balance = 0
        start = 0
        while start < len(mine):
            at = float(mine[start]["created_at"] or 0)
            end = start
            while end < len(mine) and float(mine[end]["created_at"] or 0) == at:
                end += 1
            pending = mine[start:end]
            while pending:
                row = _next_in_chain(pending, balance) if len(pending) > 1 else pending[0]
                pending.remove(row)
                ordered.append(row)
                if _moves_money(row):
                    after = row["balance_after_micros"]
                    balance = (
                        int(after) if after is not None else balance + int(row["amount_micros"])
                    )
            start = end
    return ordered


def replay(rows) -> tuple[list[dict], list[dict], dict[str, dict[str, int]]]:
    """Turn one database's wallet rows into ledger transactions and notices.

    ``rows`` are dicts with the ``wallet_transactions`` columns, in any order.
    Returns the transactions (each with its ``postings``), the notices, and each
    customer's final balance by account. A charge the replayed balance cannot
    cover is preceded by a write-off of exactly the shortfall (:func:`written_off`).
    Raises :class:`ConversionRefused` on a notice with no amount, an unknown row
    type, or a row whose sign contradicts its type.
    """
    ordered = history_order(rows)
    balances: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(SPEND_ORDER, 0))
    #: (customer, job) -> account -> micros the job's charges still hold there
    open_charges: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: dict.fromkeys(SPEND_ORDER, 0)
    )
    transactions: list[dict] = []
    notices: list[dict] = []
    for row in ordered:
        customer = row["customer_id"]
        tx_type = row["tx_type"]
        amount = int(row["amount_micros"] or 0)
        key = row["idempotency_key"] or ""
        job = row["job_id"] or ""
        if tx_type in NOTICE_KINDS:
            match = NOTICE_AMOUNT.search(row["description"] or "")
            if amount != 0 or match is None:
                raise ConversionRefused(f"payment notice {row['tx_id']} has no recorded amount")
            notices.append(
                {
                    "notice_id": row["tx_id"],
                    "customer_id": customer,
                    "kind": tx_type,
                    "amount_micros": int(match.group(1)) * 1_000_000 + int(match.group(2)) * 10_000,
                    "description": (row["description"] or "")[: match.start()].rstrip(),
                    "idempotency_key": key,
                    "created_at": float(row["created_at"] or 0),
                }
            )
            continue
        if tx_type not in TX_TYPES:
            raise ConversionRefused(f"wallet row {row['tx_id']} has unknown type {tx_type!r}")
        if amount == 0:
            continue
        balance = balances[customer]
        postings: dict[str, int] = {}
        if tx_type in ("deposit", "credit"):
            if amount < 0:
                raise ConversionRefused(f"{tx_type} {row['tx_id']} takes money away")
            account = _kind_of_credit(tx_type, key)
            postings = {account: amount, _FUNDING[account]: -amount}
        elif tx_type == "charge":
            if amount > 0:
                raise ConversionRefused(f"charge {row['tx_id']} adds money")
            short = -amount - sum(balance.values())
            if short > 0:
                # The old wallet let this charge take it below zero. The rules
                # allow no unpaid usage, so the shortfall is written off as free
                # credit just before the charge, recorded as its own
                # transaction, and the charge then spends it.
                balance["customer_unfunded"] += short
                transactions.append(
                    {
                        "tx_id": f"{row['tx_id']}-write-off",
                        "customer_id": customer,
                        "tx_type": "credit",
                        "amount_micros": short,
                        "balance_after_micros": sum(balance.values()),
                        "description": WRITE_OFF_DESCRIPTION,
                        "job_id": "",
                        "idempotency_key": f"{WRITE_OFF_KEY_PREFIX}{row['tx_id']}",
                        "created_at": float(row["created_at"] or 0),
                        "postings": {"customer_unfunded": short, "unfunded_grants": -short},
                    }
                )
            remaining = -amount
            for account in SPEND_ORDER:
                take = min(remaining, balance[account])
                if take:
                    postings[account] = -take
                    open_charges[(customer, job)][account] += take
                    remaining -= take
            postings["usage_revenue"] = -amount
        else:  # refund
            if amount < 0:
                raise ConversionRefused(f"refund {row['tx_id']} takes money away")
            remaining = amount
            held = open_charges[(customer, job)] if job else {}
            for account in reversed(SPEND_ORDER):
                give = min(remaining, held.get(account, 0))
                if give:
                    postings[account] = give
                    held[account] -= give
                    remaining -= give
            if remaining:
                postings["customer_platform"] = postings.get("customer_platform", 0) + remaining
            postings["usage_refunds"] = -amount
        for account in SPEND_ORDER:
            balance[account] += postings.get(account, 0)
        transactions.append(
            {
                "tx_id": row["tx_id"],
                "customer_id": customer,
                "tx_type": tx_type,
                "amount_micros": amount,
                "balance_after_micros": sum(balance.values()),
                "description": row["description"] or "",
                # A refund with no job had none to name; it keeps its own id.
                "job_id": job or (row["tx_id"] if tx_type == "refund" else ""),
                "idempotency_key": key,
                "created_at": float(row["created_at"] or 0),
                "postings": postings,
            }
        )
    return transactions, notices, {c: dict(b) for c, b in balances.items()}


def check_conversion(
    rows, wallet_balances: dict[str, int]
) -> tuple[list[dict], list[dict], dict[str, dict[str, int]]]:
    """Replay ``rows`` and refuse unless every wallet keeps its balance.

    ``wallet_balances`` is each customer's ``wallets.balance_micros``. Each
    wallet must equal its replayed balance less what the replay wrote off for
    it; any other difference is refused. Returns what :func:`replay` returns. Raises :class:`ConversionRefused` on anything
    the migration would refuse, so the dry-run script and the migration refuse
    the same histories.
    """
    transactions, notices, balances = replay(rows)
    without_wallet = sorted({row["customer_id"] for row in rows} - wallet_balances.keys())
    if without_wallet:
        raise ConversionRefused(
            f"{len(without_wallet)} customers have wallet rows but no wallet, "
            f"first {without_wallet[:5]}"
        )
    write_offs = written_off(transactions)
    mismatched = sorted(
        customer
        for customer, micros in wallet_balances.items()
        if micros + write_offs.get(customer, 0) != sum(balances.get(customer, {}).values())
    )
    if mismatched:
        raise ConversionRefused(
            f"{len(mismatched)} wallets differ from their replayed rows, first {mismatched[:5]}"
        )
    return transactions, notices, balances


def _create_schema(conn) -> None:
    for statement in (
        CREATE_TRANSACTIONS,
        CREATE_POSTINGS,
        CREATE_NOTICES,
        *CREATE_INDEXES,
        BALANCED_FUNCTION,
        APPEND_ONLY_FUNCTION,
    ):
        conn.execute(text(statement))
    for statement in DROP_TRIGGERS:
        conn.execute(text(statement))
    for _name, _table, definition in TRIGGERS:
        conn.execute(text(definition))


def _convert(conn) -> None:
    """Replay the wallet rows into the ledger and drop them. All or nothing."""
    if conn.execute(text("SELECT to_regclass('wallet_transactions')")).scalar() is None:
        return  # converted on an earlier run whose version stamp did not commit
    conn.execute(text("LOCK TABLE wallets, wallet_transactions IN ACCESS EXCLUSIVE MODE"))
    rows = [dict(r) for r in conn.execute(text("SELECT * FROM wallet_transactions")).mappings()]
    wallets = {
        r["customer_id"]: int(r["balance_micros"] or 0)
        for r in conn.execute(text("SELECT customer_id, balance_micros FROM wallets")).mappings()
    }
    transactions, notices, balances = check_conversion(rows, wallets)

    for statement in ADD_KIND_COLUMNS:
        conn.execute(text(statement))
    for customer, by_account in balances.items():
        conn.execute(
            text(
                "UPDATE wallets SET paid_credit_micros = :paid, platform_credit_micros = :platform, "
                "unfunded_credit_micros = :unfunded WHERE customer_id = :customer"
            ),
            {
                "paid": by_account["customer_paid"],
                "platform": by_account["customer_platform"],
                "unfunded": by_account["customer_unfunded"],
                "customer": customer,
            },
        )
    conn.execute(text("ALTER TABLE wallets DROP COLUMN balance_micros"))
    conn.execute(
        text(
            "ALTER TABLE wallets ADD COLUMN balance_micros BIGINT NOT NULL GENERATED ALWAYS AS "
            "(paid_credit_micros + platform_credit_micros + unfunded_credit_micros) STORED"
        )
    )

    for tx in transactions:
        conn.execute(
            text(
                "INSERT INTO ledger_transactions (tx_id, customer_id, tx_type, amount_micros, "
                "balance_after_micros, description, job_id, idempotency_key, created_at) "
                "VALUES (:tx_id, :customer_id, :tx_type, :amount_micros, :balance_after_micros, "
                ":description, :job_id, :idempotency_key, :created_at)"
            ),
            {k: v for k, v in tx.items() if k != "postings"},
        )
        for account, micros in tx["postings"].items():
            conn.execute(
                text(
                    "INSERT INTO ledger_postings (tx_id, account, amount_micros) "
                    "VALUES (:tx_id, :account, :micros)"
                ),
                {"tx_id": tx["tx_id"], "account": account, "micros": micros},
            )
    for notice in notices:
        conn.execute(
            text(
                "INSERT INTO payment_notices (notice_id, customer_id, kind, amount_micros, "
                "description, idempotency_key, created_at) VALUES (:notice_id, :customer_id, "
                ":kind, :amount_micros, :description, :idempotency_key, :created_at)"
            ),
            notice,
        )

    conn.execute(
        text(
            "ALTER TABLE billing_history_dispositions "
            "DROP CONSTRAINT IF EXISTS billing_history_dispositions_credit_tx_id_fkey"
        )
    )
    conn.execute(
        text(
            "ALTER TABLE billing_history_dispositions ADD CONSTRAINT "
            "billing_history_dispositions_credit_tx_id_fkey FOREIGN KEY (credit_tx_id) "
            "REFERENCES ledger_transactions (tx_id)"
        )
    )
    conn.execute(text("DROP TABLE wallet_transactions"))
    log.info(
        "migration 202: %d wallet rows became %d ledger transactions and %d payment notices",
        len(rows),
        len(transactions),
        len(notices),
    )


def _create_schema_and_convert(conn) -> None:
    _create_schema(conn)
    _convert(conn)


def upgrade():
    # One unit, so one transaction: if the conversion refuses, the new tables,
    # triggers and wallet columns roll back with it and the database is exactly
    # as it was. As two units the schema committed first, so a refused
    # conversion left empty ledger tables behind for any new code to read.
    apply_in_own_transactions(
        [("ledger schema and wallet row conversion", _create_schema_and_convert)], tables=TABLES
    )


CREATE_WALLET_TRANSACTIONS = """
    CREATE TABLE wallet_transactions (
        tx_id                 TEXT PRIMARY KEY,
        customer_id           TEXT NOT NULL,
        tx_type               TEXT NOT NULL,
        description           TEXT DEFAULT '',
        job_id                TEXT DEFAULT '',
        created_at            DOUBLE PRECISION DEFAULT 0,
        idempotency_key       TEXT DEFAULT '',
        amount_micros         BIGINT,
        balance_after_micros  BIGINT
    )
"""

WALLET_TRANSACTION_INDEXES = (
    "CREATE INDEX idx_wallet_tx_customer_created ON wallet_transactions (customer_id, created_at DESC)",
    "CREATE INDEX idx_wallet_tx_customer_type ON wallet_transactions (customer_id, tx_type, created_at)",
    "CREATE UNIQUE INDEX idx_wallet_tx_idempotency ON wallet_transactions (idempotency_key) "
    "WHERE idempotency_key <> ''",
    "CREATE INDEX idx_wallet_tx_time ON wallet_transactions (created_at)",
)


def _revert(conn) -> None:
    if conn.execute(text("SELECT to_regclass('ledger_transactions')")).scalar() is None:
        return
    conn.execute(text("LOCK TABLE wallets, ledger_transactions IN ACCESS EXCLUSIVE MODE"))
    if conn.execute(text("SELECT to_regclass('wallet_transactions')")).scalar() is None:
        conn.execute(text(CREATE_WALLET_TRANSACTIONS))
        for statement in WALLET_TRANSACTION_INDEXES:
            conn.execute(text(statement))
    conn.execute(
        text(
            "INSERT INTO wallet_transactions (tx_id, customer_id, tx_type, description, job_id, "
            "created_at, idempotency_key, amount_micros, balance_after_micros) "
            "SELECT tx_id, customer_id, tx_type, description, job_id, created_at, "
            "idempotency_key, amount_micros, balance_after_micros FROM ledger_transactions "
            "UNION ALL "
            "SELECT notice_id, customer_id, kind, "
            "description || ' (' || (amount_micros / 1000000.0)::numeric(20, 2)::text "
            "|| '; balance not changed)', '', created_at, idempotency_key, 0, NULL "
            "FROM payment_notices"
        )
    )
    conn.execute(
        text(
            "ALTER TABLE billing_history_dispositions "
            "DROP CONSTRAINT IF EXISTS billing_history_dispositions_credit_tx_id_fkey"
        )
    )
    conn.execute(
        text(
            "ALTER TABLE billing_history_dispositions ADD CONSTRAINT "
            "billing_history_dispositions_credit_tx_id_fkey FOREIGN KEY (credit_tx_id) "
            "REFERENCES wallet_transactions (tx_id)"
        )
    )
    conn.execute(text("ALTER TABLE wallets ADD COLUMN balance_before_ledger BIGINT"))
    conn.execute(text("UPDATE wallets SET balance_before_ledger = balance_micros"))
    conn.execute(text("ALTER TABLE wallets DROP COLUMN balance_micros"))
    conn.execute(text("ALTER TABLE wallets RENAME COLUMN balance_before_ledger TO balance_micros"))
    for statement in DROP_KIND_COLUMNS:
        conn.execute(text(statement))
    for statement in (
        "DROP TABLE IF EXISTS ledger_postings",
        "DROP TABLE IF EXISTS ledger_transactions",
        "DROP TABLE IF EXISTS payment_notices",
        "DROP FUNCTION IF EXISTS ledger_transaction_must_balance()",
        "DROP FUNCTION IF EXISTS ledger_append_only()",
    ):
        conn.execute(text(statement))


def downgrade():
    apply_in_own_transactions([("revert to wallet rows", _revert)], tables=TABLES)
