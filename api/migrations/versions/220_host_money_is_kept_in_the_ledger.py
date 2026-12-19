"""Host money is kept in the ledger: what Xcelsior owes each host, what it paid them, what payments cost it.

Phase 6 of the definitive build plan ("Host pay"). Until this revision a host's
balance was a sum over ``payout_splits`` rows whose status changed in place
(``queued``, ``pending``, ``paid``, ``manual_review``) plus
``provider_balance_adjustments``. Nothing recorded where each micro came from
or went, and an ``UPDATE`` could change what a host was owed. The customer's
side has been a double-entry ledger since 202; this revision gives the
platform's side one too.

**`platform_ledger_transactions`**: one row per movement of money that is not a
customer's credit. ``tx_type`` is

* ``host_earning``: a run's earning reaches the host, withdrawable or held for
  review (amount positive);
* ``host_release`` and ``host_forfeit``: an admin pays a held earning out to the
  balance (amount zero) or takes it back (amount negative);
* ``host_deduction``: a dispute or refund that arrived after the money left
  (amount negative; the balance may go below zero, and the next withdrawal
  settles it);
* ``withdrawal``, ``withdrawal_return`` and ``withdrawal_paid``: a withdrawal
  takes the balance (amount zero), a cancelled one gives it back (zero), and a
  paid one leaves for the rail (negative);
* ``withdrawal_reversed``: the platform took a paid withdrawal back; what it
  paid for is owed again, its earnings held for an admin (positive);
* ``card_fee``: what a payment processor kept of a top-up (amount zero; it
  names no host).

``amount_micros`` is the change to what Xcelsior owes the host: the sum of the
transaction's postings to the host accounts.

**`platform_ledger_postings`**: the lines, summing to zero. Host accounts:
``host_available`` (withdrawable; below zero only after a deduction),
``host_held`` (waiting for review) and ``host_withdrawing`` (in a withdrawal
not yet paid). Platform accounts: ``usage_revenue`` and ``platform_promotions``
(an earning is paid out of the renter's charge, and the platform pays any part
above it), ``host_recoveries`` (what deductions take back), ``payout_clearing``
(paid to a rail), ``card_fees`` and ``payments_clearing`` (the account a
top-up's money arrived in, in the customer ledger). A deferred constraint
trigger refuses a transaction whose lines do not sum to zero, whose host lines
do not equal its amount, or that posts to a host account without naming one.
Both tables refuse ``UPDATE``, ``DELETE`` and ``TRUNCATE``, with the function
202 created.

**`provider_balances`**: each host's three balances, written only with the
postings that move them (``billing/platform_ledger.py``). Held and withdrawing
are never negative.

``payout_splits`` stays as the record of each run's split (what the renter was
charged, what the host earned, what the platform paid on top) and the lines a
withdrawal's statement lists. It no longer says what anyone is owed.

**Conversion**, in the same transaction that creates the schema, holding the
three host money tables against writes. Every row is replayed into the ledger:
each earning a withdrawal took or that is withdrawable or held, each
deduction, then each withdrawal that was not cancelled, and its payment if it
was paid. A row was forfeited (``superseded``) or never revenue, and it posts
nothing. The conversion refuses, and changes nothing, if any host's replayed
balances differ from what the rows say (withdrawable rows and open deductions;
held rows; open withdrawals), or if any per-job settlement on the Stripe or
PayPal rail, or any Wise row outside a withdrawal, is still unpaid: those rails
are deleted with this phase and nothing would pay them.

The per-job settlement path is deleted with this revision, and its daily
background task (``provider_settlement_daily``) is switched off. The deploy
migrates while the release before this one still runs, and that release's
accrual and automatic withdrawals would write rows the ledger never sees, so
their tasks are paused here too; the new release's worker switches them back on
when it starts and registers them.

The runtime floor moves to 220.

Revision ID: 220
Revises: 219
"""

from __future__ import annotations

import logging
import re

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "220"
down_revision = "219"
branch_labels = None
depends_on = None

log = logging.getLogger("alembic.runtime.migration")

TABLES = (
    "payout_splits",
    "provider_withdrawals",
    "provider_balance_adjustments",
    "provider_accounts",
    "scheduled_tasks",
)

#: The background task that paid queued per-job Stripe settlements. Its code is
#: deleted with this revision; its schedule row is switched off so nothing lists
#: it as due. A release before this one switches it back on when it starts.
RETIRED_TASK = "provider_settlement_daily"

#: The host money tasks the running release would go on doing between this
#: revision and the new release's start: an accrual or withdrawal it made would
#: be in the rows and not the ledger. ``register_task`` switches each back on
#: when the new worker starts.
PAUSED_TASKS = ("provider_payout_cycle", "provider_auto_withdraw")

TX_TYPES = (
    "host_earning",
    "host_release",
    "host_forfeit",
    "host_deduction",
    "withdrawal",
    "withdrawal_return",
    "withdrawal_paid",
    "withdrawal_reversed",
    "card_fee",
)
HOST_ACCOUNTS = ("host_available", "host_held", "host_withdrawing")
ACCOUNTS = (
    *HOST_ACCOUNTS,
    "usage_revenue",
    "platform_promotions",
    "host_recoveries",
    "payout_clearing",
    "card_fees",
    "payments_clearing",
)

CREATE_BALANCES = """
    CREATE TABLE IF NOT EXISTS provider_balances (
        provider_id         TEXT PRIMARY KEY,
        available_micros    BIGINT NOT NULL DEFAULT 0,
        held_micros         BIGINT NOT NULL DEFAULT 0,
        withdrawing_micros  BIGINT NOT NULL DEFAULT 0,
        updated_at          DOUBLE PRECISION NOT NULL,
        CONSTRAINT ck_provider_balances_provider CHECK (provider_id <> ''),
        CONSTRAINT ck_provider_balances_held CHECK (held_micros >= 0),
        CONSTRAINT ck_provider_balances_withdrawing CHECK (withdrawing_micros >= 0)
    )
"""

CREATE_TRANSACTIONS = """
    CREATE TABLE IF NOT EXISTS platform_ledger_transactions (
        tx_id            TEXT PRIMARY KEY,
        tx_type          TEXT NOT NULL,
        provider_id      TEXT,
        amount_micros    BIGINT NOT NULL,
        job_id           TEXT NOT NULL DEFAULT '',
        attempt_id       UUID,
        payout_split_id  BIGINT,
        withdrawal_id    BIGINT,
        description      TEXT NOT NULL DEFAULT '',
        idempotency_key  TEXT NOT NULL,
        created_at       DOUBLE PRECISION NOT NULL,
        CONSTRAINT ck_platform_ledger_transactions_type CHECK (tx_type IN (
            'host_earning', 'host_release', 'host_forfeit', 'host_deduction', 'withdrawal',
            'withdrawal_return', 'withdrawal_paid', 'withdrawal_reversed', 'card_fee'
        )),
        CONSTRAINT ck_platform_ledger_transactions_sign CHECK (
            (tx_type IN ('host_earning', 'withdrawal_reversed') AND amount_micros > 0)
            OR (tx_type IN ('host_forfeit', 'host_deduction', 'withdrawal_paid')
                AND amount_micros < 0)
            OR (tx_type IN ('host_release', 'withdrawal', 'withdrawal_return', 'card_fee')
                AND amount_micros = 0)
        ),
        CONSTRAINT ck_platform_ledger_transactions_provider
            CHECK ((tx_type = 'card_fee') = (provider_id IS NULL) AND provider_id <> ''),
        CONSTRAINT ck_platform_ledger_transactions_split CHECK (
            tx_type NOT IN ('host_earning', 'host_release', 'host_forfeit')
            OR payout_split_id IS NOT NULL
        ),
        CONSTRAINT ck_platform_ledger_transactions_withdrawal CHECK (
            tx_type NOT IN ('withdrawal', 'withdrawal_return', 'withdrawal_paid',
                            'withdrawal_reversed')
            OR withdrawal_id IS NOT NULL
        ),
        CONSTRAINT ck_platform_ledger_transactions_key CHECK (idempotency_key <> ''),
        CONSTRAINT uq_platform_ledger_transactions_key UNIQUE (idempotency_key)
    )
"""

CREATE_POSTINGS = """
    CREATE TABLE IF NOT EXISTS platform_ledger_postings (
        tx_id          TEXT NOT NULL REFERENCES platform_ledger_transactions (tx_id),
        account        TEXT NOT NULL,
        amount_micros  BIGINT NOT NULL,
        PRIMARY KEY (tx_id, account),
        CONSTRAINT ck_platform_ledger_postings_account CHECK (account IN (
            'host_available', 'host_held', 'host_withdrawing', 'usage_revenue',
            'platform_promotions', 'host_recoveries', 'payout_clearing', 'card_fees',
            'payments_clearing'
        )),
        CONSTRAINT ck_platform_ledger_postings_nonzero CHECK (amount_micros <> 0)
    )
"""

CREATE_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_platform_ledger_tx_provider "
    "ON platform_ledger_transactions (provider_id, created_at DESC, tx_id DESC) "
    "WHERE provider_id IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_platform_ledger_tx_split "
    "ON platform_ledger_transactions (payout_split_id) WHERE payout_split_id IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_platform_ledger_tx_withdrawal "
    "ON platform_ledger_transactions (withdrawal_id) WHERE withdrawal_id IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_platform_ledger_tx_type_time "
    "ON platform_ledger_transactions (tx_type, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_platform_ledger_postings_account "
    "ON platform_ledger_postings (account)",
)

BALANCED_FUNCTION = """
    CREATE OR REPLACE FUNCTION platform_ledger_transaction_must_balance() RETURNS trigger
    LANGUAGE plpgsql
    SET search_path = pg_catalog, public
    AS $$
    DECLARE
        v_tx_id TEXT := NEW.tx_id;
        v_lines INTEGER;
        v_sum NUMERIC;
        v_host NUMERIC;
        v_host_lines INTEGER;
        v_amount BIGINT;
        v_provider TEXT;
    BEGIN
        SELECT COUNT(*), COALESCE(SUM(amount_micros), 0),
               COALESCE(SUM(amount_micros) FILTER (WHERE account IN (
                   'host_available', 'host_held', 'host_withdrawing'
               )), 0),
               COUNT(*) FILTER (WHERE account IN (
                   'host_available', 'host_held', 'host_withdrawing'
               ))
          INTO v_lines, v_sum, v_host, v_host_lines
          FROM platform_ledger_postings WHERE tx_id = v_tx_id;
        SELECT amount_micros, provider_id INTO v_amount, v_provider
          FROM platform_ledger_transactions WHERE tx_id = v_tx_id;
        IF v_amount IS NULL OR v_lines < 2 OR v_sum <> 0 OR v_host <> v_amount
           OR (v_provider IS NULL AND v_host_lines > 0)
           OR (v_provider IS NOT NULL AND v_host_lines = 0) THEN
            RAISE EXCEPTION 'platform ledger transaction % does not balance: % postings summing '
                            'to %, % to the host against an amount of %',
                            v_tx_id, v_lines, v_sum, v_host, v_amount
                USING ERRCODE = 'check_violation';
        END IF;
        RETURN NULL;
    END
    $$
"""

TRIGGERS = (
    "CREATE CONSTRAINT TRIGGER platform_ledger_transactions_balanced AFTER INSERT "
    "ON platform_ledger_transactions DEFERRABLE INITIALLY DEFERRED FOR EACH ROW "
    "EXECUTE FUNCTION platform_ledger_transaction_must_balance()",
    "CREATE CONSTRAINT TRIGGER platform_ledger_postings_balanced AFTER INSERT "
    "ON platform_ledger_postings DEFERRABLE INITIALLY DEFERRED FOR EACH ROW "
    "EXECUTE FUNCTION platform_ledger_transaction_must_balance()",
    "CREATE TRIGGER platform_ledger_transactions_append_only BEFORE UPDATE OR DELETE "
    "ON platform_ledger_transactions FOR EACH ROW EXECUTE FUNCTION ledger_append_only()",
    "CREATE TRIGGER platform_ledger_transactions_no_truncate BEFORE TRUNCATE "
    "ON platform_ledger_transactions FOR EACH STATEMENT EXECUTE FUNCTION ledger_append_only()",
    "CREATE TRIGGER platform_ledger_postings_append_only BEFORE UPDATE OR DELETE "
    "ON platform_ledger_postings FOR EACH ROW EXECUTE FUNCTION ledger_append_only()",
    "CREATE TRIGGER platform_ledger_postings_no_truncate BEFORE TRUNCATE "
    "ON platform_ledger_postings FOR EACH STATEMENT EXECUTE FUNCTION ledger_append_only()",
)


def _quoted(values) -> str:
    return ", ".join(f"'{value}'" for value in values)


def _check_statements() -> None:
    """Each list a statement spells out is exactly the tuple it stands for."""
    lists = (
        (CREATE_TRANSACTIONS, r"CHECK \(tx_type IN \(([^)]*)\)", TX_TYPES),
        (CREATE_POSTINGS, r"CHECK \(account IN \(([^)]*)\)", ACCOUNTS),
        (BALANCED_FUNCTION, r"account IN \(([^)]*)\)", HOST_ACCOUNTS),
    )
    for statement, pattern, names in lists:
        listed = re.search(pattern, " ".join(statement.split()))
        if listed is None or listed.group(1).strip() != _quoted(names):
            raise RuntimeError("migration 220 lists other values than " + repr(names))


_check_statements()


# ── Conversion ───────────────────────────────────────────────────────

#: Per-job settlements the deleted rails would have paid, and Wise rows that no
#: withdrawal took: nothing pays them after this revision.
UNPAID_ELSEWHERE = """
    SELECT COUNT(*) FROM payout_splits
     WHERE settlement_status NOT IN ('superseded', 'paid')
       AND (payment_rail NOT IN ('balance', 'wise')
            OR (payment_rail = 'wise' AND withdrawal_id IS NULL))
"""

#: Earnings a host has: withdrawable or held now, or taken by a withdrawal.
EARNINGS = """
    SELECT id, provider_id, job_id, attempt_id, provider_share_micros,
           platform_subsidy_micros, settlement_status, withdrawal_id,
           EXTRACT(EPOCH FROM COALESCE(created_at, clock_timestamp()))::float8 AS at
      FROM payout_splits
     WHERE payment_rail IN ('balance', 'wise')
       AND settlement_status <> 'superseded'
       AND provider_share_micros > 0
       AND (withdrawal_id IS NOT NULL OR settlement_status IN ('queued', 'manual_review'))
     ORDER BY id
"""

DEDUCTIONS = """
    SELECT id, provider_id, amount_micros, reason, COALESCE(job_id, '') AS job_id,
           EXTRACT(EPOCH FROM created_at)::float8 AS at
      FROM provider_balance_adjustments
     WHERE amount_micros <> 0
     ORDER BY id
"""

WITHDRAWALS = """
    SELECT id, provider_id, amount_micros, status,
           EXTRACT(EPOCH FROM created_at)::float8 AS at,
           EXTRACT(EPOCH FROM COALESCE(paid_at, updated_at))::float8 AS paid_at
      FROM provider_withdrawals
     WHERE status <> 'cancelled'
     ORDER BY id
"""

#: What the rows say each host is owed, the three ways the ledger keeps it.
ROW_BALANCES = """
    WITH providers AS (
        SELECT provider_id FROM payout_splits
        UNION SELECT provider_id FROM provider_balance_adjustments
        UNION SELECT provider_id FROM provider_withdrawals
    )
    SELECT p.provider_id,
           COALESCE((SELECT SUM(provider_share_micros) FROM payout_splits s
                      WHERE s.provider_id = p.provider_id AND s.payment_rail = 'balance'
                        AND s.settlement_status = 'queued' AND s.withdrawal_id IS NULL), 0)
         + COALESCE((SELECT SUM(amount_micros) FROM provider_balance_adjustments d
                      WHERE d.provider_id = p.provider_id AND d.withdrawal_id IS NULL), 0)
             AS available,
           COALESCE((SELECT SUM(provider_share_micros) FROM payout_splits s
                      WHERE s.provider_id = p.provider_id AND s.payment_rail = 'balance'
                        AND s.settlement_status = 'manual_review'), 0) AS held,
           COALESCE((SELECT SUM(amount_micros) FROM provider_withdrawals w
                      WHERE w.provider_id = p.provider_id
                        AND w.status IN ('held', 'review', 'processing')), 0) AS withdrawing
      FROM providers p
     WHERE p.provider_id IS NOT NULL
"""

INSERT_TX = """
    INSERT INTO platform_ledger_transactions
        (tx_id, tx_type, provider_id, amount_micros, job_id, attempt_id, payout_split_id,
         withdrawal_id, description, idempotency_key, created_at)
    VALUES (:tx_id, :tx_type, :provider_id, :amount, :job_id, :attempt_id, :split_id,
            :withdrawal_id, :description, :key, :at)
"""

INSERT_POSTING = """
    INSERT INTO platform_ledger_postings (tx_id, account, amount_micros)
    VALUES (:tx_id, :account, :amount)
"""

INSERT_BALANCE = """
    INSERT INTO provider_balances
        (provider_id, available_micros, held_micros, withdrawing_micros, updated_at)
    VALUES (:provider_id, :available, :held, :withdrawing, EXTRACT(EPOCH FROM clock_timestamp()))
"""


def _earning_postings(account: str, share: int, subsidy: int) -> dict[str, int]:
    """An earning of ``share`` to ``account``, the platform paying ``subsidy`` of it."""
    subsidy = max(0, min(int(subsidy), int(share)))
    postings = {account: share, "usage_revenue": -(share - subsidy)}
    if subsidy:
        postings["platform_promotions"] = -subsidy
    return {name: micros for name, micros in postings.items() if micros}


def _convert(conn) -> None:
    unpaid = int(conn.execute(text(UNPAID_ELSEWHERE)).scalar() or 0)
    if unpaid:
        raise RuntimeError(
            f"migration 220 refused: {unpaid} payout_splits rows wait on a per-job Stripe or "
            "PayPal settlement, or on Wise outside a withdrawal. This revision deletes those "
            "paths; settle or supersede the rows first. Nothing was changed."
        )

    transactions: list[dict] = []
    balances: dict[str, dict[str, int]] = {}

    def post(tx: dict, postings: dict[str, int]) -> None:
        tx["postings"] = postings
        transactions.append(tx)
        held = balances.setdefault(
            tx["provider_id"], {"host_available": 0, "host_held": 0, "host_withdrawing": 0}
        )
        for account in HOST_ACCOUNTS:
            held[account] += postings.get(account, 0)

    for row in conn.execute(text(EARNINGS)).mappings():
        # Held means waiting for review before it reached the balance. A row
        # in a withdrawal reached the balance first, whatever Wise did later.
        held = row["settlement_status"] == "manual_review" and row["withdrawal_id"] is None
        account = "host_held" if held else "host_available"
        share = int(row["provider_share_micros"])
        post(
            {
                "tx_id": f"PL-220-earning-{row['id']}",
                "tx_type": "host_earning",
                "provider_id": row["provider_id"],
                "amount": share,
                "job_id": row["job_id"] or "",
                "attempt_id": row["attempt_id"],
                "split_id": int(row["id"]),
                "withdrawal_id": None,
                "description": "Earning carried into the ledger (220)",
                "key": f"host-earning:split:{row['id']}",
                "at": float(row["at"]),
            },
            _earning_postings(account, share, int(row["platform_subsidy_micros"] or 0)),
        )

    for row in conn.execute(text(DEDUCTIONS)).mappings():
        owed = int(row["amount_micros"])  # negative: what the host owes
        post(
            {
                "tx_id": f"PL-220-deduction-{row['id']}",
                "tx_type": "host_deduction",
                "provider_id": row["provider_id"],
                "amount": owed,
                "job_id": row["job_id"],
                "attempt_id": None,
                "split_id": None,
                "withdrawal_id": None,
                "description": f"Deduction ({row['reason']}) carried into the ledger (220)",
                "key": f"host-deduction:adjustment:{row['id']}",
                "at": float(row["at"]),
            },
            {"host_available": owed, "host_recoveries": -owed},
        )

    for row in conn.execute(text(WITHDRAWALS)).mappings():
        amount = int(row["amount_micros"])
        base = {
            "provider_id": row["provider_id"],
            "job_id": "",
            "attempt_id": None,
            "split_id": None,
            "withdrawal_id": int(row["id"]),
        }
        post(
            {
                **base,
                "tx_id": f"PL-220-withdrawal-{row['id']}",
                "tx_type": "withdrawal",
                "amount": 0,
                "description": "Withdrawal carried into the ledger (220)",
                "key": f"withdrawal:{row['id']}",
                "at": float(row["at"]),
            },
            {"host_available": -amount, "host_withdrawing": amount},
        )
        if row["status"] == "paid":
            post(
                {
                    **base,
                    "tx_id": f"PL-220-withdrawal-paid-{row['id']}",
                    "tx_type": "withdrawal_paid",
                    "amount": -amount,
                    "description": "Paid withdrawal carried into the ledger (220)",
                    "key": f"withdrawal-paid:{row['id']}",
                    "at": float(row["paid_at"]),
                },
                {"host_withdrawing": -amount, "payout_clearing": amount},
            )

    expected = {
        str(row["provider_id"]): row
        for row in conn.execute(text(ROW_BALANCES)).mappings()
        if row["provider_id"]
    }
    for provider_id in set(expected) | set(balances):
        got = balances.get(
            provider_id, {"host_available": 0, "host_held": 0, "host_withdrawing": 0}
        )
        want = expected.get(provider_id) or {"available": 0, "held": 0, "withdrawing": 0}
        if (got["host_available"], got["host_held"], got["host_withdrawing"]) != (
            int(want["available"]),
            int(want["held"]),
            int(want["withdrawing"]),
        ):
            raise RuntimeError(
                f"migration 220 refused: provider {provider_id}'s rows say available "
                f"{int(want['available'])}, held {int(want['held'])}, withdrawing "
                f"{int(want['withdrawing'])} micros, but replaying them gives "
                f"{got['host_available']}, {got['host_held']}, {got['host_withdrawing']}. "
                "Nothing was changed."
            )

    for tx in transactions:
        postings = {account: micros for account, micros in tx.pop("postings").items() if micros}
        if len(postings) < 2:
            continue  # a zero amount moves nothing
        conn.execute(text(INSERT_TX), tx)
        for account, micros in postings.items():
            conn.execute(
                text(INSERT_POSTING), {"tx_id": tx["tx_id"], "account": account, "amount": micros}
            )
    for provider_id, held in sorted(balances.items()):
        conn.execute(
            text(INSERT_BALANCE),
            {
                "provider_id": provider_id,
                "available": held["host_available"],
                "held": held["host_held"],
                "withdrawing": held["host_withdrawing"],
            },
        )
    log.info(
        "migration 220: %d host money movements carried into the ledger for %d hosts",
        len(transactions),
        len(balances),
    )


def _create_schema_and_convert(conn) -> None:
    # The host money tables hold still while they are replayed: an accrual or
    # withdrawal committing mid-replay would be in the rows and not the ledger.
    conn.execute(
        text(
            "LOCK TABLE payout_splits, provider_withdrawals, provider_balance_adjustments "
            "IN SHARE ROW EXCLUSIVE MODE"
        )
    )
    for statement in (CREATE_BALANCES, CREATE_TRANSACTIONS, CREATE_POSTINGS, *CREATE_INDEXES):
        conn.execute(text(statement))
    conn.execute(text(BALANCED_FUNCTION))
    for name, table in (
        ("platform_ledger_transactions_balanced", "platform_ledger_transactions"),
        ("platform_ledger_postings_balanced", "platform_ledger_postings"),
        ("platform_ledger_transactions_append_only", "platform_ledger_transactions"),
        ("platform_ledger_transactions_no_truncate", "platform_ledger_transactions"),
        ("platform_ledger_postings_append_only", "platform_ledger_postings"),
        ("platform_ledger_postings_no_truncate", "platform_ledger_postings"),
    ):
        conn.execute(text(f'DROP TRIGGER IF EXISTS "{name}" ON "{table}"'))
    for statement in TRIGGERS:
        conn.execute(text(statement))
    _convert(conn)
    conn.execute(
        text("UPDATE scheduled_tasks SET enabled = FALSE WHERE task_name = ANY(:tasks)"),
        {"tasks": [RETIRED_TASK, *PAUSED_TASKS]},
    )


def upgrade() -> None:
    # One unit, so one transaction: a refused conversion leaves no ledger behind.
    apply_in_own_transactions(
        [("host money in the ledger", _create_schema_and_convert)], tables=TABLES
    )


def _drop(conn) -> None:
    # The rows still carry every amount, so dropping the ledger loses no money:
    # the code before this revision reads its balances from them.
    for statement in (
        "DROP TABLE IF EXISTS platform_ledger_postings",
        "DROP TABLE IF EXISTS platform_ledger_transactions",
        "DROP TABLE IF EXISTS provider_balances",
        "DROP FUNCTION IF EXISTS platform_ledger_transaction_must_balance()",
    ):
        conn.execute(text(statement))


def downgrade() -> None:
    apply_in_own_transactions([("host money in the ledger", _drop)], tables=TABLES)
