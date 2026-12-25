"""The wallet ledger: the one place a customer's balance changes.

Every movement of customer money is a ledger transaction (``ledger_transactions``)
with two or more postings (``ledger_postings``) that sum to zero. Nothing else
writes those tables or the wallet's credit columns: the deposit, credit, charge
and refund paths in ``billing.py`` and the other callers go through
:func:`post_deposit`, :func:`post_credit`, :func:`post_charge` and
:func:`post_refund`, which all end in the same private writer, :func:`_post`.

**Credit kinds** (the definitive billing rules, "Credit"): a customer's balance
is held in three accounts.

* ``customer_paid``: credit bought with money through a payment rail.
* ``customer_platform``: credit Xcelsior chose to give (welcome credit, failure
  and SLA credit, price matches). Xcelsior pays for it, so a host earns in full
  on what it buys.
* ``customer_unfunded``: credit with nothing behind it (test-mode top-ups,
  demo and admin grants). A host earns nothing on what it buys.

A charge spends paid credit first, then platform, then unfunded. A refund goes
back to the kinds that job's charges spent, last-spent first, and never more
than the job was charged net of earlier refunds. Credit is never cashed out.

**Sign convention**: a posting is positive when it credits the account. The
customer accounts are what Xcelsior owes the customer, so a deposit posts
there positive and a charge negative; ``amount_micros`` on the transaction is
the net change to the customer's balance. The other side of each transaction:

* paid deposit: ``payments_clearing`` (the money received, tax included) and
  ``tax_payable`` (the GST/HST collected on it);
* unfunded deposit or credit: ``unfunded_grants``;
* platform credit: ``platform_promotions``;
* charge: ``usage_revenue``; refund: ``usage_refunds``.

**Wallet columns**: ``wallets.paid_credit_micros``, ``platform_credit_micros``
and ``unfunded_credit_micros`` hold each kind's balance, written under the
wallet row lock in the same transaction as the postings, and
``wallets.balance_micros`` is generated from their sum. The ledger tables
refuse ``UPDATE``, ``DELETE`` and ``TRUNCATE``; a deferred trigger refuses to
commit a transaction whose postings do not balance. Migration 202 creates all
of it; ``control_plane/wallet_reconcile.py`` checks every wallet's columns
against its postings.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from psycopg import sql
from psycopg.rows import dict_row

CUSTOMER_PAID = "customer_paid"
CUSTOMER_PLATFORM = "customer_platform"
CUSTOMER_UNFUNDED = "customer_unfunded"
#: The customer accounts in the order a charge spends them.
SPEND_ORDER: tuple[str, ...] = (CUSTOMER_PAID, CUSTOMER_PLATFORM, CUSTOMER_UNFUNDED)

PAYMENTS_CLEARING = "payments_clearing"
TAX_PAYABLE = "tax_payable"
PLATFORM_PROMOTIONS = "platform_promotions"
UNFUNDED_GRANTS = "unfunded_grants"
USAGE_REVENUE = "usage_revenue"
USAGE_REFUNDS = "usage_refunds"

#: Every account a posting may name. Must equal the ``ck_ledger_postings_account``
#: check in migration 202; a test holds the two together.
ACCOUNTS: tuple[str, ...] = (
    *SPEND_ORDER,
    PAYMENTS_CLEARING,
    TAX_PAYABLE,
    PLATFORM_PROMOTIONS,
    UNFUNDED_GRANTS,
    USAGE_REVENUE,
    USAGE_REFUNDS,
)

#: The wallet column that caches each customer account's balance.
KIND_COLUMNS: dict[str, str] = {
    CUSTOMER_PAID: "paid_credit_micros",
    CUSTOMER_PLATFORM: "platform_credit_micros",
    CUSTOMER_UNFUNDED: "unfunded_credit_micros",
}

#: Idempotency-key prefixes of the payment rails. A deposit under one of these
#: keys is money received; any other deposit is unfunded. The rails write the
#: keys: Stripe webhooks ``stripe:{payment intent}`` (``stripe:{event}`` before
#: 24 December 2026), PayPal captures ``paypal-{id}``,
#: Bitcoin ``btc-deposit:{id}`` and Lightning ``ln-deposit:{hash}``.
PAID_DEPOSIT_KEY_PREFIXES: tuple[str, ...] = (
    "stripe:",
    "paypal-",
    "btc-deposit:",
    "ln-deposit:",
)

TxType = Literal["deposit", "credit", "charge", "refund"]
GrantKind = Literal["platform", "unfunded"]

#: Where a credit of each kind is posted, and what funds it.
_GRANT_ACCOUNTS: dict[str, tuple[str, str]] = {
    "platform": (CUSTOMER_PLATFORM, PLATFORM_PROMOTIONS),
    "unfunded": (CUSTOMER_UNFUNDED, UNFUNDED_GRANTS),
}

#: The wallet running total each transaction type adds its size to. A credit
#: is not a deposit (nothing was paid in), so it adds to none.
_TOTAL_COLUMNS: dict[str, str | None] = {
    "deposit": "total_deposited_micros",
    "credit": None,
    "charge": "total_spent_micros",
    "refund": "total_refunded_micros",
}


class LedgerError(ValueError):
    """A ledger write the rules refuse. Nothing was written."""


class WalletMissing(LedgerError):
    pass


class InsufficientBalance(LedgerError):
    pass


class IdempotencyConflict(LedgerError):
    pass


class RefundExceedsCharges(LedgerError):
    pass


@dataclass(frozen=True)
class Posted:
    """One ledger transaction, as written now or found under its idempotency key."""

    tx_id: str
    tx_type: str
    amount_micros: int
    balance_micros: int
    created_at: float
    dedup: bool = False
    #: The change to each customer account this transaction made. Empty on a
    #: dedup, which changed nothing.
    by_kind: dict[str, int] = field(default_factory=dict)


def is_paid_deposit_key(idempotency_key: str) -> bool:
    return bool(idempotency_key) and idempotency_key.startswith(PAID_DEPOSIT_KEY_PREFIXES)


def post_deposit(
    conn,
    customer_id: str,
    amount_micros: int,
    *,
    description: str,
    idempotency_key: str = "",
    tax_micros: int = 0,
    now: float | None = None,
) -> Posted:
    """Add a deposit: paid credit under a payment rail's key, unfunded otherwise.

    ``tax_micros`` is the sales tax collected on top of a paid deposit: the
    customer is credited ``amount_micros`` and the payment received was
    ``amount_micros + tax_micros``.
    """
    _require_positive(amount_micros)
    if type(tax_micros) is not int or tax_micros < 0:
        raise LedgerError("tax is a non-negative whole number of micros")
    if is_paid_deposit_key(idempotency_key):
        postings = {CUSTOMER_PAID: amount_micros, PAYMENTS_CLEARING: -(amount_micros + tax_micros)}
        if tax_micros:
            postings[TAX_PAYABLE] = tax_micros
    else:
        if tax_micros:
            raise LedgerError("only a deposit through a payment rail collects tax")
        postings = {CUSTOMER_UNFUNDED: amount_micros, UNFUNDED_GRANTS: -amount_micros}
    return _post(
        conn,
        customer_id,
        "deposit",
        amount_micros,
        lambda _wallet: postings,
        description=description,
        idempotency_key=idempotency_key,
        now=now,
    )


def post_credit(
    conn,
    customer_id: str,
    amount_micros: int,
    *,
    kind: GrantKind,
    description: str,
    idempotency_key: str = "",
    job_id: str = "",
    now: float | None = None,
) -> Posted:
    """Add credit with no payment behind it: platform-funded or unfunded.

    ``job_id`` names the rental a credit is for (a failure credit); a credit is
    never a refund of that job's charges, so it does not change what the job
    may be refunded (:func:`job_spend_by_kind` reads charges and refunds only).
    """
    _require_positive(amount_micros)
    if kind not in _GRANT_ACCOUNTS:
        raise LedgerError(f"unknown credit kind {kind!r}")
    customer_account, funding_account = _GRANT_ACCOUNTS[kind]
    postings = {customer_account: amount_micros, funding_account: -amount_micros}
    return _post(
        conn,
        customer_id,
        "credit",
        amount_micros,
        lambda _wallet: postings,
        description=description,
        job_id=job_id,
        idempotency_key=idempotency_key,
        now=now,
    )


def post_charge(
    conn,
    customer_id: str,
    amount_micros: int,
    *,
    description: str,
    job_id: str = "",
    now: float | None = None,
) -> Posted:
    """Spend credit, paid first, then platform, then unfunded.

    Raises :class:`InsufficientBalance` when the balance cannot cover all of
    it; the caller decides whether to collect what there is instead.
    """
    _require_positive(amount_micros)

    def postings(wallet: dict) -> dict[str, int]:
        remaining = amount_micros
        spent: dict[str, int] = {}
        for account in SPEND_ORDER:
            take = min(remaining, int(wallet[KIND_COLUMNS[account]]))
            if take:
                spent[account] = -take
                remaining -= take
        if remaining:
            raise InsufficientBalance(
                f"a charge of {amount_micros} micros exceeds the balance by {remaining}"
            )
        spent[USAGE_REVENUE] = amount_micros
        return spent

    return _post(
        conn,
        customer_id,
        "charge",
        -amount_micros,
        postings,
        description=description,
        job_id=job_id,
        now=now,
    )


def post_refund(
    conn,
    customer_id: str,
    amount_micros: int,
    *,
    job_id: str,
    description: str,
    idempotency_key: str = "",
    tx_id: str | None = None,
    now: float | None = None,
) -> Posted:
    """Give back part of what a job was charged, to the kinds it was spent from.

    Raises :class:`RefundExceedsCharges` when the job's charges, net of earlier
    refunds, are less than ``amount_micros``.
    """
    _require_positive(amount_micros)
    if not job_id:
        raise LedgerError("a refund names the job whose charges it returns")

    def postings(_wallet: dict) -> dict[str, int]:
        open_by_kind = job_spend_by_kind(conn, customer_id, job_id)
        remaining = amount_micros
        returned: dict[str, int] = {}
        for account in reversed(SPEND_ORDER):
            give = min(remaining, open_by_kind.get(account, 0))
            if give:
                returned[account] = give
                remaining -= give
        if remaining:
            raise RefundExceedsCharges(
                f"job {job_id} has {amount_micros - remaining} micros left to refund, "
                f"not {amount_micros}"
            )
        returned[USAGE_REFUNDS] = -amount_micros
        return returned

    return _post(
        conn,
        customer_id,
        "refund",
        amount_micros,
        postings,
        description=description,
        job_id=job_id,
        idempotency_key=idempotency_key,
        tx_id=tx_id,
        now=now,
    )


def refundable_micros(conn, customer_id: str, job_id: str) -> int:
    """What a job's charges took from this customer, net of refunds so far."""
    if not job_id:
        return 0
    return sum(job_spend_by_kind(conn, customer_id, job_id).values())


def job_spend_by_kind(conn, customer_id: str, job_id: str) -> dict[str, int]:
    """What a job's charges took from each of the customer's credit accounts, net of refunds.

    Keys are among :data:`SPEND_ORDER`; an account the job never drew on, or
    drew on and had fully refunded, is absent.
    """
    with conn.cursor(row_factory=dict_row) as cur:
        rows = cur.execute(
            """SELECT p.account, SUM(p.amount_micros)::bigint AS net
                 FROM ledger_transactions t
                 JOIN ledger_postings p ON p.tx_id = t.tx_id
                WHERE t.customer_id = %s AND t.job_id = %s
                  AND t.tx_type IN ('charge', 'refund')
                  AND p.account = ANY(%s)
                GROUP BY p.account""",
            (customer_id, job_id, list(SPEND_ORDER)),
        ).fetchall()
    return {row["account"]: -int(row["net"]) for row in rows if int(row["net"]) < 0}


def _require_positive(amount_micros: int) -> None:
    if type(amount_micros) is not int or amount_micros <= 0:
        raise LedgerError("an amount is a positive whole number of micros")


def _post(
    conn,
    customer_id: str,
    tx_type: TxType,
    amount_micros: int,
    postings_for: Callable[[dict], dict[str, int]],
    *,
    description: str,
    job_id: str = "",
    idempotency_key: str = "",
    tx_id: str | None = None,
    now: float | None = None,
) -> Posted:
    """Write one ledger transaction and move the wallet's columns with it.

    Runs on the caller's connection and transaction. The wallet row lock
    serialises every write for this customer, so the idempotency check, the
    balance the postings are computed from and the balance written are one
    consistent view.
    """
    now = time.time() if now is None else now
    with conn.cursor(row_factory=dict_row) as cur:
        wallet = cur.execute(
            "SELECT paid_credit_micros, platform_credit_micros, unfunded_credit_micros "
            "FROM wallets WHERE customer_id = %s FOR UPDATE",
            (customer_id,),
        ).fetchone()
        if wallet is None:
            raise WalletMissing(f"no wallet for {customer_id}")
        if idempotency_key:
            existing = cur.execute(
                "SELECT tx_id, customer_id, tx_type, amount_micros, balance_after_micros, "
                "created_at FROM ledger_transactions WHERE idempotency_key = %s",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                if (existing["customer_id"], existing["tx_type"], existing["amount_micros"]) != (
                    customer_id,
                    tx_type,
                    amount_micros,
                ):
                    raise IdempotencyConflict(
                        "this idempotency key was already used for a different ledger transaction"
                    )
                return Posted(
                    tx_id=existing["tx_id"],
                    tx_type=tx_type,
                    amount_micros=amount_micros,
                    balance_micros=int(existing["balance_after_micros"]),
                    created_at=float(existing["created_at"]),
                    dedup=True,
                )

        postings = postings_for(wallet)
        if sum(postings.values()) != 0:
            raise LedgerError(f"unbalanced postings {postings}")
        by_kind = {account: postings[account] for account in SPEND_ORDER if account in postings}
        if sum(by_kind.values()) != amount_micros:
            raise LedgerError(f"postings {postings} do not move the balance by {amount_micros}")
        after = {
            account: int(wallet[KIND_COLUMNS[account]]) + by_kind.get(account, 0)
            for account in SPEND_ORDER
        }
        if min(after.values()) < 0:
            raise InsufficientBalance(f"the postings {postings} overdraw the wallet")
        balance_after = sum(after.values())
        tx_id = tx_id or f"TX-{int(now)}-{os.urandom(8).hex()}"

        cur.execute(
            """INSERT INTO ledger_transactions
               (tx_id, customer_id, tx_type, amount_micros, balance_after_micros,
                description, job_id, idempotency_key, created_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (
                tx_id,
                customer_id,
                tx_type,
                amount_micros,
                balance_after,
                description or "",
                job_id or "",
                idempotency_key or "",
                now,
            ),
        )
        cur.executemany(
            "INSERT INTO ledger_postings (tx_id, account, amount_micros) VALUES (%s, %s, %s)",
            [(tx_id, account, micros) for account, micros in postings.items()],
        )
        total_column = _TOTAL_COLUMNS[tx_type]
        add_to_total = (
            sql.SQL(", {column} = COALESCE({column}, 0) + %s").format(
                column=sql.Identifier(total_column)
            )
            if total_column
            else sql.SQL("")
        )
        cur.execute(
            sql.SQL("""UPDATE wallets
                      SET paid_credit_micros = %s,
                          platform_credit_micros = %s,
                          unfunded_credit_micros = %s,
                          updated_at = %s{add_to_total}
                    WHERE customer_id = %s""").format(add_to_total=add_to_total),
            (
                after[CUSTOMER_PAID],
                after[CUSTOMER_PLATFORM],
                after[CUSTOMER_UNFUNDED],
                now,
                *((abs(amount_micros),) if total_column else ()),
                customer_id,
            ),
        )
    return Posted(
        tx_id=tx_id,
        tx_type=tx_type,
        amount_micros=amount_micros,
        balance_micros=balance_after,
        created_at=now,
        by_kind=by_kind,
    )
