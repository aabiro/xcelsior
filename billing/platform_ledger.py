"""The platform ledger: what Xcelsior owes each host, what it paid them, what payments cost it.

The customer's money has been a double-entry ledger since migration 202
(``billing/double_entry.py``). Migration 220 gives the platform's side one: every
movement of a host's money and every payment processor fee is a transaction in
``platform_ledger_transactions`` with two or more lines in
``platform_ledger_postings`` that sum to zero. This module is the only writer of
those tables and of ``provider_balances``, the cache of each host's three
balances, which it changes in the same transaction as the lines that move them.

**Sign convention** (the customer ledger's): a line is positive when it credits
the account. The host accounts are what Xcelsior owes the host, so an earning
posts there positive and a payment negative; a transaction's ``amount_micros``
is the net change to what the host is owed.

* ``host_available``: withdrawable. Below zero only after a deduction (a dispute
  or refund that arrived after the money left); the next withdrawal nets it.
* ``host_held``: an earning waiting for an admin's review. Never below zero.
* ``host_withdrawing``: in a withdrawal that has not been paid. Never below zero.

The other side of each transaction:

* earning: ``usage_revenue`` (the host's share of the renter's charge) and
  ``platform_promotions`` (any part of the earning above that charge, which
  Xcelsior pays);
* deduction: ``host_recoveries``;
* paid withdrawal: ``payout_clearing`` (the money leaving for Stripe or Wise);
  a reversed one brings it back, the earnings it paid held for an admin and any
  deduction it netted owed again;
* card fee: ``card_fees`` against ``payments_clearing``, the account the
  top-up's money arrived in.

``payout_splits`` still records each run's split and the lines a withdrawal's
statement lists; it no longer says what anyone is owed. Every key below names
the row it posts for, so a retried call posts once.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from psycopg.rows import dict_row

HOST_AVAILABLE = "host_available"
HOST_HELD = "host_held"
HOST_WITHDRAWING = "host_withdrawing"
HOST_ACCOUNTS: tuple[str, ...] = (HOST_AVAILABLE, HOST_HELD, HOST_WITHDRAWING)
#: Each host account's column in ``provider_balances``.
BALANCE_COLUMNS = {
    HOST_AVAILABLE: "available_micros",
    HOST_HELD: "held_micros",
    HOST_WITHDRAWING: "withdrawing_micros",
}

USAGE_REVENUE = "usage_revenue"
PLATFORM_PROMOTIONS = "platform_promotions"
HOST_RECOVERIES = "host_recoveries"
PAYOUT_CLEARING = "payout_clearing"
CARD_FEES = "card_fees"
PAYMENTS_CLEARING = "payments_clearing"
ACCOUNTS: tuple[str, ...] = (
    *HOST_ACCOUNTS,
    USAGE_REVENUE,
    PLATFORM_PROMOTIONS,
    HOST_RECOVERIES,
    PAYOUT_CLEARING,
    CARD_FEES,
    PAYMENTS_CLEARING,
)

#: Each transaction type and the sign its amount takes (+1, -1, or 0 for none).
TX_SIGNS = {
    "host_earning": 1,
    "host_release": 0,
    "host_forfeit": -1,
    "host_deduction": -1,
    "withdrawal": 0,
    "withdrawal_return": 0,
    "withdrawal_paid": -1,
    "withdrawal_reversed": 1,
    "card_fee": 0,
}
TX_TYPES: tuple[str, ...] = tuple(TX_SIGNS)


class PlatformLedgerError(RuntimeError):
    """A posting this module refuses before the database would."""


class IdempotencyConflict(PlatformLedgerError):
    """The key was already used for a different movement."""


@dataclass(frozen=True)
class Posted:
    tx_id: str
    amount_micros: int
    dedup: bool


def lock_balances(conn, provider_id: str) -> dict[str, int]:
    """Lock the host's balance row (creating it) and return its three balances.

    Every posting for the host takes this lock first, so a caller that holds
    it reads balances no other transaction can move until it commits.
    """

    with conn.cursor(row_factory=dict_row) as cur:
        row = _balances_row(cur, provider_id)
    return {column: int(row[column]) for column in BALANCE_COLUMNS.values()}


def _balances_row(cur, provider_id: str) -> dict:
    cur.execute(
        """
        INSERT INTO provider_balances (provider_id, updated_at)
        VALUES (%s, EXTRACT(EPOCH FROM clock_timestamp()))
        ON CONFLICT (provider_id) DO NOTHING
        """,
        (provider_id,),
    )
    return cur.execute(
        "SELECT * FROM provider_balances WHERE provider_id = %s FOR UPDATE", (provider_id,)
    ).fetchone()


def post(
    conn,
    *,
    tx_type: str,
    provider_id: str | None,
    postings: dict[str, int],
    idempotency_key: str,
    description: str = "",
    job_id: str = "",
    attempt_id: str | None = None,
    payout_split_id: int | None = None,
    withdrawal_id: int | None = None,
    now: float | None = None,
) -> Posted:
    """Write one platform ledger transaction and move the host's balances with it.

    Runs on the caller's connection and transaction, so the movement commits
    with the row change that caused it or not at all. The host's balance row
    is locked first: every write for one host is serialised, and the
    idempotency check and the balances written are one consistent view.
    """

    if tx_type not in TX_SIGNS:
        raise PlatformLedgerError(f"unknown platform ledger transaction type {tx_type!r}")
    if not idempotency_key:
        raise PlatformLedgerError("a platform ledger transaction needs an idempotency key")
    lines = {account: int(micros) for account, micros in postings.items() if int(micros)}
    unknown = set(lines) - set(ACCOUNTS)
    if unknown:
        raise PlatformLedgerError(f"unknown platform ledger accounts {sorted(unknown)}")
    if len(lines) < 2 or sum(lines.values()) != 0:
        raise PlatformLedgerError(f"unbalanced platform ledger postings {lines}")
    host = {account: micros for account, micros in lines.items() if account in HOST_ACCOUNTS}
    if (provider_id is None) != (tx_type == "card_fee") or (provider_id is None) == bool(host):
        raise PlatformLedgerError(
            f"a {tx_type} posts to a host's accounts when, and only when, it names the host"
        )
    amount = sum(host.values())
    sign = TX_SIGNS[tx_type]
    if (sign > 0 and amount <= 0) or (sign < 0 and amount >= 0) or (sign == 0 and amount):
        raise PlatformLedgerError(f"a {tx_type} cannot change what the host is owed by {amount}")

    now = time.time() if now is None else float(now)
    with conn.cursor(row_factory=dict_row) as cur:
        balances = _balances_row(cur, provider_id) if provider_id is not None else None
        existing = cur.execute(
            """
            SELECT tx_id, tx_type, provider_id, amount_micros
              FROM platform_ledger_transactions WHERE idempotency_key = %s
            """,
            (idempotency_key,),
        ).fetchone()
        if existing is not None:
            if (existing["tx_type"], existing["provider_id"], int(existing["amount_micros"])) != (
                tx_type,
                provider_id,
                amount,
            ):
                raise IdempotencyConflict(
                    f"the key {idempotency_key!r} was already used for a different movement"
                )
            return Posted(tx_id=str(existing["tx_id"]), amount_micros=amount, dedup=True)

        tx_id = f"PL-{int(now)}-{os.urandom(8).hex()}"
        cur.execute(
            """
            INSERT INTO platform_ledger_transactions
                (tx_id, tx_type, provider_id, amount_micros, job_id, attempt_id,
                 payout_split_id, withdrawal_id, description, idempotency_key, created_at)
            VALUES (%s, %s, %s, %s, %s, %s::uuid, %s, %s, %s, %s, %s)
            """,
            (
                tx_id,
                tx_type,
                provider_id,
                amount,
                job_id or "",
                attempt_id,
                payout_split_id,
                withdrawal_id,
                description[:500],
                idempotency_key,
                now,
            ),
        )
        cur.executemany(
            "INSERT INTO platform_ledger_postings (tx_id, account, amount_micros) "
            "VALUES (%s, %s, %s)",
            [(tx_id, account, micros) for account, micros in lines.items()],
        )
        if balances is not None:
            after = {
                account: int(balances[BALANCE_COLUMNS[account]]) + host.get(account, 0)
                for account in HOST_ACCOUNTS
            }
            if after[HOST_HELD] < 0 or after[HOST_WITHDRAWING] < 0:
                raise PlatformLedgerError(
                    f"the postings {lines} take more than the host has held or withdrawing"
                )
            cur.execute(
                """
                UPDATE provider_balances
                   SET available_micros = %s, held_micros = %s, withdrawing_micros = %s,
                       updated_at = %s
                 WHERE provider_id = %s
                """,
                (
                    after[HOST_AVAILABLE],
                    after[HOST_HELD],
                    after[HOST_WITHDRAWING],
                    now,
                    provider_id,
                ),
            )
    return Posted(tx_id=tx_id, amount_micros=amount, dedup=False)


# ── Host money ───────────────────────────────────────────────────────


def earning_postings(share_micros: int, subsidy_micros: int, *, held: bool) -> dict[str, int]:
    """An earning of ``share_micros``, of which Xcelsior pays ``subsidy_micros``."""

    share = int(share_micros)
    subsidy = max(0, min(int(subsidy_micros), share))
    return {
        HOST_HELD if held else HOST_AVAILABLE: share,
        USAGE_REVENUE: -(share - subsidy),
        PLATFORM_PROMOTIONS: -subsidy,
    }


def post_earning(conn, split: dict, *, held: bool) -> Posted | None:
    """A run's split reaches the host: withdrawable, or held for review."""

    share = int(split["provider_share_micros"])
    if share <= 0:
        return None  # a run that earned under a cent moves nothing
    return post(
        conn,
        tx_type="host_earning",
        provider_id=str(split["provider_id"]),
        postings=earning_postings(share, int(split.get("platform_subsidy_micros") or 0), held=held),
        idempotency_key=f"host-earning:split:{int(split['id'])}",
        description=("Earning held for review" if held else "Earning"),
        job_id=str(split.get("job_id") or ""),
        attempt_id=(str(split["attempt_id"]) if split.get("attempt_id") else None),
        payout_split_id=int(split["id"]),
    )


def post_release(conn, split: dict, *, actor: str) -> Posted | None:
    """An admin pays a held earning into the host's balance."""

    share = int(split["provider_share_micros"])
    if share <= 0:
        return None
    return post(
        conn,
        tx_type="host_release",
        provider_id=str(split["provider_id"]),
        postings={HOST_HELD: -share, HOST_AVAILABLE: share},
        idempotency_key=f"host-release:split:{int(split['id'])}",
        description=f"Held earning paid by {actor}",
        job_id=str(split.get("job_id") or ""),
        attempt_id=(str(split["attempt_id"]) if split.get("attempt_id") else None),
        payout_split_id=int(split["id"]),
    )


def post_forfeit(conn, split: dict, *, actor: str) -> Posted | None:
    """An admin takes a held earning back: the earning's reverse."""

    share = int(split["provider_share_micros"])
    if share <= 0:
        return None
    reverse = {
        account: -micros
        for account, micros in earning_postings(
            share, int(split.get("platform_subsidy_micros") or 0), held=True
        ).items()
    }
    return post(
        conn,
        tx_type="host_forfeit",
        provider_id=str(split["provider_id"]),
        postings=reverse,
        idempotency_key=f"host-forfeit:split:{int(split['id'])}",
        description=f"Held earning forfeited by {actor}",
        job_id=str(split.get("job_id") or ""),
        attempt_id=(str(split["attempt_id"]) if split.get("attempt_id") else None),
        payout_split_id=int(split["id"]),
    )


def post_deduction(conn, adjustment: dict) -> Posted:
    """What a host owes from a dispute or a refund after the money left."""

    owed = int(adjustment["amount_micros"])  # negative
    if owed >= 0:
        raise PlatformLedgerError("a deduction takes money from the host")
    return post(
        conn,
        tx_type="host_deduction",
        provider_id=str(adjustment["provider_id"]),
        postings={HOST_AVAILABLE: owed, HOST_RECOVERIES: -owed},
        idempotency_key=f"host-deduction:adjustment:{int(adjustment['id'])}",
        description=f"Deduction ({adjustment.get('reason') or 'correction'})",
        job_id=str(adjustment.get("job_id") or ""),
    )


def post_withdrawal(conn, withdrawal: dict) -> Posted:
    """A withdrawal takes the host's balance until it is paid or cancelled."""

    amount = int(withdrawal["amount_micros"])
    return post(
        conn,
        tx_type="withdrawal",
        provider_id=str(withdrawal["provider_id"]),
        postings={HOST_AVAILABLE: -amount, HOST_WITHDRAWING: amount},
        idempotency_key=f"withdrawal:{int(withdrawal['id'])}",
        description=f"Withdrawal to {withdrawal.get('rail') or 'payout'}",
        withdrawal_id=int(withdrawal["id"]),
    )


def post_withdrawal_return(conn, withdrawal: dict) -> Posted:
    """A cancelled withdrawal gives the balance back."""

    amount = int(withdrawal["amount_micros"])
    return post(
        conn,
        tx_type="withdrawal_return",
        provider_id=str(withdrawal["provider_id"]),
        postings={HOST_WITHDRAWING: -amount, HOST_AVAILABLE: amount},
        idempotency_key=f"withdrawal-return:{int(withdrawal['id'])}",
        description="Withdrawal cancelled",
        withdrawal_id=int(withdrawal["id"]),
    )


def post_withdrawal_paid(conn, withdrawal: dict) -> Posted:
    """A withdrawal's money left for the rail."""

    amount = int(withdrawal["amount_micros"])
    return post(
        conn,
        tx_type="withdrawal_paid",
        provider_id=str(withdrawal["provider_id"]),
        postings={HOST_WITHDRAWING: -amount, PAYOUT_CLEARING: amount},
        idempotency_key=f"withdrawal-paid:{int(withdrawal['id'])}",
        description=f"Withdrawal paid by {withdrawal.get('rail') or 'payout'}",
        withdrawal_id=int(withdrawal["id"]),
    )


def post_withdrawal_reversed(conn, withdrawal: dict) -> Posted:
    """The platform took a paid withdrawal back: the money is Xcelsior's again.

    What the withdrawal paid for is owed to the host once more, but not
    withdrawable: its earnings are held for an admin to pay back or forfeit,
    and a deduction it netted is owed again.
    """

    amount = int(withdrawal["amount_micros"])
    earnings = int(withdrawal["earnings_micros"])
    adjustments = int(withdrawal.get("adjustments_micros") or 0)
    return post(
        conn,
        tx_type="withdrawal_reversed",
        provider_id=str(withdrawal["provider_id"]),
        postings={PAYOUT_CLEARING: -amount, HOST_HELD: earnings, HOST_AVAILABLE: adjustments},
        idempotency_key=f"withdrawal-reversed:{int(withdrawal['id'])}",
        description="Withdrawal taken back by the platform",
        withdrawal_id=int(withdrawal["id"]),
    )


# ── Payment fees ─────────────────────────────────────────────────────


def card_fee_key(payment_intent_id: str) -> str:
    return f"card-fee:stripe:{payment_intent_id}"


def post_card_fee(conn, *, payment_intent_id: str, fee_micros: int, now: float | None = None):
    """What Stripe kept of a top-up: the money that arrived was that much less."""

    fee = int(fee_micros)
    if fee <= 0:
        raise PlatformLedgerError("a card fee is a positive amount")
    return post(
        conn,
        tx_type="card_fee",
        provider_id=None,
        postings={CARD_FEES: -fee, PAYMENTS_CLEARING: fee},
        idempotency_key=card_fee_key(payment_intent_id),
        description=f"Stripe fee on {payment_intent_id}",
        now=now,
    )


# ── Reading ──────────────────────────────────────────────────────────


def balances(conn, provider_id: str) -> dict[str, int]:
    """The host's three balances, in micros (zero before its first movement)."""

    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(
            "SELECT available_micros, held_micros, withdrawing_micros "
            "FROM provider_balances WHERE provider_id = %s",
            (provider_id,),
        ).fetchone()
    if row is None:
        return {column: 0 for column in BALANCE_COLUMNS.values()}
    return {column: int(row[column]) for column in BALANCE_COLUMNS.values()}


def totals(conn, provider_id: str) -> dict[str, int]:
    """What the host earned (net of forfeits), owed back, and was paid (net of
    withdrawals taken back), in micros."""

    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(
            """
            SELECT
              COALESCE(SUM(amount_micros) FILTER (
                  WHERE tx_type IN ('host_earning', 'host_forfeit')), 0)::bigint AS earned,
              COALESCE(SUM(amount_micros) FILTER (
                  WHERE tx_type = 'host_deduction'), 0)::bigint AS deducted,
              COALESCE(-SUM(amount_micros) FILTER (
                  WHERE tx_type IN ('withdrawal_paid', 'withdrawal_reversed')), 0)::bigint
                  AS paid,
              COUNT(*) FILTER (WHERE tx_type = 'host_earning')::integer AS earnings
              FROM platform_ledger_transactions
             WHERE provider_id = %s
            """,
            (provider_id,),
        ).fetchone()
    return {key: int(row[key]) for key in ("earned", "deducted", "paid", "earnings")}
