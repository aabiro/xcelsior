"""What Stripe kept of each card top-up, kept in the platform ledger.

A top-up credits the renter's wallet with what they paid
(``stripe_connect._handle_payment_succeeded``); Stripe pays Xcelsior that less
its fee. Until Phase 6 the fee was in no ledger, so the money said to have
arrived (``payments_clearing``) was more than what did. This sweep finds each
Stripe deposit the customer ledger credited whose fee is not yet posted, asks
Stripe for the charge's balance transaction, and posts the fee
(``platform_ledger.post_card_fee``: ``card_fees`` against
``payments_clearing``).

Only deposits count: a test-mode top-up on a live deployment is credited as a
grant, never a deposit, so it posts no fee. The key is the payment intent, so a
fee posts once however often the sweep runs. A fee Stripe has not settled yet
(no balance transaction) is tried again next hour, for up to
:data:`WINDOW_DAYS`; one in another currency than the ledger's is logged and
left for a person.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from psycopg.rows import dict_row

import platform_ledger
from money import CURRENCY

log = logging.getLogger("xcelsior.card_fees")

#: How far back the sweep looks for a deposit whose fee is not posted.
WINDOW_DAYS = 35
MICROS_PER_CENT = 10_000

#: Each Stripe deposit the customer ledger credited, by its payment intent,
#: whose card fee is not in the platform ledger, oldest first. A deposit's key
#: is its payment, or its event when it was made before 24 December 2026
#: (``stripe_connect._deposit_key``). A payment two events report is one row.
_UNPOSTED_SQL = """
    SELECT i.payload->'data'->'object'->>'id' AS payment_intent_id,
           min(i.created_unix) AS created_unix
      FROM stripe_event_inbox i
      JOIN ledger_transactions t
        ON t.idempotency_key = ANY (ARRAY[
               'stripe:' || (i.payload->'data'->'object'->>'id'), 'stripe:' || i.event_id])
       AND t.idempotency_key <> '' AND t.tx_type = 'deposit'
     WHERE i.event_type = 'payment_intent.succeeded'
       AND i.created_unix >= %(since)s
       AND starts_with(i.payload->'data'->'object'->>'id', 'pi_')
       AND NOT EXISTS (
           SELECT 1 FROM platform_ledger_transactions f
            WHERE f.idempotency_key = 'card-fee:stripe:' || (i.payload->'data'->'object'->>'id')
       )
     GROUP BY 1
     ORDER BY 2, 1
     LIMIT %(limit)s
"""


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def fee_of(payment_intent: Any) -> tuple[int, str] | None:
    """(fee in cents, its currency) from an intent retrieved with its balance transaction."""

    charge = _get(payment_intent, "latest_charge")
    balance_transaction = _get(charge, "balance_transaction")
    if not balance_transaction or isinstance(balance_transaction, str):
        return None  # not settled yet, or not expanded
    fee = _get(balance_transaction, "fee")
    if fee is None:
        return None
    return int(fee), str(_get(balance_transaction, "currency") or "").upper()


def unposted(conn, *, limit: int = 50, now: float | None = None) -> list[str]:
    """Payment intents of credited Stripe deposits whose fee is not posted."""

    since = int((time.time() if now is None else now) - WINDOW_DAYS * 86_400)
    with conn.cursor(row_factory=dict_row) as cur:
        rows = cur.execute(_UNPOSTED_SQL, {"since": since, "limit": max(1, int(limit))}).fetchall()
    return [str(row["payment_intent_id"]) for row in rows]


def sweep_card_fees(*, limit: int = 50, stripe_mod=None) -> dict:
    """Post the fee of each credited Stripe deposit that has none yet."""

    from db import pg_transaction

    client = stripe_mod
    if client is None:
        from stripe_connect import STRIPE_ENABLED, stripe

        if not (STRIPE_ENABLED and stripe):
            return {"reason": "stripe_disabled"}
        client = stripe
    with pg_transaction() as conn:
        intents = unposted(conn, limit=limit)
    outcome = {"posted": 0, "pending": 0, "no_fee": 0, "failed": 0}
    for intent_id in intents:
        try:
            intent = client.PaymentIntent.retrieve(
                intent_id, expand=["latest_charge.balance_transaction"]
            )
        except Exception as exc:  # the next sweep asks again
            log.warning("card fee for %s not read: %s", intent_id, type(exc).__name__)
            outcome["failed"] += 1
            continue
        fee = fee_of(intent)
        if fee is None:
            outcome["pending"] += 1
            continue
        cents, currency = fee
        if currency != CURRENCY:
            log.error(
                "card fee for %s is in %s, not %s: not posted; a person decides",
                intent_id,
                currency,
                CURRENCY,
            )
            outcome["failed"] += 1
            continue
        if cents <= 0:
            outcome["no_fee"] += 1
            continue
        with pg_transaction() as conn:
            posted = platform_ledger.post_card_fee(
                conn, payment_intent_id=intent_id, fee_micros=cents * MICROS_PER_CENT
            )
        if not posted.dedup:
            outcome["posted"] += 1
    return outcome
