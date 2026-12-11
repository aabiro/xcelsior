"""Record a dispute, refund, or reversal without moving the wallet.

Until the maintainer decides how those events change a balance, each one is a
ledger row and an alert. The balance stays where it was. Delivering the same
event again finds the row and does not open a second alert.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone

log = logging.getLogger("xcelsior")

NOTICE_KINDS = frozenset(
    {
        "dispute_created",
        "dispute_won",
        "dispute_lost",
        "charge_refunded",
        "paypal_refund",
        "paypal_reversal",
    }
)


def record_payment_notice(
    *,
    customer_id: str,
    kind: str,
    amount_micros: int,
    idempotency_key: str,
    description: str,
    started_at: datetime | None = None,
) -> dict:
    """Write one zero-amount ledger row and one alert. A repeated key changes nothing."""
    if kind not in NOTICE_KINDS:
        raise ValueError(f"unknown payment notice {kind}")
    if not idempotency_key:
        raise ValueError("a payment notice needs an idempotency key")
    amount_micros = int(amount_micros)
    if amount_micros < 0:
        raise ValueError("a payment notice amount is not negative")

    from billing import get_billing_engine

    engine = get_billing_engine()
    with engine._conn() as conn:
        existing = conn.execute(
            "SELECT tx_id FROM wallet_transactions WHERE idempotency_key = %s",
            (idempotency_key,),
        ).fetchone()
        if existing:
            return {"recorded": False, "dedup": True, "tx_id": existing["tx_id"]}

        wallet = conn.execute(
            "SELECT balance_micros FROM wallets WHERE customer_id = %s FOR UPDATE",
            (customer_id,),
        ).fetchone()
        balance = int(wallet["balance_micros"] or 0) if wallet else 0
        tx_id = f"TX-{int(time.time())}-{os.urandom(8).hex()}"
        # The row moves nothing, so its amount is zero. wallet_transactions is
        # a signed ledger: the sum of its amounts is the balance, and the
        # financial-history disposition refuses a wallet where it is not. The
        # disputed or refunded amount is in the description and the alert.
        noted = f"{description} ({amount_micros / 1_000_000:.2f}; balance not changed)"
        conn.execute(
            """INSERT INTO wallet_transactions
               (tx_id, customer_id, tx_type, amount_micros,
                balance_after_micros, description, created_at, idempotency_key)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
            (
                tx_id,
                customer_id,
                kind,
                0,
                balance,
                noted[:500],
                time.time(),
                idempotency_key,
            ),
        )
    _alert(kind, idempotency_key, description, amount_micros, customer_id, started_at)
    return {"recorded": True, "dedup": False, "tx_id": tx_id, "balance_micros": balance}


def _alert(
    kind: str,
    idempotency_key: str,
    description: str,
    amount_micros: int,
    customer_id: str,
    started_at: datetime | None,
) -> None:
    when = started_at or datetime.fromtimestamp(0, timezone.utc)
    try:
        from control_plane import ops_alerts
        from control_plane.db import control_plane_transaction

        summary = f"{description} ({amount_micros} micros). The wallet balance was not changed."
        with control_plane_transaction() as conn:
            ops_alerts.record_scheduler_alert(
                conn,
                kind=kind,
                subject=idempotency_key,
                started_at=when,
                ended_at=when,
                summary=summary,
                labels={"customer_id": customer_id, "amount_micros": str(amount_micros)},
                severity="warning",
            )
    except Exception as exc:
        log.warning("payment notice %s was recorded but not alerted: %s", idempotency_key, exc)
