"""Record a dispute, refund, or reversal without moving the wallet.

These events move no money on the wallet, so they are not ledger
transactions: each is one ``payment_notices`` row and one alert. The balance
stays where it was. Delivering the same event again finds the row by its key
and does not open a second alert.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone

log = logging.getLogger("xcelsior")

#: The migration that created ``payment_notices`` checks the same set.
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
    """Write one notice row and one alert. A repeated key changes nothing."""
    if kind not in NOTICE_KINDS:
        raise ValueError(f"unknown payment notice {kind}")
    if not idempotency_key:
        raise ValueError("a payment notice needs an idempotency key")
    amount_micros = int(amount_micros)
    if amount_micros < 0:
        raise ValueError("a payment notice amount is not negative")

    from billing import get_billing_engine

    engine = get_billing_engine()
    notice_id = f"PN-{int(time.time())}-{os.urandom(8).hex()}"
    with engine._conn() as conn:
        inserted = conn.execute(
            """INSERT INTO payment_notices
               (notice_id, customer_id, kind, amount_micros, description,
                idempotency_key, created_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (idempotency_key) DO NOTHING
               RETURNING notice_id""",
            (
                notice_id,
                customer_id,
                kind,
                amount_micros,
                description[:500],
                idempotency_key,
                time.time(),
            ),
        ).fetchone()
        if inserted is None:
            existing = conn.execute(
                "SELECT notice_id FROM payment_notices WHERE idempotency_key = %s",
                (idempotency_key,),
            ).fetchone()
            return {"recorded": False, "dedup": True, "notice_id": existing["notice_id"]}
    _alert(kind, idempotency_key, description, amount_micros, customer_id, started_at)
    return {"recorded": True, "dedup": False, "notice_id": notice_id}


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
