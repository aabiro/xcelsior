"""Stripe Billing Meters dual-write (observability only).

Wallet ledger remains the system of record for real-time prepaid debit.
Native settlement records its meter intent in the same local transaction. Stripe
delivery is asynchronous: a provider failure never reverses a committed charge.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
import uuid
from typing import Any, Callable

log = logging.getLogger("xcelsior.stripe_meters")

# The meters, and what each event must carry. `seed_stripe_products.py`
# creates the meters from these values, so this is their one source.
EVENT_GPU_HOUR = "xcelsior_gpu_hour"
EVENT_SERVERLESS_SECOND = "xcelsior_serverless_worker_second"
EVENT_STORAGE_GB_MONTH = "xcelsior_storage_gb_month"

#: The payload key that names the Stripe customer (`customer_mapping`).
CUSTOMER_KEY = "stripe_customer_id"

#: The payload key each meter reads its quantity from (`value_settings`). The
#: drain sent every quantity as `value`, which none of the meters reads, so
#: Stripe refused every event ("Missing value in event payload for key ...").
METER_VALUE_KEYS = {
    EVENT_GPU_HOUR: "hours",
    EVENT_SERVERLESS_SECOND: "seconds",
    EVENT_STORAGE_GB_MONTH: "gb_months",
}

#: Stripe accepts an event dated at most 35 calendar days back. An older one
#: is refused, and sending it undated would count old usage as today's, so it
#: is skipped. An hour short of 35 days leaves room for clock skew.
STRIPE_BACKDATE_LIMIT_SEC = 35 * 86400 - 3600

#: One customer's events for one meter within one hour go to Stripe as a single
#: event carrying their sum; the meters only ever sum. Stripe takes one call at a
#: time per customer per meter, so an event per billed slice could not keep up: a
#: backlog of tens of thousands, nearly all one customer's, needed hours.
BUNDLE_SECONDS = 3600

#: The drain runs on bg-worker's single task thread, so it starts no new send
#: after this long and leaves the rest for its next run.
DRAIN_BUDGET_SEC = 10.0

#: A row Stripe never received (``skipped``: too old for its backdating window,
#: an unknown meter, a zero quantity) is kept this long after it was skipped.
SKIPPED_RETENTION_DAYS = 90
#: A row Stripe accepted is kept this long after it was sent, a full year of
#: Stripe invoices and disputes. The ledger, not this table, is the money record.
SENT_RETENTION_DAYS = 400
#: Rows deleted per transaction, and transactions per retention run.
RETENTION_BATCH = 5_000
RETENTION_MAX_BATCHES = 50

# Optional test hook: when set, enqueue/drain use this instead of Postgres.
_OUTBOX_BACKEND: Callable[..., Any] | None = None


def meters_enabled() -> bool:
    return os.environ.get("XCELSIOR_STRIPE_METERS_ENABLED", "1").lower() in (
        "1",
        "true",
        "yes",
    )


def set_outbox_backend(backend: Callable[..., Any] | None) -> None:
    """Test-only injectable outbox (must not be used for production paths)."""
    global _OUTBOX_BACKEND
    _OUTBOX_BACKEND = backend


def _infer_event(description: str, job_id: str) -> tuple[str, float]:
    """Map a wallet charge to a meter event name + numeric value."""
    desc = (description or "").lower()
    jid = (job_id or "").lower()
    if "serverless" in desc or jid.startswith("slvr") or "worker" in desc:
        m = re.search(r"\((\d+)\s*s", description or "")
        seconds = float(m.group(1)) if m else 1.0
        return EVENT_SERVERLESS_SECOND, max(1.0, seconds)
    if "storage" in desc or "volume" in desc:
        return EVENT_STORAGE_GB_MONTH, 1.0
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:h|hr|hours)", desc)
    if m:
        return EVENT_GPU_HOUR, float(m.group(1))
    m = re.search(r"\((\d+)\s*s", description or "")
    if m:
        return EVENT_GPU_HOUR, max(1.0 / 3600.0, int(m.group(1)) / 3600.0)
    return EVENT_GPU_HOUR, 1.0


def enqueue_usage_from_charge(
    *,
    customer_id: str,
    amount_cad: float,
    job_id: str = "",
    description: str = "",
    tx_id: str = "",
    gpu_hours: float | None = None,
) -> dict[str, Any]:
    if not meters_enabled():
        return {"enqueued": False, "reason": "disabled"}
    event_name, value = _infer_event(description, job_id)
    if gpu_hours is not None:
        event_name, value = EVENT_GPU_HOUR, gpu_hours
    return enqueue_meter_event(
        customer_id=customer_id,
        event_name=event_name,
        value=value,
        idempotency_key=tx_id or f"charge-{customer_id}-{uuid.uuid4().hex[:12]}",
        payload={
            "amount_cad": amount_cad,
            "job_id": job_id,
            "description": (description or "")[:240],
        },
    )


#: Native billing resource types and the meter each reports to, in its unit:
#: GPU-hours (seconds / 3600 × GPUs), storage GB-months (GB × hours / 730,
#: the catalog's $/GB-month unit) and serverless worker running seconds.
RESOURCE_METER_EVENTS = {
    "gpu": EVENT_GPU_HOUR,
    "volume": EVENT_STORAGE_GB_MONTH,
    # A stopped instance's stored disk (billing/stored_disks.py), in GB-months.
    "disk": EVENT_STORAGE_GB_MONTH,
    "serverless_gpu": EVENT_SERVERLESS_SECOND,
}


def enqueue_metered_usage(
    *,
    conn=None,
    customer_id: str,
    resource_type: str,
    quantity: float,
    amount_cad: float,
    job_id: str,
    tx_id: str,
) -> dict[str, Any]:
    """Record native usage on the caller's transaction when supplied.

    The caller knows what it billed; nothing here is inferred from a
    description. A charge for five minutes of one GPU is 1/12 GPU-hour.
    """
    if not meters_enabled():
        return {"enqueued": False, "reason": "disabled"}
    event_name = RESOURCE_METER_EVENTS.get(resource_type)
    if event_name is None:
        raise ValueError(f"no Stripe meter for resource type {resource_type!r}")
    value = float(quantity)
    if not math.isfinite(value) or value <= 0:
        if conn is not None:
            raise ValueError("a metered debit must have a finite positive quantity")
        return {"enqueued": False, "reason": "no_quantity"}
    return enqueue_meter_event(
        conn=conn,
        customer_id=customer_id,
        event_name=event_name,
        value=value,
        idempotency_key=tx_id,
        payload={
            "amount_cad": amount_cad,
            "job_id": job_id,
            "resource_type": resource_type,
            "quantity": value,
        },
    )


def meter_event_value(value: Any) -> str:
    """The exact quantity as a decimal string, never rounded up to a whole unit."""
    text = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def enqueue_meter_event(
    *,
    conn=None,
    customer_id: str,
    event_name: str,
    value: float,
    idempotency_key: str,
    payload: dict | None = None,
) -> dict[str, Any]:
    """Insert into stripe_meter_event_outbox (created by migration 079)."""
    if _OUTBOX_BACKEND is not None:
        return _OUTBOX_BACKEND(
            "enqueue",
            customer_id=customer_id,
            event_name=event_name,
            value=float(value),
            idempotency_key=idempotency_key,
            payload=payload or {},
        )

    from db import _get_pg_pool
    from psycopg.rows import dict_row

    def insert(connection) -> dict[str, Any]:
        now = time.time()
        encoded = json.dumps(payload or {})
        with connection.cursor(row_factory=dict_row) as cursor:
            row = cursor.execute(
                """
                INSERT INTO stripe_meter_event_outbox
                    (event_id, customer_id, event_name, value, payload_json,
                     idempotency_key, status, attempts, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s::jsonb, %s, 'pending', 0, %s, %s)
                ON CONFLICT (idempotency_key) DO NOTHING RETURNING event_id
                """,
                (
                    str(uuid.uuid4()),
                    customer_id,
                    event_name,
                    float(value),
                    encoded,
                    idempotency_key,
                    now,
                    now,
                ),
            ).fetchone()
            if row is None:
                # Read the winning row, not the UUID of an INSERT that did not happen.
                row = cursor.execute(
                    "SELECT event_id FROM stripe_meter_event_outbox WHERE idempotency_key=%s "
                    "AND customer_id=%s AND event_name=%s AND value=%s AND payload_json=%s::jsonb",
                    (idempotency_key, customer_id, event_name, float(value), encoded),
                ).fetchone()
                if row is None:
                    raise ValueError("meter idempotency key does not identify this event")
        return {
            "enqueued": True,
            "event_id": row["event_id"],
            "event_name": event_name,
            "value": float(value),
        }

    if conn is not None:
        return insert(conn)  # Only the caller may commit or roll back its debit.
    try:
        with _get_pg_pool().connection() as standalone:
            return insert(standalone)
    except Exception as exc:
        # Standalone projections do not own an authoritative wallet transaction.
        log.warning("meter outbox enqueue failed (non-fatal): %s", exc)
        return {"enqueued": False, "reason": str(exc)[:200]}


def _stripe_customer_id(customer_id: str) -> str:
    try:
        from billing import get_billing_engine

        wallet = get_billing_engine().get_wallet(customer_id)
        return (wallet.get("stripe_customer_id") or "").strip()
    except Exception:
        return ""


def _resolve_stripe_customer(customer_id: str) -> str:
    stripe_cust = _stripe_customer_id(customer_id)
    if stripe_cust:
        return stripe_cust
    try:
        from billing import get_billing_engine

        return get_billing_engine().ensure_stripe_customer(customer_id) or ""
    except Exception:
        return ""


def _bundle_identifier(event_name: str, customer_id: str, bucket: float, keys: list[str]) -> str:
    """The same rows always make the same identifier, so a resend Stripe already has is
    dropped (it keeps identifiers for at least 24 hours), and different rows never share
    one, so a bundle the outbox limit cut short does not swallow the rest of its hour."""
    material = "\n".join([event_name, customer_id, str(int(bucket)), *sorted(keys)])
    return "xcb-" + hashlib.sha256(material.encode()).hexdigest()[:48]


def drain_meter_outbox(*, limit: int = 2000, stripe_mod=None) -> dict[str, int]:
    """Send pending meter events to Stripe. Never touches wallet balances.

    One Stripe event goes per customer, meter and closed hour, carrying the sum of
    that hour's events (see `BUNDLE_SECONDS`); the hour still open waits. Counts in
    the result are outbox events, not Stripe calls.
    """
    if _OUTBOX_BACKEND is not None:
        result = _OUTBOX_BACKEND("drain", limit=limit, stripe_mod=stripe_mod)
        return result if isinstance(result, dict) else {"sent": 0, "failed": 0, "skipped": 0}

    from db import _get_pg_pool
    from psycopg.rows import dict_row
    from stripe_connect import STRIPE_ENABLED, stripe as default_stripe

    client = stripe_mod if stripe_mod is not None else default_stripe
    if not meters_enabled() or not STRIPE_ENABLED or not client:
        return {"sent": 0, "failed": 0, "skipped": 0}

    sent = failed = skipped = 0
    started = time.monotonic()
    now = time.time()
    open_hour = now - now % BUNDLE_SECONDS
    try:
        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            # Stripe would refuse these, whatever their attempt count.
            aged = conn.execute(
                """
                UPDATE stripe_meter_event_outbox
                   SET status = 'skipped', last_error = 'older_than_stripe_window',
                       updated_at = %s
                 WHERE status = 'pending' AND created_at < %s
                """,
                (now, now - STRIPE_BACKDATE_LIMIT_SEC),
            ).rowcount
            skipped += max(int(aged or 0), 0)
            # No FOR UPDATE across connection boundary — select then process.
            rows = conn.execute(
                """
                SELECT event_id, customer_id, event_name, value, idempotency_key, attempts,
                       created_at
                  FROM stripe_meter_event_outbox
                 WHERE status = 'pending' AND attempts < 8 AND created_at < %s
                 ORDER BY created_at, event_id
                 LIMIT %s
                """,
                (open_hour, limit),
            ).fetchall()
            rows = [dict(r) for r in rows]
    except Exception as exc:
        log.warning("meter outbox drain skipped: %s", exc)
        return {"sent": 0, "failed": 0, "skipped": 0}

    bundles: dict[tuple[str, str, float], list[dict]] = {}
    for row in rows:
        if row["event_name"] not in METER_VALUE_KEYS:
            skipped += 1
            _mark([row], status="skipped", err="unknown_meter", tried=False)
            continue
        created = float(row["created_at"])
        hour = created - created % BUNDLE_SECONDS
        bundles.setdefault((row["customer_id"], row["event_name"], hour), []).append(row)

    customers: dict[str, str] = {}
    for done, ((customer_id, event_name, hour), members) in enumerate(bundles.items()):
        if done and time.monotonic() - started > DRAIN_BUDGET_SEC:
            break
        if customer_id not in customers:
            customers[customer_id] = _resolve_stripe_customer(customer_id)
        stripe_cust = customers[customer_id]
        if not stripe_cust:
            skipped += len(members)
            _mark(members, status="pending", err="no_stripe_customer", tried=True)
            continue
        # The exact quantity. Rounding up to a whole unit reported every
        # five-minute GPU slice to Stripe as a full GPU-hour.
        value = meter_event_value(sum(float(m["value"]) for m in members))
        if value == "0":
            skipped += len(members)
            _mark(members, status="skipped", err="zero_quantity", tried=False)
            continue
        try:
            # Dated within its hour, so a late send lands in the right period.
            client.billing.MeterEvent.create(
                event_name=event_name,
                payload={CUSTOMER_KEY: stripe_cust, METER_VALUE_KEYS[event_name]: value},
                identifier=_bundle_identifier(
                    event_name, customer_id, hour, [str(m["idempotency_key"]) for m in members]
                ),
                timestamp=int(min(max(float(m["created_at"]) for m in members), now)),
            )
        except Exception as exc:
            failed += len(members)
            _mark(members, status="pending", err=str(exc)[:240], tried=True)
            log.warning("meter event send failed (%d events): %s", len(members), exc)
            continue
        _mark(members, status="sent", err="", tried=True)
        sent += len(members)
    return {"sent": sent, "failed": failed, "skipped": skipped}


def _mark(rows: list[dict], *, status: str, err: str, tried: bool) -> None:
    from db import _get_pg_pool

    now = time.time()
    # A provider acknowledgement without a durable local mark is not a successful
    # drain. Propagate storage failures to the worker instead of reporting "sent".
    with _get_pg_pool().connection() as conn:
        conn.execute(
            """
            UPDATE stripe_meter_event_outbox
               SET status=%s, attempts=attempts + %s, last_error=%s, updated_at=%s,
                   sent_at = CASE WHEN %s = 'sent' THEN %s ELSE sent_at END
             WHERE event_id = ANY(%s) AND status = 'pending'
            """,
            (status, int(tried), err, now, status, now, [r["event_id"] for r in rows]),
        )


_PRUNE_SKIPPED_SQL = """
    DELETE FROM stripe_meter_event_outbox
     WHERE event_id IN (
        SELECT event_id FROM stripe_meter_event_outbox
         WHERE status = 'skipped' AND updated_at < %s
         ORDER BY updated_at
         LIMIT %s)
"""
_PRUNE_SENT_SQL = """
    DELETE FROM stripe_meter_event_outbox
     WHERE event_id IN (
        SELECT event_id FROM stripe_meter_event_outbox
         WHERE status = 'sent' AND COALESCE(sent_at, updated_at) < %s
         ORDER BY COALESCE(sent_at, updated_at)
         LIMIT %s)
"""


def prune_meter_outbox(
    *,
    now: float | None = None,
    batch: int = RETENTION_BATCH,
    max_batches: int = RETENTION_MAX_BATCHES,
) -> int:
    """Delete skipped rows 90 days after the skip and sent rows 400 days after the send.

    A pending row, however old, is never deleted: it is a send still owed, or
    evidence of one that kept failing. Each batch is its own short transaction,
    and a run stops when a batch comes back short or it has spent its batches.
    Returns how many rows it deleted.
    """
    if _OUTBOX_BACKEND is not None:
        return 0

    from db import _get_pg_pool

    now = time.time() if now is None else float(now)
    # Skipped rows are stamped when they are skipped (``updated_at``) and never
    # touched again; sent rows carry the moment Stripe accepted them.
    rules = (
        (_PRUNE_SKIPPED_SQL, now - SKIPPED_RETENTION_DAYS * 86400),
        (_PRUNE_SENT_SQL, now - SENT_RETENTION_DAYS * 86400),
    )
    pool = _get_pg_pool()
    pruned = 0
    batches = 0
    for statement, cutoff in rules:
        while batches < max_batches:
            batches += 1
            with pool.connection() as conn:
                deleted = max(int(conn.execute(statement, (cutoff, batch)).rowcount or 0), 0)
                conn.commit()
            pruned += deleted
            if deleted < batch:
                break
    if pruned:
        log.info("meter outbox retention deleted %d row(s)", pruned)
    return pruned
