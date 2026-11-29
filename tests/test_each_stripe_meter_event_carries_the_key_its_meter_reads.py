"""Each Stripe meter event carries its quantity under the key its meter reads.

The three meters were created to read `hours`, `seconds` and `gb_months`. The
drain sent every quantity as `value`, so Stripe refused every event ("Missing
value in event payload for key ...") and the outbox filled with retries that
had run out. The drain now takes the key from `METER_VALUE_KEYS`, the same
table the seed script creates the meters from, and dates each event when it
was billed so a late send lands in the right period. Stripe refuses an event
dated more than 35 days back; the drain skips those rather than send them
undated as today's usage, and before it looks up or creates a customer.
"""

from __future__ import annotations

import ast
import subprocess
import time
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import stripe_meters
from db import _get_pg_pool

ROOT = Path(__file__).resolve().parent.parent
QUANTITIES = {
    stripe_meters.EVENT_GPU_HOUR: (0.5, "0.5"),
    stripe_meters.EVENT_SERVERLESS_SECOND: (90.0, "90"),
    stripe_meters.EVENT_STORAGE_GB_MONTH: (0.25, "0.25"),
}


def _outbox(conn, customer):
    rows = conn.execute(
        "SELECT event_name, idempotency_key, status, last_error, created_at"
        " FROM stripe_meter_event_outbox WHERE customer_id = %s",
        (customer,),
    ).fetchall()
    return {key: (name, status, error, created) for name, key, status, error, created in rows}


@pytest.mark.needs_db
def test_each_meter_gets_its_key_and_date_and_stale_events_are_skipped():
    customer = f"meter-key-{uuid.uuid4().hex[:10]}"
    pool = _get_pg_pool()
    # The drain works on the whole outbox; start it empty so the counts are exact.
    with pool.connection() as conn:
        conn.execute("DELETE FROM stripe_meter_event_outbox")
    for event_name, (value, _) in QUANTITIES.items():
        enqueued = stripe_meters.enqueue_meter_event(
            customer_id=customer,
            event_name=event_name,
            value=value,
            idempotency_key=f"{customer}-{event_name}",
        )
        assert enqueued.get("enqueued") is True, enqueued
    for key, event_name in (
        ("stale", stripe_meters.EVENT_GPU_HOUR),
        ("stale-exhausted", stripe_meters.EVENT_STORAGE_GB_MONTH),
        ("unknown", "xcelsior_not_a_meter"),
    ):
        stripe_meters.enqueue_meter_event(
            customer_id=customer,
            event_name=event_name,
            value=1.0,
            idempotency_key=f"{customer}-{key}",
        )
    week_ago = time.time() - 7 * 86400
    stale = time.time() - 36 * 86400
    with pool.connection() as conn:
        conn.execute(
            "UPDATE stripe_meter_event_outbox SET created_at = %s"
            " WHERE customer_id = %s AND event_name = %s",
            (week_ago, customer, stripe_meters.EVENT_GPU_HOUR),
        )
        conn.execute(
            "UPDATE stripe_meter_event_outbox SET created_at = %s, attempts = 8"
            " WHERE idempotency_key = ANY(%s)",
            (stale, [f"{customer}-stale", f"{customer}-stale-exhausted"]),
        )
        conn.execute(
            "UPDATE stripe_meter_event_outbox SET created_at = %s WHERE idempotency_key = %s",
            (stale, f"{customer}-stale"),
        )
        conn.execute(
            "UPDATE stripe_meter_event_outbox SET attempts = 0 WHERE idempotency_key = %s",
            (f"{customer}-stale",),
        )

    looked_up: list[str] = []

    def stripe_customer(customer_id):
        looked_up.append(customer_id)
        return "cus_meter_key"

    client = MagicMock()
    try:
        with (
            patch.object(stripe_meters, "meters_enabled", return_value=True),
            patch("stripe_connect.STRIPE_ENABLED", True),
            patch.object(stripe_meters, "_stripe_customer_id", stripe_customer),
        ):
            stats = stripe_meters.drain_meter_outbox(limit=50, stripe_mod=client)
        with pool.connection() as conn:
            outbox = _outbox(conn, customer)
    finally:
        with pool.connection() as conn:
            conn.execute(
                "DELETE FROM stripe_meter_event_outbox WHERE customer_id = %s", (customer,)
            )

    assert stats == {"sent": 3, "failed": 0, "skipped": 3}, stats
    sent = {
        call.kwargs["event_name"]: call.kwargs
        for call in client.billing.MeterEvent.create.call_args_list
    }
    assert set(sent) == set(QUANTITIES)
    for event_name, (_, quantity) in QUANTITIES.items():
        key = stripe_meters.METER_VALUE_KEYS[event_name]
        assert sent[event_name]["payload"] == {
            stripe_meters.CUSTOMER_KEY: "cus_meter_key",
            key: quantity,
        }, f"{event_name} must carry its quantity under {key!r}, the key its meter reads"
        created = outbox[f"{customer}-{event_name}"][3]
        assert sent[event_name]["timestamp"] == int(created)
        assert outbox[f"{customer}-{event_name}"][1] == "sent"
    assert sent[stripe_meters.EVENT_GPU_HOUR]["timestamp"] == int(week_ago)

    for key in ("stale", "stale-exhausted"):
        assert outbox[f"{customer}-{key}"][1:3] == ("skipped", "older_than_stripe_window")
    assert outbox[f"{customer}-unknown"][1:3] == ("skipped", "unknown_meter")
    # Only the events that were sent looked up (or could create) a customer.
    assert looked_up == [customer] * 3


def _tracked_python() -> list[Path]:
    listed = subprocess.run(
        ["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    return [ROOT / name for name in listed if not name.startswith("tests/")]


def test_the_meter_names_are_written_only_in_stripe_meters():
    names = tuple(stripe_meters.METER_VALUE_KEYS)
    copies = sorted(
        str(path.relative_to(ROOT))
        for path in _tracked_python()
        if path.is_file() and any(name in path.read_text(errors="ignore") for name in names)
    )
    assert copies == ["billing/stripe_meters.py"]


def test_the_seed_script_creates_the_meters_from_the_same_keys():
    # Read as source: the rule is that no meter key is spelled out in it. That
    # the meters are created with these keys is run in
    # test_the_stripe_seed_script_seeds_from_the_published_rate_card.py.
    tree = ast.parse((ROOT / "api/scripts/seed_stripe_products.py").read_text())
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "stripe_meters"
        for alias in node.names
    }
    assert {"CUSTOMER_KEY", "METER_VALUE_KEYS"} <= imported
    payload_keys = [
        (key.value, value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant) and key.value in ("event_payload_key", "meter_value_key")
    ]
    assert payload_keys
    copies = [
        f"{name}={value.value!r}" for name, value in payload_keys if isinstance(value, ast.Constant)
    ]
    assert not copies, "the seed script spells out a meter key instead of reading stripe_meters"
