"""Each Stripe meter event carries its quantity under the key its meter reads.

The three meters were created to read `hours`, `seconds` and `gb_months`. The
drain sent every quantity as `value`, so Stripe refused every event ("Missing
value in event payload for key ...") and the outbox filled with retries that
had run out. The drain now takes the key from `METER_VALUE_KEYS`, the same
table the seed script creates the meters from.

Stripe takes one call at a time per customer per meter, so the drain sends one
event per customer, meter and closed hour, carrying the hour's sum and dated
within it; the open hour waits. It stops starting sends once its time budget is
spent, because it shares bg-worker's one task thread. Stripe refuses an event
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
GPU = stripe_meters.EVENT_GPU_HOUR
SERVERLESS = stripe_meters.EVENT_SERVERLESS_SECOND
STORAGE = stripe_meters.EVENT_STORAGE_GB_MONTH
HOUR = stripe_meters.BUNDLE_SECONDS


@pytest.fixture
def outbox():
    """An empty outbox (the drain works on all of it) and a way to add dated events."""
    customer = f"meter-key-{uuid.uuid4().hex[:10]}"
    pool = _get_pg_pool()
    with pool.connection() as conn:
        conn.execute("DELETE FROM stripe_meter_event_outbox")

    def put(key, event_name, value, created, attempts=0):
        enqueued = stripe_meters.enqueue_meter_event(
            customer_id=customer,
            event_name=event_name,
            value=value,
            idempotency_key=f"{customer}-{key}",
        )
        assert enqueued.get("enqueued") is True, enqueued
        with pool.connection() as conn:
            conn.execute(
                "UPDATE stripe_meter_event_outbox SET created_at = %s, attempts = %s"
                " WHERE idempotency_key = %s",
                (created, attempts, f"{customer}-{key}"),
            )

    def rows():
        with pool.connection() as conn:
            found = conn.execute(
                "SELECT idempotency_key, status, last_error, attempts"
                " FROM stripe_meter_event_outbox WHERE customer_id = %s",
                (customer,),
            ).fetchall()
        return {key.removeprefix(f"{customer}-"): rest for key, *rest in found}

    try:
        yield customer, put, rows
    finally:
        with pool.connection() as conn:
            conn.execute(
                "DELETE FROM stripe_meter_event_outbox WHERE customer_id = %s", (customer,)
            )


def _drain(looked_up=None, **kwargs):
    def stripe_customer(customer_id):
        if looked_up is not None:
            looked_up.append(customer_id)
        return "cus_meter_key"

    client = MagicMock()
    with (
        patch.object(stripe_meters, "meters_enabled", return_value=True),
        patch("stripe_connect.STRIPE_ENABLED", True),
        patch.object(stripe_meters, "_stripe_customer_id", stripe_customer),
    ):
        stats = stripe_meters.drain_meter_outbox(stripe_mod=client, **kwargs)
    return stats, [call.kwargs for call in client.billing.MeterEvent.create.call_args_list]


@pytest.mark.needs_db
def test_each_meter_gets_one_event_per_closed_hour_under_its_key(outbox):
    customer, put, rows = outbox
    now = time.time()
    hour = now - now % HOUR - 7 * 24 * HOUR
    put("gpu-a", GPU, 0.2, hour + 60)
    put("gpu-b", GPU, 0.3, hour + 1200)
    put("gpu-next-hour", GPU, 1.0, hour + HOUR + 60)
    put("slvr-a", SERVERLESS, 30.0, hour + 60)
    put("slvr-b", SERVERLESS, 60.0, hour + 1200)
    put("disk-a", STORAGE, 0.1, hour + 60)
    put("disk-b", STORAGE, 0.15, hour + 1200)
    put("open-hour", GPU, 1.0, now)
    put("stale", GPU, 1.0, now - 36 * 86400)
    put("stale-exhausted", STORAGE, 1.0, now - 36 * 86400, attempts=8)
    put("unknown", "xcelsior_not_a_meter", 1.0, hour + 60)

    looked_up: list[str] = []
    stats, calls = _drain(looked_up)

    assert stats == {"sent": 7, "failed": 0, "skipped": 3}, stats
    sent = {(c["event_name"], c["timestamp"]): c for c in calls}
    assert len(calls) == len(sent) == 4, "one Stripe event per customer, meter and hour"
    for event_name, total in ((GPU, "0.5"), (SERVERLESS, "90"), (STORAGE, "0.25")):
        key = stripe_meters.METER_VALUE_KEYS[event_name]
        call = sent[(event_name, int(hour + 1200))]
        assert call["payload"] == {
            stripe_meters.CUSTOMER_KEY: "cus_meter_key",
            key: total,
        }, f"{event_name} must carry its hour's sum under {key!r}, the key its meter reads"
    assert sent[(GPU, int(hour + HOUR + 60))]["payload"][stripe_meters.METER_VALUE_KEYS[GPU]] == "1"
    assert len({c["identifier"] for c in calls}) == 4

    state = rows()
    for key in ("gpu-a", "gpu-b", "gpu-next-hour", "slvr-a", "slvr-b", "disk-a", "disk-b"):
        assert state[key][0] == "sent", key
    assert state["open-hour"] == ["pending", "", 0], "the open hour waits until it closes"
    for key in ("stale", "stale-exhausted"):
        assert state[key][:2] == ["skipped", "older_than_stripe_window"]
    assert state["unknown"][:2] == ["skipped", "unknown_meter"]
    # One lookup per customer, and none for events that were skipped.
    assert looked_up == [customer]


@pytest.mark.needs_db
def test_the_drain_starts_no_send_once_its_time_is_spent(outbox, monkeypatch):
    _, put, rows = outbox
    now = time.time()
    first = now - now % HOUR - 3 * HOUR
    for n in range(3):
        put(f"gpu-{n}", GPU, 0.5, first + n * HOUR + 60)
    monkeypatch.setattr(stripe_meters, "DRAIN_BUDGET_SEC", 0.0)

    stats, calls = _drain()

    assert len(calls) == 1 and stats == {"sent": 1, "failed": 0, "skipped": 0}
    state = rows()
    assert state["gpu-0"][0] == "sent"
    assert state["gpu-1"] == state["gpu-2"] == ["pending", "", 0]


def test_the_same_events_always_make_the_same_identifier():
    one = stripe_meters._bundle_identifier(GPU, "c", 3600.0, ["k1", "k2"])
    assert one == stripe_meters._bundle_identifier(GPU, "c", 3600.0, ["k2", "k1"])
    assert one != stripe_meters._bundle_identifier(GPU, "c", 3600.0, ["k1"])
    assert one != stripe_meters._bundle_identifier(STORAGE, "c", 3600.0, ["k1", "k2"])
    assert len(one) <= 100


@pytest.mark.needs_db
def test_meter_replay_returns_the_persisted_id_and_refuses_a_different_charge(outbox):
    customer, _, _ = outbox
    event = dict(customer_id=customer, event_name=GPU, value=0.5, idempotency_key=customer)
    first = stripe_meters.enqueue_meter_event(**event)
    assert first["enqueued"]
    with _get_pg_pool().connection() as conn:
        replay = stripe_meters.enqueue_meter_event(conn=conn, **event)
        assert replay == first
        with pytest.raises(ValueError, match="idempotency key"):
            stripe_meters.enqueue_meter_event(conn=conn, **{**event, "value": 0.6})
        assert conn.execute(
            "SELECT event_id, value, status FROM stripe_meter_event_outbox WHERE idempotency_key=%s",
            (customer,),
        ).fetchall() == [(first["event_id"], 0.5, "pending")]


@pytest.mark.needs_db
def test_a_failed_local_acknowledgement_is_not_reported_as_sent(outbox, monkeypatch):
    import db

    _, put, rows = outbox
    put("ack", GPU, 0.5, time.time() - 2 * HOUR)
    pool = _get_pg_pool()
    # First checkout selects the closed hour; the second records its acknowledgement.
    with monkeypatch.context() as lost:
        lost.setattr(db, "_get_pg_pool", MagicMock(side_effect=[pool, RuntimeError("lost ack")]))
        with pytest.raises(RuntimeError, match="lost ack"):
            _drain()
    assert rows()["ack"] == ["pending", "", 0]
    stats, _ = _drain()
    assert stats == {"sent": 1, "failed": 0, "skipped": 0}
    assert rows()["ack"][0] == "sent"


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
