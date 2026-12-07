"""A test-mode Stripe event never moves money in a live deployment.

The webhook endpoint verifies a delivery against every configured signing
secret, the sandbox one included, and ``_handle_payment_succeeded`` credits a
wallet from the event's own metadata when no local ``payment_intents`` row
matches. Together that let anyone holding a test-mode key mint wallet credit on
production: create a test PaymentIntent whose metadata names a customer, pay
it with a test card, and let the sandbox webhook deliver it. Seven test-mode
``payment_intent.succeeded`` events reached production in April 2026; none
matched a deposit, by luck rather than design (found 2026-12-07).
"""

from __future__ import annotations

import json
import os
import secrets
import time

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

import stripe_connect  # noqa: E402
from billing import BillingEngine  # noqa: E402

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _conn:
        _conn.execute("SELECT livemode FROM stripe_event_inbox LIMIT 0")
    _PG = True
except Exception:  # pragma: no cover - no database
    _PG = False

pytestmark = pytest.mark.skipif(not _PG, reason="PostgreSQL not available")


@pytest.fixture
def customer():
    customer_id = f"testmode-{secrets.token_hex(4)}"
    BillingEngine().get_wallet(customer_id)
    yield customer_id
    with _get_pg_pool().connection() as conn:
        conn.execute("DELETE FROM wallet_transactions WHERE customer_id = %s", (customer_id,))
        conn.execute("DELETE FROM wallets WHERE customer_id = %s", (customer_id,))
        conn.execute(
            "DELETE FROM stripe_event_inbox WHERE payload->'data'->'object'->'metadata'->>'customer_id' = %s",
            (customer_id,),
        )
        conn.commit()


def _deliver(customer_id: str, *, livemode: bool) -> str:
    """Put a wallet-deposit success in the inbox, as a verified delivery would."""
    event_id = f"evt_{secrets.token_hex(8)}"
    event = {
        "id": event_id,
        "type": "payment_intent.succeeded",
        "livemode": livemode,
        "data": {
            "object": {
                "id": f"pi_{secrets.token_hex(8)}",
                "amount": 50_000,
                "amount_received": 50_000,
                "metadata": {"customer_id": customer_id, "product_type": "wallet_deposit"},
            }
        },
    }
    with _get_pg_pool().connection() as conn:
        conn.execute(
            """INSERT INTO stripe_event_inbox
                 (event_id, event_type, stripe_account, livemode, api_version,
                  created_unix, received_at, payload, status, attempts, next_retry_at)
               VALUES (%s, 'payment_intent.succeeded', '', %s, '', 0, %s, %s::jsonb,
                       'pending', 0, %s)""",
            (event_id, livemode, time.time(), json.dumps(event), time.time()),
        )
        conn.commit()
    assert stripe_connect.StripeConnectManager()._process_single_event(event_id)
    return event_id


def _status(event_id: str) -> str:
    with _get_pg_pool().connection() as conn:
        return conn.execute(
            "SELECT status FROM stripe_event_inbox WHERE event_id = %s", (event_id,)
        ).fetchone()[0]


def test_a_test_mode_deposit_credits_nothing_in_a_live_deployment(monkeypatch, customer):
    monkeypatch.setattr(stripe_connect, "_STRIPE_MODE", "live")
    event_id = _deliver(customer, livemode=False)
    assert (
        BillingEngine().get_wallet(customer)["balance_cad"] == 0
    ), "a test card's $500 became real wallet credit"
    assert _status(event_id) == "ignored"


def test_the_same_event_in_live_mode_still_credits(monkeypatch, customer):
    """The control: the guard is about the mode, not about deposits."""
    monkeypatch.setattr(stripe_connect, "_STRIPE_MODE", "live")
    event_id = _deliver(customer, livemode=True)
    assert BillingEngine().get_wallet(customer)["balance_cad"] == pytest.approx(500.0)
    assert _status(event_id) == "processed"


def test_a_sandbox_deployment_applies_test_mode_events(monkeypatch, customer):
    monkeypatch.setattr(stripe_connect, "_STRIPE_MODE", "sandbox")
    _deliver(customer, livemode=False)
    assert BillingEngine().get_wallet(customer)["balance_cad"] == pytest.approx(500.0)
