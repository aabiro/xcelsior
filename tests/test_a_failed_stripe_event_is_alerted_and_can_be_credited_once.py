"""A Stripe event that fails eight times is alerted, and a retry credits once.

A succeeded payment intent with no matching deposit is reported. The payments in
this test are made up; the objects that hold them are the Stripe library's.
"""

from __future__ import annotations

import time

import pytest
from psycopg.types.json import Jsonb

from billing import BillingEngine
from stripe_connect import StripeConnectManager

from tests._ledger import unique_customer
from tests._stripe_payments import payment_list

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _c:
        _c.execute("SELECT 1 FROM stripe_event_inbox LIMIT 0")
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"no pg pool: {_e}")
    _pool = None


@pytest.fixture
def customer():
    cid = unique_customer("inbox")
    BillingEngine().get_wallet(cid)
    yield cid
    if _pool is None:
        return
    with _pool.connection() as conn:
        conn.execute(
            "DELETE FROM ops_alerts WHERE fingerprint LIKE %s OR labels->>'customer_id' = %s",
            (f"%{cid}%", cid),
        )
        conn.execute("DELETE FROM stripe_event_inbox WHERE event_id LIKE %s", (f"%{cid}%",))
        conn.commit()


def _alert_count(kind: str, subject: str) -> int:
    from psycopg.rows import dict_row

    with _pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            row = cur.execute(
                "SELECT count(*) AS n FROM ops_alerts WHERE alertname = %s AND fingerprint = %s",
                (kind, f"{kind}:{subject}"),
            ).fetchone()
    return int(row["n"])


def test_eight_failures_raise_one_alert_and_a_retry_credits_once(customer, monkeypatch):
    event_id = f"evt_{customer}"
    intent_id = f"pi_{customer}"
    payload = {
        "id": event_id,
        "type": "payment_intent.succeeded",
        "livemode": True,
        "data": {
            "object": {
                "id": intent_id,
                "amount": 2_500,
                "amount_received": 2_500,
                "metadata": {"customer_id": customer, "product_type": "wallet_deposit"},
            }
        },
    }
    with _pool.connection() as conn:
        conn.execute(
            """INSERT INTO stripe_event_inbox
                 (event_id, event_type, stripe_account, livemode, api_version,
                  created_unix, received_at, payload, status, attempts, next_retry_at)
               VALUES (%s, 'payment_intent.succeeded', '', true, '', 0, %s, %s, 'pending', 0, %s)""",
            (event_id, time.time(), Jsonb(payload), time.time()),
        )
        conn.commit()

    fails = {"n": 0}
    real = StripeConnectManager._dispatch_event

    def flaky(self, event_type, data, eid):
        if fails["n"] < 8:
            fails["n"] += 1
            raise RuntimeError("stripe down")
        return real(self, event_type, data, eid)

    monkeypatch.setattr(StripeConnectManager, "_dispatch_event", flaky)
    manager = StripeConnectManager()
    for _ in range(8):
        with _pool.connection() as conn:
            conn.execute(
                "UPDATE stripe_event_inbox SET next_retry_at = %s WHERE event_id = %s",
                (time.time(), event_id),
            )
            conn.commit()
        assert manager._process_single_event(event_id) is False
    assert _alert_count("stripe_event_failed", event_id) == 1
    from psycopg.rows import dict_row

    with _pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            status = cur.execute(
                "SELECT status, attempts FROM stripe_event_inbox WHERE event_id = %s",
                (event_id,),
            ).fetchone()
    assert status["status"] == "failed" and int(status["attempts"]) == 8

    monkeypatch.setattr(StripeConnectManager, "_dispatch_event", real)
    assert manager.retry_failed_event(event_id) is True
    assert manager.retry_failed_event(event_id) is False
    assert BillingEngine().get_wallet(customer)["balance_cad"] == pytest.approx(25.0)
    # Money a card paid is paid credit, and it was posted once.
    with _pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            wallet = cur.execute(
                "SELECT paid_credit_micros, platform_credit_micros, unfunded_credit_micros"
                " FROM wallets WHERE customer_id = %s",
                (customer,),
            ).fetchone()
            deposits = cur.execute(
                "SELECT count(*) AS n FROM ledger_transactions"
                " WHERE customer_id = %s AND tx_type = 'deposit'",
                (customer,),
            ).fetchone()
    assert wallet == {
        "paid_credit_micros": 25_000_000,
        "platform_credit_micros": 0,
        "unfunded_credit_micros": 0,
    }
    assert deposits["n"] == 1
    assert _alert_count("stripe_event_failed", event_id) == 1


class _Stripe:
    def __init__(self, rows):
        self.PaymentIntent = self
        self.rows = rows

    def list(self, *, created, limit, expand):
        assert expand == ["data.latest_charge"]
        return payment_list([row for row in self.rows if row["created"] >= created["gte"]])


def _paid(intent_id: str, customer: str, *, hours_ago: float, **changes) -> dict:
    when = int(time.time() - hours_ago * 3600)
    return {
        "id": intent_id,
        "status": "succeeded",
        "created": when,
        "latest_charge": {"id": f"ch_{intent_id}", "object": "charge", "created": when},
        "metadata": {"customer_id": customer, "product_type": "wallet_deposit"},
        **changes,
    }


def test_reconcile_finds_a_succeeded_intent_with_no_deposit(customer):
    """Until 25 December 2026 this never alerted: it read Stripe's objects as dicts."""
    intent_id = f"pi_gap_{customer}"
    stub = _Stripe(
        [
            _paid(f"pi_new_{customer}", customer, hours_ago=0.1),  # its event is on the way
            _paid(f"pi_open_{customer}", customer, hours_ago=5, status="requires_action"),
            _paid(f"pi_other_{customer}", customer, hours_ago=5, metadata={}),
            _paid(intent_id, customer, hours_ago=5),
        ]
    )
    missing = StripeConnectManager().reconcile_uncredited_payment_intents(stripe_mod=stub)
    assert missing == [intent_id]
    assert _alert_count("stripe_deposit_missing", intent_id) == 1
    StripeConnectManager().reconcile_uncredited_payment_intents(stripe_mod=stub)
    assert _alert_count("stripe_deposit_missing", intent_id) == 1
