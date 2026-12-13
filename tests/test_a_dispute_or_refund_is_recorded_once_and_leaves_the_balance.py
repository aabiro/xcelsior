"""A dispute, refund, or reversal is written down once and does not move money.

The wallet keeps the credit until the maintainer decides how to take it back.
Each event is one ``payment_notices`` row carrying the amount the processor
reported, and no ledger transaction. Redelivering the same event must not add a
second notice or a second alert.
"""

from __future__ import annotations

import pytest

from billing import BillingEngine
from payment_notices import NOTICE_KINDS, record_payment_notice

from tests._ledger import unique_customer

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _c:
        _c.execute("SELECT 1").fetchone()
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"no pg pool: {_e}")
    _pool = None


@pytest.fixture
def customer():
    cid = unique_customer("notice")
    engine = BillingEngine()
    engine.deposit(cid, 25.0, description="seed", idempotency_key=f"seed-{cid}")
    yield cid
    if _pool is None:
        return
    with _pool.connection() as conn:
        conn.execute(
            "DELETE FROM ops_alerts WHERE labels->>'customer_id' = %s",
            (cid,),
        )
        conn.commit()


def _one(sql: str, params: tuple):
    from psycopg.rows import dict_row

    with _pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            return cur.execute(sql, params).fetchone()


def _ledger_sum(cid: str) -> int:
    return int(
        _one(
            "SELECT COALESCE(sum(amount_micros), 0) AS total FROM ledger_transactions"
            " WHERE customer_id = %s",
            (cid,),
        )["total"]
    )


def _balance(cid: str) -> int:
    return int(
        _one("SELECT balance_micros FROM wallets WHERE customer_id = %s", (cid,))["balance_micros"]
    )


def _ledger_rows(cid: str) -> int:
    return int(
        _one("SELECT count(*) AS n FROM ledger_transactions WHERE customer_id = %s", (cid,))["n"]
    )


def _notices(cid: str, kind: str) -> list[dict]:
    from psycopg.rows import dict_row

    with _pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                "SELECT notice_id, amount_micros, description FROM payment_notices"
                " WHERE customer_id = %s AND kind = %s",
                (cid, kind),
            ).fetchall()


def _alerts(cid: str, kind: str) -> int:
    return int(
        _one(
            "SELECT count(*) AS n FROM ops_alerts WHERE alertname = %s AND labels->>'customer_id' = %s",
            (kind, cid),
        )["n"]
    )


def test_each_notice_is_recorded_once_and_the_balance_stays_put(customer):
    before = _balance(customer)
    ledger_rows = _ledger_rows(customer)
    for kind in sorted(NOTICE_KINDS):
        key = f"{kind}:{customer}"
        first = record_payment_notice(
            customer_id=customer,
            kind=kind,
            amount_micros=10_000_000,
            idempotency_key=key,
            description=f"{kind} for {customer}",
        )
        second = record_payment_notice(
            customer_id=customer,
            kind=kind,
            amount_micros=10_000_000,
            idempotency_key=key,
            description=f"{kind} for {customer}",
        )
        assert first["recorded"] is True and first["dedup"] is False
        assert second["dedup"] is True and second["notice_id"] == first["notice_id"]
        notices = _notices(customer, kind)
        assert len(notices) == 1
        assert notices[0]["notice_id"] == first["notice_id"]
        assert notices[0]["amount_micros"] == 10_000_000
        assert _alerts(customer, kind) == 1
    assert _balance(customer) == before
    # A notice is not a ledger transaction, so the ledger still sums to the balance.
    assert _ledger_rows(customer) == ledger_rows
    assert _ledger_sum(customer) == _balance(customer)


def test_a_redelivered_stripe_dispute_and_paypal_reversal_are_recorded_once(customer, monkeypatch):
    from stripe_connect import StripeConnectManager

    before = _balance(customer)
    ledger_rows = _ledger_rows(customer)
    manager = StripeConnectManager()
    dispute = {
        "id": "dp_notice",
        "amount": 2500,
        "metadata": {"customer_id": customer},
        "created": 1_700_000_000,
    }
    manager._dispatch_event("charge.dispute.created", dispute, f"evt_{customer}_dispute")
    manager._dispatch_event("charge.dispute.created", dispute, f"evt_{customer}_dispute")
    disputes = _notices(customer, "dispute_created")
    assert [n["amount_micros"] for n in disputes] == [25_000_000]
    assert _alerts(customer, "dispute_created") == 1

    import routes.billing as billing_routes

    monkeypatch.setattr(billing_routes, "_paypal_is_our_customer", lambda _cid: True)
    event = {"id": f"WH-{customer}-rev", "create_time": "2026-01-02T03:04:05Z"}
    resource = {
        "id": "CAP-1",
        "custom_id": customer,
        "amount": {"value": "12.50", "currency_code": "CAD"},
    }
    billing_routes._paypal_record_money_notice("PAYMENT.CAPTURE.REVERSED", event, resource)
    billing_routes._paypal_record_money_notice("PAYMENT.CAPTURE.REVERSED", event, resource)
    reversals = _notices(customer, "paypal_reversal")
    assert [n["amount_micros"] for n in reversals] == [12_500_000]
    assert _balance(customer) == before
    assert _ledger_rows(customer) == ledger_rows
    assert _ledger_sum(customer) == _balance(customer)
