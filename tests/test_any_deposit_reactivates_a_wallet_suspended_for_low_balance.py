"""Any credit that lifts a low-balance suspension reactivates the wallet.

A wallet held for fraud or by an admin stays suspended. A suspension from
before the reason was stored counts as low balance only when the balance
was at or below zero.
"""

from __future__ import annotations

import uuid

import pytest

from billing import BillingEngine

from tests._ledger import charge, fund, unique_customer

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _c:
        _c.execute("SELECT suspension_reason FROM wallets LIMIT 0")
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"suspension_reason unavailable: {_e}")
    _pool = None


@pytest.fixture
def wallet():
    cid = unique_customer("react")
    engine = BillingEngine()
    engine.get_wallet(cid)
    yield cid, engine


def _suspend(cid: str, *, reason: str | None, balance_micros: int = 0) -> None:
    """Suspend the wallet with ``balance_micros`` in it.

    The balance is generated from the ledger, so the test spends or adds the
    difference through it rather than writing a number.
    """
    with _pool.connection() as conn:
        current = int(
            conn.execute(
                "SELECT balance_micros FROM wallets WHERE customer_id = %s", (cid,)
            ).fetchone()[0]
        )
        if current > balance_micros:
            charge(conn, cid, current - balance_micros, job_id=f"spend-{uuid.uuid4().hex[:8]}")
        elif current < balance_micros:
            fund(conn, cid, balance_micros - current, kind="unfunded")
        conn.execute(
            "UPDATE wallets SET status = 'suspended', suspension_reason = %s WHERE customer_id = %s",
            (reason, cid),
        )
        conn.commit()


def _status(cid: str) -> str:
    from psycopg.rows import dict_row

    with _pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            row = cur.execute(
                "SELECT status FROM wallets WHERE customer_id = %s", (cid,)
            ).fetchone()
    return row["status"]


def test_paypal_lightning_and_bitcoin_deposits_reactivate_a_low_balance_wallet(wallet, monkeypatch):
    cid, engine = wallet
    import routes.billing as billing_routes
    from lightning import credit_idempotency_key

    monkeypatch.setattr(billing_routes, "_paypal_is_our_customer", lambda _cid: True)

    _suspend(cid, reason="low_balance")
    billing_routes._paypal_credit_capture(cid, f"ord-{cid}", 10.0, "cap-1")
    assert _status(cid) == "active"

    _suspend(cid, reason="low_balance", balance_micros=0)
    engine.deposit(
        cid,
        4.0,
        f"Lightning deposit ln-{cid}",
        idempotency_key=credit_idempotency_key(f"ln-{cid}"),
    )
    assert _status(cid) == "active"

    _suspend(cid, reason="low_balance", balance_micros=0)
    engine.deposit(
        cid,
        8.0,
        f"Bitcoin deposit btc-{cid}",
        idempotency_key=f"btc-deposit:btc-{cid}",
    )
    assert _status(cid) == "active"


def test_an_admin_credit_and_an_sla_credit_reactivate_a_low_balance_wallet(wallet):
    cid, engine = wallet
    _suspend(cid, reason="low_balance")
    engine.grant_credit(cid, 3.0, "Admin credit", idempotency_key=f"admin-{cid}", kind="unfunded")
    assert _status(cid) == "active"

    _suspend(cid, reason="low_balance", balance_micros=0)
    engine.grant_credit(
        cid,
        1.5,
        f"SLA credit {cid}",
        idempotency_key=f"sla:host:{cid}",
        kind="platform",
    )
    assert _status(cid) == "active"


def test_an_admin_hold_stays_suspended_after_a_deposit(wallet):
    cid, engine = wallet
    _suspend(cid, reason="admin", balance_micros=0)
    engine.deposit(cid, 20.0, "top-up", idempotency_key=f"hold-{cid}")
    assert _status(cid) == "suspended"
    assert engine.reactivate_wallet(cid)["status"] == "suspended"


def test_an_unrecorded_suspension_reactivates_only_from_zero(wallet):
    cid, engine = wallet
    _suspend(cid, reason=None, balance_micros=0)
    engine.deposit(cid, 2.0, "top-up", idempotency_key=f"zero-{cid}")
    assert _status(cid) == "active"

    _suspend(cid, reason=None, balance_micros=5_000_000)
    engine.deposit(cid, 1.0, "top-up", idempotency_key=f"pos-{cid}")
    assert _status(cid) == "suspended"
