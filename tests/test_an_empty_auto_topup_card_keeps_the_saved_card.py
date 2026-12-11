"""Configuring auto top-up without a card does not erase the saved one.

A new plausible id replaces it. An id that could not be a card is refused.
"""

from __future__ import annotations

import uuid

import pytest

from billing import BillingEngine

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _c:
        _c.execute("SELECT stripe_payment_method_id FROM wallets LIMIT 0")
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"no pg pool: {_e}")
    _pool = None

SAVED = "pm_savedcard1234"
REPLACEMENT = "pm_newcard56789"


@pytest.fixture
def customer():
    cid = f"card-{uuid.uuid4().hex[:12]}"
    engine = BillingEngine()
    engine.get_wallet(cid)
    engine.configure_auto_topup(cid, True, 25, 5, SAVED)
    yield cid, engine
    if _pool is None:
        return
    with _pool.connection() as conn:
        conn.execute("DELETE FROM wallets WHERE customer_id = %s", (cid,))
        conn.commit()


def _card(cid: str) -> str:
    from psycopg.rows import dict_row

    with _pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            row = cur.execute(
                "SELECT stripe_payment_method_id FROM wallets WHERE customer_id = %s",
                (cid,),
            ).fetchone()
    return row["stripe_payment_method_id"]


def test_an_empty_payment_method_keeps_the_saved_card(customer):
    cid, engine = customer
    engine.configure_auto_topup(cid, True, 40, 8, "")
    assert _card(cid) == SAVED


def test_a_new_plausible_id_replaces_the_saved_card(customer):
    cid, engine = customer
    engine.configure_auto_topup(cid, True, 40, 8, REPLACEMENT)
    assert _card(cid) == REPLACEMENT


def test_an_implausible_payment_method_is_refused(customer):
    cid, engine = customer
    with pytest.raises(ValueError):
        engine.configure_auto_topup(cid, True, 40, 8, "pm_x")
    assert _card(cid) == SAVED
