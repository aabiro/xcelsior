"""A reversed Stripe transfer holds the host's share, once, until an admin pays or forfeits it."""

from __future__ import annotations

import time
import uuid

import pytest
from psycopg.rows import dict_row

from stripe_connect import StripeConnectManager

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _c:
        _c.execute("SELECT 1 FROM payout_splits LIMIT 0")
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"no pg pool: {_e}")
    _pool = None


def _earnings(provider_id: str) -> int:
    with _pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            row = cur.execute(
                """SELECT COALESCE(SUM(provider_share_micros), 0) AS n
                     FROM payout_splits
                    WHERE provider_id = %s AND payment_rail = 'balance'
                      AND settlement_status = 'queued' AND withdrawal_id IS NULL""",
                (provider_id,),
            ).fetchone()
    return int(row["n"])


@pytest.fixture
def paid_split():
    tag = uuid.uuid4().hex[:10]
    provider = f"rev-{tag}"
    job = f"job-rev-{tag}"
    transfer = f"tr_{tag}"
    now = time.time()
    with _pool.connection() as conn:
        conn.execute(
            """INSERT INTO provider_accounts
                 (provider_id, provider_type, stripe_account_id, status, email,
                  legal_name, country, province, created_at, default_currency)
               VALUES (%s, 'individual', '', 'active', %s, 'Rev', 'CA', 'ON', %s, 'cad')""",
            (provider, f"{provider}@example.test", now),
        )
        conn.execute(
            """INSERT INTO payout_splits
                 (job_id, provider_id, customer_id, currency, payment_rail,
                  settlement_status, source_total_micros, total_micros,
                  provider_share_micros, platform_share_micros, gst_hst_micros,
                  rounding_adjustment_micros, platform_cut_bps, tax_rate_bps,
                  settlement_key, rail_idempotency_key, tenant_id, created_at,
                  stripe_transfer_id, withdrawal_id)
               VALUES (%s, %s, %s, 'CAD', 'balance', 'paid', 10000000, 10000000,
                       8500000, 1500000, 0, 0, 1500, 0, %s, %s, %s, to_timestamp(%s),
                       %s, 1)""",
            (
                job,
                provider,
                provider,
                f"key:{job}",
                f"rail:{job}",
                provider,
                now,
                transfer,
            ),
        )
        conn.commit()
    yield provider, transfer
    with _pool.connection() as conn:
        conn.execute("DELETE FROM payout_splits WHERE provider_id = %s", (provider,))
        conn.execute("DELETE FROM provider_accounts WHERE provider_id = %s", (provider,))
        conn.commit()


def _held(provider_id: str) -> list[dict]:
    from provider_payouts import list_held_earnings

    return [row for row in list_held_earnings(limit=500) if row["provider_id"] == provider_id]


def test_a_reversed_transfer_holds_the_share_once_until_an_admin_decides(paid_split):
    provider, transfer = paid_split
    assert _earnings(provider) == 0
    mgr = StripeConnectManager()
    mgr._handle_transfer_reversed({"id": transfer, "amount_reversed": 850, "metadata": {}})
    # Only the platform reverses a transfer. The share is kept, not zeroed,
    # and it is not withdrawable again until an admin says so.
    assert _earnings(provider) == 0
    held = _held(provider)
    assert len(held) == 1
    mgr._handle_transfer_reversed({"id": transfer, "amount_reversed": 850, "metadata": {}})
    assert len(_held(provider)) == 1
    assert _earnings(provider) == 0

    from provider_payouts import resolve_held_earning

    assert resolve_held_earning(held[0]["job_id"], pay=True, actor="test-admin") == 1
    assert _earnings(provider) == 8_500_000
