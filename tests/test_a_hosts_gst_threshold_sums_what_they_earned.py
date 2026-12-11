"""A host's GST/HST threshold sums earnings from the last four quarters.

The figure is the host's share on payout splits, not the payout ledger,
which the live payout path does not write. The response keeps both names
the earnings page already reads.
"""

from __future__ import annotations

import time
import uuid

import pytest

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _c:
        _c.execute("SELECT provider_share_micros FROM payout_splits LIMIT 0")
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"no pg pool: {_e}")
    _pool = None


def _split(provider_id: str, micros: int, *, when: float) -> None:
    job = f"gst-{uuid.uuid4().hex[:10]}"
    with _pool.connection() as conn:
        conn.execute(
            """INSERT INTO payout_splits
                 (job_id, provider_id, customer_id, currency, payment_rail,
                  settlement_status, source_total_micros, total_micros,
                  provider_share_micros, platform_share_micros, gst_hst_micros,
                  rounding_adjustment_micros, platform_cut_bps, tax_rate_bps,
                  settlement_key, rail_idempotency_key, tenant_id, created_at)
               VALUES (%s, %s, %s, 'CAD', 'balance', 'queued', %s, %s, %s, 0, 0,
                       0, 0, 0, %s, %s, %s, to_timestamp(%s))""",
            (
                job,
                provider_id,
                provider_id,
                micros,
                micros,
                micros,
                f"gst-key:{job}",
                f"gst-rail:{job}",
                provider_id,
                when,
            ),
        )
        conn.commit()


def _status(provider_id: str, monkeypatch) -> dict:
    import routes.providers as providers
    from routes.compliance import api_provider_gst_threshold

    monkeypatch.setattr(providers, "_require_provider_access", lambda *_a, **_k: {})
    return api_provider_gst_threshold(provider_id, object())


@pytest.fixture
def provider():
    pid = f"gst-{uuid.uuid4().hex[:10]}"
    yield pid
    if _pool is None:
        return
    with _pool.connection() as conn:
        conn.execute("DELETE FROM payout_splits WHERE provider_id = %s", (pid,))
        conn.execute("DELETE FROM payout_ledger WHERE provider_id = %s", (pid,))
        conn.commit()


def test_thirty_one_thousand_over_four_quarters_must_register(provider, monkeypatch):
    _split(provider, 31_000_000_000, when=time.time())
    body = _status(provider, monkeypatch)
    assert body["must_register"] is True
    assert body["must_register_gst"] is True
    assert body["total_revenue_cad"] == pytest.approx(31_000)
    assert body["total_payouts_cad"] == pytest.approx(31_000)


def test_ten_thousand_does_not_register_and_the_ledger_is_not_the_source(provider, monkeypatch):
    _split(provider, 10_000_000_000, when=time.time())
    _split(provider, 50_000_000_000, when=time.time() - 800 * 86400)
    with _pool.connection() as conn:
        conn.execute(
            """INSERT INTO payout_ledger
                 (payout_id, provider_id, provider_payout_micros, created_at)
               VALUES (%s, %s, %s, %s)""",
            (f"pay-{provider}", provider, 50_000_000_000, time.time()),
        )
        conn.commit()
    body = _status(provider, monkeypatch)
    assert body["must_register"] is False
    assert body["must_register_gst"] is False
    assert body["total_revenue_cad"] == pytest.approx(10_000)
    assert body["total_payouts_cad"] == pytest.approx(10_000)
