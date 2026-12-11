"""A launch that does not start leaves no active wallet hold.

The concurrency cap, a volume the caller cannot attach, and a host that
rejects spot are all checked after the launch hold is placed. Each refusal
must release that hold, so the customer's active holds are unchanged.
"""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _c:
        _c.execute("SELECT 1").fetchone()
        _has_holds = (
            _c.execute("SELECT to_regclass('public.wallet_holds')").fetchone()[0] is not None
        )
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"no pg pool: {_e}")
    _pool = None
else:
    if not _has_holds:  # pragma: no cover
        pytestmark = pytest.mark.skip("wallet_holds missing — run alembic upgrade head")


@pytest.fixture
def cleanup():
    ids = {"customers": []}
    yield ids
    if _pool is None:
        return
    with _pool.connection() as conn:
        for cid in ids["customers"]:
            conn.execute("DELETE FROM wallet_holds WHERE customer_id=%s", (cid,))
            conn.execute("DELETE FROM wallet_transactions WHERE customer_id=%s", (cid,))
            conn.execute("DELETE FROM wallets WHERE customer_id=%s", (cid,))
        conn.commit()


def _customer(cleanup) -> str:
    cid = f"launch-hold-{uuid.uuid4().hex[:10]}"
    cleanup["customers"].append(cid)
    return cid


def _quote(*_a, **_k):
    return {
        "stripe_price_id": "price_test",
        "gpu_exclusive_price_id": None,
        "queue_bid_units": 0,
        "queue_bid_price_id": None,
        "total_per_hour_cad": 0.20,
        "tier": "standard",
    }


def _held_cad(customer_id: str) -> float:
    from billing import BillingEngine

    return float(BillingEngine().get_wallet(customer_id)["held_cad"])


def _launch(monkeypatch, customer_id: str, **job_fields):
    from routes.instances import JobIn, api_submit_instance

    monkeypatch.setattr("service_tier_pricing.quote_tier", _quote)
    monkeypatch.setattr("security.probe_image_exists", lambda _image: None)
    monkeypatch.setattr(
        "routes.instances._require_auth",
        lambda _request: {
            "user_id": customer_id,
            "customer_id": customer_id,
            "email": f"{customer_id}@example.com",
            "role": "user",
            "auth_type": "session",
            "session_type": "browser",
        },
    )
    monkeypatch.setattr("routes.instances._require_scope", lambda _user, _scope: None)
    monkeypatch.setattr("routes.instances._require_team_instance_write", lambda _user: None)
    monkeypatch.setattr(
        "routes.instances.submit_job",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("refused launch must not submit")),
    )

    from billing import BillingEngine

    BillingEngine().deposit(customer_id, 20.0, description="seed")
    before = _held_cad(customer_id)
    job = JobIn(name="refused-launch", gpu_model="RTX 4090", **job_fields)
    with pytest.raises(HTTPException) as exc:
        api_submit_instance(job, MagicMock())
    return exc.value, before


def test_a_launch_refused_for_the_concurrency_cap_leaves_no_active_hold(cleanup, monkeypatch):
    cid = _customer(cleanup)
    monkeypatch.setattr("routes.instances._count_active_instances", lambda _customer: 10_000)
    exc, before = _launch(monkeypatch, cid)
    assert exc.status_code == 429
    assert _held_cad(cid) == pytest.approx(before)


def test_a_launch_refused_for_a_missing_volume_leaves_no_active_hold(cleanup, monkeypatch):
    cid = _customer(cleanup)
    exc, before = _launch(monkeypatch, cid, volume_ids=[f"vol-missing-{uuid.uuid4().hex[:8]}"])
    assert exc.status_code == 404
    assert _held_cad(cid) == pytest.approx(before)


def test_a_launch_refused_because_the_host_rejects_spot_leaves_no_active_hold(cleanup, monkeypatch):
    cid = _customer(cleanup)
    host_id = f"host-{uuid.uuid4().hex[:8]}"
    host = {
        "host_id": host_id,
        "status": "active",
        "gpu_model": "RTX 4090",
        "spot_enabled": False,
    }
    monkeypatch.setattr("routes.instances.list_hosts", lambda active_only=False: [host])
    monkeypatch.setattr("scheduler.host_can_run_egress", lambda _host, _job: True)
    exc, before = _launch(
        monkeypatch,
        cid,
        pricing_mode="spot",
        host_id=host_id,
        image="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime",
    )
    assert exc.status_code == 409
    assert "spot" in str(exc.detail).lower()
    assert _held_cad(cid) == pytest.approx(before)
