"""A launch that does not start leaves no active wallet hold.

The concurrency cap and a volume the caller cannot attach are checked after
the launch hold is placed. Each refusal must release that hold, so the
customer's active holds are unchanged. A spot launch is refused before any
hold is placed.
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
        conn.commit()


def _customer(cleanup) -> str:
    cid = f"launch-hold-{uuid.uuid4().hex[:10]}"
    cleanup["customers"].append(cid)
    return cid


def _quote(*_a, **_k):
    return {
        "unit_amount_micros": 200_000,
        "total_rate_micros": 200_000,
        "gpu_type_id": 1,
        "total_per_hour_cad": 0.20,
        "whole_machine": False,
    }


def _held_cad(customer_id: str) -> float:
    from billing import BillingEngine

    return float(BillingEngine().get_wallet(customer_id)["held_cad"])


def _launch(monkeypatch, customer_id: str, **job_fields):
    from routes.instances import JobIn, api_submit_instance

    monkeypatch.setattr("rate_quote.quote_rate", _quote)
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


def test_a_spot_launch_is_refused_before_it_can_hold_anything(cleanup):
    from pydantic import ValidationError
    from routes.instances import JobIn

    cid = _customer(cleanup)
    before = _held_cad(cid)
    with pytest.raises(ValidationError, match="no host and no other customer can take its GPU"):
        JobIn(name="spot-launch", gpu_model="RTX 4090", pricing_mode="spot")
    assert _held_cad(cid) == pytest.approx(before)
