"""Provider money leaves only through the balance and its withdrawals.

``POST /api/providers/{id}/payout`` once settled one job and paid it at once,
by an instant Stripe transfer, a PayPal order or a queued Wise payout, with
only the ``providers:write`` scope. It skipped everything the balance checks:
the provider's own job (held for review), a job paid only with credit no
payment stood behind (not revenue), the first-withdrawal hold, the review
ceiling and a person at the dashboard. The route answers 410 and moves no
money, and the per-job settlement it called, with its Stripe transfer and PayPal
order, is deleted (Phase 6): nothing is left that could pay one job by itself.
``tests/test_names_the_cutover_deleted_stay_deleted.py`` keeps those names out
of the tree.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import time

import pytest
from fastapi.testclient import TestClient

import scheduler
from tests._track_record_world import DAY, World

pytestmark = pytest.mark.needs_db

RAILS = ["stripe", "paypal", "wise"]


@pytest.fixture
def world(monkeypatch):
    monkeypatch.setenv("XCELSIOR_PLATFORM_CUT", "0.15")
    monkeypatch.setattr(scheduler, "load_marketplace", lambda: [])
    w = World(time.time())
    yield w
    w.cleanup()


def _owner(w: World, *, admin: bool = False):
    me = w.person(admin=admin)
    w.provider_account(me)
    host = w.host(me, admitted_days_ago=200)
    w.tier(me, "operator", w.now - 200 * DAY, reason="admitted")
    return me, host


def _job(w: World, host: str, renter: str, charge: str = "paid") -> str:
    return w.job(host, renter, start=w.now - 2 * DAY, seconds=3600, charge=charge)


def _splits(w: World, job_id: str) -> list[dict]:
    return w.sql("SELECT * FROM payout_splits WHERE job_id = %s", (job_id,))


@pytest.mark.parametrize("rail", RAILS)
def test_the_per_job_payout_route_answers_410_and_moves_no_money(world, monkeypatch, rail):
    import provider_payouts
    import routes.providers as routes_providers
    from api import app

    me, host = _owner(world)
    job = _job(world, host, world.renter())  # a job the balance would pay
    key = {"user_id": me["user_id"], "auth_type": "api_key", "scopes": ["providers:write"]}
    monkeypatch.setattr(routes_providers, "_require_provider_access", lambda _r, _p: key)

    def moved(*_a, **_k):
        pytest.fail("the retired route reached a money path")

    monkeypatch.setattr(provider_payouts, "request_withdrawal", moved)
    monkeypatch.setattr(provider_payouts, "_accrue_job", moved)

    response = TestClient(app).post(
        f"/api/providers/{me['provider_id']}/payout",
        params={"job_id": job, "payment_rail": rail},
    )

    assert response.status_code == 410, response.text
    assert "per_job_payout_retired" in response.text
    assert f"/api/providers/{me['provider_id']}/withdrawals" in response.text
    assert _splits(world, job) == []
