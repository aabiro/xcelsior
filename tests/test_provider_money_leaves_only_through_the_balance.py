"""Provider money leaves only through the balance and its withdrawals.

``POST /api/providers/{id}/payout`` once settled one job and paid it at once,
by an instant Stripe transfer, a PayPal order or a queued Wise payout, with
only the ``providers:write`` scope. It skipped everything the balance checks:
the provider's own job (held for review), a job paid only with credit no
payment stood behind (not revenue), the first-withdrawal hold, the review
ceiling and a person at the dashboard. The route now answers 410 and moves no
money, and the per-job settlement left for internal use pays nothing the
balance accrual would hold or refuse, on any rail, through the same decision.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import time

import pytest
from fastapi.testclient import TestClient
from psycopg.rows import dict_row

import provider_payouts as payouts
import scheduler
from provider_settlement import SettlementNotEligible, prepare_settlement
from tests._track_record_world import DAY, World, pool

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


def _settle(job_id: str, provider_id: str, rail: str) -> dict:
    with pool().connection() as conn:
        conn.row_factory = dict_row
        row = prepare_settlement(conn, job_id=job_id, provider_id=provider_id, rail=rail)
        conn.commit()
    return dict(row)


def _splits(w: World, job_id: str) -> list[dict]:
    return w.sql("SELECT * FROM payout_splits WHERE job_id = %s", (job_id,))


@pytest.mark.parametrize("rail", RAILS)
def test_the_per_job_payout_route_answers_410_and_moves_no_money(world, monkeypatch, rail):
    import paypal_connect
    import provider_settlement
    import routes.providers as routes_providers
    import stripe_connect
    from api import app

    me, host = _owner(world)
    job = _job(world, host, world.renter())  # a job the balance would pay
    key = {"user_id": me["user_id"], "auth_type": "api_key", "scopes": ["providers:write"]}
    monkeypatch.setattr(routes_providers, "_require_provider_access", lambda _r, _p: key)

    def moved(*_a, **_k):
        pytest.fail("the retired route reached a money path")

    monkeypatch.setattr(provider_settlement, "prepare_settlement", moved)
    monkeypatch.setattr(stripe_connect.StripeConnectManager, "split_payout", moved)
    monkeypatch.setattr(paypal_connect.PayPalConnectManager, "create_marketplace_order", moved)

    response = TestClient(app).post(
        f"/api/providers/{me['provider_id']}/payout",
        params={"job_id": job, "payment_rail": rail},
    )

    assert response.status_code == 410, response.text
    assert "per_job_payout_retired" in response.text
    assert f"/api/providers/{me['provider_id']}/withdrawals" in response.text
    assert _splits(world, job) == []


@pytest.mark.parametrize("rail", RAILS)
def test_the_per_job_settlement_refuses_the_provider_s_own_job_as_the_balance_holds_it(world, rail):
    me, host = _owner(world)
    own = me["customer_id"]
    accrued, settled = _job(world, host, own), _job(world, host, own)

    assert payouts.accrue_earnings(job_id=accrued).get("held") == 1
    [held] = _splits(world, accrued)
    assert (held["settlement_status"], held["settlement_error"]) == (
        "manual_review",
        "hold:own_job",
    )

    with pytest.raises(SettlementNotEligible) as refused:
        _settle(settled, me["provider_id"], rail)
    assert refused.value.reason == "hold:own_job"
    assert _splits(world, settled) == []


@pytest.mark.parametrize("rail", RAILS)
def test_the_per_job_settlement_refuses_a_job_bought_with_free_credit(world, rail):
    me, host = _owner(world)
    renter = world.renter()
    accrued, settled = _job(world, host, renter, "free"), _job(world, host, renter, "free")

    assert payouts.accrue_earnings(job_id=accrued).get("not_revenue") == 1

    with pytest.raises(SettlementNotEligible) as refused:
        _settle(settled, me["provider_id"], rail)
    assert refused.value.reason == "not_revenue:free_credit"
    assert _splits(world, settled) == []


@pytest.mark.parametrize("rail", RAILS)
def test_the_per_job_settlement_refuses_xcelsior_s_own_work_on_its_own_machine(world, rail):
    me, host = _owner(world, admin=True)
    staff = world.person(admin=True)["customer_id"]
    settled = _job(world, host, staff)

    with pytest.raises(SettlementNotEligible) as refused:
        _settle(settled, me["provider_id"], rail)
    assert refused.value.reason == "not_revenue:internal"
    assert _splits(world, settled) == []


@pytest.mark.parametrize("rail", RAILS)
def test_the_per_job_settlement_still_settles_a_renter_s_paid_job(world, rail):
    me, host = _owner(world)
    job = _job(world, host, world.renter())

    row = _settle(job, me["provider_id"], rail)

    assert (row["payment_rail"], row["settlement_status"]) == (rail, "queued")
    assert row["platform_share_micros"] == 150_000
