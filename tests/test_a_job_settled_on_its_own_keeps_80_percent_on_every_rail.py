"""A job settled on its own keeps 80% for its host on every rail, as its accrual would.

``provider_settlement.prepare_settlement`` settles one job, for the Stripe
transfer, the PayPal order or the Wise queue. It splits the job at the take
rate, the same one the balance accrual uses: 20% for every host at every
ladder tier, so the host keeps 80%. ``POST /api/providers/{id}/payout`` that
reached it is retired (410); provider money leaves through the balance.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import ast
import time
from pathlib import Path

import pytest
from psycopg.rows import dict_row

import scheduler
from provider_settlement import prepare_settlement
from tests._track_record_world import CHARGE_MICROS, DAY, World, pool

ROOT = Path(__file__).resolve().parents[1]
RAILS = ("stripe", "paypal", "wise")


@pytest.fixture
def world(monkeypatch):
    monkeypatch.delenv("XCELSIOR_PLATFORM_CUT", raising=False)
    w = World(time.time())
    yield w
    w.cleanup()


def _job(w: World, tier: str | None) -> tuple[dict, str, str]:
    me = w.person()
    w.provider_account(me)
    host = w.host(me, admitted_days_ago=200)
    w.tier(me, "operator", w.now - 200 * DAY, reason="admitted")
    if tier:
        w.tier(me, tier, w.now - 30 * DAY)
    job = w.job(host, w.renter(), start=w.now - 2 * DAY, seconds=3600, charge="paid")
    return me, host, job


def _settle(job_id: str, provider_id: str, rail: str) -> dict:
    with pool().connection() as conn:
        conn.row_factory = dict_row
        row = prepare_settlement(conn, job_id=job_id, provider_id=provider_id, rail=rail)
        conn.commit()
    return row


@pytest.mark.needs_db
@pytest.mark.parametrize("rail", RAILS)
@pytest.mark.parametrize("tier", [None, "veteran", "zenith"])
def test_a_job_settled_on_its_own_keeps_80_percent_at_every_tier(world, rail, tier):
    me, _host, job = _job(world, tier)
    row = _settle(job, me["provider_id"], rail)
    assert row["platform_cut_bps"] == 2000
    assert row["total_micros"] == CHARGE_MICROS
    assert row["provider_share_micros"] == CHARGE_MICROS * 80 // 100


def _settlement_calls(rel: str) -> list[ast.Call]:
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (getattr(node.func, "id", None) or getattr(node.func, "attr", None))
        == "prepare_settlement"
    ]


def test_the_retired_payout_route_settles_nothing():
    assert _settlement_calls("api/routes/providers.py") == []


def test_no_payout_path_passes_a_cut_of_its_own():
    """The rails that settle one job take the take rate, the one every host pays."""
    for rel in ("billing/stripe_connect.py", "billing/paypal_connect.py"):
        calls = _settlement_calls(rel)
        assert calls, rel
        for call in calls:
            assert "cut_bps" not in {k.arg for k in call.keywords}, rel
