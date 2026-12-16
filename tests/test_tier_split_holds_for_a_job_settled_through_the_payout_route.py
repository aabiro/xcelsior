"""A job settled on its own takes the same cut its balance accrual would.

``provider_settlement.prepare_settlement`` settles one job, for the Stripe
transfer, the PayPal order or the Wise queue. It once took the flat base cut
whatever the charge's own cut was, so a provider inside a stored 0% window
paid the full rate. It now takes each charge's cut from ``provider_payouts``,
as the accrual does: the one take rate at every ladder tier. ``POST /api/providers/{id}/payout``
that reached it is retired (410); provider money leaves through the balance.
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
def test_a_veteran_settled_job_by_job_keeps_80_percent(world, rail):
    me, _host, job = _job(world, "veteran")
    row = _settle(job, me["provider_id"], rail)
    assert row["platform_cut_bps"] == 2000
    assert row["total_micros"] == CHARGE_MICROS
    assert row["provider_share_micros"] == CHARGE_MICROS * 80 // 100


@pytest.mark.needs_db
@pytest.mark.parametrize("rail", RAILS)
def test_a_new_provider_settled_job_by_job_keeps_everything(world, monkeypatch, rail):
    me, _host, job = _job(world, None)
    world.intro_window(me, world.now - 10 * DAY)
    row = _settle(job, me["provider_id"], rail)
    assert row["platform_cut_bps"] == 0
    assert row["provider_share_micros"] == CHARGE_MICROS


@pytest.mark.needs_db
def test_an_operator_settled_job_by_job_pays_the_base_cut(world):
    me, _host, job = _job(world, None)
    row = _settle(job, me["provider_id"], "wise")
    assert row["platform_cut_bps"] == 2000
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


def test_no_payout_path_passes_its_own_flat_cut():
    """The rails that settle one job reach the default, so the tier cut is theirs too."""
    for rel in ("billing/stripe_connect.py", "billing/paypal_connect.py"):
        calls = _settlement_calls(rel)
        assert calls, rel
        for call in calls:
            assert "cut_bps" not in {k.arg for k in call.keywords}, rel
