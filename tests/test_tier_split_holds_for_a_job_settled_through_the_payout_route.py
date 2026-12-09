"""A job settled on its own takes the same cut its balance accrual would.

``POST /api/providers/{id}/payout`` settles one job through
``provider_settlement.prepare_settlement``, from the Stripe instant transfer,
the PayPal order or the Wise queue. That path took the flat base cut for every
host, so a veteran settled there kept 85% instead of 87%, and a new provider
inside its 0% window paid 15%. It now takes the cut from
``provider_payouts.settlement_cut_bps``, as the accrual does.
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
    monkeypatch.setenv("XCELSIOR_PLATFORM_CUT", "0.15")
    # No marketplace listing unless a test lists one, so the 0% window is the test's choice.
    monkeypatch.setattr(scheduler, "load_marketplace", lambda: [])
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
def test_a_veteran_settled_job_by_job_keeps_87_percent(world, rail):
    me, _host, job = _job(world, "veteran")
    row = _settle(job, me["provider_id"], rail)
    assert row["platform_cut_bps"] == 1300
    assert row["total_micros"] == CHARGE_MICROS
    assert row["provider_share_micros"] == CHARGE_MICROS * 87 // 100


@pytest.mark.needs_db
@pytest.mark.parametrize("rail", RAILS)
def test_a_new_provider_settled_job_by_job_keeps_everything(world, monkeypatch, rail):
    me, host, job = _job(world, None)
    monkeypatch.setattr(
        scheduler,
        "load_marketplace",
        lambda: [{"host_id": host, "listed_at": world.now - 10 * DAY}],
    )
    row = _settle(job, me["provider_id"], rail)
    assert row["platform_cut_bps"] == 0
    assert row["provider_share_micros"] == CHARGE_MICROS


@pytest.mark.needs_db
def test_an_operator_settled_job_by_job_pays_the_base_cut(world):
    me, _host, job = _job(world, None)
    row = _settle(job, me["provider_id"], "wise")
    assert row["platform_cut_bps"] == 1500
    assert row["provider_share_micros"] == CHARGE_MICROS * 85 // 100


def test_no_payout_path_passes_its_own_flat_cut():
    """The route's three rails reach the default, so the tier cut is theirs too."""
    callers = {
        "billing/stripe_connect.py": 0,
        "billing/paypal_connect.py": 0,
        "api/routes/providers.py": 0,
    }
    for rel in callers:
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name != "prepare_settlement":
                continue
            callers[rel] += 1
            assert "cut_bps" not in {k.arg for k in node.keywords}, rel
    assert all(callers.values()), callers
