"""Each charge of a job pays the platform cut in force when that charge was made.

An instance is billed in periods, so one job can be charged inside the new
provider's 0% window and after it, or before and after a change of ladder
tier. The split once took one cut for the whole job, the cut at its last
charge: $1 charged at 0% and $1 at 15% took $0.30 where $0.15 was owed, and $1
charged while elite and $1 after a demotion took $0.26 where $0.23 was owed.
The balance accrual and the internal per-job settlement take the same cuts.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import time

import pytest
from psycopg.rows import dict_row

import provider_payouts as payouts
import scheduler
from provider_settlement import prepare_settlement, split_charges, split_source_micros
from tests._track_record_world import CHARGE_MICROS, DAY, World, pool

pytestmark = pytest.mark.needs_db


@pytest.fixture
def world(monkeypatch):
    monkeypatch.setenv("XCELSIOR_PLATFORM_CUT", "0.15")
    monkeypatch.setattr(scheduler, "load_marketplace", lambda: [])
    w = World(time.time())
    yield w
    w.cleanup()


def _owner(w: World):
    me = w.person()
    w.provider_account(me)
    host = w.host(me, admitted_days_ago=200)
    w.tier(me, "operator", w.now - 200 * DAY, reason="admitted")
    return me, host


def _job_charged(w: World, host: str, renter: str, *charged_days_ago: float) -> str:
    """A job billed $1 at each of ``charged_days_ago``; the meter covers every charge."""
    job = w.job(host, renter, start=w.now - 10 * DAY, seconds=9 * DAY)
    w.sql(
        """INSERT INTO wallet_transactions (tx_id, customer_id, tx_type, amount_micros,
               balance_after_micros, description, idempotency_key, created_at)
           VALUES (%s, %s, 'deposit', 10000000, 0, 'card', %s, %s)""",
        (f"tx-{job}-dep", renter, f"stripe:evt_{job}", w.now - 11 * DAY),
    )
    w.customers.append(renter)
    for n, ago in enumerate(charged_days_ago):
        _charge(w, job, renter, w.now - ago * DAY, n)
    return job


def _charge(w: World, job: str, renter: str, at: float, n: int) -> None:
    w.sql(
        """INSERT INTO wallet_transactions (tx_id, customer_id, tx_type, amount_micros,
               balance_after_micros, description, job_id, created_at)
           VALUES (%s, %s, 'charge', %s, 0, 'period', %s, %s)""",
        (f"tx-{job}-chg{n}", renter, -CHARGE_MICROS, job, at),
    )
    w.sql(
        """UPDATE usage_meters SET total_cost_micros = (
               SELECT -SUM(amount_micros) FROM wallet_transactions
                WHERE job_id = %s AND tx_type = 'charge')
            WHERE job_id = %s""",
        (job, job),
    )


def _splits(w: World, job: str) -> list[dict]:
    return w.sql(
        """SELECT source_total_micros, platform_cut_bps, platform_share_micros,
                  provider_share_micros, settlement_status
             FROM payout_splits WHERE job_id = %s ORDER BY id""",
        (job,),
    )


def _accrue(job: str) -> None:
    out = payouts.accrue_earnings(job_id=job)
    assert out.get("accrued") == 1, out


def test_a_charge_inside_the_new_provider_window_takes_no_cut(world, monkeypatch):
    _, host = _owner(world)
    # First listed 95 days ago: the 90-day 0% window closed 5 days ago.
    listing = [{"host_id": host, "listed_at": world.now - 95 * DAY}]
    monkeypatch.setattr(scheduler, "load_marketplace", lambda: listing)
    job = _job_charged(world, host, world.renter(), 7, 1)  # inside, then outside

    _accrue(job)

    [row] = _splits(world, job)
    assert row["platform_share_micros"] == 150_000  # $1 at 0% + $1 at 15%
    assert row["provider_share_micros"] == 1_850_000
    assert row["platform_cut_bps"] == 750  # the job's effective cut


def test_a_charge_made_while_elite_keeps_the_elite_cut_after_a_demotion(world):
    me, host = _owner(world)
    world.tier(me, "elite", world.now - 60 * DAY)
    world.tier(me, "veteran", world.now - 3 * DAY, reason="demoted_for_cause")
    job = _job_charged(world, host, world.renter(), 7, 1)  # elite, then veteran

    _accrue(job)

    [row] = _splits(world, job)
    assert row["platform_share_micros"] == 230_000  # $1 at 10% + $1 at 13%


def test_a_charge_made_before_a_promotion_keeps_the_cut_it_was_made_under(world):
    me, host = _owner(world)
    world.tier(me, "elite", world.now - 3 * DAY)
    job = _job_charged(world, host, world.renter(), 7, 1)  # operator, then elite

    _accrue(job)

    [row] = _splits(world, job)
    assert row["platform_share_micros"] == 250_000  # $1 at 15% + $1 at 10%


def test_a_job_that_keeps_billing_splits_only_its_new_charges_at_their_own_cut(world):
    me, host = _owner(world)
    world.tier(me, "elite", world.now - 60 * DAY)
    renter = world.renter()
    job = _job_charged(world, host, renter, 7)  # charged while elite, and accrued
    _accrue(job)

    world.tier(me, "veteran", world.now - 3 * DAY, reason="demoted_for_cause")
    _charge(world, job, renter, world.now - 1 * DAY, 1)  # billed again after the demotion
    _accrue(job)

    first, second = _splits(world, job)
    assert (first["source_total_micros"], first["platform_share_micros"]) == (1_000_000, 100_000)
    assert (second["source_total_micros"], second["platform_cut_bps"]) == (1_000_000, 1300)
    assert second["platform_share_micros"] == 130_000


@pytest.mark.parametrize("rail", ["stripe", "paypal", "wise"])
def test_the_per_job_settlement_takes_the_same_cut_for_each_charge(world, monkeypatch, rail):
    me, host = _owner(world)
    listing = [{"host_id": host, "listed_at": world.now - 95 * DAY}]
    monkeypatch.setattr(scheduler, "load_marketplace", lambda: listing)
    world.tier(me, "elite", world.now - 3 * DAY)
    # Inside the window, after it at operator, then after the promotion.
    job = _job_charged(world, host, world.renter(), 7, 4, 1)

    with pool().connection() as conn:
        conn.row_factory = dict_row
        row = prepare_settlement(conn, job_id=job, provider_id=me["provider_id"], rail=rail)
        conn.commit()

    assert row["platform_share_micros"] == 250_000  # 0 + 150_000 + 100_000
    assert row["source_total_micros"] == 3_000_000


def test_charges_at_one_cut_split_exactly_as_one_charge_at_that_cut():
    for parts, cut in (([10_005_000], 1500), ([3_333_333, 3_333_333, 3_338_334], 1300)):
        assert split_charges([(p, cut) for p in parts], tax_bps=1300) == split_source_micros(
            sum(parts), cut_bps=cut, tax_bps=1300
        )
