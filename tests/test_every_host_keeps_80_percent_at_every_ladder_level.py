"""Every host keeps 80% of every rental at every ladder level, from the first one.

While the take ladder is off, as it ships, the take is one rate, 20% (the flat
take in the pricing config in force, ``take_rate.take_for``), for every host:
operator, veteran, elite and zenith alike, before and after a promotion or a
demotion, and with no window that waives it for a new host. The ladder changes
how often a host is paid, never what it keeps. A split stores the cut it was
written at, so a later change of the config never rewrites it. Everything is real here: the jobs, charges, meters and the accrual the
background cycle runs.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import time

import pytest

import provider_payouts as payouts
from tests._db_helpers import config_in_force
from tests._track_record_world import CHARGE_MICROS, DAY, World

pytestmark = pytest.mark.needs_db

#: The take rate the code ships with: Xcelsior keeps 20%, the host 80%.
TAKE = 2000
LEVELS = ("operator", "veteran", "elite", "zenith")


def _flat(bp: int) -> dict:
    return {"take_rate_bp": bp, "take_ladder_bp": dict.fromkeys(LEVELS, bp)}


@pytest.fixture
def world():
    import take_rate

    assert take_rate.terms_in_force().single_bp == TAKE, "the test database runs 20%"
    w = World(time.time())
    yield w
    w.cleanup()


def _host(w: World) -> tuple[dict, str, str]:
    me = w.person()
    w.provider_account(me)
    host = w.host(me, admitted_days_ago=200)
    w.tier(me, "operator", w.now - 200 * DAY, reason="admitted")
    return me, host, w.renter()


def _splits(w: World, job_id: str) -> list[dict]:
    return w.sql(
        """SELECT source_total_micros, platform_cut_bps, platform_share_micros,
                  provider_share_micros
             FROM payout_splits WHERE job_id = %s ORDER BY id""",
        (job_id,),
    )


def _accrue(job_id: str) -> None:
    out = payouts.accrue_earnings(job_id=job_id)
    assert out.get("accrued") == 1, out


def _split_cut(w: World, job_id: str) -> int:
    _accrue(job_id)
    [row] = _splits(w, job_id)
    return int(row["platform_cut_bps"])


def _job_charged(w: World, host: str, renter: str, *charged_days_ago: float) -> str:
    """A $1/hr job that ran one more hour, and was billed $1 for it, at each of ``charged_days_ago``."""
    job = w.job(host, renter, start=w.now - 10 * DAY, seconds=0, rate_micros=CHARGE_MICROS)
    w.fund(renter, 10_000_000, kind="paid", at=w.now - 11 * DAY)
    for ago in charged_days_ago:
        _charge(w, job, renter, w.now - ago * DAY)
    return job


def _charge(w: World, job: str, renter: str, at: float) -> None:
    """Another hour run and billed: the charge, and the meter that covers it."""
    w.charge(renter, job, CHARGE_MICROS, at=at)
    w.sql(
        """UPDATE usage_meters SET total_cost_micros = (
               SELECT -SUM(amount_micros) FROM ledger_transactions
                WHERE job_id = %s AND tx_type = 'charge'),
               duration_sec = duration_sec + 3600, gpu_seconds = gpu_seconds + 3600
            WHERE job_id = %s""",
        (job, job),
    )


@pytest.mark.parametrize("tier", ["operator", "veteran", "elite", "zenith"])
def test_every_ladder_level_keeps_80_percent(world, tier):
    me, host, renter = _host(world)
    if tier != "operator":
        world.tier(me, tier, world.now - 30 * DAY)
    job = world.job(host, renter, start=world.now - 2 * DAY, seconds=3600, charge="paid")
    _accrue(job)
    [row] = _splits(world, job)
    assert row["platform_cut_bps"] == TAKE
    assert row["provider_share_micros"] == CHARGE_MICROS * 80 // 100


def test_a_new_host_keeps_80_percent_of_its_first_rental(world):
    me = world.person()
    world.provider_account(me)
    host = world.host(me, admitted_days_ago=1)
    job = world.job(host, world.renter(), start=world.now - 3600, seconds=1800, charge="paid")
    assert _split_cut(world, job) == TAKE


def test_an_account_with_no_tier_recorded_keeps_80_percent(world):
    me = world.person()
    world.provider_account(me)
    host = world.host(me, admitted_days_ago=10)
    job = world.job(host, world.renter(), start=world.now - DAY, seconds=3600, charge="paid")
    assert _split_cut(world, job) == TAKE


def test_a_promotion_changes_no_split_before_or_after_it(world):
    me, host, renter = _host(world)
    before = world.job(host, renter, start=world.now - 5 * DAY, seconds=3600, charge="paid")
    assert _split_cut(world, before) == TAKE

    world.tier(me, "veteran", world.now - 3 * DAY)
    after = world.job(host, renter, start=world.now - 2 * DAY, seconds=3600, charge="paid")
    assert _split_cut(world, after) == TAKE
    [row] = _splits(world, before)
    assert row["platform_cut_bps"] == TAKE


def test_a_demotion_changes_no_split(world):
    me, host, renter = _host(world)
    world.tier(me, "elite", world.now - 40 * DAY)
    elite = world.job(host, renter, start=world.now - 10 * DAY, seconds=3600, charge="paid")
    world.tier(me, "veteran", world.now - 5 * DAY, reason="demoted_for_cause")
    veteran = world.job(host, renter, start=world.now - 2 * DAY, seconds=3600, charge="paid")
    assert (_split_cut(world, elite), _split_cut(world, veteran)) == (TAKE, TAKE)


def test_a_job_billed_across_a_change_of_tier_is_split_at_the_one_rate(world):
    me, host = _host(world)[:2]
    world.tier(me, "elite", world.now - 3 * DAY)
    job = _job_charged(world, host, world.renter(), 7, 1)  # operator, then elite

    _accrue(job)

    [row] = _splits(world, job)
    assert row["source_total_micros"] == 2_000_000
    assert row["platform_share_micros"] == 400_000  # $2 at 20%
    assert row["platform_cut_bps"] == TAKE


def test_a_job_that_keeps_billing_splits_only_its_new_usage(world):
    me, host = _host(world)[:2]
    world.tier(me, "elite", world.now - 60 * DAY)
    renter = world.renter()
    job = _job_charged(world, host, renter, 7)
    _accrue(job)

    world.tier(me, "veteran", world.now - 3 * DAY, reason="demoted_for_cause")
    _charge(world, job, renter, world.now - 1 * DAY)  # billed again after the demotion
    _accrue(job)

    first, second = _splits(world, job)
    assert (first["source_total_micros"], first["platform_share_micros"]) == (1_000_000, 200_000)
    assert (second["source_total_micros"], second["platform_share_micros"]) == (1_000_000, 200_000)
    assert first["platform_cut_bps"] == second["platform_cut_bps"] == TAKE


def test_a_split_keeps_the_rate_it_was_written_at(world):
    me, host, renter = _host(world)
    job = world.job(host, renter, start=world.now - 5 * DAY, seconds=3600, charge="paid")
    assert _split_cut(world, job) == TAKE
    with config_in_force(_flat(1200), reason="a later take rewrites no split"):
        [row] = _splits(world, job)
        assert row["platform_cut_bps"] == TAKE


def test_every_ladder_level_follows_a_change_to_the_take_rate(world):
    with config_in_force(_flat(1200), reason="every level follows the flat take"):
        me, host, renter = _host(world)
        first = world.job(host, renter, start=world.now - 6 * DAY, seconds=3600, charge="paid")
        assert _split_cut(world, first) == 1200
        world.tier(me, "elite", world.now - 4 * DAY)
        second = world.job(host, renter, start=world.now - 2 * DAY, seconds=3600, charge="paid")
        assert _split_cut(world, second) == 1200


def test_no_tier_history_row_records_a_cut(world):
    """A tier sets payout days and standing; the table it is kept in has no cut column."""
    [row] = world.sql("""SELECT COUNT(*) AS n FROM information_schema.columns
            WHERE table_name = 'provider_tier_history' AND column_name LIKE '%%cut%%'""")
    assert row["n"] == 0
