"""The track record counts renters' jobs only, by the rules that decide a host's pay.

Left out, as ``provider_payouts`` leaves them out of a host's earnings
(commit 4781a7d4): Xcelsior's own jobs (no account: the admin key; an
admin's account; a verified xcelsior.ca account), the host renting its own
machine, and a renter who spent only credit given with no payment behind it.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import time

import pytest

import track_record
from tests._track_record_world import World, midnight

pytestmark = pytest.mark.needs_db


@pytest.fixture
def world():
    w = World(time.time())
    yield w
    w.cleanup()


def test_only_paying_renters_jobs_and_hours_count(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=10)
    renters = {
        "paying": (world.renter(), "paid"),
        "never_charged": (world.renter(), None),
        "free_credit_only": (world.renter(), "free"),
        "admin": (world.person(admin=True)["customer_id"], None),
        "xcelsior_staff": (
            world.person(email=f"staff-{world.tag}@xcelsior.ca")["customer_id"],
            None,
        ),
        "admin_key": (f"no-account-{world.tag}", None),
        "the_host_itself": (me["customer_id"], None),
    }
    jobs = {}
    for n, (name, (renter, charge)) in enumerate(renters.items()):
        jobs[name] = world.job(
            host, renter, start=midnight(5, world.now) + 3600 * n, seconds=1800, charge=charge
        )

    world.cursor_call(track_record.rollup, host_ids=[host], now=world.now)
    [total] = world.sql(
        "SELECT SUM(jobs_ended) AS ended, SUM(served_seconds) AS served "
        "FROM host_daily_facts WHERE host_id = %s",
        (host,),
    )
    assert (total["ended"], total["served"]) == (2, 3600)

    h = world.cursor_call(track_record.history, me, now=world.now, fresh=True)
    assert sorted(j.job_id for j in h.jobs) == sorted([jobs["paying"], jobs["never_charged"]])


def test_an_unverified_xcelsior_address_is_an_ordinary_renter(world):
    me = world.person()
    host = world.host(me, admitted_days_ago=10)
    stranger = world.person(email=f"claims-{world.tag}@xcelsior.ca", verified=False)
    world.job(host, stranger["customer_id"], start=midnight(3, world.now), seconds=600)
    h = world.cursor_call(track_record.history, me, now=world.now, fresh=True)
    assert len(h.jobs) == 1
