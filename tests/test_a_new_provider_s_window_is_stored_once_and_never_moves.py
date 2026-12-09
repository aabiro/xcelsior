"""A new provider's 0% window is stored once, at its first listing, and never moves.

The window was worked out again on every charge from the current marketplace
listings: the earliest ``listed_at`` among the owner's hosts. A failure to read
the listings meant "no window", so an outage charged a new provider the full
cut; delisting and listing again started it over. It is now a row in
``provider_intro_windows`` (migration 188), read by the payout split, the
earnings banner and the listing's displayed cut.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
from contextlib import contextmanager

os.environ.setdefault("XCELSIOR_ENV", "test")

import time
from pathlib import Path

import pytest

import intro_window
import provider_payouts as payouts
from tests._track_record_world import DAY, World

pytestmark = pytest.mark.needs_db

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def world(monkeypatch):
    monkeypatch.setenv("XCELSIOR_PLATFORM_CUT", "0.15")
    w = World(time.time())
    yield w
    w.cleanup()


def _owner(w: World):
    me = w.person()
    w.provider_account(me)
    host = w.host(me, admitted_days_ago=200)
    return me, host


def _end(w: World, person: dict) -> float | None:
    return w.cursor_call(intro_window.window_end, person["user_id"])


def test_the_first_listing_opens_the_window_and_a_later_one_never_moves_it(world):
    me, _ = _owner(world)
    first = world.now - 10 * DAY
    world.intro_window(me, first, days=90)
    world.intro_window(me, world.now, days=90)  # delisted and listed again today
    world.intro_window(me, world.now - 50 * DAY, days=365)  # a listing rewritten with another date
    assert _end(world, me) == pytest.approx(first + 90 * DAY)


def test_an_account_that_first_listed_with_the_incentive_off_never_gets_a_window(world):
    me, _ = _owner(world)
    world.intro_window(me, world.now - 5 * DAY, days=0)
    world.intro_window(me, world.now, days=90)  # the incentive turned on later
    assert _end(world, me) is None


def test_an_account_that_never_listed_has_no_window(world):
    me, _ = _owner(world)
    assert _end(world, me) is None
    assert world.cursor_call(intro_window.status, me["user_id"], world.now)["active"] is False


def test_the_split_takes_no_cut_inside_the_stored_window_and_the_base_after(world):
    me, _ = _owner(world)
    world.intro_window(me, world.now - 80 * DAY, days=90)
    with _conn() as conn:
        cut = payouts.cut_schedule(conn, me["provider_id"])
        assert cut(world.now) == 0
        assert cut(world.now + 11 * DAY) == 1500


def test_a_failed_read_of_the_window_fails_the_split_instead_of_charging_the_cut(
    world, monkeypatch
):
    me, _ = _owner(world)

    def broken(cur, user_id):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(intro_window, "window_end", broken)
    with _conn() as conn, pytest.raises(RuntimeError):
        payouts.cut_schedule(conn, me["provider_id"])


def test_the_earnings_banner_counts_down_the_stored_window(world):
    from routes.providers import _provider_intro_fee_status

    me, _ = _owner(world)
    world.intro_window(me, world.now - 80 * DAY, days=90)
    status = _provider_intro_fee_status(me["provider_id"], dict(me))
    assert status["active"] is True
    assert status["days_remaining"] == 10


def test_the_migration_gives_each_owner_the_window_its_listings_give_it_today(world):
    me, host = _owner(world)
    other_host = world.host(me, admitted_days_ago=100)
    earliest = world.now - 30 * DAY
    namespace = f"/tmp/{world.tag}/marketplace.json"
    listings = [
        {"host_id": host, "listed_at": world.now - 5 * DAY},
        {"host_id": other_host, "listed_at": earliest},
        {"host_id": "a-host-nobody-owns", "listed_at": world.now - 99 * DAY},
    ]
    world.sql(
        "INSERT INTO state (namespace, payload) VALUES (%s, %s::jsonb)",
        (namespace, json.dumps(listings)),
    )
    try:
        spec = importlib.util.spec_from_file_location(
            "m188", ROOT / "api" / "migrations" / "versions" / "188_provider_intro_windows.py"
        )
        assert spec and spec.loader
        m188 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m188)
        backfill = re.sub(r"(?<!:):days\b", "%(days)s", m188.BACKFILL)
        world.sql(backfill, {"days": 90})
        assert _end(world, me) == pytest.approx(earliest + 90 * DAY)
    finally:
        world.sql("DELETE FROM state WHERE namespace = %s", (namespace,))


@contextmanager
def _conn():
    from psycopg.rows import dict_row

    from tests._track_record_world import pool

    with pool().connection() as conn:
        conn.row_factory = dict_row
        yield conn
