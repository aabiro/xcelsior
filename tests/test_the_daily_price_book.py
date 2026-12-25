"""The daily price book: one published rate per GPU type and quality tier.

The first half drives the pure engine with the starting values the rules give
(target discount 10%, nudge 5%, deadband 3%, step cap 5%, ceiling 1.2 times the
reference, tiers 0.85 / 1.00 / 1.20 / 1.45). The second half publishes real
books in PostgreSQL. The live pointer is one row the whole test database
shares, so each test there makes GPU types of its own, publishes at a slot of
its own far in the future, and looks only at its own GPU types; its GPU types
are set inactive when it ends, so later books do not carry them.
"""

from __future__ import annotations

import importlib.util
import os
import uuid
from dataclasses import replace
from datetime import date, datetime, time, timedelta, timezone
from fractions import Fraction
from pathlib import Path

import pytest

import price_book
from price_book import (
    ALERT_FLOOR_OVER_CEILING,
    ALERT_HELD,
    TIERS,
    GpuTypeInputs,
    PriceBookError,
    Reference,
    Row,
    Settings,
    busy_bp_from_intervals,
    compute_book,
    slot_on_or_before,
)

CENT = 10_000
DOLLAR = 1_000_000
DAY = date(2031, 6, 2)

SETTINGS = Settings(
    config_version=1,
    publish_local_time=time(9, 0),
    publish_time_zone="America/Toronto",
    deadband_bp=300,
    max_step_bp=500,
    target_discount_bp=1000,
    nudge_bp=500,
    busy_above_bp=8500,
    quiet_below_bp=5000,
    ceiling_ratio_bp=12000,
    reference_max_age_days=14,
    multipliers_bp={"community": 8500, "standard": 10000, "pro": 12000, "secure": 14500},
    stale_after_s=129600,
    stopped_lock_s=604800,
    disk_storage_rate_micros=30000,
    take_rate_bp=2000,
    take_ladder_on=False,
    take_ladder_bp={"operator": 2000, "veteran": 2000, "elite": 2000, "zenith": 2000},
    # Migration 224's settings, as seeded; the engine reads none of them.
    payout_minimum_micros=20 * DOLLAR,
    payout_first_hold_s=604800,
    payout_review_floor_micros=250 * DOLLAR,
    payout_review_multiple_bp=30000,
    zero_balance_hold_s=604800,
    zero_balance_second_email_s=345600,
    volume_storage_rate_micros=30000,
    min_credit_purchase_micros=5 * DOLLAR,
    failure_credit_hours=1,
)


def _inputs(**kwargs) -> GpuTypeInputs:
    values = {
        "gpu_type_id": 1,
        "floor_micros": 100 * CENT,
        "references": (Reference(2 * DOLLAR, DAY),),
    }
    values.update(kwargs)
    return GpuTypeInputs(**values)


def _previous(base_micros: int, gpu_type_id: int = 1) -> tuple[Row, ...]:
    return tuple(
        Row(
            gpu_type_id=gpu_type_id,
            tier=tier,
            list_rate_micros=base_micros,
            base_rate_micros=base_micros,
            payout_topup_micros=0,
            set_by_hand=False,
            carried_over=False,
            market_ref_micros=2 * DOLLAR,
            floor_micros=100 * CENT,
            ceiling_micros=240 * CENT,
            busy_bp=None,
        )
        for tier in TIERS
    )


def _rates(book) -> dict[str, int]:
    return {row.tier: row.list_rate_micros for row in book.rows}


def _base(book) -> int:
    (base,) = {row.base_rate_micros for row in book.rows}
    return base


# ── The engine ────────────────────────────────────────────────────────


def test_a_first_publish_prices_every_tier_from_the_market_reference_uncapped():
    book = compute_book(SETTINGS, [_inputs()], DAY)
    assert _rates(book) == {
        "community": 153 * CENT,
        "standard": 180 * CENT,
        "pro": 216 * CENT,
        "secure": 261 * CENT,
    }
    assert not book.alerts and not book.held
    assert {row.ceiling_micros for row in book.rows} == {240 * CENT}
    assert {row.market_ref_micros for row in book.rows} == {200 * CENT}


def test_a_move_inside_the_deadband_keeps_yesterdays_base_rate():
    book = compute_book(SETTINGS, [_inputs(previous=_previous(177 * CENT))], DAY)
    assert _base(book) == 177 * CENT


def test_a_move_up_is_capped_at_five_percent_and_rounded_half_up_to_the_cent():
    # 1.50 * 1.05 = 1.575, which rounds half up to 1.58.
    book = compute_book(SETTINGS, [_inputs(previous=_previous(150 * CENT))], DAY)
    assert _base(book) == 158 * CENT


def test_a_move_down_is_capped_at_five_percent():
    book = compute_book(SETTINGS, [_inputs(previous=_previous(220 * CENT))], DAY)
    assert _base(book) == 209 * CENT


def _walk(start_cents: int, reference_micros: int, *, days: int = 60, settings=SETTINGS):
    """The base rate in cents at each daily publish, until ``days`` have passed."""
    rates = [start_cents]
    for _ in range(days):
        book = compute_book(
            settings,
            [
                _inputs(
                    floor_micros=CENT,
                    references=(Reference(reference_micros, DAY),),
                    previous=_previous(rates[-1] * CENT),
                )
            ],
            DAY,
        )
        rates.append(_base(book) // CENT)
    return rates


def test_a_rate_too_low_for_a_whole_cent_step_still_reaches_the_market_a_cent_a_day():
    # 5% of 4 cents is a fifth of a cent, which used to round back to 4 every day.
    # 90% of 10 cents is 9.
    up = _walk(4, 10 * CENT, days=8)
    assert up == [4, 5, 6, 7, 8, 9, 9, 9, 9]
    # Down too: 10 cents less 5% is 9.5, which rounds half up to 10 again. The
    # ceiling is out of the way here; it pulls a rate down at once.
    high = replace(SETTINGS, ceiling_ratio_bp=50_000)
    down = _walk(10, 5 * CENT, days=8, settings=high)
    assert down == [10, 9, 8, 7, 6, 5, 5, 5, 5]


def test_a_small_step_cap_does_not_freeze_a_rate_under_half_a_dollar():
    careful = replace(SETTINGS, max_step_bp=100)
    assert _walk(30, 50 * CENT, settings=careful, days=3) == [30, 31, 32, 33]


def test_no_rate_stops_short_of_the_market_or_moves_past_it():
    """From any start the rate walks one way, never past its target, and stays there."""
    for start in (1, 2, 3, 7, 10, 11, 19, 45):
        for reference in (15_000, 40_000, 55_000, 100_000, 330_000):
            goal = price_book.round_to_cent(Fraction(reference * 9, 10)) // CENT
            rates = _walk(start, reference)
            low, high = sorted((start, goal))
            assert all(low <= rate <= high for rate in rates), (start, reference, rates)
            steps = [b - a for a, b in zip(rates, rates[1:])]
            assert not (min(steps) < 0 < max(steps)), (start, reference, rates)
            # The deadband may leave it near the target; the step cap may not.
            near = abs(Fraction(reference * 9, 10) / (rates[-1] * CENT) - 1)
            assert rates[-1] == goal or near < Fraction(3, 100), (start, reference, rates)


def test_a_rate_whose_target_rounds_to_it_does_not_move():
    # 90% of 2.8 cents is 2.52 cents: 16% under 3 cents, and 3 cents to the cent.
    assert set(_walk(3, 28_000, days=5)) == {3}


def test_the_floor_and_the_ceiling_still_hold_a_rate_that_moves_by_a_cent():
    held = _inputs(
        floor_micros=8 * CENT,
        references=(Reference(5 * CENT, DAY),),
        previous=_previous(9 * CENT),
    )
    # The ceiling, 1.2 times 5 cents, is under the 8 cent floor: the ceiling wins.
    assert _base(compute_book(SETTINGS, [held], DAY)) == 6 * CENT
    at_floor = _inputs(
        floor_micros=8 * CENT,
        references=(Reference(8 * CENT, DAY),),
        previous=_previous(8 * CENT),
    )
    assert _base(compute_book(SETTINGS, [at_floor], DAY)) == 8 * CENT


def test_a_rate_that_moves_by_a_cent_never_reaches_zero():
    # 40% of one cent rounds to nothing. The floor is at least a cent, so the rate is too.
    deep = replace(SETTINGS, target_discount_bp=6000, ceiling_ratio_bp=50_000)
    assert _walk(3, CENT, settings=deep, days=5) == [3, 2, 1, 1, 1, 1]


def test_the_floor_raises_a_base_rate_the_market_would_put_under_it():
    book = compute_book(SETTINGS, [_inputs(floor_micros=190 * CENT)], DAY)
    assert _base(book) == 190 * CENT


def test_the_ceiling_holds_a_capped_rate_that_is_still_above_it():
    # 3.00 capped down to 2.85 is still over the 2.40 ceiling.
    book = compute_book(SETTINGS, [_inputs(previous=_previous(300 * CENT))], DAY)
    assert _base(book) == 240 * CENT
    assert not book.alerts


def test_the_ceiling_wins_when_the_floor_is_over_it_and_says_so():
    book = compute_book(SETTINGS, [_inputs(floor_micros=250 * CENT)], DAY)
    assert _rates(book) == {
        "community": 240 * CENT,
        "standard": 240 * CENT,
        "pro": 288 * CENT,
        "secure": 348 * CENT,
    }
    assert [(a.kind, a.gpu_type_id) for a in book.alerts] == [(ALERT_FLOOR_OVER_CEILING, 1)]


def test_the_floor_applies_to_every_tiers_final_rate():
    book = compute_book(SETTINGS, [_inputs(floor_micros=170 * CENT)], DAY)
    rates = _rates(book)
    assert rates["community"] == 170 * CENT
    assert rates["standard"] == 180 * CENT


def test_a_busy_fleet_nudges_the_target_up_and_a_quiet_one_nudges_it_down():
    def base_at(busy_bp):
        return _base(compute_book(SETTINGS, [_inputs(busy_bp=busy_bp)], DAY))

    assert base_at(9000) == 189 * CENT
    assert base_at(4000) == 171 * CENT
    assert base_at(7000) == 180 * CENT
    assert base_at(None) == 180 * CENT


def test_the_market_reference_is_the_median_of_the_recent_references():
    three = (Reference(1 * DOLLAR, DAY), Reference(2 * DOLLAR, DAY), Reference(9 * DOLLAR, DAY))
    assert _base(compute_book(SETTINGS, [_inputs(references=three)], DAY)) == 180 * CENT
    two = (Reference(1 * DOLLAR, DAY), Reference(2 * DOLLAR, DAY))
    assert _base(compute_book(SETTINGS, [_inputs(references=two)], DAY)) == 135 * CENT


def test_a_reference_older_than_fourteen_days_is_ignored():
    old = (Reference(2 * DOLLAR, DAY - timedelta(days=15)),)
    edge = (Reference(2 * DOLLAR, DAY - timedelta(days=14)),)
    assert compute_book(SETTINGS, [_inputs(references=old)], DAY).held == {
        1: "no market reference seen in the last 14 days"
    }
    assert _base(compute_book(SETTINGS, [_inputs(references=edge)], DAY)) == 180 * CENT


def test_a_gpu_type_with_no_floor_is_held_without_rows_and_raises_an_alert():
    book = compute_book(SETTINGS, [_inputs(floor_micros=None)], DAY)
    assert book.rows == ()
    assert book.held == {1: "no price floor is set"}
    assert [(a.kind, a.gpu_type_id) for a in book.alerts] == [(ALERT_HELD, 1)]


def test_a_held_gpu_type_keeps_its_previous_rows_marked_carried_over():
    previous = _previous(150 * CENT)
    book = compute_book(SETTINGS, [_inputs(references=(), previous=previous)], DAY)
    assert [row.carried_over for row in book.rows] == [True] * len(TIERS)
    assert [row.list_rate_micros for row in book.rows] == [r.list_rate_micros for r in previous]


def test_a_held_gpu_type_does_not_stop_the_others_from_being_priced():
    book = compute_book(
        SETTINGS, [_inputs(gpu_type_id=1, floor_micros=None), _inputs(gpu_type_id=2)], DAY
    )
    assert set(book.held) == {1}
    assert {row.gpu_type_id for row in book.rows} == {2}


def test_a_pin_replaces_its_tiers_rate_and_is_marked_set_by_hand():
    book = compute_book(SETTINGS, [_inputs(pins={"pro": 250 * CENT})], DAY)
    pro = next(row for row in book.rows if row.tier == "pro")
    assert pro.list_rate_micros == 250 * CENT and pro.set_by_hand
    assert [row.set_by_hand for row in book.rows if row.tier != "pro"] == [False] * 3


def test_a_pin_under_the_floor_holds_the_gpu_type():
    book = compute_book(SETTINGS, [_inputs(pins={"community": 90 * CENT})], DAY)
    assert book.held == {1: "the community pin is under the floor"}


def test_tier_rates_out_of_order_hold_the_gpu_type():
    book = compute_book(SETTINGS, [_inputs(pins={"community": 200 * CENT})], DAY)
    assert book.held == {1: "the tiers' rates are out of order"}


def test_a_payout_top_up_is_stored_on_its_tier_and_leaves_the_list_rate_alone():
    book = compute_book(SETTINGS, [_inputs(topups={"secure": 10 * CENT})], DAY)
    secure = next(row for row in book.rows if row.tier == "secure")
    assert secure.payout_topup_micros == 10 * CENT
    assert secure.list_rate_micros == 261 * CENT


def test_the_publish_slot_is_nine_in_toronto_on_both_sides_of_a_clock_change():
    winter = datetime(2027, 1, 10, 13, 59, tzinfo=timezone.utc)  # 8:59 AM EST
    assert slot_on_or_before(winter, SETTINGS) == datetime(2027, 1, 9, 14, tzinfo=timezone.utc)
    summer = datetime(2027, 3, 14, 13, 30, tzinfo=timezone.utc)  # 9:30 AM EDT, DST day
    assert slot_on_or_before(summer, SETTINGS) == datetime(2027, 3, 14, 13, tzinfo=timezone.utc)


def test_overlapping_rentals_of_one_gpu_count_once_toward_utilization():
    start = datetime(2031, 6, 1, 13, tzinfo=timezone.utc)
    end = start + timedelta(hours=24)

    def at(hours):
        return start + timedelta(hours=hours)

    overlapping = [(at(-5), None, [(at(0), at(6)), (at(3), at(12))])]
    assert busy_bp_from_intervals(start, end, overlapping) == 5000
    retired_while_rented = [(at(-5), at(12), [(at(0), None)])]
    assert busy_bp_from_intervals(start, end, retired_while_rented) == 10000
    one_idle = [(at(-5), None, [(at(-1), None)]), (at(-5), None, [])]
    assert busy_bp_from_intervals(start, end, one_idle) == 5000
    assert busy_bp_from_intervals(start, end, []) is None


def test_the_migration_and_the_engine_name_the_same_tiers_in_the_same_order():
    path = next(
        Path(__file__)
        .resolve()
        .parents[1]
        .glob("api/migrations/versions/212_a_daily_price_book_that_nothing_reads_yet.py")
    )
    spec = importlib.util.spec_from_file_location("migration_212", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    assert module.TIERS == TIERS


# ── Publishing in PostgreSQL ──────────────────────────────────────────

needs_db = pytest.mark.skipif(
    not os.environ.get("XCELSIOR_POSTGRES_DSN"), reason="needs the test database"
)


def _slot() -> datetime:
    """A publish slot no other test uses: 9 AM in Toronto on a far-future day."""
    day = date(2100, 1, 1) + timedelta(days=uuid.uuid4().int % 300_000)
    return slot_on_or_before(datetime.combine(day, time(23, 0), timezone.utc), SETTINGS)


@pytest.fixture
def gpu_type():
    """A new GPU type with a $1.00 floor, set inactive when the test ends."""
    made: list[int] = []

    def make(reference_micros: int, slot: datetime, *, floor_micros: int = DOLLAR) -> int:
        gpu_type_id = price_book.add_gpu_type(
            f"PBTEST {uuid.uuid4().hex[:10]}", 80, "SXM", by="test"
        )
        made.append(gpu_type_id)
        price_book.set_price_floor(gpu_type_id, floor_micros, by="test")
        price_book.record_market_reference(
            gpu_type_id,
            provider="test",
            price_micros=reference_micros,
            observed_on=slot.date() - timedelta(days=1),
            source_url="https://example.com/prices",
            by="test",
        )
        return gpu_type_id

    yield make
    from db import pg_transaction
    from tests._db_helpers import forget_future_price_book_alerts

    with pg_transaction() as conn:
        conn.execute("UPDATE gpu_types SET active = FALSE WHERE gpu_type_id = ANY(%s)", (made,))
    forget_future_price_book_alerts()


def _db(sql: str, *args):
    from db import pg_transaction

    with pg_transaction() as conn:
        cur = conn.execute(sql, args)
        return cur.fetchall() if cur.description else []


def _live() -> int | None:
    found = _db("SELECT book_version FROM live_price_book")
    return found[0][0] if found else None


def _book_rates(book_version: int, gpu_type_id: int) -> dict[str, int]:
    return dict(
        _db(
            "SELECT tier, list_rate_micros FROM price_rows "
            "WHERE book_version = %s AND gpu_type_id = %s",
            book_version,
            gpu_type_id,
        )
    )


@needs_db
def test_publishing_a_slot_moves_the_live_pointer_and_a_second_publish_changes_nothing(gpu_type):
    slot = _slot()
    gpu = gpu_type(2 * DOLLAR, slot)
    first = price_book.publish_slot(slot)
    assert first["published"] is True
    assert _live() == first["book_version"]
    assert _book_rates(first["book_version"], gpu) == {
        "community": 153 * CENT,
        "standard": 180 * CENT,
        "pro": 216 * CENT,
        "secure": 261 * CENT,
    }
    again = price_book.publish_slot(slot)
    assert again == {"published": False, "book_version": first["book_version"], "slot_at": slot}
    assert _db("SELECT count(*) FROM price_books WHERE slot_at = %s", slot) == [(1,)]


@needs_db
def test_the_next_days_publish_moves_from_the_live_book_by_at_most_the_step_cap(gpu_type):
    slot = _slot()
    gpu = gpu_type(2 * DOLLAR, slot)
    price_book.publish_slot(slot)
    price_book.record_market_reference(
        gpu,
        provider="test",
        price_micros=3 * DOLLAR,
        observed_on=slot.date(),
        source_url="https://example.com/prices",
        by="test",
    )
    nxt = price_book.publish_slot(slot + timedelta(days=1))
    # The median of 2.00 and 3.00 asks for 2.25; the base moves 1.80 -> 1.89.
    assert _book_rates(nxt["book_version"], gpu)["standard"] == 189 * CENT
    history = price_book.price_history(gpu)
    assert [entry["book_version"] for entry in history] == sorted(
        (entry["book_version"] for entry in history), reverse=True
    )
    assert [entry["tiers"]["standard"]["list_rate_micros"] for entry in history[:2]] == [
        189 * CENT,
        180 * CENT,
    ]


@needs_db
def test_a_publish_that_fails_halfway_leaves_no_book_and_the_pointer_where_it_was(
    gpu_type, monkeypatch
):
    slot = _slot()
    gpu_type(2 * DOLLAR, slot)
    before = _live()

    def crash(conn, book_version):
        raise RuntimeError("the publisher died before the pointer moved")

    monkeypatch.setattr(price_book, "_move_live_pointer", crash)
    with pytest.raises(RuntimeError):
        price_book.publish_slot(slot)
    assert _db("SELECT count(*) FROM price_books WHERE slot_at = %s", slot) == [(0,)]
    assert _live() == before


@needs_db
def test_republishing_an_old_book_copies_its_rows_and_makes_the_copy_live(gpu_type):
    slot = _slot()
    gpu = gpu_type(2 * DOLLAR, slot)
    old = price_book.publish_slot(slot)["book_version"]
    price_book.set_price_floor(gpu, 200 * CENT, by="test")
    price_book.publish_slot(slot + timedelta(days=1))
    with pytest.raises(PriceBookError):
        price_book.republish(old, published_by="test", reason=" ")
    copy = price_book.republish(old, published_by="test", reason="the floor was a typo")
    assert copy["copied_from"] == old and _live() == copy["book_version"]
    assert _book_rates(copy["book_version"], gpu) == _book_rates(old, gpu)
    assert _db(
        "SELECT slot_at, copied_from, reason FROM price_books WHERE book_version = %s",
        copy["book_version"],
    ) == [(None, old, "the floor was a typo")]


@needs_db
def test_a_gpu_type_without_a_floor_raises_an_alert_and_has_no_rows(gpu_type):
    slot = _slot()
    gpu = gpu_type(2 * DOLLAR, slot)
    _db("UPDATE gpu_types SET price_floor_micros = NULL WHERE gpu_type_id = %s", gpu)
    result = price_book.publish_slot(slot)
    assert result["held"][gpu] == "no price floor is set"
    assert _book_rates(result["book_version"], gpu) == {}
    assert _db(
        "SELECT severity FROM ops_alerts WHERE fingerprint = %s AND ended_at IS NULL",
        f"{ALERT_HELD}:gpu_type:{gpu}",
    ) == [("warning",)]
    price_book.set_price_floor(gpu, DOLLAR, by="test")
    price_book.publish_slot(slot + timedelta(days=1))
    assert _db(
        "SELECT count(*) FROM ops_alerts WHERE fingerprint = %s AND ended_at IS NULL",
        f"{ALERT_HELD}:gpu_type:{gpu}",
    ) == [(0,)]


@needs_db
def test_published_prices_and_settings_cannot_be_changed_or_deleted(gpu_type):
    import psycopg

    slot = _slot()
    gpu = gpu_type(2 * DOLLAR, slot)
    version = price_book.publish_slot(slot)["book_version"]
    for sql, args in (
        ("UPDATE price_rows SET list_rate_micros = 1 WHERE book_version = %s", (version,)),
        ("DELETE FROM price_rows WHERE book_version = %s", (version,)),
        ("DELETE FROM price_books WHERE book_version = %s", (version,)),
        ("UPDATE pricing_configs SET deadband_bp = 0", ()),
        ("DELETE FROM market_references WHERE gpu_type_id = %s", (gpu,)),
    ):
        with pytest.raises(psycopg.Error):
            _db(sql, *args)
    assert len(_book_rates(version, gpu)) == len(TIERS)


@needs_db
def test_an_override_is_removed_once_and_cannot_overlap_another_of_its_kind(gpu_type):
    import psycopg

    slot = _slot()
    gpu = gpu_type(2 * DOLLAR, slot)
    window = {"starts_at": slot - timedelta(hours=1), "expires_at": slot + timedelta(days=2)}
    pin = price_book.add_override(
        gpu, "pro", "pin", 250 * CENT, reason="launch offer", by="test", **window
    )
    with pytest.raises(PriceBookError):
        price_book.add_override(
            gpu, "pro", "pin", 260 * CENT, reason="second pin", by="test", **window
        )
    price_book.add_override(gpu, "pro", "topup", 5 * CENT, reason="host bonus", by="test", **window)
    published = price_book.publish_slot(slot)["book_version"]
    row = _db(
        "SELECT list_rate_micros, set_by_hand, payout_topup_micros FROM price_rows "
        "WHERE book_version = %s AND gpu_type_id = %s AND tier = 'pro'",
        published,
        gpu,
    )
    assert row == [(250 * CENT, True, 5 * CENT)]
    with pytest.raises(psycopg.Error):
        _db("UPDATE price_overrides SET amount_micros = 1 WHERE override_id = %s", pin)
    price_book.remove_override(pin, by="test")
    with pytest.raises(PriceBookError):
        price_book.remove_override(pin, by="test")


@needs_db
def test_the_admin_routes_need_an_admin_and_show_the_live_book(monkeypatch):
    from fastapi.testclient import TestClient

    import routes._deps as deps
    from api import app

    monkeypatch.setattr(deps, "AUTH_REQUIRED", True)
    client = TestClient(app)
    assert client.get("/api/admin/price-book").status_code in (401, 403)
    token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
    resp = client.get("/api/admin/price-book", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["gpu_types"]
    refused = client.post(
        "/api/admin/price-book/gpu-types/1/floor",
        json={"price_floor_micros": 1},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert refused.status_code == 422


@needs_db
def test_an_admin_pins_a_rate_removes_it_and_rolls_back_over_http(gpu_type):
    from fastapi.testclient import TestClient

    from api import app

    client = TestClient(app)
    token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
    headers = {"Authorization": f"Bearer {token}"}
    slot = _slot()
    gpu = gpu_type(2 * DOLLAR, slot)
    old = price_book.publish_slot(slot)["book_version"]
    pinned = client.post(
        "/api/admin/price-book/overrides",
        json={
            "gpu_type_id": gpu,
            "tier": "pro",
            "kind": "pin",
            "amount_micros": 250 * CENT,
            "starts_at": (slot - timedelta(hours=1)).isoformat(),
            "expires_at": (slot + timedelta(days=2)).isoformat(),
            "reason": "launch offer",
        },
        headers=headers,
    )
    assert pinned.status_code == 200, pinned.text
    override_id = pinned.json()["override_id"]
    removed = client.post(f"/api/admin/price-book/overrides/{override_id}/remove", headers=headers)
    assert removed.status_code == 200, removed.text
    again = client.post(f"/api/admin/price-book/overrides/{override_id}/remove", headers=headers)
    assert again.status_code == 422
    rolled = client.post(
        "/api/admin/price-book/republish",
        json={"book_version": old, "reason": "back to the first book"},
        headers=headers,
    )
    assert rolled.status_code == 200, rolled.text
    assert _live() == rolled.json()["book_version"]
