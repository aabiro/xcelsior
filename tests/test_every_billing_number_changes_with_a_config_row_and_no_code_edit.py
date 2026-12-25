"""Every billing number changes with a new pricing config row, and no code edit.

The acceptance demonstration for migration 224: each setting is changed the
way the owner changes it, a new config row through the write path
(``price_book.create_config``) published as the live book's config, and the
behaviour that depends on it changes. Afterwards the values before are put back
the same way, and the behaviour is back too. Nothing here patches code.
"""

from __future__ import annotations

import os
import time
import uuid

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

import provider_payouts as payouts  # noqa: E402
from tests._db_helpers import config_in_force, new_test_config  # noqa: E402
from tests._track_record_world import DAY, World  # noqa: E402

pytestmark = pytest.mark.needs_db

ORDINARY = {"user_id": "demo-renter", "customer_id": "demo-renter", "role": "user"}


@pytest.fixture
def world():
    w = World(time.time())
    yield w
    w.cleanup()


def _earning_provider(world: World) -> str:
    """A provider whose host ran one paid hour (under a dollar earned), accrued."""
    me = world.person()
    provider_id = world.provider_account(me)
    world.host(me, admitted_days_ago=400)
    job = world.job(
        world.hosts[-1], world.renter(), start=world.now - 2 * DAY, seconds=3600, charge="paid"
    )
    assert payouts.accrue_earnings(job_id=job).get("accrued") == 1
    return provider_id


def _refusal(provider_id: str) -> str:
    with pytest.raises(payouts.PayoutError) as caught:
        payouts.request_withdrawal(provider_id, method="stripe", requested_by="p")
    assert caught.value.reason == "below_minimum"
    return str(caught.value)


def _withdraw(provider_id: str) -> dict:
    """A withdrawal past the minimum (an admin's override, exempt from $12 to $20)."""
    payouts.set_minimum(provider_id, "0.5")
    payouts.request_withdrawal(provider_id, method="stripe", requested_by="p")
    [row] = [w for w in payouts.get_balance(provider_id)["withdrawals"] if w["requested_by"] == "p"]
    return row


# ── Payouts ─────────────────────────────────────────────────────────


def test_the_withdrawal_minimum_on_every_rail(world):
    import wise_payouts

    provider_id = _earning_provider(world)
    assert "Withdrawals start at $20.00" in _refusal(provider_id)
    with config_in_force({"payout_minimum_micros": 12_000_000}, reason="a $12 minimum"):
        assert "Withdrawals start at $12.00" in _refusal(provider_id)
        assert payouts.get_balance(provider_id)["minimum_micros"] == 12_000_000
        assert wise_payouts.get_recipient_status(provider_id)["minimum_payout_cad"] == 12.0
        assert wise_payouts._config_minimum() == 12_000_000
    assert "Withdrawals start at $20.00" in _refusal(provider_id)


@pytest.mark.parametrize("minimum", [11_990_000, 20_010_000, 15_000_001])
def test_a_minimum_outside_twelve_to_twenty_dollars_is_refused_before_it_is_saved(minimum):
    import price_book

    with pytest.raises(price_book.PriceBookError, match="payout_minimum_micros"):
        new_test_config({"payout_minimum_micros": minimum}, reason="outside the range")


def test_a_minimum_top_up_above_the_largest_top_up_is_refused_before_it_is_saved():
    """Above the largest top-up (an operational limit) every payment would be refused."""
    import price_book
    from billing_terms import MAX_TOPUP_MICROS

    with pytest.raises(price_book.PriceBookError, match="min_credit_purchase_micros"):
        new_test_config(
            {"min_credit_purchase_micros": MAX_TOPUP_MICROS + 10_000}, reason="above the largest"
        )
    with config_in_force({"min_credit_purchase_micros": MAX_TOPUP_MICROS}, reason="the largest"):
        from routes.billing import min_topup_micros

        assert min_topup_micros() == MAX_TOPUP_MICROS, "equal to the largest is allowed"


def test_an_admins_override_for_one_provider_is_exempt_from_the_range(world):
    provider_id = _earning_provider(world)
    payouts.set_minimum(provider_id, "0.5")
    assert payouts.get_balance(provider_id)["minimum_micros"] == 500_000


def test_the_first_withdrawals_wait(world):
    with config_in_force({"payout_first_hold_s": 3 * DAY}, reason="a three-day wait"):
        assert payouts.first_hold_seconds() == 3 * DAY
        withdrawal = _withdraw(_earning_provider(world))
        assert withdrawal["status"] == "held"
        waits = (withdrawal["hold_until"] - withdrawal["created_at"]).total_seconds()
        assert abs(waits - 3 * DAY) < 60
    assert payouts.first_hold_seconds() == 7 * DAY


def test_the_review_floor_and_multiple(world):
    assert _withdraw(_earning_provider(world))["status"] == "held", "under the $250 floor"
    changes = {"payout_review_floor_micros": 10_000, "payout_review_multiple_bp": 20_000}
    with config_in_force(changes, reason="review from one cent"):
        terms = payouts.payout_terms()
        assert terms.review_ceiling_micros(0) == 10_000
        assert terms.review_ceiling_micros(80_000_000) == 160_000_000
        withdrawal = _withdraw(_earning_provider(world))
        assert withdrawal["status"] == "review" and withdrawal["review_reason"]
    assert payouts.payout_terms().review_ceiling_micros(80_000_000) == 250_000_000


# ── The zero-balance hold ───────────────────────────────────────────


def test_the_zero_balance_hold_and_its_second_email():
    import zero_balance_hold as hold
    from db import pg_transaction
    from psycopg.rows import dict_row

    owner = f"demo-hold-{uuid.uuid4().hex[:8]}"
    since = time.time()
    stored = hold.Held(disks=1, disk_bytes=20 * 10**9, volumes=0, volume_gb=0)

    def now_and_emails():
        with pg_transaction() as conn:
            deletes_at = hold.hold_view({"customer_id": owner, "zero_since": since}, conn)
            with conn.cursor(row_factory=dict_row) as cur:
                _version, terms = hold.hold_terms(cur, owner, since)
        ends, root = deletes_at["deletes_at"], "https://example.test"
        first = hold.zero_email("Pat", stored, ends, since, root)
        at_second = since + terms.zero_balance_second_email_s
        second = hold.day5_email("Pat", stored, ends, at_second, root)
        return ends - since, first, second, terms

    kept, first, _second, terms = now_and_emails()
    assert kept == 7 * DAY and "kept for 7 days" in first.subject
    assert terms.zero_balance_second_email_s == 4 * DAY
    longer = {"zero_balance_hold_s": 10 * DAY, "zero_balance_second_email_s": 6 * DAY}
    with config_in_force(longer, reason="a ten-day hold"):
        kept, first, second, terms = now_and_emails()
        assert kept == 10 * DAY and "kept for 10 days" in first.subject
        assert terms.zero_balance_second_email_s == 6 * DAY
        assert "4 days" in second.text, "the second email counts what is left"
    assert now_and_emails()[0] == 7 * DAY


# ── Volumes ─────────────────────────────────────────────────────────


def test_the_volume_rate_is_quoted_and_billed(monkeypatch):
    import routes.volumes as routes
    import volumes
    from billing import get_billing_engine
    from db import _get_pg_pool
    from serverless.cache import MODEL_CACHE_SIZE_GB, estimate_model_cache_storage

    assert volumes.storage_rate_micros() == 30_000
    with config_in_force({"volume_storage_rate_micros": 45_000}, reason="a dearer volume"):
        assert volumes.storage_rate_micros() == 45_000
        assert routes._rate_cad() == 0.045
        assert routes._monthly_cad(100, routes._rate_cad()) == 4.5
        estimate = estimate_model_cache_storage("ca-east")
        assert estimate["monthly_micros_per_volume"] == 45_000 * MODEL_CACHE_SIZE_GB

        # The billing tick charges the rate in force.
        owner = f"demo-vol-{uuid.uuid4().hex[:10]}"
        engine = get_billing_engine()
        engine.deposit(owner, 100)
        made = volumes.VolumeEngine()
        monkeypatch.setattr(made, "_provision_volume_storage", lambda *a, **kw: True)
        monkeypatch.setattr(made, "_emit_event", lambda *a, **kw: None)
        volume = made.create_volume(owner, "demo-vol", 100)
        try:
            with _get_pg_pool().connection() as conn:
                conn.execute(
                    "UPDATE volumes SET created_at=EXTRACT(EPOCH FROM clock_timestamp())-7300 "
                    "WHERE volume_id=%s",
                    (volume["volume_id"],),
                )
            engine.auto_billing_cycle()
            with _get_pg_pool().connection() as conn:
                began, ended, seconds, micros = conn.execute(
                    """SELECT period_start, period_end, duration_seconds, amount_micros
                         FROM billing_cycles WHERE job_id=%s""",
                    (volume["volume_id"],),
                ).fetchone()
                published = conn.execute("""SELECT extract(epoch FROM b.published_at)::float8
                         FROM live_price_book l
                         JOIN price_books b ON b.book_version = l.book_version""").fetchone()[0]
                # The volume is two hours older than the dearer config: the tick
                # charges the rate in force then, and stops where it changed.
                then, until = volumes.storage_rate_over(conn, began, ended)
                assert ended <= published and until == ended and then != 45_000
                # From the publish on, the dearer rate.
                assert volumes.storage_rate_over(conn, published, published + 60) == (
                    45_000,
                    published + 60,
                )
            gb_months = 100 * seconds / (730 * 3600)
            assert micros == pytest.approx(gb_months * then, abs=1)
        finally:
            with _get_pg_pool().connection() as conn:
                conn.execute("DELETE FROM billing_cycles WHERE job_id=%s", (volume["volume_id"],))
                conn.execute("DELETE FROM volumes WHERE volume_id=%s", (volume["volume_id"],))
    assert volumes.storage_rate_micros() == 30_000


# ── Top-ups ─────────────────────────────────────────────────────────


def test_the_smallest_top_up_on_every_route():
    from fastapi import HTTPException
    from pydantic import ValidationError

    from ai_assistant import _min_topup_cad
    from routes.billing import AutoTopupConfig, _validate_topup_amount
    from routes.health import _dashboard_html

    _validate_topup_amount(7.0, ORDINARY)
    AutoTopupConfig(amount_cad=7.0)
    with config_in_force({"min_credit_purchase_micros": 10_000_000}, reason="a $10 top-up"):
        with pytest.raises(HTTPException) as caught:
            _validate_topup_amount(7.0, ORDINARY)
        assert caught.value.status_code == 400
        assert "The minimum top-up is $10.00" in caught.value.detail
        with pytest.raises(ValidationError, match=r"\$10\.00"):
            AutoTopupConfig(amount_cad=7.0)
        _validate_topup_amount(7.0, {**ORDINARY, "role": "admin"})  # an admin is exempt
        assert "amount < 10)" in _dashboard_html()
        assert _min_topup_cad() == 10.0
    _validate_topup_amount(7.0, ORDINARY)


# ── The failure credit ──────────────────────────────────────────────


def test_the_failure_credit_hours():
    from db import pg_transaction
    from host_failures import credit_terms

    with pg_transaction() as conn:
        _version, terms = credit_terms(conn, None)
    assert terms.failure_credit_micros(2_000_000) == 2_000_000
    with config_in_force({"failure_credit_hours": 3}, reason="three hours' credit"):
        with pg_transaction() as conn:
            _version, terms = credit_terms(conn, None)
        assert terms.failure_credit_hours == 3
        assert terms.failure_credit_micros(2_000_000) == 6_000_000


def test_the_owner_changes_a_billing_number_through_the_admin_route(world):
    """``POST /api/admin/price-book/configs`` previews, refuses and saves the new settings."""
    from fastapi.testclient import TestClient

    from api import app
    from tests._db_helpers import config_back_to, newest_test_config, publish_test_book

    client = TestClient(app)
    admin = {
        "Authorization": "Bearer "
        + (os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production")
    }
    provider_id = _earning_provider(world)
    before = newest_test_config()
    body = {"changes": {"payout_minimum_micros": 15_000_000}, "reason": "a $15 minimum"}

    preview = client.post("/api/admin/price-book/configs", json=body, headers=admin)
    assert preview.status_code == 200, preview.text
    shown = preview.json()["preview"]
    assert shown["settings"]["payout_minimum_micros"] == {
        "in_force": 20_000_000,
        "new": 15_000_000,
    }, shown["settings"]
    assert shown["billing_copy"]["quotes_new"] is False, "the published copy still says $20"

    refused = client.post(
        "/api/admin/price-book/configs",
        json={"changes": {"payout_minimum_micros": 25_000_000}, "reason": "outside the range"},
        headers=admin,
    )
    assert 400 <= refused.status_code < 500, refused.text
    assert "payout_minimum_micros" in refused.text

    try:
        saved = client.post(
            "/api/admin/price-book/configs",
            json={**body, "confirm": True, "based_on": shown["based_on"]},
            headers=admin,
        )
        assert saved.status_code == 200, saved.text
        assert "Withdrawals start at $20.00" in _refusal(provider_id), "in force at the publish"
        publish_test_book()
        assert "Withdrawals start at $15.00" in _refusal(provider_id)
    finally:
        config_back_to(before, reason="the admin route demo")
    assert "Withdrawals start at $20.00" in _refusal(provider_id)
