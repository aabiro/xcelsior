"""Automatic top-up charges a wallet that ran out, not only one that is running low.

Found on 25 December 2026: the sweep read active wallets only. A wallet whose
balance reaches zero is suspended by the charge that emptied it, so a wallet
that went from above its threshold to zero between two sweeps, or whose top-up
was turned on after it ran out, was never charged: the page said top-up was on
and the account stayed stopped.

A wallet held for fraud or by an admin is never charged. The rule is the one a
deposit reads to bring a wallet back (``_reactivate_after_credit``), so a
wallet is charged only when the deposit will bring it back.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_API_TOKEN", "")
os.environ.setdefault("XCELSIOR_ENV", "test")

import pytest

from billing import cad_to_micros
from tests.test_automatic_top_up_survives_declines_outages_and_repeats import (  # noqa: F401
    START_CAD,
    THRESHOLD_CAD,
    TOPUP_CAD,
    _confirm,
    _decline,
    _sql,
    _wallet,
    bank,
    clock,
    customer,
    engine,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("XCELSIOR_POSTGRES_DSN"), reason="needs the test database"
)


def _spend_it_all(engine, customer_id: str) -> None:  # noqa: F811
    with engine._conn() as conn:
        result = engine._charge_on_connection(
            conn, customer_id, START_CAD, job_id="", description="the last of the balance"
        )
    assert result["charged"]
    assert _wallet(customer_id, "status") == "suspended"
    assert _wallet(customer_id, "balance_micros") == 0


def _suspend(customer_id: str, reason: str | None) -> None:
    _sql(
        "UPDATE wallets SET status = 'suspended', suspension_reason = %s WHERE customer_id = %s",
        reason,
        customer_id,
    )


def _last_intent(customer_id: str) -> str:
    return _sql(
        "SELECT stripe_intent_id FROM payment_intents WHERE customer_id = %s "
        "ORDER BY created_at DESC LIMIT 1",
        customer_id,
    )[0][0]


def test_a_wallet_that_reached_zero_is_charged_once_and_comes_back(
    engine, customer, bank, clock  # noqa: F811
):
    _spend_it_all(engine, customer)
    assert _wallet(customer, "zero_since") is not None

    assert engine.check_low_balance_and_topup()["topped_up"] == 1
    for _ in range(3):  # not confirmed yet: never a second charge
        clock(3600)
        assert engine.check_low_balance_and_topup()["topped_up"] == 0
    assert bank.reached_the_bank == 1

    _confirm(_last_intent(customer))
    assert _wallet(customer, "balance_micros") == cad_to_micros(TOPUP_CAD)
    assert _wallet(customer, "status") == "active"
    assert _wallet(customer, "zero_since") is None


def test_a_threshold_of_zero_tops_up_when_the_balance_reaches_it(
    engine, customer, bank  # noqa: F811
):
    engine.configure_auto_topup(customer, True, TOPUP_CAD, 0.0)
    assert engine.check_low_balance_and_topup()["topped_up"] == 0
    _spend_it_all(engine, customer)
    assert engine.check_low_balance_and_topup()["topped_up"] == 1


def test_a_wallet_suspended_with_some_balance_left_is_charged(engine, customer, bank):  # noqa: F811
    """A charge larger than the balance suspends the wallet and leaves the balance."""
    _suspend(customer, "low_balance")
    assert engine.check_low_balance_and_topup()["topped_up"] == 1
    _confirm(_last_intent(customer))
    assert _wallet(customer, "status") == "active"


@pytest.mark.parametrize("empty", [True, False])
@pytest.mark.parametrize("reason", ["fraud", "admin"])
def test_a_wallet_held_for_another_reason_is_never_charged(
    engine, customer, bank, reason, empty  # noqa: F811
):
    if empty:
        _spend_it_all(engine, customer)
    _suspend(customer, reason)
    assert engine.check_low_balance_and_topup() == {"topped_up": 0, "warnings": 0, "errors": 0}
    assert bank.requests == []


def test_a_funded_wallet_suspended_with_no_reason_on_record_is_not_charged(
    engine, customer, bank  # noqa: F811
):
    """It may be a hold from before reasons were recorded, and a deposit would not lift it."""
    _suspend(customer, None)
    engine.check_low_balance_and_topup()
    assert bank.requests == []


def test_a_balance_above_the_threshold_is_not_charged_even_when_suspended(
    engine, customer, bank  # noqa: F811
):
    """The threshold is the customer's: their card is not charged above it."""
    engine.configure_auto_topup(customer, True, TOPUP_CAD, START_CAD - 1)
    _suspend(customer, "low_balance")
    engine.check_low_balance_and_topup()
    assert bank.requests == []


def test_a_held_wallet_is_seen_when_the_hold_is_placed_during_the_sweep(
    engine, customer, bank, monkeypatch  # noqa: F811
):
    _spend_it_all(engine, customer)
    read = engine._wallets_due_for_topup

    def held_after_listing(*, customer_id=None):
        due = read(customer_id=customer_id)
        if customer_id is None:
            assert [w["customer_id"] for w in due] == [customer]
            _suspend(customer, "fraud")
        return due

    monkeypatch.setattr(engine, "_wallets_due_for_topup", held_after_listing)
    engine.check_low_balance_and_topup()
    assert bank.requests == []


def test_the_card_of_an_account_suspended_for_abuse_is_not_charged_until_it_is_reinstated(
    engine, customer, bank, clock  # noqa: F811
):
    """That hold is on the account, not the wallet, and the account cannot spend a top-up."""
    from abuse_policy import suspend_account, unsuspend_account

    _spend_it_all(engine, customer)
    suspend_account(identifier=customer, actor="test", reason="abuse")
    try:
        for _ in range(4):
            engine.check_low_balance_and_topup()
            clock(3600)
        assert bank.requests == []
        assert _wallet(customer, "auto_topup_enabled") is True
        assert _wallet(customer, "auto_topup_failures") == 0
    finally:
        unsuspend_account(identifier=customer, actor="test", reason="cleared")
    assert engine.check_low_balance_and_topup()["topped_up"] == 1


def test_nothing_is_charged_when_the_account_cannot_be_checked(
    engine, customer, bank, monkeypatch  # noqa: F811
):
    import abuse_policy

    def unavailable(principal):
        raise RuntimeError("the database did not answer")

    _spend_it_all(engine, customer)
    monkeypatch.setattr(abuse_policy, "account_suspended", unavailable)
    assert engine.check_low_balance_and_topup()["errors"] == 1
    assert bank.requests == []
    assert _wallet(customer, "auto_topup_failures") == 0


def test_every_wallet_the_sweep_charges_is_one_the_deposit_brings_back(
    engine, customer, bank  # noqa: F811
):
    """The two rules are read from one place; here they are compared by what they do."""
    for reason in ("low_balance", None, "fraud"):
        for balance_cad in (0.0, 1.0):
            _sql(
                "UPDATE wallets SET status = 'suspended', suspension_reason = %s, "
                "paid_credit_micros = %s, platform_credit_micros = 0, unfunded_credit_micros = 0 "
                "WHERE customer_id = %s",
                reason,
                cad_to_micros(balance_cad),
                customer,
            )
            charged = bool(engine._wallets_due_for_topup(customer_id=customer))
            with engine._conn() as conn:
                before = cad_to_micros(balance_cad)
                conn.execute(
                    "UPDATE wallets SET paid_credit_micros = paid_credit_micros + 1000000 "
                    "WHERE customer_id = %s",
                    (customer,),
                )
                back = engine._reactivate_after_credit(conn, customer, balance_before_micros=before)
            assert charged == back, (reason, balance_cad)


def test_three_declines_at_zero_turn_it_off_and_charge_nothing(
    engine, customer, bank, clock  # noqa: F811
):
    _spend_it_all(engine, customer)
    bank.answers += [_decline(), _decline(), _decline()]
    for wait in (0, 61, 301, 86400, 86400):
        clock(wait)
        engine.check_low_balance_and_topup()
    assert bank.reached_the_bank == 3
    assert _wallet(customer, "auto_topup_enabled") is False
    assert _wallet(customer, "status") == "suspended"
