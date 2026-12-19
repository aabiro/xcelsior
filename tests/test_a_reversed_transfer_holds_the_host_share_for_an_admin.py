"""A withdrawal the platform takes back holds what it paid for, once, until an admin decides.

Only the platform reverses a Stripe transfer (an operator taking a payout back
in the dashboard). Putting the money straight back on the host's balance would
pay it out again on the next withdrawal, so each job the withdrawal paid for is
held for an admin to pay back or forfeit, and a deduction it netted is owed
again. The platform ledger records the money coming back. A redelivery changes
nothing, and a partial reversal is left for a person.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import provider_payouts as payouts
from stripe_connect import StripeConnectManager
from tests.test_host_money_is_kept_in_the_platform_ledger import _balanced, _types
from tests.test_provider_payouts import (  # noqa: F401
    _accrue,
    _no_hold,
    _rows,
    _splits,
    provider,
    stripe_fake,
)


def _held(provider_id: str) -> list[dict]:
    return [
        row for row in payouts.list_held_earnings(limit=500) if row["provider_id"] == provider_id
    ]


def _reverse(transfer_id: str, cents: int) -> None:
    StripeConnectManager()._handle_transfer_reversed(
        {"id": transfer_id, "amount_reversed": cents, "metadata": {}}
    )


def test_a_reversed_withdrawal_holds_what_it_paid_once_until_an_admin_decides(
    provider, stripe_fake
):
    _no_hold(provider.provider_id)
    job = provider.job(10_000)  # $85 earned
    _accrue(provider)
    payouts.add_deduction(provider.provider_id, amount_cad="20", reason="dispute", actor="admin-1")
    paid = payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    assert (paid["status"], paid["amount_micros"]) == ("paid", 65_000_000), paid.get("error")
    [transfer] = stripe_fake.transfers
    before = _balanced(provider.provider_id)

    # Part of the transfer taken back: which jobs is not knowable, so nothing moves.
    _reverse(transfer["id"], 1_000)
    assert _balanced(provider.provider_id) == before
    assert {row["settlement_status"] for row in _splits(provider.provider_id)} == {"paid"}

    _reverse(transfer["id"], 6_500)
    assert _balanced(provider.provider_id) == {
        "available_micros": -20_000_000,  # the dispute is owed again
        "held_micros": 85_000_000,  # the job waits for an admin
        "withdrawing_micros": 0,
    }
    [row] = _splits(provider.provider_id)
    assert (row["settlement_status"], row["withdrawal_id"]) == ("manual_review", None)
    assert [h["job_id"] for h in _held(provider.provider_id)] == [job]
    assert payouts.get_balance(provider.provider_id)["paid_micros"] == 0

    _reverse(transfer["id"], 6_500)  # a redelivery
    assert _types(provider.provider_id).count("withdrawal_reversed") == 1
    assert len(_held(provider.provider_id)) == 1

    assert payouts.resolve_held_earning(job, pay=True, actor="admin-1") == 1
    assert _balanced(provider.provider_id)["available_micros"] == 65_000_000
    again = payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    assert (again["status"], again["earnings_micros"], again["adjustments_micros"]) == (
        "paid",
        85_000_000,
        -20_000_000,
    )
    assert _balanced(provider.provider_id) == {
        "available_micros": 0,
        "held_micros": 0,
        "withdrawing_micros": 0,
    }


def test_a_reversed_withdrawal_can_be_forfeited(provider, stripe_fake):
    _no_hold(provider.provider_id)
    job = provider.job(10_000)
    _accrue(provider)
    payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    _reverse(stripe_fake.transfers[0]["id"], 8_500)
    assert payouts.resolve_held_earning(job, pay=False, actor="admin-1") == 1
    assert _balanced(provider.provider_id) == {
        "available_micros": 0,
        "held_micros": 0,
        "withdrawing_micros": 0,
    }
    assert _types(provider.provider_id)[-2:] == ["withdrawal_reversed", "host_forfeit"]


def test_a_reversal_of_a_transfer_that_paid_no_withdrawal_changes_nothing(provider):
    provider.job(10_000)
    _accrue(provider)
    before = _balanced(provider.provider_id)
    _reverse("tr_paid_nothing_here", 8_500)
    assert _balanced(provider.provider_id) == before
    assert (
        _rows(
            "SELECT 1 FROM platform_ledger_transactions WHERE tx_type = 'withdrawal_reversed' "
            "AND provider_id = %s",
            (provider.provider_id,),
        )
        == []
    )
