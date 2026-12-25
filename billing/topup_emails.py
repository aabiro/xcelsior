"""What a customer is told when automatic top-up turns itself off: the app notice and the email.

Drawn by ``email_brand.compose`` like every other email. Both say the same:
the card could not be charged, what the balance is, and how to turn it on
again. ``control_plane/billing_effects.py`` queues and delivers them.
"""

from __future__ import annotations

from decimal import Decimal

from email_brand import Email, RenderedEmail, compose, greeting
from money import MICROS_PER_CAD

SUPPORT = "support@xcelsior.ca"
AUTO_TOPUP_OFF = "Automatic top-up is off"


def _amount(micros: int, *, currency: bool = False) -> str:
    return f"{'CA' if currency else ''}${Decimal(int(micros)) / MICROS_PER_CAD:,.2f}"


def _what_happened(declines: int) -> str:
    return (
        f"We tried to charge your saved card {declines} times in a row and it did not go "
        "through, so automatic top-up is now off."
    )


def auto_topup_off_notice(*, declines: int, balance_micros: int) -> str:
    """The body of the notice in the app."""
    return (
        f"{_what_happened(declines)} Your balance is {_amount(balance_micros)}. "
        "Check your card, then turn automatic top-up on again."
    )


def auto_topup_off(
    name: str | None, *, declines: int, balance_micros: int, amount_micros: int, root: str
) -> RenderedEmail:
    """The email, for the wallet as it was when automatic top-up turned itself off."""
    root = root.rstrip("/")
    next_step = (
        "When your balance runs out, your instances stop."
        if balance_micros > 0
        else "Your balance is at zero, so nothing can run until you add funds."
    )
    return compose(
        Email(
            kind="money",
            subject=AUTO_TOPUP_OFF,
            preview="Your saved card could not be charged.",
            headline=AUTO_TOPUP_OFF,
            greeting=greeting(name),
            lead=(_what_happened(declines), next_step),
            details=(
                ("Your balance", _amount(balance_micros, currency=True)),
                ("Top-up amount", _amount(amount_micros)),
            ),
            details_label="Your wallet",
            action=("Open billing", f"{root}/dashboard/billing"),
            notes=(
                "Check your card or add another one, then turn automatic top-up on again. "
                "You can also add funds yourself at any time.",
                f"Questions? Reply to this email or write to {SUPPORT}.",
            ),
            reason="You're getting this because you turned on automatic top-up for your account.",
            footer_links=(("Privacy", f"{root}/privacy"), ("Terms", f"{root}/terms")),
        ),
        root,
    )
