"""What the payout emails say: a destination change to a host, a shortfall to the operator.

Drawn by ``email_brand.compose`` like every other email, so each has a
plain-text part in the same order and words, no date in its subject, and the
date once, in its details.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from email_brand import Email, RenderedEmail, compose, greeting, human_date
from money import MICROS_PER_CAD

SUPPORT = "support@xcelsior.ca"


def _amount(micros: int, *, currency: bool = False) -> str:
    return f"{'CA' if currency else ''}${Decimal(int(micros)) / MICROS_PER_CAD:,.2f}"


def _when(value: datetime | str | float | None) -> str:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return value
    return human_date(value)


def destination_changed(
    name: str | None, hint: str, payable_after: datetime | str | float | None, root: str
) -> RenderedEmail:
    """To a host, at the address on file, when their Wise destination changes."""
    root = root.rstrip("/")
    details = [("New destination", hint)]
    starts = _when(payable_after)
    if starts:
        details.append(("Payouts to it start", starts))
    return compose(
        Email(
            kind="host",
            kicker="Payouts",
            subject="Your payout destination was changed",
            preview="If that wasn't you, tell us before the first payout goes out.",
            headline="Your payout destination changed",
            greeting=greeting(name),
            lead=(
                "The Wise account your Xcelsior payouts go to was changed. Payouts to it "
                "wait for a short hold first, so there's time to stop a change you didn't make.",
            ),
            details=tuple(details),
            action=("Review your payouts", f"{root}/dashboard/earnings"),
            notes=(
                f"If you didn't make this change, reply to this email or write to {SUPPORT} "
                "now. No payout goes to the new destination before then.",
            ),
            reason="You're getting this because the payout destination on your account changed.",
            footer_links=(("Privacy", f"{root}/privacy"), ("Terms", f"{root}/terms")),
        ),
        root,
    )


def topup_needed(position: dict, root: str) -> RenderedEmail:
    """To the operator: approved payouts need more than the Wise balance holds.

    Amounts only, nothing that names a provider or an account.
    """
    root = root.rstrip("/")
    shortfall = int(position["shortfall_micros"])
    details = [
        ("Approved payouts", _amount(position["committed_micros"])),
        ("Wise balance", _amount(position["balance_micros"])),
    ]
    if position.get("pending_approval_micros"):
        details += [
            ("Waiting for approval", _amount(position["pending_approval_micros"])),
            ("Add to cover those too", _amount(position["shortfall_if_all_approved_micros"])),
        ]
    return compose(
        Email(
            kind="money",
            kicker="Payouts",
            subject=f"Wise needs {_amount(shortfall)} more to cover approved payouts",
            preview="Wise cancels a transfer that isn't funded within 14 days.",
            caption="Add to your Wise balance",
            headline=_amount(shortfall, currency=True),
            greeting=greeting(None),
            lead=(
                "Approved provider payouts need more than the Wise balance holds. Wise "
                "cancels a transfer that isn't funded within 14 days.",
            ),
            details=tuple(details),
            action=("Open Wise", "https://wise.com/"),
            reason="You're getting this because you run payouts for Xcelsior.",
            footer_links=(("Dashboard", f"{root}/dashboard"),),
        ),
        root,
    )
