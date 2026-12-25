"""Stripe's list of payments, as the installed library returns it.

Its objects are not dicts and have no ``get``. A plain dict in their place let
the check for paid and never credited deposits pass its test while it could not
find one from Stripe.
"""

from __future__ import annotations

import stripe


def payment_list(payments: list[dict]) -> stripe.ListObject:
    return stripe.ListObject.construct_from(
        {
            "object": "list",
            "url": "/v1/payment_intents",
            "has_more": False,
            "data": [{"object": "payment_intent", **payment} for payment in payments],
        },
        "sk_test_none",
    )


def no_payments(**_question) -> stripe.ListObject:
    return payment_list([])
