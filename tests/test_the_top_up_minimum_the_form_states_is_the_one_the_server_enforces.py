"""The Add credits form states the floor the server enforces, and that floor is the card processor's.

The form says "The smallest payment we can take is $0.50." as soon as a smaller
amount is typed (owner, 2026-12-09). The server refuses less in
api/routes/billing.py. Xcelsior publishes "No minimum spend", so the only floor
is the least Stripe charges in CAD; a $5 minimum contradicted that and was
dropped the same day.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORM = ROOT / "api" / "frontend" / "src" / "components" / "billing" / "deposit-modal.tsx"
BOUNDS = ROOT / "api" / "frontend" / "src" / "lib" / "topup-bounds.ts"
ROUTE = ROOT / "api" / "routes" / "billing.py"
PRICING_COPY = ROOT / "api" / "frontend" / "src" / "lib" / "i18n" / "en.ts"

#: Stripe's minimum charge in CAD (docs.stripe.com/currencies, "Minimum charge amount by currency").
STRIPE_CAD_MINIMUM = 0.5


def _number(pattern: str, text: str) -> float:
    match = re.search(pattern, text, re.M)
    assert match, pattern
    return float(match.group(1))


def test_the_form_minimum_equals_the_server_minimum():
    form = _number(r"^export const MIN_TOPUP_CAD = ([0-9.]+);$", BOUNDS.read_text())
    server = _number(r"^_MIN_TOPUP_CAD = ([0-9.]+)$", ROUTE.read_text())
    assert form == server


def test_the_form_maximum_equals_the_server_maximum():
    form = _number(r"^export const MAX_TOPUP_CAD = ([0-9.]+);$", BOUNDS.read_text())
    server = _number(r"^_MAX_TOPUP_CAD = ([0-9.]+)$", ROUTE.read_text())
    assert form == server


def test_no_minimum_spend_means_no_floor_above_the_card_processors_own():
    assert '"No minimum spend"' in PRICING_COPY.read_text()
    server = _number(r"^_MIN_TOPUP_CAD = ([0-9.]+)$", ROUTE.read_text())
    assert server <= STRIPE_CAD_MINIMUM


def test_the_form_has_no_other_literal_minimum():
    text = FORM.read_text()
    assert ">= 5 &&" not in text and "minAmount = 5," not in text
    assert "minimum top-up" not in text.lower()
