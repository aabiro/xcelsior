"""The Add credits form states the minimum the server enforces, and that minimum is $5.00.

The owner set a $5.00 minimum top-up on 2026-12-15, validated by the server on
every payment route. It replaced the card processor's $0.50 floor, which had
stood since 2026-12-09 because the site promised "No minimum spend"; that copy
now says "No minimum usage", which stays true. The form says "The minimum
top-up is $5.00." as soon as a smaller amount is typed.

Since migration 224 the minimum is the pricing config's
``min_credit_purchase_micros``, which the server reads through
``routes.billing.min_topup_micros`` and the form quotes from release-facts.json,
written from the config's written copy (``core/billing_terms_in_force.json``).
The copy follows production's config; the API's startup check warns while it
differs from the config in force, so here the form is held to the copy.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORM = ROOT / "api" / "frontend" / "src" / "components" / "billing" / "deposit-modal.tsx"
BOUNDS = ROOT / "api" / "frontend" / "src" / "lib" / "topup-bounds.ts"
ROUTE = ROOT / "api" / "routes" / "billing.py"
I18N = ROOT / "api" / "frontend" / "src" / "lib" / "i18n"
LIGHTNING_BOUNDS = ROOT / "api" / "frontend" / "src" / "lib" / "lightning-bounds.ts"
FACTS = ROOT / "api" / "frontend" / "src" / "lib" / "release-facts.json"

#: The minimum the owner set on 2026-12-15.
DECIDED_MINIMUM_CAD = 5.0


def _number(pattern: str, text: str) -> float:
    match = re.search(pattern, text, re.M)
    assert match, pattern
    return float(match.group(1))


def _server_minimum() -> float:
    from routes.billing import min_topup_micros

    return min_topup_micros() / 1_000_000


def test_the_form_minimum_is_the_copy_of_the_one_the_server_reads():
    from billing_terms import load_in_force_copy

    bounds = BOUNDS.read_text()
    assert "export const MIN_TOPUP_CAD: number = releaseFacts.minimumTopUpAmount;" in bounds
    copy = load_in_force_copy().terms.min_credit_purchase_micros / 1_000_000
    assert json.loads(FACTS.read_text())["minimumTopUpAmount"] == copy
    route = ROUTE.read_text()
    assert "billing_terms_in_force().min_credit_purchase_micros" in route


def test_the_form_maximum_equals_the_server_maximum():
    from billing_terms import MAX_TOPUP_MICROS
    from routes.billing import _MAX_TOPUP_CAD

    form = _number(r"^export const MAX_TOPUP_CAD = ([0-9.]+);$", BOUNDS.read_text())
    assert form == MAX_TOPUP_MICROS / 1_000_000 == _MAX_TOPUP_CAD


def test_the_seeded_minimum_is_the_five_dollars_the_owner_set():
    assert _server_minimum() == DECIDED_MINIMUM_CAD


def test_the_site_no_longer_promises_no_minimum_spend():
    for name in ("en.ts", "en-public.ts"):
        assert '"No minimum spend"' not in (I18N / name).read_text()
    for name in ("fr.ts", "fr-public.ts"):
        assert '"Aucun montant minimum"' not in (I18N / name).read_text()


def test_lightning_and_the_legacy_dashboard_ask_for_no_less_than_the_server_takes():
    from routes.health import _dashboard_html

    server = _server_minimum()
    lightning = _number(
        r"^export const MIN_LIGHTNING_CAD = ([0-9.]+);$", LIGHTNING_BOUNDS.read_text()
    )
    legacy = _number(r"amount < ([0-9.]+)\) \{ showToast\('The minimum top-up", _dashboard_html())
    assert lightning >= server
    assert legacy == server


def test_the_form_has_no_other_literal_minimum():
    text = FORM.read_text()
    assert ">= 5 &&" not in text and "minAmount = 5," not in text
    assert "The minimum top-up is $${money(min)}." in text
