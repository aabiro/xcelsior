"""The Add credits form states the minimum the server enforces, and that minimum is $5.00.

The owner set a $5.00 minimum top-up on 2026-12-15, validated by the server on
every payment route. It replaced the card processor's $0.50 floor, which had
stood since 2026-12-09 because the site promised "No minimum spend"; that copy
now says "No minimum usage", which stays true. The form says "The minimum
top-up is $5.00." as soon as a smaller amount is typed.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORM = ROOT / "api" / "frontend" / "src" / "components" / "billing" / "deposit-modal.tsx"
BOUNDS = ROOT / "api" / "frontend" / "src" / "lib" / "topup-bounds.ts"
ROUTE = ROOT / "api" / "routes" / "billing.py"
I18N = ROOT / "api" / "frontend" / "src" / "lib" / "i18n"
LIGHTNING_BOUNDS = ROOT / "api" / "frontend" / "src" / "lib" / "lightning-bounds.ts"
LEGACY_DASHBOARD = ROOT / "api" / "templates" / "dashboard.html"

#: The minimum the owner set on 2026-12-15.
DECIDED_MINIMUM_CAD = 5.0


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


def test_the_server_minimum_is_the_five_dollars_the_owner_set():
    assert _number(r"^_MIN_TOPUP_CAD = ([0-9.]+)$", ROUTE.read_text()) == DECIDED_MINIMUM_CAD


def test_the_site_no_longer_promises_no_minimum_spend():
    for name in ("en.ts", "en-public.ts"):
        assert '"No minimum spend"' not in (I18N / name).read_text()
    for name in ("fr.ts", "fr-public.ts"):
        assert '"Aucun montant minimum"' not in (I18N / name).read_text()


def test_lightning_and_the_legacy_dashboard_ask_for_no_less_than_the_server_takes():
    server = _number(r"^_MIN_TOPUP_CAD = ([0-9.]+)$", ROUTE.read_text())
    lightning = _number(
        r"^export const MIN_LIGHTNING_CAD = ([0-9.]+);$", LIGHTNING_BOUNDS.read_text()
    )
    legacy = _number(
        r"amount < ([0-9.]+)\) \{ showToast\('The minimum top-up", LEGACY_DASHBOARD.read_text()
    )
    assert lightning >= server
    assert legacy == server


def test_the_form_has_no_other_literal_minimum():
    text = FORM.read_text()
    assert ">= 5 &&" not in text and "minAmount = 5," not in text
    assert "The minimum top-up is $${money(min)}." in text
