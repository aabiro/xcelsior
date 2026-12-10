"""The Add credits form states the minimum the server enforces, not a copy that drifts.

The form says "The minimum top-up is $5.00." as soon as a smaller amount is
typed (owner, 2026-12-09). The server refuses less in api/routes/billing.py.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORM = ROOT / "api" / "frontend" / "src" / "components" / "billing" / "deposit-modal.tsx"
ROUTE = ROOT / "api" / "routes" / "billing.py"


def _number(pattern: str, text: str) -> float:
    match = re.search(pattern, text, re.M)
    assert match, pattern
    return float(match.group(1))


def test_the_form_minimum_equals_the_server_minimum():
    form = _number(r"^export const MIN_TOPUP_CAD = ([0-9.]+);$", FORM.read_text())
    server = _number(r"^_MIN_TOPUP_CAD = ([0-9.]+)$", ROUTE.read_text())
    assert form == server


def test_the_form_has_no_other_literal_minimum():
    text = FORM.read_text()
    assert ">= 5 &&" not in text and "minAmount = 5," not in text
