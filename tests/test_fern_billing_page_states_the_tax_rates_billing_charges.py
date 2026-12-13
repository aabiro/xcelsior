"""The Billing page's tax table is ``PROVINCE_TAX_RATES`` from ``billing/billing.py``.

The page told readers Nova Scotia charged 15% HST long after the rate fell to
14% on April 1, 2025, and it left out the three territories. Each row is read
back here, so a rate change fails this test until the page says the same.
"""

from __future__ import annotations

import re
from pathlib import Path

import billing

PAGE = Path(__file__).resolve().parents[1] / "api" / "fern" / "pages" / "billing.mdx"
ROW = re.compile(r"^\| ([A-Z]{2}(?:, [A-Z]{2})*) \| [^|]+ \| ([^|]+) \|$", re.M)


def _page_rates() -> dict[str, float]:
    rates: dict[str, float] = {}
    for codes, rate in ROW.findall(PAGE.read_text(encoding="utf-8")):
        total = sum(float(part) for part in re.findall(r"([\d.]+)%", rate)) / 100
        for code in codes.split(", "):
            assert code not in rates, f"{code} is on the page twice"
            rates[code] = total
    return rates


def test_every_province_and_territory_is_on_the_billing_page_at_the_rate_charged():
    page = _page_rates()
    assert set(page) == set(billing.PROVINCE_TAX_RATES)
    for code, (rate, _description) in billing.PROVINCE_TAX_RATES.items():
        assert abs(page[code] - rate) < 1e-9, (code, page[code], rate)
