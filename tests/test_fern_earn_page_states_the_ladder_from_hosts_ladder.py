"""The public docs state the host ladder exactly as ``hosts/ladder.py`` runs it.

What every tier keeps (one share, the same at every tier), how often each
tier is paid, what reaches it and what costs it are read from the ladder's
table here, so a change to the ladder fails this test until the Earn, Trust
and Marketplace pages say the same.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import re
from pathlib import Path

import pytest

import ladder
import provider_expectations as pe

PAGES = Path(__file__).resolve().parents[1] / "api" / "fern" / "pages"


@pytest.fixture(autouse=True)
def base_cut(monkeypatch):
    # The docs state the take rate the code ships with, not an override.
    monkeypatch.delenv("XCELSIOR_PLATFORM_CUT", raising=False)


def _page(name: str) -> str:
    return (PAGES / f"{name}.mdx").read_text(encoding="utf-8")


def test_the_earn_page_table_is_the_ladder_row_for_row():
    earn = _page("earn")
    for row in pe.ladder_table():
        assert pe.ladder_markdown_row(row) in earn, row["tier"]


def test_the_earn_page_states_the_counting_and_demotion_rules():
    earn = _page("earn")
    assert f"at least {ladder.COUNTED_JOB_MIN_SECONDS // 60} minutes" in earn
    assert f"more than {ladder.RENTER_SHARE_CAP_PCT}% of your counted jobs" in earn
    drops, days = ladder.DEMOTION["veteran"]
    assert f"{drops} in {days} days take a Veteran back to Operator" in earn
    drops, days = ladder.DEMOTION["elite"]
    assert ladder.DEMOTION["zenith"] == (drops, days)
    assert f"{drops} in {days} days takes an Elite or Zenith host back to Veteran" in earn


def test_every_page_states_the_one_share_every_host_keeps():
    keeps = {r["keep_pct"] for r in pe.ladder_table()}
    assert len(keeps) == 1, "every ladder tier keeps the same share"
    keep = pe.host_keep_pct()
    for name in ("earn", "trust", "marketplace"):
        text = _page(name)
        assert keep in text, name
        stated = set(re.findall(r"(?<!Xcelsior )\bkeeps? (\d{2})%", text))
        assert stated <= {keep.rstrip("%")}, (name, stated)


def test_the_marketplace_example_cut_is_the_take_rate():
    page = _page("marketplace")
    for example in re.findall(r'"platform_cut": ([0-9.]+)', page):
        assert round(float(example) * 10_000) == ladder.cut_bps_for("operator")


def test_no_page_says_a_reputation_tier_changes_the_cut_or_the_price():
    for name in ("earn", "trust", "marketplace"):
        text = _page(name)
        assert not re.search(r"\|\s*(Our )?[Cc]ommission\s*\|", text), name
        assert "price premium" not in text.lower(), name
        for stale in ("12%", "92%", "| 8% |", "| 10% |", "85%", "87%", "90%"):
            assert stale not in text, (name, stale)
