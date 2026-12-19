"""The public docs state the host ladder exactly as ``hosts/ladder.py`` runs it.

How often each tier is paid, what reaches it and what costs it are read from
the code here, so a change to the ladder fails this test until the Earn, Trust
and Marketplace pages say the same. What a host keeps is stated once, in the
earn page's deal, written from the pricing config in force by
``api/scripts/generate_release_facts.py``; the Trust and Marketplace pages name
no share and point to it, so a take change or the ladder switch leaves none of
them stating an old share.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import re
from pathlib import Path

import pytest

import ladder
import provider_expectations as pe
from take_terms import load_in_force_copy

PAGES = Path(__file__).resolve().parents[1] / "api" / "fern" / "pages"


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


def test_the_earn_page_states_the_share_and_the_others_point_to_it():
    import release_facts

    assert release_facts.host_keep_terms() in _page("earn")
    for name in ("trust", "marketplace"):
        text = _page(name)
        assert not re.search(r"\bkeeps? \d{1,2} ?%", text), name
        assert "/earn" in text or "/billing" in text, name


def test_the_marketplace_example_cut_is_a_take_in_force():
    page = _page("marketplace")
    takes = set(load_in_force_copy().terms.by_level().values())
    for example in re.findall(r'"platform_cut": ([0-9.]+)', page):
        assert round(float(example) * 10_000) in takes


def test_no_page_says_a_reputation_tier_changes_the_cut_or_the_price():
    for name in ("earn", "trust", "marketplace"):
        text = _page(name)
        assert not re.search(r"\|\s*(Our )?[Cc]ommission\s*\|", text), name
        assert "price premium" not in text.lower(), name
        for stale in ("12%", "92%", "| 8% |", "| 10% |", "85%", "87%", "90%"):
            assert stale not in text, (name, stale)
