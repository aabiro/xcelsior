"""Copy says what a host keeps through release facts, never as a typed number.

What a host keeps of a charge is decided in code: the take rate
(``_DEFAULT_CUT`` in ``billing/provider_settlement.py``), one rate for every
host at every ladder tier. ``core/release_facts.py`` reads it, and copy quotes
``{takeRatePct}`` and ``{hostKeepPct}``, so a typed share cannot drift from it.
"""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path

import release_facts as facts
from tests._source_tree import iter_source_files

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_SRC = ROOT / "api" / "frontend" / "src"
_FRONTEND_SRC_REL = "api/frontend/src/"
SOURCES = (FRONTEND_SRC / "lib" / "i18n" / "en.ts", FRONTEND_SRC / "lib" / "i18n" / "fr.ts")

#: Copy about who keeps what. A percentage in such copy other than 100% is a
#: typed figure.
ABOUT_KEEPING = re.compile(
    r"provider|fournisseur|host|hôte|platform|plateforme|keep|gard|revenue|revenu"
    r"|commission|fee|frais|payout|paiement",
    re.IGNORECASE,
)
PERCENT = re.compile(r"(?<![\d{.,])(\d{1,3})(?:\s| )?%")
ENTRY = re.compile(r'^\s*"([^"]+)":\s*"((?:[^"\\]|\\.)*)"', re.MULTILINE)
#: A page typing a fee or a share next to a number instead of reading copy.
#: 0% is a definition, not a figure.
_FIGURE = r"(?<![\d.])(?!0 ?%)\d{1,2} ?%"
PAGE_FIGURE = re.compile(
    rf"({_FIGURE}[^\"'`\n]{{0,40}}(platform|provider|fournisseur|plateforme))"
    rf"|((platform fee|keeps?|provider share|revenue share)[^\"'`\n]{{0,30}}{_FIGURE})",
    re.IGNORECASE,
)


def test_the_keep_figures_are_read_from_the_code_that_decides_them() -> None:
    import ladder
    from provider_settlement import _DEFAULT_CUT

    base_bps = int(Decimal(_DEFAULT_CUT) * 10_000)
    assert facts.take_rate_pct() == base_bps / 100
    assert facts.host_keep_pct() == (10_000 - base_bps) / 100
    assert {ladder.cut_bps_for(tier) for tier in ladder.TIER_KEYS} == {base_bps}
    assert facts.render("{takeRatePct}/{hostKeepPct}") == (
        f"{facts.take_rate_pct():g}/{facts.host_keep_pct():g}"
    )


def test_translations_quote_what_a_host_keeps_through_placeholders() -> None:
    typed: list[str] = []
    for source in SOURCES:
        for key, value in ENTRY.findall(source.read_text(encoding="utf-8")):
            if not ABOUT_KEEPING.search(value):
                continue
            figures = [int(n) for n in PERCENT.findall(value) if int(n) != 100]
            if figures:
                typed.append(f"{source.name} {key}: {figures} in {value!r}")
    assert not typed, (
        "Copy about what a host keeps types a percentage. Quote {hostKeepPct} "
        "or {takeRatePct} instead:\n" + "\n".join(typed)
    )


def test_the_keep_copy_uses_the_placeholders() -> None:
    for source in SOURCES:
        entries = dict(ENTRY.findall(source.read_text(encoding="utf-8")))
        for key in (
            "features.payouts_desc",
            "features.prod_hosting_b1",
            "dash.earnings.payouts_desc",
            "terms.s6_p1",
        ):
            assert "{hostKeepPct}" in entries[key], (source.name, key)
        assert "{takeRatePct}" in entries["terms.s6_p1"], source.name
        for gone in ("{keepStartPct}", "{keepTopPct}", "{introFeeDays}"):
            assert not any(gone in value for value in entries.values()), (source.name, gone)


def test_pages_do_not_type_a_fee_or_a_share() -> None:
    typed: list[str] = []
    pages = (
        (path, rel.removeprefix(_FRONTEND_SRC_REL))
        for suffix in ("*.ts", "*.tsx")
        for path, rel in iter_source_files(suffix, include_prefixes=(_FRONTEND_SRC_REL,))
        if rel.startswith(_FRONTEND_SRC_REL)
    )
    for path, relative in pages:
        if "__tests__/" in relative or ".test." in relative or relative.startswith("lib/i18n/"):
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if PAGE_FIGURE.search(line):
                typed.append(f"{relative}:{number}: {line.strip()}")
    assert (
        not typed
    ), "A page types a fee or share; put it in copy with a placeholder:\n" + "\n".join(typed)
