"""Copy says what a host keeps through release facts, never as a typed number.

What a host keeps of a charge is decided in code: the default platform cut
(``_DEFAULT_CUT`` in ``billing/provider_settlement.py``), the ladder's tier cuts
(``TIER_CUT_BPS`` in ``hosts/ladder.py``) and the new provider's 0% window
(``PROVIDER_INTRO_FEE_DAYS`` in ``workers/scheduler.py``). ``core/release_facts.py``
reads them, and copy quotes ``{keepStartPct}``, ``{keepTopPct}`` and
``{introFeeDays}``. The website said "85% to provider, 15% platform" after the
ladder let a veteran keep 87% and an elite host 90%.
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

#: The terms of service. Their wording is the owner's legal decision, so it is
#: changed by hand when the owner approves new text, not through a placeholder.
LEGAL_KEYS = frozenset({"terms.s6_p1"})

#: Copy about who keeps what. A percentage in such copy other than 100% (the
#: new provider's window keeps everything) is a typed figure.
ABOUT_KEEPING = re.compile(
    r"provider|fournisseur|host|hôte|platform|plateforme|keep|gard|revenue|revenu"
    r"|commission|fee|frais|payout|paiement",
    re.IGNORECASE,
)
PERCENT = re.compile(r"(?<![\d{.,])(\d{1,3})(?:\s| )?%")
ENTRY = re.compile(r'^\s*"([^"]+)":\s*"((?:[^"\\]|\\.)*)"', re.MULTILINE)
#: A page typing a fee or a share next to a number instead of reading copy.
#: 0% (the new provider's window) is a definition, not a figure.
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
    top_bps = min(base_bps, *ladder.TIER_CUT_BPS.values())
    assert facts.keep_start_pct() == (10_000 - base_bps) / 100
    assert facts.keep_top_pct() == (10_000 - top_bps) / 100
    assert facts.keep_start_pct() < facts.keep_top_pct() < 100
    assert facts.intro_fee_days() > 0
    assert facts.render("{keepStartPct}/{keepTopPct}/{introFeeDays}") == (
        f"{facts.keep_start_pct()}/{facts.keep_top_pct()}/{facts.intro_fee_days()}"
    )


def test_translations_quote_what_a_host_keeps_through_placeholders() -> None:
    typed: list[str] = []
    for source in SOURCES:
        for key, value in ENTRY.findall(source.read_text(encoding="utf-8")):
            if key in LEGAL_KEYS or not ABOUT_KEEPING.search(value):
                continue
            figures = [int(n) for n in PERCENT.findall(value) if int(n) != 100]
            if figures:
                typed.append(f"{source.name} {key}: {figures} in {value!r}")
    assert not typed, (
        "Copy about what a host keeps types a percentage. Quote {keepStartPct}, "
        "{keepTopPct} or {introFeeDays} instead:\n" + "\n".join(typed)
    )


def test_the_keep_copy_uses_the_placeholders() -> None:
    for source in SOURCES:
        entries = dict(ENTRY.findall(source.read_text(encoding="utf-8")))
        for key in (
            "features.payouts_desc",
            "features.prod_hosting_b1",
            "dash.earnings.payouts_desc",
        ):
            assert "{keepStartPct}" in entries[key] and "{keepTopPct}" in entries[key], (
                source.name,
                key,
            )
        assert "{introFeeDays}" in entries["dash.hosts.intro_fee"], source.name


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
