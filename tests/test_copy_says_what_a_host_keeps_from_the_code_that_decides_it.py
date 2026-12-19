"""Copy says what a host keeps through release facts, never as a typed number.

What a host keeps of a charge is decided by the take in the pricing config in
force (``billing/take_rate.py``): one rate for every host while the take ladder
is off, one per ladder level while it is on. ``core/release_facts.py`` reads it
from its written copy (``core/take_in_force.json``, which
``tests/test_the_take_rate_and_its_ladder_are_config.py`` holds to the config
in force).

Only copy where the figure helps someone decide quotes it, through
``{hostKeepShare}`` (French ``{hostKeepShareFr}``): "80%", or "80% to 88%"
while the levels differ, so it is true in both states. The terms of service
and the dashboard name no figure: the terms point to the published fee, and a
signed-in host sees what they earned.
"""

from __future__ import annotations

import re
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


def test_the_keep_figures_are_read_from_the_take_in_force() -> None:
    from take_terms import load_in_force_copy

    keeps = [(10_000 - bp) / 100 for bp in load_in_force_copy().terms.by_level().values()]
    low, high = min(keeps), max(keeps)
    expected = f"{low:g}%" if low == high else f"{low:g}% to {high:g}%"
    assert facts.host_keep_figure() == expected
    assert facts.render("{hostKeepShare}") == expected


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
        "Copy about what a host keeps types a percentage. Quote {hostKeepShare} "
        "where the figure helps, or point to the billing page:\n" + "\n".join(typed)
    )


def test_the_keep_copy_uses_the_placeholders() -> None:
    share = {"en.ts": "{hostKeepShare}", "fr.ts": "{hostKeepShareFr}"}
    for source in SOURCES:
        text = source.read_text(encoding="utf-8")
        entries = dict(ENTRY.findall(text))
        for key in ("features.payouts_desc", "features.prod_hosting_b1"):
            assert share[source.name] in entries[key], (source.name, key)
        for key in ("terms.s6_p1", "dash.earnings.payouts_desc"):
            assert not re.search(r"\{(hostKeep|takeRate)", entries[key]), (source.name, key)
        # One figure is not every host's while the ladder's levels differ, and
        # the frontend no longer fills it.
        assert not re.search(r"\{(hostKeepPct|takeRatePct)\}", text), source.name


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
