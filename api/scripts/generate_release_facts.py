#!/usr/bin/env python3
"""Write the copies of release facts that cannot read them at run time.

``core/release_facts.py`` reads each value from the file that decides it. Two
consumers cannot call it, so they get a written copy:

- the frontend: the Next.js build context is ``api/frontend`` alone, so it reads
  ``api/frontend/src/lib/release-facts.json``;
- ``api/mcp/server.json`` and ``api/mcp/server.github.json``: the MCP
  registry reads these as published. The GitHub namespace uses the same
  hosted metadata as the DNS namespace;
- the wizard: it ships to hosts without the repository, so the share it
  quotes is written into ``api/wizard/src/take-rate.generated.ts``;
- the public docs that state the share: the billing page's provider terms
  (what a host keeps, the first-withdrawal hold, the smallest withdrawal,
  :data:`BILLING_TERMS`) and the earn page's deal (:data:`EARN_TERMS`), each
  written between two marker comments.

Every written figure is true in both states of the take ladder switch (one
share while every host pays the same take, each level's or the range while
they differ), so generating never refuses. Other copy names no figure and
points to the billing page.

Run it after changing a source (a package version, install.sh's wizard pin,
``npm run surface:update``, or ``core/take_in_force.json`` after a new pricing
config is in force)::

    python3 api/scripts/generate_release_facts.py

``--check`` writes nothing and exits 1 when a copy is stale.
``tests/test_release_facts.py`` runs the check.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core"))

import release_facts as facts  # noqa: E402

FRONTEND_FACTS = ROOT / "api" / "frontend" / "src" / "lib" / "release-facts.json"
REGISTRY_ENTRY = ROOT / "api" / "mcp" / "server.json"
GITHUB_REGISTRY_ENTRY = ROOT / "api" / "mcp" / "server.github.json"
WIZARD_TAKE = ROOT / "api" / "wizard" / "src" / "take-rate.generated.ts"
BILLING_PAGE = ROOT / "api" / "fern" / "pages" / "billing.mdx"
EARN_PAGE = ROOT / "api" / "fern" / "pages" / "earn.mdx"

#: The billing page's written provider terms, between these two lines.
BILLING_BEGIN = (
    "{/* Written by api/scripts/generate_release_facts.py from the pricing config in force "
    "and billing/provider_payouts.py. Edit BILLING_TERMS there, not here. */}"
)
BILLING_END = "{/* End of the written provider terms. */}"
#: What the billing page says a host keeps and when it is paid. ``{hostKeepTerms}``
#: is one figure while every host pays the same take, and each ladder level's
#: while they differ.
BILLING_TERMS = (
    "{hostKeepTerms} A run earns its rate for each second it ran, rounded down to the cent "
    "once for the whole run, however many times it was billed. Earnings land in the "
    "provider balance as they are earned and can be withdrawn from there. A host's first "
    "withdrawal waits {firstWithdrawalHoldDays} days from the first time they ask, and "
    "withdrawals start at {minimumWithdrawal}."
)

#: The earn page's deal: what a host keeps, as the config in force sets it.
EARN_BEGIN = (
    "{/* Written by api/scripts/generate_release_facts.py from the pricing config in force. "
    "Edit EARN_TERMS there, not here. */}"
)
EARN_END = "{/* End of the written share. */}"
EARN_TERMS = "{hostKeepTerms}"


def _json(data: dict) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def frontend_facts() -> str:
    return _json(facts.frontend_facts())


def registry_entry(current: str) -> str:
    entry = json.loads(current)
    entry["version"] = facts.package_version(facts.MCP_SERVER_PACKAGE)
    cli = json.loads(facts.MCP_CLI_PACKAGE.read_text(encoding="utf-8"))
    matched = [p for p in entry.get("packages", []) if p.get("identifier") == cli["name"]]
    if len(matched) != 1:
        raise SystemExit(
            f"{REGISTRY_ENTRY}: expected one {cli['name']} package, found {len(matched)}"
        )
    matched[0]["version"] = cli["version"]
    return _json(entry)


def wizard_take() -> str:
    """The wizard's copy of the share: as short copy writes it, and each ladder level's."""
    keep = facts.host_keep_pct_by_level()
    by_level = ", ".join(f"{level}: {pct}" for level, pct in keep.items())
    return (
        "// Written by api/scripts/generate_release_facts.py from the pricing config in force\n"
        "// (core/take_in_force.json). Do not edit: write it again, and\n"
        "// tests/test_release_facts.py fails until you do.\n"
        "\n"
        "/** What a host keeps of every rental: one figure while every host pays the same\n"
        " * take, the lowest to the highest ladder level's while they differ. */\n"
        f"export const HOST_KEEP_SHARE = {json.dumps(facts.host_keep_figure())};\n"
        "/** What a host keeps at each ladder level, in percent. */\n"
        f"export const HOST_KEEP_PCT_BY_LEVEL = {{ {by_level} }} as const;\n"
    )


def _written(page: Path, current: str, begin: str, end_marker: str, terms: str) -> str:
    start, end = current.find(begin), current.find(end_marker)
    if start < 0 or end < start:
        raise SystemExit(f"{page}: the written terms' markers are missing")
    return current[:start] + f"{begin}\n\n{facts.render(terms)}\n\n" + current[end:]


def billing_page(current: str) -> str:
    """The billing page with its provider terms written from :data:`BILLING_TERMS`."""
    return _written(BILLING_PAGE, current, BILLING_BEGIN, BILLING_END, BILLING_TERMS)


def earn_page(current: str) -> str:
    """The earn page with its deal written from :data:`EARN_TERMS`."""
    return _written(EARN_PAGE, current, EARN_BEGIN, EARN_END, EARN_TERMS)


def outputs() -> dict[Path, str]:
    """Every written copy, as this script would write it now."""
    registry = registry_entry(REGISTRY_ENTRY.read_text(encoding="utf-8"))
    github_entry = json.loads(registry)
    github_entry["name"] = json.loads(GITHUB_REGISTRY_ENTRY.read_text(encoding="utf-8"))["name"]
    github_entry.pop("packages")
    return {
        FRONTEND_FACTS: frontend_facts(),
        REGISTRY_ENTRY: registry,
        GITHUB_REGISTRY_ENTRY: _json(github_entry),
        WIZARD_TAKE: wizard_take(),
        BILLING_PAGE: billing_page(BILLING_PAGE.read_text(encoding="utf-8")),
        EARN_PAGE: earn_page(EARN_PAGE.read_text(encoding="utf-8")),
    }


def stale() -> list[Path]:
    return [
        path
        for path, text in outputs().items()
        if not path.exists() or path.read_text(encoding="utf-8") != text
    ]


def main(argv: list[str]) -> int:
    if argv == ["--check"]:
        behind = stale()
        for path in behind:
            print(f"stale: {path.relative_to(ROOT)}", file=sys.stderr)
        return 1 if behind else 0
    if argv:
        print("usage: generate_release_facts.py [--check]", file=sys.stderr)
        return 2
    for path, text in outputs().items():
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
            print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
