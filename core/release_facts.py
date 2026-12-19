"""Figures and versions the product quotes in more than one place.

Each value is read from the one file that decides it, so a copy cannot drift:

- the MCP tool count: ``api/mcp/tool-surface.json``, which ``npm run
  surface:update`` writes from the server's code. Prose quotes it rounded down
  to the ten, as "80+ tools" (``{mcpToolCountFloor}+``), so the claim stays
  true as tools are added; only machine-read surfaces carry the exact count;
- the Xcel AI tool count: the assistant's own tool list;
- a package version: that package's manifest;
- the wizard release every instruction pins, and the SPIRE release:
  ``install.sh``'s pin lines;
- the number of host verification checks ("7 checks"): the length of
  ``VERIFICATION_CHECKS`` in ``hosts/verification.py``;
- the founding cohort ("the first 25 outside hosts"): ``FOUNDING_COHORT_SIZE``
  here, the one place it is decided. ``core/badges.py`` awards the founding
  badge from it;
- the take rate and what a host keeps ("Xcelsior keeps 20%, hosts keep 80%"):
  the pricing config in force (``pricing_configs``, read by
  ``billing/take_rate.py``), through its written copy
  ``core/take_in_force.json`` (``core/take_terms.py``), since this module runs
  with ``core`` alone on its path. While the ladder is on with levels set to
  different takes, no one figure is every host's: :func:`take_rate_pct` and
  :func:`host_keep_pct` refuse. Copy that quotes the share uses
  :func:`host_keep_figure` ("80%", or "80% to 88%" while the levels differ) or
  :func:`host_keep_terms` (a sentence naming each level's), so it is true in
  both states and never refuses to generate. Most copy names no figure at all
  and points to the billing page, which is written from the config in force;
- a provider's first-withdrawal hold ("7 days") and the smallest withdrawal
  ("$20"): ``DEFAULT_FIRST_HOLD_DAYS`` and ``DEFAULT_MINIMUM_CAD`` in
  ``billing/provider_payouts.py``, the defaults a deployment runs with unless
  its environment sets others;
- the currency ("CAD"): ``CURRENCY`` in ``billing/money.py``, the one place
  the code names it, until the pricing engine's ``pricing_config`` holds it.

Code reads these functions. Text that is served (``llms.txt``) holds
placeholders such as ``{mcpToolCount}`` and is rendered when it is read. Files
that cannot read anything at run time (the frontend build, the registry's
``server.json``) get their copy written by
``api/scripts/generate_release_facts.py``, and a test fails when a copy is not
what that script would write.

To fill the placeholders in a document by hand (a launch draft, a deck)::

    python3 core/release_facts.py render path/to/draft.md
"""

from __future__ import annotations

import ast
import json
import re
import sys
import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Callable

from take_terms import BP, LEVELS, InForceCopy, load_in_force_copy, pct

ROOT = Path(__file__).resolve().parents[1]

MCP_SURFACE = ROOT / "api" / "mcp" / "tool-surface.json"
API_PROJECT = ROOT / "pyproject.toml"
MCP_SERVER_PACKAGE = ROOT / "api" / "mcp" / "package.json"
MCP_CLI_PACKAGE = ROOT / "api" / "mcp-cli" / "package.json"
INSTALLER = ROOT / "api" / "scripts" / "install.sh"
VERIFICATION = ROOT / "hosts" / "verification.py"
PAYOUTS = ROOT / "billing" / "provider_payouts.py"
WORKER_AGENT = ROOT / "workers" / "worker_agent.py"
MONEY = ROOT / "billing" / "money.py"

#: How many outside host accounts make the founding cohort: the first this many
#: admitted, by admission time, with Xcelsior's own accounts left out (plan
#: R33, D7). Founding is a permanent badge and title, not a tier floor.
FOUNDING_COHORT_SIZE = 25

_WIZARD_PIN = re.compile(r'^readonly WIZARD_PACKAGE="(@xcelsior-gpu/wizard@\d+\.\d+\.\d+)"$', re.M)


@lru_cache(maxsize=None)
def _manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def mcp_tool_count() -> int:
    """Tools the hosted MCP server publishes to a customer."""
    return len(_manifest(MCP_SURFACE)["tools"])


def mcp_tool_count_floor() -> int:
    """The tool count rounded down to the ten: prose says "80+ tools" from it."""
    return mcp_tool_count() // 10 * 10


def xcel_ai_tool_count() -> int:
    """Tools the in-app assistant can call.

    Imported when asked for: the assistant module is large and imports the
    database layer, which a caller that only wants a version should not pay for.
    """
    from ai_assistant import _build_tools

    return len(_build_tools())


@lru_cache(maxsize=None)
def verification_check_count() -> int:
    """Checks a host must pass to be verified: ``VERIFICATION_CHECKS``' length.

    Read from the source rather than imported: the module imports the host
    metadata layer, which a build that only wants a number should not need.
    """
    tree = ast.parse(VERIFICATION.read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "VERIFICATION_CHECKS" for t in node.targets)
            and isinstance(node.value, ast.List)
        ):
            return len(node.value.elts)
    raise RuntimeError(f"{VERIFICATION} no longer defines VERIFICATION_CHECKS as a list")


def founding_cohort_size() -> int:
    """Outside host accounts in the founding cohort."""
    return FOUNDING_COHORT_SIZE


def _assigned(path: Path, name: str) -> ast.expr:
    """The expression a module assigns to ``name`` at its top level, read without importing it."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return node.value
    raise RuntimeError(f"{path} no longer assigns {name}")


@lru_cache(maxsize=None)
def worker_agent_version() -> str:
    """The worker agent's own version (``VERSION`` in ``workers/worker_agent.py``), read without importing it."""
    return str(ast.literal_eval(_assigned(WORKER_AGENT, "VERSION")))


class NoOneTake(RuntimeError):
    """Copy asked for one take while the ladder's levels pay different ones."""


@lru_cache(maxsize=None)
def take_in_force() -> InForceCopy:
    """The take terms in force, as their written copy holds them (``core/take_in_force.json``)."""
    return load_in_force_copy()


def _one_take_bp() -> int:
    terms = take_in_force().terms
    if terms.single_bp is None:
        raise NoOneTake(
            "the ladder is on and its levels pay different takes, so no one take is every "
            "host's: copy names each level's ({takeRatePctOperator}, ...; host_keep_terms())"
        )
    return terms.single_bp


def take_rate_pct() -> int | float:
    """What Xcelsior keeps of every rental, in percent: 20.

    The one take every host pays under the config in force; refused
    (:class:`NoOneTake`) while the ladder's levels pay different takes.
    """
    return pct(_one_take_bp())


def host_keep_pct() -> int | float:
    """What a host keeps of every rental, in percent: 80. Refused like :func:`take_rate_pct`."""
    return pct(BP - _one_take_bp())


def take_rate_pct_by_level() -> dict[str, int | float]:
    """What Xcelsior keeps at each ladder level, in percent."""
    return {level: pct(bp) for level, bp in take_in_force().terms.by_level().items()}


def host_keep_pct_by_level() -> dict[str, int | float]:
    """What a host keeps at each ladder level, in percent."""
    return {level: pct(BP - bp) for level, bp in take_in_force().terms.by_level().items()}


def host_keep_figure(locale: str = "en") -> str:
    """What a host keeps of every rental, as short copy writes it: "80%".

    True for every host in both states of the ladder switch: one figure while
    every host pays the same take, the lowest to the highest level's ("80% to
    88%") while the levels differ. French writes "80 %" and "80 % à 88 %".
    """
    keeps = host_keep_pct_by_level()
    low, high = min(keeps.values()), max(keeps.values())

    def written(value: int | float) -> str:
        return f"{value} %".replace(".", ",") if locale == "fr" else f"{value}%"

    if low == high:
        return written(low)
    return (
        f"{written(low)} à {written(high)}"
        if locale == "fr"
        else f"{written(low)} to {written(high)}"
    )


def _listed(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def host_keep_terms() -> str:
    """What a host keeps, in one sentence that is true for every host.

    One figure while every host pays the same take; each level's while the
    ladder's levels differ.
    """
    if take_in_force().terms.single_bp is not None:
        return (
            f"A host keeps {host_keep_pct()}% of every rental and Xcelsior keeps "
            f"{take_rate_pct()}%: one rate for every host, at every ladder level, from the "
            "first rental."
        )
    keeps = host_keep_pct_by_level()
    return (
        "What a host keeps of every rental rises with its ladder level: "
        + _listed([f"{keeps[level]}% as {_article(level)} {level.title()}" for level in LEVELS])
        + ". Xcelsior keeps the rest, and a run keeps the take it was placed at."
    )


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


@lru_cache(maxsize=None)
def first_withdrawal_hold_days() -> int | float:
    """How long a provider's first withdrawal waits, in days: 7."""
    from decimal import Decimal

    days = Decimal(str(ast.literal_eval(_assigned(PAYOUTS, "DEFAULT_FIRST_HOLD_DAYS"))))
    return int(days) if days == int(days) else float(days)


@lru_cache(maxsize=None)
def minimum_withdrawal() -> str:
    """The smallest withdrawal, as copy writes it: "$20"."""
    from decimal import Decimal

    amount = Decimal(str(ast.literal_eval(_assigned(PAYOUTS, "DEFAULT_MINIMUM_CAD"))))
    return f"${int(amount)}" if amount == int(amount) else f"${amount:.2f}"


@lru_cache(maxsize=None)
def api_version() -> str:
    with API_PROJECT.open("rb") as fh:
        return tomllib.load(fh)["project"]["version"]


def package_version(manifest: Path) -> str:
    return _manifest(manifest)["version"]


@lru_cache(maxsize=None)
def wizard_package() -> str:
    """The provider setup wizard every instruction pins: the release install.sh runs.

    Not ``api/wizard/package.json``: the source tree may already carry the next,
    unpublished version, and a pin has to name one people can install.
    install.sh needs the literal anyway (it runs on a provider's host, which has
    no repository), so that line is where the released version is recorded.
    """
    match = _WIZARD_PIN.search(INSTALLER.read_text(encoding="utf-8"))
    if match is None:
        raise RuntimeError(f"{INSTALLER} no longer pins the wizard to a release")
    return match.group(1)


@lru_cache(maxsize=None)
def spire_version() -> str:
    """The SPIRE release: install.sh pins the host agent's tarball (with its
    checksums), and the server images and the rollout script follow it."""
    match = re.search(
        r'^SPIRE_VERSION="(\d+\.\d+\.\d+)"$', INSTALLER.read_text(encoding="utf-8"), re.M
    )
    if match is None:
        raise RuntimeError(f"{INSTALLER} no longer pins SPIRE")
    return match.group(1)


def currency() -> str:
    """The one currency, as ISO 4217 writes it: ``CURRENCY`` in ``billing/money.py``."""
    return str(ast.literal_eval(_assigned(MONEY, "CURRENCY")))


#: Placeholder -> the function that fills it. Only the ones a text uses are
#: computed, so rendering a document that names no assistant count never
#: imports the assistant.
PLACEHOLDERS: dict[str, Callable[[], object]] = {
    "{mcpToolCount}": mcp_tool_count,
    "{mcpToolCountFloor}": mcp_tool_count_floor,
    "{xcelAiToolCount}": xcel_ai_tool_count,
    "{wizardPackage}": wizard_package,
    "{apiVersion}": api_version,
    "{verificationCheckCount}": verification_check_count,
    "{foundingCohortSize}": founding_cohort_size,
    "{takeRatePct}": take_rate_pct,
    "{hostKeepPct}": host_keep_pct,
    **{
        "{takeRatePct" + level.title() + "}": (lambda level=level: take_rate_pct_by_level()[level])
        for level in LEVELS
    },
    **{
        "{hostKeepPct" + level.title() + "}": (lambda level=level: host_keep_pct_by_level()[level])
        for level in LEVELS
    },
    "{hostKeepTerms}": host_keep_terms,
    "{hostKeepShare}": host_keep_figure,
    "{firstWithdrawalHoldDays}": first_withdrawal_hold_days,
    "{minimumWithdrawal}": minimum_withdrawal,
    "{currency}": currency,
}

_PLACEHOLDER = re.compile(r"\{[A-Za-z]+\}")


def render(text: str) -> str:
    """Fill every known placeholder in ``text``; leave other braces alone."""
    for token in set(_PLACEHOLDER.findall(text)) & PLACEHOLDERS.keys():
        text = text.replace(token, str(PLACEHOLDERS[token]()))
    return text


def frontend_facts() -> dict:
    """What the Next.js build reads. Its build context is ``api/frontend`` only."""
    return {
        "$comment": (
            "Written by api/scripts/generate_release_facts.py from the files that "
            "decide each value (core/release_facts.py names them). Do not edit: "
            "regenerate, and tests/test_release_facts.py fails until you do."
        ),
        "mcpToolCount": mcp_tool_count(),
        "mcpToolCountFloor": mcp_tool_count_floor(),
        "verificationCheckCount": verification_check_count(),
        "wizardPackage": wizard_package(),
        "foundingCohortSize": founding_cohort_size(),
        "hostKeepShare": host_keep_figure(),
        "hostKeepShareFr": host_keep_figure("fr"),
        "takeRatePctByLevel": take_rate_pct_by_level(),
        "hostKeepPctByLevel": host_keep_pct_by_level(),
        "currency": currency(),
    }


def _main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "render":
        sys.stdout.write(render(Path(argv[1]).read_text(encoding="utf-8")))
        return 0
    sys.stderr.write("usage: python3 core/release_facts.py render FILE\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
