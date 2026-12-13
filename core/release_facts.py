"""Figures and versions the product quotes in more than one place.

Each value is read from the one file that decides it, so a copy cannot drift:

- the MCP tool count: ``api/mcp/tool-surface.json``, which ``npm run
  surface:update`` writes from the server's code;
- the Xcel AI tool count: the assistant's own tool list;
- a package version: that package's manifest;
- the wizard release every instruction pins, and the SPIRE release:
  ``install.sh``'s pin lines;
- the number of host verification checks ("7 checks"): the length of
  ``VERIFICATION_CHECKS`` in ``hosts/verification.py``;
- the founding cohort ("the first 25 outside hosts"): ``FOUNDING_COHORT_SIZE``
  here, the one place it is decided. ``core/badges.py`` awards the founding
  badge from it;
- what a host keeps ("85% to start, up to 90% as you climb, 100% in your
  first 30 days"): the default platform cut (``_DEFAULT_CUT`` in
  ``billing/provider_settlement.py``), the ladder's tier cuts
  (``TIER_CUT_BPS`` in ``hosts/ladder.py``) and the new provider's 0% window
  (``PROVIDER_INTRO_FEE_DAYS`` in ``workers/scheduler.py``). These are the
  defaults the code ships with; a deployment that overrides one by its
  environment variable should regenerate the copy;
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

ROOT = Path(__file__).resolve().parents[1]

MCP_SURFACE = ROOT / "api" / "mcp" / "tool-surface.json"
API_PROJECT = ROOT / "pyproject.toml"
MCP_SERVER_PACKAGE = ROOT / "api" / "mcp" / "package.json"
MCP_CLI_PACKAGE = ROOT / "api" / "mcp-cli" / "package.json"
INSTALLER = ROOT / "api" / "scripts" / "install.sh"
VERIFICATION = ROOT / "hosts" / "verification.py"
SETTLEMENT = ROOT / "billing" / "provider_settlement.py"
LADDER = ROOT / "hosts" / "ladder.py"
SCHEDULER = ROOT / "workers" / "scheduler.py"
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


def _keep_pct(cut_bps: int) -> int | float:
    keep = (10_000 - cut_bps) / 100
    return int(keep) if keep == int(keep) else keep


@lru_cache(maxsize=None)
def _ladder_cuts_bps() -> tuple[int, int]:
    """The default platform cut and the lowest any ladder tier pays, in basis points.

    Read from the source: the generator runs with ``core`` alone on its path.
    A tier never pays more than the base cut (``ladder.cut_bps_for``).
    """
    from decimal import Decimal

    base = int(Decimal(ast.literal_eval(_assigned(SETTLEMENT, "_DEFAULT_CUT"))) * 10_000)
    tiers = ast.literal_eval(_assigned(LADDER, "TIER_CUT_BPS"))
    return base, min([base, *tiers.values()])


def keep_start_pct() -> int | float:
    """What a host keeps of a charge at the first ladder tier (operator): 85."""
    return _keep_pct(_ladder_cuts_bps()[0])


def keep_top_pct() -> int | float:
    """What a host keeps of a charge at the top of the ladder: 90."""
    return _keep_pct(_ladder_cuts_bps()[1])


@lru_cache(maxsize=None)
def intro_fee_days() -> int:
    """Days of the new provider's 0% platform-fee window: the default of
    ``int(os.environ.get("XCELSIOR_PROVIDER_INTRO_FEE_DAYS", "30"))``."""
    value = _assigned(SCHEDULER, "PROVIDER_INTRO_FEE_DAYS")
    for node in ast.walk(value):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and len(node.args) == 2
        ):
            return int(ast.literal_eval(node.args[1]))
    raise RuntimeError(f"{SCHEDULER} no longer reads PROVIDER_INTRO_FEE_DAYS with a default")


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
    "{xcelAiToolCount}": xcel_ai_tool_count,
    "{wizardPackage}": wizard_package,
    "{apiVersion}": api_version,
    "{verificationCheckCount}": verification_check_count,
    "{foundingCohortSize}": founding_cohort_size,
    "{keepStartPct}": keep_start_pct,
    "{keepTopPct}": keep_top_pct,
    "{introFeeDays}": intro_fee_days,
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
        "verificationCheckCount": verification_check_count(),
        "wizardPackage": wizard_package(),
        "foundingCohortSize": founding_cohort_size(),
        "keepStartPct": keep_start_pct(),
        "keepTopPct": keep_top_pct(),
        "introFeeDays": intro_fee_days(),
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
