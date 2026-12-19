"""What a host is taken is decided in one place: ``take_rate.take_for``.

Six modules used to read ``XCELSIOR_PLATFORM_CUT`` on their own: settlement
(which validates it), PayPal and Stripe Connect (each a ``PLATFORM_CUT_FRAC``),
the marketplace module, reputation (a per-tier table that fed the provider
copy) and the scheduler. Each parsed it its own way, and only settlement's
parse decided money, so a value settlement refused (``"15%"``) or rounded
differently could still be shown to a host by the others.

Then ``provider_settlement.platform_cut_bps`` read it and everything else
asked it. Now the take is a setting in the pricing config (migration 221) and
``billing/take_rate.py`` ``take_for`` decides it for a host from the config in
force: the flat take, or the owner's ladder level's while the take ladder is
on. The variable only seeded migration 221 and is compared at startup. This
fails when another module names the variable, anything calls or imports
``platform_cut_bps`` or ``host_share_bps`` again, a module defines a
platform-cut constant, the ladder works out a cut, or a reader shows a take
other than the config in force's.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
from pathlib import Path

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

LEVELS = ("operator", "veteran", "elite", "zenith")
ROOT = Path(__file__).resolve().parents[1]

#: The one module that reads the variable, and the migration it seeded.
SOURCES = (
    "billing/take_rate.py",
    "api/migrations/versions/221_the_take_rate_and_its_ladder_are_config.py",
)
VARIABLE = "XCELSIOR_PLATFORM_CUT"
#: The readers the take had before it was config; nothing may use them again.
RETIRED = {"platform_cut_bps", "host_share_bps"}
#: A module-level name that would hold a copy of the cut.
CONSTANT = re.compile(r"PLATFORM_CUT|PLATFORM_COMMISSION")


def _python_sources() -> list[str]:
    listed = subprocess.run(
        ["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    return [path for path in listed if not path.startswith("tests/")]


def _trees():
    for relative in _python_sources():
        path = ROOT / relative
        if not path.exists():  # deleted in the working tree, not yet committed
            continue
        yield relative, ast.parse(path.read_text(encoding="utf-8"), filename=relative)


def _python_sources_and_tests() -> list[str]:
    return subprocess.run(
        ["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()


def test_only_take_rate_and_its_migration_name_the_platform_cut_variable():
    readers = sorted(
        relative
        for relative, tree in _trees()
        if relative not in SOURCES
        and any(
            isinstance(node, ast.Constant) and node.value == VARIABLE for node in ast.walk(tree)
        )
    )
    assert not readers, (
        f"{readers} name {VARIABLE}. The take is a setting in the pricing config: read "
        "it with take_rate.take_for (or terms_in_force), and the variable only through "
        "take_rate.bootstrap_take_bp."
    )


def test_nothing_reads_the_take_the_old_way():
    """No module, test or helper imports, defines or calls the retired readers."""
    users = []
    for relative in _python_sources_and_tests():
        path = ROOT / relative
        if not path.exists() or relative == "tests/test_the_platform_cut_is_read_in_one_place.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom):
                names = [alias.name for alias in node.names]
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names = [node.name]
            elif isinstance(node, ast.Call):
                func = node.func
                names = [func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")]
            users += [f"{relative}:{node.lineno} {name}" for name in names if name in RETIRED]
    assert not users, (
        f"{users} read the take the old way. Call take_rate.take_for (one host) or "
        "take_rate.take_lookup (many), which read the config in force."
    )


def test_no_module_keeps_a_copy_of_the_cut_in_a_constant():
    copies = []
    for relative, tree in _trees():
        for node in tree.body:
            targets = (
                node.targets
                if isinstance(node, ast.Assign)
                else [node.target] if isinstance(node, ast.AnnAssign) else []
            )
            for target in targets:
                if isinstance(target, ast.Name) and CONSTANT.search(target.id):
                    copies.append(f"{relative}:{node.lineno} {target.id}")
    assert not copies, f"a platform-cut constant is a second copy of the cut: {copies}"


@pytest.mark.parametrize("bps", [1500, 1200])
def test_every_reader_follows_the_take_in_force(bps):
    import scheduler
    import take_rate
    from tests._db_helpers import config_in_force

    with config_in_force(
        {"take_rate_bp": bps, "take_ladder_bp": dict.fromkeys(take_rate.LEVELS, bps)},
        reason=f"every reader follows a take of {bps}",
    ):
        assert take_rate.terms_in_force().flat_bp == bps
        assert take_rate.take_lookup()("anyone").take_rate_bp == bps
        assert scheduler.base_platform_cut() == bps / 10_000
        assert scheduler.marketplace_stats()["platform_cut_pct"] == bps / 10_000


def test_the_ladder_works_out_no_cut():
    """A tier sets payout days and standing; nothing in the ladder names a cut."""
    tree = ast.parse((ROOT / "hosts" / "ladder.py").read_text(encoding="utf-8"))
    named = sorted(
        {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and re.search(r"cut|keep", node.name)
        }
        | {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
            if re.search(r"cut|keep", alias.name)
        }
    )
    assert not named, f"hosts/ladder.py works out a cut: {named}"


def test_the_trust_tiers_quote_the_take_rate():
    from fastapi.testclient import TestClient

    from tests._db_helpers import config_in_force
    from api import app

    with config_in_force(
        {"take_rate_bp": 1200, "take_ladder_bp": dict.fromkeys(LEVELS, 1200)},
        reason="the trust tiers quote the take in force",
    ):
        response = TestClient(app).get("/api/trust-tiers")
    assert response.status_code == 200, response.text
    assert {entry["platform_commission"] for entry in response.json()["tiers"]} == {0.12}
