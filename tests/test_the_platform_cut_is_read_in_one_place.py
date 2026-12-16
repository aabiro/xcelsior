"""The platform's base cut is read from the environment in one place.

Six modules used to read ``XCELSIOR_PLATFORM_CUT`` on their own: settlement
(which validates it), PayPal and Stripe Connect (each a ``PLATFORM_CUT_FRAC``),
the marketplace module, reputation (a per-tier table that fed the provider
copy) and the scheduler. Each parsed it its own way, and only settlement's
parse decided money, so a value settlement refused (``"15%"``) or rounded
differently could still be shown to a host by the others.

Now ``provider_settlement.platform_cut_bps()`` reads it and everything else
asks it: every host pays that one cut at every ladder tier, so the ladder has
no cut of its own. This fails when a second module reads the variable,
defines a platform-cut constant again, or the ladder works out a cut.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
from pathlib import Path

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

ROOT = Path(__file__).resolve().parents[1]

#: The one module that reads the variable.
SOURCE = "billing/provider_settlement.py"
VARIABLE = "XCELSIOR_PLATFORM_CUT"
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


def test_only_settlement_reads_the_platform_cut_variable():
    readers = sorted(
        relative
        for relative, tree in _trees()
        if relative != SOURCE
        and any(
            isinstance(node, ast.Constant) and node.value == VARIABLE for node in ast.walk(tree)
        )
    )
    assert not readers, (
        f"{readers} name {VARIABLE}. Read the cut through "
        "provider_settlement.platform_cut_bps instead, so it is parsed once."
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


@pytest.mark.parametrize("configured, bps", [("0.15", 1500), ("0.12", 1200), (".2", 2000)])
def test_every_reader_follows_the_configured_cut(monkeypatch, configured, bps):
    import provider_expectations as pe
    import scheduler
    from provider_settlement import host_share_bps, platform_cut_bps

    monkeypatch.setenv(VARIABLE, configured)
    assert platform_cut_bps() == bps
    assert host_share_bps() == 10_000 - bps
    assert scheduler.base_platform_cut() == bps / 10_000
    assert pe.host_share() == (10_000 - bps) / 100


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


def test_the_trust_tiers_quote_the_take_rate(monkeypatch):
    from fastapi.testclient import TestClient

    from api import app

    monkeypatch.setenv(VARIABLE, "0.12")
    response = TestClient(app).get("/api/trust-tiers")
    assert response.status_code == 200, response.text
    assert {entry["platform_commission"] for entry in response.json()["tiers"]} == {0.12}
