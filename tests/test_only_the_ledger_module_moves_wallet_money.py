"""Only ``billing/double_entry.py`` moves a customer's money, and nothing names what it replaced.

Migration 202 is a clean cutover: ``wallet_transactions`` is dropped, the
wallet balance is generated from three credit columns, and the ledger has one
writer. A query left behind against the old table fails at run time, often
inside an ``except`` that turns the failure into an empty result, and a second
writer of the ledger or the credit columns could move money without the
postings that explain it. These checks read the tree, so they fail on the
commit that brings either back.
"""

from __future__ import annotations

import ast
import pathlib
import re
import subprocess

REPO = pathlib.Path(__file__).resolve().parent.parent

CODE_SUFFIXES = (".py", ".sh", ".sql", ".ts", ".tsx", ".js", ".yml", ".yaml", ".json")

#: The migration that drops the old table, and the test that proves its
#: conversion, must name it; archived records describe the past. The dry run
#: reads the old table, read-only, before the deploy that drops it; delete it
#: once production has run migration 200.
MAY_NAME_THE_OLD_TABLE = (
    "api/migrations/versions/",
    "archive/",
    "api/scripts/ledger_conversion_dry_run.py",
    "tests/test_the_ledger_replaces_the_wallet_rows.py",
    "tests/test_ledger_conversion_dry_run_refuses_what_the_migration_refuses.py",
    "tests/test_only_the_ledger_module_moves_wallet_money.py",
)


def _tree() -> list[str]:
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return [
        path
        for path in listed
        if path.endswith(CODE_SUFFIXES) and "node_modules/" not in path and (REPO / path).is_file()
    ]


def _read(path: str) -> str:
    return (REPO / path).read_text(encoding="utf-8", errors="replace")


def test_no_code_names_the_dropped_wallet_rows_table():
    pattern = re.compile(r"(?<![A-Za-z0-9_])wallet_transactions(?![A-Za-z0-9_])")
    offenders = [
        path
        for path in _tree()
        if not path.startswith(MAY_NAME_THE_OLD_TABLE) and pattern.search(_read(path))
    ]
    assert not offenders, f"these still name the dropped wallet_transactions table: {offenders}"


def test_the_removed_wallet_helpers_are_gone():
    removed = re.compile(
        r"reset_wallet_testing_state|resetWalletTestingState|/reset-testing"
        r"|\b_credit_wallet\b|\bTEST_MODE_CREDIT_KEY_PREFIX\b"
    )
    offenders = [
        path
        for path in _tree()
        if path != "tests/test_only_the_ledger_module_moves_wallet_money.py"
        and not path.startswith(("api/migrations/versions/", "archive/"))
        and removed.search(_read(path))
    ]
    assert not offenders, f"these still use a removed wallet helper: {offenders}"


def test_host_pay_reads_how_a_job_was_funded_from_the_ledger_only():
    module = ast.parse(_read("billing/provider_payouts.py"))
    defined = {
        node.name
        for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert "_funding" in defined
    assert not defined & {"_funded", "charged_at"}, defined & {"_funded", "charged_at"}
    imports_old = re.compile(r"provider_payouts\s+import[^\n]*\b(_funded|charged_at)\b")
    offenders = [p for p in _tree() if p.endswith(".py") and imports_old.search(_read(p))]
    assert not offenders, offenders


def _writers(pattern: str) -> set[str]:
    compiled = re.compile(pattern, re.IGNORECASE)
    return {
        path
        for path in _tree()
        if path.endswith(".py")
        and not path.startswith(("tests/", "api/migrations/versions/", "archive/"))
        and compiled.search(_read(path))
    }


def test_only_the_ledger_module_writes_ledger_rows():
    assert _writers(r"INSERT\s+INTO\s+ledger_(transactions|postings)\b") == {
        "billing/double_entry.py"
    }


def test_only_the_ledger_module_writes_the_wallet_credit_columns():
    assert _writers(r"\b(paid|platform|unfunded)_credit_micros\s*=(?!=)") == {
        "billing/double_entry.py"
    }


def test_no_code_sets_the_generated_balance():
    assert _writers(r"\bSET\s+balance_micros\b|,\s*balance_micros\s*=\s*%s") == set()


def test_only_the_notice_module_writes_payment_notices():
    assert _writers(r"INSERT\s+INTO\s+payment_notices\b") == {"billing/payment_notices.py"}


def test_only_the_platform_ledger_module_writes_host_money():
    """Migration 220 gives a host's money the same rule: one writer of its
    postings and of the balances they move."""

    assert _writers(r"INSERT\s+INTO\s+platform_ledger_(transactions|postings)\b") == {
        "billing/platform_ledger.py"
    }
    assert _writers(r"(INSERT\s+INTO|UPDATE)\s+provider_balances\b") == {
        "billing/platform_ledger.py"
    }
