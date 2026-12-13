"""The currency is named in one place, so it changes in one place, with prices.

The billing rules name it once, as the ``currency`` setting of
``pricing_config``. Until the pricing engine creates that table, the one place is
``CURRENCY`` in ``billing/money.py``. Python code imports it, and the frontend
reads it from ``release-facts.json`` (``api/frontend/src/lib/currency.ts``).
This test fails on a currency literal anywhere else.

Not counted:

- field names that carry the currency in their spelling (``"cad"`` as a dict
  key, ``amount_cad``). They are part of the API's shape, not a choice of
  currency.
- migrations, which are history.
- the GST/HST small-supplier threshold, which Canadian tax law sets in Canadian
  dollars whatever the platform charges in.
"""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PYTHON_EXEMPT = ("tests/", "archive/", "api/migrations/versions/")
THE_ONE_PLACE = "billing/money.py"

#: i18n keys allowed to write the currency, each with its reason.
COPY_ALLOWED = {
    # Canadian tax law sets these thresholds in Canadian dollars.
    "dash.earnings.gst_desc",
    "terms.s6_p3",
    # French writes an amount with its currency mark ("5 $ CA"). The amount is
    # copy, not a price read from the rate card.
    "dash.billing.free_credits_desc",
    "dash.billing.credits_transferring_desc",
}

_SQL_LITERAL = re.compile(r"'cad'", re.I)
_TS_LITERAL = re.compile(r"""(["'`])CAD\1""", re.I)
_COPY_CURRENCY = re.compile(r"\bCAD\b|\$ CA\b")
_I18N_ENTRY = re.compile(r'^\s*"([^"]+)":\s*"(.*)",?\s*$')


def _tracked(*patterns: str) -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "--", *patterns], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    return [ROOT / line for line in out.splitlines() if line]


def _field_name(node: ast.Constant, parents: dict[ast.AST, ast.AST]) -> bool:
    parent = parents.get(node)
    if isinstance(parent, ast.Dict) and any(key is node for key in parent.keys):
        return True
    return (
        isinstance(parent, ast.Call)
        and isinstance(parent.func, ast.Attribute)
        and parent.func.attr == "get"
        and parent.args[:1] == [node]
    )


def test_python_names_the_currency_only_in_billing_money():
    found = []
    for path in _tracked("*.py"):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith(PYTHON_EXEMPT) or rel == THE_ONE_PLACE:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                continue
            if node.value.strip().upper() == "CAD" and not _field_name(node, parents):
                found.append(f"{rel}:{node.lineno}: {node.value!r}")
            elif _SQL_LITERAL.search(node.value):
                found.append(f"{rel}:{node.lineno}: SQL names the currency")
    assert not found, "use money.CURRENCY / money.CURRENCY_LOWER:\n" + "\n".join(found)


def test_the_frontend_and_the_mcp_server_read_the_currency_instead_of_typing_it():
    found = []
    for path in _tracked(
        "api/frontend/src/*.ts", "api/frontend/src/*.tsx", "api/mcp/src/*.ts", "api/mcp-cli/*.ts"
    ):
        rel = path.relative_to(ROOT).as_posix()
        if ".test." in rel or "__tests__" in rel or "/i18n/" in rel:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if _TS_LITERAL.search(line):
                found.append(f"{rel}:{number}: {line.strip()[:100]}")
    assert not found, 'import { CURRENCY } from "@/lib/currency":\n' + "\n".join(found)


def test_interface_copy_takes_the_currency_from_a_placeholder():
    found = []
    for path in _tracked("api/frontend/src/lib/i18n/*.ts"):
        for line in path.read_text(encoding="utf-8").splitlines():
            entry = _I18N_ENTRY.match(line)
            if (
                entry
                and entry.group(1) not in COPY_ALLOWED
                and _COPY_CURRENCY.search(entry.group(2))
            ):
                found.append(f"{path.name}: {entry.group(1)}")
    assert not found, "write {currency} and pass CURRENCY:\n" + "\n".join(found)


def test_the_frontend_copy_of_the_currency_is_billing_moneys():
    import json

    from money import CURRENCY, CURRENCY_LOWER

    facts = json.loads((ROOT / "api/frontend/src/lib/release-facts.json").read_text())
    assert facts["currency"] == CURRENCY
    assert CURRENCY_LOWER == CURRENCY.lower()
