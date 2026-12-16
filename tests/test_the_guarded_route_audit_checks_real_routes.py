"""The guarded route-auth audit checks real routes, so its CI step cannot pass by checking nothing.

`api/scripts/audit_route_auth.py --guarded --strict` runs in CI. It checks the
handlers in `GUARDED_ROUTE_HANDLERS`, the ones that act on an account the caller
names. An empty set, or one whose entries no longer name a route, would let the
step pass while checking nothing.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "api" / "scripts" / "audit_route_auth.py"


@pytest.fixture()
def audit():
    spec = importlib.util.spec_from_file_location("audit_route_auth_under_test", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(audit, monkeypatch, *flags: str) -> int:
    monkeypatch.setattr(sys, "argv", ["audit_route_auth.py", *flags])
    return audit.main()


def test_the_guarded_set_names_customer_provider_and_host_routes(audit):
    files = {rel for rel, _ in audit.GUARDED_ROUTE_HANDLERS}
    assert {"routes/billing.py", "routes/payouts.py", "routes/hosts.py"} <= files


def test_every_guarded_handler_exists_and_calls_a_guard(audit, monkeypatch, capsys):
    assert _run(audit, monkeypatch, "--guarded", "--strict") == 0, capsys.readouterr().out


def test_an_entry_that_names_no_route_fails_the_audit(audit, monkeypatch, capsys):
    monkeypatch.setattr(
        audit,
        "GUARDED_ROUTE_HANDLERS",
        audit.GUARDED_ROUTE_HANDLERS | {("routes/billing.py", "a_handler_that_was_renamed")},
    )
    assert _run(audit, monkeypatch, "--guarded", "--strict") == 1
    assert "a_handler_that_was_renamed" in capsys.readouterr().out


def test_an_empty_guarded_set_fails_the_audit(audit, monkeypatch, capsys):
    monkeypatch.setattr(audit, "GUARDED_ROUTE_HANDLERS", frozenset())
    assert _run(audit, monkeypatch, "--guarded", "--strict") == 1
    assert "empty" in capsys.readouterr().out


def test_a_guarded_handler_without_a_guard_fails_the_audit(audit, monkeypatch, capsys):
    monkeypatch.setattr(audit, "GUARD_NAMES", frozenset({"_a_guard_no_handler_calls"}))
    assert _run(audit, monkeypatch, "--guarded", "--strict") == 1
    assert "api_get_wallet" in capsys.readouterr().out
