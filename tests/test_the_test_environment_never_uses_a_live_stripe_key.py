"""Under XCELSIOR_ENV=test no Stripe module uses a live key: Stripe is disabled, loudly.

A script that imports the app with `XCELSIOR_ENV=test` but outside this suite's
conftest still read the developer's `.env` (core/db.py loads it), and with the
Stripe mode defaulting to live it logged "Stripe Connect ENABLED (mode=live, key
prefix sk_live...)". Every place that reads a Stripe secret key now passes it
through `stripe_key_policy.usable_stripe_secret_key`, which refuses a live key
(`sk_live_` or `rk_live_`) in the test environment.

The keys below are fakes with a live prefix; none is a real key.
"""

from __future__ import annotations

import importlib
import logging
import re
import subprocess
import sys
from pathlib import Path

import pytest

from stripe_key_policy import usable_stripe_secret_key

ROOT = Path(__file__).resolve().parents[1]
FAKE_LIVE_SECRET = "sk_live_not_a_real_key_0000000000"
FAKE_LIVE_RESTRICTED = "rk_live_not_a_real_key_0000000000"
FAKE_TEST_SECRET = "sk_test_not_a_real_key_0000000000"

_STRIPE_ENV = (
    "XCELSIOR_STRIPE_MODE",
    "XCELSIOR_STRIPE_SECRET_KEY",
    "XCELSIOR_STRIPE_SANDBOX_SECRET_KEY",
    "XCELSIOR_STRIPE_WEBHOOK_SECRET",
    "XCELSIOR_STRIPE_SANDBOX_WEBHOOK_SECRET",
)


@pytest.fixture()
def reload_module(monkeypatch):
    """Reimport a module under a patched environment, then put the original back.

    The Stripe modules resolve their keys at import time, so each case reimports
    them; the originals are restored so no later test sees a fake key.
    """
    originals: dict[str, object] = {}

    def _reload(name: str, **env: str):
        for key in _STRIPE_ENV:
            monkeypatch.delenv(key, raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        if name not in originals:
            originals[name] = sys.modules.get(name)
        sys.modules.pop(name, None)
        return importlib.import_module(name)

    yield _reload
    monkeypatch.undo()
    for name, original in originals.items():
        if original is not None:
            sys.modules[name] = original  # type: ignore[assignment]
            importlib.reload(original)  # type: ignore[arg-type]
        else:
            sys.modules.pop(name, None)


def test_billing_stripe_is_disabled_by_a_live_key_in_the_test_environment(
    reload_module, monkeypatch, caplog
):
    monkeypatch.setenv("XCELSIOR_ENV", "test")
    with caplog.at_level(logging.INFO, logger="xcelsior.stripe"):
        mod = reload_module(
            "stripe_connect",
            XCELSIOR_STRIPE_MODE="live",
            XCELSIOR_STRIPE_SECRET_KEY=FAKE_LIVE_SECRET,
            XCELSIOR_STRIPE_WEBHOOK_SECRET="whsec_not_a_real_secret",
        )
    assert mod.STRIPE_SECRET_KEY == ""
    assert mod.STRIPE_ENABLED is False
    assert mod.stripe is None
    assert mod.STRIPE_WEBHOOK_SECRET == ""
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "Refusing the LIVE Stripe key in XCELSIOR_STRIPE_SECRET_KEY" in m for m in messages
    ), messages
    assert not any("ENABLED" in m for m in messages), messages
    assert not any(FAKE_LIVE_SECRET in m for m in messages), "the log line printed the key"


def test_the_default_mode_does_not_reach_a_live_key_in_the_test_environment(
    reload_module, monkeypatch
):
    monkeypatch.setenv("XCELSIOR_ENV", "test")
    mod = reload_module("stripe_connect", XCELSIOR_STRIPE_SECRET_KEY=FAKE_LIVE_SECRET)
    assert mod._STRIPE_MODE == "live"
    assert mod.STRIPE_ENABLED is False


def test_connect_v2_has_no_client_from_a_live_key_in_the_test_environment(
    reload_module, monkeypatch
):
    from fastapi import HTTPException

    monkeypatch.setenv("XCELSIOR_ENV", "test")
    mod = reload_module("routes.stripe_connect_v2", XCELSIOR_STRIPE_SECRET_KEY=FAKE_LIVE_SECRET)
    assert mod.STRIPE_SECRET_KEY == ""
    with pytest.raises(HTTPException) as refused:
        mod._get_stripe_client()
    assert refused.value.status_code == 503


@pytest.mark.parametrize("key", [FAKE_LIVE_SECRET, FAKE_LIVE_RESTRICTED])
def test_a_live_secret_or_restricted_key_is_refused_in_the_test_environment(monkeypatch, key):
    monkeypatch.setenv("XCELSIOR_ENV", "test")
    assert usable_stripe_secret_key(key, source="XCELSIOR_STRIPE_SECRET_KEY", mode="live") == ""


def test_a_test_mode_key_is_kept_in_the_test_environment(monkeypatch):
    monkeypatch.setenv("XCELSIOR_ENV", "test")
    assert (
        usable_stripe_secret_key(FAKE_TEST_SECRET, source="XCELSIOR_STRIPE_SECRET_KEY")
        == FAKE_TEST_SECRET
    )


def test_production_keeps_its_live_key(monkeypatch):
    """Positive control: only the test environment and sandbox mode refuse a live key."""
    monkeypatch.setenv("XCELSIOR_ENV", "production")
    assert (
        usable_stripe_secret_key(FAKE_LIVE_SECRET, source="XCELSIOR_STRIPE_SECRET_KEY", mode="live")
        == FAKE_LIVE_SECRET
    )


def test_every_reader_of_a_stripe_secret_key_passes_it_through_the_policy():
    """A new module that reads the key directly would skip the rule, so none may."""
    out = subprocess.run(
        [
            "git",
            "grep",
            "-lE",
            r"XCELSIOR_STRIPE_(SANDBOX_)?SECRET_KEY|XCELSIOR_STRIPE_RESTRICTED_KEY",
            "--",
            "*.py",
            ":!tests/**",
            ":!api/migrations/**",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split()
    reads = re.compile(
        r"environ(?:\.get)?\s*[\(\[]\s*[\"']XCELSIOR_STRIPE_(?:SANDBOX_)?(?:SECRET|RESTRICTED)_KEY"
        r"|getenv\(\s*[\"']XCELSIOR_STRIPE_(?:SANDBOX_)?(?:SECRET|RESTRICTED)_KEY"
    )
    readers = [path for path in out if reads.search((ROOT / path).read_text())]
    assert "billing/stripe_connect.py" in readers
    assert "api/routes/stripe_connect_v2.py" in readers
    bypassing = [
        path for path in readers if "usable_stripe_secret_key" not in (ROOT / path).read_text()
    ]
    assert not bypassing, f"these read a Stripe secret key without the policy: {bypassing}"
