"""Every Wise setting reaches the processes that read it, and empty means unset.

Compose has no ``env_file``: a variable reaches a container only by being named
in the ``x-api-environment`` anchor. No ``XCELSIOR_WISE_*`` variable was, so a
token and profile id in the server's ``.env`` left Wise "off" in the API and the
background worker alike (found 2026-12-07, setting the rail up). The anchor now
passes every one, which means an unset one arrives as an empty string; the
readers treat that as unset, so the defaults stay in wise_payouts.py alone.
"""

from __future__ import annotations

import pathlib
import re

import pytest
import yaml

import wise_payouts as wise
from tests._source_tree import iter_source_files

REPO = pathlib.Path(__file__).resolve().parent.parent
COMPOSE = REPO / "docker-compose.yml"
_READ = re.compile(r"XCELSIOR_WISE_[A-Z0-9_]+")
_SERVER_DIRS = {"billing", "api", "core", "workers", "auth", "privacy"}


def _anchor() -> dict:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["x-api-environment"]


def _read_by_server_code() -> set[str]:
    names: set[str] = set()
    for path, rel in iter_source_files():
        if rel.split("/")[0] in _SERVER_DIRS and path.name != "worker_agent.py":
            names.update(_READ.findall(path.read_text(encoding="utf-8", errors="ignore")))
    return names


def test_every_wise_setting_the_server_reads_is_in_the_compose_anchor():
    read = _read_by_server_code()
    assert {"XCELSIOR_WISE_API_TOKEN", "XCELSIOR_WISE_PROFILE_ID"} <= read, "the scan works"
    missing = sorted(read - set(_anchor()))
    assert not missing, f"read by the server but never passed to a container: {missing}"


def test_the_anchor_states_no_default_of_its_own():
    """A default in compose would be a second copy that can drift from the code."""
    for name, value in _anchor().items():
        if name.startswith("XCELSIOR_WISE_"):
            assert value == f"${{{name}:-}}", f"{name}: {value!r}"


def test_an_unset_setting_arriving_empty_gives_the_codes_default(monkeypatch):
    for name in _anchor():
        if name.startswith("XCELSIOR_WISE_"):
            monkeypatch.setenv(name, "")
    assert wise.wise_env() == "sandbox"
    assert not wise.wise_configured()
    assert not wise.payouts_enabled()
    assert not wise.auto_fund_enabled()
    assert not wise.email_recipients_enabled()
    assert wise.min_payout_micros() == 20 * wise.MICROS_PER_CAD
    assert wise.max_payout_micros() == 2000 * wise.MICROS_PER_CAD
    assert wise.daily_cap_micros() == 5000 * wise.MICROS_PER_CAD
    assert wise.cooloff_hours() == 72
    assert wise.allowed_target_currencies() == {"CAD", "USD", "EUR", "GBP"}


@pytest.mark.parametrize("flag", ["XCELSIOR_WISE_PAYOUTS_ENABLED", "XCELSIOR_WISE_AUTO_FUND"])
def test_a_set_value_still_wins(monkeypatch, flag):
    monkeypatch.setenv("XCELSIOR_WISE_API_TOKEN", "t")
    monkeypatch.setenv("XCELSIOR_WISE_PROFILE_ID", "123")
    monkeypatch.setenv("XCELSIOR_WISE_ENV", "production")
    monkeypatch.setenv("XCELSIOR_WISE_RECIPIENT_COOLOFF_HOURS", "1")
    monkeypatch.setenv(flag, "1")
    assert wise.wise_env() == "production"
    assert wise.cooloff_hours() == 24, "production never goes below 24 h"
    assert wise.payouts_enabled() if flag.endswith("ENABLED") else wise.auto_fund_enabled()
