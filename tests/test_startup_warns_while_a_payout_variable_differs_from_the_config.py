"""The API warns at startup while a payout variable or the billing copy differs from the config in force.

Migration 224 made the withdrawal minimum, the first withdrawal's wait and the
review thresholds settings in the pricing config. Their variables seeded it
once and are not fallbacks: nothing reads them for money. A variable set to a
value the config in force does not hold is a warning (it sets nothing); one the
code would have refused is an error. ``core/billing_terms_in_force.json``, the
written copy the frontend, docs and Stripe product text are built from, is
compared the same way: a new config in force makes it stale until it is
written again.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

from tests._db_helpers import config_in_force  # noqa: E402

pytestmark = pytest.mark.needs_db

ROOT = Path(__file__).resolve().parents[1]
VARIABLES = (
    "XCELSIOR_PAYOUT_MIN_CAD",
    "XCELSIOR_WISE_MIN_PAYOUT_CAD",
    "XCELSIOR_PAYOUT_FIRST_HOLD_DAYS",
    "XCELSIOR_PAYOUT_REVIEW_FLOOR_CAD",
    "XCELSIOR_PAYOUT_REVIEW_MULTIPLE",
)


@pytest.fixture
def unset(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _check():
    from control_plane import startup_validation

    return startup_validation._check_payout_variables()


def _snapshot_script():
    path = ROOT / "api/scripts/snapshot_take_in_force.py"
    spec = importlib.util.spec_from_file_location("snapshot_take_in_force_224", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_both_checks_run_at_startup():
    from control_plane import startup_validation

    assert startup_validation._check_payout_variables in startup_validation.CHECKS
    assert startup_validation._check_billing_terms_copy in startup_validation.CHECKS


def test_no_payout_variable_set_is_nothing_to_report(unset):
    assert _check() is None


def test_variables_that_say_what_the_config_holds_are_nothing_to_report(unset):
    from price_book import billing_terms_in_force

    terms = billing_terms_in_force()
    unset.setenv("XCELSIOR_PAYOUT_MIN_CAD", str(terms.payout_minimum_micros / 1_000_000))
    unset.setenv("XCELSIOR_WISE_MIN_PAYOUT_CAD", str(terms.payout_minimum_micros / 1_000_000))
    unset.setenv("XCELSIOR_PAYOUT_FIRST_HOLD_DAYS", str(terms.payout_first_hold_s / 86_400))
    unset.setenv(
        "XCELSIOR_PAYOUT_REVIEW_FLOOR_CAD", str(terms.payout_review_floor_micros / 1_000_000)
    )
    unset.setenv("XCELSIOR_PAYOUT_REVIEW_MULTIPLE", str(terms.payout_review_multiple_bp / 10_000))
    assert _check() is None


def test_a_variable_that_differs_is_a_warning_and_moves_no_money(unset):
    import provider_payouts
    from price_book import billing_terms_in_force

    in_force = billing_terms_in_force().payout_minimum_micros
    unset.setenv("XCELSIOR_PAYOUT_MIN_CAD", "1")
    unset.setenv("XCELSIOR_PAYOUT_FIRST_HOLD_DAYS", "30")
    found = _check()
    assert found is not None and found.severity == "warning"
    assert found.code == "payout_variables_not_in_force"
    assert "XCELSIOR_PAYOUT_MIN_CAD" in found.message
    assert "XCELSIOR_PAYOUT_FIRST_HOLD_DAYS" in found.message
    assert "price-book/configs" in found.remediation
    # Not a fallback: the payouts run on the config in force.
    assert provider_payouts.default_minimum_micros() == in_force
    assert provider_payouts.minimum_micros({}) == in_force


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("XCELSIOR_PAYOUT_MIN_CAD", "twenty"),
        ("XCELSIOR_WISE_MIN_PAYOUT_CAD", "0"),
        ("XCELSIOR_PAYOUT_REVIEW_FLOOR_CAD", "250.001"),
        ("XCELSIOR_PAYOUT_REVIEW_MULTIPLE", "inf"),
        ("XCELSIOR_PAYOUT_FIRST_HOLD_DAYS", "seven"),
    ],
)
def test_a_variable_the_code_would_have_refused_is_an_error(unset, name, value):
    unset.setenv(name, value)
    found = _check()
    assert found is not None and found.severity == "error"
    assert found.code == "payout_variable"
    assert name in found.message


def test_a_new_config_in_force_makes_the_billing_copy_stale_until_it_is_written_again(
    monkeypatch,
):
    import billing_terms
    import release_facts
    from control_plane import startup_validation

    # One more hour than the checked-in copy quotes, whatever production's config holds.
    hours = billing_terms.load_in_force_copy().terms.failure_credit_hours + 1
    with config_in_force({"failure_credit_hours": hours}, reason="the billing copy goes stale"):
        stale = startup_validation._check_billing_terms_copy()
        assert stale is not None and stale.severity == "warning"
        assert stale.code == "billing_terms_copy_stale"
        assert "failure_credit_hours" in stale.message
        assert stale.severity == "warning", "money is decided from the database, not the copy"
        script = _snapshot_script()
        assert script.main(["--check"]) == 1
        written = script.billing_terms_copy()
        assert written.terms.failure_credit_hours == hours
        # Both copies written again from this database: the check and the startup pass.
        monkeypatch.setattr(billing_terms, "load_in_force_copy", lambda *_a, **_k: written)
        take = script.in_force_copy()
        monkeypatch.setattr(script, "load_in_force_copy", lambda: take)
        assert script.main(["--check"]) == 0
        assert startup_validation._check_billing_terms_copy() is None
        assert json.loads(written.to_json())["failure_credit_hours"] == hours
        monkeypatch.setattr(release_facts, "billing_terms_in_force", lambda: written)
        # host_failure_credit is cached for the process: another test on this
        # worker may have filled it, and this one's value must not outlive it.
        release_facts.host_failure_credit.cache_clear()
        try:
            assert release_facts.host_failure_credit()["hours"] == hours
        finally:
            release_facts.host_failure_credit.cache_clear()
