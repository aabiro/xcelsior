"""``XCELSIOR_PLATFORM_CUT``, when set, is a fraction and the take in force, or the API refuses to start.

``XCELSIOR_PLATFORM_CUT`` once took a fraction ("0.15") or a whole percent
("15"), so "1", "1.0" and "1e2" each meant a 100% cut, and "NaN" or
"Infinity" raised a decimal error from inside a payout. Only a plain fraction
above 0 and below 1 is accepted; anything else is a ``ValueError`` that names
the variable.

The take is now a setting in the pricing config (migration 221, which the
variable seeded), so the variable decides nothing. A malformed value is still
an error. A fraction that is not the take in force is a warning: the operator
may believe it still sets the take, but a take changed through the admin route
must never stop the next restart. No route reads the take when it is
imported, so the finding is what the operator sees.
"""

from __future__ import annotations

import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

from take_rate import bootstrap_take_bp

ROOT = Path(__file__).resolve().parents[1]
VARIABLE = "XCELSIOR_PLATFORM_CUT"


@pytest.mark.parametrize(
    "configured, bps",
    [("0.15", 1500), (".15", 1500), (" 0.12 ", 1200), ("0.9999", 9999), ("0.0001", 1)],
)
def test_a_fraction_below_one_is_its_take_in_basis_points(monkeypatch, configured, bps):
    monkeypatch.setenv(VARIABLE, configured)
    assert bootstrap_take_bp() == bps


@pytest.mark.parametrize("configured", [None, "", "   "])
def test_an_unset_or_blank_variable_names_no_take(monkeypatch, configured):
    if configured is None:
        monkeypatch.delenv(VARIABLE, raising=False)
    else:
        monkeypatch.setenv(VARIABLE, configured)
    assert bootstrap_take_bp() is None


@pytest.mark.parametrize(
    "configured",
    [
        "1",
        "1.0",
        "1e2",
        "1E-1",
        "15",
        "100",
        "-0.1",
        "+0.1",
        "0.15%",
        "NaN",
        "Infinity",
        "-0",
        "abc",
        "0",
        "0.0",
    ],
)
def test_any_other_value_is_refused_with_the_variable_named(monkeypatch, configured):
    monkeypatch.setenv(VARIABLE, configured)
    with pytest.raises(ValueError, match=VARIABLE):
        bootstrap_take_bp()


@pytest.mark.parametrize("value", ["NaN", "Infinity", "1", "-0.01", "0"])
def test_a_value_passed_in_is_held_to_the_same_rule(value):
    with pytest.raises(ValueError, match=VARIABLE):
        bootstrap_take_bp(value)


def test_the_startup_check_reports_a_bad_value_as_an_error(monkeypatch):
    from control_plane import startup_validation

    monkeypatch.setenv(VARIABLE, "1e2")
    finding = startup_validation._check_platform_cut()
    assert finding is not None and finding.severity == "error"
    assert VARIABLE in finding.message and "1e2" in finding.message
    assert "platform_cut" in {f.code for f in startup_validation.collect_findings()}


def test_the_startup_check_warns_of_a_variable_that_is_not_the_take_in_force(monkeypatch):
    """Set to the take in force it passes; set to any other, it is a warning."""
    import take_rate
    from control_plane import startup_validation

    in_force = take_rate.terms_in_force()
    assert in_force.single_bp is not None, "the test database runs one take"
    monkeypatch.setenv(VARIABLE, str(Decimal(in_force.single_bp) / 10_000))
    assert startup_validation._check_platform_cut() is None

    other = 1500 if in_force.single_bp != 1500 else 1200
    monkeypatch.setenv(VARIABLE, str(Decimal(other) / 10_000))
    finding = startup_validation._check_platform_cut()
    assert finding is not None and finding.severity == "warning"
    assert finding.code == "platform_cut_not_in_force"
    assert f"{other} basis points" in finding.message
    assert f"{in_force.single_bp} basis points" in finding.message

    monkeypatch.delenv(VARIABLE)
    assert startup_validation._check_platform_cut() is None


def test_production_starts_with_a_variable_that_is_not_the_take_in_force(monkeypatch):
    """A take changed through the admin route never turns the next restart into an outage."""
    import take_rate
    from control_plane import startup_validation

    in_force = take_rate.terms_in_force().single_bp
    monkeypatch.setenv(VARIABLE, "0.15" if in_force != 1500 else "0.12")
    codes = {f.code: f.severity for f in startup_validation.collect_findings()}
    assert codes.get("platform_cut_not_in_force") == "warning"
    assert "platform_cut" not in codes


def test_production_refuses_to_start_on_a_malformed_variable(monkeypatch):
    from control_plane import startup_validation

    monkeypatch.setenv(VARIABLE, "15")
    with pytest.raises(startup_validation.StartupValidationError, match="platform_cut"):
        startup_validation.validate_startup(enforce=True)


def test_the_payout_routes_import_with_a_bad_cut_so_the_startup_check_can_refuse_it():
    env = {
        **os.environ,
        VARIABLE: "1",
        "PYTHONPATH": os.pathsep.join(
            str(ROOT / p)
            for p in ("archive", "billing", "workers", "auth", "hosts", "privacy", "api", "core")
        )
        + os.pathsep
        + str(ROOT),
    }
    done = subprocess.run(
        [sys.executable, "-c", "import routes.payouts"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]
