"""The base platform cut is a decimal fraction from 0 up to 1, or the API refuses to start.

``XCELSIOR_PLATFORM_CUT`` once took a fraction ("0.15") or a whole percent
("15"), so "1", "1.0" and "1e2" each meant a 100% cut, and "NaN" or
"Infinity" raised a decimal error from inside a payout. Now only a plain
fraction is accepted; anything else is a ``ValueError`` that names the
variable, the startup check turns it into an error finding, and no route reads
the cut when it is imported, so the finding is what the operator sees.
"""

from __future__ import annotations

import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

from provider_settlement import platform_cut_bps

ROOT = Path(__file__).resolve().parents[1]
VARIABLE = "XCELSIOR_PLATFORM_CUT"


@pytest.mark.parametrize(
    "configured, bps",
    [("0.15", 1500), (".15", 1500), ("0", 0), ("0.0", 0), (" 0.12 ", 1200), ("0.9999", 9999)],
)
def test_a_fraction_below_one_is_its_cut_in_basis_points(monkeypatch, configured, bps):
    monkeypatch.setenv(VARIABLE, configured)
    assert platform_cut_bps() == bps


@pytest.mark.parametrize("configured", [None, "", "   "])
def test_an_unset_or_blank_cut_is_the_default_fifteen_percent(monkeypatch, configured):
    if configured is None:
        monkeypatch.delenv(VARIABLE, raising=False)
    else:
        monkeypatch.setenv(VARIABLE, configured)
    assert platform_cut_bps() == 1500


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
    ],
)
def test_any_other_value_is_refused_with_the_variable_named(monkeypatch, configured):
    monkeypatch.setenv(VARIABLE, configured)
    with pytest.raises(ValueError, match=VARIABLE):
        platform_cut_bps()


@pytest.mark.parametrize(
    "value", [Decimal("NaN"), Decimal("Infinity"), Decimal("1"), Decimal("-0.01")]
)
def test_a_decimal_passed_in_is_held_to_the_same_rule(value):
    with pytest.raises(ValueError, match=VARIABLE):
        platform_cut_bps(value)


def test_the_startup_check_reports_a_bad_cut_as_an_error(monkeypatch):
    from control_plane import startup_validation

    monkeypatch.setenv(VARIABLE, "1e2")
    finding = startup_validation._check_platform_cut()
    assert finding is not None and finding.severity == "error"
    assert VARIABLE in finding.message and "1e2" in finding.message
    assert "platform_cut" in {f.code for f in startup_validation.collect_findings()}

    monkeypatch.setenv(VARIABLE, "0.15")
    assert startup_validation._check_platform_cut() is None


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
