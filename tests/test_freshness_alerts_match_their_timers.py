"""A freshness alert's threshold fits the timer that feeds it.

Production's restore-drill timer ran on the first Sunday of each month while
`XcelsiorRestoreDrillStale` expects a success every 8 days: from 2026-12-14 it
would have fired for three weeks of every month, as an alert nobody could clear
except by waiting. The repository's timer is weekly; this test keeps each
threshold above its timer's longest normal gap and below two missed runs.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "api/infra/observability/prometheus/native-control-plane-rules.yml"
SYSTEMD = ROOT / "api/infra/systemd"

DAY = 86400
#: OnCalendar shapes these timers use, and the period each one implies.
PERIODS = {
    r"\*-\*-\* \d\d:\d\d:\d\d UTC": DAY,
    r"(Mon|Tue|Wed|Thu|Fri|Sat|Sun) \*-\*-\* \d\d:\d\d:\d\d UTC": 7 * DAY,
}


def _seconds(value: str) -> int:
    match = re.fullmatch(r"(\d+)(s|min|m|h)?", value.strip())
    assert match, value
    number, unit = int(match.group(1)), match.group(2) or "s"
    return number * {"s": 1, "min": 60, "m": 60, "h": 3600}[unit]


def _unit(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text().splitlines():
        if "=" in line and not line.startswith(("#", "[")):
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def _threshold(alert: str) -> int:
    for group in yaml.safe_load(RULES.read_text())["groups"]:
        for rule in group["rules"]:
            if rule.get("alert") == alert:
                found = re.search(r">\s*(\d+)\s*$", " ".join(rule["expr"].split()))
                assert found, alert
                return int(found.group(1)) + _seconds(rule.get("for", "0s").replace("m", "min"))
    raise AssertionError(alert)


@pytest.mark.parametrize(
    "alert,timer",
    [
        ("XcelsiorBackupStale", "xcelsior-db-backup"),
        ("XcelsiorRestoreDrillStale", "xcelsior-db-restore-drill"),
    ],
)
def test_the_stale_threshold_covers_one_normal_gap_and_catches_one_missed_run(alert, timer):
    schedule = _unit(SYSTEMD / f"{timer}.timer")
    service = _unit(SYSTEMD / f"{timer}.service")
    calendar = schedule["OnCalendar"]
    period = next((p for shape, p in PERIODS.items() if re.fullmatch(shape, calendar)), None)
    assert period, f"{timer}.timer: unrecognised OnCalendar {calendar!r}; add its period here"
    jitter = _seconds(schedule.get("RandomizedDelaySec", "0"))
    runtime = _seconds(service.get("TimeoutStartSec", "90"))
    threshold = _threshold(alert)
    # A run that starts late (jitter both times) and takes its full timeout is normal.
    assert threshold > period + jitter + runtime, f"{alert} fires between two normal {timer} runs"
    assert threshold < 2 * period, f"{alert} stays quiet through a missed {timer} run"
