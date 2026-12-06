"""Alert rules follow the code whose state they read, so nothing fires when nothing is wrong.

Production, 2026-12-06: three alerts on history counts (rows kept on purpose)
fired all day, every day, about a host refusal and two proof runs weeks old;
and TowerDiskHigh sat 10 GiB under the disk's normal state, because the image
warmer keeps ~110 GiB free by design.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROMETHEUS = ROOT / "api/infra/observability/prometheus"

#: Counts of rows that are kept forever (dead letters, ended attempts without a
#: meter, open findings): see control_plane/operational_metrics.py. Only a rise
#: in one of these is news.
HISTORY_COUNTS = (
    "xcelsior_commands_dead_lettered",
    "xcelsior_billing_missing_meters",
    "xcelsior_outbox_dead_letters",
    "xcelsior_reconciliation_critical_findings",
)


def _rules() -> list[dict]:
    rules = []
    for name in ("native-control-plane-rules.yml", "native-tower-capacity-rules.yml"):
        for group in yaml.safe_load((PROMETHEUS / name).read_text())["groups"]:
            rules += [r for r in group["rules"] if "alert" in r]
    return rules


def _rule(alert: str) -> dict:
    (rule,) = [r for r in _rules() if r["alert"] == alert]
    return rule


def _default(name: str) -> int:
    source = (ROOT / "workers/worker_agent.py").read_text()
    found = re.search(
        rf'^{name} = int\(os\.environ\.get\("XCELSIOR_{name}", "(\d+)"\)\)', source, re.M
    )
    assert found, f"{name} default not found in workers/worker_agent.py"
    return int(found.group(1))


def _free_gib_threshold(rule: dict) -> float:
    found = re.search(r"node_filesystem_avail_bytes\{[^}]*\} < (\d+) \* 1024\^3", rule["expr"])
    assert found, rule["alert"]
    return float(found.group(1))


def test_history_counts_alert_on_a_rise_never_on_their_standing_total():
    readers = [r for r in _rules() if any(name in r["expr"] for name in HISTORY_COUNTS)]
    assert {n for r in readers for n in HISTORY_COUNTS if n in r["expr"]} == set(HISTORY_COUNTS)
    for rule in readers:
        expr = " ".join(rule["expr"].split())
        (name,) = [n for n in HISTORY_COUNTS if n in expr]
        assert not re.search(r"\)\s*>\s*0\b", expr), f"{rule['alert']} fires on old rows"
        assert (
            f'{name}{{job="xcelsior-api"}} offset 1h)' in expr
        ), f"{rule['alert']} must compare {name} with its own value an hour earlier"


def test_only_event_alerts_page_without_a_resolved_message():
    for rule in _rules():
        if rule.get("labels", {}).get("notify") == "once":
            assert rule["labels"]["severity"] == "critical", rule["alert"]
            assert (
                " offset " in rule["expr"]
            ), f"{rule['alert']} is a state, it must say when it ends"


def test_tower_disk_warning_sits_below_the_image_warmers_normal_state():
    # The warmer pre-pulls while Docker's disk has room for one container's
    # quota above the guard's tight zone (workers/worker_image_cache.py).
    floor = _default("CONTAINER_DISK_GB") + 2 * _default("HOST_DISK_FLOOR_GB")
    high = _free_gib_threshold(_rule("TowerDiskHigh"))
    critical = float(
        re.search(r"< (\d+) \* 1024\^3", _rule("TowerDiskCritical")["expr"]).group(1)  # type: ignore[union-attr]
    )
    assert high == floor / 2, "half the warmer's floor: the cache alone never takes the disk there"
    assert critical < high
    assert f"{high:.0f} GiB" in _rule("TowerDiskHigh")["annotations"]["summary"]
