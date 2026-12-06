"""The fault drill covers every check, and its catalogue and proxy agree.

api/synthetic/faults/run.py breaks production on the way back to the monitor
(proxy.py) and scores whether each check catches what it exists to catch. A
check with no fault is a check nobody has proved; a catalogue entry the proxy
does not implement would be scored "not exercised" for the wrong reason.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = ROOT / "api" / "synthetic"
CATALOGUE = json.loads((SYNTHETIC / "faults" / "catalogue.json").read_text(encoding="utf-8"))
ALERTING = json.loads((SYNTHETIC / "alerting.json").read_text(encoding="utf-8"))
PROXY = (SYNTHETIC / "faults" / "proxy.py").read_text(encoding="utf-8")


def test_every_check_has_a_fault_or_a_reason_it_cannot_have_one():
    covered = {fault["check"] for fault in CATALOGUE["faults"].values()}
    reasons = {key.split(":")[0] for key in CATALOGUE["cannot_be_injected"]}
    for cid, check in ALERTING["checks"].items():
        if check.get("drill"):
            continue
        assert cid in covered or cid in reasons, f"no fault proves the {cid} check"


def test_every_fault_names_a_real_check_and_real_check_files():
    for name, fault in CATALOGUE["faults"].items():
        assert fault["check"] in ALERTING["checks"], name
        assert fault["stands_for"], name
        for file in fault["files"]:
            assert (SYNTHETIC / "checks" / f"{file}.spec.ts").exists(), (name, file)


def test_the_proxy_implements_exactly_the_catalogued_faults():
    implemented = set(re.findall(r'"([a-z0-9_]+)" in ON', PROXY)) | set(
        re.findall(r'^\s*\(\s*"([a-z0-9_]+)",', PROXY, re.M)
    )
    implemented |= set(re.findall(r'fired\("([a-z0-9_]+)"', PROXY))
    assert set(CATALOGUE["faults"]) <= implemented, set(CATALOGUE["faults"]) - implemented
    assert implemented <= set(CATALOGUE["faults"]), implemented - set(CATALOGUE["faults"])
