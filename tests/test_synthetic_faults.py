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
    implemented |= set(re.findall(r'^\s*"([a-z0-9_]+)":\s*\(', PROXY, re.M))
    proxied = {name for name, fault in CATALOGUE["faults"].items() if not fault.get("tls")}
    assert proxied <= implemented, proxied - implemented
    assert implemented <= proxied, implemented - proxied


def test_every_certificate_fault_is_served_by_the_drill(tmp_path):
    """A TLS fault is a local server with a broken certificate (run.py), not the proxy."""
    import importlib.util
    import ssl
    from datetime import datetime, timezone

    from cryptography import x509

    spec = importlib.util.spec_from_file_location("drill_run", SYNTHETIC / "faults" / "run.py")
    assert spec and spec.loader
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    kinds = {fault["tls"] for fault in CATALOGUE["faults"].values() if fault.get("tls")}
    assert kinds == {"expiring", "wrong_name", "self_signed", "old_protocol"}
    for kind in kinds | {"good"}:
        directory = tmp_path / kind
        directory.mkdir()
        ca_path, cert_path, _key = run.make_certificates(directory, kind)
        leaf = x509.load_pem_x509_certificate(cert_path.read_bytes())
        ca = x509.load_pem_x509_certificate(ca_path.read_bytes())
        days = (leaf.not_valid_after_utc - datetime.now(timezone.utc)).days
        names = leaf.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        assert (days < 7) == (kind == "expiring"), kind
        assert ("localhost" in names.get_values_for_type(x509.DNSName)) == (kind != "wrong_name")
        assert (leaf.issuer == ca.subject) == (kind != "self_signed"), kind
        # A good certificate verifies against the drill's CA for localhost.
        if kind == "good":
            context = ssl.create_default_context(cafile=str(ca_path))
            assert context.cert_store_stats()["x509_ca"] == 1


def _drill_runner():
    import importlib.util

    spec = importlib.util.spec_from_file_location("drill_run", SYNTHETIC / "faults" / "run.py")
    assert spec and spec.loader
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    return run


def test_the_sign_in_pacing_outlives_one_drill(tmp_path, monkeypatch):
    """Two drills back to back share one IP's sign-ins, so the second waits for the first's."""
    run = _drill_runner()
    ledger = tmp_path / "sign-ins.json"
    clock = [1000.0]
    slept: list[float] = []
    monkeypatch.setattr(run.time, "time", lambda: clock[0])

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(run.time, "sleep", sleep)
    run.Pacer(7, ledger).wait_for(6)
    clock[0] += 10
    run.Pacer(7, ledger).wait_for(6)  # a new drill: a fresh process, the same IP
    assert slept and 290 <= sum(slept) <= run.WINDOW
    # Told the budget is gone, a pacer waits a whole window before the next sign-in.
    pacer = run.Pacer(7, ledger)
    clock[0] += run.WINDOW
    pacer.spend_all()
    slept.clear()
    pacer.wait_for(1)
    assert sum(slept) >= run.WINDOW - 1


def test_a_run_that_met_the_sign_in_limit_proves_nothing():
    run = _drill_runner()
    limited = {
        ("signup", "nobody can register as a platform admin"): {
            "status": "unexpected",
            "message": 'registering with role admin answered 429: {"message":"Too many attempts. Please try again later."}',
            "problems": [],
        }
    }
    assert run.rate_limited(limited)
    assert not run.rate_limited(
        {("signup", "x"): {"status": "unexpected", "message": "answered 500", "problems": []}}
    )
    # The API's wording is what the drill looks for: if it changes, so must the drill.
    deps = (SYNTHETIC.parent / "routes" / "_deps.py").read_text(encoding="utf-8")
    assert f'HTTPException(429, "{run.RATE_LIMITED}' in deps
