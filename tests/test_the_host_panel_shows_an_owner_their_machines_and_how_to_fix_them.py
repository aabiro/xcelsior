"""The host panel answers its owner, and only its owner, over HTTP.

What is held here, end to end through the API:

* ``/agent/verify`` answers a failed check with the issues in plain words, the
  journal line and the panel link; a network test that failed is measured
  again in the same check (``retry``) and nothing is saved or granted until the
  last measurement is in;
* ``/api/host-panel`` lists the caller's own machines with the reason each one
  cannot take rentals; a stranger gets a 404 for someone else's machine;
* "Check again" queues a check and "I fixed it" lifts a pause for failed
  rentals; a check is refused, in words, while the machine is offline;
* the installer's lines need the setup token and land in the session's log;
  the worker's lines land in the machine's log;
* the help page's issues are public;
* ``/api/verified-hosts`` shows a machine's fingerprint and failure reason to
  its owner, not to every signed-in account.
"""

from __future__ import annotations

import os
import uuid

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from fastapi.testclient import TestClient  # noqa: E402

from api import app  # noqa: E402
from tests._db_helpers import db_now, insert_host_row  # noqa: E402

pytestmark = pytest.mark.needs_db

client = TestClient(app)

UUID_A = "GPU-f22a551d-2bee-2f17-22af-454481edcdc7"
VERSIONS = {
    "runc": "1.4.0",
    "nvidia_toolkit": "1.20.2",
    "nvidia_driver": "580.178.04",
    "docker": "29.1.3",
}


def _report(**over) -> dict:
    report = {
        "gpu_model": "NVIDIA GeForce RTX 3060",
        "total_vram_gb": 11.76,
        "allocatable_vram_gb": 11.2,
        "cuda_version": "12.4",
        "driver_version": "580.178.04",
        "compute_capability": "8.6",
        "pcie_bandwidth_gbps": 12.5,
        "gpu_temp_celsius": 66.0,
        "gpu_temp_samples": 30,
        "packet_loss_pct": 0.0,
        "jitter_ms": 2.0,
        "throughput_mbps": 400.0,
        "versions": dict(VERSIONS),
        "gpu_identities": [
            {"index": 0, "gpu_uuid": UUID_A, "serial": "", "pci_bus_id": "00000000:01:00.0"}
        ],
        "gpu_uuid": UUID_A,
        "serial": "",
        "claimed_gpu_model": "RTX 3060",
        "claimed_vram_gb": 12.0,
    }
    report.update(over)
    return report


def _person() -> tuple[dict, str]:
    from db import UserStore

    email = f"panel-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    r = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Panel Owner"},
    )
    token = r.json().get("access_token")
    assert token, f"could not register: {r.status_code} {r.text[:200]}"
    user = UserStore.get_user(email)
    assert user
    return {"Authorization": f"Bearer {token}"}, str(user["user_id"])


def _machine(owner: str, *, online: bool = True) -> str:
    from control_plane.db import control_plane_transaction

    host_id = f"panel-{uuid.uuid4().hex[:10]}"
    columns = {
        "payload": {
            "hostname": "test-rig",
            "gpu_model": "RTX 3060",
            "total_vram_gb": 12,
            "num_gpus": 1,
            "agent_version": "2.6.4",
        },
        "admission_state": "admitted",
        "admitted_at": db_now(),
    }
    if online:
        columns["last_observed_at"] = db_now()
    with control_plane_transaction() as conn:
        insert_host_row(conn, host_id, owner_user_id=owner, **columns)
    return host_id


def _forget(host_id: str) -> None:
    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        for table in (
            "host_events",
            "host_verifications",
            "verification_history",
            "job_failure_log",
            "agent_commands",
            "agent_rollouts",
            "hosts",
        ):
            conn.execute(f"DELETE FROM {table} WHERE host_id = %s", (host_id,))


@pytest.fixture
def owner():
    return _person()


@pytest.fixture
def machine(owner):
    host_id = _machine(owner[1])
    yield host_id
    _forget(host_id)


def test_a_failed_check_comes_back_with_the_reason_the_fix_and_the_panel_link(machine):
    r = client.post(
        "/agent/verify",
        json={"host_id": machine, "report": _report(throughput_mbps=1.1, packet_loss_pct=10.0)},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["state"] == "deverified"
    assert body["retry"] is None, "an agent that cannot retry gets its result at once"
    codes = [i["code"] for i in body["issues"]]
    assert "network_quality" in codes
    issue = next(i for i in body["issues"] if i["code"] == "network_quality")
    assert issue["steps"] and issue["who"] == "you"
    measured = next(f for f in issue["facts"] if f["key"] == "measured")
    assert "1.1 Mbps" in measured["value"] and "10% packet loss" in measured["value"]
    assert "network_quality" in body["summary"]
    assert body["panel_url"].endswith(f"/dashboard/hosting?host={machine}")

    import host_events

    events = host_events.list_events(machine)
    (result,) = [e for e in events if e["kind"] == "verification.result"]
    # The panel's own log names what failed; the journal line above points to the panel.
    assert result["message"] == "The check failed: Your internet connection was too slow."


def test_a_failed_network_test_is_measured_again_before_anything_is_saved(machine, monkeypatch):
    import routes.verification as route
    from verification import get_verification_engine

    granted: list[str] = []

    class _Reputation:
        def add_verification(self, host_id, kind):
            granted.append(host_id)

    monkeypatch.setattr(route, "get_reputation_engine", lambda: _Reputation())
    slow = _report(throughput_mbps=1.1, network_retry={"supported": True, "attempt": 1})
    r = client.post("/agent/verify", json={"host_id": machine, "report": slow})
    assert r.status_code == 200, r.text
    retry = r.json()["retry"]
    assert retry and retry["check"] == "network_quality" and retry["attempt"] == 1
    assert retry["of"] == 3 and retry["after_sec"] > 0
    assert get_verification_engine().store.get_verification(machine) is None, "a retry saved"
    assert granted == [], "a retry granted reputation"

    good = _report(network_retry={"supported": True, "attempt": 2})
    r = client.post("/agent/verify", json={"host_id": machine, "report": good})
    assert r.json()["retry"] is None
    assert r.json()["state"] == "verified", r.json()["issues"]
    assert granted == [machine]

    import host_events

    kinds = [e["kind"] for e in host_events.list_events(machine)]
    assert kinds.count("verification.retry") == 1 and "verification.result" in kinds


def test_the_last_network_measurement_is_the_result(machine):
    last = _report(throughput_mbps=1.1, network_retry={"supported": True, "attempt": 3})
    r = client.post("/agent/verify", json={"host_id": machine, "report": last})
    assert r.json()["retry"] is None and r.json()["state"] == "deverified"


def test_the_panel_lists_the_owners_machines_with_why_each_cannot_take_rentals(owner, machine):
    headers, _ = owner
    client.post(
        "/agent/verify",
        json={"host_id": machine, "report": _report(throughput_mbps=1.1)},
    )
    r = client.get("/api/host-panel", headers=headers)
    assert r.status_code == 200, r.text
    body = r.json()
    view = next(h for h in body["hosts"] if h["host_id"] == machine)
    assert view["online"] is True and view["readiness"]["state"] == "attention"
    assert view["readiness"]["ready"] is False
    layers = {layer["code"]: layer for layer in view["verification"]["layers"]}
    assert len(layers) == 7 and layers["network_quality"]["status"] == "fail"
    assert layers["network_quality"]["issue"]["code"] == "network_quality"
    assert view["network"]["throughput_mbps"] == pytest.approx(1.1)
    assert body["summary"]["machines"] >= 1 and body["summary"]["machines_ready"] == 0
    assert body["summary"]["dot"] == "red"
    assert body["summary"]["worst"]["code"] == "network_quality"
    assert body["summary"]["assistant"]["bubble"]
    assert body["tips"]

    summary = client.get("/api/host-panel/summary", headers=headers).json()
    assert summary["machines_ready"] == 0 and summary["worst"]["host_id"] == machine


def test_a_ready_machine_counts_as_ready(owner, machine):
    headers, _ = owner
    client.post("/agent/verify", json={"host_id": machine, "report": _report()})
    view = client.get(f"/api/host-panel/hosts/{machine}", headers=headers).json()
    assert view["readiness"]["state"] == "ready", view["issues"]
    summary = client.get("/api/host-panel/summary", headers=headers).json()
    assert summary["machines_ready"] == 1 and summary["dot"] in ("green",)


def test_another_account_cannot_see_or_act_on_the_machine(machine):
    stranger, _ = _person()
    assert client.get(f"/api/host-panel/hosts/{machine}", headers=stranger).status_code == 404
    assert (
        client.get(f"/api/host-panel/hosts/{machine}/events", headers=stranger).status_code == 404
    )
    r = client.post(f"/api/host-panel/hosts/{machine}/check", headers=stranger)
    assert r.status_code == 403
    listed = client.get("/api/host-panel", headers=stranger).json()["hosts"]
    assert all(h["host_id"] != machine for h in listed)


def test_check_again_queues_a_check_and_says_so_in_the_log(owner, machine):
    headers, _ = owner
    client.post("/agent/verify", json={"host_id": machine, "report": _report(throughput_mbps=1.1)})
    r = client.post(f"/api/host-panel/hosts/{machine}/check", headers=headers)
    assert r.status_code == 200, r.text
    assert r.json()["scope"] == "network", "a network-only failure is re-tested on the network"
    events = client.get(f"/api/host-panel/hosts/{machine}/events", headers=headers).json()
    requested = [e for e in events["events"] if e["kind"] == "check.requested"]
    assert requested and requested[-1]["source"] == "owner"

    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        row = conn.execute(
            "SELECT args FROM agent_commands WHERE host_id = %s AND command = 'reverify'",
            (machine,),
        ).fetchone()
    args = row[0] if not isinstance(row, dict) else row["args"]
    assert args["scope"] == "network"


def test_i_fixed_it_lifts_a_pause_for_failed_rentals(owner, machine):
    from verification import HOLD_JOB_FAILURES, get_verification_engine

    headers, _ = owner
    engine = get_verification_engine()
    client.post("/agent/verify", json={"host_id": machine, "report": _report()})
    for _ in range(3):
        engine.check_failure_threshold(
            machine, f"job-{uuid.uuid4().hex[:6]}", "gpu fell off the bus"
        )
    held = engine.store.get_verification(machine)
    assert held.hold_reason == HOLD_JOB_FAILURES and held.hold_active()

    view = client.get(f"/api/host-panel/hosts/{machine}", headers=headers).json()
    assert view["actions"]["check_again"]["confirms_fix"] is True
    assert view["issues"][0]["code"] == "job_failure_hold"
    r = client.post(f"/api/host-panel/hosts/{machine}/check", headers=headers)
    assert r.status_code == 200 and r.json()["confirms_fix"] is True
    assert not engine.store.get_verification(machine).hold_active()
    kinds = [
        e["kind"]
        for e in client.get(f"/api/host-panel/hosts/{machine}/events", headers=headers).json()[
            "events"
        ]
    ]
    assert kinds.count("rental.failed") == 3
    assert "hold.started" in kinds and "hold.cleared" in kinds


def test_update_the_worker_sends_the_served_release_once_and_records_the_rollout(owner, machine):
    from routes.static import served_release

    from control_plane.db import control_plane_transaction

    headers, _ = owner
    latest = str(served_release()["version"])
    # The worker says which release it runs by its file's hash; this one runs an older file.
    with control_plane_transaction() as conn:
        conn.execute(
            "UPDATE hosts SET payload = payload || jsonb_build_object('agent_sha256', %s::text)"
            " WHERE host_id = %s",
            ("0" * 64, machine),
        )
    view = client.get(f"/api/host-panel/hosts/{machine}", headers=headers).json()
    assert view["agent"]["version"] == "2.6.4" and view["agent"]["latest"] == latest
    assert view["actions"]["update_agent"]["allowed"] is True

    stranger, _ = _person()
    assert (
        client.post(f"/api/host-panel/hosts/{machine}/update-agent", headers=stranger).status_code
        == 403
    )
    r = client.post(f"/api/host-panel/hosts/{machine}/update-agent", headers=headers)
    assert r.status_code == 200, r.text
    assert r.json()["version"] == latest and latest in r.json()["message"]

    with control_plane_transaction() as conn:
        commands = conn.execute(
            "SELECT args FROM agent_commands WHERE host_id = %s AND command = 'upgrade_agent'",
            (machine,),
        ).fetchall()
        rollouts = conn.execute(
            "SELECT count(*) FROM agent_rollouts WHERE host_id = %s", (machine,)
        ).fetchone()
    assert len(commands) == 1
    args = commands[0][0] if not isinstance(commands[0], dict) else commands[0]["args"]
    assert args["version"] == latest
    assert (rollouts[0] if not isinstance(rollouts, dict) else rollouts["count"]) == 1

    again = client.post(f"/api/host-panel/hosts/{machine}/update-agent", headers=headers)
    assert again.status_code == 409 and again.json()["error"]["message"]
    kinds = [
        e["kind"]
        for e in client.get(f"/api/host-panel/hosts/{machine}/events", headers=headers).json()[
            "events"
        ]
    ]
    assert kinds.count("agent.update.requested") == 1


def test_an_offline_machine_says_so_and_refuses_a_check_in_words(owner):
    headers, user_id = owner
    host_id = _machine(user_id, online=False)
    try:
        from control_plane.db import control_plane_transaction

        with control_plane_transaction() as conn:
            conn.execute(
                "UPDATE hosts SET last_observed_at = clock_timestamp() - interval '2 hours'"
                " WHERE host_id = %s",
                (host_id,),
            )
        view = client.get(f"/api/host-panel/hosts/{host_id}", headers=headers).json()
        assert view["online"] is False and view["readiness"]["state"] == "offline"
        assert view["issues"][0]["code"] == "offline"
        assert "120 minutes" in view["issues"][0]["plain"]
        r = client.post(f"/api/host-panel/hosts/{host_id}/check", headers=headers)
        assert r.status_code == 409 and "offline" in r.json()["error"]["message"]
    finally:
        _forget(host_id)


def test_the_installers_lines_need_its_token_and_reach_its_session(owner):
    headers, _ = owner
    created = client.post("/api/host-panel/setup-sessions", headers=headers)
    assert created.status_code == 200, created.text
    session = created.json()
    assert "XCELSIOR_SETUP_TOKEN=xcs_" in session["command"]

    refused = client.post(
        "/api/hosts/setup/events",
        headers={"X-Setup-Token": "xcs_not-the-token"},
        json={"events": [{"message": "x"}]},
    )
    assert refused.status_code == 401
    r = client.post(
        "/api/hosts/setup/events",
        headers={"X-Setup-Token": session["token"]},
        json={
            "state": "failed",
            "events": [
                {
                    "kind": "install.failed",
                    "level": "error",
                    "message": f"docker: permission denied (token {session['token']})",
                    "issue_code": "install_docker",
                    "data": {"step": "Checking this machine", "n": 1, "of": 5},
                }
            ],
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["stored"] == 1 and "session=" in r.json()["panel_url"]

    seen = client.get(
        f"/api/host-panel/setup-sessions/{session['session_id']}", headers=headers
    ).json()
    assert seen["session"]["state"] == "failed"
    line = seen["events"][-1]
    assert session["token"] not in line["message"]
    assert line["issue"]["code"] == "install_docker"
    stranger, _ = _person()
    assert (
        client.get(
            f"/api/host-panel/setup-sessions/{session['session_id']}", headers=stranger
        ).status_code
        == 404
    )


def test_the_workers_own_lines_reach_the_machines_log(owner, machine):
    headers, _ = owner
    r = client.post(
        "/agent/events",
        json={
            "host_id": machine,
            "events": [
                {"kind": "check.started", "message": "Checking this machine"},
                {
                    "kind": "check.step",
                    "level": "error",
                    "message": "network: 1.1 Mbps",
                    "issue_code": "network_quality",
                },
            ],
        },
    )
    assert r.status_code == 200 and r.json()["stored"] == 2
    events = client.get(f"/api/host-panel/hosts/{machine}/events", headers=headers).json()
    assert [e["source"] for e in events["events"][-2:]] == ["agent", "agent"]
    assert events["events"][-1]["issue"]["code"] == "network_quality"
    after = client.get(
        f"/api/host-panel/hosts/{machine}/events?after={events['last_id']}", headers=headers
    ).json()
    assert after["events"] == []


def test_the_help_pages_issues_are_public_in_both_languages():
    import host_issues

    for lang in ("en", "fr"):
        r = client.get(f"/api/help/host-issues?lang={lang}")
        assert r.status_code == 200
        body = r.json()
        assert {i["code"] for i in body["issues"]} == set(host_issues.KINDS)
        assert len(body["layers"]) == 7
        assert all(i["anchor"].startswith("issue-") for i in body["issues"])


def test_a_machines_fingerprint_and_failure_reason_are_its_owners_to_read(owner, machine):
    headers, _ = owner
    client.post("/agent/verify", json={"host_id": machine, "report": _report(throughput_mbps=1.1)})
    mine = next(
        h
        for h in client.get("/api/verified-hosts", headers=headers).json()["hosts"]
        if h["host_id"] == machine
    )
    assert mine["deverify_reason"]
    stranger, _ = _person()
    theirs = next(
        h
        for h in client.get("/api/verified-hosts", headers=stranger).json()["hosts"]
        if h["host_id"] == machine
    )
    assert theirs["deverify_reason"] == "" and theirs["gpu_fingerprint"] is None
    assert theirs["status"] == "deverified", "the state itself is still public to a signed-in user"


def test_waits_are_short_enough_not_to_lose_a_host():
    """The waits the owner asked about: no 30-minute gate, no day-long job-failure hold."""
    from verification import VERIFICATION_THRESHOLDS, retry_after

    assert "deverify_cooldown_sec" not in VERIFICATION_THRESHOLDS
    assert "job_failure_hold_sec" not in VERIFICATION_THRESHOLDS
    assert retry_after(1, network_only=True) <= 300
    assert retry_after(1, network_only=False) <= 600
    assert max(VERIFICATION_THRESHOLDS["retry_backoff_sec"]) <= 3600
