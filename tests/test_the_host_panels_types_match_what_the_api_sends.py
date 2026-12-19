"""The host panel's TypeScript types describe what the API actually sends.

The page (``api/frontend/src/lib/host-panel.ts``) and the routes
(``api/routes/host_panel.py``, ``hosts/host_health.py``) were written side by
side from one contract. A field renamed on one side and not the other shows
nothing in either side's own tests: the page's tests mock the API with its own
types, and the API's tests read the JSON. This reads the interfaces from the
TypeScript and holds real responses (a machine with GPUs, a failed network
check, an install session, a ticket) to them both ways: every field the page
needs is sent, and every field sent is one the page knows.
"""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from fastapi.testclient import TestClient  # noqa: E402

from api import app  # noqa: E402
from tests._db_helpers import db_now, insert_host_row, report_test_host_inventory  # noqa: E402

pytestmark = pytest.mark.needs_db

client = TestClient(app)
TYPES_FILE = (
    Path(__file__).resolve().parents[1] / "api" / "frontend" / "src" / "lib" / "host-panel.ts"
)


def _interfaces() -> dict[str, dict[str, bool]]:
    """``{interface: {field: required}}`` for each top-level ``export interface``."""
    text = TYPES_FILE.read_text(encoding="utf-8")
    found: dict[str, dict[str, bool]] = {}
    for block in re.finditer(r"^export interface (\w+) \{\n(.*?)^\}", text, re.M | re.S):
        fields = {}
        for line in block.group(2).splitlines():
            field = re.match(r"^  (\w+)(\?)?:", line)
            if field:
                fields[field.group(1)] = field.group(2) is None
        found[block.group(1)] = fields
    return found


TYPES = _interfaces()


def _holds(name: str, sent: dict) -> None:
    # ``ok`` is the API's envelope on every answer, read by the fetch helper, not the page.
    sent = {k: v for k, v in sent.items() if k != "ok"}
    declared = TYPES[name]
    missing = sorted(k for k, required in declared.items() if required and k not in sent)
    unknown = sorted(set(sent) - set(declared))
    assert not missing, f"{name}: the page needs {missing} and the API does not send them"
    assert not unknown, f"{name}: the API sends {unknown} and the page's type does not name them"


def _person() -> tuple[dict, str]:
    from db import UserStore

    email = f"types-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    r = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Types Owner"},
    )
    token = r.json().get("access_token")
    assert token, r.text[:200]
    user = UserStore.get_user(email)
    assert user
    return {"Authorization": f"Bearer {token}"}, str(user["user_id"])


@pytest.fixture
def owned_machine():
    from control_plane.db import control_plane_transaction

    headers, owner = _person()
    host_id = f"types-{uuid.uuid4().hex[:10]}"
    with control_plane_transaction() as conn:
        insert_host_row(
            conn,
            host_id,
            owner_user_id=owner,
            payload={
                "hostname": "types-rig",
                "gpu_model": "RTX 3060",
                "total_vram_gb": 12,
                "gpu_count": 2,
                "agent_version": "2.6.4",
                "agent_sha256": "0" * 64,
            },
            admission_state="admitted",
            admitted_at=db_now(),
            last_observed_at=db_now(),
        )
    report_test_host_inventory(host_id)
    yield headers, host_id
    with control_plane_transaction() as conn:
        for table in (
            "host_events",
            "host_verifications",
            "verification_history",
            "agent_commands",
            "agent_rollouts",
            "host_gpu_devices",
            "hosts",
        ):
            conn.execute(f"DELETE FROM {table} WHERE host_id = %s", (host_id,))


def _failed_network_check(host_id: str) -> None:
    uuid_a = "GPU-f22a551d-2bee-2f17-22af-454481edcdc7"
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
        "packet_loss_pct": 10.0,
        "jitter_ms": 2.0,
        "throughput_mbps": 1.1,
        "versions": {
            "runc": "1.4.0",
            "nvidia_toolkit": "1.20.2",
            "nvidia_driver": "580.178.04",
            "docker": "29.1.3",
        },
        "gpu_identities": [
            {"index": 0, "gpu_uuid": uuid_a, "serial": "", "pci_bus_id": "00000000:01:00.0"}
        ],
        "gpu_uuid": uuid_a,
        "serial": "",
        "claimed_gpu_model": "RTX 3060",
        "claimed_vram_gb": 12.0,
    }
    r = client.post("/agent/verify", json={"host_id": host_id, "report": report})
    assert r.status_code == 200, r.text


def test_the_panel_the_page_reads_is_the_panel_the_api_sends(owned_machine):
    headers, host_id = owned_machine
    _failed_network_check(host_id)
    client.post(
        "/agent/events",
        json={"host_id": host_id, "events": [{"kind": "check.started", "message": "Checking"}]},
    )
    panel = client.get("/api/host-panel", headers=headers).json()
    _holds("HostPanel", panel)
    _holds("HostSummary", panel["summary"])
    assert panel["summary"]["worst"] and panel["summary"]["assistant"]
    _holds("HostSummaryWorst", panel["summary"]["worst"])
    _holds("HostSummaryAssistant", panel["summary"]["assistant"])
    assert panel["account"] is not None, "the usage card has nothing to show an owner"
    _holds("HostAccount", panel["account"])

    view = next(h for h in panel["hosts"] if h["host_id"] == host_id)
    _holds("HostView", view)
    _holds("HostReadiness", view["readiness"])
    _holds("HostAgent", view["agent"])
    _holds("HostActions", view["actions"])
    _holds("HostVerificationView", view["verification"])
    assert view["network"] is not None
    _holds("HostNetwork", view["network"])
    assert view["gpus"], "the machine's reported GPUs are not on its panel"
    for gpu in view["gpus"]:
        _holds("HostGpu", gpu)
    assert view["issues"]
    for issue in view["issues"]:
        _holds("HostIssue", issue)
        for fact in issue.get("facts") or ():
            _holds("IssueFact", fact)
    for layer in view["verification"]["layers"]:
        _holds("HostLayer", layer)
        if layer["issue"] is not None:
            _holds("HostIssue", layer["issue"])

    one = client.get(f"/api/host-panel/hosts/{host_id}", headers=headers).json()
    _holds("HostView", one)
    _holds("HostSummary", client.get("/api/host-panel/summary", headers=headers).json())

    events = client.get(f"/api/host-panel/hosts/{host_id}/events", headers=headers).json()
    assert events["events"]
    for event in events["events"]:
        _holds("HostEvent", event)
        if event["issue"] is not None:
            _holds("HostIssue", event["issue"])


def test_an_install_session_and_a_ticket_are_what_the_page_expects(monkeypatch):
    import support_tickets as st

    monkeypatch.setattr(st, "notify_staff", lambda ticket, what: None)
    headers, _ = _person()
    created = client.post("/api/host-panel/setup-sessions", headers=headers).json()
    _holds("NewSetupSession", created)
    seen = client.get(
        f"/api/host-panel/setup-sessions/{created['session_id']}", headers=headers
    ).json()
    _holds("SetupSession", seen["session"])

    opened = client.post(
        "/api/support/tickets",
        headers=headers,
        json={"category": "hosting", "subject": "Types", "body": "Types"},
    ).json()
    _holds("SupportTicket", opened["ticket"])
    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        conn.execute(
            "DELETE FROM host_setup_sessions WHERE session_id = %s", (created["session_id"],)
        )
