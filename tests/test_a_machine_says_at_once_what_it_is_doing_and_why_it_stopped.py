"""A machine's owner hears at once what it is doing, and why it stopped.

Until agent 2.6.6 and this change, the host panel read itself on timers (the
log every 3 s, the panel every 30 s) and several ways a machine stopped wrote
nothing at all: a check that waited for a rental, a key the server refused, a
GPU the worker could not see. Held here:

* a saved log line is announced on the dashboard's live stream when its
  transaction commits, never when it rolls back, and with no message text;
* the announcement reaches the machine's owner (or the install session's)
  and no one else, an admin included;
* the panel says a check is waiting, not "checking", once the worker says so;
* an offline machine says why when the server (a refused key) or the worker
  (no GPU) said so;
* the network test's "no reading" reasons reach the panel as a cause.
"""

from __future__ import annotations

import json
import os
import time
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


def _person() -> tuple[dict, str]:
    from db import UserStore

    email = f"push-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    r = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Push Owner"},
    )
    token = r.json().get("access_token")
    assert token, f"could not register: {r.status_code} {r.text[:200]}"
    user = UserStore.get_user(email)
    assert user
    return {"Authorization": f"Bearer {token}"}, str(user["user_id"])


def _machine(owner: str, *, online: bool = True) -> str:
    from control_plane.db import control_plane_transaction

    host_id = f"push-{uuid.uuid4().hex[:10]}"
    columns = {
        "payload": {
            "hostname": "push-rig",
            "gpu_model": "RTX 3060",
            "total_vram_gb": 12,
            "num_gpus": 1,
            "agent_version": "2.6.6",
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
        for table in ("host_events", "host_verifications", "agent_commands", "hosts"):
            conn.execute(f"DELETE FROM {table} WHERE host_id = %s", (host_id,))


@pytest.fixture
def owner():
    return _person()


@pytest.fixture
def machine(owner):
    host_id = _machine(owner[1])
    yield host_id
    _forget(host_id)


@pytest.fixture
def quiet_machine(owner):
    host_id = _machine(owner[1], online=False)
    yield host_id
    _forget(host_id)


def _issues(headers: dict, host_id: str) -> list[str]:
    r = client.get("/api/host-panel", headers=headers)
    assert r.status_code == 200, r.text[:300]
    (view,) = [v for v in r.json()["hosts"] if v["host_id"] == host_id]
    return [i["code"] for i in view["issues"]]


# ── The push ──────────────────────────────────────────────────────────


@pytest.fixture
def listener():
    import psycopg
    from db import resolve_postgres_dsn

    import host_events

    conn = psycopg.connect(resolve_postgres_dsn(), autocommit=True)
    conn.execute(f"LISTEN {host_events.STREAM_CHANNEL}")
    yield conn
    conn.close()


def _heard(conn, host_id: str, wait: float = 2.0) -> list[dict]:
    out = []
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        for note in conn.notifies(timeout=0.2, stop_after=50):
            body = json.loads(note.payload)
            if body.get("data", {}).get("host_id") == host_id:
                out.append(body)
        if out:
            break
    return out


def test_a_saved_line_is_announced_when_it_commits_without_its_words(listener, machine):
    import host_events

    host_events.record_many(
        [
            {"host_id": machine, "kind": "check.started", "message": "secret words"},
            {
                "host_id": machine,
                "kind": "check.stage",
                "message": "more words",
                "level": "warn",
                "issue_code": "gpu_identity",
            },
        ]
    )
    (push,) = _heard(listener, machine)
    assert push["type"] == host_events.STREAM_EVENT == "host_event"
    data = push["data"]
    assert data["kinds"] == ["check.started", "check.stage"]
    assert data["level"] == "warn" and data["issue_code"] == "gpu_identity"
    last = host_events.last_event(machine, ["check.stage"])
    assert data["event_id"] == last["event_id"]
    assert "words" not in json.dumps(push)


def test_a_line_that_is_rolled_back_is_never_announced(listener, machine):
    from control_plane.db import control_plane_transaction

    import host_events

    with pytest.raises(RuntimeError):
        with control_plane_transaction() as conn:
            host_events.record_many(
                [{"host_id": machine, "kind": "check.started", "message": "x"}], conn=conn
            )
            raise RuntimeError("the write that carried it failed")
    assert _heard(listener, machine, wait=0.8) == []
    assert host_events.last_event(machine, ["check.started"]) is None


def test_only_the_machines_owner_is_told(owner, machine):
    from db import UserStore
    from routes.health import _dashboard_event_visible

    import host_events

    _, stranger_id = _person()
    stranger = UserStore.get_user_by_id(stranger_id)
    admin = {**stranger, "role": "admin", "is_admin": True}
    mine = UserStore.get_user_by_id(owner[1])
    data = {"host_id": machine, "event_id": 1, "kinds": ["check.started"], "level": "info"}
    host_events._OWNED.clear()
    assert _dashboard_event_visible(mine, data, host_events.STREAM_EVENT) is True
    assert _dashboard_event_visible(stranger, data, host_events.STREAM_EVENT) is False
    # An admin's own panel shows their own machines; the fleet's lines are not theirs.
    assert _dashboard_event_visible(admin, data, host_events.STREAM_EVENT) is False


def test_an_install_session_is_announced_to_the_account_that_started_it(owner):
    from db import UserStore
    from routes.health import _dashboard_event_visible

    import host_events

    session = host_events.create_session(owner[1])
    _, stranger_id = _person()
    data = {"host_id": None, "session_id": session["session_id"], "event_id": 1, "kinds": []}
    host_events._OWNED.clear()
    mine = UserStore.get_user_by_id(owner[1])
    stranger = UserStore.get_user_by_id(stranger_id)
    assert _dashboard_event_visible(mine, data, host_events.STREAM_EVENT) is True
    assert _dashboard_event_visible(stranger, data, host_events.STREAM_EVENT) is False


# ── What the panel says ───────────────────────────────────────────────


def test_a_check_that_waits_for_a_rental_says_so_instead_of_checking(owner, machine):
    import host_events

    headers, _ = owner
    host_events.record(machine, "check.requested", "Asked.", source="owner")
    assert "checking" in _issues(headers, machine)
    host_events.record(
        machine,
        "check.deferred",
        "The check waits until the rental on this machine ends.",
        source="agent",
        issue_code="check_deferred",
        data={"reason": "renting"},
    )
    codes = _issues(headers, machine)
    assert "check_deferred" in codes and "checking" not in codes


def test_a_machine_whose_key_is_refused_says_so_once_an_hour(owner, quiet_machine):
    import host_health

    headers, _ = owner
    host_health._REFUSED_SAID.clear()
    now = time.time()
    assert host_health.note_refused_key(quiet_machine, 403, now=now) is True
    assert host_health.note_refused_key(quiet_machine, 403, now=now + 60) is False
    # Another API worker, with no memory of the first: the log already has it.
    host_health._REFUSED_SAID.clear()
    assert host_health.note_refused_key(quiet_machine, 403, now=now + 120) is False
    assert host_health.note_refused_key(f"no-such-{uuid.uuid4().hex[:8]}", 403) is False
    codes = _issues(headers, quiet_machine)
    assert codes.index("credentials_refused") < codes.index("offline")


def _beat(host_id: str, headers: dict):
    return client.put(
        "/host",
        json={
            "host_id": host_id,
            "ip": "10.0.0.2",
            "gpu_model": "RTX 3060",
            "total_vram_gb": 12,
            "free_vram_gb": 12,
        },
        headers=headers,
    )


def _agent_key(monkeypatch, user_id: str, scopes: list[str]) -> None:
    """The next requests authenticate as an agent key of *user_id* with *scopes*."""
    import routes._deps as deps

    principal = {
        "auth_type": "agent_api_key",
        "user_id": user_id,
        "email": f"{user_id}@keys.test",
        "role": "provider",
        "scopes": scopes,
    }
    monkeypatch.setattr(deps, "_get_current_user", lambda _request: dict(principal))


def test_the_heartbeat_notes_a_refused_key_only_when_the_machines_own_account_holds_it(
    owner, quiet_machine, monkeypatch
):
    """The owner's key that cannot manage machines is named on the owner's panel.

    The heartbeat's host_id is the caller's choice. A key Xcelsior does not know
    names no account, and another account's key is not the machine's, so neither
    may write onto this machine's log (security review of #172: a junk bearer and
    a listed host_id wrote "key refused" onto anyone's panel).
    """
    import host_events
    import host_health
    import routes._deps as deps

    host_health._REFUSED_SAID.clear()
    monkeypatch.setattr(deps, "AUTH_REQUIRED", True)

    # A key Xcelsior does not know.
    assert _beat(quiet_machine, {"Authorization": "Bearer xc-not-a-key"}).status_code == 401
    assert host_events.last_event(quiet_machine, ["credentials.refused"]) is None

    # Another account's working key, naming this machine.
    _, stranger = _person()
    _agent_key(monkeypatch, stranger, ["hosts:read", "hosts:write"])
    assert _beat(quiet_machine, {"Authorization": "Bearer stranger"}).status_code == 403
    assert host_events.last_event(quiet_machine, ["credentials.refused"]) is None

    # The owner's own key, which may not manage machines.
    _agent_key(monkeypatch, owner[1], ["hosts:read"])
    assert _beat(quiet_machine, {"Authorization": "Bearer owners-key"}).status_code == 403
    line = host_events.last_event(quiet_machine, ["credentials.refused"])
    assert line and line["issue_code"] == "credentials_refused"
    assert line["data"] == {"status": 403, "reason": "not_allowed"}


def test_a_rental_the_renter_broke_says_so_on_the_owners_log_and_does_not_count(machine):
    """The renter's own failure is named on the panel; only a host fault counts."""
    import failure_fault
    import host_events

    assert failure_fault.record_failed_attempt(machine, "job-renter-1", "image_not_found") is False
    line = host_events.last_event(machine, ["rental.failed"])
    assert line and line["issue_code"] == "rental_failed_renter"
    assert line["level"] == "info"
    assert line["data"] == {"fault": "renter", "job_id": "job-renter-1", "code": "image_not_found"}
    assert "container image does not exist" in line["message"]
    assert "does not count against it" in line["message"]
    # A failure nobody can place (a control-plane condition) writes nothing.
    assert failure_fault.record_failed_attempt(machine, "job-unknown-1", "agent_exception") is False
    assert host_events.last_event(machine, ["rental.failed"])["event_id"] == line["event_id"]


def test_a_machine_that_lost_its_gpu_says_so_while_offline(owner, quiet_machine):
    import host_events

    headers, _ = owner
    host_events.record(
        quiet_machine,
        "agent.gpu_lost",
        "The worker could not read the GPU and stopped.",
        source="agent",
        level="error",
        issue_code="gpu_lost",
    )
    codes = _issues(headers, quiet_machine)
    assert codes[0] == "gpu_lost" and "offline" in codes


# ── The network test's reasons ────────────────────────────────────────


def test_a_network_test_with_no_reading_names_the_cause():
    from host_health import network_cause
    from verification import check_network_quality

    base = {"packet_loss_pct": 100.0, "jitter_ms": 0.0, "throughput_mbps": 0.0}
    missing = check_network_quality({**base, "ping_error": "missing"}).to_dict()
    assert missing["measured"]["ping_error"] == "missing"
    assert network_cause(missing) == "network_ping_missing"

    refused = check_network_quality({**base, "throughput_error": "rate_limited"}).to_dict()
    assert network_cause(refused) == "network_download_refused"
    assert network_cause({"measured": {"throughput_error": "http_503"}}) == (
        "network_download_refused"
    )

    # An older agent: no reason, but nothing came back from the ping at all.
    assert network_cause(check_network_quality(base).to_dict()) == "network_ping_blocked"
    # A slow link is the connection, not a cause.
    slow = check_network_quality(
        {"packet_loss_pct": 0.0, "jitter_ms": 3.0, "throughput_mbps": 12.0, "latency_avg_ms": 40.0}
    ).to_dict()
    assert network_cause(slow) is None


def test_words_the_agent_did_not_send_never_reach_the_panel():
    from verification import check_network_quality

    base = {"packet_loss_pct": 0.0, "jitter_ms": 1.0, "throughput_mbps": 10.0}
    measured = check_network_quality(
        {**base, "ping_error": "<script>", "throughput_error": "http_999"}
    ).to_dict()["measured"]
    assert "ping_error" not in measured and "throughput_error" not in measured


# ── The page hears every kind the panel reads ─────────────────────────


def test_the_page_reads_its_panel_again_for_every_kind_the_server_reads():
    from pathlib import Path

    import host_events
    from host_health import CHECK_KINDS, MACHINE_KINDS, OFFLINE_CAUSE_CODES, OFFLINE_CAUSE_KINDS

    source = (
        Path(__file__).resolve().parents[1] / "api/frontend/src/lib/host-panel.ts"
    ).read_text()
    block = source.split("export const PANEL_REFRESH_KINDS = new Set([", 1)[1].split("]);", 1)[0]
    kinds = {k.strip().strip('"') for k in block.split(",") if k.strip()}
    assert set(CHECK_KINDS) | set(OFFLINE_CAUSE_KINDS) | set(MACHINE_KINDS) <= kinds
    assert f'export const HOST_STREAM_EVENT = "{host_events.STREAM_EVENT}";' in source
    causes = source.split("export const OFFLINE_CAUSES = new Set([", 1)[1].split("]);", 1)[0]
    assert {c.strip().strip('"') for c in causes.split(",") if c.strip()} == set(
        OFFLINE_CAUSE_CODES
    )


# ── What the owner reads first ────────────────────────────────────────


def _view(host_id: str, online: bool, codes: list[str]) -> dict:
    return {
        "host_id": host_id,
        "name": host_id,
        "online": online,
        "readiness": {"ready": False},
        "gpus": [{}],
        "gpus_online": int(online),
        "gpus_renting": 0,
        "issues": [
            {"code": c, "severity": "blocking", "title": c, "fix_on": "machine", "who": "you"}
            for c in codes
        ],
    }


def test_an_offline_machine_is_the_problem_named_first():
    from host_health import summary

    # Alphabetical order used to put the laptop's slow internet ahead of a
    # tower that stopped earning: the bubble said "Internet too slow".
    worst = summary(
        [
            _view("a-laptop", True, ["network_quality"]),
            _view("b-tower", False, ["gpu_lost", "offline"]),
        ]
    )["worst"]
    assert (worst["host_id"], worst["code"]) == ("b-tower", "gpu_lost")


def test_the_panels_log_says_what_failed_in_its_own_words():
    from types import SimpleNamespace

    from host_health import log_summary

    slow = {"code": "network_quality", "severity": "blocking", "title": "Your internet was slow"}
    update = {"code": "agent_update_available", "severity": "info", "title": "An update is out"}
    failed = log_summary(SimpleNamespace(state="deverified"), [slow, update])
    assert failed == "The check failed: Your internet was slow."
    assert "host panel" not in failed and "deverified" not in failed
    assert log_summary(SimpleNamespace(state="verified"), [update]).startswith("The check passed.")


def test_a_reason_the_line_carries_as_a_code_is_shown_in_words_or_not_at_all():
    from host_health import event_issue

    refused = event_issue(
        {"issue_code": "credentials_refused", "at": time.time(), "data": {"reason": "unknown_key"}}
    )
    details = {f["key"]: f["value"] for f in refused["facts"]}["details"]
    assert "unknown_key" not in details and "deleted, replaced or has expired" in details
    fr = event_issue(
        {"issue_code": "credentials_refused", "at": time.time(), "data": {"reason": "not_allowed"}},
        "fr",
    )
    assert "ne peut pas gérer" in {f["key"]: f["value"] for f in fr["facts"]}["details"]

    deferred = event_issue(
        {"issue_code": "check_deferred", "at": time.time(), "data": {"reason": "renting"}}
    )
    assert "details" not in {f["key"] for f in deferred["facts"]}
    # The worker's own words still show as they are.
    not_run = event_issue(
        {
            "issue_code": "bench_not_run",
            "at": time.time(),
            "data": {"reason": "the bench timed out"},
        }
    )
    assert {f["key"]: f["value"] for f in not_run["facts"]}["details"] == "the bench timed out"
