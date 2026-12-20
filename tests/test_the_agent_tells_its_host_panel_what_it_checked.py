"""The agent tells its host panel what it checked, and measures the network again when asked.

Agent 2.6.5 (2026-12-19). Until it, a host learned what its machine was doing
only from the worker's journal, on the machine, and a single slow minute on a
home connection failed the network test and cost the host its verification
until the next check. Now the agent queues the lines its owner's host panel
shows and sends them with POST /agent/events; when only the network test fell
short the server can ask for it again in the same check (``retry``), and a
re-test the server asks for later (reverify scope ``network``) measures the
network alone, reusing the day's GPU benchmark.
"""

from __future__ import annotations

import copy
import logging
import threading
import time
from types import SimpleNamespace

import pytest

import worker_agent

UUID_A = "GPU-f22a551d-2bee-2f17-22af-454481edcdc7"
UUID_B = "GPU-0b1c2d3e-4f50-6172-8394-a5b6c7d8e9f0"


@pytest.fixture
def panel(monkeypatch):
    """An empty host-panel queue that nothing sends on its own."""
    monkeypatch.setattr(worker_agent, "_host_events", [])
    monkeypatch.setattr(worker_agent, "_host_events_overflow", 0)
    monkeypatch.setattr(worker_agent, "_host_events_retry_at", 0.0)
    monkeypatch.setattr(worker_agent, "_host_events_flushing", threading.Lock())
    monkeypatch.setattr(worker_agent, "flush_host_events_soon", lambda: None)
    return worker_agent


def _kinds(agent) -> list[str]:
    return [e["kind"] for e in agent._host_events]


# ── The queue ───────────────────────────────────────────────────────


def test_the_queue_keeps_the_newest_lines_and_counts_the_ones_it_dropped(panel, monkeypatch):
    monkeypatch.setattr(panel, "_HOST_EVENTS_MAX", 5)
    for n in range(8):
        panel.host_event("check.step", f"line {n}")
    assert [e["message"] for e in panel._host_events] == [f"line {n}" for n in range(3, 8)]
    assert panel._host_events_overflow == 3


def test_a_line_with_an_unknown_level_is_info_and_its_message_is_bounded(panel):
    panel.host_event("agent.error", "x" * 5000, level="debug", issue_code="offline")
    event = panel._host_events[0]
    assert event["level"] == "info" and len(event["message"]) == 2000
    assert event["issue_code"] == "offline" and isinstance(event["at"], float)


class _Resp(SimpleNamespace):
    pass


@pytest.fixture
def api(panel, monkeypatch):
    """This host, named and pointed at an API that a test stands in for."""
    monkeypatch.setattr(panel, "HOST_ID", "rig-01")
    monkeypatch.setattr(panel, "SCHEDULER_URL", "http://localhost:9501")
    monkeypatch.setattr(panel, "_AGENT_V2_PATHS", False)
    monkeypatch.setattr(panel, "_api_headers", lambda: {})
    return panel


def test_lines_go_to_the_api_fifty_at_a_time_with_this_host_named(api, monkeypatch):
    sent = []

    def fake_request(method, url, json=None, headers=None, timeout=None):
        sent.append((method, url, copy.deepcopy(json)))
        return _Resp(status_code=200)

    monkeypatch.setattr(api, "_api_request", fake_request)
    for n in range(120):
        api.host_event("check.step", f"line {n}")
    assert api.flush_host_events() == 120
    assert [len(body["events"]) for _m, _u, body in sent] == [50, 50, 20]
    assert all(m == "post" and u == "http://localhost:9501/agent/events" for m, u, _ in sent)
    assert all(body["host_id"] == "rig-01" for _m, _u, body in sent)
    assert sent[0][2]["events"][0]["message"] == "line 0"
    assert api._host_events == []


def test_a_send_that_fails_keeps_the_lines_in_order_and_waits_before_trying_again(api, monkeypatch):
    panel = api
    calls = []

    def unreachable(*_a, **_k):
        calls.append(1)
        raise worker_agent.requests.ConnectionError("no route")

    monkeypatch.setattr(panel, "_api_request", unreachable)
    panel.host_event("check.started", "first")
    panel.host_event("check.finished", "second")
    assert panel.flush_host_events() == 0
    assert [e["message"] for e in panel._host_events] == ["first", "second"]
    # Inside the wait nothing is tried; an exit for a restart still tries.
    assert panel.flush_host_events() == 0 and len(calls) == 1
    assert panel.flush_host_events(force=True) == 0 and len(calls) == 2


def test_an_api_without_the_endpoint_drops_the_batch_instead_of_retrying_it_for_ever(
    api, monkeypatch
):
    panel = api
    monkeypatch.setattr(panel, "_api_request", lambda *a, **k: _Resp(status_code=404))
    panel.host_event("check.started", "first")
    assert panel.flush_host_events() == 0
    assert panel._host_events == []


def test_a_server_error_keeps_the_batch(api, monkeypatch):
    panel = api
    monkeypatch.setattr(panel, "_api_request", lambda *a, **k: _Resp(status_code=503))
    panel.host_event("check.started", "first")
    assert panel.flush_host_events() == 0
    assert [e["message"] for e in panel._host_events] == ["first"]


def test_lines_not_sent_before_a_restart_are_sent_by_the_next_run(panel, monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "__file__", str(tmp_path / "worker_agent.py"))
    panel.host_event("agent.upgrade.started", "Updating the worker from 2.6.4 to 2.6.5.")
    panel._save_host_events()
    saved = tmp_path / panel._HOST_EVENTS_FILE
    assert saved.is_file() and (saved.stat().st_mode & 0o777) == 0o600

    monkeypatch.setattr(panel, "_host_events", [])
    assert panel._load_host_events() == 1
    assert _kinds(panel) == ["agent.upgrade.started"]
    assert not saved.exists()


# ── Reporting a check ───────────────────────────────────────────────


class _Clock(threading.Event):
    """A shutdown flag whose waits return at once and are recorded."""

    def __init__(self):
        super().__init__()
        self.waits: list[float] = []

    def wait(self, timeout=None):
        self.waits.append(timeout)
        return self.is_set()


def _retry(attempt, of=3, after=45):
    return {"retry": {"check": "network_quality", "after_sec": after, "attempt": attempt, "of": of}}


@pytest.fixture
def reporting(panel, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(panel, "_shutdown", clock)
    state = SimpleNamespace(sent=[], answers=[], benches=[], clock=clock)

    def report(full_report):
        state.sent.append(copy.deepcopy(full_report))
        return state.answers.pop(0) if state.answers else None

    def network():
        return state.benches.pop(0) if state.benches else None

    monkeypatch.setattr(panel, "report_verification", report)
    monkeypatch.setattr(panel, "run_network_benchmark", network)
    return state


def test_the_network_is_measured_again_while_the_server_asks_and_the_report_sent_whole(
    reporting,
):
    reporting.answers = [_retry(1), _retry(2), {"state": "verified", "score": 91}]
    reporting.benches = [
        {"throughput_mbps": 40.0, "packet_loss_pct": 1.0, "jitter_ms": 3.0},
        {"throughput_mbps": 180.0, "packet_loss_pct": 0.0, "jitter_ms": 2.0},
    ]
    report = {"tflops": 30.0, "throughput_mbps": 1.1, "packet_loss_pct": 10.0, "jitter_ms": 1.0}
    result = worker_agent.submit_verification(report)

    assert result == {"state": "verified", "score": 91}
    assert [r["network_retry"] for r in reporting.sent] == [
        {"supported": True, "attempt": 1},
        {"supported": True, "attempt": 2},
        {"supported": True, "attempt": 3},
    ]
    assert [r["throughput_mbps"] for r in reporting.sent] == [1.1, 40.0, 180.0]
    # The other checks' results ride along unchanged.
    assert all(r["tflops"] == 30.0 for r in reporting.sent)
    assert reporting.clock.waits == [45.0, 45.0]
    assert _kinds(worker_agent).count("check.network_retry") == 2


def test_the_agent_stops_measuring_at_the_servers_count_and_at_its_own(reporting):
    # The server's own count: attempt 3 of 3 is the last.
    reporting.answers = [_retry(1), _retry(2), _retry(3)]
    worker_agent.submit_verification({})
    assert len(reporting.sent) == 3

    # However often a server asks, five measurements and five-minute waits at most.
    reporting.sent.clear()
    reporting.clock.waits.clear()
    reporting.answers = [_retry(n, of=10, after=9999) for n in range(1, 11)]
    worker_agent.submit_verification({})
    assert len(reporting.sent) == worker_agent._NETWORK_RETRY_MAX
    assert set(reporting.clock.waits) == {float(worker_agent._NETWORK_RETRY_WAIT_CAP_SEC)}


def test_a_retry_for_any_other_check_or_no_answer_ends_the_check(reporting):
    reporting.answers = [{"retry": {"check": "gpu_identity", "after_sec": 5, "of": 3}}]
    worker_agent.submit_verification({})
    assert len(reporting.sent) == 1
    reporting.sent.clear()
    worker_agent.submit_verification({})  # no answer at all
    assert len(reporting.sent) == 1


def test_a_shutdown_during_the_wait_sends_nothing_more(reporting):
    reporting.clock.set()
    reporting.answers = [_retry(1)]
    worker_agent.submit_verification({})
    assert len(reporting.sent) == 1


def test_the_journal_says_what_failed_what_to_do_and_where_the_panel_is(reporting, caplog):
    reporting.answers = [
        {
            "state": "deverified",
            "score": 40,
            "summary": "Verification deverified: Your internet connection was too slow "
            "(network_quality). What to do: see the host panel.",
            "issues": [
                {
                    "code": "network_quality",
                    "title": "Your internet connection was too slow",
                    "steps": ["Plug the machine into your router with an Ethernet cable."],
                }
            ],
            "panel_url": "https://xcelsior.ca/dashboard/hosting?host=rig-01",
            "checks": [
                {"check_name": "gpu_identity", "passed": True, "status": "pass"},
                {
                    "check_name": "network_quality",
                    "passed": False,
                    "status": "fail",
                    "actual": "loss=10.0%, jitter=1.0ms, throughput=1.1 Mbps",
                    "expected": ">= 100 Mbps",
                },
            ],
        }
    ]
    with caplog.at_level(logging.INFO, logger=worker_agent.log.name):
        worker_agent.submit_verification({})
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("Verification deverified" in m for m in warnings)
    assert any("Ethernet cable" in m for m in warnings)
    assert any("dashboard/hosting?host=rig-01" in m for m in warnings)

    steps = [e for e in worker_agent._host_events if e["kind"] == "check.step"]
    assert [(e["data"]["layer"], e["data"]["status"], e.get("issue_code")) for e in steps] == [
        ("gpu_identity", "pass", None),
        ("network_quality", "fail", "network_quality"),
    ]
    finished = [e for e in worker_agent._host_events if e["kind"] == "check.finished"]
    assert finished[-1]["data"]["state"] == "deverified" and finished[-1]["level"] == "warn"


# ── A network-only re-test ──────────────────────────────────────────


@pytest.fixture
def last_check(reporting, monkeypatch, tmp_path):
    """A full check from an hour ago, of the GPUs this machine still has."""
    monkeypatch.setattr(worker_agent, "_FULL_REPORT_PATH", str(tmp_path / "last-full-check.json"))
    monkeypatch.setattr(worker_agent, "_last_full_report", None)
    monkeypatch.setattr(worker_agent, "_latest_compute_score", None)
    identities = [{"index": 0, "gpu_uuid": UUID_A, "serial": "", "pci_bus_id": "x"}]
    monkeypatch.setattr(
        worker_agent, "collect_gpu_identities_for_verification", lambda: list(identities)
    )
    worker_agent._remember_full_report(
        {
            "tflops": 30.0,
            "gpu_identities": identities,
            "throughput_mbps": 1.1,
            "packet_loss_pct": 10.0,
            "network_retry": {"supported": True, "attempt": 1},
        }
    )
    worker_agent._last_full_report["at"] = time.time() - 3600
    monkeypatch.setattr(
        worker_agent,
        "bench_each_gpu",
        lambda identities: pytest.fail("a network-only re-test must not benchmark the GPU"),
    )
    return SimpleNamespace(identities=identities, reporting=reporting)


def test_a_network_only_retest_reuses_the_last_full_check_and_measures_only_the_network(
    last_check,
):
    last_check.reporting.answers = [{"state": "verified", "score": 90}]
    last_check.reporting.benches = [{"throughput_mbps": 250.0, "packet_loss_pct": 0.0}]
    score = worker_agent.run_verification_cycle(
        {"gpu_model": "RTX 3060", "total_vram_gb": 12.0}, {"runc": "1.4.0"}, scope="network"
    )
    assert score == 3.0
    (sent,) = last_check.reporting.sent
    assert sent["tflops"] == 30.0 and sent["throughput_mbps"] == 250.0
    assert sent["packet_loss_pct"] == 0.0 and sent["versions"] == {"runc": "1.4.0"}
    assert sent["reused_full_check_at"] == worker_agent._last_full_report["at"]
    started = [e for e in worker_agent._host_events if e["kind"] == "check.started"]
    assert started[-1]["data"] == {"scope": "network", "stage": "network"}


def test_a_full_check_on_disk_serves_a_retest_after_a_restart(last_check, monkeypatch):
    worker_agent._save_full_report()
    monkeypatch.setattr(worker_agent, "_last_full_report", None)
    assert worker_agent._effective_scope("network") == "network"


@pytest.mark.parametrize("change", ["a day old", "other gpus", "other agent version", "none"])
def test_without_a_usable_full_check_the_retest_is_a_full_check(last_check, monkeypatch, change):
    if change == "a day old":
        worker_agent._last_full_report["at"] = time.time() - 25 * 3600
    elif change == "other gpus":
        monkeypatch.setattr(
            worker_agent,
            "collect_gpu_identities_for_verification",
            lambda: [{"index": 0, "gpu_uuid": UUID_B}],
        )
    elif change == "other agent version":
        worker_agent._last_full_report["version"] = "2.6.4"
    else:
        monkeypatch.setattr(worker_agent, "_last_full_report", None)
    assert worker_agent._effective_scope("network") == "full"


def test_only_a_full_check_that_benched_every_gpu_is_kept_for_reuse(reporting, monkeypatch):
    monkeypatch.setattr(worker_agent, "_last_full_report", None)
    monkeypatch.setattr(worker_agent, "collect_system_specs", lambda: {})
    monkeypatch.setattr(worker_agent, "report_benchmark", lambda *a, **k: None)
    monkeypatch.setattr(
        worker_agent,
        "collect_gpu_identities_for_verification",
        lambda: [{"index": 0, "gpu_uuid": UUID_A, "serial": "", "pci_bus_id": "x"}],
    )
    failure = {"gpu_uuid": UUID_A, "reason": "the benchmark exited with code 1"}
    monkeypatch.setattr(worker_agent, "bench_each_gpu", lambda ids: ([], [], [failure]))
    worker_agent.run_verification_cycle({"gpu_model": "RTX 3060", "total_vram_gb": 12.0}, {})
    assert worker_agent._last_full_report is None

    monkeypatch.setattr(worker_agent, "bench_each_gpu", lambda ids: ([{"tflops": 30.0}], [], []))
    worker_agent.run_verification_cycle({"gpu_model": "RTX 3060", "total_vram_gb": 12.0}, {})
    kept = worker_agent._last_full_report["report"]
    assert kept["tflops"] == 30.0 and "network_retry" not in kept


# ── The reverify command's scope ────────────────────────────────────


@pytest.fixture
def idle(panel, monkeypatch, tmp_path):
    monkeypatch.setattr(worker_agent, "_active_containers", {})
    monkeypatch.setattr(worker_agent, "_v2_attempts", {})
    monkeypatch.setattr(worker_agent, "_v2_starts_in_progress", set())
    monkeypatch.setattr(worker_agent, "_reverify_running", threading.Event())
    monkeypatch.setattr(worker_agent, "_reverify_pending", threading.Event())
    monkeypatch.setattr(worker_agent, "_reverify_pending_scope", "full")
    monkeypatch.setattr(worker_agent, "_REVERIFY_PENDING_PATH", str(tmp_path / "reverify-pending"))
    monkeypatch.setattr(worker_agent, "_outside_use_deferred_at", None)
    monkeypatch.setattr(worker_agent, "_effective_scope", lambda scope: scope)
    return worker_agent


def test_a_network_reverify_reaches_the_check_and_ignores_the_hosts_own_gpu_use(idle, monkeypatch):
    started = []
    monkeypatch.setattr(
        idle, "gpu_outside_use", lambda: pytest.fail("a network re-test does not list GPU use")
    )

    class _Thread:
        def __init__(self, target=None, kwargs=None, **_):
            started.append(kwargs)

        def start(self):
            pass

    monkeypatch.setattr(idle.threading, "Thread", _Thread)
    cmd = {"id": "c1", "command": "reverify", "args": {"reason": "network", "scope": "network"}}
    assert idle._dispatch_agent_commands([cmd]) == 1
    assert started == [{"scope": "network"}]


def test_a_waiting_full_check_is_not_narrowed_by_a_later_network_request(idle, tmp_path):
    idle._active_containers["job-1"] = {"container": "xcl-job-1"}
    assert idle._start_reverification("full") is False
    assert idle._start_reverification("network") is False
    assert idle._reverify_pending_scope == "full"

    idle._clear_reverify_pending()
    assert idle._start_reverification("network") is False
    assert idle._reverify_pending_scope == "network"
    # The scope survives a restart with the request.
    idle._reverify_pending.clear()
    idle._reverify_pending_scope = "full"
    assert idle._restore_reverify_pending() is True
    assert idle._reverify_pending_scope == "network"


# ── Upgrades ────────────────────────────────────────────────────────


def test_an_update_the_agent_refuses_tells_the_panel_why(panel, monkeypatch):
    assert worker_agent._handle_upgrade_agent({"version": "not a version"}) is False
    (event,) = [e for e in worker_agent._host_events if e["kind"] == "agent.upgrade.failed"]
    assert event["issue_code"] == "upgrade_failed" and event["level"] == "warn"
    assert worker_agent.VERSION in event["message"]


def test_the_first_heartbeat_after_an_update_says_it_applied(panel, tmp_path):
    worker_agent._write_upgrade_record(
        tmp_path, from_version="2.6.4", to_version="2.6.5", agent_sha256="a" * 64, files=[]
    )
    worker_agent._note_upgrade_applied(tmp_path)
    (event,) = worker_agent._host_events
    assert event["kind"] == "agent.upgrade.applied"
    assert event["data"] == {"from": "2.6.4", "to": worker_agent.VERSION}


# ── Problems the owner can act on, named exactly ──────────────────────


def test_a_worker_that_cannot_see_its_gpu_says_so_once_per_half_hour(panel, monkeypatch, tmp_path):
    """systemd starts a worker that exits within seconds; the panel hears it once.

    The line is sent before the worker exits (nothing else would send it), and
    a marker beside the agent keeps the next restarts quiet for half an hour.
    """
    mark = tmp_path / ".gpu-lost-said"
    monkeypatch.setattr(panel, "_gpu_lost_mark_path", lambda: mark)
    sent = []
    monkeypatch.setattr(
        panel, "_send_host_events_before_exit", lambda: sent.append(len(panel._host_events))
    )

    panel._say_gpu_lost("NVML Shared Library Not Found")
    panel._say_gpu_lost("NVML Shared Library Not Found")

    (line,) = [e for e in panel._host_events if e["kind"] == "agent.gpu_lost"]
    assert line["level"] == "error" and line["issue_code"] == "gpu_lost"
    assert "NVML Shared Library Not Found" in line["message"]
    assert sent == [1] and mark.exists()

    # Half an hour later it is said again.
    old = time.time() - panel._GPU_LOST_SAY_EVERY_SEC - 5
    import os

    os.utime(mark, (old, old))
    panel._say_gpu_lost("NVML Shared Library Not Found")
    assert len([e for e in panel._host_events if e["kind"] == "agent.gpu_lost"]) == 2


def test_a_failed_step_carries_the_servers_own_issue_for_its_layer(panel):
    """A missing ping command is not a slow connection: the step names the cause."""
    panel._after_verification(
        {
            "state": "deverified",
            "summary": "Not verified: the network test got no reading.",
            "issues": [
                {
                    "code": "network_ping_missing",
                    "layer": "network_quality",
                    "title": "Ping is missing",
                }
            ],
            "checks": [
                {"check_name": "network_quality", "status": "fail", "actual": "loss=100%"},
                {"check_name": "pcie_bandwidth", "status": "fail", "actual": "2 GB/s"},
                {"check_name": "thermal_stability", "status": "pass"},
            ],
        }
    )
    steps = {e["data"]["layer"]: e for e in panel._host_events if e["kind"] == "check.step"}
    assert steps["network_quality"]["issue_code"] == "network_ping_missing"
    assert steps["pcie_bandwidth"]["issue_code"] == "pcie_bandwidth"
    assert steps["thermal_stability"].get("issue_code") is None


@pytest.mark.parametrize(
    ("status", "error", "word"),
    [
        (429, None, "rate_limited"),
        (403, None, "refused"),
        (502, None, "http_502"),
        (None, TimeoutError("read timed out"), "timeout"),
        (None, ValueError("Incomplete network diagnostic payload"), "incomplete"),
        (None, ConnectionError("no route"), "unreachable"),
    ],
)
def test_a_download_test_with_no_reading_says_why_in_one_word(status, error, word):
    if status is not None:
        error = RuntimeError("HTTP error")
        error.response = SimpleNamespace(status_code=status)
    assert worker_agent._network_error_word(error) == word
