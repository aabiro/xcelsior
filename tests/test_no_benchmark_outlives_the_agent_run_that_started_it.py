"""No benchmark outlives the agent run that started it (agent 2.6.4).

Production, 2026-12-19: an upgrade reached a host while its startup benchmark
ran. The agent exits for the restart with ``os._exit``; systemd killed the
benchmark's ``docker run`` client, and the container ran on, because as the
container's PID 1 the benchmark ignored the SIGTERM the client forwarded. The
next agent run counted every container labelled a benchmark as its own, so its
benchmark ran beside the orphan on the same card, measured a third of the
card's compute and half its free memory, and the host was de-verified.

Now every benchmark container also names the agent run that started it. The
agent removes its own before it exits (a stop, an upgrade, a rollback), removes
any an earlier run left at startup and before every benchmark, and counts one
it has not removed yet as outside use (tests/test_worker_verification_report.py).
A verification cut short by a shutdown is not reported, and the benchmark exits
on SIGTERM.
"""

from __future__ import annotations

import ast
import inspect
import json
import logging
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import worker_agent
import xcelsior_bench

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "workers" / "xcelsior_bench.py"
GPU = "GPU-01111111-2222-3333-4444-555555555555"
EARLIER_RUN = "0123456789abcdef0123456789abcdef"
LISTING = [
    "docker",
    "ps",
    "--all",
    "--no-trunc",
    "--filter",
    "label=ai.xcelsior.benchmark=true",
    "--format",
    '{{.ID}}\t{{.Label "ai.xcelsior.benchmark.run"}}',
]


@pytest.fixture
def docker(monkeypatch):
    """``docker ps --all`` and ``docker rm --force`` as the agent calls them, from a table.

    ``containers`` maps an id to the run label it carries ("" for none, as an
    agent before 2.6.4 started it). ``docker rm`` removes from it.
    """
    state = SimpleNamespace(containers={}, list_rc=0, rm_fails={}, calls=[])
    monkeypatch.setattr(worker_agent, "_shutdown", threading.Event())
    monkeypatch.setattr(worker_agent, "_running_benchmarks", set())

    def run(cmd, **_kwargs):
        state.calls.append(list(cmd))
        if cmd == LISTING:
            rows = "".join(f"{cid}\t{run}\n" for cid, run in state.containers.items())
            return subprocess.CompletedProcess(cmd, state.list_rc, rows, "")
        if cmd[:3] == ["docker", "rm", "--force"]:
            cid = cmd[3]
            if cid in state.rm_fails:
                return subprocess.CompletedProcess(cmd, 1, "", state.rm_fails[cid])
            if state.containers.pop(cid, None) is None:
                return subprocess.CompletedProcess(
                    cmd, 1, "", f"Error response from daemon: No such container: {cid}"
                )
            return subprocess.CompletedProcess(cmd, 0, cid + "\n", "")
        raise AssertionError(f"unexpected command {cmd}")

    monkeypatch.setattr(worker_agent.subprocess, "run", run)
    return state


def _removed(state) -> list[str]:
    return [cmd[3] for cmd in state.calls if cmd[:3] == ["docker", "rm", "--force"]]


# ── An earlier run's benchmarks are removed ───────────────────────────


def test_only_the_benchmarks_an_earlier_run_left_are_removed(docker):
    ours, theirs, unlabelled = "a" * 64, "b" * 64, "c" * 64
    docker.containers = {ours: worker_agent.AGENT_RUN_ID, theirs: EARLIER_RUN, unlabelled: ""}
    assert worker_agent.remove_orphaned_benchmarks() == 2
    assert _removed(docker) == [theirs, unlabelled]
    assert docker.containers == {ours: worker_agent.AGENT_RUN_ID}


def test_with_no_benchmark_left_nothing_is_removed(docker):
    docker.containers = {"a" * 64: worker_agent.AGENT_RUN_ID}
    assert worker_agent.remove_orphaned_benchmarks() == 0
    assert docker.calls == [LISTING]


def test_when_docker_cannot_list_them_nothing_is_removed(docker, caplog):
    docker.containers = {"b" * 64: EARLIER_RUN}
    docker.list_rc = 1
    with caplog.at_level(logging.WARNING, logger=worker_agent.log.name):
        assert worker_agent.remove_orphaned_benchmarks() == 0
    assert _removed(docker) == []
    assert "could not be listed" in caplog.text


def test_without_docker_at_all_nothing_is_removed(monkeypatch):
    def run(cmd, **_kwargs):
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(worker_agent.subprocess, "run", run)
    assert worker_agent.remove_orphaned_benchmarks() == 0


def test_a_container_docker_will_not_remove_is_not_counted_and_is_logged(docker, caplog):
    stuck, gone = "b" * 64, "c" * 64
    docker.containers = {stuck: EARLIER_RUN, gone: EARLIER_RUN}
    docker.rm_fails = {
        stuck: "Error response from daemon: cannot remove container: permission denied",
        # Removed by the time docker rm asked: older Docker exits 1 for it.
        gone: f"Error response from daemon: No such container: {gone}",
    }
    with caplog.at_level(logging.WARNING, logger=worker_agent.log.name):
        assert worker_agent.remove_orphaned_benchmarks() == 1
    assert f"Could not remove benchmark container {stuck[:12]}: " in caplog.text
    assert "permission denied" in caplog.text
    assert gone[:12] not in caplog.text


def test_a_benchmark_starts_only_once_an_earlier_runs_are_gone(docker, monkeypatch):
    events: list[str] = []
    docker.containers = {"b" * 64: EARLIER_RUN}
    listing_and_removal = worker_agent.subprocess.run

    def run(cmd, **kwargs):
        if cmd[0] == worker_agent.sys.executable:
            events.append("benchmark")
            report = {"schema": xcelsior_bench.SCHEMA, "gpu_uuid": GPU, "errors": {}}
            return SimpleNamespace(returncode=0, stdout=json.dumps(report), stderr="")
        result = listing_and_removal(cmd, **kwargs)
        if cmd[:2] == ["docker", "rm"]:
            events.append("removed")
        return result

    def outside_use():
        events.append("outside use read")
        return {}

    monkeypatch.setattr(worker_agent.subprocess, "run", run)
    monkeypatch.setattr(worker_agent, "_bench_source", lambda: "print()")
    monkeypatch.setattr(worker_agent, "gpu_outside_use", outside_use)
    benches, waiting, failed = worker_agent.bench_each_gpu([{"index": 0, "gpu_uuid": GPU}])
    assert len(benches) == 1 and waiting == [] and failed == []
    assert events == ["removed", "outside use read", "benchmark"]


def test_the_agent_removes_them_at_startup_before_its_first_heartbeat():
    """An orphan's load would read as outside use and take its card out of placement."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(worker_agent.main)))
    calls = [
        node.func.id
        for node in sorted(ast.walk(tree), key=lambda n: (getattr(n, "lineno", 0), 0))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert "remove_orphaned_benchmarks" in calls
    assert calls.index("remove_orphaned_benchmarks") < calls.index("heartbeat")
    assert calls.index("_use_worker_docker_config") < calls.index("remove_orphaned_benchmarks")


# ── This run's benchmarks never outlive it ────────────────────────────


def _image_bench(docker, monkeypatch, docker_run):
    """``_bench_card`` taking the benchmark-image path; ``docker_run(cmd)`` answers the run."""
    listing_and_removal = worker_agent.subprocess.run

    def run(cmd, **kwargs):
        if cmd[0] == worker_agent.sys.executable:
            return SimpleNamespace(
                returncode=2, stdout=json.dumps({"error": "no_torch"}), stderr=""
            )
        if cmd[:3] == ["docker", "image", "inspect"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[:2] == ["docker", "run"]:
            docker.calls.append(list(cmd))
            return docker_run(cmd, **kwargs)
        return listing_and_removal(cmd, **kwargs)

    monkeypatch.setattr(worker_agent.subprocess, "run", run)
    monkeypatch.setattr(worker_agent, "_bench_source", lambda: "print()")
    monkeypatch.setattr(worker_agent, "_cdi_offers_gpus", lambda uuids: False)


def _name(cmd: list[str]) -> str:
    return cmd[cmd.index("--name") + 1]


def test_a_benchmark_whose_client_the_timeout_killed_is_removed_by_name(docker, monkeypatch):
    """--rm removes a container only when its client sees it exit."""

    def docker_run(cmd, **kwargs):
        docker.containers[_name(cmd)] = worker_agent.AGENT_RUN_ID
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    _image_bench(docker, monkeypatch, docker_run)
    data, why = worker_agent._bench_card(GPU)
    assert data is None and why.startswith("the benchmark did not finish in ")
    (run_cmd,) = [c for c in docker.calls if c[:2] == ["docker", "run"]]
    assert _removed(docker) == [_name(run_cmd)]
    assert docker.containers == {}
    assert worker_agent._running_benchmarks == set()


def test_a_stop_removes_the_running_benchmark_and_starts_no_other(docker, monkeypatch):
    started, cut_short = threading.Event(), threading.Event()

    def docker_run(cmd, **_kwargs):
        docker.containers[_name(cmd)] = worker_agent.AGENT_RUN_ID
        started.set()
        # Runs until docker rm --force kills it; the client then exits 137.
        assert cut_short.wait(timeout=10)
        return SimpleNamespace(returncode=137, stdout="", stderr="")

    _image_bench(docker, monkeypatch, docker_run)
    removal = worker_agent.subprocess.run

    def run(cmd, **kwargs):
        result = removal(cmd, **kwargs)
        if cmd[:2] == ["docker", "rm"]:
            cut_short.set()
        return result

    monkeypatch.setattr(worker_agent.subprocess, "run", run)
    # The rest of a graceful shutdown, which has nothing to preserve here.
    monkeypatch.setattr(worker_agent, "_resume_pause_on_shutdown", lambda: None)
    monkeypatch.setattr(worker_agent, "_v2_journal_save", lambda: True)
    monkeypatch.setattr(worker_agent, "_v2_attempts", {})
    monkeypatch.setattr(worker_agent, "_v2_journal_loaded", True, raising=False)
    monkeypatch.setattr(worker_agent, "_active_containers", {})
    monkeypatch.setattr(worker_agent, "_DEREGISTER_ON_EXIT", False)
    monkeypatch.setattr(worker_agent, "cleanup_orphaned_volume_mounts", lambda: None)

    result: dict = {}
    bench = threading.Thread(target=lambda: result.update(card=worker_agent._bench_card(GPU)))
    bench.start()
    assert started.wait(timeout=10)
    worker_agent.graceful_shutdown()
    bench.join(timeout=10)
    assert not bench.is_alive()

    (run_cmd,) = [c for c in docker.calls if c[:2] == ["docker", "run"]]
    assert _removed(docker)[0] == _name(run_cmd)
    assert docker.containers == {}
    assert result["card"][0] is None
    assert worker_agent._running_benchmarks == set()
    # Shutting down: the next benchmark never starts.
    before = len(docker.calls)
    assert worker_agent._bench_card(GPU) == (None, "the agent is shutting down")
    assert len(docker.calls) == before


def test_a_shutdown_with_no_benchmark_running_leaves_docker_alone(docker):
    worker_agent._shutdown.set()
    worker_agent.stop_own_benchmarks()
    assert docker.calls == []


def test_an_exit_for_a_restart_stops_this_runs_benchmarks_and_survives_a_failure(
    docker, monkeypatch, caplog
):
    docker.containers = {"xcelsior-bench-0123456789ab": worker_agent.AGENT_RUN_ID}
    worker_agent._running_benchmarks.add("xcelsior-bench-0123456789ab")
    worker_agent._stop_benchmarks_for_restart()
    assert worker_agent._shutdown.is_set()
    assert _removed(docker) == ["xcelsior-bench-0123456789ab"]

    def broken():
        raise RuntimeError("docker hung")

    monkeypatch.setattr(worker_agent, "stop_own_benchmarks", broken)
    with caplog.at_level(logging.ERROR, logger=worker_agent.log.name):
        worker_agent._stop_benchmarks_for_restart()  # the restart still goes ahead
    assert "Stopping this run's benchmarks failed" in caplog.text


def test_every_exit_for_a_restart_stops_this_runs_benchmarks_first():
    """An upgrade, a rollback, and the rollback after an upgrade the API refuses."""
    tree = ast.parse(inspect.getsource(worker_agent))
    exits = []
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef):
            continue
        for block in ast.walk(function):
            body = getattr(block, "body", None)
            if not isinstance(body, list):
                continue
            calls = [ast.unparse(s.value) for s in body if isinstance(s, ast.Expr)]
            for i, call in enumerate(calls):
                if call.startswith("os._exit("):
                    exits.append((function.name, "_stop_benchmarks_for_restart()" in calls[:i]))
    assert sorted(exits) == [
        ("_handle_rollback_agent", True),
        ("_handle_upgrade_agent", True),
        ("_maybe_rollback_after_upgrade", True),
    ]


# ── A verification cut short is not reported ─────────────────────────


@pytest.mark.parametrize("during", ["benchmark", "network benchmark"])
def test_a_verification_cut_short_by_a_shutdown_is_not_reported(monkeypatch, during):
    shutdown = threading.Event()
    monkeypatch.setattr(worker_agent, "_shutdown", shutdown)
    sent: list = []
    bench = worker_agent._verification_fields(
        {"schema": xcelsior_bench.SCHEMA, "gpu_uuid": GPU, "fp16_tflops": 70.0, "errors": {}}
    )

    def bench_each_gpu(_identities):
        if during == "benchmark":
            shutdown.set()
        return [bench], [], []

    def network():
        if during == "network benchmark":
            shutdown.set()
        return None

    monkeypatch.setattr(worker_agent, "bench_each_gpu", bench_each_gpu)
    monkeypatch.setattr(worker_agent, "run_network_benchmark", network)
    monkeypatch.setattr(worker_agent, "report_benchmark", lambda *a, **k: sent.append(a))
    monkeypatch.setattr(worker_agent, "report_verification", lambda r: sent.append(r))
    monkeypatch.setattr(worker_agent, "collect_gpu_identities_for_verification", lambda: None)
    monkeypatch.setattr(worker_agent, "collect_system_specs", lambda: {})
    result = worker_agent.run_verification_cycle({"gpu_model": "RTX 3060", "total_vram_gb": 12}, {})
    assert result is None
    if during == "benchmark":
        assert sent == []
    else:
        # The bench row was stored before the shutdown; the verification is not sent.
        assert len(sent) == 1 and isinstance(sent[0], tuple)


# ── The benchmark itself exits on SIGTERM ─────────────────────────────


def test_the_benchmark_exits_on_sigterm(tmp_path):
    """As a container's PID 1 the kernel spares it SIGTERM's default action.

    Run as a script, the benchmark handles SIGTERM itself and exits 143. A
    process left to the default action would die by the signal (-15) instead,
    and as PID 1 would not die at all. A ``torch`` that never finishes
    importing holds the run where a real one spends its minutes.
    """
    loaded = tmp_path / "loaded"
    (tmp_path / "torch.py").write_text(
        "import os, pathlib, time\n"
        "pathlib.Path(os.environ['BENCH_TEST_LOADED']).touch()\n"
        "time.sleep(60)\n"
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(tmp_path),
        "BENCH_TEST_LOADED": str(loaded),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.Popen(
        [sys.executable, str(BENCH)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    try:
        deadline = time.monotonic() + 20
        while not loaded.exists():
            assert proc.poll() is None, proc.communicate()
            assert time.monotonic() < deadline, "the benchmark never reached its run"
            time.sleep(0.05)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 128 + signal.SIGTERM
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
