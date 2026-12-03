"""Agent 2.4.7 on a host that shares its GPU through the broker (XCELSIOR_GPU_SHARING).

The host's leased and declared work is a host workload, reported as such, not
outside use; anything else on the card still is. Xcelsior's jobs lease the GPU
by the class their spec implies, and a managed engine is told its budget.
See api/docs/shared-gpu-scheduler.md.
"""

from __future__ import annotations

import subprocess

import pytest

import nvml_telemetry
import worker_agent
from gpu_broker import GRANTED, HostBroker, parse_host_config

_JOB_CID, _INFER_CID = "a" * 64, "e" * 64


@pytest.fixture
def broker(monkeypatch):
    config = parse_host_config(
        {
            "declared": [
                {
                    "holder": "inference-service",
                    "vram_mb": 2300,
                    "match": {"container_name": "inference-service"},
                },
                {"holder": "mps", "vram_mb": 64, "match": {"comm": "nvidia-cuda-mps"}},
            ]
        }
    )
    host = HostBroker(gpu_uuid="GPU-a", total_vram_mb=12288, config=config, serve=False)
    monkeypatch.setattr(worker_agent, "_gpu_broker", host)
    return host


@pytest.fixture
def gpu(monkeypatch):
    """nvidia-smi, docker ps and /proc, from a table."""
    state = {
        "apps": "",
        "docker": (
            f"{_JOB_CID}\txcl-job-1-att00001\t\tatt-1\t\tjob-1\t\n"
            f"{_INFER_CID}\tinference-service\t\t\t\t\t\n"
        ),
    }
    procs: dict[int, dict] = {}
    monkeypatch.setattr(worker_agent, "_v2_attempts", {"job-1": {"attempt_id": "att-1"}})
    monkeypatch.setattr(worker_agent, "_v2_starts_in_progress", set())
    monkeypatch.setattr(worker_agent, "_active_containers", {})

    def run(cmd, **_kwargs):
        if cmd[0] == "nvidia-smi":
            return subprocess.CompletedProcess(cmd, 0, state["apps"], "")
        if cmd[:2] == ["docker", "ps"]:
            return subprocess.CompletedProcess(cmd, 0, state["docker"], "")
        raise AssertionError(f"unexpected command {cmd}")

    def proc_text(pid, name):
        entry = procs.get(pid)
        if entry is None:
            raise FileNotFoundError(pid)
        if name == "cgroup":
            return entry.get("cgroup", "0::/user.slice/user-1000.slice/session-2.scope\n")
        if name == "comm":
            return entry.get("comm", "python3") + "\n"
        if name == "cmdline":
            return entry.get("argv0", "/usr/bin/python3") + "\0-m\0x\0"
        return f"{pid} ({entry.get('comm', 'python3')}) S {entry.get('ppid', 1)} {pid} {pid} 0\n"

    monkeypatch.setattr(worker_agent.subprocess, "run", run)
    monkeypatch.setattr(worker_agent, "_proc_text", proc_text)
    return state, procs


def _in(cid):
    return f"0::/system.slice/docker-{cid}.scope\n"


def test_declared_and_leased_host_work_is_not_outside_use_but_the_rest_is(broker, gpu):
    state, procs = gpu
    render = broker.broker.request("render", "batch", 3000)
    render.pids.add(40)
    broker.tick()
    state["apps"] = (
        "GPU-a, 11, 6000\n"  # Xcelsior's own job container
        "GPU-a, 12, 2100\n"  # the declared inference service
        "GPU-a, 13, 30\n"  # the MPS daemon
        "GPU-a, 14, 2900\n"  # a render's worker process, child of the leasing process
        "GPU-a, 15, 400\n"  # something nobody declared
    )
    procs.update(
        {
            11: {"cgroup": _in(_JOB_CID)},
            12: {"cgroup": _in(_INFER_CID)},
            13: {"comm": "nvidia-cuda-mps"},
            14: {"ppid": 40},
            15: {"comm": "ffmpeg"},
        }
    )
    assert worker_agent.gpu_outside_use() == {"GPU-a": {"processes": 1, "vram_mb": 400}}


def test_each_observation_carries_the_shared_gpus_host_workloads(broker, monkeypatch):
    monkeypatch.setattr(worker_agent, "is_nvml_available", lambda: True)
    monkeypatch.setattr(
        nvml_telemetry,
        "collect_gpu_inventory",
        lambda: [
            {"gpu_uuid": "GPU-a", "device_index": 0, "model": "RTX 3060", "total_vram_mb": 12288}
        ],
    )
    monkeypatch.setattr(worker_agent, "gpu_outside_use", lambda: {})
    monkeypatch.setattr(worker_agent, "_v2_attempts", {})
    inventory, _ = worker_agent._observation_inventory()
    # The two declared services are the host's only leases: reservations.
    assert inventory[0]["host_workloads"] == {
        "leases": 2,
        "vram_mb": 2364,
        "reserved_mb": 2364,
        "unyielding_mb": 0,
        "owner_busy": False,
        "draining": False,
    }


@pytest.mark.parametrize(
    "spec, share",
    [
        (
            {"job_type": "serverless_worker", "gpu_share": {"engine": "vllm", "vram_mb": 8192}},
            {"class": "interactive", "exclusive": False, "vram_mb": 8192},
        ),
        ({"job_type": "serverless_worker"}, {"class": "interactive", "exclusive": True}),
        (
            {"job_type": "serverless_worker", "gpu_share": {"engine": "custom", "vram_mb": 8192}},
            {"class": "interactive", "exclusive": True},
        ),
        ({"spot": True}, {"class": "spot", "exclusive": True}),
        ({"pricing_mode": "spot"}, {"class": "spot", "exclusive": True}),
        ({"interactive": True}, {"class": "committed", "exclusive": True}),
        ({}, {"class": "committed", "exclusive": True}),
    ],
)
def test_a_job_leases_the_shared_gpu_by_what_its_spec_says_it_is(spec, share):
    assert worker_agent._gpu_share_for(spec) == share


def test_a_managed_engine_is_told_the_share_of_the_card_its_lease_allows():
    flags = ["--model", "m", "--port", "8080"]
    job = {"_gpu_memory_utilization": 0.667}
    assert worker_agent._with_gpu_memory_budget(flags, job, serverless=True) == [
        *flags,
        "--gpu-memory-utilization",
        "0.667",
    ]
    own = [*flags, "--gpu-memory-utilization=0.5"]
    assert worker_agent._with_gpu_memory_budget(own, job, serverless=True) == own
    assert worker_agent._with_gpu_memory_budget(flags, {}, serverless=True) == flags
    assert worker_agent._with_gpu_memory_budget(flags, job, serverless=False) == flags
    assert worker_agent._with_gpu_memory_budget(["-c", "x"], job, serverless=False) == ["-c", "x"]


def test_xcelsior_leases_follow_the_jobs_the_agent_holds(broker, monkeypatch):
    monkeypatch.setattr(
        worker_agent,
        "_v2_attempts",
        {
            "job-1": {
                "container_started": True,
                "gpu_share": {"class": "interactive", "exclusive": False, "vram_mb": 6000},
            },
            "job-2": {"container_started": False},
        },
    )
    worker_agent._gpu_share_sync()
    leases = {lease["holder"]: lease for lease in broker.status()["leases"]}
    assert leases["xcelsior:job-1"]["state"] == GRANTED
    assert leases["xcelsior:job-1"]["vram_mb"] == 6000
    assert "xcelsior:job-2" not in leases
    monkeypatch.setattr(worker_agent, "_v2_attempts", {})
    worker_agent._gpu_share_sync()
    assert not [lease for lease in broker.status()["leases"] if lease["side"] == "xcelsior"]


def test_without_gpu_sharing_the_agent_starts_no_broker(monkeypatch):
    monkeypatch.setattr(worker_agent, "GPU_SHARING", False)
    monkeypatch.setattr(worker_agent, "_gpu_broker", None)
    worker_agent._start_gpu_broker()
    assert worker_agent._gpu_broker is None


def test_the_agent_ships_the_broker_with_itself():
    assert "gpu_broker.py" in worker_agent._SIBLING_MODULES
