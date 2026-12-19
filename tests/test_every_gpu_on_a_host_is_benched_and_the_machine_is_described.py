"""Every GPU on a host is benched, all at once, and the machine is described.

Agent 2.5.2. Before it the verification ran xcelsior-bench once, on CUDA's first
device, so the other cards of a multi-GPU host never had a run and their
profile read "not benched"; and nothing reported the machine's CPU, memory or
disk, so the bench's system line had only the PCIe link and the network.

Now the worker starts one benchmark process per card, all together, each given
only its card (the benchmark samples NVML by the same UUID), so an 8-GPU box
takes one card's run rather than eight. Each process holds a host-wide lock
for its PCIe copies only: cards often share lanes behind a switch, and copies
measured together understate each card. Each card's run records how many cards
were loaded with it. A card the host is using is skipped; a card that fails
under the full load fails with the reason and is not re-run on its own. The
worker also reads the CPU, memory and Docker disk. The server keeps one row per
card, keyed by the UUID its own run measured, and never credits a card with a
neighbour's run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

import worker_agent
import xcelsior_bench
from tests._db_helpers import postgres_is_reachable

UUIDS = [f"GPU-{n}1111111-2222-3333-4444-555555555555" for n in range(4)]
UUID_A, UUID_B = UUIDS[0], UUIDS[1]
WORKERS = Path(xcelsior_bench.__file__).resolve().parent


def _run_report(gpu_uuid: str, fp16: float, *, sustained_seconds: float = 300.0) -> dict:
    """An xcelsior-bench report as the card ``gpu_uuid`` would print it."""
    return {
        "schema": xcelsior_bench.SCHEMA,
        "bench_version": xcelsior_bench.BENCH_VERSION,
        "gpu_model": "NVIDIA GeForce RTX 3090",
        "gpu_uuid": gpu_uuid,
        "total_vram_gb": 23.57,
        "fp16_tflops": fp16,
        "memory_bandwidth_gbps": 850.0,
        "allocatable_vram_gb": 23.1,
        "pcie_bandwidth_gbps": 12.0,
        "sustained": xcelsior_bench.summarize_sustained(
            [{"sm_clock_mhz": 1900, "temp_c": 70.0, "power_w": 300.0, "throttle_bits": 4}]
            * int(sustained_seconds),
            sustained_seconds,
        ),
        "errors": {},
    }


def _identities(n: int) -> list[dict]:
    return [{"index": i, "gpu_uuid": UUIDS[i]} for i in range(n)]


@pytest.fixture
def agent(monkeypatch, tmp_path):
    """The benchmark subprocess, answering as whichever card it was given."""
    monkeypatch.setattr(worker_agent, "_bench_source", lambda: "print()")
    monkeypatch.setattr(worker_agent, "gpu_outside_use", lambda: {})
    monkeypatch.setattr(worker_agent, "_WORKER_STATE_DIR", str(tmp_path))
    state = SimpleNamespace(calls=[], answer=None, barrier=None)

    def run(cmd, **kwargs):
        env = kwargs.get("env") or {}
        if cmd[:3] == ["docker", "ps", "--all"]:
            # No benchmark container is left from an earlier agent run
            # (tests/test_no_benchmark_outlives_the_agent_run_that_started_it.py).
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[0] != worker_agent.sys.executable:
            raise AssertionError(f"unexpected command {cmd}")
        visible = env.get("CUDA_VISIBLE_DEVICES")
        call = {"visible": visible, "lock": env.get("XCELSIOR_BENCH_PCIE_LOCK")}
        call["start"] = time.monotonic()
        if state.barrier is not None:
            # Every card's process must be running before any may finish.
            state.barrier.wait(timeout=5)
        time.sleep(0.05)
        call["end"] = time.monotonic()
        state.calls.append(call)
        answer = (state.answer or (lambda v: _run_report(v, 70.0)))(visible)
        if isinstance(answer, SimpleNamespace):
            return answer
        return SimpleNamespace(returncode=0, stdout=json.dumps(answer), stderr="")

    monkeypatch.setattr(worker_agent.subprocess, "run", run)
    return state


# ── The worker starts every card at once ───────────────────────────────


def test_a_four_gpu_host_runs_four_benchmarks_at_the_same_time(agent):
    agent.barrier = threading.Barrier(4)
    benches, waiting, failed = worker_agent.bench_each_gpu(_identities(4))
    # Four processes, each given only its own card, all running together: the
    # barrier above is passed only when all four have started.
    assert sorted(c["visible"] for c in agent.calls) == sorted(UUIDS)
    assert max(c["start"] for c in agent.calls) < min(c["end"] for c in agent.calls)
    assert [b["bench"]["gpu_uuid"] for b in benches] == UUIDS
    assert waiting == [] and failed == []
    # Every process shares one host-wide PCIe lock file.
    locks = {c["lock"] for c in agent.calls}
    assert len(locks) == 1 and os.path.isfile(locks.pop())


def test_each_card_records_how_many_cards_were_loaded_with_it(agent):
    benches, _, _ = worker_agent.bench_each_gpu(_identities(3))
    assert [b["bench"]["concurrent_gpus"] for b in benches] == [3, 3, 3]


def test_a_card_its_host_is_using_is_skipped_while_the_others_run(agent, monkeypatch):
    monkeypatch.setattr(
        worker_agent, "gpu_outside_use", lambda: {UUIDS[2]: {"processes": 1, "vram_mb": 900}}
    )
    agent.barrier = threading.Barrier(3)
    benches, waiting, failed = worker_agent.bench_each_gpu(_identities(4))
    assert sorted(c["visible"] for c in agent.calls) == sorted([UUIDS[0], UUIDS[1], UUIDS[3]])
    assert [b["bench"]["gpu_uuid"] for b in benches] == [UUIDS[0], UUIDS[1], UUIDS[3]]
    assert waiting == [UUIDS[2]] and failed == []
    assert {b["bench"]["concurrent_gpus"] for b in benches} == {3}


def test_one_card_failing_fails_only_that_card_with_the_reason(agent):
    def answer(visible):
        if visible == UUIDS[1]:
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="RuntimeError: CUDA error: unspecified launch failure\n",
            )
        if visible == UUIDS[2]:
            report = _run_report(visible, 70.0)
            report["errors"] = {"sustained": "CUDA error: GPU is lost"}
            report["sustained"] = None
            return report
        return _run_report(visible, 70.0)

    agent.answer = answer
    benches, waiting, failed = worker_agent.bench_each_gpu(_identities(4))
    assert [b["bench"]["gpu_uuid"] for b in benches] == [UUIDS[0], UUIDS[3]]
    assert waiting == []
    assert failed == [
        {
            "gpu_uuid": UUIDS[1],
            "reason": "the benchmark exited with code 1: "
            "RuntimeError: CUDA error: unspecified launch failure",
        },
        {"gpu_uuid": UUIDS[2], "reason": "the sustained phase stopped: CUDA error: GPU is lost"},
    ]
    # Never retried, never re-run on its own.
    assert sorted(c["visible"] for c in agent.calls) == sorted(UUIDS)


def test_without_identities_the_one_run_is_on_cudas_first_device(agent):
    benches, waiting, failed = worker_agent.bench_each_gpu(None)
    assert len(benches) == 1 and waiting == [] and failed == []
    (call,) = agent.calls
    # The agent's own environment, untouched: no card singled out, no lock.
    assert call["visible"] == worker_agent.os.environ.get("CUDA_VISIBLE_DEVICES")
    assert call["lock"] is None


@pytest.mark.parametrize("cdi", [True, False], ids=["cdi", "gpus-flag"])
def test_the_benchmark_image_gets_only_its_card_and_the_shared_lock(monkeypatch, cdi):
    seen: list[list[str]] = []
    removed: list[str] = []

    def run(cmd, **kwargs):
        if cmd[0] == worker_agent.sys.executable:
            return SimpleNamespace(
                returncode=2, stdout=json.dumps({"error": "no_torch"}), stderr=""
            )
        if cmd[:3] == ["docker", "image", "inspect"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[:2] == ["docker", "run"]:
            seen.append(cmd)
            return SimpleNamespace(
                returncode=0, stdout=json.dumps(_run_report(UUID_B, 69.5)), stderr=""
            )
        if cmd[:3] == ["docker", "rm", "--force"]:
            # --rm removed it when the run ended.
            removed.append(cmd[3])
            return SimpleNamespace(
                returncode=0,
                stdout="",
                stderr=f"Error response from daemon: No such container: {cmd[3]}",
            )
        raise AssertionError(f"unexpected command {cmd}")

    monkeypatch.setattr(worker_agent.subprocess, "run", run)
    monkeypatch.setattr(worker_agent, "_bench_source", lambda: "print()")
    monkeypatch.setattr(worker_agent, "_cdi_offers_gpus", lambda uuids: cdi and uuids == [UUID_B])
    data, why = worker_agent._bench_card(UUID_B, "/var/lib/xcelsior/bench-pcie.lock")
    assert why == "" and data is not None and data["fp16_tflops"] == 69.5
    (cmd,) = seen
    if cdi:
        assert cmd[cmd.index("--device") + 1] == f"nvidia.com/gpu={UUID_B}"
        assert "--gpus" not in cmd
    else:
        assert cmd[cmd.index("--gpus") + 1] == f"device={UUID_B}"
    inside = "/run/xcelsior-bench-pcie.lock"
    assert cmd[cmd.index("-v") + 1] == f"/var/lib/xcelsior/bench-pcie.lock:{inside}:ro"
    assert f"XCELSIOR_BENCH_PCIE_LOCK={inside}" in cmd
    assert f"CUDA_VISIBLE_DEVICES={UUID_B}" in cmd
    # Labelled as a benchmark of this agent run, and removed by name after it.
    labels = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--label"]
    assert labels == [
        "ai.xcelsior.benchmark=true",
        f"ai.xcelsior.benchmark.run={worker_agent.AGENT_RUN_ID}",
    ]
    assert removed == [cmd[cmd.index("--name") + 1]]


def test_the_report_carries_every_cards_run_the_failures_and_the_machine(monkeypatch):
    sent: dict = {}
    system = {
        "cpu_model": "AMD Ryzen 9 5950X 16-Core Processor",
        "cpu_cores": 16,
        "cpu_threads": 32,
        "ram_gb": 125.7,
        "disk": {"path": "/var/lib/docker", "total_gb": 1862.6, "free_gb": 900.0},
    }
    first = worker_agent._verification_fields({**_run_report(UUID_A, 71.0), "concurrent_gpus": 3})
    second = worker_agent._verification_fields({**_run_report(UUID_B, 69.5), "concurrent_gpus": 3})
    failure = {"gpu_uuid": UUIDS[2], "reason": "the benchmark exited with code 1"}
    monkeypatch.setattr(
        worker_agent, "bench_each_gpu", lambda identities: ([first, second], [], [failure])
    )
    monkeypatch.setattr(worker_agent, "collect_system_specs", lambda: system)
    monkeypatch.setattr(worker_agent, "report_benchmark", lambda *a, **k: None)
    monkeypatch.setattr(worker_agent, "run_network_benchmark", lambda: None)
    monkeypatch.setattr(worker_agent, "report_verification", lambda r: sent.update(r))
    monkeypatch.setattr(worker_agent, "collect_gpu_identities_for_verification", lambda: None)
    worker_agent.run_verification_cycle({"gpu_model": "RTX 3090", "total_vram_gb": 24.0}, {})
    # The flat fields are the first card's, as they always were; every card rides along.
    assert sent["tflops"] == 71.0 and sent["bench"]["gpu_uuid"] == UUID_A
    assert [b["gpu_uuid"] for b in sent["benches"]] == [UUID_A, UUID_B]
    assert sent["bench_failed"] == [failure]
    assert sent["concurrent_gpus"] == 3
    assert sent["system"] == system


def test_every_card_failing_is_still_reported_so_the_verification_can_fail(monkeypatch):
    sent: dict = {}
    failure = {"gpu_uuid": UUID_A, "reason": "the benchmark did not finish in 600s"}
    monkeypatch.setattr(worker_agent, "bench_each_gpu", lambda identities: ([], [], [failure]))
    monkeypatch.setattr(worker_agent, "collect_system_specs", lambda: {})
    monkeypatch.setattr(worker_agent, "run_network_benchmark", lambda: None)
    monkeypatch.setattr(
        worker_agent,
        "report_benchmark",
        lambda *a, **k: pytest.fail("no benchmark to report"),
    )
    monkeypatch.setattr(worker_agent, "report_verification", lambda r: sent.update(r))
    monkeypatch.setattr(worker_agent, "collect_gpu_identities_for_verification", lambda: None)
    worker_agent.run_verification_cycle({"gpu_model": "RTX 3090", "total_vram_gb": 24.0}, {})
    assert sent["bench_failed"] == [failure] and sent["benches"] == []


# ── The PCIe lock, in real processes ───────────────────────────────────

# A benchmark process with every measurement replaced by a timed stand-in, so
# the phases' order and the lock can be watched without a GPU. Each phase
# appends (name, start, end) in wall-clock seconds, which every process shares.
CHILD = textwrap.dedent("""
    import json, os, signal, sys, time, types
    sys.path.insert(0, sys.argv[1])
    import xcelsior_bench as b

    marks = []
    die_in_pcie = os.environ.get("DIE_IN_PCIE")

    def phase(name, seconds, result):
        def fn(*args, **kwargs):
            start = time.time()
            if name == "pcie" and die_in_pcie:
                open(die_in_pcie, "w").write(str(start))
                time.sleep(1.5)
                os.kill(os.getpid(), signal.SIGKILL)
            time.sleep(seconds)
            marks.append((name, start, time.time()))
            return result
        return fn

    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda d: types.SimpleNamespace(
            name="Stand-in GPU", total_memory=24 * 1024**3, major=8, minor=6),
        is_bf16_supported=lambda: False,
    )
    sys.modules["torch"] = types.SimpleNamespace(
        cuda=cuda, device=lambda name: name, version=types.SimpleNamespace(cuda="12.4"),
        __version__="0", float16="fp16", bfloat16="bf16")

    class Sampler:
        source = "none"
        def __init__(self, target): pass
        def identity(self): return {"gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", "")}
        def sample(self): return {}

    b._Sampler = Sampler
    b._allocatable_vram = phase("allocatable_vram", 0.1, {"allocatable_vram_gb": 23.0})
    b._matmul_tflops = phase("matmul", 0.4, 70.0)
    b._memory_bandwidth_gbps = phase("bandwidth", 0.1, 900.0)
    b._pcie = phase("pcie", 0.3, {"pcie_bandwidth_gbps": 12.0})
    b._sustained = phase("sustained", 0.6, ({"thermal_throttle_share": 0.0}, []))
    report = b.run(sustained_seconds=1)
    print(json.dumps({"report": report, "marks": marks}))
    """)


def _bench_process(lock: Path, gpu_uuid: str, **env: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-I", "-c", CHILD, str(WORKERS)],
        env={
            "PATH": os.environ.get("PATH", ""),
            "CUDA_VISIBLE_DEVICES": gpu_uuid,
            xcelsior_bench.PCIE_LOCK_ENV: str(lock),
            **env,
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _finish(proc: subprocess.Popen) -> dict:
    out, err = proc.communicate(timeout=30)
    assert proc.returncode == 0, err
    return json.loads(out.strip().splitlines()[-1])


def _spans(result: dict, name: str) -> list[tuple[float, float]]:
    return [(start, end) for phase, start, end in result["marks"] if phase == name]


def test_pcie_copies_never_overlap_while_the_other_phases_do(tmp_path):
    lock = tmp_path / "bench-pcie.lock"
    procs = [_bench_process(lock, gpu_uuid) for gpu_uuid in UUIDS[:3]]
    results = [_finish(p) for p in procs]

    pcie = sorted(span for r in results for span in _spans(r, "pcie"))
    assert len(pcie) == 3
    for (_, end), (start, _) in zip(pcie, pcie[1:]):
        assert end <= start, f"two cards copied over PCIe at once: {pcie}"

    # The card-local phases run together.
    matmul = [span for r in results for span in _spans(r, "matmul")]
    assert max(s for s, _ in matmul) < min(e for _, e in matmul)
    # And one card's sustained load runs while another card holds the lock.
    sustained = [span for r in results for span in _spans(r, "sustained")]
    assert any(s < pe and ps < e for s, e in sustained for ps, pe in pcie)
    # Each phase in order: VRAM, matmul and bandwidth, PCIe, then sustained.
    for r in results:
        assert [m[0] for m in r["marks"]] == [
            "allocatable_vram",
            "matmul",
            "bandwidth",
            "pcie",
            "sustained",
        ]
        assert r["report"]["pcie_bandwidth_gbps"] == 12.0
        assert r["report"]["pcie_lock_wait_s"] is not None
        assert "pcie_lock" not in r["report"]["errors"]


def test_the_lock_is_released_when_a_card_dies_mid_transfer(tmp_path):
    lock = tmp_path / "bench-pcie.lock"
    marker = tmp_path / "holding"
    dying = _bench_process(lock, UUID_A, DIE_IN_PCIE=str(marker))
    deadline = time.time() + 15
    while not marker.exists() and time.time() < deadline:
        time.sleep(0.02)
    assert marker.exists(), "the first card never reached its PCIe copies"
    survivor = _bench_process(lock, UUID_B)
    dying.communicate(timeout=15)
    assert dying.returncode != 0  # killed holding the lock
    result = _finish(survivor)
    (pcie,) = _spans(result, "pcie")
    # The next card waited for the dead one (killed 1.5 s into its copies),
    # then copied.
    assert pcie[0] >= float(marker.read_text()) + 1.4
    assert result["report"]["pcie_lock_wait_s"] > 0.2
    assert result["report"]["pcie_bandwidth_gbps"] == 12.0


def test_a_renters_run_takes_no_lock():
    with xcelsior_bench.pcie_lock(None) as held:
        assert held == {}


# ── The machine ────────────────────────────────────────────────────────

CPUINFO = """processor\t: 0
vendor_id\t: AuthenticAMD
model name\t: AMD Ryzen(TM) 9 5950X 16-Core Processor
physical id\t: 0
core id\t\t: 0

processor\t: 1
model name\t: AMD Ryzen(TM) 9 5950X 16-Core Processor
physical id\t: 0
core id\t\t: 1

processor\t: 2
model name\t: AMD Ryzen(TM) 9 5950X 16-Core Processor
physical id\t: 0
core id\t\t: 0

processor\t: 3
model name\t: AMD Ryzen(TM) 9 5950X 16-Core Processor
physical id\t: 0
core id\t\t: 1
"""

MEMINFO = """MemTotal:       65756284 kB
MemFree:         1234567 kB
MemAvailable:   40000000 kB
"""


def test_the_cpu_and_memory_parse_from_the_hosts_own_proc_files():
    assert worker_agent.parse_cpuinfo(CPUINFO) == {
        "cpu_model": "AMD Ryzen 9 5950X 16-Core Processor",
        "cpu_cores": 2,
    }
    assert worker_agent.parse_meminfo_gb(MEMINFO) == 62.7
    # A file that does not say leaves the figure unknown, never guessed.
    assert worker_agent.parse_cpuinfo("processor\t: 0\nHardware\t: BCM2835\n") == {
        "cpu_model": None,
        "cpu_cores": None,
    }
    assert worker_agent.parse_meminfo_gb("") is None


def test_the_disk_is_the_one_docker_keeps_images_on_else_the_root(monkeypatch, tmp_path):
    asked: list[str] = []

    def usage(path):
        asked.append(path)
        return SimpleNamespace(total=2 * 1024**4, used=0, free=1024**4)

    monkeypatch.setattr(worker_agent.shutil, "disk_usage", usage)
    monkeypatch.setattr(worker_agent, "_docker_storage_info", lambda: {"root": str(tmp_path)})
    specs = worker_agent.collect_system_specs()
    assert asked == [str(tmp_path)]
    assert specs["disk"] == {"path": str(tmp_path), "total_gb": 2048.0, "free_gb": 1024.0}
    assert specs["cpu_threads"] == (worker_agent.os.cpu_count() or None)

    asked.clear()
    monkeypatch.setattr(
        worker_agent, "_docker_storage_info", lambda: {"root": str(tmp_path / "gone")}
    )
    assert worker_agent.collect_system_specs()["disk"]["path"] == "/"
    assert asked == ["/"]


# ── The benchmark samples the card CUDA was given ──────────────────────


def test_the_benchmark_reads_the_card_named_in_cuda_visible_devices():
    assert xcelsior_bench.visible_gpu_uuid(UUID_A) == UUID_A
    assert xcelsior_bench.visible_gpu_uuid(f" {UUID_A} ") == UUID_A
    assert xcelsior_bench.visible_gpu_uuid("0") is None
    assert xcelsior_bench.visible_gpu_uuid(f"{UUID_A},{UUID_B}") is None
    assert xcelsior_bench.visible_gpu_uuid(None) is None


def test_the_sampler_asks_nvidia_smi_for_that_card_by_uuid(monkeypatch):
    asked: list[list[str]] = []

    def run(cmd, **kwargs):
        asked.append(cmd)
        return SimpleNamespace(returncode=0, stdout="1900\n", stderr="")

    monkeypatch.setitem(sys.modules, "pynvml", None)  # no NVML: the nvidia-smi path
    monkeypatch.setattr(xcelsior_bench.subprocess, "run", run)
    sampler = xcelsior_bench._Sampler(UUID_B)
    assert sampler.source == "nvidia-smi"
    assert all(f"--id={UUID_B}" in cmd for cmd in asked)


def test_the_sampler_opens_that_card_in_nvml_by_uuid(monkeypatch):
    opened: list[object] = []

    class FakeNvml:
        @staticmethod
        def nvmlInit():
            return None

        @staticmethod
        def nvmlDeviceGetHandleByUUID(value):
            if isinstance(value, str):
                raise TypeError("an older pynvml takes bytes")
            opened.append(value)
            return "handle"

        @staticmethod
        def nvmlDeviceGetHandleByIndex(index):
            raise AssertionError("a card named by UUID is never opened by index")

    monkeypatch.setitem(sys.modules, "pynvml", FakeNvml)
    sampler = xcelsior_bench._Sampler(UUID_B)
    assert sampler.source == "nvml"
    assert opened == [UUID_B.encode()]


# ── The server judges every card ───────────────────────────────────────


def _flat(run: dict) -> dict:
    """A report as the agent sends it: the first card's flat fields and every run."""
    return dict(worker_agent._verification_fields(run))


def test_a_card_that_failed_under_load_fails_the_verification_with_the_reason():
    from verification import CHECK_FAIL, check_thermal_stability

    report = _flat(_run_report(UUID_A, 71.0))
    report["benches"] = [report["bench"]]
    report["bench_failed"] = [{"gpu_uuid": UUID_B, "reason": "the benchmark exited with code 1"}]
    report["concurrent_gpus"] = 2
    result = check_thermal_stability(report)
    assert result.status == CHECK_FAIL
    assert result.actual == (
        f"{UUID_B}: the benchmark exited with code 1 with 2 GPUs under load at once"
    )


def test_every_cards_sustained_run_is_judged_not_just_the_first():
    from verification import CHECK_FAIL, CHECK_PASS, CHECK_UNKNOWN, check_thermal_stability

    first = _run_report(UUID_A, 71.0)
    report = _flat(first)
    report["concurrent_gpus"] = 2

    report["benches"] = [first, _run_report(UUID_B, 69.5)]
    assert check_thermal_stability(report).status == CHECK_PASS

    hot = _run_report(UUID_B, 69.5)
    hot["sustained"] = xcelsior_bench.summarize_sustained(
        [{"sm_clock_mhz": 1200, "temp_c": 93.0, "power_w": 300.0, "throttle_bits": 0x40}] * 300,
        300.0,
    )
    report["benches"] = [first, hot]
    failed = check_thermal_stability(report)
    assert failed.status == CHECK_FAIL and UUID_B in failed.actual

    # The minimum sustained length holds for every card.
    short = _run_report(UUID_B, 69.5, sustained_seconds=30.0)
    report["benches"] = [first, short]
    assert check_thermal_stability(report).status == CHECK_UNKNOWN


def test_pcie_is_held_to_the_slowest_card():
    from verification import CHECK_FAIL, CHECK_UNKNOWN, check_pcie_bandwidth

    first = _run_report(UUID_A, 71.0)
    riser = {**_run_report(UUID_B, 69.5), "pcie_bandwidth_gbps": 0.9}
    report = _flat(first)
    report["benches"] = [first, riser]
    result = check_pcie_bandwidth(report)
    assert result.status == CHECK_FAIL
    assert result.actual == f"0.90 GB/s on {UUID_B}, the slowest of 2 GPUs"

    unmeasured = {**_run_report(UUID_B, 69.5)}
    del unmeasured["pcie_bandwidth_gbps"]
    report["benches"] = [first, unmeasured]
    assert check_pcie_bandwidth(report).status == CHECK_UNKNOWN


def test_specs_a_profile_would_show_are_checked_before_they_are_kept():
    from verification import system_specs

    assert system_specs(None) == {}
    assert system_specs(
        {
            "cpu_model": "<script>alert(1)</script>",
            "cpu_cores": 0,
            "cpu_threads": True,
            "ram_gb": -4,
            "disk": {"total_gb": 100.0, "free_gb": 500.0},
            "path": "/srv",
        }
    ) == {"disk": {"total_gb": 100.0, "free_gb": None}}
    assert system_specs({"cpu_model": "Intel Xeon Gold 6338 CPU @ 2.00GHz"}) == {
        "cpu_model": "Intel Xeon Gold 6338 CPU @ 2.00GHz"
    }


# ── The server keeps one row per card ──────────────────────────────────

needs_db = pytest.mark.skipif(not postgres_is_reachable(), reason="needs PostgreSQL")


@pytest.fixture
def world():
    from tests._pod_people import World

    import pod

    pod.clear_cache()
    w = World()
    yield w
    w.clean()
    pod.clear_cache()


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from api import app

    return TestClient(app)


def _gpu_uuids(host_id: str) -> list[str]:
    from tests._pod_people import pool

    with pool().connection() as conn:
        return [
            str(r[0])
            for r in conn.execute(
                "SELECT gpu_uuid FROM host_gpu_devices WHERE host_id=%s ORDER BY gpu_uuid",
                (host_id,),
            ).fetchall()
        ]


SYSTEM = {
    "cpu_model": "AMD Ryzen 9 5950X 16-Core Processor",
    "cpu_cores": 16,
    "cpu_threads": 32,
    "ram_gb": 125.7,
    "disk": {"path": "/var/lib/docker", "total_gb": 1862.6, "free_gb": 900.0},
}


def _report(first: str, second: str, *, extra=(), failed=()) -> dict:
    a = {**_run_report(first, 71.0), "finished_at": time.time(), "concurrent_gpus": 3}
    b = {**_run_report(second, 69.5), "finished_at": time.time(), "concurrent_gpus": 3}
    return {
        "gpu_uuid": first,
        "bench": a,
        "benches": [a, b, *extra],
        "bench_waiting": [],
        "bench_failed": list(failed),
        "concurrent_gpus": 3,
        "system": SYSTEM,
    }


@pytest.mark.needs_db
@needs_db
def test_each_card_is_kept_under_its_own_uuid_and_a_stranger_is_not(world):
    from tests._pod_people import pool
    from verification import VerificationStore

    owner = world.person()
    host_id, _gpus = world.host(owner, gpus=4)
    first, second, third, fourth = _gpu_uuids(host_id)
    stranger = "GPU-" + str(uuid.uuid4())
    report = _report(
        first,
        second,
        extra=[_run_report(stranger, 999.0)],
        failed=[{"gpu_uuid": third, "reason": "the benchmark exited with code 1"}],
    )
    assert VerificationStore().record_benchmark(host_id, "v-each-card", report) is True

    with pool().connection() as conn:
        rows = conn.execute(
            """SELECT gpu_uuid, tflops, verdict, details FROM benchmarks
                WHERE host_id=%s ORDER BY gpu_uuid""",
            (host_id,),
        ).fetchall()
    kept = {str(r[0]): r for r in rows}
    # The two cards that ran, each with its own figure; the failed card with
    # its reason and no figure; not the stranger, not the card with no run.
    assert set(kept) == {first, second, third}
    assert kept[first][1] == 71.0 and kept[second][1] == 69.5
    assert kept[first][3]["concurrent_gpus"] == 3
    assert kept[third][1] is None and kept[third][2] == "fail"
    assert kept[third][3]["error"] == "the benchmark exited with code 1"
    assert kept[third][3]["concurrent_gpus"] == 3
    for row in rows:
        assert row[3]["system"] == {
            "cpu_model": "AMD Ryzen 9 5950X 16-Core Processor",
            "cpu_cores": 16,
            "cpu_threads": 32,
            "ram_gb": 125.7,
            "disk": {"total_gb": 1862.6, "free_gb": 900.0},
        }
    assert fourth not in kept


@pytest.mark.needs_db
@needs_db
def test_a_bench_returns_the_machine_and_never_a_neighbours_run(world, client):
    from verification import VerificationStore

    owner = world.person()
    host_id, gpus = world.host(owner, gpus=3)
    world.rack(owner, {0: gpus[0], 1: gpus[1], 2: gpus[2]})
    first, second, _third = _gpu_uuids(host_id)
    VerificationStore().record_benchmark(host_id, "v-machine", _report(first, second))

    handle = owner["handle"]
    one = client.get(f"/api/profiles/{handle}/gpus/{gpus[0]}/bench").json()
    two = client.get(f"/api/profiles/{handle}/gpus/{gpus[1]}/bench").json()
    three = client.get(f"/api/profiles/{handle}/gpus/{gpus[2]}/bench").json()
    assert one["perf"]["fp16_tflops"]["value"] == 71.0
    assert two["perf"]["fp16_tflops"]["value"] == 69.5
    assert one["concurrent_gpus"] == 3 and two["concurrent_gpus"] == 3
    assert one["verdict"] == "pass"
    # The third card had no run of its own: its figures stay empty.
    assert three["ran_at"] is None and three["perf"]["fp16_tflops"]["value"] is None
    assert three["allocatable_vram_gb"] is None and three["peak_temp_c"] is None
    assert three["concurrent_gpus"] is None and three["verdict"] is None
    # The machine is the same for every card in it.
    for bench in (one, two, three):
        system = bench["system"]
        assert system["cpu"] == "AMD Ryzen 9 5950X 16-Core Processor"
        assert system["cpu_cores"] == 16 and system["cpu_threads"] == 32
        assert system["ram_gb"] == 125.7
        assert system["disk"] == "2 TB" and system["disk_free_gb"] == 900.0
