"""A host rents out only the GPUs it offers (agent 2.5.5).

A host with two GPUs may keep one for its own work: a render service, a game,
a model it serves itself. ``XCELSIOR_GPU_UUIDS`` names the GPUs it rents out.
Unset or empty rents out every GPU, as before the setting existed. A GPU left
off is not Xcelsior's: the agent does not report it in its inventory or its
verification identities, does not benchmark it, does not count its processes
as outside use, and refuses a start that names it. An entry that is not a GPU
UUID matches nothing; it is never read as "every GPU".

The same release closes two smaller doors:

- An empty value in the worker env file means "use the default". The template
  lists every setting with an empty value, and ``KEY=`` read as "" stopped the
  agent at import (``int("")``) or put a socket in the working directory.
- An instance whose renter has an SSH key accepts key sign-in only. The random
  root password was a second way in that a key holder never needs.
"""

from __future__ import annotations

import inspect
import subprocess
from types import SimpleNamespace

import pytest

import nvml_telemetry
import worker_agent

KEPT = "GPU-aaaaaaaa-1111-2222-3333-444444444444"  # GPU 0: the host keeps it
RENTED = "GPU-bbbbbbbb-1111-2222-3333-444444444444"  # GPU 1: rented out


class _TwoGpus:
    """pynvml for a machine with a 4090 at index 0 and a 3060 at index 1."""

    CARDS = [
        (KEPT, "NVIDIA GeForce RTX 4090", 24),
        (RENTED, "NVIDIA GeForce RTX 3060", 12),
    ]
    NVML_TEMPERATURE_GPU = 0
    NVML_PCIE_UTIL_TX_BYTES = 0
    NVML_PCIE_UTIL_RX_BYTES = 1
    NVML_VOLATILE_ECC = 0
    NVML_DOUBLE_BIT_ECC = 1

    def nvmlDeviceGetCount(self):
        return len(self.CARDS)

    def nvmlDeviceGetHandleByIndex(self, index):
        return index

    def nvmlDeviceGetUUID(self, handle):
        return self.CARDS[handle][0]

    def nvmlDeviceGetName(self, handle):
        return self.CARDS[handle][1]

    def nvmlDeviceGetSerial(self, handle):
        return f"SN-{handle}"

    def nvmlDeviceGetMemoryInfo(self, handle):
        total = self.CARDS[handle][2] * 1024**3
        return SimpleNamespace(total=total, used=0, free=total)

    def nvmlDeviceGetPciInfo(self, handle):
        return SimpleNamespace(
            busId=f"0000:0{handle + 1}:00.0".encode(), pciDeviceId=1, pciSubSystemId=1
        )

    def __getattr__(self, name):
        # Every other reading (utilisation, power, temperature...) is a zero.
        def reading(*_args):
            if name == "nvmlDeviceGetUtilizationRates":
                return SimpleNamespace(gpu=0, memory=0)
            if name == "nvmlDeviceGetCudaComputeCapability":
                return (8, 6)
            if name == "nvmlDeviceGetComputeRunningProcesses":
                return []
            return 0

        return reading


@pytest.fixture
def two_gpus(monkeypatch):
    monkeypatch.setattr(nvml_telemetry, "pynvml", _TwoGpus(), raising=False)
    monkeypatch.setattr(nvml_telemetry, "_nvml_initialized", True)
    monkeypatch.setattr(nvml_telemetry, "_nvml_available", True)
    monkeypatch.delenv("XCELSIOR_GPU_UUIDS", raising=False)
    return monkeypatch


# ── The setting ──────────────────────────────────────────────────────


@pytest.mark.parametrize("value", [None, "", "   ", ", ,"])
def test_unset_or_empty_offers_every_gpu(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("XCELSIOR_GPU_UUIDS", raising=False)
    else:
        monkeypatch.setenv("XCELSIOR_GPU_UUIDS", value)
    assert nvml_telemetry.offered_gpu_uuids() is None
    assert nvml_telemetry.is_offered(KEPT) and worker_agent.gpu_is_offered(KEPT)


def test_a_list_names_the_gpus_offered_comma_or_space_separated(monkeypatch):
    monkeypatch.setenv("XCELSIOR_GPU_UUIDS", f" {RENTED},{KEPT}  ")
    assert nvml_telemetry.offered_gpu_uuids() == {RENTED, KEPT}
    monkeypatch.setenv("XCELSIOR_GPU_UUIDS", RENTED)
    assert worker_agent.gpu_is_offered(RENTED)
    assert not worker_agent.gpu_is_offered(KEPT)
    assert not worker_agent.gpu_is_offered("")


@pytest.mark.parametrize("value", ["0", "1", "all", "GPU-", "gpu 1"])
def test_an_entry_that_is_not_a_uuid_offers_nothing_never_everything(monkeypatch, value):
    monkeypatch.setenv("XCELSIOR_GPU_UUIDS", value)
    assert nvml_telemetry.offered_gpu_uuids() == frozenset()
    assert not worker_agent.gpu_is_offered(KEPT)
    assert not worker_agent.gpu_is_offered(RENTED)


# ── What the agent reports ───────────────────────────────────────────


def test_the_inventory_lists_only_the_offered_gpu_at_its_physical_index(two_gpus):
    two_gpus.setenv("XCELSIOR_GPU_UUIDS", RENTED)
    inventory = nvml_telemetry.collect_gpu_inventory()
    assert [(g["gpu_uuid"], g["device_index"], g["total_vram_mb"]) for g in inventory] == [
        (RENTED, 1, 12 * 1024)
    ]


def test_without_the_setting_the_inventory_lists_every_gpu(two_gpus):
    assert [g["gpu_uuid"] for g in nvml_telemetry.collect_gpu_inventory()] == [KEPT, RENTED]


def test_the_verification_identities_are_the_offered_gpus_only(two_gpus):
    two_gpus.setenv("XCELSIOR_GPU_UUIDS", RENTED)
    identities = nvml_telemetry.collect_gpu_identities()
    assert [(i["index"], i["gpu_uuid"]) for i in identities] == [(1, RENTED)]


def test_the_identities_read_through_nvidia_smi_are_the_offered_gpus_only(monkeypatch):
    monkeypatch.setattr(nvml_telemetry, "_nvml_initialized", False)
    monkeypatch.setenv("XCELSIOR_GPU_UUIDS", RENTED)
    out = (
        f"0, {KEPT}, [N/A], 00000000:01:00.0, NVIDIA GeForce RTX 4090, 24564\n"
        f"1, {RENTED}, [N/A], 00000000:02:00.0, NVIDIA GeForce RTX 3060, 12288\n"
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout=out, stderr=""),
    )
    assert [i["gpu_uuid"] for i in nvml_telemetry.collect_gpu_identities()] == [RENTED]
    assert [i["gpu_uuid"] for i in worker_agent.collect_gpu_identities_for_verification()] == [
        RENTED
    ]


def test_telemetry_and_the_registration_reading_describe_the_offered_gpu(two_gpus):
    two_gpus.setenv("XCELSIOR_GPU_UUIDS", RENTED)
    assert [g["gpu_uuid"] for g in nvml_telemetry.collect_all_gpus()] == [RENTED]
    info = nvml_telemetry.get_gpu_info_nvml()
    assert info["gpu_model"] == "NVIDIA GeForce RTX 3060"
    assert info["total_vram_gb"] == 12.0
    assert nvml_telemetry.build_verification_report()["gpu_uuid"] == RENTED


def test_a_setting_that_names_no_gpu_on_the_machine_offers_none(two_gpus):
    two_gpus.setenv("XCELSIOR_GPU_UUIDS", "GPU-cccccccc-1111-2222-3333-444444444444")
    assert nvml_telemetry.collect_gpu_inventory() == []
    assert nvml_telemetry.get_gpu_info_nvml() is None
    assert nvml_telemetry.build_verification_report() is None


def test_the_nvidia_smi_registration_reading_is_the_offered_gpu(monkeypatch):
    monkeypatch.setattr(worker_agent, "is_nvml_available", lambda: False)
    monkeypatch.setattr(worker_agent, "_gpu_info_from_env", lambda: None)
    out = f"{KEPT}, NVIDIA GeForce RTX 4090, 24564, 20000\n{RENTED}, NVIDIA GeForce RTX 3060, 12288, 11000\n"
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout=out, stderr=""),
    )
    monkeypatch.setenv("XCELSIOR_GPU_UUIDS", RENTED)
    assert worker_agent.get_gpu_info()["gpu_model"] == "RTX 3060"
    monkeypatch.setenv("XCELSIOR_GPU_UUIDS", "GPU-cccccccc-1111-2222-3333-444444444444")
    with pytest.raises(RuntimeError, match="XCELSIOR_GPU_UUIDS names no GPU"):
        worker_agent.get_gpu_info()


# ── What the agent does with the kept GPU ────────────────────────────


def test_processes_on_the_kept_gpu_are_not_outside_use(monkeypatch):
    """The host's own work on the GPU it kept takes nothing off the GPU it rents out."""
    apps = f"{KEPT}, 4242, 18000\n{RENTED}, 4343, 500\n"
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout=apps, stderr=""),
    )
    monkeypatch.setattr(worker_agent, "_gpu_broker", None)
    monkeypatch.setattr(worker_agent, "_own_container_ids", lambda: set())
    monkeypatch.setattr(worker_agent, "_is_outside_gpu_process", lambda pid, own: True)
    monkeypatch.setenv("XCELSIOR_GPU_UUIDS", RENTED)
    assert worker_agent.gpu_outside_use() == {RENTED: {"processes": 1, "vram_mb": 500}}
    monkeypatch.delenv("XCELSIOR_GPU_UUIDS")
    assert set(worker_agent.gpu_outside_use()) == {KEPT, RENTED}


def test_the_benchmark_never_falls_back_to_cuda_s_first_device_when_gpus_are_kept(monkeypatch):
    """Without identities the old fallback benched device 0, which may be the kept GPU."""
    ran = []
    monkeypatch.setattr(worker_agent, "run_compute_benchmark", lambda: ran.append(1) or {"x": 1})
    # Not this machine's Docker: it may run a real agent's benchmark.
    monkeypatch.setattr(worker_agent, "remove_orphaned_benchmarks", lambda: 0)
    monkeypatch.setenv("XCELSIOR_GPU_UUIDS", RENTED)
    assert worker_agent.bench_each_gpu(None) == ([], [], [])
    assert worker_agent.bench_each_gpu([{"index": 0, "gpu_uuid": KEPT}]) == ([], [], [])
    assert ran == []
    monkeypatch.delenv("XCELSIOR_GPU_UUIDS")
    assert worker_agent.bench_each_gpu(None) == ([{"x": 1}], [], [])


def test_a_start_that_names_a_kept_gpu_is_refused():
    """The grant check refuses a GPU the host does not offer, before any container starts."""
    source = inspect.getsource(worker_agent)
    check = source.index("if not all(gpu_is_offered(u) for u in devices):")
    assert source.index('auth["gpu_device_uuids"] = list(devices)') > check
    refusal = source[check : check + 400]
    assert '_v2_abort_claimed_start(auth, "gpu_not_offered")' in refusal
    assert 'v2_nack_command(command_id, "gpu_not_offered", retryable=False)' in refusal


def test_an_agent_beside_an_older_telemetry_module_offers_nothing_when_gpus_are_kept():
    """A host upgrading from 2.5.3 keeps its old nvml_telemetry.py; a stale module fails closed."""
    source = inspect.getsource(worker_agent)
    fallback = source[source.index("from nvml_telemetry import offered_gpu_uuids") :][:600]
    assert "return frozenset()" in fallback
    assert "return None" in fallback


# ── Empty settings ───────────────────────────────────────────────────


def test_an_empty_setting_takes_its_default():
    environ = {
        "XCELSIOR_THERMAL_HISTORY_SIZE": "",
        "XCELSIOR_PRIVD_SOCKET": "  ",
        "XCELSIOR_HOST_ID": "host-1",
        "PATH": "",
    }
    assert sorted(worker_agent.drop_empty_settings(environ)) == [
        "XCELSIOR_PRIVD_SOCKET",
        "XCELSIOR_THERMAL_HISTORY_SIZE",
    ]
    assert environ == {"XCELSIOR_HOST_ID": "host-1", "PATH": ""}


def test_the_agent_drops_empty_settings_before_anything_reads_them():
    source = inspect.getsource(worker_agent)
    assert source.index("drop_empty_settings(os.environ)") < source.index(
        "import worker_privileged"
    )
    assert source.index("drop_empty_settings(os.environ)") < source.index("from nvml_telemetry")


# ── SSH ──────────────────────────────────────────────────────────────


def _inject(monkeypatch, keys: list[str]):
    commands: list[list[str]] = []
    posted: dict = {}

    def fake_run(cmd, *args, **kwargs):
        commands.append([str(c) for c in cmd])
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    def fake_api(method, url, **kwargs):
        if method == "get":
            return SimpleNamespace(status_code=200, json=lambda: {"keys": keys})
        posted.update(kwargs.get("json") or {})
        return SimpleNamespace(status_code=200, json=lambda: {})

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(worker_agent, "_api_request", fake_api)
    monkeypatch.setattr(worker_agent, "_api_headers", lambda: {})
    monkeypatch.setattr(worker_agent, "read_container_host_key_fingerprint", lambda c: "")
    monkeypatch.setattr(worker_agent, "_log_container_host_key_fingerprint", lambda c, j: None)
    worker_agent._inject_ssh_keys("job-1", "xcl-job-1", interactive=False)
    return commands, posted


def test_an_instance_with_an_ssh_key_accepts_key_sign_in_only(monkeypatch):
    commands, posted = _inject(monkeypatch, ["ssh-ed25519 AAAA renter@laptop"])
    config = next(" ".join(c) for c in commands if "sshd_config" in " ".join(c))
    assert "PasswordAuthentication no" in config
    assert "PasswordAuthentication yes" not in config
    assert not any("chpasswd" in c for c in commands)
    assert posted["ok"] is True and posted["key_count"] == 1
    assert posted["root_password"] == ""


def test_an_instance_without_a_key_still_gets_a_password(monkeypatch):
    commands, posted = _inject(monkeypatch, [])
    config = next(" ".join(c) for c in commands if "sshd_config" in " ".join(c))
    assert "PasswordAuthentication yes" in config
    assert any("chpasswd" in c for c in commands)
    assert posted["ok"] is True and len(posted["root_password"]) == 20
