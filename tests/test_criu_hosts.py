"""A host claims only the checkpoint class it has proved, and no setting can claim more.

Installed tools (CRIU, Docker's checkpoint support, a recent driver and
cuda-checkpoint) make a launch protectable, but only a GPU job saved and
restored on the machine under the driver it runs now earns ``gpu-criu``.
``XCELSIOR_CHECKPOINT_CLASS`` can lower what the probe found, never raise it,
and a host that can no longer claim a class stops showing one.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

import criu_hosts
from criu_hosts import (
    CHECKPOINT_CLASS_DOCKER_CRIU,
    CHECKPOINT_CLASS_GPU_CRIU,
    CHECKPOINT_CLASS_NONE,
    MIN_NVIDIA_DRIVER_MAJOR,
    REFERENCE_CHECKPOINT_DRIVER,
    REFERENCE_CHECKPOINT_GPU,
    _parse_nvidia_driver_version,
    cuda_driver_requirements,
    merge_checkpoint_capabilities,
    probe_checkpoint_stack,
    record_gpu_checkpoint_proof,
)

DRIVER = "580.65.06"


def _machine(*, criu: bool = True, experimental: bool = True, driver: str = DRIVER):
    def fake_run(cmd, **kwargs):
        if cmd[0] == "criu":
            return (0, "Version: 4.2", "") if criu else (127, "", "not found")
        if cmd[:2] == ["docker", "info"]:
            return 0, "true" if experimental else "false", ""
        if cmd[0] == "nvidia-smi":
            return (0, driver, "") if driver else (127, "", "not found")
        return 0, "", ""

    return fake_run


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """A machine with every tool installed and nothing proved yet."""
    monkeypatch.delenv("XCELSIOR_CHECKPOINT_CLASS", raising=False)
    monkeypatch.setattr(criu_hosts, "cuda_checkpoint_available", lambda *a: True)
    with patch("criu_hosts._run", side_effect=_machine()):
        yield tmp_path


def test_installed_tools_make_a_launch_protectable_but_never_claim_gpu_criu(machine):
    probe = probe_checkpoint_stack(root=machine)
    assert probe["checkpoint_class"] == CHECKPOINT_CLASS_DOCKER_CRIU
    assert probe["gpu_checkpoint_ready"] is True
    assert probe["gpu_checkpoint_proven"] is False


def test_a_gpu_job_restored_here_under_this_driver_earns_gpu_criu(machine):
    record_gpu_checkpoint_proof(DRIVER, root=machine)
    probe = probe_checkpoint_stack(root=machine)
    assert probe["checkpoint_class"] == CHECKPOINT_CLASS_GPU_CRIU
    assert probe["gpu_checkpoint_proven"] is True


def test_a_proof_from_another_driver_proves_nothing(machine):
    record_gpu_checkpoint_proof("570.10.01", root=machine)
    assert probe_checkpoint_stack(root=machine)["checkpoint_class"] == CHECKPOINT_CLASS_DOCKER_CRIU


def test_the_setting_cannot_claim_a_class_the_probe_did_not_prove(machine, monkeypatch):
    monkeypatch.setenv("XCELSIOR_CHECKPOINT_CLASS", CHECKPOINT_CLASS_GPU_CRIU)
    probe = probe_checkpoint_stack(root=machine)
    assert probe["checkpoint_class"] == CHECKPOINT_CLASS_DOCKER_CRIU
    with patch("criu_hosts._run", side_effect=_machine(criu=False)):
        probe = probe_checkpoint_stack(root=machine)
    assert probe["checkpoint_class"] == CHECKPOINT_CLASS_NONE
    assert probe["gpu_checkpoint_ready"] is False


@pytest.mark.parametrize(
    "setting,expected",
    [("docker-criu", CHECKPOINT_CLASS_DOCKER_CRIU), ("none", CHECKPOINT_CLASS_NONE)],
)
def test_the_setting_can_lower_the_class_and_then_protects_nothing(
    machine, monkeypatch, setting, expected
):
    record_gpu_checkpoint_proof(DRIVER, root=machine)
    monkeypatch.setenv("XCELSIOR_CHECKPOINT_CLASS", setting)
    probe = probe_checkpoint_stack(root=machine)
    assert probe["checkpoint_class"] == expected
    assert probe["gpu_checkpoint_ready"] is False
    assert probe["gpu_checkpoint_proven"] is False


def test_an_unknown_setting_is_ignored(machine, monkeypatch):
    monkeypatch.setenv("XCELSIOR_CHECKPOINT_CLASS", "everything")
    assert probe_checkpoint_stack(root=machine)["checkpoint_class"] == CHECKPOINT_CLASS_DOCKER_CRIU


@pytest.mark.parametrize(
    "tools",
    [
        {"criu": False},
        {"experimental": False},
        {"driver": "550.54.14"},
        {"driver": ""},
    ],
)
def test_a_missing_tool_or_an_old_driver_is_not_ready_for_gpu_jobs(machine, tools):
    record_gpu_checkpoint_proof(tools.get("driver", DRIVER) or DRIVER, root=machine)
    with patch("criu_hosts._run", side_effect=_machine(**tools)):
        probe = probe_checkpoint_stack(root=machine)
    assert probe["gpu_checkpoint_ready"] is False
    assert probe["checkpoint_class"] != CHECKPOINT_CLASS_GPU_CRIU


def test_without_cuda_checkpoint_the_machine_is_not_ready_for_gpu_jobs(machine, monkeypatch):
    monkeypatch.setattr(criu_hosts, "cuda_checkpoint_available", lambda *a: False)
    probe = probe_checkpoint_stack(root=machine)
    assert probe["gpu_checkpoint_ready"] is False
    assert probe["checkpoint_class"] == CHECKPOINT_CLASS_DOCKER_CRIU


def test_the_heartbeat_always_carries_the_class_so_a_lost_one_is_cleared():
    host = merge_checkpoint_capabilities(
        {"host_id": "h1"}, {"checkpoint_class": "", "gpu_checkpoint_ready": False}
    )
    assert host["checkpoint_class"] == ""
    assert host["capabilities"]["checkpoint"]["class"] == ""


def test_a_stored_class_is_replaced_by_the_one_the_agent_reports_even_when_empty():
    from host_metadata import merge_host_update

    stored = {"host_id": "h1", "checkpoint_class": "gpu-criu"}
    assert (
        merge_host_update(stored, {"host_id": "h1", "checkpoint_class": ""})["checkpoint_class"]
        == ""
    )
    assert merge_host_update(stored, {"host_id": "h1"})["checkpoint_class"] == "gpu-criu"


def test_cuda_driver_requirements_pinned_for_criugpu():
    reqs = cuda_driver_requirements()
    assert reqs["min_nvidia_driver_major"] == MIN_NVIDIA_DRIVER_MAJOR
    assert reqs["reference_gpu"] == REFERENCE_CHECKPOINT_GPU
    assert reqs["docker_experimental_required"] is True
    assert "gpu-criu" in reqs["checkpoint_classes"]


def test_rtx_2060_driver_580_meets_the_driver_floor():
    """Row 31: the reference RTX 2060 host's driver 580 is above the floor."""
    driver_ver = _parse_nvidia_driver_version(f"{REFERENCE_CHECKPOINT_DRIVER}.65.02")
    assert driver_ver is not None
    assert driver_ver >= MIN_NVIDIA_DRIVER_MAJOR


def test_probe_empty_without_criu(machine):
    with patch("criu_hosts._run", side_effect=_machine(criu=False)):
        probe = probe_checkpoint_stack(root=machine)
    assert probe["checkpoint_class"] == CHECKPOINT_CLASS_NONE
