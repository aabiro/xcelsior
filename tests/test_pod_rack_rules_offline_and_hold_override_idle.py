"""The pod rack's pure rules: what a GPU reads as, how the rack grows, when a pod levels up.

A worker that stopped reporting reads as off whatever else is true; a held
host holds back only what would be free (a running job continues, the
owner's pause and own use still show); the rack starts with four bays and
grows to eight; the pod levels at 2, 4 and 8 verified racked GPUs.
"""

from __future__ import annotations

import pytest

import pod
from profiles import POD_MIN_GPUS

FREE = dict(stale=False, busy=False, verifying=False, paused=False, host_using=False, held=False)


def test_a_free_verified_gpu_is_idle():
    assert pod.gpu_state(**FREE) == "idle"


@pytest.mark.parametrize("fact", ["busy", "verifying", "paused", "host_using", "held"])
def test_an_offline_worker_reads_as_off_whatever_else_is_true(fact):
    assert pod.gpu_state(**{**FREE, "stale": True, fact: True}) == "off"


def test_a_hold_overrides_idle():
    assert pod.gpu_state(**{**FREE, "held": True}) == "hold"


@pytest.mark.parametrize(
    "fact,state",
    [("busy", "busy"), ("paused", "paused"), ("host_using", "host"), ("verifying", "verify")],
)
def test_a_hold_does_not_hide_a_running_job_a_pause_or_the_hosts_own_use(fact, state):
    assert pod.gpu_state(**{**FREE, "held": True, fact: True}) == state


def test_a_running_job_shows_even_on_a_paused_gpu():
    assert pod.gpu_state(**{**FREE, "busy": True, "paused": True}) == "busy"


def test_every_state_is_a_contract_key():
    assert set(pod.STATES) == {"idle", "busy", "host", "paused", "hold", "verify", "off"}


@pytest.mark.parametrize(
    "filled,bays",
    [([], 4), ([0], 4), ([2], 4), ([3], 5), ([0, 4], 6), ([6], 8), ([7], 8)],
)
def test_the_rack_has_four_bays_and_one_spare_past_the_last_filled_up_to_eight(filled, bays):
    assert pod.bay_count(filled) == bays


@pytest.mark.parametrize("verified,level", [(0, 0), (1, 0), (2, 2), (3, 2), (4, 4), (7, 4), (8, 8)])
def test_a_pod_levels_at_two_four_and_eight_verified_gpus(verified, level):
    assert pod.pod_level(verified) == level


def test_the_first_pod_level_is_the_pod_tag():
    assert pod.POD_LEVELS[0] == POD_MIN_GPUS


def test_rack_changes_name_each_rack_move_and_unrack():
    before = {"a": 0, "b": 1, "c": 2}
    after = {"b": 0, "a": 1, "d": 3}
    assert pod.rack_changes(before, after) == [
        ("moved", "b", 0),
        ("moved", "a", 1),
        ("racked", "d", 3),
        ("unracked", "c", 2),
    ]
    assert pod.rack_changes(before, dict(before)) == []


def test_the_rack_names_a_model_without_its_vendor_prefix():
    assert pod.display_model("NVIDIA GeForce RTX 4090") == "RTX 4090"
    assert pod.bench_title("NVIDIA GeForce RTX 4090") == "GeForce RTX 4090"
    assert pod.bench_title("RTX A5000") == "RTX A5000"


def test_the_system_line_carries_only_what_the_worker_measured():
    assert pod.network_line("loss=0.0%, jitter=1.2ms, throughput=940.0 Mbps") == "940 Mbps"
    assert pod.network_line("loss=0%, jitter=1ms, throughput=2500 Mbps") == "2.5 Gbps"
    assert pod.network_line("loss=0%, jitter=1ms, throughput=1000 Mbps") == "1 Gbps"
    assert pod.network_line("not measured") is None
    assert pod.network_line(None) is None
    assert pod.pcie_line(4, 16) == "PCIe 4.0 ×16"
    assert pod.pcie_line("", "") is None
    assert pod.pcie_line(0, 0) is None
