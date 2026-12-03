"""A GPU its host shares with its own work, through one broker (migration 176).

The host's leased and declared work is not outside use: the device stays
placeable, sold as the card less its reservations, and taken out of new
placement only while the host's work is overdue or the owner is draining it.
See api/docs/shared-gpu-scheduler.md.
"""

from __future__ import annotations

import pytest

from tests.test_scheduler_physical_capacity import (  # noqa: F401 - fixtures
    _fleet_host,
    _host,
    _job,
    _marker,
    _pool,
    _reserve,
    _sync,
    fleet,
)

if _pool is None:  # pragma: no cover - skip path
    pytest.skip("no pg pool available", allow_module_level=True)

from control_plane.physical_inventory import validate_inventory
from control_plane.scheduler.reservation import CapacityConflict


def _shared(
    gpu_uuid,
    model,
    *,
    reserved=2300,
    leases=1,
    vram_mb=4000,
    unyielding=0,
    busy=False,
    draining=False,
):
    return [
        dict(
            gpu_uuid=gpu_uuid,
            device_index=0,
            model=model,
            total_vram_mb=12288,
            outside_use={"processes": 0, "vram_mb": 0},
            host_workloads={
                "leases": leases,
                "vram_mb": vram_mb,
                "reserved_mb": reserved,
                "unyielding_mb": unyielding,
                "owner_busy": busy,
                "draining": draining,
            },
        )
    ]


def _device(host_id):
    with _pool.connection() as conn:
        return conn.execute(
            """SELECT allocatable_vram_mb, host_reserved_mb, host_workload_leases,
                      host_workload_mb, host_unyielding_mb, owner_busy, gpu_draining
                 FROM host_gpu_devices WHERE host_id=%s AND retired_at IS NULL""",
            (host_id,),
        ).fetchone()


def test_a_gpu_running_its_hosts_leased_work_is_offered_less_its_reservations(fleet):
    model = f"RTX 3060 shared-{_marker()}"
    host_id = _host(fleet, models=[model], vram_mb=12288)
    gpu = f"GPU-{host_id}-0"
    _sync(host_id, _shared(gpu, model))
    assert _device(host_id) == (12288 - 2300, 2300, 1, 4000, 0, False, False)
    host, _ = _fleet_host(host_id)
    assert host["free_gpu_count"] == 1
    _reserve(_job(fleet, model.lower()), model.lower(), host_id)


@pytest.mark.parametrize("busy, draining", [(True, False), (False, True)])
def test_a_shared_gpu_takes_no_new_work_while_its_owner_is_busy_or_draining(fleet, busy, draining):
    model = f"RTX 3060 busy-{_marker()}"
    host_id = _host(fleet, models=[model], vram_mb=12288)
    gpu = f"GPU-{host_id}-0"
    _sync(host_id, _shared(gpu, model, busy=busy, draining=draining))
    host, _ = _fleet_host(host_id)
    assert host["free_gpu_count"] == 0
    with pytest.raises(CapacityConflict):
        _reserve(_job(fleet, model.lower()), model.lower(), host_id)
    # It clears: the next observation offers the GPU again.
    _sync(host_id, _shared(gpu, model))
    assert _fleet_host(host_id)[0]["free_gpu_count"] == 1


@pytest.mark.parametrize(
    "fields, placed",
    [
        ({}, False),  # needs the card to itself: it would only wait
        ({"vram_needed_gb": 7, "gpu_share": {"engine": "vllm", "vram_mb": 7168}}, False),
        ({"vram_needed_gb": 5, "gpu_share": {"engine": "vllm", "vram_mb": 5120}}, True),
    ],
)
def test_beside_host_work_that_cannot_yield_only_a_budgeted_engine_that_fits_is_placed(
    fleet, fields, placed
):
    model = f"RTX 3060 unyielding-{_marker()}"
    host_id = _host(fleet, models=[model], vram_mb=12288)
    gpu = f"GPU-{host_id}-0"
    # 2300 MiB reserved, 4000 MiB of declared work running: 5988 MiB left.
    _sync(host_id, _shared(gpu, model, vram_mb=6300, unyielding=4000))
    job_id = _job(fleet, model.lower(), **fields)
    if placed:
        _reserve(job_id, model.lower(), host_id)
    else:
        with pytest.raises(CapacityConflict):
            _reserve(job_id, model.lower(), host_id)


def test_a_gpu_that_stops_being_shared_is_sold_whole_again(fleet):
    model = f"RTX 3060 unshared-{_marker()}"
    host_id = _host(fleet, models=[model], vram_mb=12288)
    gpu = f"GPU-{host_id}-0"
    _sync(host_id, _shared(gpu, model, busy=True))
    item = _shared(gpu, model)[0]
    item.pop("host_workloads")
    _sync(host_id, [item])
    assert _device(host_id) == (12288, 0, 0, 0, 0, False, False)


@pytest.mark.parametrize(
    "host_workloads",
    [
        {
            "leases": 0,
            "vram_mb": 0,
            "reserved_mb": 12288,
            "unyielding_mb": 0,
            "owner_busy": False,
            "draining": False,
        },
        {
            "leases": -1,
            "vram_mb": 0,
            "reserved_mb": 0,
            "unyielding_mb": 0,
            "owner_busy": False,
            "draining": False,
        },
        {
            "leases": 0,
            "vram_mb": 0,
            "reserved_mb": 0,
            "unyielding_mb": 0,
            "owner_busy": 0,
            "draining": False,
        },
        {"leases": 0, "vram_mb": 0, "reserved_mb": 0, "owner_busy": False},
        {
            "leases": 0,
            "vram_mb": 0,
            "reserved_mb": 0,
            "owner_busy": False,
            "draining": False,
            "x": 1,
        },
        [0, 0],
    ],
)
def test_a_malformed_host_workload_summary_rejects_the_report(host_workloads):
    item = dict(gpu_uuid="GPU-x", device_index=0, model="RTX 3060", total_vram_mb=12288)
    validate_inventory([item])
    with pytest.raises(ValueError):
        validate_inventory([{**item, "host_workloads": host_workloads}])


def test_verification_judges_a_shared_gpu_against_the_card_less_its_reservations():
    from verification import check_allocatable_vram

    report = {"allocatable_vram_gb": 9.0, "advertised_vram_gb": 12.0, "total_vram_gb": 11.6}
    assert not check_allocatable_vram(report).passed
    shared = {**report, "advertised_reserved_vram_gb": 2.3}
    assert check_allocatable_vram(shared).passed
