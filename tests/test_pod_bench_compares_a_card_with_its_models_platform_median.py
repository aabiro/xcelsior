"""``GET /api/profiles/{handle}/gpus/{id}/bench``: one card's run against its model's median.

The figures are the card's latest xcelsior-bench run; the median is over the
latest run of every card of the same model on Xcelsior. A card with no run of
its own reads as not benched rather than borrowing a neighbour's. The system
line carries only what the worker reported: a run from an agent before 2.5.2
names no CPU, memory or disk, so they are null (2.5.2's are in
``test_every_gpu_on_a_host_is_benched_and_the_machine_is_described``). A
visitor can read only a racked card.
"""

from __future__ import annotations

import json
import time
import uuid

import pytest

from tests._db_helpers import postgres_is_reachable

pytestmark = [
    pytest.mark.needs_db,
    pytest.mark.skipif(not postgres_is_reachable(), reason="needs PostgreSQL"),
]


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


def _uuid_of(gpu):
    from tests._pod_people import pool

    with pool().connection() as conn:
        return conn.execute(
            "SELECT host_id, gpu_uuid FROM host_gpu_devices WHERE gpu_device_id=%s::uuid", (gpu,)
        ).fetchone()


def _bench(gpu, *, model, fp16, bw, h2d, run_at=None):
    from tests._pod_people import pool

    host_id, gpu_uuid = _uuid_of(gpu)
    details = {
        "bench_version": "1.2.0",
        "fp16_tflops": fp16,
        "memory_bandwidth_gbps": bw,
        "pcie_h2d_gbps": h2d,
        "allocatable_vram_gb": 23.6,
        "sustained": {"sm_clock_p50_mhz": 2745, "temp_peak_c": 64, "thermal_throttle_share": 0.02},
    }
    with pool().connection() as conn:
        conn.execute(
            """INSERT INTO benchmarks (host_id, gpu_model, score, benchmark_type, details,
                                       run_at, gpu_uuid, bench_version, verdict)
               VALUES (%s, %s, 0, 'xcelsior-bench', %s, %s, %s, '1.2.0', 'pass')""",
            (host_id, model, json.dumps(details), run_at or time.time(), gpu_uuid),
        )
        conn.commit()


def test_a_card_reads_its_latest_run_against_the_median_of_its_model(world, client):
    from tests._pod_people import pool

    owner = world.person()
    model = f"NVIDIA GeForce RTX 4090 pod-bench-{uuid.uuid4().hex[:6]}"
    host_id, gpus = world.host(owner, gpus=2, model=model)
    world.rack(owner, {0: gpus[0], 1: gpus[1]})
    _bench(gpus[0], model=model, fp16=100.0, bw=800.0, h2d=20.0, run_at=time.time() - 3600)
    _bench(gpus[0], model=model, fp16=158.0, bw=941.0, h2d=25.1)
    others = world.person()
    _, peers = world.host(others, gpus=3, model=model)
    for peer, fp16 in zip(peers, (140.0, 149.0, 160.0)):
        _bench(peer, model=model, fp16=fp16, bw=900.0, h2d=21.4)
    # Another model never enters this model's median.
    _, foreign = world.host(others, gpus=1, model=f"NVIDIA A100 pod-other-{uuid.uuid4().hex[:6]}")
    _bench(foreign[0], model="NVIDIA A100", fp16=300.0, bw=1500.0, h2d=26.0)
    with pool().connection() as conn:
        conn.execute(
            """INSERT INTO telemetry_latest (host_id, gpu_uuid, sample)
               VALUES (%s, '', %s)""",
            (host_id, json.dumps({"metrics": {"pcie_gen": 4, "pcie_width": 16}})),
        )
        checks = [
            {
                "check_name": "network_quality",
                "status": "pass",
                "passed": True,
                "actual": "loss=0.0%, jitter=1.0ms, throughput=940.0 Mbps",
            }
        ]
        conn.execute(
            "UPDATE host_verifications SET checks=%s WHERE host_id=%s",
            (json.dumps(checks), host_id),
        )
        conn.commit()

    r = client.get(f"/api/profiles/{owner['handle']}/gpus/{gpus[0]}/bench")
    assert r.status_code == 200, r.text
    bench = r.json()
    assert bench["title"].startswith("GeForce RTX 4090")
    assert bench["bench_version"] == "1.2.0" and bench["ran_at"] is not None
    assert bench["perf"]["fp16_tflops"] == {"value": 158.0, "median": 153.5}
    assert bench["perf"]["memory_bandwidth_gbps"] == {"value": 941.0, "median": 900.0}
    assert bench["perf"]["pcie_h2d_gbps"]["value"] == 25.1
    assert bench["sustained_clock_mhz"] == 2745 and bench["peak_temp_c"] == 64
    assert bench["thermal_throttle_pct"] == 2.0
    assert bench["system"] == {
        "pcie": "PCIe 4.0 ×16",
        "cpu": None,
        "cpu_cores": None,
        "cpu_threads": None,
        "ram_gb": None,
        "disk": None,
        "disk_free_gb": None,
        "network": "940 Mbps",
    }


def test_a_card_with_no_run_of_its_own_reads_as_not_benched(world, client):
    owner = world.person()
    model = f"NVIDIA GeForce RTX 4090 pod-nobench-{uuid.uuid4().hex[:6]}"
    _, gpus = world.host(owner, gpus=2, model=model)
    world.rack(owner, {0: gpus[0], 1: gpus[1]})
    _bench(gpus[0], model=model, fp16=158.0, bw=941.0, h2d=25.1)

    bench = client.get(f"/api/profiles/{owner['handle']}/gpus/{gpus[1]}/bench").json()
    assert bench["ran_at"] is None
    assert bench["perf"]["fp16_tflops"] == {"value": None, "median": None}
    assert bench["allocatable_vram_gb"] is None
    # Its telemetry describes the first card, so the second claims no PCIe link.
    assert bench["system"]["pcie"] is None


def test_a_visitor_reads_only_a_racked_cards_bench(world, client):
    owner = world.person()
    _, gpus = world.host(owner, gpus=2)
    world.rack(owner, {0: gpus[0]})
    handle = owner["handle"]
    assert client.get(f"/api/profiles/{handle}/gpus/{gpus[0]}/bench").status_code == 200
    assert client.get(f"/api/profiles/{handle}/gpus/{gpus[1]}/bench").status_code == 404
    as_owner = client.get(f"/api/profiles/{handle}/gpus/{gpus[1]}/bench", headers=owner["headers"])
    assert as_owner.status_code == 200
    unknown = client.get(f"/api/profiles/{handle}/gpus/{uuid.uuid4()}/bench")
    assert unknown.status_code == 404
