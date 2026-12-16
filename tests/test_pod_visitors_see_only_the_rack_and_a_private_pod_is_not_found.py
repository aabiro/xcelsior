"""``GET /api/profiles/{handle}/pod``: the owner sees the tray, everyone else only the rack.

A private profile's pod is not found for everyone but its owner. Each GPU's
state is read from what the worker reported (an offline worker reads as off,
a re-check that is due holds free GPUs back), its rate from the published
rate card, and ``mine`` marks only the viewer's own job.
"""

from __future__ import annotations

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


def _pod(client, handle, person=None):
    headers = person["headers"] if person else {}
    return client.get(f"/api/profiles/{handle}/pod", headers=headers)


def test_a_visitor_sees_the_racked_gpus_and_never_the_tray(world, client):
    owner = world.person()
    host_id, gpus = world.host(owner, gpus=3)
    world.rack(owner, {0: gpus[0], 2: gpus[1]})

    seen = _pod(client, owner["handle"])
    assert seen.status_code == 200, seen.text
    body = seen.json()
    assert body["bays"] == [gpus[0], None, gpus[1], None]
    assert body["tray"] == []
    assert set(body["gpus"]) == {gpus[0], gpus[1]}

    signed_in = world.person()
    assert set(_pod(client, owner["handle"], signed_in).json()["gpus"]) == {gpus[0], gpus[1]}

    mine = _pod(client, owner["handle"], owner).json()
    assert mine["tray"] == [gpus[2]]
    assert set(mine["gpus"]) == set(gpus)
    assert mine["gpus"][gpus[0]]["host_id"] == host_id


def test_a_partners_whole_fleet_is_seen_by_visitors_though_none_of_it_is_racked(world, client):
    """2026-12-09: a partner racks none of a data centre's GPUs, so its fleet was empty to everyone else."""
    from tests._pod_people import pool

    partner = world.person()
    _, gpus = world.host(partner, gpus=3)
    with pool().connection() as conn:
        conn.execute(
            "UPDATE user_profiles SET kind = 'partner', partner_since = now() WHERE user_id = %s",
            (partner["user_id"],),
        )
        conn.commit()

    for viewer in (None, world.person()):
        body = _pod(client, partner["handle"], viewer).json()
        assert set(body["gpus"]) == set(gpus)
        assert body["tray"] == []
    assert _pod(client, partner["handle"], partner).json()["tray"] == gpus


def test_a_private_pod_is_not_found_except_by_its_owner(world, client):
    owner = world.person(public=False)
    world.host(owner, gpus=1)
    assert _pod(client, owner["handle"]).status_code == 404
    assert _pod(client, owner["handle"], world.person()).status_code == 404
    assert _pod(client, owner["handle"], owner).status_code == 200

    no_profile_row = world.person(public=None)
    assert _pod(client, no_profile_row["handle"]).status_code == 404
    assert _pod(client, f"nobody-{uuid.uuid4().hex[:8]}").status_code == 404


def test_free_verified_gpus_are_idle_and_count_toward_the_pod(world, client):
    owner = world.person()
    _, gpus = world.host(owner, gpus=2)
    world.rack(owner, {0: gpus[0], 1: gpus[1]})

    body = _pod(client, owner["handle"]).json()
    assert {g["state"] for g in body["gpus"].values()} == {"idle"}
    assert body["count"] == 2 and body["level"] == 1
    gpu = body["gpus"][gpus[0]]
    assert gpu["checks_passed"] == 7 and gpu["checks_total"] == 7
    assert gpu["verified_at"] is not None
    assert gpu["busy_since"] is None and gpu["mine"] is False


def test_an_offline_worker_reads_every_racked_gpu_as_off(world, client):
    owner = world.person()
    _, gpus = world.host(owner, gpus=2, observed=False)
    world.rack(owner, {0: gpus[0], 1: gpus[1]})

    body = _pod(client, owner["handle"]).json()
    assert {g["state"] for g in body["gpus"].values()} == {"off"}
    assert body["host"]["online"] is False


def test_a_due_re_check_holds_free_gpus_back(world, client):
    from tests._pod_people import pool

    owner = world.person()
    host_id, gpus = world.host(owner, gpus=1)
    world.rack(owner, {0: gpus[0]})
    with pool().connection() as conn:
        long_ago = time.time() - 30 * 86400
        conn.execute(
            "UPDATE host_verifications SET last_check_at=%s, next_check_at=%s WHERE host_id=%s",
            (long_ago, long_ago, host_id),
        )
        conn.commit()

    body = _pod(client, owner["handle"]).json()
    assert body["gpus"][gpus[0]]["state"] == "hold"
    assert body["host"]["hold"] is True
    # Verified once, so it shows when; overdue, so it no longer counts toward the pod.
    assert body["gpus"][gpus[0]]["verified_at"] is not None
    assert body["count"] == 0 and body["level"] == 0


def test_a_host_still_running_its_checks_shows_how_far_it_got(world, client):
    owner = world.person()
    _, gpus = world.host(owner, gpus=1, verified=False, checks_passing=4)
    world.rack(owner, {0: gpus[0]})

    gpu = _pod(client, owner["handle"]).json()["gpus"][gpus[0]]
    assert gpu["state"] == "verify"
    assert gpu["checks_passed"] == 4 and gpu["checks_total"] == 7
    assert gpu["verified_at"] is None


def test_a_running_job_reads_busy_with_its_start_and_is_mine_only_for_its_renter(world, client):
    owner = world.person()
    renter = world.person()
    model = f"NVIDIA GeForce RTX 4090 pod-busy-{uuid.uuid4().hex[:6]}"
    _, gpus = world.host(owner, gpus=2, model=model)
    world.rack(owner, {0: gpus[0], 1: gpus[1]})
    world.busy(gpus[1], renter=renter["user_id"], model_tag=model)

    as_renter = _pod(client, owner["handle"], renter).json()["gpus"]
    assert as_renter[gpus[1]]["state"] == "busy"
    assert as_renter[gpus[1]]["busy_since"] is not None
    assert as_renter[gpus[1]]["mine"] is True
    assert as_renter[gpus[0]]["state"] == "idle"

    as_visitor = _pod(client, owner["handle"]).json()["gpus"]
    assert as_visitor[gpus[1]]["state"] == "busy"
    assert as_visitor[gpus[1]]["mine"] is False


def test_rates_come_from_the_published_rate_card_and_no_gpu_offers_spot(world, client, monkeypatch):
    # Spot is retired: even a host that once opted into a spot pool shows none.
    monkeypatch.delenv("XCELSIOR_SPOT_ENABLED", raising=False)
    from tests._db_helpers import price_test_gpu

    owner = world.person()
    model = price_test_gpu(f"RTX 4090 pod-rate-{uuid.uuid4().hex[:6]}")
    _, plain = world.host(owner, gpus=1, model=model)
    _, spotty = world.host(
        owner,
        gpus=1,
        model=model,
        payload={"spot_enabled": True, "spot_gpu_slots": 1, "spot_min_cents": 0},
    )
    world.rack(owner, {0: plain[0], 1: spotty[0]})

    gpus = _pod(client, owner["handle"]).json()["gpus"]
    # price_test_gpu imports a 0.49/hr Standard price for both modes.
    assert gpus[plain[0]]["rate_micros_per_hour"] == {"on_demand": 490_000, "spot": None}
    assert gpus[spotty[0]]["rate_micros_per_hour"] == {"on_demand": 490_000, "spot": None}


def test_an_unpriced_model_has_no_rate(world, client):
    owner = world.person()
    _, gpus = world.host(owner, gpus=1, model=f"Unpriced GPU {uuid.uuid4().hex[:6]}")
    world.rack(owner, {0: gpus[0]})
    gpu = _pod(client, owner["handle"]).json()["gpus"][gpus[0]]
    assert gpu["rate_micros_per_hour"] == {"on_demand": None, "spot": None}
