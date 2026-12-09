"""``GET /api/profiles/{handle}/activity``: what the GPUs did, never what ran or for whom.

A rental is a start time and a length. Nothing in an item names the job, its
image or its renter; ``mine`` tells the viewer which were theirs. Rack moves
are the owner's only, and a visitor's feed covers only the racked GPUs. The
feed is newest first and at most forty items.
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

ITEM_KEYS = {"id", "at", "gpu_device_id", "kind", "params", "mine", "owner_only"}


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


def _feed(client, handle, person=None, gpu=None):
    query = f"?gpu={gpu}" if gpu else ""
    headers = person["headers"] if person else {}
    r = client.get(f"/api/profiles/{handle}/activity{query}", headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["items"]


def _finish(job_id, minutes):
    from tests._pod_people import pool

    with pool().connection() as conn:
        conn.execute(
            """UPDATE job_attempts SET started_at = now() - make_interval(mins => %s)
                WHERE job_id = %s""",
            (minutes, job_id),
        )
        conn.execute(
            """UPDATE gpu_device_allocations
                  SET status = 'released', released_at = now(), release_reason = 'completed'
                WHERE job_id = %s""",
            (job_id,),
        )
        conn.commit()


def test_a_rental_is_a_start_and_a_length_and_mine_only_for_its_renter(world, client):
    owner, renter = world.person(), world.person()
    model = f"NVIDIA GeForce RTX 4090 pod-act-{uuid.uuid4().hex[:6]}"
    _, gpus = world.host(owner, gpus=1, model=model)
    world.rack(owner, {0: gpus[0]})
    job_id = world.busy(gpus[0], renter=renter["user_id"], model_tag=model)
    _finish(job_id, 90)

    as_renter = _feed(client, owner["handle"], renter)
    rentals = [i for i in as_renter if i["kind"] in ("rented", "finished")]
    assert [i["kind"] for i in rentals] == ["finished", "rented"]
    assert rentals[0]["params"] == {"hours": 1.5}
    assert all(i["mine"] for i in rentals)
    assert all(i["gpu_device_id"] == gpus[0] for i in rentals)

    as_visitor = _feed(client, owner["handle"])
    assert not any(i["mine"] for i in as_visitor)
    blob = json.dumps(as_visitor)
    for secret in (job_id, renter["user_id"], renter["email"], model):
        assert secret not in blob
    assert all(set(i) == ITEM_KEYS for i in as_visitor)


def test_rack_moves_are_the_owners_only_and_a_visitor_sees_only_racked_gpus(world, client):
    owner = world.person()
    _, gpus = world.host(owner, gpus=2)
    client.put("/api/profiles/me/rack", json={"bays": gpus}, headers=owner["headers"])
    client.put("/api/profiles/me/rack", json={"bays": [gpus[0]]}, headers=owner["headers"])
    client.put(f"/api/profiles/me/gpus/{gpus[0]}/pause", headers=owner["headers"])
    client.put(f"/api/profiles/me/gpus/{gpus[1]}/pause", headers=owner["headers"])

    mine = _feed(client, owner["handle"], owner)
    kinds = [i["kind"] for i in mine]
    assert {"racked", "unracked", "pod_level", "paused"} <= set(kinds)
    assert all(i["owner_only"] == (i["kind"] in ("racked", "moved", "unracked")) for i in mine)

    seen = _feed(client, owner["handle"])
    assert not any(i["owner_only"] for i in seen)
    # The tray GPU's pause is not shown to a visitor; the racked one's is.
    assert [i["gpu_device_id"] for i in seen if i["kind"] == "paused"] == [gpus[0]]
    assert [i["params"] for i in seen if i["kind"] == "pod_level"] == [{"level": 2}]


def test_one_gpus_feed_and_the_machine_it_is_in(world, client):
    from tests._pod_people import pool

    owner = world.person()
    host_id, gpus = world.host(owner, gpus=2)
    world.rack(owner, {0: gpus[0], 1: gpus[1]})
    now = time.time()
    with pool().connection() as conn:
        conn.execute(
            """INSERT INTO sla_downtime (host_id, start_ts, end_ts, reason, resolved)
               VALUES (%s, %s, %s, 'monitoring_started', 1),
                      (%s, %s, %s, 'heartbeat_miss', 1)""",
            (host_id, now - 9000, now - 9000, host_id, now - 3600, now - 3000),
        )
        for at, state in (
            (now - 8000, "unverified"),
            (now - 7000, "verified"),
            (now - 10, "verified"),
        ):
            conn.execute(
                """INSERT INTO verification_history (host_id, verification_id, state, timestamp)
                   VALUES (%s, 'v', %s, %s)""",
                (host_id, state, at),
            )
        conn.commit()
    client.put(f"/api/profiles/me/gpus/{gpus[1]}/pause", headers=owner["headers"])

    one = _feed(client, owner["handle"], gpu=gpus[0])
    assert [i["kind"] for i in one] == ["online_again", "verified", "verifying"]
    assert one[0]["params"] == {"minutes": 10}
    # Another GPU's pause is not in this GPU's feed.
    assert all(i["gpu_device_id"] in (None, gpus[0]) for i in one)

    other = world.person()
    _, theirs = world.host(other, gpus=1)
    r = client.get(f"/api/profiles/{owner['handle']}/activity?gpu={theirs[0]}")
    assert r.status_code == 404


def test_the_feed_is_newest_first_and_at_most_forty(world, client):
    owner = world.person()
    _, gpus = world.host(owner, gpus=1)
    world.rack(owner, {0: gpus[0]})
    for _ in range(25):
        client.put(f"/api/profiles/me/gpus/{gpus[0]}/pause", headers=owner["headers"])
        client.delete(f"/api/profiles/me/gpus/{gpus[0]}/pause", headers=owner["headers"])

    items = _feed(client, owner["handle"])
    assert len(items) == 40
    stamps = [i["at"] for i in items]
    assert stamps == sorted(stamps, reverse=True)
