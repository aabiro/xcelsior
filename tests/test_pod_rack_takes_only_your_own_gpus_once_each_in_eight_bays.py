"""``PUT /api/profiles/me/rack`` and the pause switch: the owner's moves, recorded.

The rack takes only the owner's own GPUs, each once, in at most eight bays,
and replaces the arrangement in one transaction. Each rack, move and unrack is
an event for the owner's activity feed; the pod records a level only the
first time it reaches it. A pause stops the GPU being offered (a running job
finishes, ``pause_pending``) and is an event too.
"""

from __future__ import annotations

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


def _rack(client, person, bays):
    return client.put("/api/profiles/me/rack", json={"bays": bays}, headers=person["headers"])


def _events(person):
    from tests._pod_people import pool

    with pool().connection() as conn:
        return [
            (r[0], str(r[1]) if r[1] else None, r[2], r[3])
            for r in conn.execute(
                """SELECT kind, gpu_device_id, bay, level FROM pod_events
                    WHERE user_id=%s ORDER BY id""",
                (person["user_id"],),
            ).fetchall()
        ]


def _code(response):
    return response.json()["error"]["code"]


def test_racking_needs_a_signed_in_person(client):
    assert client.put("/api/profiles/me/rack", json={"bays": []}).status_code == 401


def test_the_owner_racks_moves_and_unracks_and_each_is_an_event(world, client):
    owner = world.person()
    _, gpus = world.host(owner, gpus=3)

    first = _rack(client, owner, [gpus[0], None, gpus[1]])
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["bays"] == [gpus[0], None, gpus[1], None]
    assert body["tray"] == [gpus[2]]
    assert body["count"] == 2 and body["level"] == 1

    second = _rack(client, owner, [gpus[1], gpus[2]]).json()
    assert second["bays"] == [gpus[1], gpus[2], None, None]
    assert second["tray"] == [gpus[0]]

    assert _events(owner) == [
        ("racked", gpus[0], 0, None),
        ("racked", gpus[1], 2, None),
        ("pod_level", None, None, 1),
        ("moved", gpus[1], 0, None),
        ("racked", gpus[2], 1, None),
        ("unracked", gpus[0], 0, None),
    ]


def test_the_rack_grows_one_bay_past_the_last_filled_up_to_eight(world, client):
    owner = world.person()
    _, gpus = world.host(owner, gpus=2)
    assert len(_rack(client, owner, [None, None, None, None, gpus[0]]).json()["bays"]) == 6
    eight = [None] * 7 + [gpus[1]]
    assert len(_rack(client, owner, eight).json()["bays"]) == 8


@pytest.mark.parametrize(
    "bays,code",
    [
        (lambda own, other: [own[0], own[0]], "duplicate_gpu"),
        (lambda own, other: [own[0], other[0]], "not_your_gpu"),
        (lambda own, other: ["not-a-uuid"], "not_your_gpu"),
        (lambda own, other: [str(uuid.uuid4())], "not_your_gpu"),
    ],
    ids=["duplicate", "someone-elses", "not-an-id", "unknown"],
)
def test_the_rack_refuses_duplicates_and_gpus_that_are_not_yours(world, client, bays, code):
    owner, stranger = world.person(), world.person()
    _, own = world.host(owner, gpus=1)
    _, other = world.host(stranger, gpus=1)

    refused = _rack(client, owner, bays(own, other))
    assert refused.status_code == 422, refused.text
    assert _code(refused) == code
    assert _events(owner) == []


def test_the_rack_refuses_a_ninth_bay(world, client):
    owner = world.person()
    world.host(owner, gpus=1)
    refused = _rack(client, owner, [None] * 9)
    assert refused.status_code == 422


def test_a_pod_level_is_recorded_only_the_first_time_it_is_reached(world, client):
    owner = world.person()
    _, gpus = world.host(owner, gpus=4)
    _rack(client, owner, gpus[:2])
    _rack(client, owner, gpus[:4])
    _rack(client, owner, gpus[:1])
    _rack(client, owner, gpus[:4])
    levels = [level for kind, _, _, level in _events(owner) if kind == "pod_level"]
    assert levels == [1, 4]


def test_an_unverified_gpu_can_be_racked_but_does_not_count(world, client):
    owner = world.person()
    _, checking = world.host(owner, gpus=1, verified=False, checks_passing=3)
    body = _rack(client, owner, [checking[0]]).json()
    assert body["count"] == 0 and body["level"] == 0
    assert [kind for kind, *_ in _events(owner)] == ["racked"]
    _, verified = world.host(owner, gpus=1)
    body = _rack(client, owner, [verified[0], checking[0]]).json()
    assert body["count"] == 1 and body["level"] == 1
    assert [kind for kind, *_ in _events(owner)] == ["racked", "racked", "moved", "pod_level"]


def test_a_pause_stops_offering_the_gpu_and_resuming_offers_it_again(world, client):
    owner = world.person()
    _, gpus = world.host(owner, gpus=1)
    _rack(client, owner, gpus)

    paused = client.put(f"/api/profiles/me/gpus/{gpus[0]}/pause", headers=owner["headers"])
    assert paused.status_code == 200, paused.text
    assert paused.json()["gpus"][gpus[0]]["state"] == "paused"
    # Pausing twice records one pause.
    client.put(f"/api/profiles/me/gpus/{gpus[0]}/pause", headers=owner["headers"])

    resumed = client.delete(f"/api/profiles/me/gpus/{gpus[0]}/pause", headers=owner["headers"])
    assert resumed.json()["gpus"][gpus[0]]["state"] == "idle"
    assert [(kind, bay) for kind, _, bay, _ in _events(owner)][-2:] == [
        ("paused", 0),
        ("resumed", 0),
    ]


def test_a_pause_on_a_busy_gpu_waits_for_its_job(world, client):
    owner, renter = world.person(), world.person()
    model = f"NVIDIA GeForce RTX 4090 pod-pp-{uuid.uuid4().hex[:6]}"
    _, gpus = world.host(owner, gpus=1, model=model)
    _rack(client, owner, gpus)
    world.busy(gpus[0], renter=renter["user_id"], model_tag=model)

    body = client.put(f"/api/profiles/me/gpus/{gpus[0]}/pause", headers=owner["headers"]).json()
    gpu = body["gpus"][gpus[0]]
    assert gpu["state"] == "busy" and gpu["pause_pending"] is True


def test_nobody_pauses_a_gpu_that_is_not_theirs(world, client):
    owner, stranger = world.person(), world.person()
    _, gpus = world.host(owner, gpus=1)
    refused = client.put(f"/api/profiles/me/gpus/{gpus[0]}/pause", headers=stranger["headers"])
    assert refused.status_code == 404
    assert _code(refused) == "gpu_not_found"
