""" "Notify me when it's free": one notice when a racked GPU is next free, then nothing.

A signed-in visitor may ask about a racked GPU that is not free and has
passed its checks. The background task tells them once, through the
notification store (in the app and by web push), links to the profile, and
deletes the request in the same transaction. Nothing is sent while the GPU
is still busy, and an owner cannot ask about their own GPU.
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


def _notices(person):
    from tests._pod_people import pool

    with pool().connection() as conn:
        return [
            (r[0], r[1], r[2])
            for r in conn.execute(
                "SELECT type, action_url, entity_id FROM notifications WHERE user_id=%s",
                (person["user_id"],),
            ).fetchall()
        ]


def _requests(person):
    from tests._pod_people import pool

    with pool().connection() as conn:
        return conn.execute(
            "SELECT count(*) FROM gpu_free_alerts WHERE user_id=%s", (person["user_id"],)
        ).fetchone()[0]


def _notify(client, handle, gpu, person, method="put"):
    return getattr(client, method)(
        f"/api/profiles/{handle}/gpus/{gpu}/notify", headers=person["headers"]
    )


def _resume(gpu):
    from tests._pod_people import pool

    with pool().connection() as conn:
        conn.execute("DELETE FROM gpu_rent_pauses WHERE gpu_device_id=%s::uuid", (gpu,))
        conn.commit()


def _pause(owner, gpu):
    from tests._pod_people import pool

    with pool().connection() as conn:
        conn.execute(
            "INSERT INTO gpu_rent_pauses (gpu_device_id, paused_by) VALUES (%s::uuid, %s)",
            (gpu, owner["user_id"]),
        )
        conn.commit()


def test_asking_needs_a_signed_in_person(world, client):
    owner = world.person()
    _, gpus = world.host(owner, gpus=1)
    r = client.put(f"/api/profiles/{owner['handle']}/gpus/{gpus[0]}/notify")
    assert r.status_code == 401


def test_a_renter_hears_once_when_the_gpu_is_free_and_the_request_is_forgotten(world, client):
    import pod

    owner, renter = world.person(), world.person()
    _, gpus = world.host(owner, gpus=1)
    world.rack(owner, {0: gpus[0]})
    _pause(owner, gpus[0])

    asked = _notify(client, owner["handle"], gpus[0], renter)
    assert asked.status_code == 200, asked.text
    assert asked.json() == {"notify_requested": True}
    seen = client.get(f"/api/profiles/{owner['handle']}/pod", headers=renter["headers"]).json()
    assert seen["gpus"][gpus[0]]["notify_requested"] is True

    pod.send_free_gpu_alerts()
    assert _notices(renter) == [] and _requests(renter) == 1

    _resume(gpus[0])
    pod.clear_cache()
    assert pod.send_free_gpu_alerts() >= 1
    assert _notices(renter) == [("gpu_free", f"/@{owner['handle']}", gpus[0])]
    assert _requests(renter) == 0

    pod.send_free_gpu_alerts()
    assert len(_notices(renter)) == 1


def test_nobody_asks_about_a_free_gpu_their_own_gpu_or_one_still_checking(world, client):
    owner, renter = world.person(), world.person()
    _, free = world.host(owner, gpus=1)
    _, checking = world.host(owner, gpus=1, verified=False, checks_passing=2)
    world.rack(owner, {0: free[0], 1: checking[0]})

    assert _notify(client, owner["handle"], free[0], renter).status_code == 409
    assert _notify(client, owner["handle"], checking[0], renter).status_code == 409
    _pause(owner, free[0])
    assert _notify(client, owner["handle"], free[0], owner).status_code == 409
    assert _requests(renter) == 0 and _requests(owner) == 0


def test_a_tray_gpu_or_a_private_profile_cannot_be_asked_about(world, client):
    owner, renter = world.person(), world.person()
    _, gpus = world.host(owner, gpus=2)
    world.rack(owner, {0: gpus[0]})
    _pause(owner, gpus[1])
    assert _notify(client, owner["handle"], gpus[1], renter).status_code == 404

    hidden = world.person(public=False)
    _, theirs = world.host(hidden, gpus=1)
    world.rack(hidden, {0: theirs[0]})
    _pause(hidden, theirs[0])
    assert _notify(client, hidden["handle"], theirs[0], renter).status_code == 404
    assert _notify(client, hidden["handle"], str(uuid.uuid4()), renter).status_code == 404


def test_cancelling_forgets_the_request(world, client):
    owner, renter = world.person(), world.person()
    _, gpus = world.host(owner, gpus=1)
    world.rack(owner, {0: gpus[0]})
    _pause(owner, gpus[0])
    _notify(client, owner["handle"], gpus[0], renter)
    cancelled = _notify(client, owner["handle"], gpus[0], renter, method="delete")
    assert cancelled.json() == {"notify_requested": False}
    assert _requests(renter) == 0
