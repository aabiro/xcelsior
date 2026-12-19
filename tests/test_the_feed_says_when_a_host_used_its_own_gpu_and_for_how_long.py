"""The activity feed says when a host used its own GPU, and for how long once it stopped.

The worker reports the processes on each GPU that Xcelsior did not start
(outside use). The device row keeps only the latest counts, so the inventory
sync records each change as an event: ``gpu.outside_use.started`` when a report
first shows such processes, ``gpu.outside_use.ended`` when one first shows
none. They commit with the sync, a repeated report writes nothing, and a report
that could not list processes changes nothing.

The feed turns them into ``host_using`` (when the use started) and
``host_done`` (when it ended, with how long it lasted). Like a rental, an item
is a time and a length: never the process count or the memory it held. The
owner sees every GPU; a visitor sees only the racked ones.
"""

from __future__ import annotations

import pytest

from tests._db_helpers import postgres_is_reachable

pytestmark = [
    pytest.mark.needs_db,
    pytest.mark.skipif(not postgres_is_reachable(), reason="needs PostgreSQL"),
]

STARTED, ENDED = "gpu.outside_use.started", "gpu.outside_use.ended"
ITEM_KEYS = {"id", "at", "gpu_device_id", "kind", "params", "mine", "owner_only"}


@pytest.fixture
def world():
    from tests._pod_people import World

    import pod

    pod.clear_cache()
    w = World()
    w.gpus = []
    yield w
    from tests._pod_people import pool

    with pool().connection() as conn:
        conn.execute(
            "DELETE FROM events WHERE entity_type='gpu' AND entity_id = ANY(%s)", (w.gpus,)
        )
        conn.commit()
    w.clean()
    pod.clear_cache()


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from api import app

    return TestClient(app)


def _host(world, owner, gpus):
    host_id, devices = world.host(owner, gpus=gpus)
    world.gpus.extend(devices)
    return host_id, devices


def _report(host_id, uses, *, unavailable=False, commit=True):
    """One complete inventory from the host's worker; ``uses`` maps a device index to its counts.

    An index missing from ``uses`` is reported without outside-use counts (an
    agent that could not list processes).
    """
    from control_plane.physical_inventory import sync_physical_inventory
    from psycopg.rows import dict_row

    from tests._pod_people import pool

    with pool().connection() as conn:
        conn.execute("SELECT 1 FROM hosts WHERE host_id=%s FOR UPDATE", (host_id,))
        with conn.cursor(row_factory=dict_row) as cur:
            devices = cur.execute(
                """SELECT gpu_uuid, device_index, pci_bus_id, model, total_vram_mb
                     FROM host_gpu_devices WHERE host_id=%s AND retired_at IS NULL
                    ORDER BY device_index""",
                (host_id,),
            ).fetchall()
        inventory = []
        for d in devices:
            item = dict(d)
            if d["device_index"] in uses:
                processes, vram_mb = uses[d["device_index"]]
                item["outside_use"] = {"processes": processes, "vram_mb": vram_mb}
            inventory.append(item)
        sync_physical_inventory(
            conn, host_id=host_id, inventory=inventory, outside_use_unavailable=unavailable
        )
        if commit:
            conn.commit()
        else:
            conn.rollback()


def _events(gpu):
    from psycopg.rows import dict_row

    from tests._pod_people import pool

    with pool().connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            """SELECT event_id, event_type, actor, data, prev_hash, event_hash, timestamp
                 FROM events WHERE entity_type='gpu' AND entity_id=%s
                ORDER BY timestamp, event_id""",
            (gpu,),
        ).fetchall()


def _backdate(gpu, event_type, seconds):
    from tests._pod_people import pool

    with pool().connection() as conn:
        conn.execute(
            """UPDATE events SET timestamp = timestamp - %s
                WHERE entity_type='gpu' AND entity_id=%s AND event_type=%s""",
            (seconds, gpu, event_type),
        )
        conn.commit()


def _feed(client, handle, person=None, gpu=None):
    import pod

    pod.clear_cache()
    query = f"?gpu={gpu}" if gpu else ""
    headers = person["headers"] if person else {}
    r = client.get(f"/api/profiles/{handle}/activity{query}", headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["items"]


def _host_items(items):
    return [i for i in items if i["kind"] in ("host_using", "host_done")]


def test_a_report_that_first_shows_host_processes_starts_a_use_and_one_that_shows_none_ends_it(
    world,
):
    owner = world.person()
    host_id, (gpu, other) = _host(world, owner, 2)

    _report(host_id, {0: (2, 2900), 1: (0, 0)})
    (start,) = _events(gpu)
    assert start["event_type"] == STARTED
    assert start["actor"] == f"agent:{host_id}"
    assert start["data"] == {"host_id": host_id, "processes": 2, "vram_mb": 2900}
    assert _events(other) == []

    # The same report again, and one that could not list processes: no change.
    _report(host_id, {0: (3, 3100), 1: (0, 0)})
    _report(host_id, {}, unavailable=True)
    assert [e["event_type"] for e in _events(gpu)] == [STARTED]

    _report(host_id, {0: (0, 0), 1: (0, 0)})
    started, ended = _events(gpu)
    assert ended["event_type"] == ENDED and ended["data"] == {"host_id": host_id}
    # One tamper-evident chain per GPU, as every other event stream.
    assert ended["prev_hash"] == started["event_hash"]
    assert _events(other) == []


def test_an_event_commits_with_the_sync_or_not_at_all(world):
    owner = world.person()
    host_id, (gpu,) = _host(world, owner, 1)
    _report(host_id, {0: (1, 512)}, commit=False)
    assert _events(gpu) == []
    _report(host_id, {0: (1, 512)})
    assert [e["event_type"] for e in _events(gpu)] == [STARTED]


def test_the_owner_sees_when_the_host_used_a_gpu_and_for_how_long(world, client):
    owner = world.person()
    host_id, (gpu,) = _host(world, owner, 1)  # in the tray: the owner's only
    _report(host_id, {0: (2, 2900)})
    _report(host_id, {0: (0, 0)})
    _backdate(gpu, STARTED, 2 * 3600)

    items = _host_items(_feed(client, owner["handle"], owner))
    assert [i["kind"] for i in items] == ["host_done", "host_using"]  # newest first
    done, using = items
    assert done["params"] == {"hours": 2.0}
    assert using["params"] == {}
    for item in items:
        assert set(item) == ITEM_KEYS
        assert item["gpu_device_id"] == gpu
        assert item["mine"] is False and item["owner_only"] is False
    # A time and a length: the process count and memory never leave the event.
    # Ids and times are left out of the search: a random id or a timestamp's
    # microseconds can contain "2900" by chance.
    text = repr(
        [{k: v for k, v in i.items() if k not in ("id", "at", "gpu_device_id")} for i in items]
    )
    assert "2900" not in text and "processes" not in text and "vram" not in text


def test_use_that_has_not_ended_shows_only_its_start(world, client):
    owner = world.person()
    host_id, (gpu,) = _host(world, owner, 1)
    world.rack(owner, {0: gpu})
    _report(host_id, {0: (1, 700)})
    items = _host_items(_feed(client, owner["handle"]))
    assert [(i["kind"], i["gpu_device_id"]) for i in items] == [("host_using", gpu)]


def test_a_visitor_sees_the_hosts_use_only_of_racked_gpus(world, client):
    owner, visitor = world.person(), world.person()
    host_id, (racked, tray) = _host(world, owner, 2)
    world.rack(owner, {0: racked})
    _report(host_id, {0: (1, 700), 1: (1, 700)})
    _report(host_id, {0: (0, 0), 1: (0, 0)})

    for viewer in (None, visitor):
        items = _host_items(_feed(client, owner["handle"], viewer))
        assert {i["gpu_device_id"] for i in items} == {racked}
        assert sorted(i["kind"] for i in items) == ["host_done", "host_using"]
    owners = _host_items(_feed(client, owner["handle"], owner))
    assert {i["gpu_device_id"] for i in owners} == {racked, tray}

    # One card's history holds only that card's use.
    one = _host_items(_feed(client, owner["handle"], owner, gpu=tray))
    assert {i["gpu_device_id"] for i in one} == {tray} and len(one) == 2


def test_an_end_whose_start_is_out_of_the_window_has_no_length():
    import pod

    class Rows:
        def __init__(self, rows):
            self.rows = rows

        def execute(self, sql, params):
            assert params["n"] == pod.ACTIVITY_LIMIT * 2

        def fetchall(self):
            return self.rows

    rows = [
        {"event_id": "b", "gpu": "g1", "event_type": ENDED, "timestamp": 2000.0},
        {"event_id": "c", "gpu": "g1", "event_type": STARTED, "timestamp": 3000.0},
        {"event_id": "d", "gpu": "g1", "event_type": ENDED, "timestamp": 3000.0 + 90 * 60},
    ]
    seen = []
    pod._host_use_items(
        Rows(rows), ["g1"], lambda at, kind, **kw: seen.append((at, kind, kw.get("params")))
    )
    assert seen == [
        (2000.0, "host_done", None),  # its start is older than the window: no length
        (3000.0, "host_using", None),
        (3000.0 + 90 * 60, "host_done", {"hours": 1.5}),
    ]
