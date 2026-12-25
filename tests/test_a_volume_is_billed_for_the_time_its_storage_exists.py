"""A volume is billed from when its storage is made until it is deleted: no more, and no less.

Found on 25 December 2026:

* A volume whose storage could not be made, and was made days later by a
  retry, was billed from the first failed attempt.
* Deleting a volume ended its billing at the last tick. The time since then,
  weeks when its owner's wallet was held for something else, was never billed.
  A stopped instance's disk has always been billed to its end.
"""

from __future__ import annotations

import time
import uuid

import pytest

import volumes
from billing import VOLUME_LAST_SLICE_SINCE, get_billing_engine
from db import _get_pg_pool

DAY = 86_400
SIZE_GB = 100


def _sql(query: str, *args):
    with _get_pg_pool().connection() as conn:
        cur = conn.execute(query, args)
        return cur.fetchall() if cur.description else []


def _cycles(volume_id: str) -> list[tuple]:
    return _sql(
        """SELECT period_start, period_end, amount_micros, status FROM billing_cycles
            WHERE job_id = %s ORDER BY period_start""",
        volume_id,
    )


@pytest.fixture
def storage(monkeypatch):
    """The volume engine with its file server replaced; ``storage.up`` says whether it answers."""
    engine = volumes.VolumeEngine()
    engine.up = True
    engine.while_making = lambda: None

    def make(*_args, **_kwargs) -> bool:
        engine.while_making()
        return engine.up

    monkeypatch.setattr(engine, "_provision_volume_storage", make)
    monkeypatch.setattr(engine, "_destroy_volume_storage", lambda *a, **kw: engine.up)
    monkeypatch.setattr(engine, "_emit_event", lambda *a, **kw: None)
    return engine


@pytest.fixture(autouse=True)
def one_storage_rate(monkeypatch):
    """One rate all along. A charge is split at a publish that changed the rate, and another
    test file may have published one in this database minutes ago."""

    def steady(_conn, _start: float, end: float) -> tuple[int, float]:
        return volumes.storage_rate_micros(), end

    monkeypatch.setattr(volumes, "storage_rate_over", steady)


@pytest.fixture
def owner():
    customer = f"vol-life-{uuid.uuid4().hex[:10]}"
    get_billing_engine().deposit(customer, 50)
    yield customer
    _sql(
        "DELETE FROM billing_cycles WHERE job_id IN"
        " (SELECT volume_id FROM volumes WHERE owner_id = %s)",
        customer,
    )
    _sql("DELETE FROM volumes WHERE owner_id = %s", customer)


def _billed_until(storage, owner: str, ago_s: float) -> str:
    """A volume two days old whose last slice ended ``ago_s`` seconds ago."""
    volume_id = storage.create_volume(owner, "data", SIZE_GB)["volume_id"]
    _sql(
        "UPDATE volumes SET created_at = %s WHERE volume_id = %s", time.time() - 2 * DAY, volume_id
    )
    get_billing_engine().auto_billing_cycle()
    _sql(
        "UPDATE billing_cycles SET period_end = %s WHERE job_id = %s",
        time.time() - ago_s,
        volume_id,
    )
    assert len(_cycles(volume_id)) == 1
    return volume_id


def test_a_volume_made_by_a_later_retry_is_not_billed_for_the_time_before_it(storage, owner):
    storage.up = False
    volume_id = storage.create_volume(owner, "data", SIZE_GB)["volume_id"]
    _sql(
        "UPDATE volumes SET created_at = %s WHERE volume_id = %s", time.time() - 3 * DAY, volume_id
    )

    storage.up = True
    during: list[str] = []

    def swept() -> None:
        """The sweep of volumes stuck in provisioning runs while the retry makes this one."""
        storage.cleanup_stale_volumes()
        during.extend(
            row[0] for row in _sql("SELECT status FROM volumes WHERE volume_id = %s", volume_id)
        )

    storage.while_making = swept
    retried_at = time.time()
    storage.retry_provision(volume_id, owner)
    assert during == ["provisioning"], "the retry was swept as a volume stuck for three days"

    get_billing_engine().auto_billing_cycle()
    assert all(start >= retried_at for start, *_rest in _cycles(volume_id))
    assert get_billing_engine().get_wallet(owner)["balance_cad"] == 50


def test_a_volume_made_again_after_a_stuck_deletion_is_not_billed_for_the_time_between(
    storage, owner
):
    volume_id = _billed_until(storage, owner, ago_s=DAY)
    _sql(
        "UPDATE volumes SET status = 'error', deleted_at = %s WHERE volume_id = %s",
        time.time() - DAY,
        volume_id,
    )
    retried_at = time.time()
    storage.retry_provision(volume_id, owner)
    get_billing_engine().auto_billing_cycle()
    assert all(start >= retried_at for start, *_rest in _cycles(volume_id)[1:])
    assert _sql("SELECT deleted_at FROM volumes WHERE volume_id = %s", volume_id) == [(0,)]


def test_a_deleted_volume_is_billed_to_its_deletion_once(storage, owner):
    volume_id = _billed_until(storage, owner, ago_s=1_800)
    cursor = _cycles(volume_id)[0][1]
    storage.delete_volume(volume_id, owner)
    [(deleted_at,)] = _sql("SELECT deleted_at FROM volumes WHERE volume_id = %s", volume_id)

    engine = get_billing_engine()
    engine.auto_billing_cycle()
    engine.auto_billing_cycle()
    _first, *last = _cycles(volume_id)
    assert [(c[0], c[1], c[3]) for c in last] == [(cursor, deleted_at, "charged")]
    assert last[0][2] > 0


def test_the_last_minute_of_a_deleted_volume_is_billed_whatever_its_length(storage, owner):
    volume_id = _billed_until(storage, owner, ago_s=20)
    storage.delete_volume(volume_id, owner)
    get_billing_engine().auto_billing_cycle()
    assert len(_cycles(volume_id)) == 2


def test_a_deletion_that_fails_leaves_billing_as_it_was(storage, owner):
    volume_id = _billed_until(storage, owner, ago_s=1_800)
    cursor = _cycles(volume_id)[0][1]
    storage.up = False
    with pytest.raises(RuntimeError):
        storage.delete_volume(volume_id, owner)
    tried_at = time.time()
    get_billing_engine().auto_billing_cycle()
    [_first, second] = _cycles(volume_id)
    assert second[0] == cursor and second[1] >= tried_at


def test_a_volume_whose_storage_was_never_made_is_never_billed(storage, owner):
    storage.up = False
    volume_id = storage.create_volume(owner, "data", SIZE_GB)["volume_id"]
    _sql(
        "UPDATE volumes SET created_at = %s WHERE volume_id = %s", time.time() - 3 * DAY, volume_id
    )
    storage.up = True
    storage.delete_volume(volume_id, owner)
    get_billing_engine().auto_billing_cycle()
    assert _cycles(volume_id) == []


def test_a_volume_deleted_before_last_slices_were_billed_is_left_alone(storage, owner):
    """Nobody is charged now for a volume they deleted before this rule."""
    volume_id = _billed_until(storage, owner, ago_s=1_800)
    storage.delete_volume(volume_id, owner)
    before = VOLUME_LAST_SLICE_SINCE - 1
    _sql("UPDATE volumes SET deleted_at = %s WHERE volume_id = %s", before, volume_id)
    _sql("UPDATE billing_cycles SET period_end = %s WHERE job_id = %s", before - 1_800, volume_id)
    get_billing_engine().auto_billing_cycle()
    assert len(_cycles(volume_id)) == 1
