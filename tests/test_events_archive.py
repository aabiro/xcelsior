"""Track B B4.2 — the event archive/retention path works and reads real columns.

The archive was dead code: it queried `created_at` / `chain_hash` on the live
`events` table, which has `timestamp` / `event_hash`. This proves the corrected
retention path actually moves rows to cold storage (preserving the chain hash),
and a static guard fails if the archive query ever references a column the live
`events` table does not have again (DA§2.2).
"""

from __future__ import annotations

import inspect
import json
import re
import time
import uuid

import pytest

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _c:
        _c.execute("SELECT to_regclass('events_archive')").fetchone()
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"no pg pool: {_e}")
    _pool = None

from events import Event, EventSnapshotManager, EventStore

_LIVE_EVENTS_COLUMNS = {
    "event_id",
    "event_type",
    "entity_type",
    "entity_id",
    "timestamp",
    "actor",
    "data",
    "metadata",
    "prev_hash",
    "event_hash",
}


def _insert_event(conn, *, event_id: str, ts: float, event_hash: str) -> None:
    conn.execute(
        """INSERT INTO events (event_id, event_type, entity_type, entity_id,
                               timestamp, actor, data, metadata, prev_hash, event_hash)
           VALUES (%s, 'job.v1.created', 'job', %s, %s, 'tester',
                   '{}'::jsonb, '{}'::jsonb, '', %s)""",
        (event_id, event_id, ts, event_hash),
    )


@pytest.fixture
def scratch():
    made = {"events": []}
    yield made
    if _pool is None:
        return
    with _pool.connection() as conn:
        for eid in made["events"]:
            conn.execute("DELETE FROM events_archive WHERE event_id=%s", (eid,))
            conn.execute("DELETE FROM events WHERE event_id=%s", (eid,))
        conn.commit()


def test_archive_moves_old_events_and_preserves_chain_hash(scratch):
    now = time.time()
    old_id = f"ev-old-{uuid.uuid4().hex[:8]}"
    fresh_id = f"ev-new-{uuid.uuid4().hex[:8]}"
    scratch["events"] += [old_id, fresh_id]
    with _pool.connection() as conn:
        _insert_event(conn, event_id=old_id, ts=now - 200 * 86400, event_hash="chainhash_old")
        _insert_event(conn, event_id=fresh_id, ts=now, event_hash="chainhash_fresh")
        conn.commit()

    moved = EventSnapshotManager().archive_old_events(max_age_days=90)
    assert moved >= 1

    with _pool.connection() as conn:
        # Old event left the hot table …
        assert (
            conn.execute("SELECT count(*) FROM events WHERE event_id=%s", (old_id,)).fetchone()[0]
            == 0
        )
        # … and arrived in cold storage with its chain hash preserved.
        arch = conn.execute(
            "SELECT chain_hash FROM events_archive WHERE event_id=%s", (old_id,)
        ).fetchone()
        assert arch is not None and arch[0] == "chainhash_old"
        # The fresh event is untouched.
        assert (
            conn.execute("SELECT count(*) FROM events WHERE event_id=%s", (fresh_id,)).fetchone()[0]
            == 1
        )
        assert (
            conn.execute(
                "SELECT count(*) FROM events_archive WHERE event_id=%s", (fresh_id,)
            ).fetchone()[0]
            == 0
        )


def test_archive_query_references_only_live_events_columns():
    """Static guard: the archive path must not read a column `events` lacks.

    Extracts the column tokens the archive selects/filters against `events` and
    asserts each is a real `events` column — so the `created_at`/`chain_hash`
    regression cannot silently return.
    """
    src = inspect.getsource(EventSnapshotManager.archive_old_events)
    # The SELECT … FROM events and WHERE clause against the hot table.
    forbidden = {"created_at", "chain_hash"}  # live-events columns these are NOT
    # `chain_hash` and `created_at` are legitimate on events_archive (the INSERT
    # target), so only flag them where the query reads FROM/WHERE `events`.
    select_from_events = re.search(r"FROM\s+events\b(.*?)RETURNING", src, re.S | re.I)
    where_events = re.findall(r"(?:FROM|DELETE FROM)\s+events\b[^%]*?WHERE\s+(\w+)", src, re.I)
    read_region = select_from_events.group(1) if select_from_events else ""
    for col in forbidden:
        assert col not in read_region, f"archive reads `{col}` from events (not a live column)"
    for col in where_events:
        assert col in _LIVE_EVENTS_COLUMNS, f"archive filters events on `{col}` (not a live column)"


def _linked_event(*, entity_id: str, prev_hash: str, timestamp: float, n: int) -> Event:
    evt = Event(
        event_id=f"ev-chain-{entity_id}-{n}-{uuid.uuid4().hex[:8]}",
        event_type="host.v1.heartbeat",
        entity_type="host",
        entity_id=entity_id,
        timestamp=timestamp,
        actor="tester",
        data={"n": n},
        metadata={"source": "archive-chain"},
        prev_hash=prev_hash,
    )
    evt.event_hash = evt.compute_hash()
    return evt


def _insert_linked(conn, evt: Event) -> None:
    conn.execute(
        """INSERT INTO events (event_id, event_type, entity_type, entity_id,
                               timestamp, actor, data, metadata, prev_hash, event_hash)
           VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s)""",
        (
            evt.event_id,
            evt.event_type,
            evt.entity_type,
            evt.entity_id,
            evt.timestamp,
            evt.actor,
            json.dumps(evt.data),
            json.dumps(evt.metadata),
            evt.prev_hash,
            evt.event_hash,
        ),
    )


def _host_stream(scratch, *, fresh: bool) -> tuple[str, list[Event]]:
    """Two events older than 90 days, and one current event when ``fresh``."""
    entity_id = f"host-archive-{uuid.uuid4().hex[:12]}"
    old = time.time() - 200 * 86400
    prev = ""
    events = []
    for n, ts in enumerate((old, old + 1)):
        evt = _linked_event(entity_id=entity_id, prev_hash=prev, timestamp=ts, n=n)
        events.append(evt)
        prev = evt.event_hash
    if fresh:
        evt = _linked_event(entity_id=entity_id, prev_hash=prev, timestamp=time.time(), n=2)
        events.append(evt)
    scratch["events"] += [evt.event_id for evt in events]
    with _pool.connection() as conn:
        for evt in events:
            _insert_linked(conn, evt)
        conn.commit()
    return entity_id, events


def test_archive_then_verify_passes_on_untouched_data(scratch):
    entity_id, _events = _host_stream(scratch, fresh=True)
    moved = EventSnapshotManager().archive_old_events(max_age_days=90)
    assert moved >= 1
    result = EventStore().verify_chain(entity_type="host", entity_id=entity_id)
    assert result["valid"] is True, result
    assert result["events_checked"] == 3


def test_changing_an_archived_event_fails_verification(scratch):
    entity_id, events = _host_stream(scratch, fresh=True)
    EventSnapshotManager().archive_old_events(max_age_days=90)
    with _pool.connection() as conn:
        conn.execute(
            "UPDATE events_archive SET data = %s::jsonb WHERE event_id = %s",
            ('{"n": 999}', events[0].event_id),
        )
        conn.commit()
    result = EventStore().verify_chain(entity_type="host", entity_id=entity_id)
    assert result["valid"] is False
    assert result["broken_at"] == events[0].event_id


def test_changing_a_live_event_fails_verification_after_archive(scratch):
    entity_id, events = _host_stream(scratch, fresh=True)
    EventSnapshotManager().archive_old_events(max_age_days=90)
    live = events[-1]
    with _pool.connection() as conn:
        conn.execute(
            "UPDATE events SET data = %s::jsonb WHERE event_id = %s",
            ('{"n": 999}', live.event_id),
        )
        conn.commit()
    result = EventStore().verify_chain(entity_type="host", entity_id=entity_id)
    assert result["valid"] is False
    assert result["broken_at"] == live.event_id


def test_a_new_event_after_the_stream_was_archived_continues_the_chain(scratch):
    entity_id, events = _host_stream(scratch, fresh=False)
    moved = EventSnapshotManager().archive_old_events(max_age_days=90)
    assert moved >= 2
    with _pool.connection() as conn:
        assert (
            conn.execute(
                "SELECT count(*) FROM events WHERE entity_id = %s", (entity_id,)
            ).fetchone()[0]
            == 0
        )
    appended = EventStore().append(
        Event(event_type="host.v1.heartbeat", entity_type="host", entity_id=entity_id)
    )
    scratch["events"].append(appended.event_id)
    assert appended.prev_hash == events[-1].event_hash
    result = EventStore().verify_chain(entity_type="host", entity_id=entity_id)
    assert result["valid"] is True, result
    assert result["events_checked"] == 3
