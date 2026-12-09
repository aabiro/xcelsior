"""A host without an owner is refused on insert; an existing row stays writable.

Migration 185's ``hosts_require_owner`` trigger refuses a new ``hosts`` row
with no ``owner_user_id`` (SQLSTATE 23514, ``ck_hosts_owner_user_id``). A row
the backfill left without an owner is still updated and upserted: heartbeats
and the release serving beside this one during a deploy keep working.
"""

import time
import uuid

import psycopg
import pytest
from psycopg.types.json import Jsonb

from tests._db_helpers import HOST_OWNER, postgres_is_reachable

pytestmark = pytest.mark.skipif(not postgres_is_reachable(), reason="needs PostgreSQL")


def _conn():
    from db import _get_pg_pool

    return _get_pg_pool().connection()


def test_inserting_a_host_without_an_owner_is_refused():
    host_id = f"no-owner-{uuid.uuid4().hex[:8]}"
    with _conn() as conn:
        with pytest.raises(psycopg.errors.CheckViolation) as refused:
            conn.execute(
                "INSERT INTO hosts (host_id, status, registered_at, payload)"
                " VALUES (%s, 'active', %s, '{}')",
                (host_id, time.time()),
            )
        conn.rollback()
        assert refused.value.diag.constraint_name == "ck_hosts_owner_user_id"
        assert conn.execute("SELECT 1 FROM hosts WHERE host_id = %s", (host_id,)).fetchone() is None


def test_registering_a_new_host_with_no_account_raises_and_writes_nothing():
    import scheduler
    from ownership import HostOwnerRequired

    host_id = f"no-owner-reg-{uuid.uuid4().hex[:8]}"
    with pytest.raises(HostOwnerRequired):
        scheduler.register_host(host_id, "127.0.0.1", "RTX 4090", 24, 24)
    with _conn() as conn:
        assert conn.execute("SELECT 1 FROM hosts WHERE host_id = %s", (host_id,)).fetchone() is None


def test_a_host_left_without_an_owner_is_still_updated_and_upserted():
    """The rows the backfill could not resolve are written by heartbeats, not refused."""
    from db import DatabaseOps

    host_id = f"orphan-{uuid.uuid4().hex[:8]}"
    with _conn() as conn:
        conn.execute(
            "INSERT INTO hosts (host_id, status, registered_at, payload, owner_user_id)"
            " VALUES (%s, 'active', %s, '{}', %s)",
            (host_id, time.time(), HOST_OWNER),
        )
        conn.execute("UPDATE hosts SET owner_user_id = NULL WHERE host_id = %s", (host_id,))
        conn.execute("UPDATE hosts SET status = 'dead' WHERE host_id = %s", (host_id,))
        DatabaseOps.upsert_host(
            conn,
            {"host_id": host_id, "status": "active", "gpu_model": "RTX 4090"},
            backend="postgres",
        )
        row = conn.execute(
            "SELECT status, owner_user_id, payload FROM hosts WHERE host_id = %s", (host_id,)
        ).fetchone()
    assert row[0] == "active"
    assert row[1] is None
    assert row[2]["gpu_model"] == "RTX 4090"


def test_an_upsert_never_changes_the_owner_of_an_existing_host():
    from db import DatabaseOps

    host_id = f"owned-{uuid.uuid4().hex[:8]}"
    with _conn() as conn:
        conn.execute(
            "INSERT INTO hosts (host_id, status, registered_at, payload, owner_user_id)"
            " VALUES (%s, 'active', %s, %s, %s)",
            (host_id, time.time(), Jsonb({}), HOST_OWNER),
        )
        conn.execute("UPDATE hosts SET owner_user_id = NULL WHERE host_id = %s", (host_id,))
        DatabaseOps.upsert_host(
            conn,
            {"host_id": host_id, "status": "active", "owner_user_id": HOST_OWNER},
            backend="postgres",
        )
        owner = conn.execute(
            "SELECT owner_user_id FROM hosts WHERE host_id = %s", (host_id,)
        ).fetchone()[0]
    assert owner is None, "an ownerless row gets its owner from an operator, not a writer"
