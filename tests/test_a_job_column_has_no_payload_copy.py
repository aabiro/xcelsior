"""174 strips the job payload's copies of its columns, and its downgrade restores them.

`jobs.priority`, `submitted_at`, `pricing_mode` and `wallet_hold_id` are
columns, and every reader lays them over the payload. The payload's copies were
kept for the release that still read them; 174 removes them in batches, leaves
every other payload key alone, and drops `receipt_shares.owner_id`, which
copied the job's owner.
"""

from __future__ import annotations

import pytest

from tests.test_from_empty_bootstrap import empty_db  # noqa: F401
from tests.test_migration_from_production_snapshot import _alembic, _connect

COPIES = ("priority", "submitted_at", "pricing_mode", "wallet_hold_id")

#: More than one 500-row batch, so the loop and its exit are exercised.
MANY = 1201


@pytest.fixture
def at_173(empty_db):
    _alembic(empty_db, "upgrade", "173")
    with _connect(empty_db) as conn:
        conn.execute(
            "INSERT INTO jobs(job_id,status,phase,desired_state,owner_id,priority,submitted_at,"
            "pricing_mode,payload)"
            " VALUES('spot-job','completed','succeeded','stopped','owner-a',7,100,'spot',"
            ' \'{"name":"a","priority":0,"submitted_at":5,"pricing_mode":"on_demand",'
            ' "wallet_hold_id":null}\')'
        )
        conn.execute(
            "INSERT INTO jobs(job_id,status,phase,desired_state,priority,submitted_at,payload)"
            " VALUES('plain-job','completed','succeeded','stopped',0,1,'{\"name\":\"b\"}')"
        )
        conn.execute(
            "INSERT INTO jobs(job_id,status,phase,desired_state,priority,submitted_at,payload)"
            " SELECT 'bulk-' || n, 'completed', 'succeeded', 'stopped', 0, n,"
            " jsonb_build_object('priority', 0, 'submitted_at', n, 'n', n)"
            " FROM generate_series(1, %s) n",
            (MANY,),
        )
        conn.execute(
            "INSERT INTO receipt_shares(job_id,owner_id,shared_by,source)"
            " VALUES('spot-job','owner-a','owner-a','customer')"
        )
    return empty_db


def _payload(conn, job_id):
    return conn.execute("SELECT payload FROM jobs WHERE job_id = %s", (job_id,)).fetchone()[0]


def _share_columns(conn):
    rows = conn.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name = 'receipt_shares'"
    ).fetchall()
    return {name for (name,) in rows}


def test_174_strips_the_copies_and_its_downgrade_writes_them_back(at_173):
    _alembic(at_173, "upgrade", "174")
    with _connect(at_173) as conn:
        left = conn.execute(
            "SELECT count(*) FROM jobs WHERE payload ?| %s", (list(COPIES),)
        ).fetchone()[0]
        assert left == 0
        assert _payload(conn, "spot-job") == {"name": "a"}
        assert _payload(conn, "plain-job") == {"name": "b"}
        assert _payload(conn, "bulk-17") == {"n": 17}
        assert "owner_id" not in _share_columns(conn)
        # The columns are untouched.
        assert conn.execute(
            "SELECT priority, submitted_at, pricing_mode FROM jobs WHERE job_id = 'spot-job'"
        ).fetchone() == (7, 100, "spot")

    _alembic(at_173, "downgrade", "173")
    with _connect(at_173) as conn:
        assert _payload(conn, "spot-job") == {
            "name": "a",
            "priority": 7,
            "submitted_at": 100,
            "pricing_mode": "spot",
        }
        assert _payload(conn, "bulk-17") == {
            "n": 17,
            "priority": 0,
            "submitted_at": 17,
            "pricing_mode": "on_demand",
        }
        missing = conn.execute(
            "SELECT count(*) FROM jobs"
            " WHERE NOT payload ?& ARRAY['priority','submitted_at','pricing_mode']"
        ).fetchone()[0]
        assert missing == 0
        assert conn.execute("SELECT owner_id FROM receipt_shares").fetchall() == [("owner-a",)]
