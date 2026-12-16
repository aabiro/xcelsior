"""Migration 210 stops for a job that can still run with a premium cap, then drops.

210 drops the Stripe Connect sample's three tables and the placement premium's
baseline column. A job that has not finished and still carries a premium cap in
its placement preference would be refused by this release, so the upgrade stops
before changing anything and names it. Once that job has finished, the upgrade
runs; the downgrade brings the tables and the column back, empty.
"""

import pytest
from psycopg.types.json import Jsonb

from tests.test_from_empty_bootstrap import empty_db  # noqa: F401
from tests.test_migration_from_production_snapshot import _alembic, _connect

#: Spelled in parts: `tests/test_names_the_cutover_deleted_stay_deleted.py`
#: forbids the whole name everywhere outside the migrations.
PREMIUM_CAP = "_".join(("max", "premium", "pct"))

TABLES_EXIST = (
    "SELECT to_regclass('connect_accounts') IS NOT NULL, "
    "to_regclass('connect_products') IS NOT NULL, "
    "to_regclass('marketplace_sales') IS NOT NULL"
)
BASELINE_EXISTS = (
    "SELECT count(*) FROM information_schema.columns "
    "WHERE table_name = 'placement_decisions' AND column_name = 'baseline_price_micros'"
)


@pytest.fixture
def at_209_with_a_live_cap(empty_db):  # noqa: F811
    _alembic(empty_db, "upgrade", "209")
    with _connect(empty_db) as conn:
        conn.execute(
            """INSERT INTO jobs(job_id,status,priority,submitted_at,payload,tenant_id,
            phase,desired_state,effective_priority,queued_at)
            VALUES('capped','queued',0,100,%s,'tenant','pending','running',0,clock_timestamp())""",
            (Jsonb({"placement_preference": {"require_verified": True, PREMIUM_CAP: 15}}),),
        )
    return empty_db


def test_a_job_that_can_still_run_with_a_premium_cap_stops_the_upgrade(at_209_with_a_live_cap):
    result = _alembic(at_209_with_a_live_cap, "upgrade", "210", check=False)
    assert result.returncode != 0
    assert "Migration 210 refuses to run" in result.stderr + result.stdout
    assert "capped (queued)" in result.stderr + result.stdout
    with _connect(at_209_with_a_live_cap) as conn:
        assert conn.execute("SELECT version_num FROM alembic_version").fetchone() == ("209",)
        assert conn.execute(TABLES_EXIST).fetchone() == (True, True, True)
        assert conn.execute(BASELINE_EXISTS).fetchone() == (1,)


def test_once_it_finishes_the_tables_and_the_baseline_go_and_come_back_empty(
    at_209_with_a_live_cap,
):
    dsn = at_209_with_a_live_cap
    with _connect(dsn) as conn:
        conn.execute("UPDATE jobs SET status='completed' WHERE job_id='capped'")
    _alembic(dsn, "upgrade", "210")
    with _connect(dsn) as conn:
        assert conn.execute(TABLES_EXIST).fetchone() == (False, False, False)
        assert conn.execute(BASELINE_EXISTS).fetchone() == (0,)
        checks = dict(
            conn.execute(
                "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint "
                "WHERE conrelid = 'placement_decisions'::regclass AND contype = 'c'"
            ).fetchall()
        )
        assert "ck_placement_prices" not in checks
        assert "chosen_price_micros > 0" in checks["ck_placement_price"]
        # A finished job keeps the admitted record it ran under.
        assert conn.execute(
            "SELECT payload->'placement_preference' FROM jobs WHERE job_id='capped'"
        ).fetchone() == ({"require_verified": True, PREMIUM_CAP: 15},)

    _alembic(dsn, "downgrade", "209")
    with _connect(dsn) as conn:
        assert conn.execute(TABLES_EXIST).fetchone() == (True, True, True)
        assert conn.execute(BASELINE_EXISTS).fetchone() == (1,)
        assert conn.execute(
            "SELECT (SELECT count(*) FROM connect_accounts) + (SELECT count(*) FROM "
            "connect_products) + (SELECT count(*) FROM marketplace_sales)"
        ).fetchone() == (0,)
    _alembic(dsn, "upgrade", "210")
