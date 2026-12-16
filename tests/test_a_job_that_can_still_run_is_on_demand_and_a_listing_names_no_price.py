"""A job that can still run is on demand, and a marketplace listing names no price.

Xcelsior sells on-demand rentals only, at one published rate per GPU model.
The jobs table refuses any other pricing mode on a job that can still run,
and the job writer refuses it first with the plain refusal a launch gets. A
finished job keeps the mode it ran under: its record is history, and nothing
rewrites it. Migration 207 refuses to run while an unfinished job carries
``reserved``, and takes the asking price a host once typed in out of every
stored listing.
"""

from __future__ import annotations

import importlib.util
import json
import os
import uuid
from pathlib import Path

import pytest
from sqlalchemy import NullPool, create_engine, text
from sqlalchemy.exc import IntegrityError

from control_plane.contracts import FINISHED_JOB_STATUSES, PRICING_MODE_REFUSED
from db import DatabaseOps, _get_pg_pool

pytestmark = pytest.mark.needs_db

MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "api"
    / "migrations"
    / "versions"
    / "207_a_job_that_can_run_is_on_demand_and_a_listing_names_no_price.py"
)


def _migration():
    spec = importlib.util.spec_from_file_location("migration_207", MIGRATION)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def rolled_back():
    """A SQLAlchemy connection whose work is rolled back, as the migration's units take."""
    dsn = os.environ.get("XCELSIOR_POSTGRES_DSN", "")
    if not dsn:
        pytest.skip("no PostgreSQL DSN in the environment")
    url = dsn.replace("postgresql+psycopg://", "postgresql://", 1)
    engine = create_engine(
        url.replace("postgresql://", "postgresql+psycopg://", 1), poolclass=NullPool
    )
    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            yield connection
        finally:
            transaction.rollback()
    engine.dispose()


def _insert_job(conn, job_id: str, status: str, mode: str) -> None:
    conn.execute(
        text(
            "INSERT INTO jobs (job_id, status, priority, submitted_at, payload, owner_id,"
            " phase, desired_state, effective_priority, pricing_mode, queued_at)"
            " VALUES (:job_id, :status, 0, extract(epoch from now()), '{}'::jsonb,"
            " 'pm-owner', :phase, 'stopped', 0, :mode, now())"
        ),
        {
            "job_id": job_id,
            "status": status,
            "phase": "pending" if status == "queued" else "succeeded",
            "mode": mode,
        },
    )


def _job_id() -> str:
    return "pm-" + uuid.uuid4().hex[:12]


def test_the_jobs_table_refuses_a_reserved_job_that_can_still_run(rolled_back):
    with pytest.raises(IntegrityError) as refused:
        _insert_job(rolled_back, _job_id(), "queued", "reserved")
    assert "jobs_pricing_mode_check" in str(refused.value)


def test_a_finished_job_keeps_the_mode_it_ran_under(rolled_back):
    job_id = _job_id()
    _insert_job(rolled_back, job_id, "completed", "reserved")
    assert (
        rolled_back.execute(
            text("SELECT pricing_mode FROM jobs WHERE job_id = :j"), {"j": job_id}
        ).scalar_one()
        == "reserved"
    )
    assert "completed" in FINISHED_JOB_STATUSES


def test_the_job_writer_refuses_a_reserved_job_with_the_launch_refusal():
    with _get_pg_pool().connection() as conn:
        with pytest.raises(ValueError) as refused:
            DatabaseOps.upsert_job(
                conn,
                {"job_id": _job_id(), "status": "queued", "pricing_mode": "reserved"},
                backend="postgres",
            )
    assert str(refused.value) == PRICING_MODE_REFUSED


def test_saving_a_finished_reserved_job_again_keeps_its_record():
    job_id = _job_id()
    with _get_pg_pool().connection() as conn:
        try:
            conn.execute(
                "INSERT INTO jobs (job_id, status, priority, submitted_at, payload, owner_id,"
                " phase, desired_state, effective_priority, pricing_mode)"
                " VALUES (%s, 'completed', 0, extract(epoch from now()), '{}'::jsonb,"
                " 'pm-owner', 'succeeded', 'stopped', 0, 'reserved')",
                (job_id,),
            )
            job = DatabaseOps.get_job(conn, job_id, backend="postgres")
            assert job["pricing_mode"] == "reserved"
            job["note"] = "read and saved again"
            DatabaseOps.upsert_job(conn, job, backend="postgres")
            row = conn.execute(
                "SELECT pricing_mode, payload->>'note' FROM jobs WHERE job_id = %s", (job_id,)
            ).fetchone()
        finally:
            conn.execute("DELETE FROM jobs WHERE job_id = %s", (job_id,))
    assert tuple(row) == ("reserved", "read and saved again")


def test_migration_207_refuses_while_an_unfinished_job_carries_reserved(rolled_back):
    job_id = _job_id()
    rolled_back.execute(text("ALTER TABLE jobs DROP CONSTRAINT jobs_pricing_mode_check"))
    _insert_job(rolled_back, job_id, "queued", "reserved")
    with pytest.raises(
        RuntimeError, match=f"Migration 207 refuses to run: .*{job_id} \\(queued\\)"
    ):
        _migration()._jobs(rolled_back)


def test_migration_207_takes_the_asking_price_out_of_every_stored_listing(rolled_back):
    namespace = f"/tmp/{uuid.uuid4().hex}/marketplace.json"
    stored = [
        {"host_id": "a", "gpu_model": "RTX 4090", "vram_gb": 24, "price_per_hour": 0.3},
        {"host_id": "b", "gpu_model": "RTX 3060", "vram_gb": 12, "description": "quiet"},
    ]
    rolled_back.execute(
        text("INSERT INTO state (namespace, payload) VALUES (:n, CAST(:p AS jsonb))"),
        {"n": namespace, "p": json.dumps(stored)},
    )
    migration = _migration()
    migration._listings(rolled_back)
    migration._listings(rolled_back)  # idempotent: a re-run changes nothing
    listings = rolled_back.execute(
        text("SELECT payload FROM state WHERE namespace = :n"), {"n": namespace}
    ).scalar_one()
    assert listings == [
        {"host_id": "a", "gpu_model": "RTX 4090", "vram_gb": 24},
        {"host_id": "b", "gpu_model": "RTX 3060", "vram_gb": 12, "description": "quiet"},
    ]
