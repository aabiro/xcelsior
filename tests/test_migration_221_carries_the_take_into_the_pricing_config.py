"""Migration 221 carries the deployment's take into every pricing config, or refuses and changes nothing.

Before 221 every run was taken ``XCELSIOR_PLATFORM_CUT`` (20% when unset). 221
makes the take a setting in ``pricing_configs`` and seeds every existing
config with the take the deployment runs with: the flat take, the switch off,
and that same take on every ladder level, so nothing anyone is paid changes.
A value the config would refuse stops the upgrade before anything is written.
Runs placed before 221 keep an empty switch and level. Driven on a throwaway
database through the shipped Alembic path: upgraded to 220, written to,
upgraded, read back, downgraded and upgraded again.
"""

from __future__ import annotations

import uuid

import psycopg
import pytest

from tests.test_from_empty_bootstrap import empty_db  # noqa: F401
from tests.test_migration_from_production_snapshot import _alembic

LEVELS = ("operator", "veteran", "elite", "zenith")
COLUMNS = ("take_rate_bp", "take_ladder_on", "take_ladder_json")


def _version(conn) -> str:
    return conn.execute("SELECT version_num FROM alembic_version").fetchone()[0]


def _columns(conn, table: str, names) -> dict:
    """``{column: default}`` for the columns of ``names`` that ``table`` has."""
    return dict(
        conn.execute(
            "SELECT column_name, column_default FROM information_schema.columns"
            " WHERE table_name = %s AND column_name = ANY(%s)",
            (table, list(names)),
        ).fetchall()
    )


def _run_at_220(conn) -> str:
    """A run placed before 221: a job and an attempt with 213's take and no switch or level."""
    job_id, attempt_id = f"job-221-{uuid.uuid4().hex[:8]}", str(uuid.uuid4())
    conn.execute(
        """INSERT INTO jobs (job_id, status, priority, submitted_at, payload, desired_state, phase)
           VALUES (%s, 'completed', 0, 0, '{}', 'running', 'succeeded')""",
        (job_id,),
    )
    conn.execute(
        """INSERT INTO job_attempts (attempt_id, job_id, attempt_number, status, host_id,
               fencing_token, billed_gpu_count, max_rate_micros, customer_rate_micros,
               list_rate_micros, host_rate_micros, payout_topup_micros, take_rate_bp)
           VALUES (%s, %s, 1, 'succeeded', 'h', %s, 1, 1000000, 1000000, 1000000, 850000,
                   0, 1500)""",
        (attempt_id, job_id, uuid.uuid4().int % 2**62),
    )
    return attempt_id


def test_the_upgrade_seeds_every_config_with_the_deployments_take_and_old_runs_keep_theirs(
    empty_db, monkeypatch  # noqa: F811
):
    _alembic(empty_db, "upgrade", "220")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        configs = conn.execute("SELECT count(*) FROM pricing_configs").fetchone()[0]
        assert configs >= 1
        old_run = _run_at_220(conn)

    monkeypatch.setenv("XCELSIOR_PLATFORM_CUT", "0.15")
    _alembic(empty_db, "upgrade", "221")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        rows = conn.execute(
            "SELECT take_rate_bp, take_ladder_on, take_ladder_json FROM pricing_configs"
        ).fetchall()
        assert len(rows) == configs
        assert set((bp, on) for bp, on, _ladder in rows) == {(1500, False)}
        assert all(ladder == dict.fromkeys(LEVELS, 1500) for _bp, _on, ladder in rows)
        assert _columns(conn, "pricing_configs", COLUMNS) == dict.fromkeys(
            COLUMNS
        ), "no default: a new config names its take"
        assert conn.execute(
            "SELECT take_rate_bp, take_ladder_on, take_level FROM job_attempts"
            " WHERE attempt_id = %s",
            (old_run,),
        ).fetchone() == (1500, None, None)
        assert conn.execute(
            "SELECT convalidated FROM pg_constraint WHERE conname = 'ck_job_attempts_take_terms'"
        ).fetchone() == (True,)
        with pytest.raises(psycopg.errors.CheckViolation, match="ck_job_attempts_take_terms"):
            conn.execute(
                "UPDATE job_attempts SET take_level = 'zenith' WHERE attempt_id = %s", (old_run,)
            )
        conn.execute(
            "UPDATE job_attempts SET take_ladder_on = false WHERE attempt_id = %s", (old_run,)
        )
        with pytest.raises(psycopg.errors.CheckViolation, match="written once"):
            conn.execute(
                "UPDATE job_attempts SET take_ladder_on = true WHERE attempt_id = %s", (old_run,)
            )

    _alembic(empty_db, "downgrade", "220")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        assert _version(conn) == "220"
        assert _columns(conn, "pricing_configs", COLUMNS) == {}
        assert _columns(conn, "job_attempts", ("take_ladder_on", "take_level")) == {}
        for function in (
            "pricing_take_ladder_is_valid(jsonb)",
            "job_attempt_take_written_once()",
        ):
            assert conn.execute("SELECT to_regprocedure(%s)", (function,)).fetchone() == (None,)

    monkeypatch.delenv("XCELSIOR_PLATFORM_CUT")
    _alembic(empty_db, "upgrade", "221")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        assert conn.execute(
            "SELECT DISTINCT take_rate_bp, take_ladder_json FROM pricing_configs"
        ).fetchall() == [(2000, dict.fromkeys(LEVELS, 2000))], "unset: the 20% the code shipped"


def test_a_take_the_config_refuses_stops_the_upgrade_and_changes_nothing(
    empty_db, monkeypatch  # noqa: F811
):
    _alembic(empty_db, "upgrade", "220")
    for refused in ("0", "0.0", "1", "15", "0.15%", "abc"):
        monkeypatch.setenv("XCELSIOR_PLATFORM_CUT", refused)
        result = _alembic(empty_db, "upgrade", "221", check=False)
        assert result.returncode != 0, refused
        assert "XCELSIOR_PLATFORM_CUT" in result.stdout + result.stderr, refused
        with psycopg.connect(empty_db) as conn:
            assert _version(conn) == "220", refused
            assert _columns(conn, "pricing_configs", COLUMNS) == {}, refused
