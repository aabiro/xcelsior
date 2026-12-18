"""A stopped run's disk is pushed to the disk registry, and the next run starts from it.

The owner's Phase 5 decisions (2026-12-18): a stopped disk leaves the host as
an image and is restored onto any matching host, through an open-source
registry on a self-hosted S3 store. Pushing a disk takes minutes, so a start
that came in before it finished would place a run without the disk.

- ``disk_stores``: one row per stopped run whose host said it is storing the
  disk, written in the same transaction as that ``stopped`` report. A start
  waits while it is in progress (``finished_at IS NULL``); ``outcome`` is
  ``stored`` (``instance_disks`` holds the image) or ``failed`` (the host kept
  the stopped container, as before).

The runtime floor moves to 219.

Revision ID: 219
Revises: 218
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "219"
down_revision = "218"
branch_labels = None
depends_on = None

CREATE_STORES = """
    CREATE TABLE IF NOT EXISTS disk_stores (
        job_id               TEXT NOT NULL REFERENCES jobs (job_id) ON DELETE CASCADE,
        after_attempt_number INTEGER NOT NULL,
        host_id              TEXT NOT NULL,
        requested_at         TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        finished_at          TIMESTAMPTZ,
        outcome              TEXT,
        detail               TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (job_id, after_attempt_number),
        CONSTRAINT ck_disk_stores_after CHECK (after_attempt_number >= 1),
        CONSTRAINT ck_disk_stores_host CHECK (host_id <> ''),
        CONSTRAINT ck_disk_stores_outcome
            CHECK ((finished_at IS NULL AND outcome IS NULL)
                   OR (finished_at IS NOT NULL AND outcome IN ('stored', 'failed')))
    )
"""


def _run(*statements: str):
    def run(conn) -> None:
        for statement in statements:
            conn.execute(text(statement))

    return run


def upgrade() -> None:
    apply_in_own_transactions(
        [("a stopped disk being stored", _run(CREATE_STORES))],
        tables=("disk_stores",),
    )


def downgrade() -> None:
    apply_in_own_transactions(
        [("a stopped disk being stored", _run("DROP TABLE IF EXISTS disk_stores"))],
        tables=("disk_stores",),
    )
