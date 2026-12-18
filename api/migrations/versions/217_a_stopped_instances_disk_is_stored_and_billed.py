"""A stopped instance's disk is stored off the host and billed from the balance.

The definitive billing rules ("A stopped instance gives its GPU back while its
disk stays ... billed at the locked storage rate") and the owner's Phase 5
decisions (2026-12-18): a stopped disk leaves the host as an image and is
restored onto any matching host; its storage is charged at the rate of the day
it stopped for 7 days from the stop, then at the live book's rate; nothing is
charged while the balance is at zero.

- ``pricing_configs.disk_storage_rate_micros``: what a stored disk costs per
  GB-month (GB = 10^9 bytes). The live book's rate is its config's. 30000
  (0.03) for every config version, the volume rate on the day it was added.
- ``instance_disks``: one stored disk image per stopped run. ``locked_rate_micros``
  is the live book's rate when it was stored, kept until ``lock_until`` (the
  run's end plus ``stopped_lock_s``). One disk is held per instance at a time:
  a later stop's disk replaces it. ``deleted_at`` is when it stopped being held
  (and billed) and why; ``purged_at`` is when the registry removed the image.
  A disk stops being billed when the next run of its instance starts from it.
- ``jobs_end_their_stored_disk``: an instance that ends (completed, failed,
  cancelled, terminated) lets go of its disk in the same transaction.

The runtime floor moves to 217.

Revision ID: 217
Revises: 216
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "217"
down_revision = "216"
branch_labels = None
depends_on = None

#: The volume rate (``VOLUME_PRICE_PER_GB_MONTH_CAD``) on 2026-12-18, in micros.
DISK_STORAGE_RATE_MICROS = 30_000


def _run(*statements: str):
    def run(conn) -> None:
        for statement in statements:
            conn.execute(text(statement))

    return run


ADD_RATE_CONSTRAINT = """
    DO $$
    BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_constraint
                        WHERE conname = 'ck_pricing_configs_disk_storage_rate'
                          AND conrelid = 'pricing_configs'::regclass) THEN
            ALTER TABLE pricing_configs ADD CONSTRAINT ck_pricing_configs_disk_storage_rate
                CHECK (disk_storage_rate_micros > 0);
        END IF;
    END $$
"""

CREATE_DISKS = """
    CREATE TABLE IF NOT EXISTS instance_disks (
        disk_id              TEXT PRIMARY KEY,
        job_id               TEXT NOT NULL REFERENCES jobs (job_id) ON DELETE CASCADE,
        owner_id             TEXT NOT NULL,
        after_attempt_number INTEGER NOT NULL,
        image_ref            TEXT NOT NULL,
        digest               TEXT NOT NULL,
        size_bytes           BIGINT NOT NULL,
        stopped_at           TIMESTAMPTZ NOT NULL,
        stored_at            TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        locked_rate_micros   BIGINT NOT NULL,
        lock_until           TIMESTAMPTZ NOT NULL,
        deleted_at           TIMESTAMPTZ,
        deleted_reason       TEXT,
        purged_at            TIMESTAMPTZ,
        CONSTRAINT uq_instance_disks_run UNIQUE (job_id, after_attempt_number),
        CONSTRAINT ck_instance_disks_owner CHECK (owner_id <> ''),
        CONSTRAINT ck_instance_disks_after CHECK (after_attempt_number >= 1),
        CONSTRAINT ck_instance_disks_ref CHECK (image_ref <> ''),
        CONSTRAINT ck_instance_disks_digest CHECK (digest ~ '^sha256:[0-9a-f]{64}$'),
        CONSTRAINT ck_instance_disks_size CHECK (size_bytes > 0),
        CONSTRAINT ck_instance_disks_rate CHECK (locked_rate_micros > 0),
        CONSTRAINT ck_instance_disks_lock CHECK (lock_until > stopped_at),
        CONSTRAINT ck_instance_disks_deleted
            CHECK ((deleted_at IS NULL) = (deleted_reason IS NULL)),
        CONSTRAINT ck_instance_disks_reason
            CHECK (deleted_reason IS NULL
                   OR deleted_reason IN ('replaced', 'ended', 'zero_balance')),
        CONSTRAINT ck_instance_disks_purged CHECK (purged_at IS NULL OR deleted_at IS NOT NULL)
    )
"""

INDEX_HELD = (
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_instance_disks_held "
    "ON instance_disks (job_id) WHERE deleted_at IS NULL"
)

# Whatever ends an instance (a terminate, a cancel, a failure) ends its disk in
# the same transaction, so a disk never bills an instance that cannot start.
END_WITH_INSTANCE = """
    CREATE OR REPLACE FUNCTION instance_disk_ends_with_its_instance() RETURNS trigger
    LANGUAGE plpgsql AS $$
    BEGIN
        UPDATE instance_disks SET deleted_at = clock_timestamp(), deleted_reason = 'ended'
         WHERE job_id = NEW.job_id AND deleted_at IS NULL;
        RETURN NEW;
    END;
    $$
"""

TRIGGER_END_WITH_INSTANCE = """
    CREATE OR REPLACE TRIGGER jobs_end_their_stored_disk
        AFTER UPDATE OF status ON jobs
        FOR EACH ROW
        WHEN (NEW.status IN ('completed', 'failed', 'cancelled', 'terminated')
              AND OLD.status IS DISTINCT FROM NEW.status)
        EXECUTE FUNCTION instance_disk_ends_with_its_instance()
"""


def upgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "the stored-disk rate in the pricing config",
                _run(
                    "ALTER TABLE pricing_configs ADD COLUMN IF NOT EXISTS disk_storage_rate_micros "
                    f"BIGINT NOT NULL DEFAULT {DISK_STORAGE_RATE_MICROS}",
                    ADD_RATE_CONSTRAINT,
                ),
            ),
            ("a stopped instance's stored disk", _run(CREATE_DISKS, INDEX_HELD)),
            (
                "an instance that ends ends its disk",
                _run(END_WITH_INSTANCE, TRIGGER_END_WITH_INSTANCE),
            ),
        ],
        tables=("pricing_configs", "instance_disks", "jobs"),
    )


def downgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "an instance that ends ends its disk",
                _run(
                    "DROP TRIGGER IF EXISTS jobs_end_their_stored_disk ON jobs",
                    "DROP FUNCTION IF EXISTS instance_disk_ends_with_its_instance()",
                ),
            ),
            ("a stopped instance's stored disk", _run("DROP TABLE IF EXISTS instance_disks")),
            (
                "the stored-disk rate in the pricing config",
                _run(
                    "ALTER TABLE pricing_configs DROP CONSTRAINT IF EXISTS "
                    "ck_pricing_configs_disk_storage_rate",
                    "ALTER TABLE pricing_configs DROP COLUMN IF EXISTS disk_storage_rate_micros",
                ),
            ),
        ],
        tables=("pricing_configs", "instance_disks", "jobs"),
    )
