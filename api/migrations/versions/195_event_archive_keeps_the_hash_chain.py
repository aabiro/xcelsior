"""Archived audit events keep the fields the hash chain is verified from.

Moving a row to cold storage used to keep the event's own hash and drop the
previous hash and the metadata the hash is computed from. The next check then
treated the first event still on the hot table as the start of the stream, and
reported every older stream as tampered.

`prev_hash` and `metadata` are the same fields the live event carries.
`prev_hash_recorded` is false on rows archived before those fields existed, so
a check still anchors on their stored hash and does not recompute a hash it
cannot rebuild. Rows archived from here on set it.

Audit domain. Each statement is idempotent and runs in its own short-lock
transaction (migrations/lock_safe.py). The runtime floor moves to 195: chain
verification and the next event on an archived stream read the columns.
Downgrade drops them; a stream whose prefix was archived no longer verifies.
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "195"
down_revision = "190"
branch_labels = None
depends_on = None

ADD_PREV_HASH = """
    ALTER TABLE events_archive
        ADD COLUMN IF NOT EXISTS prev_hash TEXT NOT NULL DEFAULT ''
"""

ADD_METADATA = """
    ALTER TABLE events_archive
        ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}'::jsonb
"""

ADD_PREV_HASH_RECORDED = """
    ALTER TABLE events_archive
        ADD COLUMN IF NOT EXISTS prev_hash_recorded BOOLEAN NOT NULL DEFAULT false
"""

TABLES = ("events_archive",)


def _exec(sql: str):
    return lambda conn: conn.execute(text(sql))


def upgrade():
    apply_in_own_transactions(
        [
            ("events_archive.prev_hash", _exec(ADD_PREV_HASH)),
            ("events_archive.metadata", _exec(ADD_METADATA)),
            ("events_archive.prev_hash_recorded", _exec(ADD_PREV_HASH_RECORDED)),
        ],
        tables=TABLES,
    )


def downgrade():
    apply_in_own_transactions(
        [
            (
                "drop events_archive.prev_hash_recorded",
                _exec("ALTER TABLE events_archive DROP COLUMN IF EXISTS prev_hash_recorded"),
            ),
            (
                "drop events_archive.metadata",
                _exec("ALTER TABLE events_archive DROP COLUMN IF EXISTS metadata"),
            ),
            (
                "drop events_archive.prev_hash",
                _exec("ALTER TABLE events_archive DROP COLUMN IF EXISTS prev_hash"),
            ),
        ],
        tables=TABLES,
    )
