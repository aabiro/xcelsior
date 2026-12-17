"""Drop the host-payload index nothing reads, and index the receipts retention deletes.

`idx_hosts_payload_gin` (GIN over `hosts.payload`, from 001) has never been
used: production showed zero scans over the life of its statistics. The only
reads of `hosts.payload` are row-level `payload ? 'key'` checks inside the host
upsert, which no index serves. Every heartbeat still paid for it. A change to
an indexed column can't be a HOT update, so each heartbeat wrote a new row
version plus new GIN entries. The index had grown to 251 MB (2026-12-17) for a table of two
rows, and only 11% of the table's 3.2M updates were HOT.

`idx_projection_deliveries_delivered_at` serves the retention delete, which
takes the oldest delivered receipts in order (`prune_delivered`). Without it,
every batch read the whole table.

Both statements run `CONCURRENTLY`, outside Alembic's transaction, so neither
blocks heartbeats or delivery writes while the deploy runs. A build that failed
part-way leaves an invalid index behind; that is dropped and rebuilt.

`downgrade` recreates the GIN index and drops the receipts index.

Revision ID: 211
Revises: 210
"""

from alembic import op

revision = "211"
down_revision = "210"
branch_labels = None
depends_on = None

RECEIPTS_INDEX = "idx_projection_deliveries_delivered_at"
HOSTS_INDEX = "idx_hosts_payload_gin"

# Every statement is a literal: the index names are fixed, so nothing is
# interpolated into SQL.
DROP = {
    RECEIPTS_INDEX: "DROP INDEX CONCURRENTLY IF EXISTS idx_projection_deliveries_delivered_at",
    HOSTS_INDEX: "DROP INDEX CONCURRENTLY IF EXISTS idx_hosts_payload_gin",
}
CREATE = {
    RECEIPTS_INDEX: (
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_projection_deliveries_delivered_at "
        "ON projection_deliveries (delivered_at) WHERE status = 'delivered'"
    ),
    HOSTS_INDEX: (
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_hosts_payload_gin "
        "ON hosts USING GIN (payload)"
    ),
}


def _drop_invalid(name: str) -> None:
    """A CONCURRENTLY build that failed part-way leaves an invalid index; drop it first."""
    invalid = (
        op.get_bind()
        .exec_driver_sql(
            "SELECT 1 FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE c.relname = %(name)s AND NOT i.indisvalid",
            {"name": name},
        )
        .first()
    )
    if invalid is not None:
        op.execute(DROP[name])


def upgrade():
    with op.get_context().autocommit_block():
        op.execute(DROP[HOSTS_INDEX])
        _drop_invalid(RECEIPTS_INDEX)
        op.execute(CREATE[RECEIPTS_INDEX])


def downgrade():
    with op.get_context().autocommit_block():
        op.execute(DROP[RECEIPTS_INDEX])
        _drop_invalid(HOSTS_INDEX)
        op.execute(CREATE[HOSTS_INDEX])
