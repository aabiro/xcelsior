"""Record reserved checkpoint reads before they incur object-store egress."""

import sqlalchemy as sa
from alembic import op

revision = "173"
down_revision = "172"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "volume_checkpoint_reads",
        sa.Column("bucket", sa.Text(), nullable=False),
        sa.Column(
            "reserved_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.CheckConstraint("size_bytes > 0", name="volume_checkpoint_read_positive_size"),
    )
    op.create_index(
        "volume_checkpoint_reads_bucket_time",
        "volume_checkpoint_reads",
        ["bucket", "reserved_at"],
    )


def downgrade():
    op.drop_table("volume_checkpoint_reads")
