"""Record when a streamed chat's token count was estimated.

A client that disconnects before the upstream usage chunk arrives is charged
for the content events already sent. That count is not the model's own usage,
so the ledger row says so.

Revision ID: 197
Revises: 190
"""

from alembic import op

revision = "197"
down_revision = "190"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE serverless_token_ledger "
        "ADD COLUMN IF NOT EXISTS usage_estimated BOOLEAN NOT NULL DEFAULT false"
    )


def downgrade() -> None:
    op.execute("ALTER TABLE serverless_token_ledger DROP COLUMN IF EXISTS usage_estimated")
