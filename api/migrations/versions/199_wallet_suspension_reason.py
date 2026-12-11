"""Remember why a wallet was suspended.

A deposit used to reactivate every suspended wallet, including one an admin
had held. The reason is recorded so only a low-balance suspension comes back
when money arrives. Existing rows have no reason: they count as low balance
only while the balance is at or below zero.

Revision ID: 199
Revises: 197
"""

from alembic import op

revision = "199"
down_revision = "197"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE wallets ADD COLUMN IF NOT EXISTS suspension_reason TEXT")
    op.execute("ALTER TABLE wallets DROP CONSTRAINT IF EXISTS ck_wallets_suspension_reason")
    op.execute("""
        ALTER TABLE wallets ADD CONSTRAINT ck_wallets_suspension_reason
        CHECK (
            suspension_reason IS NULL
            OR suspension_reason IN ('low_balance', 'admin', 'fraud')
        )
        """)


def downgrade() -> None:
    op.execute("ALTER TABLE wallets DROP CONSTRAINT IF EXISTS ck_wallets_suspension_reason")
    op.execute("ALTER TABLE wallets DROP COLUMN IF EXISTS suspension_reason")
