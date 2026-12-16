"""An optional launch passphrase for each billing workspace.

Revision ID: 209
Revises: 208
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "209"
down_revision = "208"
branch_labels = None
depends_on = None


def _create(conn):
    conn.execute(text("""CREATE TABLE IF NOT EXISTS launch_passphrases (
                tenant_id TEXT PRIMARY KEY,
                verifier TEXT NOT NULL,
                generation UUID NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
                window_start TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
            )"""))


def upgrade():
    apply_in_own_transactions([("launch passphrases", _create)], tables=("launch_passphrases",))


def _drop_empty(conn):
    conn.execute(text("LOCK TABLE launch_passphrases IN ACCESS EXCLUSIVE MODE"))
    if conn.execute(text("SELECT 1 FROM launch_passphrases LIMIT 1")).first():
        raise RuntimeError("Active launch protection prevents a downgrade")
    conn.execute(text("DROP TABLE launch_passphrases"))


def downgrade():
    apply_in_own_transactions(
        [("empty launch passphrases", _drop_empty)], tables=("launch_passphrases",)
    )
