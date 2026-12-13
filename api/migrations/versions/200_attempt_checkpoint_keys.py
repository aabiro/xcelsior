"""Keep one checkpoint key per attempt, encrypted, until it is erased.

Automatic Resume (phase 1) saves a running GPU job to the host's own disk when
the host shuts down, and restores it there when the agent starts again. The
saved image holds the job's whole memory, so it is encrypted with a key the
control plane issues for that one attempt and releases only to the host that
runs it. The key is stored encrypted with ``security.encrypt_secret``
(``XCELSIOR_SECRETS_KEY``). Erasing it (``key_ciphertext`` NULL) makes every
sealed copy of the image unreadable; the row stays as the record of when and
why. Docker writes the dump unencrypted before the agent seals it, and deleting
that file does not overwrite the disk blocks it used.

``tenant_id`` is the job's tenant, as every governed table carries one
(companion §4.4.10).

Revision ID: 200
Revises: 199
"""

from alembic import op

revision = "200"
down_revision = "199"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout='5s'")
    op.execute("""CREATE TABLE IF NOT EXISTS attempt_checkpoint_keys (
        attempt_id UUID PRIMARY KEY REFERENCES job_attempts(attempt_id) ON DELETE CASCADE,
        tenant_id TEXT NOT NULL,
        key_ciphertext TEXT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        erased_at TIMESTAMPTZ NULL,
        erase_reason TEXT NULL
    )""")
    op.execute(
        "CREATE INDEX IF NOT EXISTS attempt_checkpoint_keys_tenant "
        "ON attempt_checkpoint_keys(tenant_id, attempt_id)"
    )


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout='5s'")
    op.execute("DROP TABLE IF EXISTS attempt_checkpoint_keys")
