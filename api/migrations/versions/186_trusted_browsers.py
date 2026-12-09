"""A person can trust a browser, so a stranger guessing their password cannot lock them out.

**`trusted_browsers`**: one row per browser a person ticked "Trust this
browser" on. The browser holds a random token in an httpOnly cookie; the row
keeps only the token's SHA-256 (`token_hash`), so the table cannot be replayed
as cookies. `label` is a short browser and system summary from the
User-Agent, for the person's own list in Settings > Security, and nothing
else reads it. `last_used_at` moves on every sign-in from that browser.

A failed sign-in from a trusted browser counts against that browser alone,
and the account-wide limit never refuses it (OWASP "device cookies"). A
password reset or change removes every row on the account except the browser
that made it. Deleting the account deletes its rows.

Identity domain: the row is a credential read on the sign-in path. Each unit
is idempotent and runs in its own short-lock transaction
(migrations/lock_safe.py). Downgrade drops the table; every browser then signs
in as an untrusted one.
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "186"
down_revision = "185"
branch_labels = None
depends_on = None

CREATE_TRUSTED_BROWSERS = """
    CREATE TABLE IF NOT EXISTS trusted_browsers (
        id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        user_id       TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        token_hash    TEXT NOT NULL,
        created_at    TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        last_used_at  TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        label         TEXT NOT NULL DEFAULT '',
        CONSTRAINT uq_trusted_browsers_token_hash UNIQUE (token_hash),
        CONSTRAINT ck_trusted_browsers_label CHECK (char_length(label) <= 120)
    )
"""

TABLES = ("trusted_browsers",)


def _exec(sql: str):
    return lambda conn: conn.execute(text(sql))


def upgrade():
    apply_in_own_transactions(
        [
            ("trusted_browsers", _exec(CREATE_TRUSTED_BROWSERS)),
            (
                "trusted_browsers by user",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_trusted_browsers_user "
                    "ON trusted_browsers (user_id, last_used_at DESC)"
                ),
            ),
        ],
        tables=TABLES,
    )


def downgrade():
    apply_in_own_transactions(
        [("drop trusted_browsers", _exec("DROP TABLE IF EXISTS trusted_browsers"))],
        tables=TABLES,
    )
