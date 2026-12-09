"""Every account can hold a username, and the platform knows when it was last seen.

**`users.username`**: a public handle (``@kestrel``). Stored in its one
canonical form, lower-case ASCII letters and digits with single ``-`` or ``_``
between them, 3 to 30 characters, so the unique index is the whole rule:
there is no second spelling of a handle to collide with (no case folding at
read time, no Unicode look-alikes). Optional at the column level because
accounts that predate it have none; ``core/usernames.py`` asks them to claim
one and requires it of new accounts.

**`users.username_changed_at`**: when the handle last changed, for the
rename cooldown.

**`users.last_seen_at`**: the last authenticated request, written at most
once a minute. Shown as "online" or "last seen ... ago" only where the user
allows it (``user_profiles.show_presence``).

**`username_history`**: a handle a user gave up. It stays reserved to that
user until ``held_until`` so nobody can take it over and impersonate them, and
links to the old handle keep resolving to the account meanwhile.

Each unit is idempotent and runs in its own short-lock transaction
(migrations/lock_safe.py).
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "181"
down_revision = "180"
branch_labels = None
depends_on = None

USERNAME_SHAPE = """
    ALTER TABLE users ADD CONSTRAINT ck_users_username_shape CHECK (
        username IS NULL
        OR (
            char_length(username) BETWEEN 3 AND 30
            AND username ~ '^[a-z0-9]+([_-][a-z0-9]+)*$'
        )
    ) NOT VALID
"""

CREATE_USERNAME_HISTORY = """
    CREATE TABLE IF NOT EXISTS username_history (
        username     TEXT PRIMARY KEY,
        user_id      TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        released_at  TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        held_until   TIMESTAMPTZ NOT NULL,
        CONSTRAINT ck_username_history_terms CHECK (
            char_length(username) BETWEEN 3 AND 30
            AND username ~ '^[a-z0-9]+([_-][a-z0-9]+)*$'
            AND held_until > released_at
        )
    )
"""


def _exec(sql: str):
    return lambda conn: conn.execute(text(sql))


def upgrade():
    apply_in_own_transactions(
        [
            (
                "users username",
                _exec("ALTER TABLE users ADD COLUMN IF NOT EXISTS username TEXT"),
            ),
            (
                "users username_changed_at",
                _exec("ALTER TABLE users ADD COLUMN IF NOT EXISTS username_changed_at TIMESTAMPTZ"),
            ),
            (
                "users last_seen_at",
                _exec("ALTER TABLE users ADD COLUMN IF NOT EXISTS last_seen_at TIMESTAMPTZ"),
            ),
            (
                "users drop old username shape",
                _exec("ALTER TABLE users DROP CONSTRAINT IF EXISTS ck_users_username_shape"),
            ),
            ("users username shape", _exec(USERNAME_SHAPE)),
            (
                "users validate username shape",
                _exec("ALTER TABLE users VALIDATE CONSTRAINT ck_users_username_shape"),
            ),
            (
                "users unique username",
                _exec(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_users_username "
                    "ON users (username) WHERE username IS NOT NULL"
                ),
            ),
        ],
        tables=("users",),
    )
    apply_in_own_transactions(
        [
            ("username_history", _exec(CREATE_USERNAME_HISTORY)),
            (
                "username_history by user",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_username_history_user "
                    "ON username_history (user_id)"
                ),
            ),
        ],
        tables=("username_history",),
    )


def downgrade():
    apply_in_own_transactions(
        [("drop username_history", _exec("DROP TABLE IF EXISTS username_history"))],
        tables=("username_history",),
    )
    apply_in_own_transactions(
        [
            ("drop unique username", _exec("DROP INDEX IF EXISTS uq_users_username")),
            (
                "drop username shape",
                _exec("ALTER TABLE users DROP CONSTRAINT IF EXISTS ck_users_username_shape"),
            ),
            (
                "drop presence and handle columns",
                _exec(
                    "ALTER TABLE users DROP COLUMN IF EXISTS last_seen_at, "
                    "DROP COLUMN IF EXISTS username_changed_at, "
                    "DROP COLUMN IF EXISTS username"
                ),
            ),
        ],
        tables=("users",),
    )
