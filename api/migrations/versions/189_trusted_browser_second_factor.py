"""A browser its owner trusts skips the sign-in code, but only once it has passed it.

**`trusted_browsers.second_factor_at`**: when a sign-in from this browser last
passed the account's second factor (an authenticator code, an SMS code, a
passkey or a recovery code) and trusted or renewed the browser. A password
sign-in with that account's cookie, on an account with a second factor, skips
the challenge only when this is set: the password is still asked every time.

NULL means the browser has not earned the skip. That is every existing row
(trust granted before this column existed proved only the password), and every
browser trusted by a sign-in on an account that had no second factor: if the
account turns one on later, that browser is asked for the code once, and
passing it sets the column.

Anything that changes the account's second factor (turning a method on or off,
removing a passkey, new recovery codes) and any new password sets it back to
NULL on every one of the account's browsers, so each must pass the code again.

Identity domain: the row is a credential read on the sign-in path. One
idempotent unit in its own short-lock transaction (migrations/lock_safe.py).
The runtime floor moves to 189: the sign-in path reads the column. Downgrade
drops it; every trusted browser is then asked for the code again, as before.
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "189"
down_revision = "188"
branch_labels = None
depends_on = None

ADD_SECOND_FACTOR_AT = """
    ALTER TABLE trusted_browsers
        ADD COLUMN IF NOT EXISTS second_factor_at TIMESTAMPTZ
"""

TABLES = ("trusted_browsers",)


def _exec(sql: str):
    return lambda conn: conn.execute(text(sql))


def upgrade():
    apply_in_own_transactions(
        [("trusted_browsers.second_factor_at", _exec(ADD_SECOND_FACTOR_AT))],
        tables=TABLES,
    )


def downgrade():
    apply_in_own_transactions(
        [
            (
                "drop trusted_browsers.second_factor_at",
                _exec("ALTER TABLE trusted_browsers DROP COLUMN IF EXISTS second_factor_at"),
            )
        ],
        tables=TABLES,
    )
