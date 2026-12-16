"""Every host pays the one take rate, so nothing stores a new-provider window or a tier's cut.

The definitive billing rules (D1, decided December 16): every host keeps 80%
of every rental at every ladder tier, from the first rental. The ladder sets
only how often a host is paid and the standing its profile shows. The split
reads the take rate (``provider_settlement.platform_cut_bps``) and stores the
cut it used on the split itself, which stays the evidence of what was taken.

**`provider_intro_windows`** (188) is dropped. It held the new provider's 0%
window; the window was set to 0 days, so every row has ``ends_at =
started_at`` and exempted nothing.

**`provider_tier_history.cut_bps`** (184) is dropped. It recorded the cut a
tier carried when it took effect, and nothing decides a cut from a tier. The
row's terms (``ck_provider_tier_history_terms``) named the column, so they are
written again without it: added ``NOT VALID`` in the same statement that drops
the column, then validated on their own.

Billing domain. Each unit is idempotent and runs in its own short-lock
transaction (migrations/lock_safe.py). The release before this one reads the
window on every split and writes ``cut_bps`` on every tier change, so it is not
served once this has run: run it in a deploy with the payout and track-record
cycles stopped. The runtime floor moves to 205: a tier change writes no cut,
which a database at 204 refuses (the column is ``NOT NULL``).

Downgrade puts the empty table back and the column back with the take rate
the code ships with (20%, 2000 bps) for every row, which is the cut every tier
carried.

Revision ID: 205
Revises: 204
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "205"
down_revision = "204"
branch_labels = None
depends_on = None

# Written out in full, not built from lists: no identifier is interpolated
# into DDL (tests/test_sql_injection_guard.py).
DROP_CUT = """
    ALTER TABLE provider_tier_history
      DROP CONSTRAINT IF EXISTS ck_provider_tier_history_terms,
      DROP COLUMN IF EXISTS cut_bps,
      ADD CONSTRAINT ck_provider_tier_history_terms CHECK (
          tier IN ('operator', 'veteran', 'elite', 'zenith')
          AND reason IN ('admitted', 'promoted', 'demoted_for_cause', 'abandoned', 'admin')
          AND created_by <> ''
      ) NOT VALID
"""

RESTORE_CUT = """
    ALTER TABLE provider_tier_history
      DROP CONSTRAINT IF EXISTS ck_provider_tier_history_terms,
      ADD COLUMN IF NOT EXISTS cut_bps INTEGER NOT NULL DEFAULT 2000,
      ADD CONSTRAINT ck_provider_tier_history_terms CHECK (
          tier IN ('operator', 'veteran', 'elite', 'zenith')
          AND cut_bps BETWEEN 0 AND 10000
          AND reason IN ('admitted', 'promoted', 'demoted_for_cause', 'abandoned', 'admin')
          AND created_by <> ''
      ) NOT VALID
"""

DROP_DEFAULT = "ALTER TABLE provider_tier_history ALTER COLUMN cut_bps DROP DEFAULT"

VALIDATE_TERMS = (
    "ALTER TABLE provider_tier_history VALIDATE CONSTRAINT ck_provider_tier_history_terms"
)

DROP_WINDOWS = "DROP TABLE IF EXISTS provider_intro_windows"

RESTORE_WINDOWS = """
    CREATE TABLE IF NOT EXISTS provider_intro_windows (
        user_id     TEXT PRIMARY KEY REFERENCES users (user_id) ON DELETE CASCADE,
        started_at  TIMESTAMPTZ NOT NULL,
        ends_at     TIMESTAMPTZ NOT NULL,
        CONSTRAINT ck_provider_intro_windows_order CHECK (ends_at >= started_at)
    )
"""


def _exec(sql: str):
    return lambda conn: conn.execute(text(sql))


def upgrade():
    apply_in_own_transactions(
        [("drop provider_intro_windows", _exec(DROP_WINDOWS))],
        tables=("provider_intro_windows",),
    )
    apply_in_own_transactions(
        [
            ("provider_tier_history drop cut_bps", _exec(DROP_CUT)),
            ("provider_tier_history validate terms", _exec(VALIDATE_TERMS)),
        ],
        tables=("provider_tier_history",),
    )


def downgrade():
    apply_in_own_transactions(
        [
            ("provider_tier_history restore cut_bps", _exec(RESTORE_CUT)),
            ("provider_tier_history cut_bps without a default", _exec(DROP_DEFAULT)),
            ("provider_tier_history validate terms", _exec(VALIDATE_TERMS)),
        ],
        tables=("provider_tier_history",),
    )
    apply_in_own_transactions(
        [("restore provider_intro_windows", _exec(RESTORE_WINDOWS))],
        tables=("provider_intro_windows", "users"),
    )
