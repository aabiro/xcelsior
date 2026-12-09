"""A host's track record is kept as daily facts, and its tier as a history.

Plan Phase 2 (the track record of facts) and Phase 6 (the ladder and split
tiers).

**`host_daily_facts`**: one row per host per UTC day, recomputed from the
records the platform already keeps (liveness and downtime, job attempts,
metered usage, fault classes). Nothing in it is entered by hand. It is keyed
by ``host_id`` without a foreign key, and carries the owning account, so a
host's history outlives the host row (a host can be removed and registered
again; its record should not vanish).

**`provider_tier_history`**: every tier an account has held and why. The
current tier is the newest row. ``cut_bps`` is the platform's cut that tier
carried when it took effect; each payout split stores the cut it was charged
at, so a promotion never changes money already earned (non-retroactive).

Each unit is idempotent and runs in its own short-lock transaction
(migrations/lock_safe.py).
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "184"
down_revision = "183"
branch_labels = None
depends_on = None

CREATE_HOST_DAILY_FACTS = """
    CREATE TABLE IF NOT EXISTS host_daily_facts (
        host_id           TEXT NOT NULL,
        day               DATE NOT NULL,
        owner_user_id     TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        observed_seconds  INTEGER NOT NULL DEFAULT 0,
        down_seconds      INTEGER NOT NULL DEFAULT 0,
        served_seconds    BIGINT NOT NULL DEFAULT 0,
        jobs_ended        INTEGER NOT NULL DEFAULT 0,
        jobs_completed    INTEGER NOT NULL DEFAULT 0,
        jobs_host_fault   INTEGER NOT NULL DEFAULT 0,
        computed_at       TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        PRIMARY KEY (host_id, day),
        CONSTRAINT ck_host_daily_facts_terms CHECK (
            observed_seconds BETWEEN 0 AND 86400
            AND down_seconds BETWEEN 0 AND observed_seconds
            AND served_seconds >= 0
            AND jobs_ended >= 0
            AND jobs_completed BETWEEN 0 AND jobs_ended
            AND jobs_host_fault BETWEEN 0 AND jobs_ended
        )
    )
"""

CREATE_PROVIDER_TIER_HISTORY = """
    CREATE TABLE IF NOT EXISTS provider_tier_history (
        id            BIGSERIAL PRIMARY KEY,
        user_id       TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        tier          TEXT NOT NULL,
        cut_bps       INTEGER NOT NULL,
        reason        TEXT NOT NULL,
        facts         JSONB NOT NULL DEFAULT '{}'::jsonb,
        effective_at  TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        created_by    TEXT NOT NULL DEFAULT 'ladder',
        CONSTRAINT ck_provider_tier_history_terms CHECK (
            tier IN ('operator', 'veteran', 'elite', 'zenith')
            AND cut_bps BETWEEN 0 AND 10000
            AND reason IN ('admitted', 'promoted', 'demoted_for_cause', 'abandoned', 'admin')
            AND created_by <> ''
        )
    )
"""

TABLES = ("host_daily_facts", "provider_tier_history")


def _exec(sql: str):
    return lambda conn: conn.execute(text(sql))


def upgrade():
    apply_in_own_transactions(
        [
            ("host_daily_facts", _exec(CREATE_HOST_DAILY_FACTS)),
            (
                "host_daily_facts by owner",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_host_daily_facts_owner "
                    "ON host_daily_facts (owner_user_id, day)"
                ),
            ),
            ("provider_tier_history", _exec(CREATE_PROVIDER_TIER_HISTORY)),
            (
                "provider_tier_history by user",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_provider_tier_history_user "
                    "ON provider_tier_history (user_id, effective_at DESC, id DESC)"
                ),
            ),
        ],
        tables=TABLES,
    )


def downgrade():
    apply_in_own_transactions(
        [
            ("drop provider_tier_history", _exec("DROP TABLE IF EXISTS provider_tier_history")),
            ("drop host_daily_facts", _exec("DROP TABLE IF EXISTS host_daily_facts")),
        ],
        tables=TABLES,
    )
