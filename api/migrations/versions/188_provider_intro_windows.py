"""A new provider's 0% window is a stored fact, so a relisting, a lost listing or an outage cannot move it.

**`provider_intro_windows`**: one row per account, written once, at its first
marketplace listing. ``started_at`` is that listing; ``ends_at`` is
``started_at`` plus the ``XCELSIOR_PROVIDER_INTRO_FEE_DAYS`` in force then (an
account that first listed while the incentive was off has ``ends_at =
started_at``: no window, and turning the incentive on later does not open one).
A charge made before ``ends_at`` takes no platform cut.

Before this, every split worked the window out again from the current
marketplace listings: the earliest ``listed_at`` among the owner's hosts. That
read every listing on every charge, and a failure to read them returned "no
window", so an outage charged a new provider the full cut. Delisting a host
and listing it again also started the window over, and a listing rewritten
without its old ``listed_at`` shortened it.

The backfill gives each account that owns a listed host the same window it has
today: the earliest ``listed_at`` among the marketplace listings of the hosts
it owns (``hosts.owner_user_id``), for the configured number of days. Listings
are stored as a JSON array in ``state`` under the namespace of the
``marketplace.json`` path.

Billing domain: the row decides what a charge pays. Each unit is idempotent and
runs in its own short-lock transaction (migrations/lock_safe.py). Downgrade
drops the table; the release before this one works the window out from the
listings again.
"""

import os

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "188"
down_revision = "187"
branch_labels = None
depends_on = None

CREATE_PROVIDER_INTRO_WINDOWS = """
    CREATE TABLE IF NOT EXISTS provider_intro_windows (
        user_id     TEXT PRIMARY KEY REFERENCES users (user_id) ON DELETE CASCADE,
        started_at  TIMESTAMPTZ NOT NULL,
        ends_at     TIMESTAMPTZ NOT NULL,
        CONSTRAINT ck_provider_intro_windows_order CHECK (ends_at >= started_at)
    )
"""

BACKFILL = """
    WITH listings AS (
        SELECT l->>'host_id' AS host_id, (l->>'listed_at')::double precision AS listed_at
          FROM state s
         CROSS JOIN LATERAL jsonb_array_elements(
               CASE WHEN jsonb_typeof(s.payload) = 'array' THEN s.payload ELSE '[]'::jsonb END
           ) AS l
         WHERE s.namespace ~ '(^|/)marketplace\\.json$'
           AND jsonb_typeof(l) = 'object'
           AND jsonb_typeof(l->'listed_at') = 'number'
    ),
    firsts AS (
        SELECT h.owner_user_id AS user_id, min(listings.listed_at) AS listed_at
          FROM listings
          JOIN hosts h ON h.host_id = listings.host_id
         WHERE h.owner_user_id IS NOT NULL AND listings.listed_at > 0
         GROUP BY h.owner_user_id
    )
    INSERT INTO provider_intro_windows (user_id, started_at, ends_at)
    -- Days of 86,400 s, as the window always counted them (no daylight-saving shift).
    SELECT user_id, to_timestamp(listed_at),
           to_timestamp(listed_at + CAST(:days AS integer) * 86400)
      FROM firsts
    ON CONFLICT (user_id) DO NOTHING
"""

TABLES = ("provider_intro_windows", "state", "hosts")


def _days() -> int:
    """The window length the running release grants (``scheduler.PROVIDER_INTRO_FEE_DAYS``)."""
    return max(0, int(os.environ.get("XCELSIOR_PROVIDER_INTRO_FEE_DAYS", "90")))


def _exec(sql: str, **params):
    return lambda conn: conn.execute(text(sql), params)


def upgrade():
    apply_in_own_transactions(
        [
            ("provider_intro_windows", _exec(CREATE_PROVIDER_INTRO_WINDOWS)),
            ("provider_intro_windows backfill from listings", _exec(BACKFILL, days=_days())),
        ],
        tables=TABLES,
    )


def downgrade():
    apply_in_own_transactions(
        [("drop provider_intro_windows", _exec("DROP TABLE IF EXISTS provider_intro_windows"))],
        tables=("provider_intro_windows",),
    )
