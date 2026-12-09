"""A partner profile records when it was listed and when it was placed on core.

The partner hero draws a path, LISTED -> VERIFIED BY JOBS -> CORE, each step
with the day it was reached. Two of those days are decisions the platform
makes, so they are recorded here; the middle one is a fact the track record
already holds (the end of the first completed counted job on a host the
partner owns) and is derived when the profile is read, never stored.

**`user_profiles.partner_since`**: when an admin first made the account a
partner (``PUT /api/admin/profiles/{user_id}/kind``). It is written once: an
account made a member and then a partner again keeps its first date, so its
card number (``N° P-003``, the order partners were listed) never changes.

**`user_profiles.core_since`**: when an operator placed the partner on core
(``PUT /api/admin/profiles/{user_id}/core``), NULL when it is not on core.
Taking it off core clears it; making the account a member again clears it too.

**Backfill.** Each existing partner gets the earliest audit event recording an
admin turning it into a partner (``events``: ``admin.profile_kind`` with
``after = partner``), the exact moment it was listed. A partner with no such
event (one made before the kind route was audited, or by hand) gets the
profile row's ``created_at``, the earliest moment the platform recorded about
that profile. A member that the audit log shows was once a partner gets that
first date too, so making it a partner again keeps it. No partner is placed on
core by the backfill.

**`ck_user_profiles_partner_path`**: a partner always has its listed date, and
only a partner can be on core. Added ``NOT VALID`` and validated in its own
unit, after the backfill. The release still serving during the blue-green swap
does not write ``partner_since``, so an admin making a brand-new partner (or
making a core partner a member) through that release in that window is
refused; it succeeds once the new release serves. Nothing else writes
``kind``.

Each unit is idempotent and runs in its own short-lock transaction
(migrations/lock_safe.py). The runtime floor moves to 187: the profile read
orders partner numbers by ``partner_since``. Downgrade drops the constraint and
both columns; partner numbers then follow profile creation again.
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "187"
down_revision = "186"
branch_labels = None
depends_on = None

ADD_COLUMNS = """
    ALTER TABLE user_profiles
        ADD COLUMN IF NOT EXISTS partner_since TIMESTAMPTZ,
        ADD COLUMN IF NOT EXISTS core_since TIMESTAMPTZ
"""

BACKFILL_PARTNER_SINCE = """
    WITH listed AS (
        SELECT e.entity_id AS user_id, to_timestamp(MIN(e.timestamp)) AS at
          FROM events e
         WHERE e.event_type = 'admin.profile_kind'
           AND e.entity_type = 'user'
           AND e.data->>'after' = 'partner'
         GROUP BY e.entity_id
    )
    UPDATE user_profiles p
       SET partner_since = COALESCE(
               (SELECT l.at FROM listed l WHERE l.user_id = p.user_id), p.created_at)
     WHERE p.partner_since IS NULL
       AND (p.kind = 'partner' OR p.user_id IN (SELECT l.user_id FROM listed l))
"""

PARTNER_PATH_CHECK = """
    ALTER TABLE user_profiles ADD CONSTRAINT ck_user_profiles_partner_path CHECK (
        (kind <> 'partner' OR partner_since IS NOT NULL)
        AND (core_since IS NULL OR kind = 'partner')
    ) NOT VALID
"""

TABLES = ("user_profiles",)


def _exec(sql: str):
    return lambda conn: conn.execute(text(sql))


def upgrade():
    apply_in_own_transactions(
        [
            ("user_profiles partner_since and core_since", _exec(ADD_COLUMNS)),
            ("user_profiles backfill partner_since", _exec(BACKFILL_PARTNER_SINCE)),
            (
                "user_profiles drop old partner path check",
                _exec(
                    "ALTER TABLE user_profiles "
                    "DROP CONSTRAINT IF EXISTS ck_user_profiles_partner_path"
                ),
            ),
            ("user_profiles partner path check", _exec(PARTNER_PATH_CHECK)),
            (
                "user_profiles validate partner path check",
                _exec(
                    "ALTER TABLE user_profiles VALIDATE CONSTRAINT ck_user_profiles_partner_path"
                ),
            ),
        ],
        tables=TABLES,
    )


def downgrade():
    apply_in_own_transactions(
        [
            (
                "drop partner path check",
                _exec(
                    "ALTER TABLE user_profiles "
                    "DROP CONSTRAINT IF EXISTS ck_user_profiles_partner_path"
                ),
            ),
            (
                "drop partner_since and core_since",
                _exec(
                    "ALTER TABLE user_profiles DROP COLUMN IF EXISTS core_since, "
                    "DROP COLUMN IF EXISTS partner_since"
                ),
            ),
        ],
        tables=TABLES,
    )
