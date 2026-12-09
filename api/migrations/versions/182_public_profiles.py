"""Public profiles: the card, badges, stars, the pod rack, reviews and partner facts.

A profile is optional and private until its owner publishes it. Everything a
profile shows about hosting (uptime, jobs, hours, GPUs, benchmarks) is read
from the facts the platform already records; these tables hold only what a
person chooses or earns.

**`user_profiles`**: one row per account that has opened its profile. ``kind``
is ``member`` (any user, host or renter) or ``partner`` (a data-centre
partner; set by an admin, never by the account). ``title_badge`` names the
earned badge whose title the card shows (NULL shows the tier).

**`user_badges`**: a badge, once earned, is kept with the moment it was
earned. Founding status is the ``founding`` badge, so it never expires.

**`profile_showcase`**: the three earned badges the owner pins to the card.

**`profile_stars`**: who starred whom.

**`gpu_rack_bays`**: where the owner racked each verified GPU (bay 0-7). A
GPU with no row is in the owner's tray.

**`gpu_rent_pauses`**: the owner stopped offering one GPU. Running work
finishes; the scheduler places nothing new on a paused GPU.

**`gpu_free_alerts`**: a visitor asked to hear when a GPU is free. The row is
removed when the alert is sent.

**`pod_events`**: the owner's rack changes and pod level-ups, for the
activity feed. Everything else in that feed is read from jobs, verification
and downtime records.

**`host_reviews`** / **`host_review_tags`**: a renter's review of one job of
at least ten minutes, one per job. Each review keeps its own stars; nothing
averages them (owner ruling 2026-12-09). Tags count into praise.

**`partner_declared_facts`**: what a partner states about its facility, shown
apart from what jobs observed.

**`jobs.pinned_gpu_device_id`**: a renter launched one exact GPU from a rack.

Each unit is idempotent and runs in its own short-lock transaction
(migrations/lock_safe.py).
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "182"
down_revision = "181"
branch_labels = None
depends_on = None

CREATE_USER_PROFILES = """
    CREATE TABLE IF NOT EXISTS user_profiles (
        user_id        TEXT PRIMARY KEY REFERENCES users (user_id) ON DELETE CASCADE,
        kind           TEXT NOT NULL DEFAULT 'member',
        is_public      BOOLEAN NOT NULL DEFAULT FALSE,
        tagline        TEXT NOT NULL DEFAULT '',
        about          TEXT NOT NULL DEFAULT '',
        title_badge    TEXT,
        backdrop       TEXT NOT NULL DEFAULT 'grid',
        frame          TEXT NOT NULL DEFAULT 'operator',
        show_earnings  BOOLEAN NOT NULL DEFAULT FALSE,
        show_presence  BOOLEAN NOT NULL DEFAULT TRUE,
        github         TEXT NOT NULL DEFAULT '',
        huggingface    TEXT NOT NULL DEFAULT '',
        website        TEXT NOT NULL DEFAULT '',
        created_at     TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        updated_at     TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        CONSTRAINT ck_user_profiles_terms CHECK (
            kind IN ('member', 'partner')
            AND char_length(tagline) <= 120
            AND char_length(about) <= 1200
            AND (title_badge IS NULL OR title_badge ~ '^[a-z0-9_]{2,32}$')
            AND backdrop IN ('grid', 'aurora', 'foil', 'nebula')
            AND frame IN ('operator', 'veteran', 'elite', 'zenith')
            AND github ~ '^([A-Za-z0-9](-?[A-Za-z0-9]){0,38})?$'
            AND huggingface ~ '^([A-Za-z0-9][A-Za-z0-9._-]{0,95})?$'
            AND char_length(website) <= 200
        )
    )
"""

CREATE_USER_BADGES = """
    CREATE TABLE IF NOT EXISTS user_badges (
        user_id    TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        badge_key  TEXT NOT NULL,
        earned_at  TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (user_id, badge_key),
        CONSTRAINT ck_user_badges_key CHECK (badge_key ~ '^[a-z0-9_]{2,32}$')
    )
"""

CREATE_PROFILE_SHOWCASE = """
    CREATE TABLE IF NOT EXISTS profile_showcase (
        user_id    TEXT NOT NULL,
        position   SMALLINT NOT NULL,
        badge_key  TEXT NOT NULL,
        PRIMARY KEY (user_id, position),
        CONSTRAINT uq_profile_showcase_badge UNIQUE (user_id, badge_key),
        CONSTRAINT fk_profile_showcase_badge FOREIGN KEY (user_id, badge_key)
            REFERENCES user_badges (user_id, badge_key) ON DELETE CASCADE,
        CONSTRAINT ck_profile_showcase_position CHECK (position BETWEEN 0 AND 2)
    )
"""

CREATE_PROFILE_STARS = """
    CREATE TABLE IF NOT EXISTS profile_stars (
        user_id          TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        starred_user_id  TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        created_at       TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        PRIMARY KEY (user_id, starred_user_id),
        CONSTRAINT ck_profile_stars_not_self CHECK (user_id <> starred_user_id)
    )
"""

CREATE_GPU_RACK_BAYS = """
    CREATE TABLE IF NOT EXISTS gpu_rack_bays (
        gpu_device_id  UUID PRIMARY KEY
            REFERENCES host_gpu_devices (gpu_device_id) ON DELETE CASCADE,
        user_id        TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        bay            SMALLINT NOT NULL,
        updated_at     TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        CONSTRAINT uq_gpu_rack_bays_bay UNIQUE (user_id, bay),
        CONSTRAINT ck_gpu_rack_bays_bay CHECK (bay BETWEEN 0 AND 7)
    )
"""

CREATE_GPU_RENT_PAUSES = """
    CREATE TABLE IF NOT EXISTS gpu_rent_pauses (
        gpu_device_id  UUID PRIMARY KEY
            REFERENCES host_gpu_devices (gpu_device_id) ON DELETE CASCADE,
        paused_by      TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        paused_at      TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
    )
"""

CREATE_GPU_FREE_ALERTS = """
    CREATE TABLE IF NOT EXISTS gpu_free_alerts (
        user_id        TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        gpu_device_id  UUID NOT NULL
            REFERENCES host_gpu_devices (gpu_device_id) ON DELETE CASCADE,
        created_at     TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        PRIMARY KEY (user_id, gpu_device_id)
    )
"""

CREATE_POD_EVENTS = """
    CREATE TABLE IF NOT EXISTS pod_events (
        id             BIGSERIAL PRIMARY KEY,
        user_id        TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        gpu_device_id  UUID,
        kind           TEXT NOT NULL,
        bay            SMALLINT,
        level          SMALLINT,
        at             TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        CONSTRAINT ck_pod_events_terms CHECK (
            kind IN ('racked', 'moved', 'unracked', 'paused', 'resumed', 'pod_level')
            AND (bay IS NULL OR bay BETWEEN 0 AND 7)
            AND ((kind = 'pod_level') = (level IS NOT NULL))
            AND (level IS NULL OR level IN (2, 4, 8))
            AND ((kind = 'pod_level') OR gpu_device_id IS NOT NULL)
        )
    )
"""

CREATE_HOST_REVIEWS = """
    CREATE TABLE IF NOT EXISTS host_reviews (
        review_id     BIGSERIAL PRIMARY KEY,
        job_id        TEXT NOT NULL,
        reviewer_id   TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        host_user_id  TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        gpu_model     TEXT NOT NULL,
        job_seconds   INTEGER NOT NULL,
        job_ended_at  TIMESTAMPTZ NOT NULL,
        stars         SMALLINT NOT NULL,
        body          TEXT NOT NULL DEFAULT '',
        reply         TEXT NOT NULL DEFAULT '',
        replied_at    TIMESTAMPTZ,
        hidden_at     TIMESTAMPTZ,
        created_at    TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        updated_at    TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        CONSTRAINT uq_host_reviews_job UNIQUE (job_id),
        CONSTRAINT ck_host_reviews_terms CHECK (
            reviewer_id <> host_user_id
            AND gpu_model <> ''
            AND job_seconds >= 600
            AND stars BETWEEN 1 AND 5
            AND char_length(body) <= 1000
            AND char_length(reply) <= 600
            AND ((reply = '') = (replied_at IS NULL))
        )
    )
"""

CREATE_HOST_REVIEW_TAGS = """
    CREATE TABLE IF NOT EXISTS host_review_tags (
        review_id  BIGINT NOT NULL REFERENCES host_reviews (review_id) ON DELETE CASCADE,
        tag        TEXT NOT NULL,
        PRIMARY KEY (review_id, tag),
        CONSTRAINT ck_host_review_tags_tag CHECK (
            tag IN ('uptime', 'speed', 'card_choice', 'value')
        )
    )
"""

CREATE_PARTNER_DECLARED_FACTS = """
    CREATE TABLE IF NOT EXISTS partner_declared_facts (
        user_id     TEXT NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
        fact_key    TEXT NOT NULL,
        value       TEXT NOT NULL,
        position    SMALLINT NOT NULL DEFAULT 0,
        updated_at  TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        PRIMARY KEY (user_id, fact_key),
        CONSTRAINT ck_partner_declared_facts_terms CHECK (
            fact_key ~ '^[a-z0-9_]{2,40}$'
            AND char_length(value) BETWEEN 1 AND 200
            AND position BETWEEN 0 AND 63
        )
    )
"""

TABLES = (
    "user_profiles",
    "user_badges",
    "profile_showcase",
    "profile_stars",
    "gpu_rack_bays",
    "gpu_rent_pauses",
    "gpu_free_alerts",
    "pod_events",
    "host_reviews",
    "host_review_tags",
    "partner_declared_facts",
)


def _exec(sql: str):
    return lambda conn: conn.execute(text(sql))


def upgrade():
    apply_in_own_transactions(
        [
            ("user_profiles", _exec(CREATE_USER_PROFILES)),
            (
                "user_profiles public",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_user_profiles_public "
                    "ON user_profiles (kind) WHERE is_public"
                ),
            ),
            ("user_badges", _exec(CREATE_USER_BADGES)),
            (
                "user_badges by badge",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_user_badges_badge ON user_badges (badge_key)"
                ),
            ),
            ("profile_showcase", _exec(CREATE_PROFILE_SHOWCASE)),
            ("profile_stars", _exec(CREATE_PROFILE_STARS)),
            (
                "profile_stars by starred",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_profile_stars_starred "
                    "ON profile_stars (starred_user_id)"
                ),
            ),
            ("gpu_rack_bays", _exec(CREATE_GPU_RACK_BAYS)),
            ("gpu_rent_pauses", _exec(CREATE_GPU_RENT_PAUSES)),
            ("gpu_free_alerts", _exec(CREATE_GPU_FREE_ALERTS)),
            (
                "gpu_free_alerts by device",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_gpu_free_alerts_device "
                    "ON gpu_free_alerts (gpu_device_id)"
                ),
            ),
            ("pod_events", _exec(CREATE_POD_EVENTS)),
            (
                "pod_events by user",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_pod_events_user "
                    "ON pod_events (user_id, at DESC)"
                ),
            ),
            ("host_reviews", _exec(CREATE_HOST_REVIEWS)),
            (
                "host_reviews by host",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_host_reviews_host "
                    "ON host_reviews (host_user_id, created_at DESC) WHERE hidden_at IS NULL"
                ),
            ),
            (
                "host_reviews by reviewer",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_host_reviews_reviewer "
                    "ON host_reviews (reviewer_id)"
                ),
            ),
            ("host_review_tags", _exec(CREATE_HOST_REVIEW_TAGS)),
            ("partner_declared_facts", _exec(CREATE_PARTNER_DECLARED_FACTS)),
        ],
        tables=TABLES,
    )
    apply_in_own_transactions(
        [
            (
                "jobs pinned_gpu_device_id",
                _exec("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS pinned_gpu_device_id UUID"),
            ),
        ],
        tables=("jobs",),
    )


def downgrade():
    apply_in_own_transactions(
        [
            (
                "jobs drop pinned_gpu_device_id",
                _exec("ALTER TABLE jobs DROP COLUMN IF EXISTS pinned_gpu_device_id"),
            ),
        ],
        tables=("jobs",),
    )
    apply_in_own_transactions(
        [
            ("drop partner_declared_facts", _exec("DROP TABLE IF EXISTS partner_declared_facts")),
            ("drop host_review_tags", _exec("DROP TABLE IF EXISTS host_review_tags")),
            ("drop host_reviews", _exec("DROP TABLE IF EXISTS host_reviews")),
            ("drop pod_events", _exec("DROP TABLE IF EXISTS pod_events")),
            ("drop gpu_free_alerts", _exec("DROP TABLE IF EXISTS gpu_free_alerts")),
            ("drop gpu_rent_pauses", _exec("DROP TABLE IF EXISTS gpu_rent_pauses")),
            ("drop gpu_rack_bays", _exec("DROP TABLE IF EXISTS gpu_rack_bays")),
            ("drop profile_stars", _exec("DROP TABLE IF EXISTS profile_stars")),
            ("drop profile_showcase", _exec("DROP TABLE IF EXISTS profile_showcase")),
            ("drop user_badges", _exec("DROP TABLE IF EXISTS user_badges")),
            ("drop user_profiles", _exec("DROP TABLE IF EXISTS user_profiles")),
        ],
        tables=TABLES,
    )
