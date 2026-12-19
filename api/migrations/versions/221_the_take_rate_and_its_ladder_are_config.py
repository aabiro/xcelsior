"""The take rate is a setting in the pricing config: one flat take, or one per ladder level.

The definitive billing rules, "The take rate and the host ladder" (decided
December 16; the ladder December 19, owner decision 8, final): every part of
the take is a setting in ``pricing_configs`` that changes without code.

**New columns on ``pricing_configs``:**

* ``take_rate_bp``: the flat take every host pays while the ladder is off,
  above 0 and below 10000 (``ck_pricing_configs_take_rate``).
* ``take_ladder_on``: the switch between the flat take and the ladder.
* ``take_ladder_json``: one take per ladder level, ``{"operator", "veteran",
  "elite", "zenith"}`` in basis points. ``pricing_take_ladder_is_valid``
  (``ck_pricing_configs_take_ladder``) refuses a missing or extra level, a take
  outside 0 < bp < 10000, and a level that is taken more than the level below
  it, so moving up never costs a host money.

Every existing version is given the take in force when this runs: the
deployment's ``XCELSIOR_PLATFORM_CUT`` (the variable the code read until now),
or 20% when it is unset, the rate the code shipped with. The switch is off and
every level gets the same take, so turning the ladder on changes nothing
until a level is edited. The columns keep no default: a new config names its
take (``billing/price_book.py`` fills it from the config before it).

**New columns on ``job_attempts``**, beside migration 213's ``take_rate_bp``:
``take_ladder_on`` and ``take_level``, the switch and the ladder level the
run's take was decided with when it was placed. A level is recorded exactly
when the ladder was on (``ck_job_attempts_take_terms``), and
``job_attempt_take_written_once`` lets each go from empty to its value once,
like the rest of the snapshot. Runs placed before this revision keep both
empty: the ladder did not exist, so their take was the flat one.

Each unit is idempotent and runs in its own short-lock transaction. The old
release keeps serving while this runs: it reads none of the new columns and
names none of them when it places a run. Downgrade drops the columns, the
constraints, the trigger and the functions.

The runtime floor moves to 221: placement, the price book and every reader of
the take read these columns.

Revision ID: 221
Revises: 220
"""

import json
import os
import re
from decimal import ROUND_HALF_UP, Decimal

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "221"
down_revision = "220"
branch_labels = None
depends_on = None

#: The ladder levels, lowest first. ``hosts/ladder.py`` (``TIER_KEYS``) and
#: ``core/take_terms.py`` (``LEVELS``) name the same four, and
#: ``tests/test_the_take_rate_and_its_ladder_are_config.py`` keeps them equal.
LEVELS = ("operator", "veteran", "elite", "zenith")

#: The take the code shipped with (decided December 16), for a deployment that
#: never set the variable.
SHIPPED_TAKE_BP = 2000

_FRACTION = re.compile(r"0(\.\d+)?|0?\.\d+")


def take_in_force_bp() -> int:
    """The take the deployment runs with today, in basis points.

    The same rule the code used to read the variable with: a plain decimal
    fraction ("0.20"), or 20% when unset or blank. A value the config would
    refuse stops the migration, changing nothing.
    """
    raw = os.environ.get("XCELSIOR_PLATFORM_CUT", "").strip()
    if not raw:
        return SHIPPED_TAKE_BP
    if not _FRACTION.fullmatch(raw):
        raise RuntimeError(
            "XCELSIOR_PLATFORM_CUT must be a decimal fraction such as 0.20 to be carried "
            f"into the pricing config; got {raw!r}"
        )
    bp = int((Decimal(raw) * 10_000).quantize(Decimal(1), rounding=ROUND_HALF_UP))
    if not 0 < bp < 10_000:
        raise RuntimeError(
            f"XCELSIOR_PLATFORM_CUT={raw!r} is a take of {bp} basis points; the pricing "
            "config takes more than 0 and less than 10000"
        )
    return bp


def _run(*statements: str, params: dict | None = None):
    def run(conn) -> None:
        for statement in statements:
            conn.execute(text(statement), params or {})

    return run


LADDER_FUNCTION = """
    CREATE OR REPLACE FUNCTION pricing_take_ladder_is_valid(ladder jsonb) RETURNS boolean
    LANGUAGE plpgsql IMMUTABLE
    SET search_path = pg_catalog
    AS $$
    DECLARE
        level text;
        below numeric := 10000;
        bp numeric;
    BEGIN
        IF jsonb_typeof(ladder) IS DISTINCT FROM 'object'
           OR (SELECT count(*) FROM jsonb_object_keys(ladder)) <> 4 THEN
            RETURN FALSE;
        END IF;
        FOREACH level IN ARRAY ARRAY['operator', 'veteran', 'elite', 'zenith'] LOOP
            IF jsonb_typeof(ladder -> level) IS DISTINCT FROM 'number' THEN
                RETURN FALSE;
            END IF;
            bp := (ladder ->> level)::numeric;
            IF bp <> trunc(bp) OR bp <= 0 OR bp >= 10000 OR bp > below THEN
                RETURN FALSE;
            END IF;
            below := bp;
        END LOOP;
        RETURN TRUE;
    END $$
"""

# The seed is a whole number checked above, never text from the environment.
ADD_CONFIG_COLUMNS = """
    ALTER TABLE pricing_configs
        ADD COLUMN IF NOT EXISTS take_rate_bp INTEGER NOT NULL DEFAULT {take},
        ADD COLUMN IF NOT EXISTS take_ladder_on BOOLEAN NOT NULL DEFAULT FALSE,
        ADD COLUMN IF NOT EXISTS take_ladder_json JSONB NOT NULL DEFAULT '{ladder}'::jsonb
"""

# Every existing row now holds its value; a new config names its own.
DROP_CONFIG_DEFAULTS = """
    ALTER TABLE pricing_configs
        ALTER COLUMN take_rate_bp DROP DEFAULT,
        ALTER COLUMN take_ladder_on DROP DEFAULT,
        ALTER COLUMN take_ladder_json DROP DEFAULT
"""

ADD_CONFIG_CONSTRAINTS = """
    DO $$
    BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_constraint
                        WHERE conname = 'ck_pricing_configs_take_rate'
                          AND conrelid = 'pricing_configs'::regclass) THEN
            ALTER TABLE pricing_configs ADD CONSTRAINT ck_pricing_configs_take_rate
                CHECK (take_rate_bp > 0 AND take_rate_bp < 10000);
        END IF;
        IF NOT EXISTS (SELECT 1 FROM pg_constraint
                        WHERE conname = 'ck_pricing_configs_take_ladder'
                          AND conrelid = 'pricing_configs'::regclass) THEN
            ALTER TABLE pricing_configs ADD CONSTRAINT ck_pricing_configs_take_ladder
                CHECK (pricing_take_ladder_is_valid(take_ladder_json));
        END IF;
    END $$
"""

ADD_ATTEMPT_COLUMNS = """
    ALTER TABLE job_attempts
        ADD COLUMN IF NOT EXISTS take_ladder_on BOOLEAN,
        ADD COLUMN IF NOT EXISTS take_level TEXT
"""

ADD_ATTEMPT_CONSTRAINT = """
    DO $$
    BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_constraint
                        WHERE conname = 'ck_job_attempts_take_terms'
                          AND conrelid = 'job_attempts'::regclass) THEN
            ALTER TABLE job_attempts ADD CONSTRAINT ck_job_attempts_take_terms CHECK (
                (take_level IS NULL
                 OR take_level IN ('operator', 'veteran', 'elite', 'zenith'))
                AND (take_ladder_on IS NULL OR take_rate_bp IS NOT NULL)
                AND (take_level IS NOT NULL) = (take_ladder_on IS TRUE)
            ) NOT VALID;
        END IF;
    END $$
"""

VALIDATE_ATTEMPT_CONSTRAINT = (
    "ALTER TABLE job_attempts VALIDATE CONSTRAINT ck_job_attempts_take_terms"
)

WRITTEN_ONCE_FUNCTION = """
    CREATE OR REPLACE FUNCTION job_attempt_take_written_once() RETURNS trigger
    LANGUAGE plpgsql
    SET search_path = pg_catalog
    AS $$
    BEGIN
        IF (OLD.take_ladder_on IS NOT NULL
            AND NEW.take_ladder_on IS DISTINCT FROM OLD.take_ladder_on)
           OR (OLD.take_level IS NOT NULL AND NEW.take_level IS DISTINCT FROM OLD.take_level)
        THEN
            RAISE EXCEPTION 'a rental''s take is written once (attempt %)', OLD.attempt_id
                USING ERRCODE = 'check_violation';
        END IF;
        RETURN NEW;
    END $$
"""

WRITTEN_ONCE_TRIGGER = """
    DO $$
    BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_trigger
                        WHERE tgname = 'job_attempt_take_written_once'
                          AND tgrelid = 'job_attempts'::regclass) THEN
            CREATE TRIGGER job_attempt_take_written_once
                BEFORE UPDATE OF take_ladder_on, take_level ON job_attempts
                FOR EACH ROW EXECUTE FUNCTION job_attempt_take_written_once();
        END IF;
    END $$
"""


def upgrade() -> None:
    take = take_in_force_bp()
    ladder = json.dumps({level: take for level in LEVELS})
    apply_in_own_transactions(
        [
            (
                "the take rate and its ladder in the pricing config",
                _run(
                    LADDER_FUNCTION,
                    ADD_CONFIG_COLUMNS.format(take=int(take), ladder=ladder),
                    DROP_CONFIG_DEFAULTS,
                    ADD_CONFIG_CONSTRAINTS,
                ),
            ),
            (
                "the switch and ladder level a run's take was decided with",
                _run(
                    ADD_ATTEMPT_COLUMNS,
                    ADD_ATTEMPT_CONSTRAINT,
                    WRITTEN_ONCE_FUNCTION,
                    WRITTEN_ONCE_TRIGGER,
                ),
            ),
            (
                "every run's take terms checked",
                _run(VALIDATE_ATTEMPT_CONSTRAINT),
            ),
        ],
        tables=("pricing_configs", "job_attempts"),
    )


def downgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "the switch and ladder level a run's take was decided with",
                _run(
                    "DROP TRIGGER IF EXISTS job_attempt_take_written_once ON job_attempts",
                    "DROP FUNCTION IF EXISTS job_attempt_take_written_once()",
                    "ALTER TABLE job_attempts DROP CONSTRAINT IF EXISTS ck_job_attempts_take_terms",
                    "ALTER TABLE job_attempts DROP COLUMN IF EXISTS take_level, "
                    "DROP COLUMN IF EXISTS take_ladder_on",
                ),
            ),
            (
                "the take rate and its ladder in the pricing config",
                _run(
                    "ALTER TABLE pricing_configs DROP CONSTRAINT IF EXISTS "
                    "ck_pricing_configs_take_ladder, DROP CONSTRAINT IF EXISTS "
                    "ck_pricing_configs_take_rate",
                    "ALTER TABLE pricing_configs DROP COLUMN IF EXISTS take_ladder_json, "
                    "DROP COLUMN IF EXISTS take_ladder_on, DROP COLUMN IF EXISTS take_rate_bp",
                    "DROP FUNCTION IF EXISTS pricing_take_ladder_is_valid(jsonb)",
                ),
            ),
        ],
        tables=("pricing_configs", "job_attempts"),
    )
