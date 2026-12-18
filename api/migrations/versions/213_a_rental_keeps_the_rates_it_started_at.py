"""A rental keeps the rates it started at: typed, write-once snapshot columns.

The definitive billing rules ("Rate locks and quotes", "Data model and billing
rules" 1 to 3): a rental's customer rate and host rate are written once, in
the transaction that places it, and billing reads only that snapshot. Until now
the rate lived inside ``job_attempts.placement_explanation`` as JSON, which the
database could neither check nor protect.

**New columns on ``job_attempts``** (rates per GPU-hour, integer micros):

* ``billed_gpu_count``: how many GPUs the rental is billed for.
* ``max_rate_micros``: the most the customer agreed to pay, the rate they were
  shown when they launched.
* ``customer_rate_micros``: what the customer pays: the lower of that and the
  day's rate when the rental starts.
* ``list_rate_micros``: the day's published rate before any deal; host pay is
  worked out from it.
* ``host_rate_micros`` and ``take_rate_bp``: the host's rate, rounded down,
  and the take rate it was worked out with.
* ``payout_topup_micros``: the platform-paid top-up on the host's rate from the
  book's row ("Launch overrides"), zero when there is none. The customer never
  pays it.
* ``price_book_version``: the book the day's rate was read from.

``ck_job_attempts_rate_snapshot`` keeps them consistent: the customer columns
are set together, the customer rate is never above the rate shown nor the
list rate, and a host rate is never above the list rate nor set without its
take rate and top-up. ``fk_job_attempts_price_book`` names a published book.

**``job_attempt_rates_written_once``** refuses any change to a column that has
a value; a column may only go from empty to its value, once.

``payout_splits`` also records attempt attribution and a separately accounted
platform subsidy. A frozen host earning may exceed the renter's charge when
the rental starts below list price, so the existing non-negative exact-money
constraint includes the subsidy rather than capping the host share or hiding
it in rounding. These payout columns ship at 213 because this release runs
against schema 213 during the staged cutover.

The old scheduler remains live while revision 213 is applied. A before-insert
bridge copies the same legacy launch or serverless quote for attempts that
scheduler creates after the backfill and before the new scheduler starts.

Attempts placed before this revision get their customer columns from their own
frozen quote: a launch's from its placement explanation, a serverless worker's
from its job's admitted quote. Their host columns and book stay empty: the take
rate in force when they ran is not recorded per attempt, and their rate was not
read from a book. An attempt with no billing snapshot has no owner to bill and
stays empty.

Each unit is idempotent and runs in its own short-lock transaction. Downgrade
drops the trigger, the constraints and the columns.

The runtime floor moves to 213: placement writes these columns and billing
reads them.

Revision ID: 213
Revises: 212
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "213"
down_revision = "212"
branch_labels = None
depends_on = None

#: The snapshot columns. ``control_plane/attempt_billing.py`` names the same
#: columns and ``tests/test_a_rental_keeps_the_rates_it_started_at.py`` fails if
#: they differ. (Not named ``COLUMNS``: that name is reserved, by the retired-
#: columns scan, for lists of columns a migration drops.)
SNAPSHOT_COLUMNS = (
    ("billed_gpu_count", "integer"),
    ("max_rate_micros", "bigint"),
    ("customer_rate_micros", "bigint"),
    ("list_rate_micros", "bigint"),
    ("host_rate_micros", "bigint"),
    ("payout_topup_micros", "bigint"),
    ("take_rate_bp", "integer"),
    ("price_book_version", "bigint"),
)

ADD_COLUMNS = "ALTER TABLE job_attempts " + ", ".join(
    f"ADD COLUMN IF NOT EXISTS {name} {kind}" for name, kind in SNAPSHOT_COLUMNS
)

CHECK = """
ALTER TABLE job_attempts ADD CONSTRAINT ck_job_attempts_rate_snapshot CHECK (
    (billed_gpu_count IS NULL) = (customer_rate_micros IS NULL)
    AND (max_rate_micros IS NULL) = (customer_rate_micros IS NULL)
    AND (list_rate_micros IS NULL) = (customer_rate_micros IS NULL)
    AND (host_rate_micros IS NULL) = (take_rate_bp IS NULL)
    AND (host_rate_micros IS NULL) = (payout_topup_micros IS NULL)
    AND (host_rate_micros IS NULL OR customer_rate_micros IS NOT NULL)
    AND (price_book_version IS NULL OR customer_rate_micros IS NOT NULL)
    AND (billed_gpu_count IS NULL OR billed_gpu_count >= 1)
    AND (customer_rate_micros IS NULL
         OR (customer_rate_micros > 0
             AND customer_rate_micros <= max_rate_micros
             AND customer_rate_micros <= list_rate_micros))
    AND (host_rate_micros IS NULL
         OR (host_rate_micros >= 0 AND host_rate_micros <= list_rate_micros
             AND payout_topup_micros >= 0
             AND take_rate_bp >= 0 AND take_rate_bp < 10000))
) NOT VALID
"""

FOREIGN_KEY = """
ALTER TABLE job_attempts ADD CONSTRAINT fk_job_attempts_price_book
    FOREIGN KEY (price_book_version) REFERENCES price_books (book_version) NOT VALID
"""

_CHANGED = "\n       OR ".join(
    f"(OLD.{name} IS NOT NULL AND NEW.{name} IS DISTINCT FROM OLD.{name})"
    for name, _ in SNAPSHOT_COLUMNS
)

FUNCTION = f"""
CREATE OR REPLACE FUNCTION job_attempt_rates_written_once() RETURNS trigger
LANGUAGE plpgsql
SET search_path = pg_catalog
AS $$
BEGIN
    IF {_CHANGED}
    THEN
        RAISE EXCEPTION 'a rental''s rates are written once (attempt %)', OLD.attempt_id
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END $$
"""

TRIGGER = f"""
CREATE TRIGGER job_attempt_rates_written_once
    BEFORE UPDATE OF {", ".join(name for name, _ in SNAPSHOT_COLUMNS)}
    ON job_attempts FOR EACH ROW EXECUTE FUNCTION job_attempt_rates_written_once()
"""

PAYOUT_MONEY_CHECK = """
ALTER TABLE payout_splits
    ADD CONSTRAINT ck_payout_splits_exact_money CHECK (
        source_total_micros >= 0
        AND total_micros >= 0
        AND provider_share_micros >= 0
        AND platform_share_micros >= 0
        AND gst_hst_micros >= 0
        AND platform_subsidy_micros >= 0
        AND source_total_micros + platform_subsidy_micros + rounding_adjustment_micros
            = total_micros
        AND provider_share_micros + platform_share_micros = total_micros
    ) NOT VALID
"""

# Until the old scheduler is restarted, its INSERT does not name these columns.
# Copy the frozen legacy quote on INSERT so attempts created after the backfill
# are billable by the new readers as soon as they are activated.
LEGACY_INSERT_FUNCTION = """
CREATE OR REPLACE FUNCTION job_attempt_rates_legacy_insert() RETURNS trigger
LANGUAGE plpgsql
SET search_path = pg_catalog
AS $$
DECLARE
    rate_quote jsonb;
    gpu_count numeric;
    rate numeric;
BEGIN
    IF NEW.customer_rate_micros IS NOT NULL
       OR jsonb_typeof(NEW.placement_explanation->'billing_snapshot')
              IS DISTINCT FROM 'object'
    THEN
        RETURN NEW;
    END IF;

    rate_quote := NEW.placement_explanation->'billing_snapshot'->'service_tier_quote';
    IF jsonb_typeof(rate_quote) = 'object'
       AND jsonb_typeof(rate_quote->'num_gpus') = 'number'
       AND jsonb_typeof(rate_quote->'unit_amount_micros') = 'number'
    THEN
        gpu_count := (rate_quote->>'num_gpus')::numeric;
        rate := (rate_quote->>'unit_amount_micros')::numeric;
    ELSE
        SELECT j.spec->'serverless_billing_quote'
          INTO rate_quote
          FROM public.jobs j
         WHERE j.job_id = NEW.job_id;
        IF jsonb_typeof(rate_quote) = 'object'
           AND jsonb_typeof(rate_quote->'gpu_count') = 'number'
           AND jsonb_typeof(rate_quote->'rate_per_gpu_micros') = 'number'
        THEN
            gpu_count := (rate_quote->>'gpu_count')::numeric;
            rate := (rate_quote->>'rate_per_gpu_micros')::numeric;
        END IF;
    END IF;

    IF gpu_count IS NULL OR rate IS NULL
       OR gpu_count < 1 OR gpu_count > 2147483647 OR gpu_count <> trunc(gpu_count)
       OR rate < 1 OR rate > 9223372036854775807 OR rate <> trunc(rate)
    THEN
        RETURN NEW;
    END IF;

    NEW.billed_gpu_count := gpu_count::integer;
    NEW.max_rate_micros := rate::bigint;
    NEW.customer_rate_micros := rate::bigint;
    NEW.list_rate_micros := rate::bigint;
    RETURN NEW;
END $$
"""

LEGACY_INSERT_TRIGGER = """
CREATE TRIGGER job_attempt_rates_legacy_insert
    BEFORE INSERT ON job_attempts FOR EACH ROW
    EXECUTE FUNCTION job_attempt_rates_legacy_insert()
"""

_WHOLE = "({value})::numeric = trunc(({value})::numeric)"

#: A placed launch: the rate and GPU count of the quote frozen in its own
#: placement explanation.
BACKFILL_LAUNCHES = f"""
UPDATE job_attempts a
   SET billed_gpu_count = (q.quote->>'num_gpus')::integer,
       max_rate_micros = (q.quote->>'unit_amount_micros')::bigint,
       customer_rate_micros = (q.quote->>'unit_amount_micros')::bigint,
       list_rate_micros = (q.quote->>'unit_amount_micros')::bigint
  FROM (SELECT attempt_id,
               placement_explanation->'billing_snapshot'->'service_tier_quote' AS quote
          FROM job_attempts
         WHERE customer_rate_micros IS NULL) q
 WHERE a.attempt_id = q.attempt_id
   AND jsonb_typeof(q.quote) = 'object'
   AND jsonb_typeof(q.quote->'num_gpus') = 'number'
   AND jsonb_typeof(q.quote->'unit_amount_micros') = 'number'
   AND (q.quote->>'num_gpus')::numeric >= 1
   AND (q.quote->>'num_gpus')::numeric <= 2147483647
   AND (q.quote->>'unit_amount_micros')::numeric > 0
   AND (q.quote->>'unit_amount_micros')::numeric <= 9223372036854775807
   AND {_WHOLE.format(value="q.quote->>'num_gpus'")}
   AND {_WHOLE.format(value="q.quote->>'unit_amount_micros'")}
"""

#: A placed serverless worker: the rate per GPU and GPU count its endpoint
#: admitted, frozen in its job's spec.
BACKFILL_SERVERLESS = f"""
UPDATE job_attempts a
   SET billed_gpu_count = (q.quote->>'gpu_count')::integer,
       max_rate_micros = (q.quote->>'rate_per_gpu_micros')::bigint,
       customer_rate_micros = (q.quote->>'rate_per_gpu_micros')::bigint,
       list_rate_micros = (q.quote->>'rate_per_gpu_micros')::bigint
  FROM (SELECT ja.attempt_id, j.spec->'serverless_billing_quote' AS quote
          FROM job_attempts ja JOIN jobs j ON j.job_id = ja.job_id
         WHERE ja.customer_rate_micros IS NULL
           AND jsonb_typeof(ja.placement_explanation->'billing_snapshot') = 'object') q
 WHERE a.attempt_id = q.attempt_id
   AND jsonb_typeof(q.quote) = 'object'
   AND jsonb_typeof(q.quote->'gpu_count') = 'number'
   AND jsonb_typeof(q.quote->'rate_per_gpu_micros') = 'number'
   AND (q.quote->>'gpu_count')::numeric >= 1
   AND (q.quote->>'gpu_count')::numeric <= 2147483647
   AND (q.quote->>'rate_per_gpu_micros')::numeric > 0
   AND (q.quote->>'rate_per_gpu_micros')::numeric <= 9223372036854775807
   AND {_WHOLE.format(value="q.quote->>'gpu_count'")}
   AND {_WHOLE.format(value="q.quote->>'rate_per_gpu_micros'")}
"""


def _run(*statements: str):
    def unit(conn) -> None:
        for statement in statements:
            conn.execute(text(statement))

    return unit


def _constraint_exists(conn, name: str) -> bool:
    return (
        conn.execute(
            text("SELECT 1 FROM pg_constraint WHERE conname = :name"), {"name": name}
        ).first()
        is not None
    )


def _constrain(conn) -> None:
    if not _constraint_exists(conn, "ck_job_attempts_rate_snapshot"):
        conn.execute(text(CHECK))
    if not _constraint_exists(conn, "fk_job_attempts_price_book"):
        conn.execute(text(FOREIGN_KEY))
    conn.execute(text(FUNCTION))
    conn.execute(text("DROP TRIGGER IF EXISTS job_attempt_rates_written_once ON job_attempts"))
    conn.execute(text(TRIGGER))


def _payout_terms(conn) -> None:
    conn.execute(
        text(
            "ALTER TABLE payout_splits "
            "ADD COLUMN IF NOT EXISTS platform_subsidy_micros BIGINT NOT NULL DEFAULT 0"
        )
    )
    conn.execute(text("ALTER TABLE payout_splits ADD COLUMN IF NOT EXISTS attempt_id UUID"))
    conn.execute(
        text("ALTER TABLE payout_splits DROP CONSTRAINT IF EXISTS ck_payout_splits_exact_money")
    )
    conn.execute(text(PAYOUT_MONEY_CHECK))


def _validate_payout_terms(conn) -> None:
    # Separate unit, as the job_attempts checks above: VALIDATE CONSTRAINT
    # holds only SHARE UPDATE EXCLUSIVE, so payout reads and writes continue
    # while it scans, instead of waiting behind the ACCESS EXCLUSIVE lock
    # the constraint swap needed until it committed.
    conn.execute(text("ALTER TABLE payout_splits VALIDATE CONSTRAINT ck_payout_splits_exact_money"))


def _index_payout_terms(conn) -> None:
    conn.execute(
        text(
            "CREATE INDEX IF NOT EXISTS idx_payout_splits_attempt "
            "ON payout_splits (job_id, attempt_id) WHERE attempt_id IS NOT NULL"
        )
    )


def _drop_payout_terms(conn) -> None:
    used = conn.execute(
        text(
            "SELECT EXISTS (SELECT 1 FROM payout_splits "
            "WHERE platform_subsidy_micros <> 0 OR attempt_id IS NOT NULL)"
        )
    ).scalar()
    if used:
        raise RuntimeError(
            "cannot drop provider payout subsidies or attempt attribution after earnings accrue"
        )
    conn.execute(text("DROP INDEX IF EXISTS idx_payout_splits_attempt"))
    conn.execute(
        text("ALTER TABLE payout_splits DROP CONSTRAINT IF EXISTS ck_payout_splits_exact_money")
    )
    conn.execute(text("""
            ALTER TABLE payout_splits
              ADD CONSTRAINT ck_payout_splits_exact_money
              CHECK (
                  source_total_micros >= 0
                  AND total_micros >= 0
                  AND provider_share_micros >= 0
                  AND platform_share_micros >= 0
                  AND gst_hst_micros >= 0
                  AND source_total_micros + rounding_adjustment_micros = total_micros
                  AND provider_share_micros + platform_share_micros = total_micros
              ) NOT VALID
        """))
    conn.execute(text("ALTER TABLE payout_splits DROP COLUMN IF EXISTS attempt_id"))
    conn.execute(text("ALTER TABLE payout_splits DROP COLUMN IF EXISTS platform_subsidy_micros"))


def upgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "rate snapshot columns and old scheduler insert bridge",
                _run(
                    ADD_COLUMNS,
                    LEGACY_INSERT_FUNCTION,
                    "DROP TRIGGER IF EXISTS job_attempt_rates_legacy_insert ON job_attempts",
                    LEGACY_INSERT_TRIGGER,
                ),
            ),
            ("rates from each earlier launch's own quote", _run(BACKFILL_LAUNCHES)),
            ("rates from each earlier serverless worker's quote", _run(BACKFILL_SERVERLESS)),
            ("rate snapshot checks and write-once trigger", _constrain),
            (
                "rate snapshot checks validated",
                _run(
                    "ALTER TABLE job_attempts VALIDATE CONSTRAINT ck_job_attempts_rate_snapshot",
                    "ALTER TABLE job_attempts VALIDATE CONSTRAINT fk_job_attempts_price_book",
                ),
            ),
        ],
        tables=("job_attempts",),
    )
    apply_in_own_transactions(
        [
            ("attempt-attributed provider earnings", _payout_terms),
            ("attempt-attributed provider earnings check validated", _validate_payout_terms),
            ("attempt-attributed provider earnings index", _index_payout_terms),
        ],
        tables=("payout_splits",),
    )


def downgrade() -> None:
    apply_in_own_transactions(
        [("provider payout terms are unused", _drop_payout_terms)],
        tables=("payout_splits",),
    )
    apply_in_own_transactions(
        [
            (
                "rate snapshot columns",
                _run(
                    "DROP TRIGGER IF EXISTS job_attempt_rates_written_once ON job_attempts",
                    "DROP TRIGGER IF EXISTS job_attempt_rates_legacy_insert ON job_attempts",
                    "DROP FUNCTION IF EXISTS job_attempt_rates_written_once()",
                    "DROP FUNCTION IF EXISTS job_attempt_rates_legacy_insert()",
                    "ALTER TABLE job_attempts "
                    "DROP CONSTRAINT IF EXISTS fk_job_attempts_price_book, "
                    "DROP CONSTRAINT IF EXISTS ck_job_attempts_rate_snapshot",
                    "ALTER TABLE job_attempts "
                    + ", ".join(f"DROP COLUMN IF EXISTS {name}" for name, _ in SNAPSHOT_COLUMNS),
                ),
            )
        ],
        tables=("job_attempts",),
    )
