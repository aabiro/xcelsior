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
#: they differ.
COLUMNS = (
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
    f"ADD COLUMN IF NOT EXISTS {name} {kind}" for name, kind in COLUMNS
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
    f"(OLD.{name} IS NOT NULL AND NEW.{name} IS DISTINCT FROM OLD.{name})" for name, _ in COLUMNS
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
    BEFORE UPDATE OF {", ".join(name for name, _ in COLUMNS)}
    ON job_attempts FOR EACH ROW EXECUTE FUNCTION job_attempt_rates_written_once()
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
   AND (q.quote->>'unit_amount_micros')::numeric > 0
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
   AND (q.quote->>'rate_per_gpu_micros')::numeric > 0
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


def upgrade() -> None:
    apply_in_own_transactions(
        [
            ("rate snapshot columns", _run(ADD_COLUMNS)),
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


def downgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "rate snapshot columns",
                _run(
                    "DROP TRIGGER IF EXISTS job_attempt_rates_written_once ON job_attempts",
                    "DROP FUNCTION IF EXISTS job_attempt_rates_written_once()",
                    "ALTER TABLE job_attempts "
                    "DROP CONSTRAINT IF EXISTS fk_job_attempts_price_book, "
                    "DROP CONSTRAINT IF EXISTS ck_job_attempts_rate_snapshot",
                    "ALTER TABLE job_attempts "
                    + ", ".join(f"DROP COLUMN IF EXISTS {name}" for name, _ in COLUMNS),
                ),
            )
        ],
        tables=("job_attempts",),
    )
