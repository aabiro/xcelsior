"""A job that can still run is on demand, and a marketplace listing names no price.

Xcelsior rents GPUs on demand only, at one published rate per GPU model. Two
things in the schema still said otherwise:

**Jobs.** ``jobs.pricing_mode`` accepted ``reserved``. No Reserved rental is on
sale, so a job that can still run is ``on_demand``. A finished job (completed,
failed, cancelled or terminated) keeps the mode it ran under, so its record
still says how it was billed; nothing here rewrites one. The upgrade stops
before changing anything if a job that has not finished carries ``reserved``:
that job needs a person to end or relaunch it on demand.

**Listings.** A marketplace listing (the ``state`` row the scheduler keeps the
listings in) stored a ``price_per_hour`` its host typed in, which nothing
billed: a launch is billed the published rate for its GPU model. The key is
removed from every stored listing.

The downgrade lets ``jobs.pricing_mode`` accept ``reserved`` on any job again,
as the release before this one expects. It does not put the listings' old
asking prices back.

Revision ID: 207
Revises: 206
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "207"
down_revision = "206"
branch_labels = None
depends_on = None

# The finished statuses appear in both statements below; keep them the same.
_LIVE_RESERVED = """SELECT job_id, status FROM jobs
    WHERE pricing_mode = 'reserved'
      AND status NOT IN ('completed','failed','cancelled','terminated')
    ORDER BY job_id LIMIT 20"""

_LISTINGS_WITH_A_PRICE = """namespace LIKE '%marketplace.json'
    AND jsonb_typeof(payload) = 'array'
    AND EXISTS (
        SELECT 1 FROM jsonb_array_elements(payload) AS listing
         WHERE jsonb_typeof(listing) = 'object' AND listing ? 'price_per_hour'
    )"""

_STRIP_LISTING_PRICES = """UPDATE state SET payload = (
           SELECT jsonb_agg(
                      CASE WHEN jsonb_typeof(listing) = 'object'
                           THEN listing - 'price_per_hour' ELSE listing END
                      ORDER BY position)
             FROM jsonb_array_elements(payload) WITH ORDINALITY AS t(listing, position))
     WHERE """ + _LISTINGS_WITH_A_PRICE


def _refuse_live_reserved_jobs(conn) -> None:
    rows = conn.execute(text(_LIVE_RESERVED)).fetchall()
    if rows:
        listed = ", ".join(f"{r[0]} ({r[1]})" for r in rows)
        raise RuntimeError(
            "Migration 207 refuses to run: these jobs carry the reserved pricing mode "
            f"and have not finished: {listed}. End or relaunch them on demand, then "
            "run the migration again."
        )


def _jobs(conn) -> None:
    _refuse_live_reserved_jobs(conn)
    conn.execute(text("ALTER TABLE jobs DROP CONSTRAINT IF EXISTS jobs_pricing_mode_check"))
    conn.execute(
        text(
            "ALTER TABLE jobs ADD CONSTRAINT jobs_pricing_mode_check "
            "CHECK (pricing_mode = 'on_demand' "
            "OR status IN ('completed','failed','cancelled','terminated')) NOT VALID"
        )
    )
    conn.execute(text("ALTER TABLE jobs VALIDATE CONSTRAINT jobs_pricing_mode_check"))


def _listings(conn) -> None:
    conn.execute(text(_STRIP_LISTING_PRICES))


def upgrade():
    # Before anything commits, so a refusal leaves the schema as it was.
    apply_in_own_transactions(
        [("refuse live reserved jobs", _refuse_live_reserved_jobs)],
        tables=("jobs",),
    )
    apply_in_own_transactions(
        [("a job that can run is on demand", _jobs)],
        tables=("jobs",),
    )
    apply_in_own_transactions(
        [("a listing names no price", _listings)],
        tables=("state",),
    )


def _downgrade_jobs(conn) -> None:
    conn.execute(text("ALTER TABLE jobs DROP CONSTRAINT IF EXISTS jobs_pricing_mode_check"))
    conn.execute(
        text(
            "ALTER TABLE jobs ADD CONSTRAINT jobs_pricing_mode_check "
            "CHECK (pricing_mode IN ('on_demand','reserved'))"
        )
    )


def downgrade():
    apply_in_own_transactions(
        [("jobs accept reserved again", _downgrade_jobs)],
        tables=("jobs",),
    )
