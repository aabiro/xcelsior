"""Every rental is priced at its GPU's one published rate, and no Reserved term is on sale.

The definitive billing rules set one published rate per GPU model. The
Standard, Premium and Dedicated service tiers, the GPU-exclusive add-on and the
paid queue bids are gone, and the old 1-month, 3-month and 1-year Reserved
terms are not sold. This removes what only they used:

* ``queue_bid_events`` (148), the record of each paid bid at submission and
  claim, and ``jobs.queue_entered_at`` with its ``queue_bid_track_entry``
  trigger, which timed a bid's aging.
* ``reservations`` (005), written by ``POST /api/v2/marketplace/reservations``,
  and ``reserved_commitments`` (032), written by ``POST /api/pricing/reserve``.
  Neither ever charged money or held capacity.
* ``reputation_scores.pricing_premium_pct`` (004). A reputation tier changes a
  host's visibility, never the rate: Xcelsior sets one rate per GPU model.
* The ``gpu_pricing`` rows of the deleted tiers and Reserved terms. Their
  ``stripe_compute_prices`` identities stay, inactive, so a Price id seen in an
  old record still resolves.

Each unit is idempotent and runs in its own short-lock transaction. Downgrade
re-creates the tables, columns and trigger empty; the deleted ``gpu_pricing``
rows come back only by re-importing the Stripe catalog.

Revision ID: 206
Revises: 205
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "206"
down_revision = "205"
branch_labels = None
depends_on = None


def _run(*statements: str):
    def run(conn) -> None:
        for statement in statements:
            conn.execute(text(statement))

    return run


def upgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "jobs queue entry time",
                _run(
                    "DROP TRIGGER IF EXISTS queue_bid_track_entry ON jobs",
                    "DROP FUNCTION IF EXISTS queue_bid_track_entry()",
                    "ALTER TABLE jobs DROP COLUMN IF EXISTS queue_entered_at",
                ),
            ),
            ("queue_bid_events", _run("DROP TABLE IF EXISTS queue_bid_events")),
            ("reservations", _run("DROP TABLE IF EXISTS reservations")),
            ("reserved_commitments", _run("DROP TABLE IF EXISTS reserved_commitments")),
            (
                "reputation_scores",
                _run("ALTER TABLE reputation_scores DROP COLUMN IF EXISTS pricing_premium_pct"),
            ),
            (
                "gpu_pricing",
                # 'standard' is the one catalog tier a launch is priced from
                # (``rate_quote.RATE_TIER``).
                _run(
                    "DELETE FROM gpu_pricing "
                    "WHERE tier <> 'standard' OR pricing_mode LIKE 'reserved%'"
                ),
            ),
            (
                "stripe_compute_prices",
                _run("""UPDATE stripe_compute_prices s SET active = FALSE
                         WHERE s.active AND NOT EXISTS (
                               SELECT 1 FROM gpu_pricing g
                                WHERE g.stripe_price_id = s.stripe_price_id)"""),
            ),
        ],
        tables=[
            "jobs",
            "queue_bid_events",
            "reservations",
            "reserved_commitments",
            "reputation_scores",
            "gpu_pricing",
            "stripe_compute_prices",
        ],
    )


_QUEUE_BID_EVENTS = """CREATE TABLE IF NOT EXISTS queue_bid_events (
    event_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK(event_type IN ('submitted','claimed')),
    claim_number BIGINT NOT NULL DEFAULT 0,
    service_tier TEXT NOT NULL,
    effective_tier INTEGER NOT NULL CHECK(effective_tier BETWEEN 1 AND 3),
    bid_price_id TEXT REFERENCES stripe_compute_prices(stripe_price_id),
    bid_units BIGINT NOT NULL CHECK(bid_units>=0),
    bid_micros BIGINT NOT NULL CHECK(bid_micros>=0),
    aging_steps BIGINT NOT NULL DEFAULT 0,
    aging_credit_micros NUMERIC(30,0) NOT NULL DEFAULT 0,
    queue_seconds NUMERIC(30,6) NOT NULL DEFAULT 0,
    policy_version TEXT NOT NULL,
    pricing_snapshot JSONB NOT NULL,
    ordering_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    UNIQUE(job_id,event_type,claim_number)
)"""

_QUEUE_BID_GRANTS = """DO $price_roles$ BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='xcelsior_api') THEN GRANT SELECT, INSERT ON queue_bid_events TO xcelsior_api; END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='xcelsior_scheduler') THEN GRANT SELECT, INSERT ON queue_bid_events TO xcelsior_scheduler; END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='xcelsior_reconciler') THEN GRANT SELECT, INSERT ON queue_bid_events TO xcelsior_reconciler; END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='xcelsior_billing') THEN GRANT SELECT ON queue_bid_events TO xcelsior_billing; END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='xcelsior_projector') THEN GRANT SELECT ON queue_bid_events TO xcelsior_projector; END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='xcelsior_readonly') THEN GRANT SELECT ON queue_bid_events TO xcelsior_readonly; END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='xcelsior_migrator') THEN GRANT ALL PRIVILEGES ON queue_bid_events TO xcelsior_migrator; END IF;
END $price_roles$;"""

_QUEUE_ENTRY_TRIGGER = """CREATE OR REPLACE FUNCTION queue_bid_track_entry() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.spec->'service_tier_quote'->>'policy_version'='service-tiers-v1' AND NEW.phase='pending' THEN
        IF TG_OP='INSERT' THEN
            NEW.queue_entered_at := clock_timestamp();
        ELSIF OLD.phase IS DISTINCT FROM 'pending' THEN
            NEW.queue_entered_at := clock_timestamp();
        ELSE
            NEW.queue_entered_at := COALESCE(NEW.queue_entered_at,OLD.queue_entered_at,OLD.queued_at,clock_timestamp());
        END IF;
    END IF;
    RETURN NEW;
END $$"""


def downgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "reputation_scores",
                _run(
                    "ALTER TABLE reputation_scores ADD COLUMN IF NOT EXISTS "
                    "pricing_premium_pct DOUBLE PRECISION DEFAULT 0"
                ),
            ),
            (
                "reserved_commitments",
                _run(
                    """CREATE TABLE IF NOT EXISTS reserved_commitments (
                        commitment_id TEXT PRIMARY KEY,
                        customer_id TEXT NOT NULL,
                        commitment_type TEXT NOT NULL,
                        gpu_model TEXT NOT NULL,
                        quantity INTEGER NOT NULL DEFAULT 1,
                        province TEXT,
                        discount_pct DOUBLE PRECISION NOT NULL,
                        min_hours_per_day DOUBLE PRECISION NOT NULL DEFAULT 0,
                        status TEXT NOT NULL DEFAULT 'active',
                        created_at DOUBLE PRECISION NOT NULL,
                        start_at DOUBLE PRECISION NOT NULL,
                        end_at DOUBLE PRECISION NOT NULL,
                        base_rate_micros BIGINT,
                        discounted_rate_micros BIGINT
                    )""",
                    "CREATE INDEX IF NOT EXISTS idx_reserved_commitments_customer "
                    "ON reserved_commitments (customer_id, status)",
                ),
            ),
            (
                "reservations",
                _run(
                    """CREATE TABLE IF NOT EXISTS reservations (
                        reservation_id TEXT PRIMARY KEY,
                        customer_id TEXT NOT NULL,
                        gpu_model TEXT NOT NULL,
                        gpu_count INTEGER DEFAULT 1,
                        period_months INTEGER NOT NULL,
                        discount_pct DOUBLE PRECISION NOT NULL,
                        starts_at DOUBLE PRECISION NOT NULL,
                        ends_at DOUBLE PRECISION NOT NULL,
                        status TEXT DEFAULT 'active',
                        created_at DOUBLE PRECISION NOT NULL,
                        monthly_rate_micros BIGINT
                    )""",
                    "CREATE INDEX IF NOT EXISTS idx_reservations_customer "
                    "ON reservations (customer_id)",
                    "CREATE INDEX IF NOT EXISTS idx_reservations_active "
                    "ON reservations (customer_id, gpu_model) WHERE status = 'active'",
                ),
            ),
            (
                "queue_bid_events",
                _run(
                    _QUEUE_BID_EVENTS,
                    "CREATE INDEX IF NOT EXISTS queue_bid_events_tenant_time "
                    "ON queue_bid_events(tenant_id,recorded_at)",
                    "CREATE INDEX IF NOT EXISTS queue_bid_events_policy_time "
                    "ON queue_bid_events(policy_version,recorded_at)",
                    _QUEUE_BID_GRANTS,
                ),
            ),
            (
                "jobs queue entry time",
                _run(
                    "ALTER TABLE jobs ADD COLUMN IF NOT EXISTS queue_entered_at TIMESTAMPTZ",
                    _QUEUE_ENTRY_TRIGGER,
                    "DROP TRIGGER IF EXISTS queue_bid_track_entry ON jobs",
                    "CREATE TRIGGER queue_bid_track_entry BEFORE INSERT OR UPDATE ON jobs "
                    "FOR EACH ROW EXECUTE FUNCTION queue_bid_track_entry()",
                ),
            ),
        ],
        tables=[
            "reputation_scores",
            "reserved_commitments",
            "reservations",
            "queue_bid_events",
            "jobs",
        ],
    )
