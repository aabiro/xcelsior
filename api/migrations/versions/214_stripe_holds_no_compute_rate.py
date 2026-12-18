"""Stripe holds no compute rate: the imported compute catalog's tables go.

Decision D3 of the definitive billing rules makes the daily price book the
only rate source; Stripe takes payments and quantity-only meters. Every launch
is quoted from the live book (``rate_quote.gpu_rate``), and nothing reads or
writes the two tables the Stripe compute catalog import filled:

* ``gpu_pricing`` (one row per GPU variant, tier and pricing mode, with its
  ``base_rate_micros`` and ``stripe_price_id``), the rate every launch used to
  be quoted from;
* ``stripe_compute_prices`` (147), the immutable copies of the Stripe Prices
  those rows pointed at, and its ``stripe_compute_price_immutable`` trigger
  function.

Both tables are dropped, with the trigger function. A rental keeps the rates
it was placed at in its own columns on ``job_attempts`` (213), so no run or
invoice reads either table.

This is a contract step: the release before it quotes every launch from
``gpu_pricing``, so apply it once this release is serving.

Downgrade re-creates both tables empty, in their last shape, with the trigger;
the rows the import wrote are not restored (the import itself is deleted).

Revision ID: 214
Revises: 213
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "214"
down_revision = "213"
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
                "the compute catalog tables",
                _run(
                    # gpu_pricing references stripe_compute_prices, so it goes first.
                    "DROP TABLE IF EXISTS gpu_pricing",
                    "DROP TABLE IF EXISTS stripe_compute_prices",
                    "DROP FUNCTION IF EXISTS stripe_compute_price_immutable()",
                ),
            ),
        ],
        tables=("gpu_pricing", "stripe_compute_prices"),
    )


def downgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "the compute catalog tables",
                _run(
                    """CREATE TABLE IF NOT EXISTS stripe_compute_prices (
                        stripe_price_id    TEXT PRIMARY KEY,
                        tenant_id          TEXT NOT NULL DEFAULT 'xcelsior-platform'
                                           CHECK (tenant_id = 'xcelsior-platform'),
                        stripe_product_id  TEXT NOT NULL,
                        lookup_key         TEXT NOT NULL,
                        unit_amount_micros BIGINT NOT NULL CHECK (unit_amount_micros > 0),
                        currency           TEXT NOT NULL DEFAULT 'CAD' CHECK (currency = 'CAD'),
                        livemode           BOOLEAN NOT NULL,
                        catalog_version    TEXT NOT NULL,
                        active             BOOLEAN NOT NULL DEFAULT TRUE,
                        imported_at        TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
                    )""",
                    "CREATE UNIQUE INDEX IF NOT EXISTS stripe_compute_prices_active_lookup "
                    "ON stripe_compute_prices (lookup_key) WHERE active",
                    "CREATE INDEX IF NOT EXISTS stripe_compute_prices_tenant "
                    "ON stripe_compute_prices (tenant_id, lookup_key)",
                    """CREATE OR REPLACE FUNCTION stripe_compute_price_immutable()
                    RETURNS trigger LANGUAGE plpgsql AS $$
                    BEGIN
                        IF TG_OP='DELETE' THEN
                            RAISE EXCEPTION 'Stripe price snapshots cannot be deleted'
                                USING ERRCODE='restrict_violation';
                        END IF;
                        IF ROW(NEW.stripe_price_id,NEW.stripe_product_id,NEW.lookup_key,
                               NEW.unit_amount_micros,NEW.currency,NEW.livemode,
                               NEW.catalog_version)
                           IS DISTINCT FROM ROW(OLD.stripe_price_id,OLD.stripe_product_id,
                               OLD.lookup_key,OLD.unit_amount_micros,OLD.currency,
                               OLD.livemode,OLD.catalog_version) THEN
                            RAISE EXCEPTION 'Stripe price snapshots are immutable'
                                USING ERRCODE='restrict_violation';
                        END IF;
                        RETURN NEW;
                    END $$""",
                    "DROP TRIGGER IF EXISTS stripe_compute_price_immutable ON stripe_compute_prices",
                    "CREATE TRIGGER stripe_compute_price_immutable "
                    "BEFORE UPDATE OR DELETE ON stripe_compute_prices "
                    "FOR EACH ROW EXECUTE FUNCTION stripe_compute_price_immutable()",
                    """CREATE TABLE IF NOT EXISTS gpu_pricing (
                        id                   SERIAL PRIMARY KEY,
                        gpu_model            TEXT NOT NULL,
                        vram_gb              INTEGER NOT NULL,
                        tier                 TEXT NOT NULL DEFAULT 'standard',
                        pricing_mode         TEXT NOT NULL DEFAULT 'on_demand',
                        priority_multiplier  DOUBLE PRECISION DEFAULT 1.0,
                        multi_gpu_discount_4 DOUBLE PRECISION DEFAULT 0.0,
                        multi_gpu_discount_8 DOUBLE PRECISION DEFAULT 0.0,
                        active               BOOLEAN DEFAULT TRUE,
                        updated_at           DOUBLE PRECISION DEFAULT EXTRACT(epoch FROM now()),
                        form_factor          TEXT NOT NULL DEFAULT 'PCIe',
                        high_frequency       BOOLEAN NOT NULL DEFAULT FALSE,
                        base_rate_micros     BIGINT,
                        stripe_price_id      TEXT
                                             REFERENCES stripe_compute_prices (stripe_price_id),
                        CONSTRAINT gpu_pricing_variant_unique UNIQUE
                            (gpu_model, vram_gb, form_factor, high_frequency, tier, pricing_mode)
                    )""",
                    "CREATE INDEX IF NOT EXISTS idx_gpu_pricing_model ON gpu_pricing "
                    "(gpu_model, vram_gb, form_factor, high_frequency, tier, pricing_mode) "
                    "WHERE active = TRUE",
                ),
            ),
        ],
        tables=("gpu_pricing", "stripe_compute_prices"),
    )
