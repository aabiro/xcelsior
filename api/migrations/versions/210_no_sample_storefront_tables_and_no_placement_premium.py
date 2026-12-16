"""The Stripe Connect sample's tables go, and a placement records no premium.

**The Connect sample's tables.** ``connect_accounts`` and ``connect_products``
(139) held the accounts and products of the Stripe Connect sample storefront,
and ``marketplace_sales`` (039) held the checkout sales it recorded. Their only
writers were the sample's routes and its checkout webhook handler, both
deleted. Provider payouts onboard through ``billing/stripe_connect.py``, which
keeps its own tables; the Connect thin-event webhook that remains reads none of
these. All three are dropped.

**The placement premium.** A placement preference could cap how much more than
the cheapest eligible host a customer would pay to meet it. Every host of one
GPU model has the same published rate, so the cap and the premium it measured
said nothing a customer needed. ``placement_decisions.baseline_price_micros``,
the cheapest eligible host's rate that the premium was measured from, is
dropped; the chosen host's rate stays, with its own CHECK in place of the one
the two columns shared. A decision already recorded keeps the preference it was
asked under, since the table is write-once.

The upgrade stops before changing anything if a job that has not finished
carries a placement preference naming ``max_premium_pct``: the release this
migration ships with refuses such a preference, so that job needs a person to
end it or launch it again. A finished job keeps its admitted spec as it was.

This is a contract step: the release before it writes the baseline column on
every placement record and anonymises ``connect_accounts`` on every erasure
request, so apply it once this release is serving.

Downgrade re-creates the three tables empty, in their last shape, and puts the
baseline column back empty with the shared CHECK.

Revision ID: 210
Revises: 209
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "210"
down_revision = "209"
branch_labels = None
depends_on = None

_LIVE_PREMIUM_PREFERENCES = """SELECT job_id, status FROM jobs
    WHERE status NOT IN ('completed','failed','cancelled','terminated')
      AND (
            COALESCE(spec->'placement_preference', 'null'::jsonb) ? 'max_premium_pct'
         OR COALESCE(spec#>'{admission_request,placement_preference}', 'null'::jsonb)
                ? 'max_premium_pct'
         OR COALESCE(payload->'placement_preference', 'null'::jsonb) ? 'max_premium_pct'
      )
    ORDER BY job_id LIMIT 20"""


def _run(*statements: str):
    def run(conn) -> None:
        for statement in statements:
            conn.execute(text(statement))

    return run


def _refuse_live_premium_preferences(conn) -> None:
    rows = conn.execute(text(_LIVE_PREMIUM_PREFERENCES)).fetchall()
    if rows:
        listed = ", ".join(f"{r[0]} ({r[1]})" for r in rows)
        raise RuntimeError(
            "Migration 210 refuses to run: these jobs have not finished and carry a "
            f"placement preference naming max_premium_pct: {listed}. End them or "
            "launch them again, then run the migration again."
        )


def upgrade() -> None:
    # Before anything commits, so a refusal leaves the schema as it was.
    apply_in_own_transactions(
        [("refuse live premium preferences", _refuse_live_premium_preferences)],
        tables=("jobs",),
    )
    apply_in_own_transactions(
        [
            (
                "connect sample tables",
                _run(
                    "DROP TABLE IF EXISTS connect_products",
                    "DROP TABLE IF EXISTS connect_accounts",
                    "DROP TABLE IF EXISTS marketplace_sales",
                ),
            ),
        ],
        tables=("connect_products", "connect_accounts", "marketplace_sales"),
    )
    apply_in_own_transactions(
        [
            (
                "placement decisions record no premium baseline",
                _run(
                    "ALTER TABLE placement_decisions DROP CONSTRAINT IF EXISTS ck_placement_prices",
                    "ALTER TABLE placement_decisions DROP COLUMN IF EXISTS baseline_price_micros",
                    "ALTER TABLE placement_decisions DROP CONSTRAINT IF EXISTS ck_placement_price",
                    "ALTER TABLE placement_decisions ADD CONSTRAINT ck_placement_price "
                    "CHECK (chosen_price_micros IS NULL OR chosen_price_micros > 0)",
                ),
            ),
        ],
        tables=("placement_decisions",),
    )


def downgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "placement decisions baseline",
                _run(
                    "ALTER TABLE placement_decisions DROP CONSTRAINT IF EXISTS ck_placement_price",
                    "ALTER TABLE placement_decisions ADD COLUMN IF NOT EXISTS "
                    "baseline_price_micros BIGINT",
                    "ALTER TABLE placement_decisions DROP CONSTRAINT IF EXISTS ck_placement_prices",
                    "ALTER TABLE placement_decisions ADD CONSTRAINT ck_placement_prices CHECK ("
                    "(baseline_price_micros IS NULL OR baseline_price_micros > 0) "
                    "AND (chosen_price_micros IS NULL OR chosen_price_micros > 0))",
                ),
            ),
        ],
        tables=("placement_decisions",),
    )
    apply_in_own_transactions(
        [
            (
                "connect sample tables",
                _run(
                    """CREATE TABLE IF NOT EXISTS marketplace_sales (
                        session_id           TEXT PRIMARY KEY,
                        payment_intent_id    TEXT NOT NULL DEFAULT '',
                        destination_account  TEXT NOT NULL DEFAULT '',
                        product_id           TEXT NOT NULL DEFAULT '',
                        amount_total_cents   BIGINT NOT NULL DEFAULT 0,
                        currency             TEXT NOT NULL DEFAULT '',
                        customer_email       TEXT NOT NULL DEFAULT '',
                        event_id             TEXT NOT NULL DEFAULT '',
                        created_at           DOUBLE PRECISION NOT NULL DEFAULT 0
                    )""",
                    "CREATE INDEX IF NOT EXISTS idx_marketplace_sales_dest "
                    "ON marketplace_sales (destination_account)",
                    """CREATE TABLE IF NOT EXISTS connect_accounts (
                        id SERIAL PRIMARY KEY,
                        display_name TEXT NOT NULL,
                        contact_email TEXT NOT NULL,
                        stripe_account_id TEXT UNIQUE NOT NULL,
                        created_at TIMESTAMPTZ DEFAULT now(),
                        tenant_id TEXT NOT NULL DEFAULT 'system:stripe-connect'
                    )""",
                    """CREATE TABLE IF NOT EXISTS connect_products (
                        id SERIAL PRIMARY KEY,
                        stripe_product_id TEXT UNIQUE NOT NULL,
                        stripe_price_id TEXT NOT NULL,
                        name TEXT NOT NULL,
                        description TEXT DEFAULT '',
                        price_cents INTEGER NOT NULL,
                        currency TEXT DEFAULT 'usd',
                        account_id TEXT NOT NULL,
                        created_at TIMESTAMPTZ DEFAULT now(),
                        tenant_id TEXT NOT NULL DEFAULT 'system:stripe-connect'
                    )""",
                    "CREATE INDEX IF NOT EXISTS connect_accounts_tenant_account "
                    "ON connect_accounts(tenant_id,stripe_account_id)",
                    "CREATE INDEX IF NOT EXISTS connect_products_tenant_account "
                    "ON connect_products(tenant_id,account_id,stripe_product_id)",
                ),
            ),
        ],
        tables=("marketplace_sales", "connect_accounts", "connect_products"),
    )
