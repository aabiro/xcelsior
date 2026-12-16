"""A host sets no price: every price is its GPU model's published rate.

Xcelsior publishes one rate per GPU model, the same on any host, and a host
keeps 80% of it. Three stored numbers still came from a host, and serverless
billing read two of them:

* ``gpu_offers.ask_cents_per_hour``, copied from the ``cost_per_hour`` a host
  registered with when it was admitted, or sent to
  ``POST /api/v2/marketplace/offers``. Serverless GPU time billed the lowest
  ask for its GPU model before it fell back to the published rate. The column
  goes, and its ``idx_gpu_offers_available`` index with it.
* ``gpu_allocations.price_cents_per_hour``, a copy of that ask on each
  allocation. No charge was ever made from it.
* ``cost_per_hour`` in ``hosts.payload`` (and the ``price_per_hour``,
  ``renter_rate_per_hour``, ``host_earns_per_hour`` and ``platform_cut_pct``
  a stored host could carry), which serverless billing also read. A host's
  price is worked out from the published rate whenever it is read; it is not
  stored. The autoscale pool's entries (the scheduler's ``state`` row) lose
  their ``cost_per_hour`` too.

Each unit is idempotent and runs in its own short-lock transaction. This is a
contract step: the release before it reads the ask column, so apply it once
this release is serving. Downgrade adds both columns back, filled with 0, and
does not restore the hosts' old figures.

Revision ID: 208
Revises: 207
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "208"
down_revision = "207"
branch_labels = None
depends_on = None

#: Kept in step with ``host_metadata.HOST_PRICE_KEYS``; a migration does not
#: import runtime code.
_HOST_PRICE_KEYS = (
    "cost_per_hour",
    "price_per_hour",
    "renter_rate_per_hour",
    "host_earns_per_hour",
    "platform_cut_pct",
)


_POOL_WITH_A_RATE = """namespace LIKE '%autoscale_pool.json'
    AND jsonb_typeof(payload) = 'array'
    AND EXISTS (
        SELECT 1 FROM jsonb_array_elements(payload) AS entry
         WHERE jsonb_typeof(entry) = 'object' AND entry ? 'cost_per_hour'
    )"""

_STRIP_POOL_RATES = """UPDATE state SET payload = (
           SELECT jsonb_agg(
                      CASE WHEN jsonb_typeof(entry) = 'object'
                           THEN entry - 'cost_per_hour' ELSE entry END
                      ORDER BY position)
             FROM jsonb_array_elements(payload) WITH ORDINALITY AS t(entry, position))
     WHERE """ + _POOL_WITH_A_RATE


def _run(*statements: str):
    def run(conn) -> None:
        for statement in statements:
            conn.execute(text(statement))

    return run


def _strip_host_prices(conn) -> None:
    keys = {"keys": list(_HOST_PRICE_KEYS)}
    conn.execute(
        text(
            "UPDATE hosts SET payload = payload - CAST(:keys AS text[]) "
            "WHERE payload ?| CAST(:keys AS text[])"
        ),
        keys,
    )


def upgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "gpu_offers ask",
                _run(
                    "DROP INDEX IF EXISTS idx_gpu_offers_available",
                    "ALTER TABLE gpu_offers DROP COLUMN IF EXISTS ask_cents_per_hour",
                ),
            ),
            (
                "gpu_allocations price",
                _run("ALTER TABLE gpu_allocations DROP COLUMN IF EXISTS price_cents_per_hour"),
            ),
            (
                "hosts price keys",
                _strip_host_prices,
            ),
            ("autoscale pool rates", _run(_STRIP_POOL_RATES)),
        ],
        tables=["gpu_offers", "gpu_allocations", "hosts", "state"],
    )


def downgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "gpu_offers ask",
                _run(
                    "ALTER TABLE gpu_offers ADD COLUMN IF NOT EXISTS "
                    "ask_cents_per_hour BIGINT NOT NULL DEFAULT 0",
                    "CREATE INDEX IF NOT EXISTS idx_gpu_offers_available "
                    "ON gpu_offers (gpu_model, ask_cents_per_hour) WHERE available = true",
                ),
            ),
            (
                "gpu_allocations price",
                _run(
                    "ALTER TABLE gpu_allocations ADD COLUMN IF NOT EXISTS "
                    "price_cents_per_hour BIGINT NOT NULL DEFAULT 0"
                ),
            ),
        ],
        tables=["gpu_offers", "gpu_allocations"],
    )
