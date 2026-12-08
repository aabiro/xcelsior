"""Provider earnings collect in a balance and are paid out by withdrawal.

Until now a provider was paid one job at a time, and only when something
called ``POST /api/providers/{id}/payout`` for that job: nothing in the
dashboard did, and nothing ran it on its own, so no provider was ever paid
(production, 2026-12-08). The owner chose the model a creator platform uses:

* Earnings accrue by themselves. When a job's usage is final and billed, its
  exact split is written to ``payout_splits`` on the new rail ``balance``
  (no payout method chosen yet) with status ``queued``: that is the balance.
* The provider presses Withdraw once the balance is over a minimum the
  platform sets (``XCELSIOR_PAYOUT_MIN_CAD``; an admin may set a provider's
  own, for testing), or turns on a weekly automatic withdrawal.
* A withdrawal takes every queued balance row, nets any deduction owed
  (``provider_balance_adjustments``: a dispute or a refund for a host's fault
  after the money left), and pays the sum to one method in one transfer.
* A provider's first withdrawal waits seven days; one far above what the
  provider has withdrawn before waits for an admin. Otherwise nothing is held.

**`provider_withdrawals`**: one row per withdrawal, written before any money
moves. ``idempotency_key`` is what Stripe receives, so a retry after a timeout
cannot pay twice. At most one open withdrawal per provider.

**`provider_balance_adjustments`**: amounts a provider owes outside a job's
split (a dispute, or a refund for a host's fault after the money left).
Deductions only. The next Stripe withdrawal nets them and records which one.

**`payout_splits`** gains ``withdrawal_id`` and the rail ``balance``. A
balance row is ``queued`` (in the balance), ``manual_review`` (held for an
admin: a failed job whose fault is the host's or unclear), ``pending`` (taken
by an open withdrawal), ``paid`` or ``superseded`` (an admin forfeited it).
The check ties ``pending`` and ``paid`` to a withdrawal and nothing else to
one. Neither per-job rail machinery reads the rail ``balance``:
``claim_settlements`` claims only ``stripe`` and ``paypal`` rows and the Wise
batch only ``wise`` ones. A Stripe withdrawal pays its rows in one transfer
recorded on the withdrawal, and the rows stay on ``balance``. A Wise
withdrawal, once released, moves its rows to the rail ``wise`` (keeping
``withdrawal_id``) and Wise's own batch, approval and transfer carry them.

**`provider_accounts`** gains ``auto_withdraw``, ``payout_method`` and
``payout_minimum_micros``.

Each unit is idempotent and runs in its own short-lock transaction
(migrations/lock_safe.py). ``downgrade`` refuses once any withdrawal exists:
dropping it would lose the record of money that moved.
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "180"
down_revision = "179"
branch_labels = None
depends_on = None

# Written out in full, not built from lists: no identifier is interpolated
# into DDL (tests/test_sql_injection_guard.py).
SETTLEMENT_TERMS_WITH_BALANCE = """
    ALTER TABLE payout_splits
      ADD CONSTRAINT ck_payout_splits_settlement_terms
      CHECK (
          payment_rail IN ('stripe', 'paypal', 'wise', 'balance')
          AND currency ~ '^[A-Z]{3}$'
          AND platform_cut_bps BETWEEN 0 AND 10000
          AND tax_rate_bps BETWEEN 0 AND 10000
          AND settlement_status IN (
              'pending', 'queued', 'processing', 'awaiting_capture',
              'in_transit', 'paid', 'failed', 'manual_review',
              'legacy_conflict', 'superseded'
          )
          AND (
              settlement_key IS NULL
              OR (
                  customer_id IS NOT NULL
                  AND customer_id <> ''
                  AND rail_idempotency_key <> ''
              )
          )
          AND (settlement_status <> 'in_transit' OR wise_payout_id IS NOT NULL)
          AND (wise_payout_id IS NULL OR payment_rail = 'wise')
          AND (withdrawal_id IS NULL OR payment_rail IN ('balance', 'wise'))
          AND (
              payment_rail <> 'balance'
              OR (
                  settlement_status IN (
                      'queued', 'pending', 'paid', 'manual_review', 'superseded'
                  )
                  AND (settlement_status IN ('pending', 'paid')) = (withdrawal_id IS NOT NULL)
              )
          )
      ) NOT VALID
"""

SETTLEMENT_TERMS_WITHOUT_BALANCE = """
    ALTER TABLE payout_splits
      ADD CONSTRAINT ck_payout_splits_settlement_terms
      CHECK (
          payment_rail IN ('stripe', 'paypal', 'wise')
          AND currency ~ '^[A-Z]{3}$'
          AND platform_cut_bps BETWEEN 0 AND 10000
          AND tax_rate_bps BETWEEN 0 AND 10000
          AND settlement_status IN (
              'pending', 'queued', 'processing', 'awaiting_capture',
              'in_transit', 'paid', 'failed', 'manual_review',
              'legacy_conflict', 'superseded'
          )
          AND (
              settlement_key IS NULL
              OR (
                  customer_id IS NOT NULL
                  AND customer_id <> ''
                  AND rail_idempotency_key <> ''
              )
          )
          AND (settlement_status <> 'in_transit' OR wise_payout_id IS NOT NULL)
          AND (wise_payout_id IS NULL OR payment_rail = 'wise')
      ) NOT VALID
"""

CREATE_WITHDRAWALS = """
    CREATE TABLE IF NOT EXISTS provider_withdrawals (
        id                  BIGSERIAL PRIMARY KEY,
        tenant_id           TEXT NOT NULL,
        provider_id         TEXT NOT NULL,
        rail                TEXT NOT NULL,
        currency            TEXT NOT NULL DEFAULT 'CAD',
        amount_micros       BIGINT NOT NULL,
        earnings_micros     BIGINT NOT NULL,
        adjustments_micros  BIGINT NOT NULL DEFAULT 0,
        split_count         INTEGER NOT NULL,
        status              TEXT NOT NULL,
        hold_until          TIMESTAMPTZ,
        review_reason       TEXT NOT NULL DEFAULT '',
        requested_by        TEXT NOT NULL,
        approved_by         TEXT NOT NULL DEFAULT '',
        approved_at         TIMESTAMPTZ,
        idempotency_key     TEXT NOT NULL,
        stripe_transfer_id  TEXT,
        wise_payout_id      BIGINT,
        attempt_count       INTEGER NOT NULL DEFAULT 0,
        next_attempt_at     TIMESTAMPTZ,
        error               TEXT NOT NULL DEFAULT '',
        created_at          TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        updated_at          TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        paid_at             TIMESTAMPTZ,
        CONSTRAINT ck_provider_withdrawals_terms CHECK (
            rail IN ('stripe', 'wise')
            AND currency ~ '^[A-Z]{3}$'
            AND amount_micros > 0
            AND amount_micros % 10000 = 0
            AND earnings_micros > 0
            AND adjustments_micros <= 0
            AND amount_micros = earnings_micros + adjustments_micros
            AND split_count > 0
            AND status IN ('held', 'review', 'processing', 'paid', 'cancelled')
            AND (status <> 'held' OR hold_until IS NOT NULL)
            AND (status <> 'paid' OR paid_at IS NOT NULL)
            AND (rail <> 'wise' OR adjustments_micros = 0)
            AND idempotency_key <> ''
        )
    )
"""

CREATE_ADJUSTMENTS = """
    CREATE TABLE IF NOT EXISTS provider_balance_adjustments (
        id               BIGSERIAL PRIMARY KEY,
        tenant_id        TEXT NOT NULL,
        provider_id      TEXT NOT NULL,
        amount_micros    BIGINT NOT NULL,
        reason           TEXT NOT NULL,
        job_id           TEXT,
        note             TEXT NOT NULL DEFAULT '',
        created_by       TEXT NOT NULL,
        idempotency_key  TEXT NOT NULL,
        withdrawal_id    BIGINT,
        created_at       TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        CONSTRAINT ck_provider_balance_adjustments_terms CHECK (
            amount_micros < 0
            AND amount_micros % 10000 = 0
            AND reason IN ('dispute', 'host_fault_refund', 'correction')
            AND idempotency_key <> ''
        )
    )
"""


def _exec(sql: str):
    return lambda conn: conn.execute(text(sql))


def upgrade():
    apply_in_own_transactions(
        [
            ("provider_withdrawals", _exec(CREATE_WITHDRAWALS)),
            (
                "provider_withdrawals idempotency key",
                _exec(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_provider_withdrawals_idempotency "
                    "ON provider_withdrawals (idempotency_key)"
                ),
            ),
            (
                "provider_withdrawals stripe transfer",
                _exec(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_provider_withdrawals_stripe_transfer "
                    "ON provider_withdrawals (stripe_transfer_id) "
                    "WHERE stripe_transfer_id IS NOT NULL"
                ),
            ),
            (
                "provider_withdrawals one open per provider",
                _exec(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_provider_withdrawals_one_open "
                    "ON provider_withdrawals (provider_id) "
                    "WHERE status IN ('held', 'review', 'processing')"
                ),
            ),
            (
                "provider_withdrawals by tenant",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_provider_withdrawals_tenant "
                    "ON provider_withdrawals (tenant_id, created_at DESC)"
                ),
            ),
            (
                "provider_withdrawals by status",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_provider_withdrawals_status "
                    "ON provider_withdrawals (status, updated_at)"
                ),
            ),
            ("provider_balance_adjustments", _exec(CREATE_ADJUSTMENTS)),
            (
                "provider_balance_adjustments idempotency key",
                _exec(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_provider_balance_adjustments_idempotency "
                    "ON provider_balance_adjustments (idempotency_key)"
                ),
            ),
            (
                "provider_balance_adjustments by tenant",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_provider_balance_adjustments_tenant "
                    "ON provider_balance_adjustments (tenant_id, created_at DESC)"
                ),
            ),
        ],
        tables=("provider_withdrawals", "provider_balance_adjustments"),
    )
    apply_in_own_transactions(
        [
            (
                "payout_splits withdrawal_id",
                _exec("ALTER TABLE payout_splits ADD COLUMN IF NOT EXISTS withdrawal_id BIGINT"),
            ),
            (
                "payout_splits drop old settlement terms",
                _exec(
                    "ALTER TABLE payout_splits "
                    "DROP CONSTRAINT IF EXISTS ck_payout_splits_settlement_terms"
                ),
            ),
            ("payout_splits settlement terms with balance", _exec(SETTLEMENT_TERMS_WITH_BALANCE)),
            (
                "payout_splits validate settlement terms",
                _exec(
                    "ALTER TABLE payout_splits "
                    "VALIDATE CONSTRAINT ck_payout_splits_settlement_terms"
                ),
            ),
            (
                "payout_splits by withdrawal",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_payout_splits_withdrawal "
                    "ON payout_splits (withdrawal_id) WHERE withdrawal_id IS NOT NULL"
                ),
            ),
            (
                "payout_splits balance",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_payout_splits_balance "
                    "ON payout_splits (provider_id) "
                    "WHERE payment_rail = 'balance' AND settlement_status = 'queued'"
                ),
            ),
            (
                "payout_splits by job",
                _exec("CREATE INDEX IF NOT EXISTS idx_payout_splits_job ON payout_splits (job_id)"),
            ),
        ],
        tables=("payout_splits",),
    )
    apply_in_own_transactions(
        [
            (
                "provider_accounts auto_withdraw",
                _exec(
                    "ALTER TABLE provider_accounts "
                    "ADD COLUMN IF NOT EXISTS auto_withdraw BOOLEAN NOT NULL DEFAULT FALSE"
                ),
            ),
            (
                "provider_accounts payout_method",
                _exec(
                    "ALTER TABLE provider_accounts "
                    "ADD COLUMN IF NOT EXISTS payout_method TEXT NOT NULL DEFAULT ''"
                ),
            ),
            (
                "provider_accounts payout_minimum_micros",
                _exec(
                    "ALTER TABLE provider_accounts "
                    "ADD COLUMN IF NOT EXISTS payout_minimum_micros BIGINT"
                ),
            ),
            (
                "provider_accounts payout terms",
                _exec(
                    "ALTER TABLE provider_accounts DROP CONSTRAINT IF EXISTS "
                    "ck_provider_accounts_payout_terms; "
                    "ALTER TABLE provider_accounts ADD CONSTRAINT "
                    "ck_provider_accounts_payout_terms CHECK ("
                    "payout_method IN ('', 'stripe', 'wise') AND "
                    "(payout_minimum_micros IS NULL OR (payout_minimum_micros > 0 "
                    "AND payout_minimum_micros % 10000 = 0)))"
                ),
            ),
        ],
        tables=("provider_accounts",),
    )


def _refuse_if_money_moved(conn):
    exists = conn.execute(
        text("SELECT to_regclass('public.provider_withdrawals') IS NOT NULL")
    ).scalar()
    if not exists:
        return
    count = conn.execute(text("SELECT count(*) FROM provider_withdrawals")).scalar()
    if count:
        raise RuntimeError(
            f"refusing to downgrade 180: provider_withdrawals holds {count} record(s); "
            "export and reconcile them first"
        )


def downgrade():
    apply_in_own_transactions(
        [("refuse when withdrawals exist", _refuse_if_money_moved)],
        tables=("provider_withdrawals",),
    )
    apply_in_own_transactions(
        [
            (
                "payout_splits drop balance settlement terms",
                _exec(
                    "ALTER TABLE payout_splits "
                    "DROP CONSTRAINT IF EXISTS ck_payout_splits_settlement_terms"
                ),
            ),
            (
                "payout_splits drop unpaid balance rows",
                # Accrued, never withdrawn: the sweep writes them again from
                # the same jobs if 180 is reapplied.
                _exec(
                    "DELETE FROM payout_splits WHERE payment_rail = 'balance' "
                    "AND withdrawal_id IS NULL"
                ),
            ),
            (
                "payout_splits settlement terms without balance",
                _exec(SETTLEMENT_TERMS_WITHOUT_BALANCE),
            ),
            (
                "payout_splits validate settlement terms",
                _exec(
                    "ALTER TABLE payout_splits "
                    "VALIDATE CONSTRAINT ck_payout_splits_settlement_terms"
                ),
            ),
            (
                "payout_splits drop balance index",
                _exec("DROP INDEX IF EXISTS idx_payout_splits_balance"),
            ),
            (
                "payout_splits drop withdrawal index",
                _exec("DROP INDEX IF EXISTS idx_payout_splits_withdrawal"),
            ),
            ("payout_splits drop job index", _exec("DROP INDEX IF EXISTS idx_payout_splits_job")),
            (
                "payout_splits drop withdrawal_id",
                _exec("ALTER TABLE payout_splits DROP COLUMN IF EXISTS withdrawal_id"),
            ),
        ],
        tables=("payout_splits",),
    )
    apply_in_own_transactions(
        [
            (
                "provider_accounts drop payout terms",
                _exec(
                    "ALTER TABLE provider_accounts DROP CONSTRAINT IF EXISTS "
                    "ck_provider_accounts_payout_terms"
                ),
            ),
            (
                "provider_accounts drop payout columns",
                _exec(
                    "ALTER TABLE provider_accounts DROP COLUMN IF EXISTS auto_withdraw, "
                    "DROP COLUMN IF EXISTS payout_method, "
                    "DROP COLUMN IF EXISTS payout_minimum_micros"
                ),
            ),
        ],
        tables=("provider_accounts",),
    )
    apply_in_own_transactions(
        [
            (
                "drop provider_balance_adjustments",
                _exec("DROP TABLE IF EXISTS provider_balance_adjustments"),
            ),
            ("drop provider_withdrawals", _exec("DROP TABLE IF EXISTS provider_withdrawals")),
        ],
        tables=("provider_withdrawals", "provider_balance_adjustments"),
    )
