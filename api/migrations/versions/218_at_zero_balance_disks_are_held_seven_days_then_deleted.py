"""At zero balance a customer's disks are held for 7 days, with two emails, then deleted.

The definitive billing rules ("A stopped disk at zero balance", decided
December 13) and the owner's Phase 5 decisions (2026-12-18): when a balance
reaches zero, that customer's disks (stopped instances' disks and volumes) are
kept for 7 days and nothing more is charged while it stays at zero. The
customer gets an email when it reaches zero and another on day 5, and the disks
are deleted at the end of day 7 unless they top up first.

- ``wallets.zero_since``: when the balance reached zero (epoch seconds, as the
  other wallet times), NULL while it is not at zero. A trigger keeps it: set
  while the wallet's credits are at or below zero and it is active, or
  suspended for its balance (``low_balance``, or a suspension without a
  reason on an empty wallet, as the reactivation reads it); cleared by
  anything else (a top-up, or an operator's hold for another reason). The
  trigger watches the credit columns too, so a balance-only transition - a
  charge or a deposit on a wallet whose status does not change - starts and
  stops the clock as well. A wallet already at zero when this runs starts
  its 7 days now, so nothing is deleted without both emails.
- ``wallet_zero_periods``: every interval a wallet spent at zero, recorded
  by the same trigger as it opens and closes. The storage meters split
  their slices at these boundaries, so time at zero is waived even when a
  top-up lands before the next billing tick reads the wallet.
- ``zero_balance_hold_steps``: each step of one hold done once: the email at
  zero, the email on day 5, and the deletion at the end of day 7, keyed by the
  wallet and its ``zero_since`` (a later return to zero is a new hold).

Revision ID: 218
Revises: 217
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "218"
down_revision = "217"
branch_labels = None
depends_on = None


def _run(*statements: str):
    def run(conn) -> None:
        for statement in statements:
            conn.execute(text(statement))

    return run


ADD_CLOCK_CONSTRAINT = """
    DO $$
    BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_constraint
                        WHERE conname = 'ck_wallets_zero_since_positive'
                          AND conrelid = 'wallets'::regclass) THEN
            ALTER TABLE wallets ADD CONSTRAINT ck_wallets_zero_since_positive
                CHECK (zero_since IS NULL OR zero_since > 0);
        END IF;
    END $$
"""

CREATE_PERIODS = """
    CREATE TABLE IF NOT EXISTS wallet_zero_periods (
        customer_id  TEXT NOT NULL,
        started_at   DOUBLE PRECISION NOT NULL,
        ended_at     DOUBLE PRECISION,
        PRIMARY KEY (customer_id, started_at)
    )
"""

CREATE_PERIODS_INDEX = """
    CREATE INDEX IF NOT EXISTS idx_wallet_zero_periods_open
        ON wallet_zero_periods (customer_id) WHERE ended_at IS NULL
"""

# Generated columns are not computed yet in a BEFORE trigger, so the balance is
# summed from the three credit columns it is generated from.
CLOCK_FUNCTION = """
    CREATE OR REPLACE FUNCTION wallet_zero_balance_clock() RETURNS trigger
    LANGUAGE plpgsql AS $$
    DECLARE
        now_s float8 := extract(epoch FROM clock_timestamp())::float8;
        at_zero boolean := (NEW.status = 'suspended'
                            AND (NEW.suspension_reason = 'low_balance'
                                 OR (NEW.suspension_reason IS NULL
                                     AND NEW.paid_credit_micros + NEW.platform_credit_micros
                                         + NEW.unfunded_credit_micros <= 0)))
                           OR (NEW.status = 'active'
                               AND NEW.paid_credit_micros + NEW.platform_credit_micros
                                   + NEW.unfunded_credit_micros <= 0);
    BEGIN
        IF at_zero THEN
            -- A period is recorded on the transition into zero, not on the
            -- INSERT that creates the wallet: a new wallet is empty for the
            -- moments before its first deposit, and that instant is not a
            -- zero-balance hold the meters should split on. Its clock still
            -- starts at creation (zero_since below); only the meter record
            -- waits for a wallet that was funded, or held, first.
            IF TG_OP = 'UPDATE' AND NEW.zero_since IS NULL AND OLD.zero_since IS NULL THEN
                INSERT INTO wallet_zero_periods (customer_id, started_at)
                VALUES (NEW.customer_id, now_s)
                ON CONFLICT DO NOTHING;
            END IF;
            NEW.zero_since := COALESCE(NEW.zero_since, now_s);
        ELSE
            IF TG_OP = 'UPDATE' AND OLD.zero_since IS NOT NULL THEN
                UPDATE wallet_zero_periods SET ended_at = now_s
                 WHERE customer_id = NEW.customer_id AND ended_at IS NULL;
            END IF;
            NEW.zero_since := NULL;
        END IF;
        RETURN NEW;
    END;
    $$
"""

CLOCK_TRIGGER = """
    CREATE OR REPLACE TRIGGER wallets_zero_balance_clock
        BEFORE INSERT OR UPDATE OF status, suspension_reason,
            paid_credit_micros, platform_credit_micros, unfunded_credit_micros
        ON wallets
        FOR EACH ROW EXECUTE FUNCTION wallet_zero_balance_clock()
"""

START_EXISTING = """
    UPDATE wallets SET zero_since = extract(epoch FROM clock_timestamp())::float8
     WHERE zero_since IS NULL AND balance_micros <= 0
       AND (status = 'active'
            OR (status = 'suspended'
                AND (suspension_reason = 'low_balance'
                     OR suspension_reason IS NULL)))
"""

BACKFILL_PERIODS = """
    INSERT INTO wallet_zero_periods (customer_id, started_at)
    SELECT customer_id, zero_since FROM wallets WHERE zero_since IS NOT NULL
    ON CONFLICT DO NOTHING
"""

CREATE_STEPS = """
    CREATE TABLE IF NOT EXISTS zero_balance_hold_steps (
        customer_id  TEXT NOT NULL,
        zero_since   DOUBLE PRECISION NOT NULL,
        step         TEXT NOT NULL,
        status       TEXT NOT NULL,
        attempts     INTEGER NOT NULL DEFAULT 1,
        detail       TEXT NOT NULL DEFAULT '',
        updated_at   TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        PRIMARY KEY (customer_id, zero_since, step),
        CONSTRAINT ck_zero_balance_hold_steps_step
            CHECK (step IN ('zero_email', 'day5_email', 'deleted')),
        CONSTRAINT ck_zero_balance_hold_steps_status
            CHECK (status IN ('working', 'done', 'failed', 'skipped')),
        CONSTRAINT ck_zero_balance_hold_steps_attempts CHECK (attempts >= 1)
    )
"""


def upgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "the zero-balance clock",
                _run(
                    "ALTER TABLE wallets ADD COLUMN IF NOT EXISTS zero_since DOUBLE PRECISION",
                    ADD_CLOCK_CONSTRAINT,
                    CREATE_PERIODS,
                    CREATE_PERIODS_INDEX,
                    CLOCK_FUNCTION,
                    CLOCK_TRIGGER,
                    START_EXISTING,
                    BACKFILL_PERIODS,
                ),
            ),
            ("the steps of a zero-balance hold", _run(CREATE_STEPS)),
        ],
        tables=("wallets", "zero_balance_hold_steps"),
    )


def downgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "the steps of a zero-balance hold",
                _run("DROP TABLE IF EXISTS zero_balance_hold_steps"),
            ),
            (
                "the zero-balance clock",
                _run(
                    "DROP TRIGGER IF EXISTS wallets_zero_balance_clock ON wallets",
                    "DROP FUNCTION IF EXISTS wallet_zero_balance_clock()",
                    "DROP TABLE IF EXISTS wallet_zero_periods",
                    "ALTER TABLE wallets DROP CONSTRAINT IF EXISTS ck_wallets_zero_since_positive",
                    "ALTER TABLE wallets DROP COLUMN IF EXISTS zero_since",
                ),
            ),
        ],
        tables=("wallets", "zero_balance_hold_steps"),
    )
