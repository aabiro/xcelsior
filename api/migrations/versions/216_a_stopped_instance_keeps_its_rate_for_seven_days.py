"""A stopped instance keeps its rate for 7 days from the stop; then a start takes that day's rate.

The definitive billing rules ("Rate locks and quotes") and the owner's Phase 5
decisions (2026-12-18): an instance is one record, and each start is a new run
under it. A new run carries the rates of the run before it while the lock
holds, so a restart, a relaunch or a start within 7 days of the stop changes
nothing. After that a start takes that day's rate from the live book, which the
customer is shown and accepts before it starts.

- ``pricing_configs.stopped_lock_s``: how long the lock lasts after a run
  ends, in seconds; 604800 (7 days) for every config version.
- ``restart_quotes``: the rate a customer accepted to start an instance whose
  lock had ended, one row per run it follows (``after_attempt_number``).
  ``rate_micros`` is the live book's rate when it was accepted and
  ``max_rate_micros`` the most the customer agreed to pay; the run is written
  at the lower of that rate and the book's when it is placed. A quote can be
  replaced until the next run is placed, which reads it in the transaction
  that writes the run.

The runtime floor moves to 216: placement and every start read both.

Revision ID: 216
Revises: 215
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "216"
down_revision = "215"
branch_labels = None
depends_on = None

#: The rules' "Rate lock while stopped": 7 days.
STOPPED_LOCK_S = 7 * 24 * 3600


def _run(*statements: str):
    def run(conn) -> None:
        for statement in statements:
            conn.execute(text(statement))

    return run


ADD_LOCK_CONSTRAINT = """
    DO $$
    BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_constraint
                        WHERE conname = 'ck_pricing_configs_stopped_lock'
                          AND conrelid = 'pricing_configs'::regclass) THEN
            ALTER TABLE pricing_configs ADD CONSTRAINT ck_pricing_configs_stopped_lock
                CHECK (stopped_lock_s > 0);
        END IF;
    END $$
"""

CREATE_QUOTES = """
    CREATE TABLE IF NOT EXISTS restart_quotes (
        job_id               TEXT NOT NULL REFERENCES jobs (job_id) ON DELETE CASCADE,
        after_attempt_number INTEGER NOT NULL,
        rate_micros          BIGINT NOT NULL,
        max_rate_micros      BIGINT NOT NULL,
        book_version         BIGINT NOT NULL REFERENCES price_books (book_version),
        accepted_by          TEXT NOT NULL,
        accepted_at          TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        PRIMARY KEY (job_id, after_attempt_number),
        CONSTRAINT ck_restart_quotes_after CHECK (after_attempt_number >= 1),
        CONSTRAINT ck_restart_quotes_rate
            CHECK (rate_micros > 0 AND max_rate_micros >= rate_micros),
        CONSTRAINT ck_restart_quotes_by CHECK (accepted_by <> '')
    )
"""


def upgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "the stopped-instance rate lock",
                _run(
                    "ALTER TABLE pricing_configs ADD COLUMN IF NOT EXISTS stopped_lock_s "
                    f"INTEGER NOT NULL DEFAULT {STOPPED_LOCK_S}",
                    ADD_LOCK_CONSTRAINT,
                ),
            ),
            ("the rate a customer accepts to start after the lock", _run(CREATE_QUOTES)),
        ],
        tables=("pricing_configs", "restart_quotes"),
    )


def downgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "the rate a customer accepts to start after the lock",
                _run("DROP TABLE IF EXISTS restart_quotes"),
            ),
            (
                "the stopped-instance rate lock",
                _run(
                    "ALTER TABLE pricing_configs DROP CONSTRAINT IF EXISTS "
                    "ck_pricing_configs_stopped_lock",
                    "ALTER TABLE pricing_configs DROP COLUMN IF EXISTS stopped_lock_s",
                ),
            ),
        ],
        tables=("pricing_configs", "restart_quotes"),
    )
