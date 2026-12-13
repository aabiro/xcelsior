"""A resource-abuse suspend is never billed, and a GPU charge names the attempt it paid for.

The definitive billing rules (What can go wrong, Decided December 13): a
resource-abuse suspend is the same family as a host failure, so billing covers
the seconds before the suspend and never the suspended gap. Periodic billing
skipped a suspended run, but each slice bills the attempt cumulatively from its
start, so the first slice after a resume charged the whole gap, and the meter
counted it too.

**`job_attempts.suspend_windows`**: the attempt's own list of ``[start, end]``
epoch seconds (``end`` null while suspended), written only by the control plane
from its own clock when a resource-abuse report first shows the container
suspended or not (``control_plane.attempt_billing.record_suspend_windows``).
The meter, the wallet slices and the spending limit take these seconds out, as
they take out Automatic Resume's ``pause_windows``. NULL is never suspended.

**`billing_cycles.attempt_id`**: the attempt a GPU slice charged. What an
attempt has already paid was found by time overlap with the job's charged rows;
it is now the sum of that attempt's own rows. Existing GPU rows are given the
attempt that was running when their period started: the job's latest attempt
that started at or before ``period_start`` (a slice never starts before its
attempt). A row no attempt covers, from before native attempts, keeps NULL and
belongs to none. This runs in the same billing-stopped deploy as 202.

Revision ID: 203
Revises: 202
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "203"
down_revision = "202"
branch_labels = None
depends_on = None

BACKFILL = """
UPDATE billing_cycles b
   SET attempt_id = (
       SELECT a.attempt_id FROM job_attempts a
        WHERE a.job_id = b.job_id AND a.started_at IS NOT NULL
          AND EXTRACT(EPOCH FROM a.started_at) <= b.period_start + 0.001
        ORDER BY a.started_at DESC, a.attempt_number DESC
        LIMIT 1)
 WHERE b.resource_type = 'gpu' AND b.attempt_id IS NULL
"""


def _exec(sql: str):
    return lambda conn: conn.execute(text(sql))


def upgrade():
    apply_in_own_transactions(
        [
            (
                "job_attempts suspend_windows",
                _exec(
                    "ALTER TABLE job_attempts ADD COLUMN IF NOT EXISTS suspend_windows JSONB NULL"
                ),
            ),
        ],
        tables=("job_attempts",),
    )
    apply_in_own_transactions(
        [
            (
                "billing_cycles attempt_id",
                _exec("ALTER TABLE billing_cycles ADD COLUMN IF NOT EXISTS attempt_id UUID NULL"),
            ),
            ("billing_cycles attempt_id backfill", _exec(BACKFILL)),
            (
                "billing_cycles by attempt",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_billing_cycles_attempt "
                    "ON billing_cycles (attempt_id) WHERE attempt_id IS NOT NULL"
                ),
            ),
        ],
        tables=("billing_cycles", "job_attempts"),
    )


def downgrade():
    apply_in_own_transactions(
        [
            (
                "drop billing_cycles by attempt",
                _exec("DROP INDEX IF EXISTS idx_billing_cycles_attempt"),
            ),
            (
                "drop billing_cycles attempt_id",
                _exec("ALTER TABLE billing_cycles DROP COLUMN IF EXISTS attempt_id"),
            ),
        ],
        tables=("billing_cycles",),
    )
    apply_in_own_transactions(
        [
            (
                "drop job_attempts suspend_windows",
                _exec("ALTER TABLE job_attempts DROP COLUMN IF EXISTS suspend_windows"),
            ),
        ],
        tables=("job_attempts",),
    )
