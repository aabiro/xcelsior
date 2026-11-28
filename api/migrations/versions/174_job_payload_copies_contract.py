"""Contract step: a job's queue, pricing and hold fields live only in columns.

`jobs.priority`, `submitted_at`, `pricing_mode` and `wallet_hold_id` are
columns; the queue orders by the first two, settlement charges by the third,
and billing sets and clears the fourth. Until 171 every reader handed callers
the payload's copies instead, so `upsert_job` and four SQL writers kept a copy
of each in `jobs.payload`. Since 171 every reader lays the columns over the
payload (`_JOB_COLUMN_OVERLAY` in `core/db.py`), and the code this step ships
with no longer writes the copies, so it strips the ones left:

* each job's payload loses the four keys, in batches of `BATCH` rows that skip
  rows another transaction holds, then once more for whatever was skipped;
* `receipt_shares.owner_id` goes. It copied `jobs.owner_id`; readers have
  taken the owner from the job since 171, which also dropped its `NOT NULL`.

**Deploy in two steps.** The release before this one still writes
`receipt_shares.owner_id` and still copies the four keys, so this runs only
once that release has stopped serving: deploy first with
`XCELSIOR_DEPLOY_MIGRATION_TARGET=173`, then deploy again without it. A copy
the old release writes after the strip is harmless (nothing reads it), but an
`INSERT` naming a dropped column is not.

Neither `jobs` trigger reacts to a payload-only update: reconciliation compares
lifecycle columns only, and the queue-entry trigger keeps the time it had.

`downgrade` writes the copies back from the columns and re-adds
`receipt_shares.owner_id` (nullable, as 171 left it), filled from `jobs`.
"""

from __future__ import annotations

import logging

from sqlalchemy import text
from sqlalchemy.engine import Connection

from migrations.lock_safe import apply_in_own_transactions

revision = "174"
down_revision = "173"
branch_labels = None
depends_on = None

log = logging.getLogger("alembic.174")

#: The payload keys a column now holds alone.
COPIES = ("priority", "submitted_at", "pricing_mode", "wallet_hold_id")

BATCH = 500

_KEYS = "ARRAY[" + ",".join(f"'{key}'" for key in COPIES) + "]"
_STRIPPED = "payload" + "".join(f" - '{key}'" for key in COPIES)
_HAS_COPY = f"payload ?| {_KEYS}"

#: The copies as `upsert_job` wrote them before this step. A job without a
#: hold gets no `wallet_hold_id` key; the old readers took a missing key and a
#: null one alike.
_RESTORED = (
    "payload || jsonb_build_object('priority', priority, 'submitted_at', submitted_at,"
    " 'pricing_mode', pricing_mode)"
    " || CASE WHEN wallet_hold_id IS NULL THEN '{}'::jsonb"
    " ELSE jsonb_build_object('wallet_hold_id', wallet_hold_id) END"
)
_LACKS_COPY = (
    "payload IS NOT NULL AND NOT payload ?& ARRAY['priority','submitted_at','pricing_mode']"
)


def _batch(set_payload: str, where: str, done: list[int]):
    def apply(conn: Connection) -> None:
        conn.execute(text("SET LOCAL statement_timeout = '30s'"))
        result = conn.execute(text(f"""
            UPDATE jobs SET payload = {set_payload}
             WHERE ctid IN (
                   SELECT ctid FROM jobs WHERE {where}
                    LIMIT {BATCH} FOR UPDATE SKIP LOCKED)
            """))
        done.append(result.rowcount)

    return apply


def _rewrite_until_done(label: str, set_payload: str, where: str) -> None:
    total = 0
    while True:
        done: list[int] = []
        apply_in_own_transactions([(label, _batch(set_payload, where, done))], tables=("jobs",))
        total += done[0] if done else 0
        if not done or done[0] < BATCH:
            break

    # Rows a transaction held during the batches. Few by now, so one statement
    # that waits its turn (lock_safe retries it) rather than skipping them.
    held: list[int] = []

    def rest(conn: Connection) -> None:
        conn.execute(text("SET LOCAL statement_timeout = '30s'"))
        result = conn.execute(text(f"UPDATE jobs SET payload = {set_payload} WHERE {where}"))
        held.append(result.rowcount)

    apply_in_own_transactions([(f"{label} (held rows)", rest)], tables=("jobs",))
    log.info("%s: %d jobs", label, total + (held[0] if held else 0))


def _drop_owner_id(conn: Connection) -> None:
    conn.execute(text("ALTER TABLE receipt_shares DROP COLUMN IF EXISTS owner_id"))


def _restore_owner_id(conn: Connection) -> None:
    conn.execute(text("ALTER TABLE receipt_shares ADD COLUMN IF NOT EXISTS owner_id TEXT"))
    conn.execute(text("""
        UPDATE receipt_shares r SET owner_id = j.owner_id
          FROM jobs j
         WHERE j.job_id = r.job_id AND r.owner_id IS NULL
        """))


def upgrade() -> None:
    _rewrite_until_done("strip job payload copies", _STRIPPED, _HAS_COPY)
    apply_in_own_transactions(
        [("drop receipt_shares.owner_id", _drop_owner_id)], tables=("receipt_shares",)
    )


def downgrade() -> None:
    apply_in_own_transactions(
        [("restore receipt_shares.owner_id", _restore_owner_id)],
        tables=("receipt_shares", "jobs"),
    )
    _rewrite_until_done("restore job payload copies", _RESTORED, _LACKS_COPY)
