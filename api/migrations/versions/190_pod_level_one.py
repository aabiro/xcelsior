"""One verified GPU racked is a pod.

**`pod_events` level terms**: a pod now levels up at 1, 4 and 8 verified GPUs
racked (it was 2, 4 and 8), so a ``pod_level`` event may record level 1. Level
2 stays allowed: events written before this change keep their history.

Profiles domain. One idempotent unit in its own short-lock transaction
(migrations/lock_safe.py): the new terms are added ``NOT VALID`` and validated
separately, so the table is never scanned under the stronger lock. The runtime
floor moves to 190: a rack change that reaches level 1 writes such an event.
Downgrade refuses while a level-1 event exists, since the old terms forbid it.
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "190"
down_revision = "189"
branch_labels = None
depends_on = None

# Written out in full, not built from lists: no identifier is interpolated
# into DDL (tests/test_sql_injection_guard.py).
TERMS_FROM_ONE = """
    ALTER TABLE pod_events
      ADD CONSTRAINT ck_pod_events_terms
      CHECK (
          kind IN ('racked', 'moved', 'unracked', 'paused', 'resumed', 'pod_level')
          AND (bay IS NULL OR bay BETWEEN 0 AND 7)
          AND ((kind = 'pod_level') = (level IS NOT NULL))
          AND (level IS NULL OR level IN (1, 2, 4, 8))
          AND ((kind = 'pod_level') OR gpu_device_id IS NOT NULL)
      ) NOT VALID
"""

TERMS_FROM_TWO = """
    ALTER TABLE pod_events
      ADD CONSTRAINT ck_pod_events_terms
      CHECK (
          kind IN ('racked', 'moved', 'unracked', 'paused', 'resumed', 'pod_level')
          AND (bay IS NULL OR bay BETWEEN 0 AND 7)
          AND ((kind = 'pod_level') = (level IS NOT NULL))
          AND (level IS NULL OR level IN (2, 4, 8))
          AND ((kind = 'pod_level') OR gpu_device_id IS NOT NULL)
      ) NOT VALID
"""

DROP_TERMS = "ALTER TABLE pod_events DROP CONSTRAINT IF EXISTS ck_pod_events_terms"
VALIDATE_TERMS = "ALTER TABLE pod_events VALIDATE CONSTRAINT ck_pod_events_terms"

TABLES = ("pod_events",)


def _exec(sql: str):
    return lambda conn: conn.execute(text(sql))


def _swap(terms: str):
    def run(conn):
        conn.execute(text(DROP_TERMS))
        conn.execute(text(terms))

    return run


def upgrade():
    apply_in_own_transactions(
        [
            ("pod_events terms from level 1", _swap(TERMS_FROM_ONE)),
            ("pod_events validate terms", _exec(VALIDATE_TERMS)),
        ],
        tables=TABLES,
    )


def _refuse_if_level_one(conn):
    count = conn.execute(
        text("SELECT count(*) FROM pod_events WHERE kind = 'pod_level' AND level = 1")
    ).scalar()
    if count:
        raise RuntimeError(
            f"refusing to downgrade 190: pod_events holds {count} level-1 event(s), "
            "which the old terms forbid"
        )


def downgrade():
    apply_in_own_transactions(
        [
            ("refuse while a level-1 event exists", _refuse_if_level_one),
            ("pod_events terms from level 2", _swap(TERMS_FROM_TWO)),
            ("pod_events validate terms", _exec(VALIDATE_TERMS)),
        ],
        tables=TABLES,
    )
