"""Identify isolated serverless endpoints created for an approved invocation."""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "175"
down_revision = "174"
branch_labels = None
depends_on = None


def _add_columns_and_check(conn) -> None:
    conn.execute(text("""ALTER TABLE serverless_endpoints
           ADD COLUMN IF NOT EXISTS single_run boolean NOT NULL DEFAULT false,
           ADD COLUMN IF NOT EXISTS single_run_rate_micros bigint"""))
    constraint_exists = conn.execute(text("""SELECT 1 FROM pg_constraint
        WHERE conrelid='serverless_endpoints'::regclass
          AND conname='ck_serverless_single_run_bounded'""")).scalar()
    if not constraint_exists:
        conn.execute(text("""ALTER TABLE serverless_endpoints
           ADD CONSTRAINT ck_serverless_single_run_bounded CHECK (
               NOT single_run OR (
                   action_plan_id IS NOT NULL AND spend_limit_micros IS NOT NULL
                   AND spend_limit_micros > 0
                   AND COALESCE(total_cost_micros, 0) <= spend_limit_micros
                   AND single_run_rate_micros IS NOT NULL
                   AND single_run_rate_micros > 0 AND min_workers = 0
                   AND max_workers = 1 AND max_concurrency = 1 AND NOT keep_warm
               )
           ) NOT VALID"""))


def _validate_check(conn) -> None:
    conn.execute(text("""ALTER TABLE serverless_endpoints
        VALIDATE CONSTRAINT ck_serverless_single_run_bounded"""))


def _drop_columns_and_check(conn) -> None:
    conn.execute(text("""ALTER TABLE serverless_endpoints
        DROP CONSTRAINT IF EXISTS ck_serverless_single_run_bounded,
        DROP COLUMN IF EXISTS single_run,
        DROP COLUMN IF EXISTS single_run_rate_micros"""))


def upgrade() -> None:
    apply_in_own_transactions(
        [
            ("add isolated inference fields and check", _add_columns_and_check),
            ("validate the inference check under a lighter lock", _validate_check),
        ],
        tables=("serverless_endpoints",),
    )


def downgrade() -> None:
    apply_in_own_transactions(
        [("drop isolated inference fields and check", _drop_columns_and_check)],
        tables=("serverless_endpoints",),
    )
