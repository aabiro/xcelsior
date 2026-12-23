"""Every host is told of a change to the take before it starts, once each.

The definitive billing rules, "Changing it": hosts get 30 days' notice of a
change to what Xcelsior takes. The price book has held a take change back for
30 days since 221; nothing told a host about it. ``take_change_notices``
records each notice: which change (the config that first named the new take),
which account, and whether its email went out, so a host is told once and a
send that failed is tried again (``billing/take_notices.py``).

A new table only, so the old release keeps serving while this runs. The
runtime floor moves to 225: the background worker's task reads and writes it.

Revision ID: 225
Revises: 224
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "225"
down_revision = "224"
branch_labels = None
depends_on = None

CREATE_NOTICES = """
    CREATE TABLE IF NOT EXISTS take_change_notices (
        config_version BIGINT NOT NULL REFERENCES pricing_configs (config_version),
        user_id        TEXT NOT NULL,
        status         TEXT NOT NULL,
        attempts       INTEGER NOT NULL DEFAULT 1,
        detail         TEXT NOT NULL DEFAULT '',
        updated_at     TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        PRIMARY KEY (config_version, user_id),
        CONSTRAINT ck_take_change_notices_status
            CHECK (status IN ('working', 'done', 'failed', 'skipped')),
        CONSTRAINT ck_take_change_notices_attempts CHECK (attempts >= 1)
    )
"""


def _run(statement: str):
    def run(conn) -> None:
        conn.execute(text(statement))

    return run


def upgrade() -> None:
    apply_in_own_transactions(
        [("the notices of a take change", _run(CREATE_NOTICES))],
        tables=("take_change_notices",),
    )


def downgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "the notices of a take change",
                _run("DROP TABLE IF EXISTS take_change_notices"),
            )
        ],
        tables=("take_change_notices",),
    )
