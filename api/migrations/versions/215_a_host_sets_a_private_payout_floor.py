"""A host sets a private payout floor: ``hosts.payout_floor_micros``.

The definitive billing rules ("Hosts: floors and a fixed take rate"): the
platform sets one customer rate per GPU type and tier, and each host sets only
a floor, the lowest payout per GPU-hour it will accept. Payout is the rate
less the one take rate, rounded down, plus the book row's payout top-up. A
machine is offered, listed and matched only while that payout is at or above
its floor; when the rate falls under the floor, the machine stops being
offered until the rate recovers. The floor applies to new rentals only: a
rental's payout is written once when it is placed (213).

The column is NULL when the host has set no floor, and otherwise a positive
whole number of cents, in micros, like every rate the price book holds. It is
private: no renter-facing response reads it.

The runtime floor moves to 215: placement and every listing read the column.
The release before it does not, so the column can be added while it serves.
Downgrade drops the column and every floor in it.

Revision ID: 215
Revises: 214
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "215"
down_revision = "214"
branch_labels = None
depends_on = None


def _run(*statements: str):
    def run(conn) -> None:
        for statement in statements:
            conn.execute(text(statement))

    return run


ADD_CONSTRAINT = """
    DO $$
    BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_constraint
                        WHERE conname = 'ck_hosts_payout_floor'
                          AND conrelid = 'hosts'::regclass) THEN
            ALTER TABLE hosts ADD CONSTRAINT ck_hosts_payout_floor
                CHECK (payout_floor_micros IS NULL
                       OR (payout_floor_micros > 0 AND payout_floor_micros % 10000 = 0))
                NOT VALID;
        END IF;
    END $$
"""


def _column_and_constraint(conn) -> None:
    """The floor column, and its check added NOT VALID.

    The check is added in the same unit as the column but NOT VALID, so
    adding it never scans ``hosts`` under the column's ACCESS EXCLUSIVE
    lock; the scan happens in the validation unit, under a lock that lets
    the fleet's heartbeats keep writing.
    """
    _run(
        "ALTER TABLE hosts ADD COLUMN IF NOT EXISTS payout_floor_micros BIGINT",
        ADD_CONSTRAINT,
    )(conn)


def _validate_constraint(conn) -> None:
    conn.execute(text("ALTER TABLE hosts VALIDATE CONSTRAINT ck_hosts_payout_floor"))


def upgrade() -> None:
    apply_in_own_transactions(
        [
            ("the host's payout floor", _column_and_constraint),
            ("validate the host payout floor check", _validate_constraint),
        ],
        tables=("hosts",),
    )


def downgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "the host's payout floor",
                _run(
                    "ALTER TABLE hosts DROP CONSTRAINT IF EXISTS ck_hosts_payout_floor",
                    "ALTER TABLE hosts DROP COLUMN IF EXISTS payout_floor_micros",
                ),
            ),
        ],
        tables=("hosts",),
    )
