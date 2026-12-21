"""Every billing number beside the take is a setting in the pricing config.

The definitive billing rules, "Data model and billing rules", and the owner's
rulings of December 19 (decision 6: the withdrawal minimum changes without
code, between $12 and $20). Until now these lived in environment variables
and code constants; each becomes a ``pricing_configs`` column that changes as a
new config row and is read through the config in force (``core/
billing_terms.py`` names and guards them):

* ``payout_minimum_micros``: the smallest withdrawal, on every payout rail.
  CHECK $12 to $20, whole cents (``ck_pricing_configs_payout_minimum``). An
  admin's per-provider override (``provider_accounts.payout_minimum_micros``)
  stays and is not bound by it.
* ``payout_first_hold_s``: how long a provider's first withdrawal waits.
* ``payout_review_floor_micros``, ``payout_review_multiple_bp``: a withdrawal
  above both waits for an admin.
* ``zero_balance_hold_s``, ``zero_balance_second_email_s``: the zero-balance
  disk hold and when its second email goes out, whole days.
* ``volume_storage_rate_micros``: what a volume costs per GB-month (was the
  float ``VOLUME_PRICE_PER_GB_MONTH_CAD = 0.03``).
* ``min_credit_purchase_micros``: the smallest top-up (was ``_MIN_TOPUP_CAD``).
* ``failure_credit_hours``: a renter's credit when the host fails (was
  ``CREDIT_HOURS``).

Every existing version is given the value in effect when this runs: the
deployment's variable where one decided it (``XCELSIOR_PAYOUT_MIN_CAD`` and
``XCELSIOR_WISE_MIN_PAYOUT_CAD``, ``XCELSIOR_PAYOUT_FIRST_HOLD_DAYS``,
``XCELSIOR_PAYOUT_REVIEW_FLOOR_CAD``, ``XCELSIOR_PAYOUT_REVIEW_MULTIPLE``), read
the way the code read it, else the code's own value. A value the config would
refuse stops the migration and changes nothing: a minimum outside $12 to $20,
or two rails' minimums that differ, since there is one minimum now. The
columns keep no default: a new config names every setting (``billing/
price_book.py`` fills them from the config before it).

**What a record was decided under** (each nullable, empty on rows from before):

* ``provider_withdrawals``: ``config_version``, ``minimum_micros`` and
  ``review_ceiling_micros``, the terms a withdrawal was requested under. Its
  first-withdrawal wait is already frozen as ``hold_until``. The three are
  recorded together or not at all, each amount above zero
  (``ck_provider_withdrawals_decided_terms``).
* ``payout_splits``: ``config_version``, the config in force when an earning
  accrued.
* ``zero_balance_hold_steps``: ``config_version``, the config a hold's steps
  follow, recorded with its first step, so a hold keeps the dates its emails
  promised. The steps taken before 224 followed the 7-day hold and the
  4-day second email in code, the values this migration seeds into every
  config, so they record the config in force when it runs: a hold under way
  keeps the date its first email gave, whatever a later config says.

Each references ``pricing_configs``, so an unknown version is refused.

Each unit is idempotent and runs in its own short-lock transaction. The old
release keeps serving while this runs (a blue-green deploy migrates before it
swaps): it reads none of the new columns, and the records it inserts leave
them empty, which their constraints allow. Its one insert into
``pricing_configs``, an admin saving a new config
(``price_book.create_config``), names none of the nine settings, which have no
default, so the database refuses it until the new release is live: a config
is saved after the swap. Downgrade drops them. The runtime floor moves to 224:
every reader of these settings reads the columns.

Revision ID: 224
Revises: 223
"""

import os
from decimal import Decimal, InvalidOperation

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "224"
down_revision = "223"
branch_labels = None
depends_on = None

MICROS_PER_CAD = 1_000_000
MICROS_PER_CENT = 10_000
DAY_S = 86_400

#: Decision 6: the withdrawal minimum stays between $12 and $20.
MINIMUM_FLOOR_MICROS = 12 * MICROS_PER_CAD
MINIMUM_CEILING_MICROS = 20 * MICROS_PER_CAD

#: The largest single top-up (core/billing_terms.MAX_TOPUP_MICROS, an operational
#: limit). A minimum top-up above it would refuse every payment, and the code
#: refuses to read such a config, so the database refuses to hold one: the
#: database and the code accept the same configs. Written out, as a migration
#: never imports code that may change after it.
LARGEST_TOPUP_MICROS = 10_000 * MICROS_PER_CAD

#: The values the code ran with where no variable decided them.
CODE_VALUES = {
    "zero_balance_hold_s": 7 * DAY_S,  # zero_balance_hold.HOLD_S
    "zero_balance_second_email_s": 4 * DAY_S,  # zero_balance_hold.SECOND_EMAIL_S
    "volume_storage_rate_micros": 30_000,  # volumes.VOLUME_PRICE_PER_GB_MONTH_CAD = 0.03
    "min_credit_purchase_micros": 5 * MICROS_PER_CAD,  # routes.billing._MIN_TOPUP_CAD = 5
    "failure_credit_hours": 1,  # host_failures.CREDIT_HOURS
}


def _decimal(name: str, default: str) -> Decimal:
    raw = os.environ.get(name, "").strip() or default
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise RuntimeError(f"{name}={raw!r} is not a number; set it right or unset it") from exc
    if not value.is_finite():
        raise RuntimeError(f"{name}={raw!r} is not a number; set it right or unset it")
    return value


def _cad_micros(name: str, default: str) -> int:
    """A CAD amount the way billing/provider_payouts.py read it: positive, whole cents."""
    micros = int(_decimal(name, default) * MICROS_PER_CAD)
    if micros <= 0 or micros % MICROS_PER_CENT:
        raise RuntimeError(f"{name} must be a positive amount in whole cents to be carried over")
    return micros


def payout_minimum_micros() -> int:
    """The one withdrawal minimum both rails ran with, or a refusal."""
    minimum = _cad_micros("XCELSIOR_PAYOUT_MIN_CAD", "20")
    if os.environ.get("XCELSIOR_WISE_MIN_PAYOUT_CAD", "").strip():
        wise = _cad_micros("XCELSIOR_WISE_MIN_PAYOUT_CAD", "20")
        if wise != minimum:
            raise RuntimeError(
                "XCELSIOR_PAYOUT_MIN_CAD and XCELSIOR_WISE_MIN_PAYOUT_CAD differ; the pricing "
                "config has one withdrawal minimum for every rail. Set them equal or unset "
                "XCELSIOR_WISE_MIN_PAYOUT_CAD, then migrate."
            )
    if not MINIMUM_FLOOR_MICROS <= minimum <= MINIMUM_CEILING_MICROS:
        raise RuntimeError(
            f"the withdrawal minimum is ${Decimal(minimum) / MICROS_PER_CAD}; the pricing "
            "config takes $12 to $20 (owner decision 6). A new decision comes first."
        )
    return minimum


def seed_values() -> dict[str, int]:
    """Every new setting's value for the existing configs: what was in effect."""
    hold_s = _decimal("XCELSIOR_PAYOUT_FIRST_HOLD_DAYS", "7") * DAY_S
    if hold_s != int(hold_s):
        raise RuntimeError("XCELSIOR_PAYOUT_FIRST_HOLD_DAYS must come to whole seconds")
    multiple = max(Decimal(1), _decimal("XCELSIOR_PAYOUT_REVIEW_MULTIPLE", "3")) * 10_000
    if multiple != int(multiple):
        raise RuntimeError("XCELSIOR_PAYOUT_REVIEW_MULTIPLE must come to whole basis points")
    return {
        "payout_minimum_micros": payout_minimum_micros(),
        # The code read max(0, days) and max(1, multiple): the effective values.
        "payout_first_hold_s": max(0, int(hold_s)),
        "payout_review_floor_micros": _cad_micros("XCELSIOR_PAYOUT_REVIEW_FLOOR_CAD", "250"),
        "payout_review_multiple_bp": int(multiple),
        **CODE_VALUES,
    }


#: column -> (SQL type, the CHECK on it)
COLUMNS = {
    "payout_minimum_micros": (
        "BIGINT",
        f"payout_minimum_micros BETWEEN {MINIMUM_FLOOR_MICROS} AND {MINIMUM_CEILING_MICROS}"
        f" AND payout_minimum_micros % {MICROS_PER_CENT} = 0",
    ),
    "payout_first_hold_s": ("INTEGER", "payout_first_hold_s >= 0"),
    "payout_review_floor_micros": (
        "BIGINT",
        f"payout_review_floor_micros > 0 AND payout_review_floor_micros % {MICROS_PER_CENT} = 0",
    ),
    "payout_review_multiple_bp": ("INTEGER", "payout_review_multiple_bp >= 10000"),
    "zero_balance_hold_s": (
        "INTEGER",
        f"zero_balance_hold_s > 0 AND zero_balance_hold_s % {DAY_S} = 0",
    ),
    "zero_balance_second_email_s": (
        "INTEGER",
        "zero_balance_second_email_s > 0 AND zero_balance_second_email_s < zero_balance_hold_s"
        f" AND zero_balance_second_email_s % {DAY_S} = 0",
    ),
    "volume_storage_rate_micros": ("BIGINT", "volume_storage_rate_micros > 0"),
    "min_credit_purchase_micros": (
        "BIGINT",
        f"min_credit_purchase_micros > 0 AND min_credit_purchase_micros <= {LARGEST_TOPUP_MICROS}"
        f" AND min_credit_purchase_micros % {MICROS_PER_CENT} = 0",
    ),
    "failure_credit_hours": ("INTEGER", "failure_credit_hours >= 0"),
}


def _constraint(column: str) -> str:
    return "ck_pricing_configs_" + column.removesuffix("_micros").removesuffix("_s")


def _run(*statements: str):
    def run(conn) -> None:
        for statement in statements:
            conn.execute(text(statement))

    return run


def _config_statements(values: dict[str, int]) -> list[str]:
    # Each seed is a whole number checked above, never text from the environment.
    add = "ALTER TABLE pricing_configs " + ", ".join(
        f"ADD COLUMN IF NOT EXISTS {name} {kind} NOT NULL DEFAULT {int(values[name])}"
        for name, (kind, _check) in COLUMNS.items()
    )
    drop_defaults = "ALTER TABLE pricing_configs " + ", ".join(
        f"ALTER COLUMN {name} DROP DEFAULT" for name in COLUMNS
    )
    checks = "\n".join(
        _add_once("pricing_configs", _constraint(name), f"CHECK ({check})")
        for name, (_kind, check) in COLUMNS.items()
    )
    return [add, drop_defaults, f"DO $$\nBEGIN{checks}\nEND $$"]


def _add_once(table: str, name: str, definition: str) -> str:
    """PL/pgSQL that adds constraint ``name`` unless this migration already did.

    A run stopped part way is run again, so each add is skipped when its name is
    there; ``_nothing_else_holds_its_names`` has already proved that one is 224's.
    """
    return f"""
        IF NOT EXISTS (SELECT 1 FROM pg_constraint
                        WHERE conname = '{name}' AND conrelid = '{table}'::regclass) THEN
            ALTER TABLE {table} ADD CONSTRAINT {name} {definition};
        END IF;"""


#: table -> extra columns besides config_version
RECORDS = {
    "provider_withdrawals": ("minimum_micros BIGINT", "review_ceiling_micros BIGINT"),
    "payout_splits": (),
    "zero_balance_hold_steps": (),
}

#: table -> (name, CHECK) on what it records: a withdrawal's terms come together.
#: A CHECK passes when it comes to NULL, so every term is compared through
#: COALESCE: ``minimum_micros > 0`` alone would let a NULL minimum through.
#: (``ck_provider_withdrawals_terms`` is migration 180's rail, currency and
#: amount check; this one is named for what it holds.)
RECORD_CHECKS = {
    "provider_withdrawals": (
        "ck_provider_withdrawals_decided_terms",
        "(config_version IS NULL AND minimum_micros IS NULL AND review_ceiling_micros IS NULL)"
        " OR (config_version IS NOT NULL AND COALESCE(minimum_micros, 0) > 0"
        " AND COALESCE(review_ceiling_micros, 0) > 0)",
    ),
}


def _record_constraints(table: str) -> list[tuple[str, str]]:
    """``(name, definition)`` of each constraint on what ``table`` records."""
    constraints = [
        (
            f"fk_{table}_config_version",
            "FOREIGN KEY (config_version) REFERENCES pricing_configs (config_version)",
        )
    ]
    if table in RECORD_CHECKS:
        name, check = RECORD_CHECKS[table]
        constraints.append((name, f"CHECK ({check})"))
    return constraints


def _record_statements(table: str) -> list[str]:
    """The columns, and their constraints added NOT VALID: no scan under the add's lock."""
    columns = ("config_version BIGINT", *RECORDS[table])
    adds = "\n".join(
        _add_once(table, name, f"{definition} NOT VALID")
        for name, definition in _record_constraints(table)
    )
    return [
        f"ALTER TABLE {table} "
        + ", ".join(f"ADD COLUMN IF NOT EXISTS {column}" for column in columns),
        f"DO $$\nBEGIN{adds}\nEND $$",
    ]


def _record_validations(table: str) -> list[str]:
    """Each constraint validated in a transaction of its own, under SHARE UPDATE EXCLUSIVE:
    writes to ``table`` go on while it scans."""
    return [
        f"ALTER TABLE {table} VALIDATE CONSTRAINT {name}" for name, _ in _record_constraints(table)
    ]


def _owned_columns() -> list[tuple[str, str, str]]:
    """``(table, column, SQL type)`` of every column 224 adds."""
    owned = [("pricing_configs", name, kind) for name, (kind, _check) in COLUMNS.items()]
    for table, extra in RECORDS.items():
        owned += [(table, *column.split()) for column in ("config_version BIGINT", *extra)]
    return owned


def _owned_constraints() -> list[tuple[str, str, str, str]]:
    """``(table, name, definition, a column it holds)`` of every constraint 224 adds."""
    owned = [
        ("pricing_configs", _constraint(name), f"CHECK ({check})", name)
        for name, (_kind, check) in COLUMNS.items()
    ]
    for table in RECORDS:
        owned += [
            (table, name, definition, "config_version")
            for name, definition in _record_constraints(table)
        ]
    return owned


def _nothing_else_holds_its_names() -> str:
    """PL/pgSQL that stops the upgrade, before it writes anything, when a column or
    constraint of a name 224 adds is there already and is not 224's.

    Every add is ``IF NOT EXISTS`` so that a run stopped part way can be run
    again, and every drop is by name, so a name alone is not proof. Migration 180
    already had a ``ck_provider_withdrawals_terms``: a CHECK of that name added
    "if not exists" was skipped in silence, and the downgrade dropped 180's. One
    of 224's names is 224's own only when it is the same kind (a column of the
    same type; a CHECK or a foreign key holding the column it is for).
    """
    checks = [f"""
        IF EXISTS (SELECT 1 FROM pg_attribute
                    WHERE attrelid = '{table}'::regclass AND attname = '{column}'
                      AND NOT attisdropped
                      AND format_type(atttypid, atttypmod) <> '{kind.lower()}') THEN
            RAISE EXCEPTION 'column %.% is there already with another type; it is not '
                            'migration 224''s, which stops before writing anything',
                            '{table}', '{column}';
        END IF;""" for table, column, kind in _owned_columns()]
    checks += [f"""
        IF EXISTS (SELECT 1 FROM pg_constraint c
                    WHERE c.conname = '{name}' AND c.conrelid = '{table}'::regclass
                      AND (c.contype <> '{"f" if definition.startswith("FOREIGN") else "c"}'
                           OR NOT EXISTS (
                               SELECT 1 FROM pg_attribute a
                                WHERE a.attrelid = c.conrelid AND a.attnum = ANY (c.conkey)
                                  AND a.attname = '{column}'))) THEN
            RAISE EXCEPTION 'constraint % on % is there already and does not hold %; it is '
                            'not migration 224''s, which stops before writing anything',
                            '{name}', '{table}', '{column}';
        END IF;""" for table, name, definition, column in _owned_constraints()]
    return f"DO $$\nBEGIN{''.join(checks)}\nEND $$"


#: The steps of holds begun before 224 followed the values seeded above, which
#: every config now holds; they record the config in force (the live book's,
#: else the newest, as ``price_book.in_force`` reads it).
BACKFILL_HOLD_STEPS = """
    UPDATE zero_balance_hold_steps
       SET config_version = COALESCE(
               (SELECT b.config_version FROM live_price_book l
                  JOIN price_books b ON b.book_version = l.book_version),
               (SELECT max(config_version) FROM pricing_configs))
     WHERE config_version IS NULL
"""


def upgrade() -> None:
    values = seed_values()
    apply_in_own_transactions(
        [
            ("no name 224 adds is another's", _run(_nothing_else_holds_its_names())),
            (
                "every billing number beside the take in the pricing config",
                _run(*_config_statements(values)),
            ),
            *(
                (f"the config {table} was decided under", _run(*_record_statements(table)))
                for table in RECORDS
            ),
            *(
                (f"{table}'s constraints hold every row", _run(*_record_validations(table)))
                for table in RECORDS
            ),
            ("the holds under way keep the dates they gave", _run(BACKFILL_HOLD_STEPS)),
        ],
        tables=("pricing_configs", "live_price_book", "price_books", *RECORDS),
    )


def _record_drops(table: str) -> list[str]:
    constraints = [f"fk_{table}_config_version"]
    if table in RECORD_CHECKS:
        constraints.append(RECORD_CHECKS[table][0])
    columns = [column.split()[0] for column in ("config_version", *RECORDS[table])]
    return [
        f"ALTER TABLE {table} "
        + ", ".join(f"DROP CONSTRAINT IF EXISTS {name}" for name in constraints),
        f"ALTER TABLE {table} " + ", ".join(f"DROP COLUMN IF EXISTS {name}" for name in columns),
    ]


def downgrade() -> None:
    apply_in_own_transactions(
        [
            *(
                (f"the config {table} was decided under", _run(*_record_drops(table)))
                for table in RECORDS
            ),
            (
                "every billing number beside the take in the pricing config",
                _run(
                    "ALTER TABLE pricing_configs "
                    + ", ".join(
                        f"DROP CONSTRAINT IF EXISTS {_constraint(name)}" for name in COLUMNS
                    ),
                    "ALTER TABLE pricing_configs "
                    + ", ".join(f"DROP COLUMN IF EXISTS {name}" for name in COLUMNS),
                ),
            ),
        ],
        tables=("pricing_configs", *RECORDS),
    )
