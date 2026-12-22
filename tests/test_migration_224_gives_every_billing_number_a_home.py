"""Migration 224 seeds every pricing config with the billing numbers in effect, or refuses and changes nothing.

Before 224 the withdrawal minimum, the first withdrawal's wait and the review
thresholds were environment variables, and the zero-balance hold, the volume
rate, the smallest top-up and the failure credit were constants in code. 224
makes each a setting in ``pricing_configs`` with a CHECK, seeds every existing
config with the value the deployment ran with, and adds the config a
withdrawal, an earning and a zero-balance hold step was decided under; the
steps of a hold under way when it runs record the config in force, whose
seeded values are the ones those holds followed. A minimum outside $12 to $20
(owner decision 6), two rails' minimums that differ or a malformed variable
stops the upgrade before anything is written. Driven on a throwaway database
through the shipped Alembic path: upgraded to 223, upgraded, read back,
downgraded and upgraded again.
"""

from __future__ import annotations

import psycopg
import pytest

from tests.test_from_empty_bootstrap import empty_db  # noqa: F401
from tests.test_migration_from_production_snapshot import _alembic

DAY = 86_400
SETTINGS = (
    "payout_minimum_micros",
    "payout_first_hold_s",
    "payout_review_floor_micros",
    "payout_review_multiple_bp",
    "zero_balance_hold_s",
    "zero_balance_second_email_s",
    "volume_storage_rate_micros",
    "min_credit_purchase_micros",
    "failure_credit_hours",
)
#: The values the code ran with, which no variable decided.
CODE_VALUES = {
    "zero_balance_hold_s": 7 * DAY,
    "zero_balance_second_email_s": 4 * DAY,
    "volume_storage_rate_micros": 30_000,
    "min_credit_purchase_micros": 5_000_000,
    "failure_credit_hours": 1,
}
RECORDS = {
    "provider_withdrawals": ("config_version", "minimum_micros", "review_ceiling_micros"),
    "payout_splits": ("config_version",),
    "zero_balance_hold_steps": ("config_version",),
}
VARIABLES = (
    "XCELSIOR_PAYOUT_MIN_CAD",
    "XCELSIOR_WISE_MIN_PAYOUT_CAD",
    "XCELSIOR_PAYOUT_FIRST_HOLD_DAYS",
    "XCELSIOR_PAYOUT_REVIEW_FLOOR_CAD",
    "XCELSIOR_PAYOUT_REVIEW_MULTIPLE",
)


@pytest.fixture
def unset(monkeypatch):
    """No payout variable set, whatever the environment running the suite holds."""
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _version(conn) -> str:
    return conn.execute("SELECT version_num FROM alembic_version").fetchone()[0]


def _columns(conn, table: str, names) -> dict[str, tuple]:
    """``{column: (default, nullable)}`` for the columns of ``names`` that ``table`` has."""
    rows = conn.execute(
        "SELECT column_name, column_default, is_nullable FROM information_schema.columns"
        " WHERE table_name = %s AND column_name = ANY(%s)",
        (table, list(names)),
    ).fetchall()
    return {name: (default, nullable) for name, default, nullable in rows}


def _constraints(conn, names) -> dict[str, tuple[bool, str]]:
    """``{name: (validated, table it references)}`` for the constraints of ``names``."""
    rows = conn.execute(
        "SELECT conname, convalidated,"
        " CASE WHEN confrelid = 0 THEN '' ELSE confrelid::regclass::text END"
        " FROM pg_constraint WHERE conname = ANY(%s)",
        (list(names),),
    ).fetchall()
    return {name: (validated, references) for name, validated, references in rows}


def _schema(conn) -> dict[str, set[tuple]]:
    """Every column, constraint, index and trigger of the public schema, as the catalog
    states them: what a downgrade must give back exactly."""
    return {
        "columns": set(
            conn.execute(
                "SELECT c.relname, a.attname, format_type(a.atttypid, a.atttypmod),"
                " a.attnotnull, pg_get_expr(d.adbin, d.adrelid)"
                " FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid"
                " JOIN pg_namespace n ON n.oid = c.relnamespace"
                " LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum"
                " WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p')"
                " AND a.attnum > 0 AND NOT a.attisdropped"
            ).fetchall()
        ),
        "constraints": set(
            conn.execute(
                "SELECT conrelid::regclass::text, conname, pg_get_constraintdef(oid), convalidated"
                " FROM pg_constraint WHERE connamespace = 'public'::regnamespace"
            ).fetchall()
        ),
        "indexes": set(
            conn.execute(
                "SELECT tablename, indexname, indexdef FROM pg_indexes WHERE schemaname = 'public'"
            ).fetchall()
        ),
        "triggers": set(
            conn.execute(
                "SELECT tgrelid::regclass::text, tgname, pg_get_triggerdef(oid) FROM pg_trigger"
                " WHERE NOT tgisinternal"
            ).fetchall()
        ),
    }


def _step_under_way(conn) -> None:
    """The first step of a hold begun before 224: its email promised the 7-day hold."""
    conn.execute(
        "INSERT INTO zero_balance_hold_steps (customer_id, zero_since, step, status)"
        " VALUES ('customer-before-224', 1.0, 'zero_email', 'done')"
    )


def _recorded_config(conn) -> int | None:
    return conn.execute(
        "SELECT config_version FROM zero_balance_hold_steps"
        " WHERE customer_id = 'customer-before-224'"
    ).fetchone()[0]


def _config_in_force(conn) -> int:
    """The live book's config, else the newest: ``price_book.in_force``."""
    live = conn.execute(
        "SELECT b.config_version FROM live_price_book l"
        " JOIN price_books b ON b.book_version = l.book_version"
    ).fetchone()
    if live is not None:
        return live[0]
    return conn.execute("SELECT max(config_version) FROM pricing_configs").fetchone()[0]


def _seeds(conn) -> set[tuple]:
    return set(conn.execute(f"SELECT {', '.join(SETTINGS)} FROM pricing_configs").fetchall())


def _new_config_like_the_newest(conn, **changes) -> None:
    """A config that copies the newest with ``changes``; the CHECKs decide whether it is saved."""
    columns = [
        row[0]
        for row in conn.execute(
            "SELECT column_name FROM information_schema.columns"
            " WHERE table_name = 'pricing_configs' AND column_name <> 'config_version'"
            " ORDER BY ordinal_position"
        ).fetchall()
    ]
    picked = ", ".join(f"%({name})s" if name in changes else name for name in columns)
    conn.execute(
        f"INSERT INTO pricing_configs ({', '.join(columns)})"
        f" SELECT {picked} FROM pricing_configs ORDER BY config_version DESC LIMIT 1",
        changes,
    )


FOREIGN_KEYS = tuple(f"fk_{table}_config_version" for table in RECORDS)
RECORD_CHECKS = ("ck_provider_withdrawals_decided_terms",)
CHECKS = (
    "ck_pricing_configs_payout_minimum",
    "ck_pricing_configs_payout_first_hold",
    "ck_pricing_configs_payout_review_floor",
    "ck_pricing_configs_payout_review_multiple_bp",
    "ck_pricing_configs_zero_balance_hold",
    "ck_pricing_configs_zero_balance_second_email",
    "ck_pricing_configs_volume_storage_rate",
    "ck_pricing_configs_min_credit_purchase",
    "ck_pricing_configs_failure_credit_hours",
)


def test_the_upgrade_seeds_every_config_with_the_numbers_the_deployment_ran_with(
    empty_db, unset  # noqa: F811
):
    _alembic(empty_db, "upgrade", "223")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        configs = conn.execute("SELECT count(*) FROM pricing_configs").fetchone()[0]
        assert configs >= 1
        _step_under_way(conn)
        before = _schema(conn)

    unset.setenv("XCELSIOR_PAYOUT_MIN_CAD", "15")
    unset.setenv("XCELSIOR_WISE_MIN_PAYOUT_CAD", "15.00")
    unset.setenv("XCELSIOR_PAYOUT_FIRST_HOLD_DAYS", "3")
    unset.setenv("XCELSIOR_PAYOUT_REVIEW_FLOOR_CAD", "300")
    unset.setenv("XCELSIOR_PAYOUT_REVIEW_MULTIPLE", "2.5")
    _alembic(empty_db, "upgrade", "224")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        assert _version(conn) == "224"
        after = _schema(conn)
        for kind in ("constraints", "indexes", "triggers"):
            assert before[kind] <= after[kind], (
                f"224 changed or dropped {kind} it did not add: "
                f"{sorted(before[kind] - after[kind])}"
            )
        added = {(table, name) for table, name, _definition, _valid in after["constraints"]}
        added -= {(table, name) for table, name, _definition, _valid in before["constraints"]}
        assert added == {
            *(("pricing_configs", name) for name in CHECKS),
            *((table, f"fk_{table}_config_version") for table in RECORDS),
            ("provider_withdrawals", RECORD_CHECKS[0]),
        }, "each of 224's constraints is added, under a name nothing held"
        assert conn.execute("SELECT count(*) FROM pricing_configs").fetchone()[0] == configs
        seeded = {
            "payout_minimum_micros": 15_000_000,
            "payout_first_hold_s": 3 * DAY,
            "payout_review_floor_micros": 300_000_000,
            "payout_review_multiple_bp": 25_000,
            **CODE_VALUES,
        }
        assert _seeds(conn) == {tuple(seeded[name] for name in SETTINGS)}
        assert _columns(conn, "pricing_configs", SETTINGS) == dict.fromkeys(
            SETTINGS, (None, "NO")
        ), "no default: a new config names every setting"
        for table, columns in RECORDS.items():
            assert _columns(conn, table, columns) == dict.fromkeys(
                columns, (None, "YES")
            ), f"{table}: a record from before 224 names no config"
        assert _constraints(conn, FOREIGN_KEYS) == dict.fromkeys(
            FOREIGN_KEYS, (True, "pricing_configs")
        )
        assert _constraints(conn, CHECKS + RECORD_CHECKS) == dict.fromkeys(
            CHECKS + RECORD_CHECKS, (True, "")
        )
        in_force = _config_in_force(conn)
        assert _recorded_config(conn) == in_force, "a hold under way keeps the date it gave"
        held = conn.execute(
            "SELECT zero_balance_hold_s, zero_balance_second_email_s FROM pricing_configs"
            " WHERE config_version = %s",
            (in_force,),
        ).fetchone()
        assert held == (7 * DAY, 4 * DAY), "the values the hold's emails were written from"

        # The CHECKs hold every config written after, whatever wrote it.
        for refused, constraint in (
            ({"payout_minimum_micros": 11_990_000}, "payout_minimum"),
            ({"payout_minimum_micros": 20_010_000}, "payout_minimum"),
            ({"payout_minimum_micros": 15_000_001}, "payout_minimum"),
            ({"payout_first_hold_s": -1}, "payout_first_hold"),
            ({"payout_review_floor_micros": 0}, "payout_review_floor"),
            ({"payout_review_multiple_bp": 9_999}, "payout_review_multiple_bp"),
            ({"zero_balance_hold_s": 7 * DAY + 1}, "zero_balance_hold"),
            ({"zero_balance_second_email_s": 7 * DAY}, "zero_balance_second_email"),
            ({"volume_storage_rate_micros": 0}, "volume_storage_rate"),
            ({"min_credit_purchase_micros": 4_999_999}, "min_credit_purchase"),
            ({"min_credit_purchase_micros": 10_000_010_000}, "min_credit_purchase"),
            ({"failure_credit_hours": -1}, "failure_credit_hours"),
        ):
            with pytest.raises(psycopg.errors.CheckViolation, match=constraint):
                _new_config_like_the_newest(conn, **refused)
        _new_config_like_the_newest(conn, payout_minimum_micros=12_000_000)
        _new_config_like_the_newest(conn, payout_minimum_micros=20_000_000)

    _alembic(empty_db, "downgrade", "223")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        assert _version(conn) == "223"
        assert _schema(conn) == before, "the downgrade gives back 223's schema exactly"

    for name in VARIABLES:
        unset.delenv(name)
    _alembic(empty_db, "upgrade", "224")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        defaults = {
            "payout_minimum_micros": 20_000_000,
            "payout_first_hold_s": 7 * DAY,
            "payout_review_floor_micros": 250_000_000,
            "payout_review_multiple_bp": 30_000,
            **CODE_VALUES,
        }
        assert _seeds(conn) == {
            tuple(defaults[name] for name in SETTINGS)
        }, "unset: the values the code shipped"
        assert _recorded_config(conn) == _config_in_force(conn), "recorded again"


@pytest.mark.parametrize(
    ("foreign", "named"),
    [
        # A CHECK under the name of 224's that holds another column (as 180's
        # ck_provider_withdrawals_terms did under the name 224 first chose).
        (
            "ALTER TABLE provider_withdrawals ADD CONSTRAINT"
            " ck_provider_withdrawals_decided_terms CHECK (amount_micros > 0)",
            "ck_provider_withdrawals_decided_terms",
        ),
        # A foreign key under 224's name that is a CHECK.
        (
            "ALTER TABLE payout_splits ADD CONSTRAINT"
            " fk_payout_splits_config_version CHECK (true)",
            "fk_payout_splits_config_version",
        ),
        # A column of 224's name and another type.
        (
            "ALTER TABLE zero_balance_hold_steps ADD COLUMN config_version TEXT",
            "zero_balance_hold_steps.config_version",
        ),
        (
            "ALTER TABLE pricing_configs ADD COLUMN failure_credit_hours NUMERIC",
            "pricing_configs.failure_credit_hours",
        ),
    ],
)
def test_a_name_224_adds_held_by_something_else_stops_it_before_it_writes(
    empty_db, unset, foreign, named  # noqa: F811
):
    """224's adds are "if not exists" and its drops are by name: one held by something
    else would be skipped on the way up and dropped on the way down."""
    _alembic(empty_db, "upgrade", "223")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        conn.execute(foreign)
        before = _schema(conn)

    result = _alembic(empty_db, "upgrade", "224", check=False)
    assert result.returncode != 0
    assert named in result.stderr and "not migration 224's" in result.stderr, result.stderr[-2000:]
    with psycopg.connect(empty_db, autocommit=True) as conn:
        assert _version(conn) == "223"
        assert _schema(conn) == before, "refused before anything was written"


#: Deployments 224 refuses to upgrade, and the name its refusal gives.
REFUSED = (
    ({"XCELSIOR_PAYOUT_MIN_CAD": "1"}, "$12 to $20"),
    ({"XCELSIOR_PAYOUT_MIN_CAD": "11.99"}, "$12 to $20"),
    ({"XCELSIOR_PAYOUT_MIN_CAD": "25"}, "$12 to $20"),
    ({"XCELSIOR_PAYOUT_MIN_CAD": "abc"}, "XCELSIOR_PAYOUT_MIN_CAD"),
    ({"XCELSIOR_PAYOUT_MIN_CAD": "15.005"}, "XCELSIOR_PAYOUT_MIN_CAD"),
    (
        {"XCELSIOR_PAYOUT_MIN_CAD": "20", "XCELSIOR_WISE_MIN_PAYOUT_CAD": "18"},
        "XCELSIOR_WISE_MIN_PAYOUT_CAD",
    ),
    # Unset, the minimum was $20; a Wise minimum of $15 is a second minimum.
    ({"XCELSIOR_WISE_MIN_PAYOUT_CAD": "15"}, "XCELSIOR_WISE_MIN_PAYOUT_CAD"),
    ({"XCELSIOR_PAYOUT_REVIEW_FLOOR_CAD": "0"}, "XCELSIOR_PAYOUT_REVIEW_FLOOR_CAD"),
    ({"XCELSIOR_PAYOUT_FIRST_HOLD_DAYS": "a week"}, "XCELSIOR_PAYOUT_FIRST_HOLD_DAYS"),
    ({"XCELSIOR_PAYOUT_REVIEW_MULTIPLE": "nan"}, "XCELSIOR_PAYOUT_REVIEW_MULTIPLE"),
)


def test_a_value_the_config_refuses_stops_the_upgrade_and_changes_nothing(
    empty_db, unset  # noqa: F811
):
    _alembic(empty_db, "upgrade", "223")
    for variables, named in REFUSED:
        for name in VARIABLES:
            unset.delenv(name, raising=False)
        for name, value in variables.items():
            unset.setenv(name, value)
        result = _alembic(empty_db, "upgrade", "224", check=False)
        assert result.returncode != 0, variables
        assert named in result.stdout + result.stderr, variables
        with psycopg.connect(empty_db) as conn:
            assert _version(conn) == "223", variables
            assert _columns(conn, "pricing_configs", SETTINGS) == {}, variables
            for table, columns in RECORDS.items():
                assert _columns(conn, table, columns) == {}, (variables, table)
