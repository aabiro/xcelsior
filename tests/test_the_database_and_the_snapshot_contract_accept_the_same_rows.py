"""The database and the billing snapshot contract accept the same price rows.

A snapshot is read from ``price_rows`` and ``gpu_types``. If the database held
a row the contract refused, the snapshot of the live book would fail on the day
it was needed; if the contract accepted a row the database refuses, a reader
would trust a value billing never wrote. So for every field of
``snapshot_contract.PriceRow`` each boundary is put to both: inserted into the
real tables inside a savepoint that is always rolled back, and validated by the
contract. They must decide every one the same way.
"""

from __future__ import annotations

import os

import psycopg
import pytest
from pydantic import ValidationError

os.environ.setdefault("XCELSIOR_ENV", "test")

import snapshot_contract as contract  # noqa: E402

pytestmark = pytest.mark.needs_db

GPU = {
    "gpu_model": "Parity Test GPU",
    "vram_gb": 24,
    "form_factor": "PCIe",
    "high_frequency": False,
}
ROW = {
    "tier": "standard",
    "list_rate_micros": 1_000_000,
    "base_rate_micros": 1_000_000,
    "payout_topup_micros": 0,
    "set_by_hand": False,
    "carried_over": False,
    "market_ref_micros": None,
    "floor_micros": 0,
    "ceiling_micros": None,
    "busy_bp": None,
}
MAX = 2**63 - 1
WHOLE_CENTS_MAX = MAX - MAX % 10_000

#: Values each field is tried with, around every rule either side states.
BOUNDARIES: dict[str, list] = {
    "gpu_model": ["", "x", "x" * 500, None],
    "vram_gb": [-1, 0, 1, 2**31 - 1, 2**31, None],
    "form_factor": ["PCIe", "SXM", "OAM", "NVL", "pcie", None],
    "high_frequency": [True, False, None],
    "tier": ["community", "standard", "pro", "secure", "platinum", None],
    "list_rate_micros": [-10_000, 0, 1, 10_000, 10_001, WHOLE_CENTS_MAX, 2**63, None],
    "base_rate_micros": [-10_000, 0, 1, 10_000, 10_001, WHOLE_CENTS_MAX, 2**63, None],
    "payout_topup_micros": [-10_000, 0, 5_000, 10_000, WHOLE_CENTS_MAX, 2**63, None],
    "set_by_hand": [True, False, None],
    "carried_over": [True, False, None],
    "market_ref_micros": [None, -(2**63), -1, 0, 1, MAX, 2**63],
    "floor_micros": [-(2**63) - 1, -(2**63), -1, 0, 1_000_000, 1_000_001, MAX, 2**63, None],
    "ceiling_micros": [None, -(2**63), -1, 0, 1_000_001, MAX, 2**63],
    "busy_bp": [None, -1, 0, 10_000, 10_001],
}


class _Accepted(Exception):
    """Raised after an insert succeeds, so its savepoint is rolled back."""


def _database_takes(conn, book: int, gpu: dict, row: dict) -> bool:
    try:
        with conn.transaction():
            gpu_type_id = conn.execute(
                """INSERT INTO gpu_types (gpu_model, vram_gb, form_factor, high_frequency, updated_by)
                   VALUES (%(gpu_model)s, %(vram_gb)s, %(form_factor)s, %(high_frequency)s, 'test')
                   RETURNING gpu_type_id""",
                gpu,
            ).fetchone()[0]
            conn.execute(
                """INSERT INTO price_rows (book_version, gpu_type_id, tier, list_rate_micros,
                       base_rate_micros, payout_topup_micros, set_by_hand, carried_over,
                       market_ref_micros, floor_micros, ceiling_micros, busy_bp)
                   VALUES (%(book)s, %(gpu_type_id)s, %(tier)s, %(list_rate_micros)s,
                       %(base_rate_micros)s, %(payout_topup_micros)s, %(set_by_hand)s,
                       %(carried_over)s, %(market_ref_micros)s, %(floor_micros)s,
                       %(ceiling_micros)s, %(busy_bp)s)""",
                {**row, "book": book, "gpu_type_id": gpu_type_id},
            )
            raise _Accepted
    except _Accepted:
        return True
    except (
        psycopg.errors.CheckViolation,
        psycopg.errors.NotNullViolation,
        psycopg.errors.NumericValueOutOfRange,
    ):
        return False


def _contract_takes(gpu: dict, row: dict) -> bool:
    try:
        contract.PriceRow.model_validate({**gpu, **row, "gpu_type_id": 1})
    except ValidationError:
        return False
    return True


@pytest.fixture
def book():
    """A connection holding an unpublished test book; everything is rolled back."""
    with psycopg.connect(os.environ["XCELSIOR_POSTGRES_DSN"]) as conn:
        with conn.transaction(force_rollback=True):
            config = conn.execute("SELECT max(config_version) FROM pricing_configs").fetchone()[0]
            version = conn.execute(
                """INSERT INTO price_books (config_version, slot_at, published_by, reason)
                   SELECT %s, COALESCE(max(slot_at), now()) + interval '1 day', 'test',
                          'parity with the contract'
                     FROM price_books
                   RETURNING book_version""",
                (config,),
            ).fetchone()[0]
            yield conn, version


def test_every_field_of_a_price_row_has_boundaries_here() -> None:
    assert set(BOUNDARIES) == set(contract.PriceRow.model_fields) - {"gpu_type_id"}


def test_the_database_and_the_contract_decide_every_boundary_alike(book) -> None:
    conn, version = book
    assert _database_takes(conn, version, GPU, ROW) and _contract_takes(GPU, ROW)
    disagree = []
    for field, values in BOUNDARIES.items():
        for value in values:
            gpu = {**GPU, field: value} if field in GPU else GPU
            row = {**ROW, field: value} if field in ROW else ROW
            database, code = _database_takes(conn, version, gpu, row), _contract_takes(gpu, row)
            if database != code:
                disagree.append(f"{field}={value!r}: database {database}, contract {code}")
    assert not disagree, "\n".join(disagree)


def test_the_floor_and_ceiling_rule_is_decided_alike(book) -> None:
    """``ck_price_rows_floor``: the rate is at least the lower of its floor and ceiling."""
    conn, version = book
    for floor, ceiling, rate in [
        (2_000_000, None, 1_000_000),
        (2_000_000, 1_000_000, 1_000_000),
        (2_000_000, 1_010_000, 1_000_000),
        (500_000, 3_000_000, 1_000_000),
        (1_000_000, None, 1_000_000),
    ]:
        row = {**ROW, "floor_micros": floor, "ceiling_micros": ceiling, "list_rate_micros": rate}
        assert _database_takes(conn, version, GPU, row) == _contract_takes(GPU, row), row


@pytest.mark.parametrize(
    ("table", "column"),
    [
        ("gpu_types", "gpu_type_id"),
        ("price_books", "book_version"),
        ("pricing_configs", "config_version"),
    ],
)
def test_every_version_and_id_the_contract_reads_is_generated_from_one_upward(
    table, column
) -> None:
    with psycopg.connect(os.environ["XCELSIOR_POSTGRES_DSN"]) as conn:
        identity, minimum, step = conn.execute(
            """SELECT a.attidentity, s.seqmin, s.seqincrement
                 FROM pg_attribute a
                 JOIN pg_sequence s ON s.seqrelid = pg_get_serial_sequence(%s, %s)::regclass
                WHERE a.attrelid = %s::regclass AND a.attname = %s""",
            (table, column, table, column),
        ).fetchone()
    assert identity == "a", f"{table}.{column} is not GENERATED ALWAYS AS IDENTITY"
    assert minimum >= 1 and step >= 1
