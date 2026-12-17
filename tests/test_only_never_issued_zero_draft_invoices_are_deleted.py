"""The $0 draft cleanup deletes only never-issued zero drafts, and only after a matching dry run.

``api/scripts/delete_zero_draft_invoices.py`` is a one-off the maintainer runs
against production. It deletes a row only when it is a ``draft`` whose
subtotal, tax and total are all zero; any draft with an amount, and every
issued, paid or void invoice, stays. A delete needs the dry run's count and
refuses if the count has changed. These tests give it a temporary ``invoices``
table in the session's own schema, which the search path reads before the real
one, so no other test's invoices are counted or touched.
"""

from __future__ import annotations

import contextlib
import importlib.util
import uuid
from pathlib import Path

import pytest
from psycopg.rows import dict_row

from db import _get_pg_pool

SCRIPT = (
    Path(__file__).resolve().parent.parent / "api" / "scripts" / "delete_zero_draft_invoices.py"
)


def _script():
    spec = importlib.util.spec_from_file_location("delete_zero_draft_invoices", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def _connection():
    """A pooled connection with a private ``invoices`` table, put back as it was found."""
    with _get_pg_pool().connection() as conn:
        autocommit, row_factory = conn.autocommit, conn.row_factory
        conn.autocommit = False
        conn.row_factory = dict_row
        conn.execute("CREATE TEMP TABLE invoices (LIKE public.invoices INCLUDING DEFAULTS)")
        conn.commit()
        try:
            yield conn
        finally:
            conn.rollback()
            conn.execute("DROP TABLE IF EXISTS pg_temp.invoices")
            conn.commit()
            conn.autocommit, conn.row_factory = autocommit, row_factory


@pytest.fixture
def invoices():
    with _connection() as conn:
        yield conn


def _add(conn, *, status: str, total_micros: int, customer: str = "cust-a", created_at=1.0) -> str:
    invoice_id = f"INV-{uuid.uuid4().hex[:12]}"
    conn.execute(
        """INSERT INTO invoices (invoice_id, customer_id, status, subtotal_micros,
                                 tax_amount_micros, total_micros, created_at)
           VALUES (%s, %s, %s, %s, 0, %s, %s)""",
        (invoice_id, customer, status, total_micros, total_micros, created_at),
    )
    conn.commit()
    return invoice_id


def _kept(conn) -> set[str]:
    ids = {r["invoice_id"] for r in conn.execute("SELECT invoice_id FROM invoices").fetchall()}
    conn.commit()
    return ids


def _others(conn) -> set[str]:
    """One of every invoice the cleanup must keep."""
    return {
        _add(conn, status="draft", total_micros=1_500_000),
        _add(conn, status="issued", total_micros=0),
        _add(conn, status="void", total_micros=0),
        _add(conn, status="paid", total_micros=2_000_000),
    }


def test_the_dry_run_counts_only_zero_drafts_and_changes_nothing(invoices):
    script = _script()
    _add(invoices, status="draft", total_micros=0, customer="cust-a", created_at=1_743_292_800)
    _add(invoices, status="draft", total_micros=0, customer="cust-a")
    _add(invoices, status="draft", total_micros=0, customer="cust-b", created_at=1_757_808_000)
    kept = _others(invoices)
    before = _kept(invoices)

    found = script.survey(invoices)

    assert found["zero_drafts"] == 3
    assert found["customers"] == 2
    assert found["other_drafts_kept"] == 1
    assert found["newest"] == "2025-09-14T00:00:00+00:00"
    assert _kept(invoices) == before and kept <= before


def test_a_delete_refuses_when_the_count_changed_since_the_dry_run(invoices):
    script = _script()
    for _ in range(3):
        _add(invoices, status="draft", total_micros=0)
    before = _kept(invoices)

    result = script.delete_zero_drafts(invoices, expect=2)

    assert result["deleted"] == 0
    assert "expected 2 zero drafts, found 3" in result["refused"]
    assert _kept(invoices) == before


def test_a_delete_clears_every_zero_draft_in_batches_and_keeps_every_other_invoice(invoices):
    script = _script()
    for _ in range(5):
        _add(invoices, status="draft", total_micros=0)
    kept = _others(invoices)

    result = script.delete_zero_drafts(invoices, expect=5, batch=2)

    assert result == {"deleted": 5, "left": 0}
    assert _kept(invoices) == kept


def test_a_draft_with_any_amount_on_it_is_never_a_zero_draft(invoices):
    script = _script()
    # A zero total can still carry a subtotal and an offsetting adjustment.
    invoices.execute("""INSERT INTO invoices (invoice_id, customer_id, status, subtotal_micros,
                                 tax_amount_micros, total_micros)
           VALUES ('INV-subtotal', 'cust-a', 'draft', 1000, 0, 0),
                  ('INV-tax', 'cust-a', 'draft', 0, 50, 0),
                  ('INV-null', 'cust-a', 'draft', NULL, NULL, NULL)""")
    invoices.commit()

    found = script.survey(invoices)
    assert (found["zero_drafts"], found["other_drafts_kept"]) == (0, 3)
    assert script.delete_zero_drafts(invoices, expect=0) == {"deleted": 0, "left": 0}
    assert _kept(invoices) == {"INV-subtotal", "INV-tax", "INV-null"}


def test_a_delete_without_the_dry_runs_count_is_refused_before_it_connects():
    script = _script()
    with pytest.raises(SystemExit) as refused:
        script.main(["--execute"])
    assert refused.value.code == 2
