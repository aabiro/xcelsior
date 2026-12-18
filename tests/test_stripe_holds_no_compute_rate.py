"""Stripe holds no compute rate: the tables the compute catalog import filled are gone.

Decision D3 of the definitive billing rules makes the daily price book the only
rate source; Stripe takes payments and quantity-only meters. Migration 214
drops ``gpu_pricing`` and ``stripe_compute_prices`` (with the trigger function
that kept the Price copies immutable), and its downgrade brings both back
empty. Nothing outside the migrations names them again
(``tests/test_names_the_cutover_deleted_stay_deleted.py``). Real PostgreSQL, on
a throwaway database.
"""

from __future__ import annotations

import psycopg
import pytest

from tests.test_from_empty_bootstrap import empty_db  # noqa: F401
from tests.test_migration_from_production_snapshot import _alembic

_RELATIONS = (
    "SELECT to_regclass('public.gpu_pricing'), to_regclass('public.stripe_compute_prices'), "
    "to_regprocedure('stripe_compute_price_immutable()')"
)
_PRICE = (
    "INSERT INTO stripe_compute_prices "
    "(stripe_price_id, stripe_product_id, lookup_key, unit_amount_micros, livemode, "
    "catalog_version) VALUES ('price_test', 'prod_test', 'xc:test', 490000, FALSE, 'test')"
)


def test_the_compute_catalog_tables_are_dropped_and_a_downgrade_brings_them_back_empty(
    empty_db,  # noqa: F811
):
    _alembic(empty_db, "upgrade", "213")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        assert None not in conn.execute(_RELATIONS).fetchone()
        conn.execute(_PRICE)
        conn.execute(
            "INSERT INTO gpu_pricing (gpu_model, vram_gb, base_rate_micros, stripe_price_id) "
            "VALUES ('Test GPU', 24, 490000, 'price_test')"
        )

    _alembic(empty_db, "upgrade", "214")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        assert conn.execute(_RELATIONS).fetchone() == (None, None, None)

    _alembic(empty_db, "downgrade", "213")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        assert None not in conn.execute(_RELATIONS).fetchone()
        assert conn.execute(
            "SELECT (SELECT count(*) FROM gpu_pricing), (SELECT count(*) FROM stripe_compute_prices)"
        ).fetchone() == (0, 0)
        # In their last shape: a Price copy is immutable and a row points at one.
        conn.execute(_PRICE)
        with pytest.raises(psycopg.errors.RestrictViolation, match="cannot be deleted"):
            conn.execute("DELETE FROM stripe_compute_prices")
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            conn.execute(
                "INSERT INTO gpu_pricing (gpu_model, vram_gb, stripe_price_id) "
                "VALUES ('Test GPU', 24, 'price_missing')"
            )

    _alembic(empty_db, "upgrade", "214")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        assert conn.execute(_RELATIONS).fetchone() == (None, None, None)


def test_a_new_database_is_priced_through_the_book_the_way_the_compose_smoke_does_it(
    empty_db,  # noqa: F811
):
    """Nothing imports rates into a new database any more. The Compose smoke (which
    runs only under the security gates) prices its GPU through the book's admin
    calls; the same script, here, leaves a live book that quotes it."""
    import os
    import subprocess
    import sys

    from tests.fixtures.compose_smoke import _PUBLISH_RTX_4090

    _alembic(empty_db, "upgrade", "head")
    env = {**os.environ, "XCELSIOR_POSTGRES_DSN": empty_db, "XCELSIOR_PG_DSN": empty_db}
    quote = "import rate_quote; print(rate_quote.gpu_rate('RTX 4090')['unit_amount_micros'])"
    for script in (_PUBLISH_RTX_4090, quote):
        result = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().splitlines()[-1] == "490000"


def test_the_mcp_real_stack_prices_its_launches_through_the_test_book(
    empty_db,  # noqa: F811
):
    """``mcp.yml``'s real stack bootstraps an empty database, then publishes the
    suite's book (``mcp_e2e_fixture.py publish-test-book``) before its journey
    launches an instance. The same command, here, leaves a live book that quotes
    the rate card's rate."""
    import json
    import os
    import subprocess
    import sys

    from tests._rate_card import standard_rate
    from tests.test_from_empty_bootstrap import PROJECT_ROOT

    _alembic(empty_db, "upgrade", "head")
    env = {
        **os.environ,
        "XCELSIOR_ENV": "test",
        "XCELSIOR_POSTGRES_DSN": empty_db,
        "XCELSIOR_PG_DSN": empty_db,
    }
    published = subprocess.run(
        [sys.executable, "api/scripts/mcp_e2e_fixture.py", "publish-test-book"],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert published.returncode == 0, published.stderr[-2000:]
    version = json.loads(published.stdout.strip().splitlines()[-1])["book_version"]
    quote = (
        "import rate_quote; r = rate_quote.gpu_rate('RTX 4090'); "
        "print(r['unit_amount_micros'], r['price_book_version'])"
    )
    quoted = subprocess.run(
        [sys.executable, "-c", quote], env=env, capture_output=True, text=True, timeout=120
    )
    assert quoted.returncode == 0, quoted.stderr[-2000:]
    assert quoted.stdout.strip().splitlines()[-1] == f"{standard_rate('RTX 4090')[0]} {version}"
