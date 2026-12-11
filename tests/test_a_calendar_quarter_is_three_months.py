"""A calendar quarter is January-March, April-June, and so on."""

from datetime import datetime, timezone

import pytest

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"no pg pool: {_e}")
    _pool = None


def _quarter(month: int) -> int:
    instant = datetime(2026, month, 15, tzinfo=timezone.utc).timestamp()
    with _pool.connection() as conn:
        row = conn.execute(
            "SELECT (EXTRACT(MONTH FROM to_timestamp(%s))::int - 1) / 3 + 1 AS q",
            (instant,),
        ).fetchone()
    return int(row[0])


def test_march_april_and_december_are_quarters_1_2_and_4():
    assert _quarter(3) == 1
    assert _quarter(4) == 2
    assert _quarter(12) == 4
