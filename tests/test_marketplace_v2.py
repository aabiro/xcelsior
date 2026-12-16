"""Tests for the GPU marketplace engine.

DB-dependent tests require PostgreSQL and are marked with @pytest.mark.pg.
"""

import os
import time

import pytest

os.environ.setdefault("XCELSIOR_API_TOKEN", "")
os.environ.setdefault("XCELSIOR_ENV", "test")

from marketplace import MarketplaceEngine

# Check if PostgreSQL is available with required schema
try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _conn:
        _conn.execute("SELECT 1 FROM gpu_offers LIMIT 0")
    _PG_AVAILABLE = True
except Exception:
    _PG_AVAILABLE = False

pg = pytest.mark.skipif(not _PG_AVAILABLE, reason="PostgreSQL not available")


def _engine() -> MarketplaceEngine:
    """Create an engine instance (methods that don't use DB work without PG)."""
    return MarketplaceEngine()


class TestMarketplaceStats:
    """Verify marketplace stats endpoint returns expected structure."""

    @pg
    def test_stats_structure(self):
        from marketplace import get_marketplace_engine

        me = get_marketplace_engine()
        stats = me.get_marketplace_stats()
        assert "total_offers" in stats
        assert "total_gpus" in stats
        assert isinstance(stats["total_offers"], int)
