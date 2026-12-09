"""Unified spot_pricing service tests."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("XCELSIOR_API_TOKEN", "")
os.environ.setdefault("XCELSIOR_ENV", "test")

import spot_pricing as sp
import scheduler
from tests._db_helpers import make_host


class TestProviderSpotFloorGuidance:
    def test_suggested_floor_known_gpu(self):
        assert sp.suggested_spot_min_cents("RTX 4090") == 15
        assert sp.suggested_spot_min_cents("H100 80GB") == 150

    def test_suggested_floor_heuristic_fallback(self):
        assert sp.suggested_spot_min_cents("GeForce RTX 4090 Ti") == 15
        assert sp.suggested_spot_min_cents("unknown-gpu") == 10

    def test_effective_spot_rate_respects_provider_floor(self, monkeypatch):
        monkeypatch.setattr(
            sp,
            "compute_live_spot_quote",
            lambda gpu_model, supply=0, demand=0: sp.SpotQuote(
                gpu_model=gpu_model,
                rate_cad=0.12,
                on_demand_cad=0.55,
                savings_pct=78,
                supply=supply,
                demand=demand,
                spot_cents=12,
                provider_floor_cents=0,
                as_of=0.0,
            ),
        )
        preview = sp.effective_spot_rate_cad("RTX 4090", spot_min_cents=20)
        assert preview["spot_min_cents"] == 20
        assert preview["effective_spot_cad"] == 0.20
        assert preview["live_spot_cad"] == 0.12


class TestFloorAgainstTheCatalog:
    """A suggested or chosen floor must not make spot dearer than on-demand."""

    def test_suggestion_never_exceeds_the_platform_spot_base(self, monkeypatch):
        bases = {"RTX 2060": 0.032, "RTX 4090": 0.5}
        monkeypatch.setattr(sp, "get_platform_spot_base", lambda model, **_: bases.get(model))
        # Not in the table: the old 10-cent fallback was above its 8-cent
        # on-demand rate on production.
        assert sp.suggested_spot_min_cents("RTX 2060") == 3
        assert sp.suggested_spot_min_cents("RTX 4090") == 15  # the table is lower
        assert sp.suggested_spot_min_cents("unknown-gpu") == 10  # no catalog

    def test_preview_caps_at_on_demand_and_says_so(self, monkeypatch):
        monkeypatch.setattr(
            sp,
            "compute_live_spot_quote",
            lambda gpu_model, supply=0, demand=0: sp.SpotQuote(
                gpu_model=gpu_model,
                rate_cad=0.03,
                on_demand_cad=0.08,
                savings_pct=62.5,
                supply=supply,
                demand=demand,
                spot_cents=3,
                provider_floor_cents=0,
                as_of=0.0,
            ),
        )
        above = sp.effective_spot_rate_cad("RTX 2060", spot_min_cents=10)
        assert above["effective_spot_cad"] == 0.08
        assert above["savings_pct"] == 0.0
        assert above["floor_at_or_above_on_demand"] is True
        below = sp.effective_spot_rate_cad("RTX 2060", spot_min_cents=4)
        assert below["effective_spot_cad"] == 0.04
        assert below["savings_pct"] == 50.0
        assert below["floor_at_or_above_on_demand"] is False


class TestSpotPricingMath:
    def test_zero_supply_surge_cap(self):
        rate = sp.apply_surge(1.0, demand=5, supply=0)
        assert rate == 1.5

    def test_low_demand_near_base(self):
        rate = sp.apply_surge(1.0, demand=1, supply=10)
        assert 1.0 <= rate <= 1.1

    def test_spot_never_exceeds_on_demand_in_quote(self):
        quote = sp.compute_live_spot_quote(
            "RTX 4090",
            supply=0,
            demand=100,
        )
        assert quote.rate_cad <= quote.on_demand_cad

    def test_provider_floor_respected(self, monkeypatch):
        # Floor below the on-demand cap: the quote must be lifted to the floor.
        on_demand_cents = int(
            round(sp.compute_live_spot_quote("RTX 4090", supply=100, demand=0).on_demand_cad * 100)
        )
        floor = on_demand_cents - 5
        assert floor > 0, "catalog on-demand rate too low to exercise the floor"
        monkeypatch.setattr(sp, "_provider_floor_cents_by_gpu", lambda: {"RTX 4090": floor})
        quote = sp.compute_live_spot_quote("RTX 4090", supply=100, demand=0)
        assert quote.spot_cents >= floor

    def test_provider_floor_never_exceeds_on_demand_cap(self, monkeypatch):
        # Floor above on-demand: customers never pay more than on-demand, so
        # the cap wins (catalog repricing can push on-demand under old floors).
        monkeypatch.setattr(sp, "_provider_floor_cents_by_gpu", lambda: {"RTX 4090": 10_000})
        quote = sp.compute_live_spot_quote("RTX 4090", supply=100, demand=0)
        assert quote.rate_cad <= quote.on_demand_cad
        assert quote.spot_cents == int(round(quote.on_demand_cad * 100))

    def test_marketplace_cents_helper_matches_surge(self):
        assert sp.compute_spot_price_cents(100, demand=10, supply=10) == 150


class TestSpotPricingIntegration:
    def setup_method(self):
        make_host("sp1", "127.0.0.1", "RTX 4090", 24, 24, cost_per_hour=0.55)
        sp._latest_quotes.clear()
        sp._history_cache.clear()

    def test_update_all_populates_cache_and_history(self):
        prices = sp.update_all_spot_prices()
        assert "RTX 4090" in prices
        assert prices["RTX 4090"] > 0
        history = sp.get_in_memory_history()
        assert any(h["gpu_model"] == "RTX 4090" for h in history)

    def test_scheduler_delegates_to_unified_service(self):
        scheduler.update_spot_prices()
        current = scheduler.get_current_spot_prices()
        assert "RTX 4090" in current

    def test_spot_rate_locks_when_the_job_is_submitted(self):
        """The public copy says the spot rate locks when you submit; nothing re-locks it."""
        job = scheduler.submit_job("spot-lock", 8, pricing_mode="spot", gpu_model="RTX 4090")
        assert job.get("status") == "queued"
        assert job.get("spot_rate_cad", 0) > 0
        assert job.get("pricing_mode") == "spot"
        assert not hasattr(sp, "lock_spot_rate_for_job"), "the assignment-time lock was dead code"


class TestSpotPricingProperties:
    def test_spot_rate_lte_on_demand_property(self):
        from hypothesis import given
        from hypothesis import strategies as st

        @given(
            demand=st.integers(min_value=0, max_value=200),
            supply=st.integers(min_value=0, max_value=200),
        )
        def _prop(demand, supply):
            quote = sp.compute_live_spot_quote("RTX 4090", supply=supply, demand=demand)
            assert quote.rate_cad <= quote.on_demand_cad + 1e-9

        _prop()
