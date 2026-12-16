# Xcelsior GPU Marketplace Engine
# Proper GPU offer/allocation system replacing JSON-file marketplace.
#
# Per REPORT_FEATURE_FINAL.md + REPORT_XCELSIOR_TECHNICAL_FINAL.md:
# - Provider-set ask prices with platform floor pricing
# - Spot pricing via supply/demand curve (e^(k * surge))
# - Reserved instance commitments (1/3/6/12 month terms)
# - Anti-double-sell via gpu_allocations table
# - Spot price history recording for transparency

import logging
import math
import os
import time
import uuid
from contextlib import contextmanager
from typing import Any, Optional, cast

log = logging.getLogger("xcelsior.marketplace")

# ── Configuration ─────────────────────────────────────────────────────

SPOT_SENSITIVITY = float(os.environ.get("XCELSIOR_SPOT_K", "0.5"))
SPOT_THRESHOLD = float(os.environ.get("XCELSIOR_SPOT_THRESHOLD", "0.8"))
SPOT_UPDATE_INTERVAL = int(os.environ.get("XCELSIOR_SPOT_INTERVAL_SEC", "600"))  # 10 min

#: An offer counts only while its host is live (status ``active``) and admitted.
#: Applied whenever offers are read, so a stale row (a test host, a host that
#: died or was never admitted) can never surface in search, stats, supply or a
#: price, and nothing has to remember to delete it first.
LIVE_OFFER_HOST_SQL = (
    "host_id IN (SELECT host_id FROM hosts"
    " WHERE status = 'active' AND admission_state = 'admitted')"
)

from control_plane.contracts import require_whole_gpu_count
from money import CURRENCY, micros_to_cad


class MarketplaceEngine:
    """GPU marketplace with offers, allocations and spot pricing."""

    @contextmanager
    def _conn(self):
        from db import _get_pg_pool
        from psycopg.rows import dict_row

        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    # ── GPU Offers (Provider Listings) ────────────────────────────────

    def upsert_offer(
        self,
        provider_id: str,
        host_id: str,
        gpu_model: str,
        vram_gb: float,
        ask_cents_per_hour: int,
        gpu_count_total: int = 1,
        region: str = "",
        province: str = "",
        spot_multiplier: float = 0.6,
        spot_enabled: bool = True,
        spot_min_cents: int = 0,
    ) -> dict:
        """Create or update a GPU offer from a provider."""
        require_whole_gpu_count(gpu_count_total)
        now = time.time()
        from host_metadata import normalize_region

        region = normalize_region(region, province=province)
        province = (province or "").upper()
        with self._conn() as conn:
            existing = conn.execute(
                "SELECT offer_id FROM gpu_offers WHERE host_id = %s AND gpu_model = %s",
                (host_id, gpu_model),
            ).fetchone()

            if existing:
                offer_id = existing["offer_id"]
                conn.execute(
                    """UPDATE gpu_offers SET
                        ask_cents_per_hour = %s, gpu_count_total = %s,
                        gpu_count_available = %s, vram_gb = %s,
                        spot_multiplier = %s, spot_enabled = %s, spot_min_cents = %s,
                        region = %s, province = %s,
                        available = true, updated_at = %s
                       WHERE offer_id = %s""",
                    (
                        ask_cents_per_hour,
                        gpu_count_total,
                        gpu_count_total,
                        vram_gb,
                        spot_multiplier,
                        spot_enabled,
                        spot_min_cents,
                        region,
                        province,
                        now,
                        offer_id,
                    ),
                )
            else:
                offer_id = f"offer-{uuid.uuid4().hex[:12]}"
                conn.execute(
                    """INSERT INTO gpu_offers
                       (offer_id, provider_id, host_id, gpu_model, gpu_count_total,
                        gpu_count_available, vram_gb, ask_cents_per_hour, spot_multiplier,
                        spot_enabled, spot_min_cents,
                        currency, region, province, available, created_at, updated_at)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                               %s, %s, %s, true, %s, %s)""",
                    (
                        offer_id,
                        provider_id,
                        host_id,
                        gpu_model,
                        gpu_count_total,
                        gpu_count_total,
                        vram_gb,
                        ask_cents_per_hour,
                        spot_multiplier,
                        spot_enabled,
                        spot_min_cents,
                        CURRENCY,
                        region,
                        province,
                        now,
                        now,
                    ),
                )

        log.info(
            "GPU offer %s: %s x%d @ %d¢/hr from %s",
            offer_id,
            gpu_model,
            gpu_count_total,
            ask_cents_per_hour,
            provider_id,
        )
        return {
            "offer_id": offer_id,
            "gpu_model": gpu_model,
            "ask_cents_per_hour": ask_cents_per_hour,
        }

    def search_offers(
        self,
        gpu_model: str = "",
        min_vram_gb: float = 0,
        max_price_cents: int = 0,
        region: str = "",
        spot_available: bool = False,
        sort_by: str = "price",  # price, vram
        limit: int = 50,
    ) -> list[dict]:
        """Search available GPU offers with filters."""
        conditions = ["available = true", LIVE_OFFER_HOST_SQL]
        params = []

        if spot_available:
            conditions.append("spot_enabled = true")

        if gpu_model:
            conditions.append("gpu_model ILIKE %s")
            params.append(f"%{gpu_model}%")
        if min_vram_gb > 0:
            conditions.append("vram_gb >= %s")
            params.append(min_vram_gb)
        if max_price_cents > 0:
            conditions.append("ask_cents_per_hour <= %s")
            params.append(max_price_cents)
        if region:
            conditions.append("region = %s")
            params.append(region)

        where = " AND ".join(conditions)

        # reliability_score is a deprecated column nothing maintains; host
        # evidence (host_evidence) is what a renter sorts by reputation on.
        order_map = {
            "price": "ask_cents_per_hour ASC",
            "vram": "vram_gb DESC",
        }
        order = order_map.get(sort_by, "ask_cents_per_hour ASC")

        params.append(limit)

        with self._conn() as conn:
            rows = conn.execute(
                cast(Any, f"SELECT * FROM gpu_offers WHERE {where} ORDER BY {order} LIMIT %s"),
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def get_offer(self, offer_id: str) -> Optional[dict]:
        with self._conn() as conn:
            row = conn.execute(
                cast(
                    Any, f"SELECT * FROM gpu_offers WHERE offer_id = %s AND {LIVE_OFFER_HOST_SQL}"
                ),
                (offer_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_offer_for_host(self, host_id: str, gpu_model: str = "") -> Optional[dict]:
        """Return the active offer for a host (optionally filtered by GPU model)."""
        with self._conn() as conn:
            if gpu_model:
                row = conn.execute(
                    """SELECT * FROM gpu_offers
                       WHERE host_id = %s AND gpu_model = %s AND available = TRUE
                       ORDER BY updated_at DESC LIMIT 1""",
                    (host_id, gpu_model),
                ).fetchone()
            else:
                row = conn.execute(
                    """SELECT * FROM gpu_offers
                       WHERE host_id = %s AND available = TRUE
                       ORDER BY updated_at DESC LIMIT 1""",
                    (host_id,),
                ).fetchone()
            return dict(row) if row else None

    def disable_offer(self, offer_id: str):
        with self._conn() as conn:
            conn.execute(
                "UPDATE gpu_offers SET available = false, updated_at = %s WHERE offer_id = %s",
                (time.time(), offer_id),
            )

    # ── GPU Allocations (Anti-Double-Sell) ────────────────────────────

    def allocate_gpu(
        self,
        offer_id: str,
        job_id: str,
        gpu_count: int = 1,
        allocation_type: str = "on_demand",
    ) -> Optional[dict]:
        """Allocate GPU(s) from an offer for a job. Returns None if unavailable.

        Uses SELECT ... FOR UPDATE to prevent race conditions.
        """
        require_whole_gpu_count(gpu_count)
        now = time.time()
        with self._conn() as conn:
            # Lock the offer row
            offer = conn.execute(
                cast(
                    Any,
                    f"SELECT * FROM gpu_offers WHERE offer_id = %s AND {LIVE_OFFER_HOST_SQL}"
                    " FOR UPDATE",
                ),
                (offer_id,),
            ).fetchone()

            if not offer or not offer["available"]:
                return None
            if offer["gpu_count_available"] < gpu_count:
                return None

            # Check no existing allocation for this job
            existing = conn.execute(
                "SELECT allocation_id FROM gpu_allocations WHERE job_id = %s AND released_at = 0",
                (job_id,),
            ).fetchone()
            if existing:
                return {"allocation_id": existing["allocation_id"], "already_allocated": True}

            allocation_id = f"alloc-{uuid.uuid4().hex[:12]}"
            price_cents = offer["ask_cents_per_hour"]

            # Apply spot pricing: discount by spot_multiplier, floored at the
            # provider's spot_min_cents. Reject spot if the offer disabled it.
            if allocation_type == "spot":
                if not offer.get("spot_enabled", True):
                    return None
                from spot_pricing import compute_live_spot_quote

                quote = compute_live_spot_quote(offer["gpu_model"])
                discounted = int(price_cents * offer.get("spot_multiplier", 0.6))
                price_cents = max(
                    int(offer.get("spot_min_cents", 0) or 0),
                    discounted,
                    quote.spot_cents,
                )

            # `owner_id` comes from the job, in the same statement that writes
            # the row. Two reasons it is a subquery rather than a prior SELECT:
            # the allocation belongs to whoever the job belongs to, so a caller
            # that could pass the owner could pass someone else's; and reading
            # it separately leaves a window where the job's owner could change
            # between the read and the insert.
            #
            # A job that does not exist yields NULL, which is releasable by
            # nobody — the same safe direction migration 101 takes for rows it
            # could not backfill.
            conn.execute(
                """INSERT INTO gpu_allocations
                   (allocation_id, offer_id, job_id, gpu_count,
                    price_cents_per_hour, allocation_type, created_at, owner_id)
                   VALUES (%s, %s, %s, %s, %s, %s, %s,
                           (SELECT owner_id FROM jobs WHERE job_id = %s))""",
                (
                    allocation_id,
                    offer_id,
                    job_id,
                    gpu_count,
                    price_cents,
                    allocation_type,
                    now,
                    job_id,
                ),
            )

            new_available = offer["gpu_count_available"] - gpu_count
            conn.execute(
                """UPDATE gpu_offers
                   SET gpu_count_available = %s, available = %s, updated_at = %s
                   WHERE offer_id = %s""",
                (new_available, new_available > 0, now, offer_id),
            )

        log.info(
            "GPU allocated: %s job=%s offer=%s %dx @ %d¢/hr (%s)",
            allocation_id,
            job_id,
            offer_id,
            gpu_count,
            price_cents,
            allocation_type,
        )
        return {
            "allocation_id": allocation_id,
            "offer_id": offer_id,
            "job_id": job_id,
            "gpu_count": gpu_count,
            "price_cents_per_hour": price_cents,
            "allocation_type": allocation_type,
        }

    def release_allocation_by_id(self, allocation_id: str, *, owner_id: str) -> bool:
        """Release one allocation **the caller owns**. Returns whether it did.

        Separate from `release_allocation` rather than a keyword on it, because
        the two answer different questions. That one is the internal lifecycle
        call — a job finished, free its GPU — and has no user in scope. This one
        is reached from an HTTP route where the caller names the allocation, so
        the owner is part of the lookup and not a check performed after it.

        `owner_id` is required and never defaulted. An allocation whose owner is
        NULL (its job was deleted before the backfill) matches nobody, which is
        the safe direction: the worst outcome is a stale row nobody can release,
        rather than one everybody can.

        The boolean matters. The route returned `ok: true` for a release that
        never happened; a caller cannot distinguish "released" from "there was
        nothing to release" unless this says so.
        """
        if not owner_id:
            return False
        now = time.time()
        with self._conn() as conn:
            alloc = conn.execute(
                "SELECT * FROM gpu_allocations "
                "WHERE allocation_id = %s AND owner_id = %s AND released_at = 0 "
                "FOR UPDATE",
                (allocation_id, owner_id),
            ).fetchone()
            if not alloc:
                return False
            self._release_locked(conn, alloc, now)
            return True

    def release_allocation(self, job_id: str):
        """Release GPU allocation when a job completes or is cancelled."""
        now = time.time()
        with self._conn() as conn:
            alloc = conn.execute(
                "SELECT * FROM gpu_allocations WHERE job_id = %s AND released_at = 0 FOR UPDATE",
                (job_id,),
            ).fetchone()
            if not alloc:
                return
            self._release_locked(conn, alloc, now)
        log.info("GPU released: job=%s allocation=%s", job_id, alloc["allocation_id"])

    @staticmethod
    def _release_locked(conn, alloc, now: float) -> None:
        """Mark one already-locked allocation released and restore the offer.

        Shared by both release paths deliberately. Releasing is two writes that
        must agree — the allocation closes and the GPU goes back on the market —
        and a second copy of that pair is how one of them eventually stops
        happening on one of the paths.
        """
        conn.execute(
            "UPDATE gpu_allocations SET released_at = %s WHERE allocation_id = %s",
            (now, alloc["allocation_id"]),
        )
        # Restore availability
        conn.execute(
            """UPDATE gpu_offers
               SET gpu_count_available = gpu_count_available + %s,
                   available = true, updated_at = %s
               WHERE offer_id = %s""",
            (alloc["gpu_count"], now, alloc["offer_id"]),
        )

    # ── Spot Pricing Engine ───────────────────────────────────────────

    def compute_spot_price(
        self,
        base_price_cents: int,
        demand: int,
        supply: int,
        k: float = SPOT_SENSITIVITY,
        threshold: float = SPOT_THRESHOLD,
    ) -> int:
        """Compute spot price in cents — delegates to unified spot_pricing."""
        del k, threshold
        from spot_pricing import compute_spot_price_cents

        return compute_spot_price_cents(base_price_cents, demand, supply)

    def update_spot_prices(self) -> dict:
        """Recalculate spot prices via unified service. Returns {gpu_model: cents}."""
        from spot_pricing import update_all_spot_prices

        rates = update_all_spot_prices()
        return {gpu: max(1, int(round(rate * 100))) for gpu, rate in rates.items()}

    def get_spot_price_history(
        self,
        gpu_model: str,
        hours: int = 24,
        limit: int = 200,
    ) -> list[dict]:
        from spot_pricing import get_spot_price_history

        return get_spot_price_history(gpu_model, hours=hours, limit=limit)

    def get_current_spot_prices(self) -> dict:
        from spot_pricing import get_current_spot_prices

        rates = get_current_spot_prices()
        return {gpu: max(1, int(round(rate * 100))) for gpu, rate in rates.items()}

    def get_current_spot_prices_list(self) -> list[dict]:
        from spot_pricing import get_current_spot_prices_list

        return get_current_spot_prices_list()

    def get_effective_rate(self, customer_id: str, gpu_model: str) -> tuple[int, str]:
        """Get the best rate for a customer.

        Returns (price_cents_per_hour, pricing_type).
        """
        # Get base price
        with self._conn() as conn:
            offer = conn.execute(
                cast(
                    Any,
                    f"""SELECT MIN(ask_cents_per_hour) as min_price
                   FROM gpu_offers
                   WHERE gpu_model ILIKE %s AND available = true AND {LIVE_OFFER_HOST_SQL}""",
                ),
                (f"%{gpu_model}%",),
            ).fetchone()

        base_cents = int(offer["min_price"]) if offer and offer["min_price"] else 20

        # Check spot price
        spot_prices = self.get_current_spot_prices()
        spot = spot_prices.get(gpu_model)
        if spot and spot < base_cents:
            return (spot, "spot")

        return (base_cents, "on_demand")

    # ── Marketplace Stats ─────────────────────────────────────────────

    def get_marketplace_stats(self) -> dict:
        with self._conn() as conn:
            offers = conn.execute(
                cast(
                    Any,
                    f"""SELECT
                    COUNT(*) as total_offers,
                    COUNT(*) FILTER (WHERE available = true) as available_offers,
                    SUM(gpu_count_total) as total_gpus,
                    SUM(gpu_count_available) as available_gpus,
                    COUNT(DISTINCT gpu_model) as gpu_models,
                    COUNT(DISTINCT provider_id) as providers,
                    MIN(ask_cents_per_hour) as cheapest_cents,
                    AVG(ask_cents_per_hour) as avg_cents
                   FROM gpu_offers WHERE {LIVE_OFFER_HOST_SQL}""",
                ),
            ).fetchone()

            active_allocs = conn.execute(
                """SELECT COUNT(*) as active,
                          SUM(gpu_count) as gpus_allocated
                   FROM gpu_allocations WHERE released_at = 0""",
            ).fetchone()

        return {
            "total_offers": offers["total_offers"] or 0,
            "available_offers": offers["available_offers"] or 0,
            "total_gpus": int(offers["total_gpus"] or 0),
            "available_gpus": int(offers["available_gpus"] or 0),
            "gpu_models": offers["gpu_models"] or 0,
            "providers": offers["providers"] or 0,
            "cheapest_cad_per_hour": round((offers["cheapest_cents"] or 0) / 100, 2),
            "avg_cad_per_hour": round((offers["avg_cents"] or 0) / 100, 2),
            "active_allocations": active_allocs["active"] or 0,
            "gpus_in_use": int(active_allocs["gpus_allocated"] or 0),
            "currency": CURRENCY,
        }


# ── Singleton ─────────────────────────────────────────────────────────

_marketplace_engine: Optional[MarketplaceEngine] = None


def get_marketplace_engine() -> MarketplaceEngine:
    global _marketplace_engine
    if _marketplace_engine is None:
        _marketplace_engine = MarketplaceEngine()
    return _marketplace_engine
