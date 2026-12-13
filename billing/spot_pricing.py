"""Unified spot pricing — single source of truth for live spot rates.

Platform catalog (gpu_pricing), supply/demand dynamics, and provider floors
are combined here. History is persisted to spot_price_history (PostgreSQL).
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, cast

from money import round_to_micro

log = logging.getLogger("xcelsior.spot_pricing")

SPOT_UPDATE_INTERVAL = int(os.environ.get("XCELSIOR_SPOT_UPDATE_INTERVAL", "600"))

# In-memory cache for environments without PG or between DB reads.
_latest_quotes: dict[str, "SpotQuote"] = {}
_history_cache: list[dict[str, Any]] = []


@dataclass
class SpotQuote:
    gpu_model: str
    rate_cad: float
    on_demand_cad: float
    savings_pct: float
    supply: int
    demand: int
    spot_cents: int
    provider_floor_cents: int
    as_of: float

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "gpu_model": self.gpu_model,
            "spot_cents": self.spot_cents,
            "rate_cad": round_to_micro(self.rate_cad),
            "on_demand_cad": round_to_micro(self.on_demand_cad),
            "savings_pct": self.savings_pct,
            "supply": self.supply,
            "demand": self.demand,
            "provider_floor_cents": self.provider_floor_cents,
            "recorded_at": self.as_of,
        }


# Suggested provider spot floors (¢/hr) by GPU class — guidance at offer creation.
_SPOT_MIN_SUGGESTIONS_CENTS: dict[str, int] = {
    "RTX 3060": 8,
    "RTX 3090": 12,
    "RTX 4080": 15,
    "RTX 4090": 15,
    "RTX 4090 HF": 18,
    "A100 40GB": 50,
    "A100 80GB": 60,
    "H100 80GB": 150,
    "H200": 150,
    "L40S": 50,
    "T4": 10,
}


def _table_spot_min_cents(gpu_model: str) -> int:
    model = (gpu_model or "").strip()
    if model in _SPOT_MIN_SUGGESTIONS_CENTS:
        return _SPOT_MIN_SUGGESTIONS_CENTS[model]
    upper = model.upper()
    if "H100" in upper or "H200" in upper:
        return 150
    if "A100" in upper or "L40" in upper:
        return 50
    if "4090" in upper or "3090" in upper or "4080" in upper:
        return 15
    return 10


def suggested_spot_min_cents(gpu_model: str) -> int:
    """Return suggested spot_min_cents for a GPU model (provider floor guidance).

    Never above the platform's own base spot rate for the GPU when the catalog
    has one. The table and its 10-cent fallback predate the catalog: on
    production (2026-12-08) an RTX 2060, which the table does not list, was
    told 10 cents against an on-demand rate of 8, a floor that makes spot
    dearer than on-demand so no renter would pick it.
    """
    suggestion = _table_spot_min_cents(gpu_model)
    try:
        base = get_platform_spot_base(_canonical_gpu_model(gpu_model))
    except Exception:  # no catalog here: the table is the only guidance
        base = None
    if isinstance(base, (int, float)) and math.isfinite(base) and base > 0:
        suggestion = min(suggestion, max(1, int(round(base * 100, 6))))
    return suggestion


def effective_spot_rate_cad(gpu_model: str, spot_min_cents: int) -> dict[str, Any]:
    """Preview spot rate for a provider floor vs live unified quote."""
    quote = compute_live_spot_quote(gpu_model)
    floor_cad = max(0, int(spot_min_cents or 0)) / 100.0
    effective = max(floor_cad, quote.rate_cad)
    on_demand = quote.on_demand_cad
    # Spot is never billed above on-demand (compute_live_spot_quote caps it),
    # so a floor at or above it means this host's spot is simply on-demand.
    # The saving shown is the one at this host's floor, not the market's.
    savings = quote.savings_pct
    if on_demand > 0:
        effective = min(effective, on_demand)
        savings = round(max(0.0, (1.0 - effective / on_demand) * 100.0), 1)
    return {
        "gpu_model": gpu_model,
        "suggested_min_cents": suggested_spot_min_cents(gpu_model),
        "spot_min_cents": int(spot_min_cents or 0),
        "live_spot_cad": round_to_micro(quote.rate_cad),
        "on_demand_cad": round_to_micro(on_demand),
        "effective_spot_cad": round_to_micro(effective),
        "savings_pct": savings,
        "floor_at_or_above_on_demand": bool(on_demand > 0 and floor_cad >= on_demand),
    }


def demand_factor(demand: int, supply: int) -> float:
    """Capped surge multiplier component (max +50%)."""
    if supply <= 0:
        return 0.5
    return min(0.5, demand / (supply * 2))


def apply_surge(base_cad: float, demand: int, supply: int) -> float:
    """Apply supply/demand surge to a CAD/hr base rate."""
    if base_cad <= 0:
        return 0.0
    multiplier = 1.0 + demand_factor(demand, supply)
    return round_to_micro(base_cad * multiplier)


def _pg_available() -> bool:
    try:
        from db import _get_pg_pool

        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.execute("SELECT 1 FROM spot_price_history LIMIT 0")
        return True
    except Exception:
        return False


def _canonical_gpu_model(raw: str | None) -> str:
    """The catalogue's name for a GPU, whatever the worker or offer called it.

    Workers report what the driver says, `NVIDIA GeForce RTX 2060`, while the
    catalogue says `RTX 2060`. Spot pricing keyed every map on the raw string,
    so one GPU became two markets: supply, demand and history split between
    them, and the raw name missed its `gpu_pricing` row, fell back to the
    host's own cost, and quoted four times the catalogue spot rate. A job
    locked on such a host was billed at that rate. Everything here keys on
    this instead.
    """
    from host_metadata import normalize_gpu_model

    return normalize_gpu_model(raw or "")


def get_platform_rate(
    gpu_model: str,
    pricing_mode: str = "spot",
    tier: str = "standard",
) -> float | None:
    """Look up canonical platform rate from gpu_pricing."""
    gpu_model = _canonical_gpu_model(gpu_model)
    if not gpu_model:
        return None
    try:
        from db import pg_connection

        with pg_connection() as conn:
            row = conn.execute(
                """SELECT base_rate_micros::double precision / 1000000.0 AS base_rate_cad
                     FROM gpu_pricing
                   WHERE gpu_model = %s AND tier = %s AND pricing_mode = %s
                     AND active = TRUE
                   ORDER BY vram_gb ASC
                   LIMIT 1""",
                (gpu_model, tier, pricing_mode),
            ).fetchone()
        if row:
            return float(row[0])
    except Exception as exc:
        log.debug("gpu_pricing lookup failed for %s/%s: %s", gpu_model, pricing_mode, exc)
    return None


def get_platform_spot_base(
    gpu_model: str,
    tier: str = "standard",
    **_kwargs: Any,
) -> float | None:
    return get_platform_rate(gpu_model, pricing_mode="spot", tier=tier)


def get_platform_on_demand_base(gpu_model: str, tier: str = "standard") -> float | None:
    return get_platform_rate(gpu_model, pricing_mode="on_demand", tier=tier)


def _host_supply_by_gpu() -> dict[str, int]:
    """GPUs on live, admitted hosts, each host counted once.

    This is the whole of supply. A host's marketplace offer describes the same
    GPUs, so adding offers on top counted every listed host twice, and offers
    from hosts that were gone or never admitted counted as supply nobody could
    rent.
    """
    from scheduler import load_hosts

    supply: dict[str, int] = defaultdict(int)
    for host in load_hosts(active_only=True):
        if host.get("admitted") is not True:
            continue
        gpu = _canonical_gpu_model(host.get("gpu_model")) or "unknown"
        supply[gpu] += max(1, int(host.get("num_gpus") or 1))
    return dict(supply)


def _host_min_cost_by_gpu() -> dict[str, float]:
    from scheduler import load_hosts

    mins: dict[str, float] = {}
    for host in load_hosts(active_only=True):
        gpu = _canonical_gpu_model(host.get("gpu_model")) or "unknown"
        cost = float(host.get("cost_per_hour") or 0.20)
        if gpu not in mins or cost < mins[gpu]:
            mins[gpu] = cost
    return mins


def _provider_floor_cents_by_gpu() -> dict[str, int]:
    if not _pg_available():
        return {}
    try:
        from db import pg_connection

        with pg_connection() as conn:
            from marketplace import LIVE_OFFER_HOST_SQL

            rows = conn.execute(
                cast(
                    Any,
                    f"""SELECT gpu_model, MAX(spot_min_cents) AS floor_cents
                   FROM gpu_offers
                   WHERE available = TRUE AND spot_enabled = TRUE AND {LIVE_OFFER_HOST_SQL}
                   GROUP BY gpu_model""",
                ),
            ).fetchall()
        floors: dict[str, int] = {}
        for raw, cents in rows:
            gpu = _canonical_gpu_model(raw)
            if gpu:
                # MAX per name in SQL, so MAX again across names that merged.
                floors[gpu] = max(floors.get(gpu, 0), int(cents or 0))
        return floors
    except Exception as exc:
        log.debug("provider floor query failed: %s", exc)
        return {}


def _job_demand_by_gpu() -> dict[str, int]:
    from scheduler import load_hosts, load_jobs

    hosts = load_hosts(active_only=False)
    host_map = {h["host_id"]: h for h in hosts}
    supply_gpus = set(_host_supply_by_gpu())

    demand: dict[str, int] = defaultdict(int)
    for job in load_jobs():
        if job.get("status") not in ("running", "queued"):
            continue
        gm = _canonical_gpu_model(job.get("gpu_model"))
        if gm:
            demand[gm] += 1
            continue
        host_id = job.get("host_id")
        if host_id and host_id in host_map:
            gpu = _canonical_gpu_model(host_map[host_id].get("gpu_model")) or "unknown"
            demand[gpu] += 1
        elif supply_gpus:
            for gpu in supply_gpus:
                demand[gpu] += 1
    return dict(demand)


def get_supply_demand(gpu_model: str) -> tuple[int, int]:
    """Supply (live, admitted hosts) and demand for a GPU model."""
    return supply_demand_snapshot()(gpu_model)


def supply_demand_snapshot() -> Callable[[str], tuple[int, int]]:
    """One read of fleet supply and job demand, answered per GPU model.

    Each read loads every host and job. Quoting the whole catalogue
    with a fresh read per model made `/spot-prices` scale as models × jobs:
    with no cached quotes, 55 models took minutes and the request timed out.
    """
    host_supply = _host_supply_by_gpu()
    demand = _job_demand_by_gpu()

    def lookup(gpu_model: str) -> tuple[int, int]:
        gpu_model = _canonical_gpu_model(gpu_model)
        return (host_supply.get(gpu_model, 0), demand.get(gpu_model, 0))

    return lookup


def _is_priceable_gpu_model(gpu_model: str | None) -> bool:
    """A model a spot quote can be shown for: named, and not the placeholder."""
    return bool(gpu_model and gpu_model.strip()) and gpu_model != "unknown"


def _catalog_gpu_models() -> set[str]:
    models: set[str] = set()
    try:
        from db import pg_connection

        with pg_connection() as conn:
            rows = conn.execute(
                """SELECT DISTINCT gpu_model FROM gpu_pricing
                   WHERE active = TRUE AND pricing_mode = 'spot'""",
            ).fetchall()
        models.update(_canonical_gpu_model(r[0]) for r in rows if r[0])
    except Exception:
        pass
    models.update(_host_supply_by_gpu())
    models.update(_job_demand_by_gpu())
    return {m for m in models if _is_priceable_gpu_model(m)}


def compute_live_spot_quote(
    gpu_model: str,
    tier: str = "standard",
    *,
    supply: int | None = None,
    demand: int | None = None,
    require_catalog: bool = False,
) -> SpotQuote:
    """Compute a live spot quote for one GPU model."""
    gpu_model = _canonical_gpu_model(gpu_model)
    if supply is None or demand is None:
        supply, demand = get_supply_demand(gpu_model)

    on_demand_cad = get_platform_on_demand_base(gpu_model, tier=tier)
    spot_base = get_platform_spot_base(gpu_model, tier=tier)
    if require_catalog and any(
        value is None or isinstance(value, bool) or not math.isfinite(value) or value <= 0
        for value in (on_demand_cad, spot_base)
    ):
        raise ValueError("Spot admission requires active catalog prices")
    host_mins = _host_min_cost_by_gpu()
    if on_demand_cad is None:
        on_demand_cad = host_mins.get(gpu_model, 0.20)

    if spot_base is None:
        spot_base = round_to_micro(on_demand_cad * 0.4)

    rate_cad = apply_surge(spot_base, demand, supply)
    rate_cad = min(rate_cad, on_demand_cad)

    floors = _provider_floor_cents_by_gpu()
    floor_cents = floors.get(gpu_model, 0)
    floor_cad = floor_cents / 100.0
    if floor_cad > 0:
        rate_cad = max(rate_cad, floor_cad)
        rate_cad = min(rate_cad, on_demand_cad)

    spot_cents = max(1, int(round(rate_cad * 100)))
    rate_cad = spot_cents / 100.0

    savings_pct = 0.0
    if on_demand_cad > 0:
        savings_pct = round(max(0.0, (1.0 - rate_cad / on_demand_cad) * 100.0), 1)

    now = time.time()
    return SpotQuote(
        gpu_model=gpu_model,
        rate_cad=rate_cad,
        on_demand_cad=on_demand_cad,
        savings_pct=savings_pct,
        supply=supply,
        demand=demand,
        spot_cents=spot_cents,
        provider_floor_cents=floor_cents,
        as_of=now,
    )


def record_spot_history(quote: SpotQuote) -> None:
    """Persist one quote row to spot_price_history."""
    global _history_cache
    if not _is_priceable_gpu_model(quote.gpu_model):
        # The reader drops these anyway; a row nobody can show is just noise
        # in the history a chart pages through.
        return
    entry = {
        "gpu_model": quote.gpu_model,
        "price": quote.rate_cad,
        "spot_cents": quote.spot_cents,
        "supply": quote.supply,
        "demand": quote.demand,
        "computed_at": quote.as_of,
    }
    _history_cache.append(entry)
    if len(_history_cache) > 1000:
        _history_cache = _history_cache[-1000:]

    if not _pg_available():
        return
    try:
        from db import pg_connection

        with pg_connection() as conn:
            conn.execute(
                """INSERT INTO spot_price_history
                   (gpu_model, clearing_price_cents, supply_count, demand_count, recorded_at)
                   VALUES (%s, %s, %s, %s, %s)""",
                (
                    quote.gpu_model,
                    quote.spot_cents,
                    quote.supply,
                    quote.demand,
                    quote.as_of,
                ),
            )
    except Exception as exc:
        log.warning("spot_price_history insert failed: %s", exc)


def update_all_spot_prices() -> dict[str, float]:
    """Recalculate all spot prices and record history. Returns {gpu_model: rate_cad}."""
    global _latest_quotes
    out: dict[str, float] = {}
    snapshot = supply_demand_snapshot()
    for gpu_model in sorted(_catalog_gpu_models()):
        supply, demand = snapshot(gpu_model)
        quote = compute_live_spot_quote(gpu_model, supply=supply, demand=demand)
        record_spot_history(quote)
        _latest_quotes[gpu_model] = quote
        out[gpu_model] = quote.rate_cad

    if out:
        log.info("SPOT PRICES: %s", {k: f"${v:.4f}/hr" for k, v in out.items()})
    return out


def get_current_spot_prices() -> dict[str, float]:
    """Latest spot rate per GPU model in CAD/hr."""
    if _pg_available():
        try:
            from db import pg_connection

            with pg_connection() as conn:
                rows = conn.execute(
                    """SELECT DISTINCT ON (gpu_model) gpu_model, clearing_price_cents, recorded_at
                       FROM spot_price_history
                       ORDER BY gpu_model, recorded_at DESC""",
                ).fetchall()
            # History outlives the filters that now guard what is written to
            # it. Production still holds a row with an empty model, and rows
            # under raw driver names (`NVIDIA GeForce RTX 2060`) beside the
            # catalogue's (`RTX 2060`). Both `/spot-prices` keys are built from
            # this read, so the dashboard charted a nameless GPU and the same
            # card twice at different prices. Names are canonicalised and the
            # newest row wins where two collapse into one.
            latest: dict[str, tuple[float, float]] = {}
            for raw, cents, recorded_at in rows:
                gpu = _canonical_gpu_model(raw)
                if not _is_priceable_gpu_model(gpu):
                    continue
                at = float(recorded_at or 0)
                if gpu not in latest or at > latest[gpu][1]:
                    latest[gpu] = (int(cents) / 100.0, at)
            prices = {gpu: price for gpu, (price, _at) in latest.items()}
            if prices:
                return prices
        except Exception as exc:
            log.debug("spot_price_history read failed: %s", exc)

    if _latest_quotes:
        return {k: q.rate_cad for k, q in _latest_quotes.items()}

    # Cold start: compute live without persisting.
    return {gpu: compute_live_spot_quote(gpu).rate_cad for gpu in _catalog_gpu_models()}


def get_current_spot_prices_list() -> list[dict[str, Any]]:
    """API-friendly list of current spot quotes."""
    prices = get_current_spot_prices()
    if _latest_quotes:
        return [_latest_quotes[gpu].to_api_dict() for gpu in sorted(_latest_quotes)]
    snapshot = supply_demand_snapshot()
    quotes = []
    for gpu in sorted(prices):
        supply, demand = snapshot(gpu)
        quotes.append(compute_live_spot_quote(gpu, supply=supply, demand=demand).to_api_dict())
    return quotes


def get_spot_price_history(
    gpu_model: str,
    hours: int = 24,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Historical spot prices for charts."""
    cutoff = time.time() - (hours * 3600)
    if _pg_available():
        try:
            from db import pg_connection

            with pg_connection() as conn:
                rows = conn.execute(
                    """SELECT gpu_model, clearing_price_cents, recorded_at
                       FROM spot_price_history
                       WHERE gpu_model = %s AND recorded_at >= %s
                       ORDER BY recorded_at DESC LIMIT %s""",
                    (gpu_model, cutoff, limit),
                ).fetchall()
            return [
                {
                    "gpu_model": r[0],
                    "spot_cents": int(r[1]),
                    "recorded_at": r[2],
                }
                for r in rows
            ]
        except Exception as exc:
            log.debug("spot history read failed: %s", exc)

    return [
        {
            "gpu_model": e["gpu_model"],
            "spot_cents": e.get("spot_cents", int(round(e["price"] * 100))),
            "recorded_at": e["computed_at"],
        }
        for e in reversed(_history_cache)
        if e.get("gpu_model") == gpu_model and e.get("computed_at", 0) >= cutoff
    ][:limit]


def get_in_memory_history() -> list[dict[str, Any]]:
    """Test/compat helper — recent in-memory history entries."""
    return list(_history_cache)


def compute_spot_price_cents(base_price_cents: int, demand: int, supply: int) -> int:
    """Marketplace-compat cents helper (delegates surge math)."""
    base_cad = base_price_cents / 100.0
    rate_cad = apply_surge(base_cad, demand, supply)
    return max(1, int(round(rate_cad * 100)))
