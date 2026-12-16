"""The rate a launch is quoted, funded and billed at: one published rate per GPU.

Xcelsior sets one rate per GPU model, the same on every host. A launch is
quoted that rate times its GPU count; renting a whole machine is the same rate
times every GPU on that machine. The rate comes from the imported, versioned
Stripe catalog; runtime code never contacts Stripe while a placement
transaction is open. An accepted quote carries its immutable Stripe Price
identity into the attempt's billing snapshot.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Callable

from money import CURRENCY, CURRENCY_LOWER, micros_to_cad

POLICY_VERSION = "rate-quote-v1"
#: The one catalog row a launch is priced from, per GPU variant and mode.
RATE_TIER = "standard"


class RateUnavailable(ValueError):
    pass


class FundingRequired(ValueError):
    pass


class SchedulingUnavailable(ValueError):
    pass


#: What a launch that names no GPU model is refused with: there is no rate to quote.
GPU_MODEL_REQUIRED = "Select a GPU model so the launch can be priced"


class GpuModelRequired(ValueError):
    """A launch names no GPU model, so no published rate can price it."""

    def __init__(self, message: str = GPU_MODEL_REQUIRED) -> None:
        super().__init__(message)


class UnquotedJob(ValueError):
    """A billable job carries no frozen quote, so nothing may bill or place it.

    Every launch is quoted its GPU's published rate when it is submitted, and a
    serverless worker the rate its endpoint admitted. A job with neither is
    refused where it would be billed or placed, never billed at a guess.
    """


def frozen_rate_micros(job: dict[str, Any]) -> tuple[int, int]:
    """The hourly rate a job is billed, from its own frozen quote: (per GPU, whole job).

    The launch quote (``service_tier_quote``) is its GPU's published rate times
    its GPU count; the serverless quote (``serverless_billing_quote``) is the
    rate its endpoint admitted per GPU, times the worker's GPU count. Nothing
    on the host plays a part. Raises :class:`UnquotedJob` for a job with
    neither, and ``ValueError`` for a malformed quote.
    """
    quote = job.get("service_tier_quote")
    if quote:
        total = validate_quote(quote)
        return int(quote["unit_amount_micros"]), total
    serverless = job.get("serverless_billing_quote")
    if serverless:
        rate = serverless.get("rate_per_gpu_micros") if isinstance(serverless, dict) else None
        count = serverless.get("gpu_count") if isinstance(serverless, dict) else None
        if type(rate) is not int or rate <= 0 or type(count) is not int or count < 1:
            raise ValueError("A serverless quote needs a positive integer rate and GPU count")
        return rate, rate * count
    raise UnquotedJob(f"Job {job.get('job_id') or '(unnamed)'} carries no frozen quote")


def stripe_amount_micros(price: dict[str, Any]) -> int:
    """Stripe decimal cents -> exact ledger micro-CAD; refuse unsupported prices."""
    if price.get("currency") != CURRENCY_LOWER or price.get("billing_scheme") != "per_unit":
        raise ValueError("Compute prices must use CAD per-unit pricing")
    amount = price.get("unit_amount_decimal")
    if amount is None:
        amount = price.get("unit_amount")
    if amount is None or isinstance(amount, bool):
        raise ValueError("Stripe price has no explicit unit amount")
    micros = Decimal(str(amount)) * 10_000
    if not micros.is_finite() or micros <= 0 or micros != micros.to_integral_value():
        raise ValueError("Stripe price must be positive and representable in micro-CAD")
    return int(micros)


def gpu_rate(
    gpu_model: str,
    mode: str = "on_demand",
    *,
    vram_gb: int | None = None,
    price_id: str | None = None,
    min_vram_gb: float | None = None,
) -> dict[str, Any]:
    """The published rate of one GPU variant, with its Stripe Price identity.

    Without an exact ``vram_gb`` or ``price_id``, the smallest variant holding
    ``min_vram_gb`` is chosen: reservation binds devices of the priced
    variant's VRAM, so a smaller variant could never place the request.
    """
    from db import pg_connection
    from psycopg.rows import dict_row
    from host_metadata import normalize_gpu_model

    gpu_model = normalize_gpu_model(gpu_model)

    with pg_connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            row = cur.execute(
                """SELECT p.gpu_model, p.vram_gb, p.form_factor, p.high_frequency,
                          s.stripe_price_id, s.stripe_product_id, s.lookup_key,
                          s.unit_amount_micros, s.catalog_version
                     FROM gpu_pricing p JOIN stripe_compute_prices s
                       ON s.stripe_price_id=p.stripe_price_id
                    WHERE p.gpu_model=%s AND p.pricing_mode=%s AND p.tier=%s
                      AND p.active AND s.active
                      AND (%s::integer IS NULL OR p.vram_gb=%s)
                      AND (%s::numeric IS NULL OR p.vram_gb>=%s)
                      AND (%s::text IS NULL OR p.stripe_price_id=%s)
                    ORDER BY p.vram_gb, p.high_frequency, p.form_factor LIMIT 1""",
                (
                    gpu_model,
                    mode,
                    RATE_TIER,
                    vram_gb,
                    vram_gb,
                    min_vram_gb,
                    min_vram_gb,
                    price_id,
                    price_id,
                ),
            ).fetchone()
    if row is None:
        raise RateUnavailable("Stripe compute pricing is unavailable for this GPU")
    micros = int(row["unit_amount_micros"])
    return {
        "ok": True,
        "currency": CURRENCY,
        "gpu_model": row["gpu_model"],
        "mode": mode,
        "vram_gb": row["vram_gb"],
        "form_factor": row["form_factor"],
        "high_frequency": row["high_frequency"],
        "stripe_price_id": row["stripe_price_id"],
        "stripe_product_id": row["stripe_product_id"],
        "lookup_key": row["lookup_key"],
        "unit_amount_micros": micros,
        "catalog_version": row["catalog_version"],
        "rate_per_gpu_cad": micros_to_cad(micros),
    }


def listed_rate_micros(
    gpu_model: str, vram_gb: float | None = None, mode: str = "on_demand"
) -> int | None:
    """What a renter pays per GPU-hour, or None when unpriced.

    The one price every listing shows: marketplace search, available GPUs and
    the dashboard marketplace. A launch is billed from this same catalog row
    through :func:`quote_rate`, and a serverless worker's GPU time at it too.
    """
    try:
        return int(gpu_rate(gpu_model, mode, min_vram_gb=vram_gb or None)["unit_amount_micros"])
    except RateUnavailable:
        return None


def listed_rate_lookup() -> Callable[..., int | None]:
    """:func:`listed_rate_micros`, read once per GPU variant for one response.

    A listing page asks for the same few models many times; an unreachable
    catalog reads as unpriced (None) rather than failing the whole listing.
    """
    cache: dict[tuple[str, float | None, str], int | None] = {}

    def lookup(gpu_model: str, vram_gb: float | None = None, mode: str = "on_demand"):
        key = (gpu_model, vram_gb, mode)
        if key not in cache:
            try:
                cache[key] = listed_rate_micros(gpu_model, vram_gb, mode)
            except Exception:
                cache[key] = None
        return cache[key]

    return lookup


def host_listed_rate_micros(
    host: dict[str, Any], lookup: Callable[..., int | None] | None = None
) -> int | None:
    """What a renter is billed per GPU-hour on ``host``, or None when unpriced.

    The host's GPU model and VRAM pick the catalog row, the same way a listing
    of that host is priced. Nothing the host sends plays a part.
    """
    model = str(host.get("gpu_model") or "").strip()
    if not model:
        return None
    try:
        vram = float(host.get("total_vram_gb") or host.get("vram_gb") or 0)
    except (TypeError, ValueError):
        vram = 0.0
    return (lookup or listed_rate_lookup())(model, round(vram) or None)


def price_hosts_at_listed_rate(
    hosts: list[dict[str, Any]], lookup: Callable[..., int | None] | None = None
) -> list[dict[str, Any]]:
    """Copies of ``hosts`` whose ``cost_per_hour`` is the rate a renter is billed.

    Placement ranks and filters on ``cost_per_hour``: the published rate of the
    host's GPU model, the same on every host of that model. A host whose model
    has no published rate carries no price at all, so a renter's price cap
    refuses it and nothing can be launched on it.
    """
    from host_metadata import HOST_PRICE_KEYS

    lookup = lookup or listed_rate_lookup()
    priced = []
    for host in hosts:
        micros = host_listed_rate_micros(host, lookup)
        copy = {k: v for k, v in host.items() if k not in HOST_PRICE_KEYS}
        if micros is not None:
            copy["cost_per_hour"] = micros_to_cad(micros)
        priced.append(copy)
    return priced


def quote_rate(
    gpu_model: str,
    mode: str = "on_demand",
    *,
    num_gpus: int = 1,
    price_id: str | None = None,
    vram_gb: int | None = None,
    min_vram_gb: float | None = None,
    whole_machine: bool = False,
) -> dict[str, Any]:
    """The quote a launch is funded and billed from: the GPU's rate times its GPU count.

    ``price_id`` is the Stripe Price of the rate the customer was shown; a
    launch whose rate has since moved is refused rather than charged a rate
    nobody saw. ``whole_machine`` asks for every GPU on one machine; the rate
    is the same per GPU, so the quote only records the request.
    """
    if type(num_gpus) is not int or num_gpus < 1:
        raise ValueError("A quote requires a positive GPU count")
    if type(whole_machine) is not bool:
        raise ValueError("whole_machine must be true or false")
    try:
        rate = gpu_rate(
            gpu_model, mode, vram_gb=vram_gb, price_id=price_id, min_vram_gb=min_vram_gb
        )
    except RateUnavailable as exc:
        if price_id:
            raise RateUnavailable(
                "The rate you were shown has changed or its GPU variant is unavailable; refresh the launch price"
            ) from exc
        raise
    total = int(rate["unit_amount_micros"]) * num_gpus
    return {
        "policy_version": POLICY_VERSION,
        "currency": CURRENCY,
        "gpu_model": rate["gpu_model"],
        "mode": mode,
        "num_gpus": num_gpus,
        "vram_gb": rate["vram_gb"],
        "form_factor": rate["form_factor"],
        "high_frequency": rate["high_frequency"],
        "stripe_price_id": rate["stripe_price_id"],
        "stripe_product_id": rate["stripe_product_id"],
        "lookup_key": rate["lookup_key"],
        "unit_amount_micros": int(rate["unit_amount_micros"]),
        "catalog_version": rate["catalog_version"],
        "rate_per_gpu_cad": rate["rate_per_gpu_cad"],
        "whole_machine": whole_machine,
        "total_rate_micros": total,
        "total_per_hour_cad": micros_to_cad(total),
    }


def validate_quote(snapshot: dict[str, Any]) -> int:
    """Validate a server-written quote and return its exact hourly ledger rate."""
    if snapshot.get("policy_version") != POLICY_VERSION or snapshot.get("currency") != CURRENCY:
        raise ValueError("Invalid rate quote policy or currency")
    if not str(snapshot.get("stripe_price_id", "")).startswith("price_"):
        raise ValueError("A rate quote requires its Stripe Price identity")
    count = snapshot.get("num_gpus")
    unit = snapshot.get("unit_amount_micros")
    total = snapshot.get("total_rate_micros")
    if any(type(value) is not int for value in (count, unit, total)):
        raise ValueError("Rate quote money and GPU counts must be integers")
    if count < 1 or unit <= 0 or total != unit * count:
        raise ValueError("Rate quote total does not match its rate times its GPU count")
    if type(snapshot.get("whole_machine")) is not bool:
        raise ValueError("A rate quote must say whether it rents the whole machine")
    return total


def usage_charge_micros(hourly_rate_micros: int, duration_seconds: float) -> int:
    seconds = Decimal(str(duration_seconds))
    if (
        not seconds.is_finite()
        or seconds < 0
        or type(hourly_rate_micros) is not int
        or hourly_rate_micros < 0
    ):
        raise ValueError("Usage requires a finite nonnegative duration and an integer ledger rate")
    return int(
        (Decimal(hourly_rate_micros) * seconds / 3600).quantize(Decimal(1), rounding=ROUND_HALF_UP)
    )


def validate_persisted_quote(conn, snapshot: dict[str, Any]) -> int:
    """Check locked server pricing against its immutable source row, even if retired."""
    from psycopg.rows import dict_row

    total = validate_quote(snapshot)
    with conn.cursor(row_factory=dict_row) as cur:
        price = cur.execute(
            "SELECT unit_amount_micros,lookup_key FROM stripe_compute_prices WHERE stripe_price_id=%s",
            (snapshot["stripe_price_id"],),
        ).fetchone()
    if (
        not price
        or price["unit_amount_micros"] != snapshot["unit_amount_micros"]
        or price["lookup_key"].rsplit(":", 2)[1] != RATE_TIER
    ):
        raise ValueError("The rate quote differs from its immutable Stripe Price")
    return total


def fund_submission(
    owner: str,
    job_id: str,
    quote: dict[str, Any],
    *,
    hold_id: str | None = None,
    budget_micros: int | None = None,
) -> str:
    """Every customer submission is funded before it becomes claimable.

    Without a spending limit that is one hour of the quote. With one
    (``budget_micros``, what is left of the limit) it is the budget itself,
    even when that is less than an hour: the instance stops before it can
    spend more, so holding the hour would reserve money the person never
    approved spending. The scheduler reads the same floor
    (:func:`control_plane.launch.spend_cap.funding_floor_sql`).
    """
    from billing import get_billing_engine
    from control_plane.launch import spend_cap
    from db import pg_connection
    from psycopg.rows import dict_row
    import time

    hourly = validate_quote(quote)
    capped = budget_micros is not None
    if capped and int(budget_micros or 0) <= 0:
        raise FundingRequired("The instance has reached its spending limit")
    required = 1 if capped else hourly
    hold_amount = int(budget_micros or 0) if capped else hourly
    with pg_connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            prior = cur.execute(
                """SELECT hold_id,amount_micros,job_id FROM wallet_holds
                    WHERE customer_id=%s AND status='held' AND expires_at>%s
                      AND ((%s::uuid IS NOT NULL AND hold_id=%s::uuid)
                        OR (%s::uuid IS NULL AND job_id=%s)) LIMIT 1""",
                (owner, time.time(), hold_id, hold_id, hold_id, job_id),
            ).fetchone()
    billing = get_billing_engine()
    if prior:
        if prior["job_id"] not in (None, "", job_id) or int(prior["amount_micros"]) < required:
            raise FundingRequired("The wallet hold does not cover this launch's quoted rate")
        hold_id = str(prior["hold_id"])
    elif hold_id:
        raise FundingRequired("The launch's funding hold is expired or unavailable")
    else:
        result = billing.create_wallet_hold(
            owner,
            micros_to_cad(hold_amount),
            job_id=job_id,
            idempotency_key=f"launch-funding:{job_id}",
            expires_in_sec=(spend_cap.hold_seconds(hold_amount, hourly) if capped else 3600),
        )
        if not result.get("held"):
            raise FundingRequired("Insufficient available wallet funds for this launch")
        hold_id = str(result["hold_id"])
    billing.link_wallet_hold_to_job(hold_id, job_id)
    # Re-check after idempotent create/link: a concurrent release or an expired
    # replay must not turn into an unfunded queue admission.
    with pg_connection() as conn:
        valid = conn.execute(
            """SELECT 1 FROM wallet_holds WHERE hold_id=%s::uuid AND customer_id=%s
                 AND job_id=%s AND status='held' AND expires_at>%s AND amount_micros>=%s""",
            (hold_id, owner, job_id, time.time(), required),
        ).fetchone()
    if not valid:
        raise FundingRequired("The launch's funding hold is expired or unavailable")
    return hold_id


def _budget_left_for(job_id: str, spec: dict[str, Any] | None) -> int | None:
    """What a queued job with a spending limit may still spend; None without one.

    A job requeued after a stop has already spent part of its limit, and its
    approved extensions raised it, so its renewed hold is what is left rather
    than the limit it launched with.
    """
    from billing import get_billing_engine
    from control_plane.launch import spend_cap
    from db import pg_connection

    launch_cap = spend_cap.launch_cap_of(spec)
    if not launch_cap:
        return None
    with pg_connection() as conn:
        added = spend_cap.extensions_by_job(conn, [job_id]).get(job_id, 0)
        spent = get_billing_engine().charged_gpu_micros(conn, job_id)
    return spend_cap.budget_left(launch_cap, added, spent)


def refresh_pending_funding(*, scope_gpu_models=None, limit=25) -> None:
    """Renew expired queue holds without changing the accepted price or FIFO time."""
    from db import pg_connection
    from psycopg.rows import dict_row

    from control_plane.launch import spend_cap

    floor = spend_cap.funding_floor_sql("j")
    with pg_connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        jobs = cur.execute(
            f"""SELECT j.job_id,COALESCE(j.owner_id,j.spec->>'owner') AS owner,
                      j.spec->'service_tier_quote' AS quote, j.spec AS spec
                 FROM jobs j WHERE j.phase='pending' AND j.desired_state='running'
                  AND jsonb_typeof(j.spec->'service_tier_quote')='object'
                  AND (next_schedule_at IS NULL OR next_schedule_at<=clock_timestamp())
                  AND (%s OR lower(COALESCE(j.spec->>'gpu_model',''))=ANY(%s)
                       OR lower(COALESCE(j.spec->>'scheduler',''))='v2')
                  AND NOT EXISTS (SELECT 1 FROM wallet_holds h WHERE h.job_id=j.job_id
                       AND h.customer_id=COALESCE(j.owner_id,j.spec->>'owner')
                       AND h.status='held' AND h.expires_at>EXTRACT(EPOCH FROM clock_timestamp())
                       AND h.amount_micros>={floor})
                 ORDER BY j.queued_at,j.job_id LIMIT %s""",
            (scope_gpu_models is None, [m.lower() for m in (scope_gpu_models or [])], limit),
        ).fetchall()
    for job in jobs:
        try:
            hold_id = fund_submission(
                job["owner"],
                job["job_id"],
                job["quote"],
                budget_micros=_budget_left_for(job["job_id"], job["spec"]),
            )
            with pg_connection() as conn:
                conn.execute(
                    "UPDATE jobs SET wallet_hold_id=%s::uuid WHERE job_id=%s AND phase='pending'",
                    (hold_id, job["job_id"]),
                )
        except (FundingRequired, ValueError):
            with pg_connection() as conn:
                conn.execute(
                    """UPDATE jobs SET reason_code='funding_required',
                              next_schedule_at=clock_timestamp()+interval '30 seconds'
                         WHERE job_id=%s AND phase='pending'""",
                    (job["job_id"],),
                )
