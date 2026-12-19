"""The rate a launch is quoted, funded and billed at: its GPU type's rate in the live book.

The definitive billing rules, "Rate locks and quotes" and "Data model and billing
rules" 2 to 4. Xcelsior publishes one rate per GPU type and tier each day in
the price book (``billing/price_book.py``), the same on every host; launches
read the book through its live pointer and are priced at the Standard tier (the
owner's decision of December 18). A launch is quoted that rate times its GPU
count; renting a whole machine is the same rate times every GPU on it.

There is no quote timer. A launch sends back the rate the customer saw as
``max_rate_micros``: at or under today's rate it launches at today's rate, and
above it it is refused with the new rate (:class:`RateAboveMax`) so the
customer can confirm. Placement writes the rental's rates once, at the lower of
the quoted rate and that moment's rate (``attempt_billing.snapshot_rates``),
and billing reads only those. Stripe takes payments; it plays no part in a rate.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Callable

from money import CURRENCY, micros_to_cad

POLICY_VERSION = "rate-quote-v2"
#: The one book tier a launch is priced from, per GPU type.
RATE_TIER = "standard"
#: The one way to rent a launch may name (Start now): the book prices no other.
RATE_MODE = "on_demand"


class RateUnavailable(ValueError):
    pass


class RateAboveMax(RateUnavailable):
    """Today's rate is above the most the customer agreed to pay.

    No launch; the caller shows ``rate_micros`` (today's rate per GPU-hour) and
    asks the customer to confirm it.
    """

    def __init__(self, rate_micros: int, max_rate_micros: int) -> None:
        self.rate_micros = int(rate_micros)
        self.max_rate_micros = int(max_rate_micros)
        super().__init__(
            f"Today's rate is ${micros_to_cad(self.rate_micros):.2f}/hr per GPU, above the "
            f"${micros_to_cad(self.max_rate_micros):.2f}/hr you confirmed. Confirm the new "
            "rate to launch."
        )

    def as_error(self) -> dict[str, Any]:
        """The API error a launch is refused with: its code, message and today's rate."""
        return {
            "error": {
                "code": "rate_above_max",
                "message": str(self),
                "rate_micros": self.rate_micros,
                "max_rate_micros": self.max_rate_micros,
            }
        }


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
    """The hourly rate a job was quoted, from its own frozen quote: (per GPU, whole job).

    The launch quote (``service_tier_quote``) is its GPU type's rate times its
    GPU count; the serverless quote (``serverless_billing_quote``) is the rate
    its endpoint admitted per GPU, times the worker's GPU count. Nothing on the
    host plays a part. Raises :class:`UnquotedJob` for a job with neither, and
    ``ValueError`` for a malformed quote.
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


#: Today's Standard rows: the live book's rate for every active GPU type. Every
#: reader of a launch rate goes through this one query.
_LIVE_RATES = """
SELECT t.gpu_type_id, t.gpu_model, t.vram_gb, t.form_factor, t.high_frequency,
       r.tier, r.list_rate_micros, l.book_version
  FROM live_price_book l
  JOIN price_rows r ON r.book_version = l.book_version
  JOIN gpu_types t ON t.gpu_type_id = r.gpu_type_id
 WHERE t.active AND r.tier = %s
"""
#: The variant a launch gets when it names no exact one: the smallest VRAM,
#: then standard frequency, then form factor.
_VARIANT_ORDER = " ORDER BY t.vram_gb, t.high_frequency, t.form_factor, t.gpu_type_id"


def _rate(row: Any) -> dict[str, Any]:
    keys = (
        "gpu_type_id",
        "gpu_model",
        "vram_gb",
        "form_factor",
        "high_frequency",
        "tier",
        "unit_amount_micros",
        "price_book_version",
    )
    values = dict(zip(keys, row.values() if isinstance(row, dict) else row))
    micros = int(values["unit_amount_micros"])
    return {
        "ok": True,
        "currency": CURRENCY,
        "mode": RATE_MODE,
        **values,
        "unit_amount_micros": micros,
        "rate_per_gpu_cad": micros_to_cad(micros),
    }


def live_rates(conn=None) -> list[dict[str, Any]]:
    """Every GPU type's launch rate in the live book, cheapest first.

    Empty when no book is live. Read inside ``conn`` when given, so a placement
    sees the same book as the rest of its transaction.
    """
    sql = _LIVE_RATES + " ORDER BY r.list_rate_micros," + _VARIANT_ORDER[len(" ORDER BY ") :]
    if conn is not None:
        return [_rate(row) for row in conn.execute(sql, (RATE_TIER,)).fetchall()]
    from db import pg_connection

    with pg_connection() as own:
        return [_rate(row) for row in own.execute(sql, (RATE_TIER,)).fetchall()]


def gpu_rate(
    gpu_model: str,
    mode: str = RATE_MODE,
    *,
    vram_gb: int | None = None,
    min_vram_gb: float | None = None,
    form_factor: str | None = None,
    gpu_type_id: int | None = None,
    conn=None,
) -> dict[str, Any]:
    """Today's rate of one GPU type: its Standard row in the live book.

    ``gpu_type_id`` names the exact type (a launch submitted after the quote it
    was shown is placed on that type). Without it or an exact ``vram_gb``, the
    smallest variant holding ``min_vram_gb`` is chosen: reservation binds
    devices of the priced variant's VRAM, so a smaller variant could never
    place the request. Raises
    :class:`RateUnavailable` for any way to rent but Start now, and for a GPU
    type the live book does not price.
    """
    from host_metadata import normalize_gpu_model

    if mode != RATE_MODE:
        raise RateUnavailable(f"Only on-demand launches are priced; {mode!r} is not offered")
    params = (
        RATE_TIER,
        normalize_gpu_model(gpu_model),
        vram_gb,
        vram_gb,
        min_vram_gb,
        min_vram_gb,
        form_factor,
        form_factor,
        gpu_type_id,
        gpu_type_id,
    )
    sql = _LIVE_RATES + """ AND t.gpu_model = %s
              AND (%s::integer IS NULL OR t.vram_gb = %s)
              AND (%s::numeric IS NULL OR t.vram_gb >= %s)
              AND (%s::text IS NULL OR t.form_factor = %s)
              AND (%s::bigint IS NULL OR t.gpu_type_id = %s)""" + _VARIANT_ORDER + " LIMIT 1"
    if conn is not None:
        row = conn.execute(sql, params).fetchone()
    else:
        from db import pg_connection

        with pg_connection() as own:
            row = own.execute(sql, params).fetchone()
    if row is None:
        raise RateUnavailable("Today's price book has no rate for this GPU")
    return _rate(row)


def listed_rate_micros(
    gpu_model: str, vram_gb: float | None = None, mode: str = RATE_MODE
) -> int | None:
    """What a renter pays per GPU-hour today, or None when unpriced.

    The one price every listing shows: marketplace search, available GPUs and
    the dashboard marketplace. A launch is quoted this same book row through
    :func:`quote_rate`.
    """
    try:
        return int(gpu_rate(gpu_model, mode, min_vram_gb=vram_gb or None)["unit_amount_micros"])
    except RateUnavailable:
        return None


def listed_rate_lookup() -> Callable[..., int | None]:
    """:func:`listed_rate_micros`, read once per GPU variant for one response.

    A listing page asks for the same few models many times; an unreadable book
    reads as unpriced (None) rather than failing the whole listing.
    """
    cache: dict[tuple[str, float | None, str], int | None] = {}

    def lookup(gpu_model: str, vram_gb: float | None = None, mode: str = RATE_MODE):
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
    """What a renter is billed per GPU-hour on ``host`` today, or None when unpriced.

    The host's GPU model and VRAM pick the book row, the same way a listing of
    that host is priced. Nothing the host sends plays a part.
    """
    model = str(host.get("gpu_model") or "").strip()
    if not model:
        return None
    try:
        vram = float(host.get("total_vram_gb") or host.get("vram_gb") or 0)
    except (TypeError, ValueError):
        vram = 0.0
    return (lookup or listed_rate_lookup())(model, round(vram) or None)


def todays_payout_micros(
    gpu_model: str, vram_gb: float | None = None, *, take_rate_bp: int, conn=None
) -> int | None:
    """What a host of this GPU is paid per GPU-hour today at ``take_rate_bp``, or None when unpriced.

    The definitive billing rules, "Hosts: floors and the take ladder": the rate
    of the book row a listing of that GPU is priced at, less the host's own take
    (``take_rate.take_for`` for its owner) and rounded down, plus the row's
    payout top-up. It is what placement writes as the rental's host rate and
    top-up (``attempt_billing.snapshot_rates``).
    """
    from control_plane.attempt_billing import host_rate_micros

    try:
        rate = gpu_rate(gpu_model, min_vram_gb=vram_gb or None, conn=conn)
    except RateUnavailable:
        return None
    sql = """SELECT r.payout_topup_micros FROM live_price_book l
               JOIN price_rows r ON r.book_version = l.book_version
              WHERE r.gpu_type_id = %s AND r.tier = %s"""
    params = (rate["gpu_type_id"], rate["tier"])
    if conn is not None:
        row = conn.execute(sql, params).fetchone()
    else:
        from db import pg_connection

        with pg_connection() as own:
            row = own.execute(sql, params).fetchone()
    topup = (
        0 if row is None else int(row["payout_topup_micros"] if isinstance(row, dict) else row[0])
    )
    return host_rate_micros(int(rate["unit_amount_micros"]), int(take_rate_bp)) + topup


def payout_lookup(conn=None) -> Callable[[str, float | None, int], int | None]:
    """:func:`todays_payout_micros`, read once per GPU variant and take for one response."""
    cache: dict[tuple[str, float | None, int], int | None] = {}

    def lookup(gpu_model: str, vram_gb: float | None, take_rate_bp: int) -> int | None:
        key = (gpu_model, vram_gb, int(take_rate_bp))
        if key not in cache:
            cache[key] = todays_payout_micros(
                gpu_model, vram_gb, take_rate_bp=int(take_rate_bp), conn=conn
            )
        return cache[key]

    return lookup


def owners_payout(
    payout: Callable[[str, float | None, int], int | None], take_rate_bp: int
) -> Callable[[str, float | None], int | None]:
    """``payout`` for one host: today's payout of a GPU at that host's own take."""

    def lookup(gpu_model: str, vram_gb: float | None = None) -> int | None:
        return payout(gpu_model, vram_gb, take_rate_bp)

    return lookup


def payout_floor_met(
    host: dict[str, Any],
    floor_micros: int | None,
    lookup: Callable[[str, float | None], int | None],
) -> bool:
    """Whether ``host`` is offered today: it has no floor, or today's payout meets it.

    ``lookup`` is today's payout at this host's own take (:func:`owners_payout`).
    A host whose GPU the live book does not price has no payout, so a floor
    keeps it off; nothing can be launched on it anyway.
    """
    if floor_micros is None:
        return True
    model = str(host.get("gpu_model") or "").strip()
    try:
        vram = float(host.get("total_vram_gb") or host.get("vram_gb") or 0)
    except (TypeError, ValueError):
        vram = 0.0
    payout = lookup(model, round(vram) or None) if model else None
    return payout is not None and payout >= int(floor_micros)


def hosts_under_their_floor(conn=None) -> frozenset[str]:
    """The hosts not offered today because their payout floor is above today's payout.

    Every listing a renter reads leaves these out, and placement does not match
    them. The floors themselves stay private: only the host ids leave here.
    """
    from take_rate import take_lookup

    sql = """SELECT host_id, payload->>'gpu_model',
                    COALESCE(payload->>'total_vram_gb', payload->>'vram_gb'), payout_floor_micros,
                    owner_user_id
               FROM hosts WHERE payout_floor_micros IS NOT NULL"""

    def read(c) -> frozenset[str]:
        rows = [tuple(row.values()) if isinstance(row, dict) else row for row in c.execute(sql)]
        takes = take_lookup(c, owners=[row[4] for row in rows])
        payout = payout_lookup(c)
        hidden = set()
        for host_id, model, vram, floor, owner in rows:
            host = {"gpu_model": model, "total_vram_gb": vram}
            mine = owners_payout(payout, takes(owner).take_rate_bp)
            if not payout_floor_met(host, int(floor), mine):
                hidden.add(str(host_id))
        return frozenset(hidden)

    if conn is not None:
        return read(conn)
    from db import pg_connection

    with pg_connection() as own:
        return read(own)


def price_hosts_at_listed_rate(
    hosts: list[dict[str, Any]], lookup: Callable[..., int | None] | None = None
) -> list[dict[str, Any]]:
    """Copies of ``hosts`` whose ``cost_per_hour`` is the rate a renter is billed.

    Placement ranks and filters on ``cost_per_hour``: today's rate of the
    host's GPU type, the same on every host of that type. A host whose type
    has no rate carries no price at all, so a renter's price cap refuses it and
    nothing can be launched on it.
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


def _positive_int(value: Any, what: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{what} must be a positive whole number of micros")
    return value


def quote_rate(
    gpu_model: str,
    mode: str = RATE_MODE,
    *,
    num_gpus: int = 1,
    max_rate_micros: int | None = None,
    vram_gb: int | None = None,
    min_vram_gb: float | None = None,
    form_factor: str | None = None,
    gpu_type_id: int | None = None,
    whole_machine: bool = False,
) -> dict[str, Any]:
    """The quote a launch is funded from: today's rate of its GPU type times its GPU count.

    ``max_rate_micros`` is the rate per GPU-hour the customer was shown (or,
    from the API, the most they will pay): today's rate above it raises
    :class:`RateAboveMax` with the new rate, and at or under it the launch is
    quoted today's rate. ``whole_machine`` asks for every GPU on one machine;
    the rate is the same per GPU, so the quote only records the request.
    """
    if type(num_gpus) is not int or num_gpus < 1:
        raise ValueError("A quote requires a positive GPU count")
    if type(whole_machine) is not bool:
        raise ValueError("whole_machine must be true or false")
    if max_rate_micros is not None:
        _positive_int(max_rate_micros, "max_rate_micros")
    if gpu_type_id is not None and (type(gpu_type_id) is not int or gpu_type_id <= 0):
        raise ValueError("gpu_type_id must be a positive whole number")
    rate = gpu_rate(
        gpu_model,
        mode,
        vram_gb=vram_gb,
        min_vram_gb=min_vram_gb,
        form_factor=form_factor,
        gpu_type_id=gpu_type_id,
    )
    unit = int(rate["unit_amount_micros"])
    if max_rate_micros is not None and unit > max_rate_micros:
        raise RateAboveMax(unit, max_rate_micros)
    total = unit * num_gpus
    return {
        "policy_version": POLICY_VERSION,
        "currency": CURRENCY,
        "gpu_model": rate["gpu_model"],
        "mode": mode,
        "num_gpus": num_gpus,
        "vram_gb": rate["vram_gb"],
        "form_factor": rate["form_factor"],
        "high_frequency": rate["high_frequency"],
        "gpu_type_id": rate["gpu_type_id"],
        "tier": rate["tier"],
        "price_book_version": rate["price_book_version"],
        "unit_amount_micros": unit,
        "max_rate_micros": unit if max_rate_micros is None else max_rate_micros,
        "rate_per_gpu_cad": rate["rate_per_gpu_cad"],
        "whole_machine": whole_machine,
        "total_rate_micros": total,
        "total_per_hour_cad": micros_to_cad(total),
    }


def validate_quote(snapshot: dict[str, Any]) -> int:
    """Validate a server-written quote and return its exact hourly ledger rate."""
    policy = snapshot.get("policy_version")
    if policy == "rate-quote-v1":
        if snapshot.get("currency") != CURRENCY:
            raise ValueError("Invalid historical rate quote currency")
        if not str(snapshot.get("stripe_price_id", "")).startswith("price_"):
            raise ValueError("A historical rate quote requires its Stripe Price identity")
        count = snapshot.get("num_gpus")
        unit = snapshot.get("unit_amount_micros")
        total = snapshot.get("total_rate_micros")
        if any(type(value) is not int for value in (count, unit, total)):
            raise ValueError("Historical rate quote money and GPU counts must be integers")
        if count < 1 or unit <= 0 or total != unit * count:
            raise ValueError(
                "Historical rate quote total does not match its rate times its GPU count"
            )
        if type(snapshot.get("whole_machine")) is not bool:
            raise ValueError("A historical rate quote must say whether it rents the whole machine")
        return total
    if snapshot.get("policy_version") != POLICY_VERSION or snapshot.get("currency") != CURRENCY:
        raise ValueError("Invalid rate quote policy or currency")
    if snapshot.get("tier") != RATE_TIER:
        raise ValueError("A launch quote is priced at the Standard tier")
    count = snapshot.get("num_gpus")
    unit = snapshot.get("unit_amount_micros")
    total = snapshot.get("total_rate_micros")
    ceiling = snapshot.get("max_rate_micros")
    identity = (snapshot.get("gpu_type_id"), snapshot.get("price_book_version"))
    if any(type(value) is not int for value in (count, unit, total, ceiling, *identity)):
        raise ValueError("Rate quote money, GPU counts and book identity must be integers")
    if count < 1 or unit <= 0 or total != unit * count:
        raise ValueError("Rate quote total does not match its rate times its GPU count")
    if ceiling < unit:
        raise ValueError("A rate quote is never above the most the customer agreed to pay")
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
    """Check a stored quote against the book row it was read from, even after newer books.

    Books are immutable, so the row is still there; the quote may be lower than
    it (a relaunch keeps the lower original rate) but never higher.
    """
    total = validate_quote(snapshot)
    if snapshot.get("policy_version") == "rate-quote-v1":
        return total
    row = conn.execute(
        "SELECT list_rate_micros FROM price_rows "
        "WHERE book_version = %s AND gpu_type_id = %s AND tier = %s",
        (snapshot["price_book_version"], snapshot["gpu_type_id"], snapshot["tier"]),
    ).fetchone()
    listed = None if row is None else (row["list_rate_micros"] if isinstance(row, dict) else row[0])
    if listed is None or snapshot["unit_amount_micros"] > int(listed):
        raise ValueError("The rate quote is above the book row it was read from")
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
            # A restart is renewed at its accepted restart rate, not the
            # immutable launch quote's (rate_lock.effective_quote).
            from control_plane.rate_lock import effective_quote

            with pg_connection() as conn:
                quote = effective_quote(conn, job["job_id"], job["quote"])
            hold_id = fund_submission(
                job["owner"],
                job["job_id"],
                quote,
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
