# Xcelsior — Serverless GPU-seconds metering (control-plane authoritative)
# Billing model matches Novita: worker_running_seconds × unit_price_per_worker_per_second.

from __future__ import annotations

import logging
import math
import os
import re
import time
import uuid
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

from money import cad_to_micros, micros_to_cad, round_to_micro
from serverless.billing_authority import slice_debit_room_micros

if TYPE_CHECKING:
    from serverless.repo import ServerlessRepo

log = logging.getLogger("xcelsior.serverless.metering")

# Fallback flat token prices (used only when model size can't be inferred).
INPUT_TOKEN_PRICE_CAD_PER_M = float(os.environ.get("XCELSIOR_INPUT_TOKEN_PRICE", "0.50"))
OUTPUT_TOKEN_PRICE_CAD_PER_M = float(os.environ.get("XCELSIOR_OUTPUT_TOKEN_PRICE", "1.50"))
# Prefix-cache hits bill at this fraction of the input rate (Novita-style cached discount).
CACHED_TOKEN_DISCOUNT = float(os.environ.get("XCELSIOR_CACHED_TOKEN_DISCOUNT", "0.50"))
MIN_BILLING_INTERVAL_SEC = int(os.environ.get("XCELSIOR_SERVERLESS_MIN_BILLING_INTERVAL_SEC", "60"))

# Blended serverless meter: when enabled, a worker's billing slice is charged the
# higher of (GPU-seconds cost, token cost) so low-utilization workers are protected
# and high-throughput workers are priced by tokens. Default OFF — flip on only after
# the dual-write validation period (see token-accrual wiring).
BLENDED_BILLING_ENABLED = os.environ.get("XCELSIOR_SERVERLESS_BLENDED_BILLING", "0").lower() in (
    "1",
    "true",
    "yes",
)


def blended_billing_enabled() -> bool:
    """Runtime read so tests can flip blended billing via env without module reload."""
    return os.environ.get("XCELSIOR_SERVERLESS_BLENDED_BILLING", "0").lower() in (
        "1",
        "true",
        "yes",
    )


def blended_billing_for_endpoint(endpoint: dict) -> bool:
    """Whether a worker slice charges max(gpu_seconds_cost, token_cost).

    Preset chat/embed/rerank endpoints use blended billing by default (token SKU
    production path). Custom serverless and non-token presets bill GPU-seconds only.
    ``XCELSIOR_SERVERLESS_BLENDED_BILLING=1`` forces blended for all serverless;
    ``=0`` disables globally; unset → auto for token products only.
    """
    if endpoint.get("single_run"):
        return False
    mode = os.environ.get("XCELSIOR_SERVERLESS_BLENDED_BILLING", "auto").lower()
    if mode in ("0", "false", "no", "gpu_only"):
        return False
    if mode in ("1", "true", "yes", "all"):
        return True
    from serverless.openai_proxy import endpoint_accrues_tokens

    return endpoint_accrues_tokens(endpoint)


def min_billing_interval_sec() -> int:
    return int(
        os.environ.get(
            "XCELSIOR_SERVERLESS_MIN_BILLING_INTERVAL_SEC", str(MIN_BILLING_INTERVAL_SEC)
        )
    )


# Size-tiered token pricing (CAD per million tokens), by model parameter count.
# (max_params_b_inclusive, input_price, output_price)
_TOKEN_PRICE_BANDS: list[tuple[float, float, float]] = [
    (9.0, 0.15, 0.45),  # ≤ 9B
    (34.0, 0.35, 1.05),  # 10–34B
    (80.0, 0.70, 2.10),  # 35–80B
    (float("inf"), 1.10, 3.30),  # 80B+ / MoE
]
# Model families that should price at the top band even without an explicit size.
_LARGE_MODEL_MARKERS = ("deepseek", "mixtral", "8x7b", "8x22b", "wizardlm-2-8x")
_PARAM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[bB]\b")


def infer_model_params_b(model_ref: str | None) -> float | None:
    """Best-effort parameter count (billions) parsed from a model id/name.

    Recognizes e.g. ``Llama-3.1-70B``, ``mistral-7b``, ``gemma-2-9b-it``; MoE /
    very large families (DeepSeek, Mixtral) map to the top band. Returns None when
    the size can't be determined, so callers fall back to flat pricing.
    """
    if not model_ref:
        return None
    from serverless.openai_proxy import model_task

    if model_task(model_ref) in ("embed", "rerank"):
        return 1.0  # auxiliary models get lowest pricing band (<= 9B)
    s = model_ref.lower()
    if any(marker in s for marker in _LARGE_MODEL_MARKERS):
        return float("inf")
    m = _PARAM_RE.search(s)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def token_prices_for_model(model_ref: str | None) -> tuple[float, float]:
    """(input, output) CAD per million tokens for the model's size band.

    Unknown size → the flat env fallback prices (back-compat).
    """
    params_b = infer_model_params_b(model_ref)
    if params_b is None:
        return INPUT_TOKEN_PRICE_CAD_PER_M, OUTPUT_TOKEN_PRICE_CAD_PER_M
    for max_b, in_price, out_price in _TOKEN_PRICE_BANDS:
        if params_b <= max_b:
            return in_price, out_price
    return INPUT_TOKEN_PRICE_CAD_PER_M, OUTPUT_TOKEN_PRICE_CAD_PER_M


def blended_period_amount(gpu_amount_cad: float, token_cost_cad: float) -> float:
    """Blended meter for a billing slice: the higher of GPU-seconds or token cost."""
    return round(max(float(gpu_amount_cad or 0.0), float(token_cost_cad or 0.0)), 6)


def compute_gpu_seconds(allocated_at: float | None, released_at: float | None) -> int:
    """Billable GPU-seconds from control-plane allocation span (§8)."""
    if allocated_at is None:
        return 0
    end = released_at if released_at is not None else time.time()
    return max(0, int(math.ceil(end - allocated_at)))


def worker_rate_cad_per_second(rate_per_hour_cad: float, gpu_count: int = 1) -> float:
    """Novita-style unit price: CAD per second for one worker (incl. gpu_count)."""
    if rate_per_hour_cad <= 0:
        return 0.0
    return round((rate_per_hour_cad / 3600.0) * max(1, gpu_count), 8)


def pricing_for_endpoint(ep: dict) -> dict[str, Any]:
    """Quote for UI/API — Novita-aligned ¢/s/worker plus per-million token rates."""
    rate_hr = micros_to_cad(gpu_rate_micros(str(ep.get("gpu_tier") or "")))
    gpu_count = int(ep.get("gpu_count") or 1)
    rate_sec = worker_rate_cad_per_second(rate_hr, gpu_count)
    quote: dict[str, Any] = {
        "billing_model": "worker_running_seconds",
        "rate_per_hour_cad": rate_hr,
        "rate_per_second_cad_per_worker": rate_sec,
        "rate_cents_per_second_per_worker": round(rate_sec * 100.0, 4),
        "gpu_count": gpu_count,
        "formula": "cost = running_seconds × rate_cents_per_second_per_worker",
    }
    # Token SKU: parallel per-token meter on preset chat/embed/rerank only.
    if str(ep.get("mode") or "") == "preset" and ep.get("model_ref"):
        from serverless.openai_proxy import model_task
        from serverless.slo import enrich_pricing_with_ga

        task = model_task(str(ep.get("model_ref") or ""))
        if task in ("chat", "embed", "rerank"):
            quote["token_billing"] = True
            quote.update(token_pricing_quote(str(ep.get("model_ref") or "")))
            quote["token_formula"] = (
                "token_cost = (computed_in × in_rate + cached_in × cached_in_rate + out × out_rate) / 1M; "
                "charge = max(gpu_seconds_cost, token_cost) on preset LLM endpoints"
            )
            quote["blended_billing_default"] = True
            quote = enrich_pricing_with_ga(ep, quote)
    return quote


def estimate_cost_cad(gpu_seconds: int, rate_per_hour_cad: float, gpu_count: int = 1) -> float:
    if gpu_seconds <= 0 or rate_per_hour_cad <= 0:
        return 0.0
    return round((gpu_seconds / 3600.0) * rate_per_hour_cad * max(1, gpu_count), 6)


def estimate_worker_cost_for_duration_sec(
    duration_sec: float,
    rate_per_hour_cad: float,
    gpu_count: int = 1,
) -> float:
    """Estimate cost for N seconds of one worker running (Novita calculator)."""
    return estimate_cost_cad(max(0, int(math.ceil(duration_sec))), rate_per_hour_cad, gpu_count)


def cached_input_price(in_price: float) -> float:
    """Discounted per-million input rate for prefix-cache hits."""
    return round(in_price * CACHED_TOKEN_DISCOUNT, 6)


def tokens_to_micros(token_count: int, price_cad_per_million: float) -> int:
    """Exact micro-CAD for a token count at a per-million rate.

    One million tokens costs ``price`` CAD. A single token is that price
    divided by one million, rounded half up to the nearest micro-CAD.
    """
    count = max(0, int(token_count or 0))
    per_million = cad_to_micros(price_cad_per_million)
    return (count * per_million + 500_000) // 1_000_000


def token_cost_metadata(
    input_tokens: int,
    output_tokens: int,
    model_ref: str | None = None,
    *,
    cached_tokens: int = 0,
) -> dict:
    """Size-tiered token costs for a request with cached-vs-computed input split.

    ``cached_tokens`` are billed at ``cached_input_price``; the remainder of
    ``input_tokens`` is billed at the full input rate. Feeds the blended meter
    in parallel with GPU-second ticks."""
    in_price, out_price = token_prices_for_model(model_ref)
    cached = max(0, min(int(cached_tokens or 0), int(input_tokens or 0)))
    computed_in = max(0, int(input_tokens or 0) - cached)
    cached_price = cached_input_price(in_price)
    in_micros = tokens_to_micros(computed_in, in_price) + tokens_to_micros(cached, cached_price)
    out_micros = tokens_to_micros(int(output_tokens or 0), out_price)
    total_micros = in_micros + out_micros
    in_cost = micros_to_cad(in_micros)
    out_cost = micros_to_cad(out_micros)
    return {
        "input_tokens": int(input_tokens or 0),
        "output_tokens": int(output_tokens or 0),
        "cached_tokens": cached,
        "computed_input_tokens": computed_in,
        "input_price_cad_per_m": in_price,
        "output_price_cad_per_m": out_price,
        "cached_input_price_cad_per_m": cached_price,
        "input_cost_cad": in_cost,
        "output_cost_cad": out_cost,
        "total_token_cost_cad": micros_to_cad(total_micros),
        "input_cost_micros": in_micros,
        "output_cost_micros": out_micros,
        "total_token_cost_micros": total_micros,
    }


def token_pricing_quote(model_ref: str | None) -> dict[str, float]:
    """Per-million token rates for API/UI quotes (preset LLM endpoints)."""
    in_price, out_price = token_prices_for_model(model_ref)
    return {
        "input_price_cad_per_m": in_price,
        "output_price_cad_per_m": out_price,
        "cached_input_price_cad_per_m": cached_input_price(in_price),
    }


def gpu_rate_micros(gpu_tier: str) -> int:
    """What one ``gpu_tier`` GPU bills per hour, in micros: its published rate, or 0.

    Xcelsior publishes one rate per GPU model, the same on any host, and a
    serverless worker's GPU time is billed at it: the catalog row an instance
    launch of the same GPU is quoted (``rate_quote.listed_rate_micros``).
    Nothing a host enters changes it. 0 means the model has no published rate,
    and no worker can be admitted to bill it.
    """
    if not gpu_tier:
        return 0
    from rate_quote import listed_rate_micros

    micros = listed_rate_micros(gpu_tier)
    if micros is None:
        log.warning("GPU %s has no published rate", gpu_tier)
        return 0
    return micros


def _billing_job_id(worker: dict) -> str:
    return str(worker.get("scheduler_job_id") or worker.get("worker_id") or "")


# A managed single run runs no customer code: its request is built from input that was
# validated before approval. So when it fails, the failure is ours, unless the model
# refused that input. Such a run is not charged; slices already debited are refunded.
MODEL_REJECTED_INPUT = "the model rejected the request"
INPUT_REJECTION_STATUSES = frozenset({400, 422})
RUN_OUTCOME_PENDING = "pending"
RUN_FAILED_ON_PLATFORM = "platform_fault"


def single_run_failure(conn, endpoint_id: str) -> str | None:
    """Why a single run must not be charged, ``pending`` while it is unfinished, else None."""
    from serverless.repo import JOB_STATUS_FAILED, JOB_STATUS_IN_PROGRESS, JOB_STATUS_QUEUED

    row = conn.execute(
        "SELECT status, error FROM serverless_jobs WHERE endpoint_id=%s "
        "ORDER BY queued_at DESC LIMIT 1",
        (endpoint_id,),
    ).fetchone()
    if row is None:
        return RUN_FAILED_ON_PLATFORM
    if row["status"] in (JOB_STATUS_QUEUED, JOB_STATUS_IN_PROGRESS):
        return RUN_OUTCOME_PENDING
    if row["status"] == JOB_STATUS_FAILED and not str(row["error"] or "").startswith(
        MODEL_REJECTED_INPUT
    ):
        return RUN_FAILED_ON_PLATFORM
    return None


def _refund_failed_single_run(billing_engine, repo, worker: dict, endpoint: dict, *, conn) -> dict:
    """Mark this worker's charged slices refunded and credit their sum back, once."""
    job_id = _billing_job_id(worker)
    refunded = sum(
        int(row["amount_micros"])
        for row in conn.execute(
            "UPDATE billing_cycles SET status='refunded' WHERE job_id=%s "
            "AND resource_type='serverless_gpu' AND status='charged' RETURNING amount_micros",
            (job_id,),
        ).fetchall()
    )
    result: dict[str, Any] = {
        "charged": False,
        "reason": RUN_FAILED_ON_PLATFORM,
        "gpu_seconds": 0,
        "amount_cad": 0.0,
        "refunded_micros": refunded,
    }
    if refunded <= 0:
        return result
    # An operator's refund of this job (billing.process_refund) already gave
    # part of it back. Credit only the rest, so the customer is not refunded
    # more than the slices charged.
    already = int(
        conn.execute(
            "SELECT COALESCE(SUM(amount_micros), 0)::bigint AS micros FROM ledger_transactions "
            "WHERE job_id=%s AND customer_id=%s AND tx_type='refund'",
            (job_id, str(endpoint["owner_id"])),
        ).fetchone()["micros"]
    )
    # The endpoint's spend drops by every slice either way.
    repo.increment_endpoint_totals(
        str(endpoint["endpoint_id"]), cost_cad=-micros_to_cad(refunded), conn=conn
    )
    credit_micros = max(0, refunded - already)
    result["refunded_micros"] = credit_micros
    if credit_micros <= 0:
        return result
    name = endpoint.get("name") or endpoint.get("endpoint_id")
    credit = billing_engine.refund_micros(
        str(endpoint["owner_id"]),
        credit_micros,
        description=f"Refund: {name} failed on our side, so it is not charged",
        idempotency_key=f"serverless-platform-fault:{worker['worker_id']}",
        job_id=job_id,
        conn=conn,
    )
    return {**result, "tx_id": credit["tx_id"]}


def last_billed_period_end(job_id: str) -> float | None:
    if not job_id:
        return None
    from db import _get_pg_pool
    from psycopg.rows import dict_row

    pool = _get_pg_pool()
    with pool.connection() as conn:
        conn.row_factory = dict_row
        row = conn.execute(
            """
            SELECT period_end FROM billing_cycles
            WHERE job_id = %s AND resource_type='serverless_gpu' AND status='charged'
            ORDER BY period_end DESC LIMIT 1
            """,
            (job_id,),
        ).fetchone()
    if row and row.get("period_end") is not None:
        return float(row["period_end"])
    return None


def _waits_for_payment(conn, *, job_id: str, owner_id: str, period_end: float) -> bool:
    """Whether a finished worker's last slice already failed and its wallet is still suspended.

    A suspended wallet refuses every charge until a deposit reactivates it, so
    another attempt could only record the same failure and tell the customer
    again. A deposit, however small, brings the slice back.
    """
    return (
        conn.execute(
            """SELECT 1 FROM wallets w
                WHERE w.customer_id=%s AND w.status='suspended'
                  AND EXISTS (SELECT 1 FROM billing_cycles b
                               WHERE b.job_id=%s AND b.resource_type='serverless_gpu'
                                 AND b.status='failed' AND b.period_end>=%s)""",
            (owner_id, job_id, period_end),
        ).fetchone()
        is not None
    )


def charge_serverless_execution(billing_engine, repo, worker, endpoint, **kwargs) -> dict:
    """Serialize a worker slice and commit debit, cycle and token consumption together."""
    from db import _get_pg_pool
    from psycopg.rows import dict_row

    with _get_pg_pool().connection() as conn:
        conn.row_factory = dict_row
        from control_plane.billing_effects import lock_period

        if not lock_period(conn, "serverless", _billing_job_id(worker)):
            return {"charged": False, "reason": "billing_in_progress"}
        current = conn.execute(
            "SELECT * FROM serverless_workers WHERE worker_id=%s",
            (str(worker.get("worker_id") or ""),),
        ).fetchone()
        if current is None:
            return {"charged": False, "reason": "native_worker_missing"}
        worker = dict(current)
        if worker.get("billing_exempt"):
            return {"charged": False, "reason": "billing_exempt"}
        if worker.get("released_at") is not None:
            end = float(worker["released_at"])
            kwargs["period_end"] = min(float(kwargs.get("period_end") or end), end)
            kwargs["final"] = True
        current_endpoint = conn.execute(
            "SELECT * FROM serverless_endpoints WHERE endpoint_id=%s FOR UPDATE",
            (str(endpoint.get("endpoint_id") or ""),),
        ).fetchone()
        if current_endpoint is None or current_endpoint["endpoint_id"] != worker["endpoint_id"]:
            return {"charged": False, "reason": "native_endpoint_mismatch"}
        endpoint = {**endpoint, **dict(current_endpoint)}
        from serverless.billing_authority import require_execution_quote

        quote = require_execution_quote(conn, worker, endpoint)
        if quote is None:
            return {"charged": False, "reason": "native_running_evidence_missing"}
        failure = None
        if endpoint.get("single_run") and worker.get("released_at") is not None:
            failure = single_run_failure(conn, str(endpoint["endpoint_id"]))
            if failure == RUN_OUTCOME_PENDING:
                return {"charged": False, "reason": "awaiting_run_outcome"}
        if failure:
            result = _refund_failed_single_run(billing_engine, repo, worker, endpoint, conn=conn)
        else:
            if kwargs.get("token_cost_cad") is None:
                kwargs["token_cost_cad"] = (endpoint["unbilled_token_cost_micros"] or 0) / 1_000_000
            result = _charge_serverless_execution(
                billing_engine, repo, worker, endpoint, _conn=conn, _quote=quote, **kwargs
            )
        # The last slice is settled: record it for every endpoint, so the biller
        # stops (a reusable endpoint's worker whose budget ran out was retried
        # every tick) and provider settlement knows no slice is still to come.
        if worker.get("released_at") is not None and (
            failure
            or (
                kwargs["period_end"] >= quote["execution_end_cap"]
                and (
                    result.get("charged")
                    or result.get("reason")
                    in {
                        "endpoint_budget_exhausted",
                        "zero_amount",
                        "zero_duration",
                    }
                )
            )
        ):
            conn.execute(
                """INSERT INTO billing_cycles (
                       cycle_id, job_id, customer_id, host_id, resource_type,
                       period_start, period_end, duration_seconds, rate_per_hour,
                       amount_micros, status, created_at
                   ) VALUES (%s,%s,%s,%s,'serverless_gpu_settlement',%s,%s,0,0,0,'metadata',%s)
                   ON CONFLICT (cycle_id) DO NOTHING""",
                (
                    f"serverless-settlement:{worker['worker_id']}",
                    _billing_job_id(worker),
                    endpoint["owner_id"],
                    worker["host_id"],
                    quote["execution_end_cap"],
                    quote["execution_end_cap"],
                    time.time(),
                ),
            )
        if result.get("charged") and result.get("tx_id"):
            from stripe_meters import enqueue_metered_usage

            enqueue_metered_usage(
                conn=conn,
                customer_id=str(endpoint.get("owner_id") or ""),
                resource_type="serverless_gpu",
                quantity=result["gpu_seconds"],
                amount_cad=result["amount_cad"],
                job_id=_billing_job_id(worker),
                tx_id=result["tx_id"],
            )
        # Last, so the meter row is locked only for the commit: the worker's
        # usage meter takes the total its slices have now charged.
        meter = conn.execute(
            "SELECT meter_id FROM usage_meters WHERE attempt_id=%s",
            (str(worker.get("attempt_id") or ""),),
        ).fetchone()
        if meter is not None:
            from control_plane.attempt_billing import sync_serverless_meter

            sync_serverless_meter(conn, str(meter["meter_id"]))
    from control_plane.billing_effects import publish_committed_effects

    publish_committed_effects(notice_ids=result.pop("notification_ids", []))
    return result


def _charge_serverless_execution(
    billing_engine,
    repo: ServerlessRepo,
    worker: dict,
    endpoint: dict,
    *,
    period_end: float | None = None,
    final: bool = False,
    resource_type: str = "serverless_gpu",
    description: str | None = None,
    token_cost_cad: float | None = None,
    _conn,
    _quote,
) -> dict:
    """
    Debit wallet for an unbilled worker uptime slice (incremental; no double-charge).

    Novita: Worker cost = running_duration_seconds × unit_price_per_second.

    When ``BLENDED_BILLING_ENABLED``, the slice is charged the higher of the
    GPU-seconds cost and the token cost accrued for the period; both are always
    recorded for dual-write validation before the flag is flipped. The period's
    token cost is consumed from the endpoint's accrual, unless ``token_cost_cad``
    is passed explicitly (tests).
    """
    owner_id = str(endpoint.get("owner_id") or "")
    job_id = _billing_job_id(worker)
    now = time.time()
    period_end = float(period_end if period_end is not None else now)
    if not math.isfinite(period_end) or period_end < 0 or resource_type != "serverless_gpu":
        raise ValueError("invalid native serverless billing interval or resource")
    period_end = min(period_end, _quote["execution_end_cap"])
    paid = _conn.execute(
        "SELECT max(period_end) AS paid_end FROM billing_cycles "
        "WHERE job_id=%s AND resource_type='serverless_gpu' AND status='charged'",
        (job_id,),
    ).fetchone()["paid_end"]
    period_start = max(_quote["execution_start"], paid if paid is not None else 0)
    duration_sec = period_end - period_start

    if duration_sec <= 0:
        return {
            "charged": False,
            "gpu_seconds": 0,
            "amount_cad": 0.0,
            "reason": "zero_duration",
        }
    if not final and duration_sec < min_billing_interval_sec():
        return {
            "charged": False,
            "gpu_seconds": int(duration_sec),
            "amount_cad": 0.0,
            "reason": "below_minimum_interval",
        }

    blended_on = blended_billing_for_endpoint(endpoint)
    endpoint_id = str(endpoint.get("endpoint_id") or "")

    # Peek accrual for blended math; consume only after a successful charge (billing-critical).
    if token_cost_cad is None:
        token_cost_cad = float(repo.peek_endpoint_token_cost(endpoint_id) or 0.0)

    rate = _quote["rate_per_gpu_micros"] / 1_000_000
    gpu_count = _quote["gpu_count"]
    rate_micros = int(_quote["rate_per_gpu_micros"])
    single_run = bool(endpoint.get("single_run"))

    # The run so far is rounded up to a whole second, and to the micro, once.
    # A slice is what that adds to the run as it stood at the last paid slice.
    # Rounding each slice by itself charged up to a second more every time.
    def seconds_run(until: float) -> int:
        # Execution times are kept to the microsecond.
        return max(0, math.ceil(round(until - _quote["execution_start"], 6)))

    def gpu_owed_micros(seconds: int) -> int:
        # A single run rounds up, as the price its owner approved did.
        return (seconds * rate_micros * gpu_count + (3599 if single_run else 1800)) // 3600

    ran, already_billed = seconds_run(period_end), seconds_run(period_start)
    gpu_seconds = ran - already_billed
    gpu_micros = gpu_owed_micros(ran) - gpu_owed_micros(already_billed)
    gpu_amount_cad = micros_to_cad(gpu_micros)
    blended_cad = blended_period_amount(gpu_amount_cad, token_cost_cad)
    requested_micros = gpu_micros
    if blended_on and not single_run:
        # The blended slice is the higher of GPU time and token cost.
        requested_micros = max(gpu_micros, cad_to_micros(token_cost_cad or 0))
    # The caller holds the endpoint row through debit and totals update. The
    # remaining budget is shared across its workers and cannot be spent twice.
    # Unbilled tokens do not shrink this debit: this slice is what bills them
    # (a single run's price is the GPU ceiling, and a blended slice charges the
    # accrued tokens). Admission already stops new work at the cap.
    remaining_micros = slice_debit_room_micros(endpoint)
    amount_micros = (
        requested_micros if remaining_micros is None else min(requested_micros, remaining_micros)
    )
    amount_cad = micros_to_cad(amount_micros)
    if blended_on and token_cost_cad > 0:
        log.info(
            "blended-meter job=%s gpu=%.6f token=%.6f charged=%.6f",
            job_id,
            gpu_amount_cad,
            token_cost_cad,
            amount_cad,
        )
    if amount_cad <= 0 or not owner_id:
        return {
            "charged": False,
            "gpu_seconds": gpu_seconds,
            "amount_cad": 0.0,
            "gpu_amount_cad": gpu_amount_cad,
            "token_cost_cad": round(float(token_cost_cad or 0.0), 6),
            "reason": "endpoint_budget_exhausted" if remaining_micros == 0 else "zero_amount",
        }
    if worker.get("released_at") is not None and _waits_for_payment(
        _conn, job_id=job_id, owner_id=owner_id, period_end=period_end
    ):
        return {
            "charged": False,
            "gpu_seconds": gpu_seconds,
            "amount_cad": 0.0,
            "reason": "awaiting_payment",
        }

    desc = description or (
        f"Serverless worker: {endpoint.get('name') or endpoint.get('endpoint_id')} "
        f"({gpu_seconds}s @ {rate:.2f}/hr)"
    )
    charge_result = billing_engine.charge(
        owner_id,
        amount_cad,
        job_id=job_id,
        description=desc,
        conn=_conn,
    )

    cycle_id = f"BC-slvr-{int(now)}-{uuid.uuid4().hex[:6]}"
    status = "charged" if charge_result.get("charged") else "failed"

    with nullcontext(_conn) as conn:
        conn.execute(
            """
            INSERT INTO billing_cycles
                (cycle_id, job_id, customer_id, host_id, resource_type,
                 period_start, period_end, duration_seconds, rate_per_hour,
                 gpu_model, tier, amount_micros, status, created_at,
                 token_cost_micros, model_ref)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                cycle_id,
                job_id,
                owner_id,
                str(worker.get("host_id") or ""),
                resource_type,
                period_start,
                period_end,
                gpu_seconds,
                rate,
                str(endpoint.get("gpu_tier") or "serverless"),
                "standard",
                amount_micros,
                status,
                now,
                round(float(token_cost_cad or 0.0) * 1_000_000),
                str(endpoint.get("model_ref") or ""),
            ),
        )

    if (
        not charge_result.get("charged")
        and charge_result.get("hard_stop")
        and charge_result.get("reason") == "insufficient_balance"
    ):
        job = _conn.execute(
            "SELECT active_attempt_id, generation FROM jobs WHERE job_id=%s",
            (job_id,),
        ).fetchone()
        if job and job["active_attempt_id"] is not None and job["generation"] is not None:
            from control_plane.billing_effects import queue_failed_cycle_stop

            queue_failed_cycle_stop(
                _conn,
                {
                    "job_id": job_id,
                    "active_attempt_id": job["active_attempt_id"],
                    "generation": job["generation"],
                    "owner": owner_id,
                },
                {"cycle_id": cycle_id},
            )

    if charge_result.get("charged"):
        if (
            blended_on
            and token_cost_cad
            and token_cost_cad > 0
            and hasattr(repo, "consume_endpoint_token_cost")
        ):
            repo.consume_endpoint_token_cost(endpoint_id, conn=_conn)
        repo.increment_endpoint_totals(
            str(endpoint["endpoint_id"]),
            gpu_seconds=gpu_seconds,
            cost_cad=amount_cad,
            conn=_conn,
        )

    return {
        "charged": bool(charge_result.get("charged")),
        "tx_id": charge_result.get("tx_id"),
        "gpu_seconds": gpu_seconds,
        "amount_cad": amount_cad,
        "gpu_amount_cad": gpu_amount_cad,
        "token_cost_cad": round(float(token_cost_cad or 0.0), 6),
        "blended_amount_cad": blended_cad,
        "blended_billing": blended_on,
        "cycle_id": cycle_id,
        "period_start": period_start,
        "period_end": period_end,
        "balance_cad": charge_result.get("balance_cad"),
        "notification_ids": charge_result.get("notification_ids", []),
    }


def record_cold_start_line_item(
    billing_engine,
    repo: ServerlessRepo,
    worker: dict,
    endpoint: dict,
    *,
    cold_start_seconds: int,
    ready_at: float,
) -> dict:
    """
    Metadata-only cold-start billing cycle row (amount included in worker uptime;
    separate line item for disputes/UI, flagged resource_type).
    """
    if cold_start_seconds <= 0:
        return {"recorded": False, "reason": "zero_cold_start"}
    job_id = _billing_job_id(worker)
    alloc = float(worker.get("allocated_at") or ready_at)
    rate = micros_to_cad(gpu_rate_micros(str(endpoint.get("gpu_tier") or "")))
    gpu_count = int(endpoint.get("gpu_count") or 1)
    amount_cad = estimate_cost_cad(cold_start_seconds, rate, gpu_count)
    owner_id = str(endpoint.get("owner_id") or "")
    now = time.time()
    cycle_id = f"BC-slvr-cs-{int(now)}-{uuid.uuid4().hex[:6]}"

    from db import _get_pg_pool
    from psycopg.rows import dict_row

    pool = _get_pg_pool()
    with pool.connection() as conn:
        conn.row_factory = dict_row
        conn.execute(
            """
            INSERT INTO billing_cycles
                (cycle_id, job_id, customer_id, host_id, resource_type,
                 period_start, period_end, duration_seconds, rate_per_hour,
                 gpu_model, tier, amount_micros, status, created_at)
            VALUES (%s, %s, %s, %s, 'serverless_gpu_cold_start', %s, %s, %s, %s, %s, %s, 0, 'metadata', %s)
            """,
            (
                cycle_id,
                job_id,
                owner_id,
                str(worker.get("host_id") or ""),
                alloc,
                ready_at,
                cold_start_seconds,
                rate,
                str(endpoint.get("gpu_tier") or "serverless"),
                "standard",
                now,
            ),
        )
        conn.commit()

    return {
        "recorded": True,
        "cycle_id": cycle_id,
        "cold_start_seconds": cold_start_seconds,
        "estimated_cad": amount_cad,
        "note": "included_in_worker_uptime",
    }


def bill_active_serverless_workers(billing_engine, *, now: float | None = None) -> int:
    """Periodic tick: bill incremental slices for all running serverless workers."""
    from db import _get_pg_pool
    from psycopg.rows import dict_row
    from serverless.billing_authority import final_billing_recorded_sql
    from serverless.billing_context import ENDPOINT_BILLING_SELECT_SQL, endpoint_from_worker_row
    from serverless.repo import ServerlessRepo

    now = now or time.time()
    repo = ServerlessRepo()
    billed = 0
    pool = _get_pg_pool()
    with pool.connection() as conn:
        conn.row_factory = dict_row
        rows = conn.execute(
            f"""
            SELECT w.*, {ENDPOINT_BILLING_SELECT_SQL}
            FROM serverless_workers w
            JOIN serverless_endpoints e ON e.endpoint_id = w.endpoint_id
            LEFT JOIN job_attempts a ON a.attempt_id=w.attempt_id
            WHERE (
                (w.state IN ('booting','ready','idle','draining') AND w.released_at IS NULL)
                OR (w.state IN ('terminated','error') AND a.job_id=w.scheduler_job_id
                    AND a.host_id=w.host_id AND a.started_at IS NOT NULL
                    AND a.ended_at IS NOT NULL
                    AND w.released_at=EXTRACT(EPOCH FROM a.ended_at)::float8
                    AND NOT {final_billing_recorded_sql("w", "e", "a")})
            )
              AND COALESCE(w.billing_exempt, FALSE) = FALSE
              AND w.allocated_at > 0
            """,
        ).fetchall()

    for row in rows:
        worker = dict(row)
        endpoint = endpoint_from_worker_row(worker)
        try:
            result = charge_serverless_execution(
                billing_engine,
                repo,
                worker,
                endpoint,
                period_end=worker.get("released_at") or now,
                final=worker.get("released_at") is not None,
            )
            if result.get("charged"):
                billed += 1
        except Exception as e:
            log.error(
                "Serverless billing error for %s: %s",
                worker.get("worker_id"),
                e,
            )
    return billed


def charge_serverless_worker(
    repo: ServerlessRepo,
    worker: dict,
    endpoint: dict | None = None,
    *,
    released_at: float | None = None,
) -> dict:
    """Final slice on worker deprovision — only unbilled seconds since last cycle."""
    from billing import get_billing_engine
    from serverless.billing_context import endpoint_billing_context, endpoint_from_worker_row

    ctx = (
        endpoint_billing_context(repo, worker)
        if endpoint is None
        else endpoint_from_worker_row({**endpoint, **worker})
    )

    return charge_serverless_execution(
        get_billing_engine(),
        repo,
        worker,
        ctx,
        period_end=released_at,
        final=True,
        description=(f"Serverless worker final: {ctx.get('name') or ctx.get('endpoint_id')}"),
    )
