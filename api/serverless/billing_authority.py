"""Immutable serverless customer prices and exact native execution evidence."""

from control_plane.job_specs import validate_execution_spec

QUOTE_VERSION = "serverless-billing/v1"


def remaining_endpoint_budget_micros(endpoint: dict) -> int | None:
    """Return the available balance of the endpoint's cumulative spend cap."""
    limit = endpoint.get("spend_limit_micros")
    if limit is None:
        return None
    settled = int(endpoint.get("total_cost_micros") or 0)
    in_flight = int(endpoint.get("unbilled_token_cost_micros") or 0)
    reserved = int(endpoint.get("reserved_cost_micros") or 0)
    return max(0, int(limit) - settled - in_flight - reserved)


def slice_debit_room_micros(endpoint: dict) -> int | None:
    """How much one billing slice may still debit under the endpoint's cap.

    Admission counts unbilled tokens as spent, so new work stops at the cap.
    The slice is what bills those tokens. Subtracting them here as well cut
    the slice short by the very amount it was charging: at the cap it charged
    nothing, and tokens already served were never billed.
    """
    limit = endpoint.get("spend_limit_micros")
    if limit is None:
        return None
    settled = int(endpoint.get("total_cost_micros") or 0)
    reserved = int(endpoint.get("reserved_cost_micros") or 0)
    return max(0, int(limit) - settled - reserved)


def final_billing_recorded_sql(w: str = "w", e: str = "e", a: str = "a") -> str:
    """SQL: released worker ``w`` (endpoint ``e``, attempt ``a``) has been billed to its end.

    The biller records ``serverless-settlement:<worker>`` once the last slice
    is settled, whatever it came to (charged, refunded, zero, or stopped by the
    endpoint's budget). Workers released before that row was written for
    reusable endpoints (2026-12-08) count as billed when a charged slice reaches
    their billable end. The biller stops on this, and provider settlement waits
    for it, so a payout never precedes the last slice.
    """
    from control_plane.attempt_billing import billable_end_sql

    for alias in (w, e, a):
        if not alias.isidentifier():
            raise ValueError("aliases must be SQL identifiers")
    return f"""EXISTS (
        SELECT 1 FROM billing_cycles b WHERE b.job_id={w}.scheduler_job_id
           AND (b.cycle_id='serverless-settlement:'||{w}.worker_id
                OR (NOT {e}.single_run AND b.resource_type='serverless_gpu'
                    AND b.status='charged'
                    AND b.period_end>=LEAST({w}.released_at,{billable_end_sql(a)}))))"""


def capture_quote(endpoint: dict) -> dict:
    """The price a serverless worker is admitted and billed at, frozen into its job.

    A reusable endpoint bills its GPU model's published rate per GPU-hour
    (``gpu_rate_micros``); a single run bills the rate its owner approved.
    """
    from serverless.metering import gpu_rate_micros

    count = endpoint.get("gpu_count", 1)
    if endpoint.get("single_run"):
        micros = endpoint.get("single_run_rate_micros")
    else:
        micros = gpu_rate_micros(str(endpoint.get("gpu_tier") or ""))
    if (
        type(count) is not int
        or not 1 <= count <= 1024
        or type(micros) is not int
        or micros <= 0
        or not endpoint.get("owner_id")
        or not endpoint.get("endpoint_id")
    ):
        raise ValueError("serverless admission requires a qualified positive customer price")
    return {
        "version": QUOTE_VERSION,
        "owner_id": str(endpoint["owner_id"]),
        "endpoint_id": str(endpoint["endpoint_id"]),
        "gpu_count": count,
        "rate_per_gpu_micros": micros,
        "gpu_tier": str(endpoint.get("gpu_tier") or ""),
        "region": str(endpoint.get("region") or ""),
    }


def require_execution_quote(conn, worker: dict, endpoint: dict) -> dict | None:
    """No legacy worker, observed start, live catalog or caller dict grants billing.

    A lost or fenced attempt executes only until its lease expired, not until
    the later sweep that recorded ``ended_at``.
    """
    from control_plane.attempt_billing import attempt_hourly_micros, billable_end_sql

    row = conn.execute(
        f"""SELECT j.spec,j.spec_hash,a.spec_hash AS attempt_hash,
                  a.job_generation,j.generation,w.allocated_at,
                  a.customer_rate_micros,a.billed_gpu_count,
                  COALESCE({billable_end_sql("a")},
                           EXTRACT(EPOCH FROM LEAST(clock_timestamp(),l.expires_at))::float8)
                      AS execution_end
             FROM serverless_workers w
             JOIN jobs j ON j.job_id=w.scheduler_job_id
             JOIN job_attempts a ON a.attempt_id=w.attempt_id AND a.job_id=j.job_id
             JOIN placement_leases l ON l.attempt_id=a.attempt_id AND l.job_id=j.job_id
                 AND l.host_id=a.host_id AND l.fencing_token=a.fencing_token
            WHERE w.worker_id=%s AND w.endpoint_id=%s AND a.host_id=w.host_id
              AND a.started_at IS NOT NULL AND w.allocated_at>0
              AND w.allocated_at>=EXTRACT(EPOCH FROM a.reserved_at)::float8
              AND w.allocated_at<=EXTRACT(EPOCH FROM a.started_at)::float8
              AND a.started_at<=clock_timestamp()
              AND ((w.released_at IS NULL AND j.active_attempt_id=a.attempt_id
                    AND j.host_id=a.host_id AND a.status IN ('starting','running')
                    AND l.status='active' AND l.expires_at>clock_timestamp())
                   OR (a.ended_at IS NOT NULL AND a.status IN
                        ('succeeded','failed','cancelled','lost','fenced')
                       AND a.ended_at>=a.started_at AND a.ended_at<=clock_timestamp()
                       AND w.released_at=EXTRACT(EPOCH FROM a.ended_at)::float8))""",
        (worker["worker_id"], endpoint["endpoint_id"]),
    ).fetchone()
    if row is None:
        return None
    spec = validate_execution_spec(row["spec"], row["spec_hash"], require_admission=True)
    quote = spec.get("serverless_billing_quote")
    owner = spec.get("owner_id") or spec.get("owner")
    if (
        row["spec_hash"] != row["attempt_hash"]
        or row["generation"] != row["job_generation"]
        or spec.get("job_type") != "serverless_worker"
        or spec.get("serverless_worker_id") != worker["worker_id"]
        or spec.get("serverless_endpoint_id") != endpoint["endpoint_id"]
        or not isinstance(quote, dict)
        or quote.get("version") != QUOTE_VERSION
        or quote.get("owner_id") != owner
        or owner != endpoint["owner_id"]
        or quote.get("endpoint_id") != endpoint["endpoint_id"]
        or type(quote.get("gpu_count")) is not int
        or quote["gpu_count"] != spec.get("num_gpus")
        or quote["gpu_count"] != worker["gpu_count"]
        or type(quote.get("rate_per_gpu_micros")) is not int
        or quote["rate_per_gpu_micros"] <= 0
    ):
        raise ValueError("serverless billing requires its exact admitted customer quote")
    snapshot_rate = row["customer_rate_micros"]
    snapshot_count = row["billed_gpu_count"]
    attempt_hourly_micros(snapshot_rate, snapshot_count)
    if snapshot_count != quote["gpu_count"] or snapshot_rate > quote["rate_per_gpu_micros"]:
        raise ValueError("serverless billing snapshot differs from its admitted quote")
    # Allocation includes startup time, but must agree with native reservation
    # and start evidence. Runtime bounds are separate from the immutable price.
    return {
        **quote,
        "rate_per_gpu_micros": snapshot_rate,
        "gpu_count": snapshot_count,
        "execution_start": float(row["allocated_at"]),
        "execution_end_cap": float(row["execution_end"]),
    }
