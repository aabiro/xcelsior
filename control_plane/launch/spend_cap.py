"""Spending limits on instances: the money a launch may spend, enforced while it runs.

A launch plan used to authorize one hour of burn and nothing else. The hour was
an authorization, never a meter: an instance kept running until someone stopped
it or the wallet reached zero, so an agent could say "ten minutes" while the
person approved an hour and the instance ran for days.

A spending limit is the amount a person approves. It is bound into the
canonical launch spec (``max_spend_micros``), so it is covered by the spec hash
the approval signs; the plan's estimate *is* the limit; and the billing control
loop stops the instance before it is reached. Time follows from money: an agent
may ask for minutes, and the server converts them at the quoted rate.

Raising a limit is a new approval (an ``extend_spend_cap`` plan), never a side
effect of a wallet top-up. An agent that can top up a wallet must not be able to
extend its own budget that way.
"""

from __future__ import annotations

import math
from typing import Any, LiteralString

#: How early the control loop stops an instance, in seconds of its burn. The
#: loop runs every 30 seconds and a stop takes time to land on the host; one
#: loop of headroom plus one for the stop keeps the bill at or under the limit.
STOP_MARGIN_SECONDS = 60

#: The smallest limit a launch may carry, in seconds of its burn. Anything less
#: would be stopped by the margin before it could do work.
MIN_CAP_SECONDS = 300

#: Upper bounds on what a request may ask for.
MAX_RUNTIME_MINUTES = 43_200  # 30 days
MAX_SPEND_MICROS = 1_000_000 * 1_000_000

#: The action type of a plan that raises an instance's limit.
EXTEND_ACTION = "extend_spend_cap"

#: How long a budget's wallet hold outlives the time the budget can run, for
#: the wait in the queue before the instance starts. While the instance runs,
#: the control loop keeps the hold equal to what is left and pushes its expiry
#: out, so the money the person approved stays reserved until it is spent or
#: the instance ends.
HOLD_QUEUE_ALLOWANCE_SECONDS = 3600


def hold_seconds(budget_micros: int, hourly_burn_micros: int) -> int:
    """How long a hold for ``budget_micros`` must last: its runway plus the queue wait."""
    runway = runway_seconds(budget_micros, hourly_burn_micros) or 0.0
    runway = min(runway, MAX_RUNTIME_MINUTES * 60)
    return int(math.ceil(runway)) + HOLD_QUEUE_ALLOWANCE_SECONDS


def funding_floor_sql(job: LiteralString) -> LiteralString:
    """The least hold that funds a queued job, as SQL over the jobs alias ``job``.

    A job without a spending limit holds one hour of its rate quote. A
    job with one holds what is left of its budget, which can be less than an
    hour (a ten-minute limit holds ten minutes, not an hour), so any live hold
    the funding path made for it counts. The amount is decided where the hold
    is created; this is the one place the queue and the scheduler read it.

    A restart with an accepted restart rate (``restart_quotes`` for the
    latest billed run) is funded at that rate, not the immutable launch
    quote's: the new run is written at the accepted rate
    (``rate_lock.run_rates``), so the hold must match it.
    """
    if job not in {"j", "paid"}:
        raise ValueError("unsupported jobs alias")
    return (
        f"(CASE WHEN {job}.spec->'launch_spec'->>'max_spend_micros' IS NOT NULL THEN 1 "
        f"ELSE COALESCE("
        f"(SELECT rq.rate_micros * ({job}.spec->'service_tier_quote'->>'num_gpus')::bigint "
        f"FROM restart_quotes rq WHERE rq.job_id = {job}.job_id "
        f"AND rq.after_attempt_number = (SELECT MAX(ja.attempt_number) FROM job_attempts ja "
        f"WHERE ja.job_id = {job}.job_id AND ja.customer_rate_micros IS NOT NULL)), "
        f"({job}.spec->'service_tier_quote'->>'total_rate_micros')::bigint) END)"
    )


def funding_floor(job_spec: dict[str, Any] | None, uncapped_micros: int) -> int:
    """The least hold that funds a job, read from its spec: :func:`funding_floor_sql` in Python.

    The placement recheck runs under the job lock and has the spec in hand, so
    it asks here; the queue and the scheduler's claim ask the SQL. Both say the
    same thing: any live hold for a job with a spending limit, else
    ``uncapped_micros`` (one hour of its quoted rate).
    """
    return 1 if launch_cap_of(job_spec) is not None else int(uncapped_micros)


def budget_left(cap_micros: int, extensions_micros: int, spent_micros: int) -> int:
    """What a capped instance may still spend."""
    return max(0, int(cap_micros) + int(extensions_micros) - int(spent_micros))


def micros_for_seconds(hourly_burn_micros: int, seconds: float) -> int:
    """What ``seconds`` of burn cost, rounded up so a limit is never undershot."""
    if hourly_burn_micros <= 0 or seconds <= 0:
        return 0
    return math.ceil(int(hourly_burn_micros) * float(seconds) / 3600)


def cap_from_minutes(hourly_burn_micros: int, minutes: int) -> int:
    """The limit that buys ``minutes`` at ``hourly_burn_micros``."""
    return micros_for_seconds(hourly_burn_micros, int(minutes) * 60)


def runway_seconds(cap_micros: int, hourly_burn_micros: int) -> float | None:
    """How long ``cap_micros`` lasts at ``hourly_burn_micros``; None for a free rate."""
    if hourly_burn_micros <= 0:
        return None
    return max(0.0, int(cap_micros) * 3600 / int(hourly_burn_micros))


def cap_too_small(cap_micros: int, hourly_burn_micros: int) -> bool:
    return int(cap_micros) < micros_for_seconds(hourly_burn_micros, MIN_CAP_SECONDS)


def should_stop(*, spent_micros: int, cap_micros: int, hourly_burn_micros: int) -> bool:
    """True once less than the stop margin of budget is left."""
    margin = micros_for_seconds(hourly_burn_micros, STOP_MARGIN_SECONDS)
    return int(spent_micros) + margin >= int(cap_micros)


def describe(cap_micros: int | None, hourly_burn_micros: int) -> dict[str, Any] | None:
    """The ``spend_cap`` object a preview, quote and plan read return."""
    if not cap_micros:
        return None
    runway = runway_seconds(cap_micros, hourly_burn_micros)
    return {
        "max_spend_micros": int(cap_micros),
        "hourly_burn_micros": int(hourly_burn_micros),
        "runway_minutes": None if runway is None else round(runway / 60, 2),
        "stop_margin_seconds": STOP_MARGIN_SECONDS,
    }


def launch_cap_of(job_spec: dict[str, Any] | None) -> int | None:
    """The limit an admitted job was launched with, from its execution spec."""
    launch = (job_spec or {}).get("launch_spec")
    if not isinstance(launch, dict):
        return None
    raw = launch.get("max_spend_micros")
    if not isinstance(raw, int) or isinstance(raw, bool):
        return None
    return raw if raw > 0 else None


def extensions_by_job(conn, job_ids: list[str]) -> dict[str, int]:
    """Approved and applied extensions per job, in micros."""
    if not job_ids:
        return {}
    rows = conn.execute(
        """SELECT job_id, COALESCE(SUM(estimate_micros), 0)::bigint AS added
             FROM action_plans
            WHERE action_type = %s AND status = 'succeeded' AND job_id = ANY(%s)
            GROUP BY job_id""",
        (EXTEND_ACTION, list(job_ids)),
    ).fetchall()
    out: dict[str, int] = {}
    for row in rows:
        job_id = row["job_id"] if isinstance(row, dict) else row[0]
        added = row["added"] if isinstance(row, dict) else row[1]
        out[str(job_id)] = int(added or 0)
    return out
