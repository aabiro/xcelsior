"""What the renter gets when the machine running their rental fails.

The definitive billing rules, What can go wrong, point 4. A rental ends as a
host failure when its machine stops responding (its lease stops renewing), when
the machine reports a fault of its own (``failure_fault.HOST_FAULT_CODES``),
when Automatic Resume cannot keep the run on its machine (the pause limit, or a
restore that failed), or when an operator takes the machine out of service
(a human-approved host eviction, ``jobs.reason_code = 'evicted'``). The
renter's own program crashing is never one: it is classified ``customer`` and
nothing here happens.

What a host failure does, and where:

* **Billing stops at the last heartbeat the platform received** (its last lease
  renewal, by the platform's clock). ``attempt_billing.billable_end_sql`` and
  ``pinned_period_rate`` hold that for every charge; the host earns nothing
  for unbilled time, because its payout is a share of the charges.
* **The run is never moved.** It is not put back in the queue to start again
  from the beginning somewhere else (``leases._expire_lease_row``); the job
  ends, ``failed``, with the failure code as its reason.
* **A credit**: ``failure_credit_hours`` (in the pricing config the run was
  placed under, :func:`credit_terms`; one hour) at the rental's rate, capped
  at what the rental had cost so far, as platform credit (``double_entry.post_credit``, kind
  ``platform``). It pays for future usage and is never paid out as cash. At
  most :func:`credits_per_window` per customer in :func:`credit_window_days`
  days, and exactly once per failed attempt (the ledger idempotency key
  ``host-failure-credit:<attempt id>``).
* **The front of the line**: a new rental of the same GPU model, GPU count and
  shape, never on the failed machine, ranked ahead of every other Start-now
  launch (``fairness.RELAUNCH_PRIORITY``), at the lower of the original rate
  and today's. If the renter chose ``restart_elsewhere_on_host_failure`` at
  launch it is created at once; otherwise it is offered for
  :func:`offer_seconds` and created when the renter confirms
  (``POST /instances/{job_id}/relaunch``). Either way it is a new rental with
  its own quote, funding hold and spending limit, created by
  ``scheduler.submit_job`` like every launch.

The outcome is kept on the failed job as ``payload.host_failure`` (the
instance's API and MCP state), and told to the renter in one line of the
instance log. :func:`remedy_host_failures` runs it from the billing control
loop; every step is idempotent, so a retried sweep repeats nothing.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

log = logging.getLogger("xcelsior.host_failures")

#: ``job_attempts.failure_code`` of a lease that stopped renewing.
LEASE_RENEWAL_TIMEOUT = "lease_renewal_timeout"
#: Ledger idempotency-key prefix of a failure credit; the attempt id follows.
CREDIT_KEY_PREFIX = "host-failure-credit:"


def credit_terms(conn, price_book_version: Any) -> tuple[int, Any]:
    """``(config_version, BillingTerms)`` a failed run's credit is decided under.

    The failure credit is ``failure_credit_hours`` at the rental's rate
    (pricing config, migration 224). A run is credited under the config its
    book was published with: the config in force when it was placed, which
    its ``price_book_version`` names, so a later config never changes what a
    run already placed is owed. A run placed without a book (a quote from
    before the price book) is credited under the config in force when it
    failed; the record says which.
    """
    from price_book import billing_terms_of_version, config_version_of_book, settings_in_force

    if price_book_version is None:
        current = settings_in_force(conn)
        return current.config_version, current.billing_terms
    version = config_version_of_book(conn, int(price_book_version))
    return version, billing_terms_of_version(conn, version)


#: Why the run ended, as the renter reads it.
CAUSE_STOPPED_RESPONDING = "stopped_responding"
CAUSE_RESTART_LIMIT = "restart_limit"
CAUSE_RESTORE_FAILED = "restore_failed"
CAUSE_HOST_FAULT = "host_fault"
CAUSE_EVICTED = "evicted"

#: Relaunch states kept on ``payload.host_failure.relaunch``.
OFFERED = "offered"
STARTING = "starting"
STARTED = "started"
EXPIRED = "expired"


def _setting(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, "") or default)
    except ValueError:
        return default
    return value if value > 0 else default


def offer_seconds() -> int:
    """How long a renter may take the front of the line after a host failure."""
    return _setting("XCELSIOR_HOST_FAILURE_OFFER_SEC", 3600)


def credits_per_window() -> int:
    """Most failure credits one customer gets in :func:`credit_window_days` days."""
    return _setting("XCELSIOR_HOST_FAILURE_CREDITS_PER_WINDOW", 3)


def credit_window_days() -> int:
    return _setting("XCELSIOR_HOST_FAILURE_CREDIT_WINDOW_DAYS", 30)


def _lost_cause(failure_code: str) -> str | None:
    from control_plane.automatic_resume import (
        PAUSE_LIMIT_FAILURE_CODE,
        RESTORE_FAILED_FAILURE_CODE,
    )

    return {
        LEASE_RENEWAL_TIMEOUT: CAUSE_STOPPED_RESPONDING,
        PAUSE_LIMIT_FAILURE_CODE: CAUSE_RESTART_LIMIT,
        RESTORE_FAILED_FAILURE_CODE: CAUSE_RESTORE_FAILED,
    }.get(failure_code)


def host_failure_cause(
    status: Any, failure_code: Any, detail: Any = None, reason_code: Any = None
) -> str | None:
    """Why an ended attempt was its host's failure, or None when it was not one.

    ``lost`` (and ``fenced``) attempts are host failures when their lease
    stopped renewing or Automatic Resume ended them; a ``failed`` attempt is one
    when ``failure_fault.classify_failure`` puts it on the host. An attempt an
    approved host eviction stopped (its job's ``reason_code`` is ``evicted``;
    the attempt is stored ``cancelled`` or ``failed``) is one however it ended. A renter's crash (``container_exited`` and the
    other customer codes), a stop, a completed run and a control-plane
    condition are not.
    """
    code = str(failure_code or "")
    if reason_code == "evicted" and status in ("cancelled", "failed", "lost", "fenced"):
        return CAUSE_EVICTED
    if status in ("lost", "fenced"):
        return _lost_cause(code)
    if status == "failed":
        from failure_fault import HOST, classify_failure

        return CAUSE_HOST_FAULT if classify_failure(code, detail) == HOST else None
    return None


# ── The renter's words ──────────────────────────────────────────────

#: The renter's sentences, keyed as the dashboard keys them
#: (``dash.instances.host_failure_<key>`` in api/frontend/src/lib/i18n/en.ts,
#: held equal by a test). The log line and the instance state are built from
#: these; the dashboard builds the same text in the renter's language.
RENTER_SENTENCES = {
    CAUSE_STOPPED_RESPONDING: (
        "The machine running this job stopped responding, so the run ended as a host failure."
    ),
    CAUSE_RESTART_LIMIT: (
        "The machine running this job restarted more often than Automatic Resume allows, "
        "so the run ended as a host failure."
    ),
    CAUSE_RESTORE_FAILED: (
        "The machine running this job could not continue it after a restart, so the run "
        "ended as a host failure."
    ),
    CAUSE_HOST_FAULT: (
        "The machine running this job reported a fault of its own, so the run ended as a "
        "host failure."
    ),
    CAUSE_EVICTED: (
        "The machine running this job was taken out of service, so the run ended as a "
        "host failure."
    ),
    "not_billed": "You were not billed for any time after the machine stopped running it.",
    "credit": "A credit of {amount} was added to your balance for future usage.",
    "credit_limit": (
        "No credit was added this time: an account gets at most {limit} failure credits in "
        "{days} days."
    ),
    "starting": (
        "As you chose at launch, a new {gpu} rental is being created at the front of the "
        "line, on another machine."
    ),
    "started": (
        "As you chose at launch, a new {gpu} rental was created at the front of the line, "
        "on another machine."
    ),
    "expired": "The offer to relaunch at the front of the line has expired.",
}
_CAUSE_SENTENCES = {
    cause: RENTER_SENTENCES[cause]
    for cause in (
        CAUSE_STOPPED_RESPONDING,
        CAUSE_RESTART_LIMIT,
        CAUSE_RESTORE_FAILED,
        CAUSE_HOST_FAULT,
        CAUSE_EVICTED,
    )
}

#: Causes whose first sentence Automatic Resume already wrote to the log.
_ANNOUNCED_CAUSES = frozenset({CAUSE_RESTART_LIMIT, CAUSE_RESTORE_FAILED})


def money_text(micros: int) -> str:
    """$ with cents, or up to four places below a dollar: 13_300 → "$0.0133"."""
    dollars = int(micros) / 1_000_000
    if 0 < dollars < 1:
        figure = f"{dollars:.4f}"
        while figure.endswith("0") and len(figure.split(".")[1]) > 2:
            figure = figure[:-1]
        return f"${figure}"
    return f"${dollars:,.2f}"


def _duration_text(seconds: int) -> str:
    """3600 → "hour", 7200 → "2 hours", 1800 → "30 minutes"."""
    if seconds % 3600 == 0:
        hours = seconds // 3600
        return "hour" if hours == 1 else f"{hours} hours"
    minutes = max(1, round(seconds / 60))
    return "minute" if minutes == 1 else f"{minutes} minutes"


def renter_message(record: dict[str, Any], *, include_cause: bool = True) -> str:
    """What the renter reads about a host failure: what happened, what it cost, what next."""
    parts: list[str] = []
    if include_cause:
        parts.append(
            _CAUSE_SENTENCES.get(str(record.get("cause")), _CAUSE_SENTENCES[CAUSE_HOST_FAULT])
        )
    parts.append(RENTER_SENTENCES["not_billed"])
    credit = int(record.get("credit_micros") or 0)
    if credit > 0:
        parts.append(RENTER_SENTENCES["credit"].format(amount=money_text(credit)))
    elif record.get("credit_withheld") == "limit_reached":
        parts.append(
            RENTER_SENTENCES["credit_limit"].format(
                limit=int(record.get("credit_limit") or credits_per_window()),
                days=int(record.get("credit_window_days") or credit_window_days()),
            )
        )
    relaunch = record.get("relaunch") or {}
    gpu = str(record.get("gpu_model") or "GPU")
    state = relaunch.get("state")
    if state == STARTED:
        parts.append(RENTER_SENTENCES["started"].format(gpu=gpu))
    elif state == STARTING:
        parts.append(RENTER_SENTENCES["starting"].format(gpu=gpu))
    elif state == OFFERED:
        if relaunch.get("automatic") and relaunch.get("error"):
            parts.append(f"A new rental could not be created for you: {relaunch['error']}")
        window = _duration_text(int(relaunch.get("offer_seconds") or offer_seconds()))
        parts.append(
            f"You can relaunch on another {gpu} at the front of the line within the next {window}."
        )
    elif state == EXPIRED:
        parts.append(RENTER_SENTENCES["expired"])
    return " ".join(parts)


def present(record: Any, *, now: float | None = None) -> dict[str, Any] | None:
    """``payload.host_failure`` as an instance response shows it: expiry applied, message current."""
    if not isinstance(record, dict):
        return None
    now = time.time() if now is None else now
    out = dict(record)
    relaunch = dict(out.get("relaunch") or {})
    if relaunch.get("state") == OFFERED and float(relaunch.get("expires_at") or 0) <= now:
        relaunch["state"] = EXPIRED
    out["relaunch"] = relaunch
    out["message"] = renter_message(out)
    return out


# ── Finding and remedying host failures ─────────────────────────────

#: How far back the sweep looks for a host failure it has not remedied.
_LOOKBACK_DAYS = 7


def _candidates(conn, limit: int) -> list[dict[str, Any]]:
    """Ended attempts of priced rentals that ran, with no remedy recorded yet."""
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            """SELECT a.attempt_id::text AS attempt_id, a.job_id, a.status, a.failure_code,
                      a.failure_details, j.reason_code
                 FROM job_attempts a JOIN jobs j ON j.job_id = a.job_id
                WHERE (a.status IN ('lost', 'fenced', 'failed')
                       OR (a.status = 'cancelled' AND j.reason_code = 'evicted'))
                  AND a.started_at IS NOT NULL
                  AND a.ended_at > clock_timestamp() - make_interval(days => %s)
                  AND jsonb_typeof(j.spec->'service_tier_quote') = 'object'
                  AND COALESCE(j.spec->>'job_type', '') <> 'serverless_worker'
                  AND j.active_attempt_id IS NULL
                  AND j.status = 'failed'
                  AND COALESCE(j.payload->'host_failure'->>'attempt_id', '') <> a.attempt_id::text
                  AND NOT EXISTS (SELECT 1 FROM job_attempts later
                                   WHERE later.job_id = a.job_id
                                     AND later.attempt_number > a.attempt_number)
                ORDER BY a.ended_at
                LIMIT %s""",
            (_LOOKBACK_DAYS, limit),
        ).fetchall()


def remedy_host_failures(*, limit: int = 50) -> dict[str, Any]:
    """Billing control loop: credit and offer (or start) a relaunch for each new host failure."""
    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        rows = _candidates(conn, limit)
    remedied: list[str] = []
    errors = 0
    for row in rows:
        if (
            host_failure_cause(
                row["status"], row["failure_code"], row["failure_details"], row["reason_code"]
            )
            is None
        ):
            continue
        try:
            record = remedy_attempt(str(row["attempt_id"]))
        except Exception:
            errors += 1
            log.exception("host failure remedy failed for attempt %s", row["attempt_id"])
            continue
        if record is not None:
            remedied.append(str(row["job_id"]))
    started = 0
    for job_id in _pending_automatic_relaunches(limit):
        try:
            if start_relaunch(job_id, automatic=True) is not None:
                started += 1
        except RelaunchRefused:
            pass
        except Exception:
            errors += 1
            log.exception("automatic relaunch failed for job %s", job_id)
    return {"remedied": remedied, "relaunched": started, "errors": errors}


def _pending_automatic_relaunches(limit: int) -> list[str]:
    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        # The pool's row factory decides tuple or dict at run time.
        rows: list[Any] = conn.execute(
            """SELECT job_id FROM jobs
                WHERE payload->'host_failure'->'relaunch'->>'state' = %s
                ORDER BY updated_at LIMIT %s""",
            (STARTING, limit),
        ).fetchall()
    return [str(r[0] if not isinstance(r, dict) else r["job_id"]) for r in rows]


def _attempt_cost_micros(conn, attempt: dict[str, Any], total_rate_micros: int) -> int:
    """What this attempt bills, by the meter's own arithmetic, to its billable end."""
    from control_plane.attempt_billing import billable_attempt_seconds
    from rate_quote import usage_charge_micros

    started, ended = attempt["started"], attempt["billable_end"]
    if started is None or ended is None or ended <= started:
        return 0
    seconds = billable_attempt_seconds(
        attempt["pause_windows"], float(started), float(ended), attempt["suspend_windows"]
    )
    return usage_charge_micros(total_rate_micros, seconds)


def remedy_attempt(attempt_id: str, *, now: float | None = None) -> dict[str, Any] | None:
    """Record one host failure's credit and relaunch offer, once; start an opted-in relaunch.

    Returns the stored ``payload.host_failure`` record, or None when the attempt
    is not an unremedied host failure of a priced rental that ran.
    """
    from billing import get_billing_engine
    from control_plane.attempt_billing import billable_end_sql
    from control_plane.db import run_transaction

    with_owner = _attempt_owner(attempt_id)
    if with_owner is None:
        return None
    # The wallet must exist before the ledger can post to it; created on its
    # own connection, before any lock below is taken.
    get_billing_engine().get_wallet(with_owner)

    def remedy(conn) -> tuple[dict[str, Any], tuple[float, str, str]] | None:
        with conn.cursor(row_factory=dict_row) as cur:
            attempt = cur.execute(
                f"""SELECT a.attempt_id::text AS attempt_id, a.job_id, a.host_id, a.status,
                           a.failure_code, a.failure_details, a.pause_windows,
                           a.suspend_windows,
                           a.customer_rate_micros, a.billed_gpu_count, a.price_book_version,
                           EXTRACT(EPOCH FROM a.started_at)::float8 AS started,
                           {billable_end_sql("a")} AS billable_end
                      FROM job_attempts a WHERE a.attempt_id = %s""",
                (attempt_id,),
            ).fetchone()
            if attempt is None:
                return None
            job = cur.execute(
                "SELECT job_id, status, reason_code, active_attempt_id, spec, payload FROM jobs "
                "WHERE job_id = %s FOR UPDATE",
                (attempt["job_id"],),
            ).fetchone()
        if job is None or job["active_attempt_id"] is not None or job["status"] != "failed":
            return None
        existing = (job["payload"] or {}).get("host_failure")
        if isinstance(existing, dict) and existing.get("attempt_id") == attempt_id:
            return None
        cause = host_failure_cause(
            attempt["status"],
            attempt["failure_code"],
            attempt["failure_details"],
            job["reason_code"],
        )
        spec = job["spec"] or {}
        quote = spec.get("service_tier_quote")
        owner = str(spec.get("owner_id") or spec.get("owner") or "")
        if cause is None or not isinstance(quote, dict) or owner != with_owner:
            return None
        from rate_quote import validate_quote

        validate_quote(quote)
        from control_plane.attempt_billing import attempt_hourly_micros

        total_rate = attempt_hourly_micros(
            attempt["customer_rate_micros"], attempt["billed_gpu_count"]
        )
        cost_so_far = _attempt_cost_micros(conn, attempt, total_rate) + _earlier_meters_micros(
            conn, str(job["job_id"]), attempt_id
        )
        config_version, terms = credit_terms(conn, attempt["price_book_version"])
        credit_due = min(terms.failure_credit_micros(total_rate), cost_so_far)
        credit, withheld, tx_id = _post_failure_credit(
            conn,
            owner,
            credit_due,
            attempt_id=attempt_id,
            job_id=str(job["job_id"]),
            now=now,
            hours=terms.failure_credit_hours,
        )
        stamp = time.time() if now is None else now
        launch_spec = spec.get("launch_spec") or {}
        automatic = launch_spec.get("restart_elsewhere_on_host_failure") is True
        window = offer_seconds()
        record = {
            "attempt_id": attempt_id,
            "host_id": attempt["host_id"],
            "cause": cause,
            "failure_code": attempt["failure_code"],
            "billed_to": attempt["billable_end"],
            "cost_so_far_micros": cost_so_far,
            "credit_micros": credit,
            "credit_tx_id": tx_id,
            "credit_withheld": withheld,
            "credit_hours": terms.failure_credit_hours,
            "config_version": config_version,
            "credit_limit": credits_per_window(),
            "credit_window_days": credit_window_days(),
            "gpu_model": quote.get("gpu_model") or spec.get("gpu_model"),
            "num_gpus": int(quote.get("num_gpus") or 1),
            "whole_machine": bool(quote.get("whole_machine")),
            "recorded_at": stamp,
            "relaunch": {
                "state": STARTING if automatic else OFFERED,
                "automatic": automatic,
                "offer_seconds": window,
                "expires_at": stamp + window,
                "job_id": None,
            },
        }
        record["message"] = renter_message(record)
        conn.execute(
            "UPDATE jobs SET payload = COALESCE(payload, '{}'::jsonb) || %s::jsonb, "
            "version = version + 1, updated_at = clock_timestamp() WHERE job_id = %s",
            (Jsonb({"host_failure": record}), job["job_id"]),
        )
        line = renter_message(record, include_cause=cause not in _ANNOUNCED_CAUSES)
        return record, _write_log(conn, str(job["job_id"]), "warning", line)

    result = run_transaction(remedy, what="host_failure_remedy")
    if result is None:
        return None
    record, (ts, level, line) = result
    job_id = _job_of(attempt_id)
    _announce(job_id, ts, level, line)
    if record["relaunch"]["automatic"] and job_id:
        try:
            start_relaunch(job_id, automatic=True)
        except RelaunchRefused:
            pass
    if job_id:
        # After the relaunch, so the notice says whether a new rental is starting.
        from rental_notices import tell_renter_of_host_failure

        tell_renter_of_host_failure(job_id)
    return record


def _attempt_owner(attempt_id: str) -> str | None:
    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        row = conn.execute(
            """SELECT COALESCE(j.spec->>'owner_id', j.spec->>'owner')
                 FROM job_attempts a JOIN jobs j ON j.job_id = a.job_id
                WHERE a.attempt_id = %s""",
            (attempt_id,),
        ).fetchone()
    owner = row[0] if row is not None and not isinstance(row, dict) else None
    if isinstance(row, dict):
        owner = next(iter(row.values()))
    return str(owner) if owner else None


def _job_of(attempt_id: str) -> str:
    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        # The pool's row factory decides tuple or dict at run time.
        row: Any = conn.execute(
            "SELECT job_id FROM job_attempts WHERE attempt_id = %s", (attempt_id,)
        ).fetchone()
    if row is None:
        return ""
    return str(row["job_id"] if isinstance(row, dict) else row[0])


def _earlier_meters_micros(conn, job_id: str, attempt_id: str) -> int:
    """What the rental's earlier attempts billed (a stop and start, a restart)."""
    row = conn.execute(
        """SELECT COALESCE(SUM(total_cost_micros), 0)::bigint FROM usage_meters
            WHERE job_id = %s AND attempt_id IS DISTINCT FROM %s""",
        (job_id, attempt_id),
    ).fetchone()
    return int((row[0] if not isinstance(row, dict) else next(iter(row.values()))) or 0)


def _post_failure_credit(
    conn,
    owner: str,
    amount: int,
    *,
    attempt_id: str,
    job_id: str,
    now: float | None,
    hours: int,
) -> tuple[int, str | None, str | None]:
    """Post the failure credit as platform credit: (amount credited, why withheld, tx id).

    The wallet row is locked first, so two failures of one customer settling at
    once cannot both pass the limit. The credit is keyed by the attempt, so a
    retried sweep finds the same transaction instead of writing a second.
    """
    from billing import double_entry

    if amount <= 0:
        return 0, None, None
    key = f"{CREDIT_KEY_PREFIX}{attempt_id}"
    stamp = time.time() if now is None else now
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT 1 FROM wallets WHERE customer_id = %s FOR UPDATE", (owner,))
        prior = cur.execute(
            "SELECT tx_id, amount_micros FROM ledger_transactions WHERE idempotency_key = %s",
            (key,),
        ).fetchone()
        if prior is not None:
            return int(prior["amount_micros"]), None, str(prior["tx_id"])
        recent = cur.execute(
            """SELECT count(*) AS n FROM ledger_transactions
                WHERE customer_id = %s AND tx_type = 'credit'
                  AND idempotency_key LIKE %s AND created_at > %s""",
            (owner, CREDIT_KEY_PREFIX + "%", stamp - credit_window_days() * 86_400),
        ).fetchone()
    if int(recent["n"]) >= credits_per_window():
        return 0, "limit_reached", None
    posted = double_entry.post_credit(
        conn,
        owner,
        amount,
        kind="platform",
        description=(
            f"Host failure credit: {hours} hour{'' if hours == 1 else 's'} of rental "
            f"{job_id}, capped at its cost"
        ),
        idempotency_key=key,
        job_id=job_id,
        now=stamp,
    )
    return amount, None, posted.tx_id


def _write_log(conn, job_id: str, level: str, line: str) -> tuple[float, str, str]:
    row = conn.execute(
        "INSERT INTO job_logs (job_id, ts, level, line) "
        "VALUES (%s, EXTRACT(EPOCH FROM clock_timestamp()), %s, %s) RETURNING ts",
        (job_id, level, line),
    ).fetchone()
    ts = row["ts"] if isinstance(row, dict) else row[0]
    return float(ts), level, line


def _announce(job_id: str, ts: float, level: str, line: str) -> None:
    """Tell open log viewers about a committed line. Best effort, never raises."""
    if not job_id:
        return
    try:
        from db import emit_event

        emit_event(
            "job_log",
            {"job_id": job_id, "timestamp": ts, "line": line, "message": line, "level": level},
        )
    except Exception:
        log.debug("host failure log push skipped", exc_info=True)


# ── The relaunch ────────────────────────────────────────────────────


class RelaunchRefused(Exception):
    """The relaunch cannot start; ``code`` says why and ``status`` is its HTTP status."""

    def __init__(self, code: str, message: str, *, status: int = 409):
        super().__init__(message)
        self.code = code
        self.status = status


def relaunch_job_id(failed_job_id: str, attempt_id: str) -> str:
    """One stable id per failed attempt, so a retried relaunch creates one rental.

    Hex from the first character, like every launch id: the worker and the SSH
    gateway read an interactive instance's port from its first four characters.
    """
    return hashlib.sha256(f"relaunch:{failed_job_id}:{attempt_id}".encode()).hexdigest()[:12]


def relaunch_quote(
    original: dict[str, Any],
    *,
    max_rate_micros: int | None = None,
    gpu_type_id: int | None = None,
    min_vram_gb: float | None = None,
) -> dict[str, Any]:
    """The quote a relaunch is admitted at, capped by its failed attempt's rate.

    The same GPU model, variant, GPU count and shape as the rental that failed,
    quoted from today's book. The relaunch keeps the lowest of the original,
    actual failed-attempt and today's rates, so placement can only lower it.

    The variant is the original's: a book quote names its GPU type, and the
    launch spec's type (``gpu_type_id``) covers a quote that predates type
    binding. Without either, a legacy quote is resolved by the launch's
    VRAM requirement (``min_vram_gb``), never by silently falling back to
    the model's default variant — a high-frequency rental must not come
    back as the standard-frequency one.
    """
    from money import micros_to_cad
    from rate_quote import quote_rate

    type_id = original.get("gpu_type_id") or gpu_type_id
    if type_id is not None:
        today = quote_rate(
            str(original["gpu_model"]),
            str(original.get("mode") or "on_demand"),
            num_gpus=int(original["num_gpus"]),
            gpu_type_id=int(type_id),
            whole_machine=bool(original.get("whole_machine")),
        )
    elif original.get("vram_gb") is not None or original.get("form_factor"):
        today = quote_rate(
            str(original["gpu_model"]),
            str(original.get("mode") or "on_demand"),
            num_gpus=int(original["num_gpus"]),
            vram_gb=original.get("vram_gb"),
            form_factor=original.get("form_factor"),
            whole_machine=bool(original.get("whole_machine")),
        )
    else:
        today = quote_rate(
            str(original["gpu_model"]),
            str(original.get("mode") or "on_demand"),
            num_gpus=int(original["num_gpus"]),
            min_vram_gb=min_vram_gb,
            whole_machine=bool(original.get("whole_machine")),
        )
    ceilings = [int(original["unit_amount_micros"]), int(today["unit_amount_micros"])]
    if max_rate_micros is not None:
        ceilings.append(int(max_rate_micros))
    unit = min(ceilings)
    total = unit * int(today["num_gpus"])
    return {
        **today,
        "unit_amount_micros": unit,
        "max_rate_micros": unit,
        "rate_per_gpu_cad": micros_to_cad(unit),
        "total_rate_micros": total,
        "total_per_hour_cad": micros_to_cad(total),
    }


def start_relaunch(
    failed_job_id: str,
    *,
    automatic: bool,
    image_principals: list[str] | None = None,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Create the front-of-the-line rental for a host failure; idempotent.

    ``automatic`` is the opted-in path the sweep takes; otherwise the renter
    confirmed the offer. Returns ``{"job_id": ..., "replayed": bool}``, or None
    when an automatic relaunch has nothing to do. Raises
    :class:`RelaunchRefused` when there is no live offer or the launch is
    refused (funding, rate, scheduling); an automatic relaunch that is refused
    becomes an offer the renter can still take.
    """
    from control_plane.db import control_plane_transaction
    from rate_quote import FundingRequired, RateUnavailable, SchedulingUnavailable

    stamp = time.time() if now is None else now
    refusal: RelaunchRefused | None = None
    line: tuple[float, str, str] | None = None
    new_job_id = ""
    with control_plane_transaction() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            job = cur.execute(
                "SELECT job_id, spec, payload FROM jobs WHERE job_id = %s FOR UPDATE",
                (failed_job_id,),
            ).fetchone()
        record = ((job or {}).get("payload") or {}).get("host_failure")
        if job is None or not isinstance(record, dict):
            raise RelaunchRefused(
                "no_relaunch_offer", "This instance has no relaunch offer.", status=404
            )
        relaunch = dict(record.get("relaunch") or {})
        if relaunch.get("job_id"):
            return {"job_id": relaunch["job_id"], "replayed": True}
        state = relaunch.get("state")
        if automatic and state != STARTING:
            return None
        if state not in (OFFERED, STARTING):
            raise RelaunchRefused(
                "no_relaunch_offer", "This instance has no relaunch offer.", status=404
            )
        if float(relaunch.get("expires_at") or 0) <= stamp:
            # Stored here and refused after the commit: raising inside the
            # transaction would roll the expiry back.
            _store_relaunch(conn, failed_job_id, record, {**relaunch, "state": EXPIRED})
            refusal = RelaunchRefused(
                "relaunch_offer_expired",
                "The offer to relaunch at the front of the line has expired.",
            )
        else:
            spec = job["spec"] or {}
            new_job_id = relaunch_job_id(failed_job_id, str(record["attempt_id"]))
            try:
                from control_plane.attempt_billing import attempt_rate_snapshot

                hourly_rate, billed_gpu_count = attempt_rate_snapshot(
                    conn, str(record["attempt_id"])
                )
                _submit_relaunch(
                    spec,
                    job_id=new_job_id,
                    failed_job_id=failed_job_id,
                    failed_host_id=str(record.get("host_id") or ""),
                    max_rate_micros=hourly_rate // billed_gpu_count,
                    image_principals=image_principals,
                )
            except (
                FundingRequired,
                RateUnavailable,
                SchedulingUnavailable,
                ValueError,
                PermissionError,
            ) as exc:
                if automatic:
                    offered = {**relaunch, "state": OFFERED, "error": _refusal_text(exc)}
                    _store_relaunch(conn, failed_job_id, record, offered)
                    line = _write_log(
                        conn,
                        failed_job_id,
                        "warning",
                        renter_message({**record, "relaunch": offered}, include_cause=False),
                    )
                refusal = RelaunchRefused(
                    "relaunch_refused",
                    _refusal_text(exc),
                    status=402 if isinstance(exc, FundingRequired) else 409,
                )
            else:
                started = {
                    **relaunch,
                    "state": STARTED,
                    "job_id": new_job_id,
                    "started_at": stamp,
                    "error": None,
                }
                _store_relaunch(conn, failed_job_id, record, started)
                line = _write_log(
                    conn,
                    failed_job_id,
                    "info",
                    f"A new {record.get('gpu_model') or 'GPU'} rental, {new_job_id}, was created "
                    "at the front of the line, on another machine.",
                )
    if line is not None:
        _announce(failed_job_id, *line)
    if refusal is not None:
        raise refusal
    return {"job_id": new_job_id, "replayed": False}


def _refusal_text(exc: Exception) -> str:
    text = str(exc).strip() or "the launch was refused."
    return text if text.endswith(".") else f"{text}."


def _store_relaunch(conn, job_id: str, record: dict[str, Any], relaunch: dict[str, Any]) -> None:
    updated = {**record, "relaunch": relaunch}
    updated["message"] = renter_message(updated)
    conn.execute(
        "UPDATE jobs SET payload = COALESCE(payload, '{}'::jsonb) || %s::jsonb, "
        "version = version + 1, updated_at = clock_timestamp() WHERE job_id = %s",
        (Jsonb({"host_failure": updated}), job_id),
    )


def _submit_relaunch(
    spec: dict[str, Any],
    *,
    job_id: str,
    failed_job_id: str,
    failed_host_id: str,
    max_rate_micros: int | None = None,
    image_principals: list[str] | None,
):
    """The failed rental's own launch terms, through the one job-creation authority.

    Everything the renter approved is kept: image, command, GPU model and
    count, shape, storage, spending limit and the restart choice. Not kept:
    a pin to the failed machine or one of its GPUs, and the price, which is
    capped by the original, failed-attempt and today's rates
    (:func:`relaunch_quote`).
    """
    from scheduler import submit_job

    launch = spec.get("launch_spec") or {}
    admission = spec.get("admission_request") or {}
    owner = str(spec.get("owner_id") or spec.get("owner") or admission.get("owner") or "")
    quote = relaunch_quote(
        spec["service_tier_quote"],
        max_rate_micros=max_rate_micros,
        gpu_type_id=launch.get("gpu_type_id"),
        min_vram_gb=float(launch.get("vram_needed_gb") or 0) or None,
    )
    return submit_job(
        launch.get("name"),
        float(launch.get("vram_needed_gb") or 0),
        0,
        num_gpus=int(launch.get("num_gpus") or 1),
        gpu_model=launch.get("gpu_model") or quote["gpu_model"],
        nfs_server=launch.get("nfs_server") or None,
        nfs_path=launch.get("nfs_path") or None,
        nfs_mount_point=launch.get("nfs_mount_point") or None,
        image=launch.get("image") or None,
        interactive=bool(launch.get("interactive", True)),
        command=launch.get("command") or None,
        ssh_port=int(launch.get("ssh_port") or 22),
        owner=owner,
        image_principals=image_principals,
        volume_ids=list(launch.get("volume_ids") or []),
        encrypted_workspace=bool(launch.get("encrypted_workspace", False)),
        init_script=launch.get("init_script") or None,
        git_repo=launch.get("git_repo") or None,
        auto_launch=list(launch.get("auto_launch") or []),
        exposed_ports=list(launch.get("exposed_ports") or []),
        source_template_id=launch.get("template_image_id") or None,
        launch_template_id=admission.get("launch_template_id") or None,
        pricing_mode=launch.get("pricing_mode") or "on_demand",
        region=launch.get("region") or "",
        placement_preference=admission.get("placement_preference") or None,
        max_rate_micros=quote["max_rate_micros"],
        whole_machine=bool(launch.get("whole_machine")),
        max_spend_micros=launch.get("max_spend_micros") or None,
        restart_elsewhere_on_host_failure=launch.get("restart_elsewhere_on_host_failure") is True,
        relaunch_after_host_failure={"job_id": failed_job_id, "host_id": failed_host_id},
        frozen_quote=quote,
        job_id=job_id,
    )
