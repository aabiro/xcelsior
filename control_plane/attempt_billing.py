"""Normal fenced-attempt metering, independent of report-only repair policy."""

from __future__ import annotations

import logging
import math
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

log = logging.getLogger("xcelsior")


def billable_end_sql(attempt: str = "a") -> str:
    """Epoch seconds a terminal attempt bills to, as SQL over attempt alias ``attempt``.

    A lost or fenced attempt ended as its host's failure: the host stopped
    renewing its lease, or the run ended as the host's failure while it still
    answered (``leases.end_attempt_as_host_failure``). The definitive billing
    rules (What can go wrong, point 4): billing stops at the last heartbeat
    the platform received, by the platform's clock. For a host that went
    silent (``lease_renewal_timeout``) that heartbeat is its last lease
    renewal (``placement_leases.last_renewed_at``, stamped by the database
    when the renewal arrived), never the expiry the renewal granted and never
    the moment a sweep noticed. A host that still answered was last heard at
    ``ended_at``, when its report arrived; any other lost or fenced attempt
    stops no later than its lease expiry. Periodic billing, the final slice,
    the meter and serverless execution all stop there. Every other status
    bills to ``ended_at``, which is when the platform received the report that
    ended it. Automatic Resume pauses inside the window are never billed
    (``billable_attempt_seconds``). NULL while the attempt has not ended.
    """
    if not attempt.isidentifier():
        raise ValueError("attempt alias must be an SQL identifier")
    a = attempt
    return f"""EXTRACT(EPOCH FROM CASE
        WHEN {a}.ended_at IS NOT NULL AND {a}.status IN ('lost','fenced') THEN
            GREATEST({a}.started_at, LEAST({a}.ended_at, COALESCE((
                SELECT CASE WHEN {a}.failure_code = 'lease_renewal_timeout'
                            THEN LEAST(max(pl.last_renewed_at), max(pl.expires_at))
                            ELSE max(pl.expires_at) END
                  FROM placement_leases pl
                 WHERE pl.attempt_id={a}.attempt_id AND pl.job_id={a}.job_id
                   AND pl.host_id={a}.host_id AND pl.fencing_token={a}.fencing_token
            ), {a}.ended_at)))
        ELSE {a}.ended_at END)::float8"""


def billable_attempt_seconds(
    pause_windows: Any, started: float, ended: float, suspend_windows: Any = None
) -> float:
    """Seconds an attempt bills between ``started`` and ``ended``, pauses and suspends taken out.

    The one authority for that number: the meter (``settle_attempt_meter``),
    periodic billing and the spending limit (``_gpu_attempt_owed``) and the live
    estimate on the instance response all read it, because provider settlement
    refuses a job whose charges and meter differ by a single micro.

    ``pause_windows`` is the attempt's own ``job_attempts.pause_windows`` and
    ``suspend_windows`` its ``job_attempts.suspend_windows``, both written only
    by the control plane from its own clock (``automatic_resume.record_pause_windows``
    and :func:`record_suspend_windows`). Each window is clamped to
    ``[started, ended]``, an open window ends at ``ended``, and overlapping
    windows are merged first so no second is taken out twice. With no windows
    this is exactly ``ended - started``. Never below zero.
    """
    from control_plane.automatic_resume import stored_pause_windows

    elapsed = ended - started
    windows = stored_pause_windows(pause_windows) + stored_pause_windows(suspend_windows)
    if not windows:
        return elapsed if elapsed > 0 else 0.0
    spans = sorted(
        (max(start or 0.0, started), min(ended if end is None else end, ended))
        for start, end in windows
    )
    paused = 0.0
    merged_start: float | None = None
    merged_end = 0.0
    for low, high in spans:
        if high <= low:
            continue
        if merged_start is None or low > merged_end:
            if merged_start is not None:
                paused += merged_end - merged_start
            merged_start, merged_end = low, high
        else:
            merged_end = max(merged_end, high)
    if merged_start is not None:
        paused += merged_end - merged_start
    billable = elapsed - paused
    return billable if billable > 0 else 0.0


def record_suspend_windows(stored: Any, suspended: bool, now: float) -> list[list[float | None]]:
    """The attempt's resource-abuse suspend windows after a report, timed by the control plane.

    The definitive billing rules (What can go wrong, Decided December 13): a
    resource-abuse suspend is the same family as a host failure, so billing
    covers the seconds before the suspend and never the suspended gap. A window
    opens at ``now`` (the control plane's clock) when a report first shows the
    container suspended, and closes at ``now`` when one first shows it is not.
    The host's own ``suspended_at`` and ``resumed_at`` are never used: a
    backdated window would reach into seconds a wallet slice already charged,
    and billing refuses an attempt that owes less than it paid. A run that is
    resumed bills again from the resume; one terminated while suspended bills
    nothing after the suspend, because an open window ends where the attempt
    does. Every suspend opens a window, however many there were before: no
    suspended second is ever billed.
    """
    from control_plane.automatic_resume import stored_pause_windows

    windows = stored_pause_windows(stored)
    open_now = bool(windows) and windows[-1][1] is None
    if suspended and not open_now:
        windows.append([now, None])
    elif open_now and not suspended:
        opened = windows[-1][0] or now  # a start is always set; the "or" is for the checker
        windows[-1] = [opened, max(now, opened)]
    return windows


def sync_serverless_meter(conn, meter_id: str, *, ended: float | None = None) -> dict | None:
    """Make a serverless worker's usage meter say what its customer was charged.

    The serverless biller (``serverless.metering``) charges from the worker's
    allocation, model download and load included, because the provider's GPU
    was held from then, at the endpoint's admitted price, blended with token
    cost and capped by the endpoint's budget. Until 2026-12-08 the meter was
    priced like a VM's instead: from the attempt's running report (after the
    health check passed) at the host's list rate. The two never agreed, and
    provider settlement, which pays only when a job's meter equals its wallet
    charges, refused every serverless job (b27ea01e: $0.0728 charged, $0.0012
    metered). Every reader of ``usage_meters`` showed the smaller number.

    So the meter takes its window from the worker's allocation and its total
    from the slices that stand charged. A slice refunded because the run
    failed on the platform's side (``status='refunded'``) leaves the total,
    as it leaves the customer's invoice: such a run is then never paid out,
    because its meter no longer equals the wallet's gross charge rows.

    ``ended`` closes an open meter at the attempt's billable end; a closed
    meter keeps its window and takes the current total, because the last slice
    is charged after the attempt ends. A worker with no allocation time cannot
    be charged (``require_execution_quote``); its meter keeps its own start and
    totals nothing, rather than failing the attempt's terminal transaction.
    The row is locked before the slices are summed, in a separate statement,
    so a slice committed while this waited for the lock is counted.

    Returns the updated row, or None when ``meter_id`` is not a serverless
    worker's meter (the caller prices it from the attempt as before).
    """
    with conn.cursor(row_factory=dict_row) as cur:
        meter = cur.execute(
            """SELECT m.meter_id, m.job_id, m.started_at, m.completed_at, w.allocated_at,
                      w.gpu_count,
                      (j.spec->'serverless_billing_quote'->>'rate_per_gpu_micros')::bigint
                          AS rate_micros
                 FROM usage_meters m
                 JOIN jobs j ON j.job_id = m.job_id
                 JOIN serverless_workers w ON w.scheduler_job_id = m.job_id
                      AND w.attempt_id::text = m.attempt_id AND w.host_id = m.host_id
                WHERE m.meter_id = %s AND j.spec->>'job_type' = 'serverless_worker'
                  FOR UPDATE OF m""",
            (meter_id,),
        ).fetchone()
        if meter is None:
            return None
        started = float(meter["allocated_at"] or 0)
        if not math.isfinite(started) or started <= 0:
            started = float(meter["started_at"] or 0)
        charged = cur.execute(
            """SELECT COALESCE(SUM(amount_micros), 0)::bigint AS micros FROM billing_cycles
                WHERE job_id = %s AND resource_type = 'serverless_gpu'
                  AND status = 'charged'""",
            (meter["job_id"],),
        ).fetchone()["micros"]
        gpus = int(meter["gpu_count"] or 1)
        completed = meter["completed_at"] if (meter["completed_at"] or 0) > 0 else ended
        duration = None if completed is None else round(max(0.0, float(completed) - started), 2)
        return cur.execute(
            """UPDATE usage_meters
                  SET started_at = %s, completed_at = COALESCE(%s, completed_at),
                      duration_sec = COALESCE(%s, duration_sec),
                      gpu_seconds = COALESCE(%s, gpu_seconds),
                      base_rate_per_hour = %s, total_cost_micros = %s
                WHERE meter_id = %s RETURNING *""",
            (
                started,
                completed,
                duration,
                None if duration is None else round(duration * gpus, 2),
                (meter["rate_micros"] or 0) * gpus / 1_000_000,
                int(charged),
                meter_id,
            ),
        ).fetchone()


def bound_billing_inputs(spec, spec_hash, attempt_hash, quote, host_id):
    """Recover only native admission and the quote captured with its attempt."""
    from control_plane.job_specs import validate_execution_spec
    from billing import resolve_job_pricing_mode

    spec = dict(validate_execution_spec(spec, spec_hash, require_admission=True))
    if not attempt_hash or attempt_hash != spec_hash or not isinstance(quote, dict):
        raise ValueError("billing admission/attempt quote is missing or mismatched")
    owner = spec.get("owner_id") or spec.get("owner")
    mode = resolve_job_pricing_mode(spec)
    count = spec.get("num_gpus", 1)
    if (
        not owner
        or quote.get("owner") != owner
        or quote.get("pricing_mode") != mode
        or type(count) is not int
        or count < 1
        or quote.get("num_gpus") != count
    ):
        raise ValueError("billing quote does not match admitted identity or resources")
    host = quote.get("host")
    if not isinstance(host, dict) or host.get("host_id") != host_id:
        raise ValueError("billing quote does not match the attempt host")
    if spec.get("service_tier_quote") != quote.get("service_tier_quote"):
        raise ValueError("attempt pricing differs from its immutable admission")
    if spec.get("service_tier_quote") and spec["service_tier_quote"].get("num_gpus") != count:
        raise ValueError("paid quote differs from admitted GPU count")
    _require_within_ceiling(spec, _frozen_rate(spec))
    return {
        **spec,
        "owner": owner,
        "pricing_mode": mode,
        "num_gpus": count,
    }, dict(host)


def _frozen_rate(job: dict) -> int:
    """The per-GPU hourly rate (micros) the job is billed, from its own frozen quote.

    A launch's quote is its GPU's published rate; a serverless worker's is the
    rate its endpoint admitted. Neither reads the host: every host of a GPU
    model has the same published rate, and nothing a host sends changes it. A
    job with neither is refused, and the refusal is logged.
    """
    from rate_quote import UnquotedJob, frozen_rate_micros

    try:
        return frozen_rate_micros(job)[0]
    except UnquotedJob as exc:
        log.error("Billing refused: %s", exc)
        raise


def _require_within_ceiling(job: dict, per_gpu_micros: int) -> None:
    """The ceiling is the per-GPU rate the customer approved.

    Placement compares one GPU's price to it, and the charge multiplies by the
    GPU count afterwards.
    """
    from money import cad_to_micros

    ceiling = job.get("max_price_per_hour")
    if ceiling is not None and float(ceiling) > 0 and per_gpu_micros > cad_to_micros(ceiling):
        raise ValueError("the frozen quote exceeds the approved price ceiling")


def capture_billing_snapshot(payload: dict, owner_id: str | None, host: dict) -> dict | None:
    """Freeze the server-selected owner and the host under reservation locks.

    The rate is not copied: every reader takes it from the job's own frozen
    quote, which the admitted spec holds and the spec hash binds.
    """
    from billing import resolve_job_pricing_mode

    owner = owner_id or payload.get("owner")
    if not owner:
        # Historical/internal proof rows have no billable identity. Do not
        # manufacture an owner or charge; their evidence remains reportable.
        return None
    if owner_id and payload.get("owner") and payload["owner"] != owner_id:
        raise ValueError("job owner does not match its authoritative owner")
    mode = resolve_job_pricing_mode(payload)
    per_gpu = _frozen_rate(payload)
    count = payload.get("num_gpus", 1)
    if type(count) is not int or count < 1:
        raise ValueError("billable placement requires a positive GPU count")
    rate_quote = payload.get("service_tier_quote")
    if rate_quote:
        if rate_quote["num_gpus"] != count:
            raise ValueError("GPU count differs from the funded rate quote")
        if rate_quote.get("gpu_model") != host.get("gpu_model"):
            from host_metadata import normalize_gpu_model

            if normalize_gpu_model(rate_quote.get("gpu_model")) != normalize_gpu_model(
                host.get("gpu_model", "")
            ):
                raise ValueError("Host GPU differs from the approved rate quote")
    _require_within_ceiling(payload, per_gpu)
    frozen = {
        key: value
        for key, value in host.items()
        if value is not None
        and key in ("host_id", "gpu_model", "compute_score", "country", "province")
    }
    return {
        "owner": str(owner),
        "pricing_mode": mode,
        "num_gpus": count,
        "service_tier_quote": dict(rate_quote) if rate_quote else None,
        "host": frozen,
    }


#: The write-once rate columns of ``job_attempts`` (migration 213), then the
#: switch and ladder level the take was decided with (migration 221). An
#: INSERT names them in this order; :func:`snapshot_rates` returns one value
#: for each.
RATE_SNAPSHOT_COLUMNS = (
    "billed_gpu_count",
    "max_rate_micros",
    "customer_rate_micros",
    "list_rate_micros",
    "host_rate_micros",
    "payout_topup_micros",
    "take_rate_bp",
    "price_book_version",
    "take_ladder_on",
    "take_level",
)


def host_rate_micros(list_rate_micros: int, take_rate_bp: int) -> int:
    """The host's rate per GPU-hour: the list rate less the take rate, rounded down."""
    if type(list_rate_micros) is not int or type(take_rate_bp) is not int:
        raise ValueError("a host rate needs an integer list rate and take rate")
    if list_rate_micros <= 0 or not 0 <= take_rate_bp < 10_000:
        raise ValueError("a host rate needs a positive list rate and a take rate under 100%")
    return list_rate_micros * (10_000 - take_rate_bp) // 10_000


def pin_live_book(conn) -> None:
    """Hold the live price book for the rest of ``conn``'s transaction.

    A placement reads the take through the config in force and then the
    book's row, in separate statements. ``FOR SHARE`` on the pointer makes a
    publish (``price_book.publish_slot``, which locks it ``FOR UPDATE``) wait
    for the placement, or the placement wait for the publish, so a run never
    pairs one book's rate with another book's take. Placements share the
    lock and do not wait for each other. With no connection (a caller that
    prices outside a placement) there is no transaction to hold it in.
    """
    if conn is None:
        return
    conn.execute("SELECT book_version FROM live_price_book FOR SHARE")


def placement_take(conn, billing_snapshot: dict | None):
    """The take of a run being placed now: ``take_rate.take_for`` for its machine's owner.

    The owner is the account the placed host names (``hosts.owner_user_id``),
    read in ``conn``, under the config in force. Called once per placement;
    the result is frozen onto the run.
    """
    import time

    from take_rate import take_for, terms_in_force

    host_id = ((billing_snapshot or {}).get("host") or {}).get("host_id")

    def read(c):
        owner = None
        if host_id:
            row = c.execute(
                "SELECT owner_user_id FROM hosts WHERE host_id = %s", (str(host_id),)
            ).fetchone()
            if row is not None:
                owner = row["owner_user_id"] if isinstance(row, dict) else row[0]
        return take_for(c, owner, terms_in_force(c), time.time())

    if conn is not None:
        return read(conn)
    from db import pg_connection

    with pg_connection() as own:
        return read(own)


def snapshot_rates(conn, billing_snapshot: dict | None, payload: dict) -> dict[str, Any]:
    """The :data:`RATE_SNAPSHOT_COLUMNS` of an attempt being placed, read in ``conn``.

    The definitive billing rules, "Data model and billing rules" 2 and 3: the
    rates are written once, in the transaction that places the rental, at the
    lower of the rate the customer was quoted and that moment's rate in the
    live book. The list rate is the book's rate before any deal; the host rate
    is it less the run's take, rounded down, and the book's payout top-up for
    that row goes with it. The take is decided once, here, for the placed
    machine's owner (:func:`placement_take`), and frozen with the switch and
    the ladder level it was decided with. A launch whose GPU type has no rate
    in the live book cannot be placed (``ValueError``).

    A serverless worker is billed the rate its endpoint admitted per GPU, which
    is not read from the book; its host is still paid the book's payout for
    the selected GPU, top-up included. An attempt with no billable owner has
    no rates.
    """
    if billing_snapshot is None:
        return dict.fromkeys(RATE_SNAPSHOT_COLUMNS)
    from rate_quote import frozen_rate_micros, validate_quote

    pin_live_book(conn)
    placed = placement_take(conn, billing_snapshot)
    take = placed.take_rate_bp
    frozen_take = {"take_ladder_on": placed.ladder_on, "take_level": placed.level}
    quote = payload.get("service_tier_quote")
    if not quote:
        shown, total = frozen_rate_micros(payload)
        rates: dict[str, Any] = {
            "billed_gpu_count": total // shown,
            "max_rate_micros": shown,
            "customer_rate_micros": shown,
            "list_rate_micros": shown,
            "host_rate_micros": host_rate_micros(shown, take),
            "payout_topup_micros": 0,
            "take_rate_bp": take,
            "price_book_version": None,
            **frozen_take,
        }
        # The customer rate stays the endpoint's own, but the host is paid
        # the book's payout for the selected GPU, top-up included: snapshot
        # that independently, the way the fleet's floor views read it.
        # Deriving the host rate from the customer quote drops the top-up,
        # so a floor the fleet passes could refuse the placement.
        host = (billing_snapshot or {}).get("host") or {}
        model = host.get("gpu_model") or payload.get("gpu_model")
        if model:
            from rate_quote import RateUnavailable, gpu_rate

            try:
                book_rate = gpu_rate(str(model), conn=conn)
            except RateUnavailable:
                book_rate = None
            if book_rate is not None:
                row = conn.execute(
                    """SELECT r.payout_topup_micros FROM live_price_book l
                         JOIN price_rows r ON r.book_version = l.book_version
                        WHERE r.gpu_type_id = %s AND r.tier = %s""",
                    (book_rate["gpu_type_id"], book_rate["tier"]),
                ).fetchone()
                if row is not None:
                    topup = int(row["payout_topup_micros"] if isinstance(row, dict) else row[0])
                    listed = int(book_rate["unit_amount_micros"])
                    rates.update(
                        list_rate_micros=listed,
                        host_rate_micros=host_rate_micros(listed, take),
                        payout_topup_micros=topup,
                        price_book_version=int(book_rate["price_book_version"]),
                    )
        return rates
    validate_quote(quote)
    if quote.get("policy_version") == "rate-quote-v1":
        # A quote from before the price book (a run restarted inside its rate
        # lock keeps it). Its rate is the list rate it was sold at, and the
        # host earns that less the take rate, as from a book row: the old
        # charge x (1 - cut) split is deleted (Phase 6), so a run placed
        # without a host rate would earn nothing.
        unit = int(quote["unit_amount_micros"])
        count = int(quote["num_gpus"])
        return {
            "billed_gpu_count": count,
            "max_rate_micros": unit,
            "customer_rate_micros": unit,
            "list_rate_micros": unit,
            "host_rate_micros": host_rate_micros(unit, take),
            "payout_topup_micros": 0,
            "take_rate_bp": take,
            "price_book_version": None,
            **frozen_take,
        }
    today = conn.execute(
        """SELECT r.list_rate_micros, r.payout_topup_micros, l.book_version
             FROM live_price_book l
             JOIN price_rows r ON r.book_version = l.book_version
            WHERE r.gpu_type_id = %s AND r.tier = %s""",
        (quote["gpu_type_id"], quote["tier"]),
    ).fetchone()
    if today is None:
        raise ValueError("today's price book has no rate for this launch's GPU type")
    listed, topup, book = (
        (today["list_rate_micros"], today["payout_topup_micros"], today["book_version"])
        if isinstance(today, dict)
        else today
    )
    return {
        "billed_gpu_count": int(quote["num_gpus"]),
        "max_rate_micros": int(quote["max_rate_micros"]),
        "customer_rate_micros": min(int(quote["unit_amount_micros"]), int(listed)),
        "list_rate_micros": int(listed),
        "host_rate_micros": host_rate_micros(int(listed), take),
        "payout_topup_micros": int(topup),
        "take_rate_bp": take,
        "price_book_version": int(book),
        **frozen_take,
    }


def attempt_hourly_micros(customer_rate_micros: Any, billed_gpu_count: Any) -> int:
    """What one attempt is billed per hour: its own customer rate times its GPU count.

    The one rate billing reads (the definitive billing rules, "Data model and
    billing rules" 1): the attempt's write-once snapshot columns, never a
    quote, a catalog or the price book. An attempt without them is refused
    (``rate_quote.UnquotedJob``), never billed at a guess.
    """
    from rate_quote import UnquotedJob

    if (
        type(customer_rate_micros) is not int
        or type(billed_gpu_count) is not int
        or customer_rate_micros <= 0
        or billed_gpu_count < 1
    ):
        raise UnquotedJob("the attempt has no rate snapshot, so nothing may bill it")
    return customer_rate_micros * billed_gpu_count


def attempt_rate_snapshot(conn, attempt_id: str | None) -> tuple[int, int]:
    """``(hourly_micros, billed_gpu_count)`` read from the attempt's own row.

    Every meter, slice and settlement reads the rate this way, in its own
    transaction: the write-once columns migration 213 added, never a quote, a
    catalog or a value handed in by the caller. A job with no attempt, or an
    attempt without a snapshot, raises ``rate_quote.UnquotedJob``.
    """
    from rate_quote import UnquotedJob

    if not attempt_id:
        raise UnquotedJob("a meter needs the attempt that holds its rates")
    row = conn.execute(
        "SELECT customer_rate_micros, billed_gpu_count FROM job_attempts WHERE attempt_id = %s",
        (attempt_id,),
    ).fetchone()
    if row is None:
        raise UnquotedJob(f"attempt {attempt_id} does not exist, so nothing may bill it")
    rate, count = (
        (row["customer_rate_micros"], row["billed_gpu_count"]) if isinstance(row, dict) else row
    )
    return attempt_hourly_micros(rate, count), count


def sync_attempt_billing(
    conn,
    attempt_id: str,
    *,
    released_hold_id: str | None = None,
    bind_release: bool = False,
) -> None:
    """Use bound server timestamps and the captured rate in the status transaction.

    Existing historical attempts without a quote are never retroactively billed.
    Previously opened meters may still settle from their own captured evidence.

    ``bind_release`` settles one fenced attempt after its lease transaction has
    committed. It releases only ``released_hold_id`` and writes job clock fields
    only while that job is still the closed attempt. A newer placement keeps
    its own hold and clock.
    """
    from billing import get_billing_engine, settle_attempt_meter
    from rate_quote import UnquotedJob

    with conn.cursor(row_factory=dict_row) as cur:
        attempt = cur.execute(
            """SELECT a.job_id,a.host_id,a.status,a.placement_explanation,
                      j.spec AS payload,j.spec_hash AS job_spec_hash,a.spec_hash AS attempt_hash,
                      EXTRACT(EPOCH FROM a.started_at)::float8 AS started,
                      EXTRACT(EPOCH FROM a.ended_at)::float8 AS ended
                 FROM job_attempts a JOIN jobs j ON j.job_id=a.job_id
                WHERE a.attempt_id=%s""",
            (attempt_id,),
        ).fetchone()
        if attempt is None:
            raise ValueError("metering attempt vanished from the status transaction")
        metadata: dict[str, Any] = {}
        if attempt["started"] is not None:
            metadata["started_at"] = attempt["started"]
        if attempt["ended"] is not None:
            metadata["completed_at"] = attempt["ended"]
        if metadata and bind_release:
            cur.execute(
                "UPDATE jobs SET payload=COALESCE(payload,'{}'::jsonb)||%s::jsonb "
                "WHERE job_id=%s AND payload IS DISTINCT FROM COALESCE(payload,'{}'::jsonb)||%s::jsonb "
                "AND (active_attempt_id IS NULL OR active_attempt_id=%s::uuid) "
                "AND status IN ('completed','failed','terminated','cancelled','stopped','paused')",
                (Jsonb(metadata), attempt["job_id"], Jsonb(metadata), attempt_id),
            )
        elif metadata:
            cur.execute(
                "UPDATE jobs SET payload=COALESCE(payload,'{}'::jsonb)||%s::jsonb "
                "WHERE job_id=%s AND payload IS DISTINCT FROM COALESCE(payload,'{}'::jsonb)||%s::jsonb",
                (Jsonb(metadata), attempt["job_id"], Jsonb(metadata)),
            )
        if attempt["ended"] is not None and bind_release:
            if released_hold_id:
                cur.execute(
                    "UPDATE wallet_holds SET status='released',"
                    "released_at=EXTRACT(EPOCH FROM clock_timestamp()),"
                    "updated_at=EXTRACT(EPOCH FROM clock_timestamp()) "
                    "WHERE hold_id=%s::uuid AND job_id=%s AND status='held'",
                    (released_hold_id, attempt["job_id"]),
                )
                cur.execute(
                    "UPDATE jobs SET wallet_hold_id=NULL WHERE job_id=%s AND wallet_hold_id=%s::uuid",
                    (attempt["job_id"], released_hold_id),
                )
        elif attempt["ended"] is not None:
            # This is normal terminal settlement, using the already locked job
            # transaction. Do not open a second connection to release its hold.
            cur.execute(
                "UPDATE wallet_holds SET status='released',"
                "released_at=EXTRACT(EPOCH FROM clock_timestamp()),"
                "updated_at=EXTRACT(EPOCH FROM clock_timestamp()) "
                "WHERE job_id=%s AND status='held'",
                (attempt["job_id"],),
            )
            cur.execute(
                "UPDATE jobs SET wallet_hold_id=NULL WHERE job_id=%s AND wallet_hold_id IS NOT NULL",
                (attempt["job_id"],),
            )
        if attempt["started"] is None:
            return
        existing = cur.execute(
            "SELECT meter_id FROM usage_meters WHERE attempt_id=%s FOR UPDATE", (attempt_id,)
        ).fetchone()
        quote = (attempt["placement_explanation"] or {}).get("billing_snapshot")
        meter_id = str(existing["meter_id"]) if existing else None
        if meter_id is None and isinstance(quote, dict):
            try:
                inputs, frozen_host = bound_billing_inputs(
                    attempt["payload"],
                    attempt["job_spec_hash"],
                    attempt["attempt_hash"],
                    quote,
                    attempt["host_id"],
                )
            except (ValueError, TypeError, OverflowError):
                return
            job = {
                **inputs,
                "job_id": attempt["job_id"],
                "attempt_id": attempt_id,
                "host_id": attempt["host_id"],
                "owner": quote["owner"],
                "started_at": attempt["started"],
                "pricing_mode": quote["pricing_mode"],
                "num_gpus": quote["num_gpus"],
                "service_tier_quote": quote.get("service_tier_quote"),
            }
            try:
                meter = get_billing_engine().meter_job(job, frozen_host, conn=conn, active=True)
            except UnquotedJob as exc:
                # Placed without a rate snapshot: never metered, never billed.
                log.error("Metering refused for attempt %s: %s", attempt_id, exc)
                return
            meter_id = meter.meter_id
        if meter_id and attempt["ended"] is not None:
            if settle_attempt_meter(conn, attempt_id, meter_id) is None:
                raise ValueError("terminal meter does not match its bound attempt evidence")


def pinned_period_rate(
    conn,
    job_id: str,
    owner: str,
    host_id: str,
    *,
    terminal_attempt_id=None,
    live_estimate: bool = False,
) -> tuple[int, str, float, float]:
    """Qualify the exact native attempt and bound billing to its server times.

    Returns ``(hourly_micros, pricing_mode, started_at, end_cap)``. The hourly
    rate is the attempt's own snapshot (:func:`attempt_hourly_micros`).

    A running attempt is billed only through its last lease renewal, the last
    heartbeat the platform received (see :func:`billable_end_sql`): if its host
    then fails, nothing already charged lies past where the final bill stops.
    ``live_estimate`` bounds a running attempt by its lease expiry instead, for
    an estimate of spend that does not wait for the next renewal (the spending
    limit's stop check); it never bounds a charge.
    """
    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(
            f"""SELECT j.active_attempt_id,j.spec,j.spec_hash,j.generation,
                a.attempt_id,a.spec_hash AS attempt_hash,a.job_generation,a.host_id,
                a.placement_explanation,a.status,a.customer_rate_micros,a.billed_gpu_count,
                EXTRACT(EPOCH FROM a.started_at)::float8 AS started_at,
                {billable_end_sql("a")} AS ended_at,
                EXTRACT(EPOCH FROM l.expires_at)::float8 AS lease_end,
                EXTRACT(EPOCH FROM l.last_renewed_at)::float8 AS lease_renewed,
                l.status AS lease_status,l.fencing_token AS lease_fence,a.fencing_token,
                EXTRACT(EPOCH FROM clock_timestamp())::float8 AS checked_at
              FROM jobs j JOIN job_attempts a ON a.job_id=j.job_id
                  AND a.attempt_id=COALESCE(%s::uuid,j.active_attempt_id)
              LEFT JOIN placement_leases l ON l.attempt_id=a.attempt_id
                  AND l.job_id=a.job_id AND l.host_id=a.host_id
             WHERE j.job_id=%s""",
            (terminal_attempt_id, job_id),
        ).fetchone()
    if row is None:
        raise ValueError("wallet billing requires its exact native attempt")
    quote = (row["placement_explanation"] or {}).get("billing_snapshot")
    inputs, _ = bound_billing_inputs(
        row["spec"], row["spec_hash"], row["attempt_hash"], quote, row["host_id"]
    )
    if (
        inputs["owner"] != owner
        or row["host_id"] != host_id
        or inputs.get("job_type") == "serverless_worker"
    ):
        raise ValueError("wallet billing identity differs from native compute execution")
    started = row["started_at"]
    if started is None or started <= 0 or started > row["checked_at"]:
        raise ValueError("wallet billing requires its server-recorded start")
    if terminal_attempt_id is not None:
        if (
            row["ended_at"] is None
            or row["status"] not in ("succeeded", "failed", "cancelled", "lost", "fenced")
            or not started <= row["ended_at"] <= row["checked_at"]
        ):
            raise ValueError("final billing requires confirmed native terminal evidence")
        end_cap = row["ended_at"]
    else:
        if (
            row["active_attempt_id"] != row["attempt_id"]
            or row["generation"] != row["job_generation"]
            or row["status"] != "running"
            or row["lease_status"] != "active"
            or row["lease_fence"] != row["fencing_token"]
            or row["lease_end"] is None
        ):
            raise ValueError("periodic billing requires its current claimed native lease")
        end_cap = min(row["checked_at"], row["lease_end"])
        if not live_estimate and row["lease_renewed"] is not None:
            end_cap = min(end_cap, row["lease_renewed"])
    hourly = attempt_hourly_micros(row["customer_rate_micros"], row["billed_gpu_count"])
    return hourly, inputs["pricing_mode"], float(started), float(end_cap)
