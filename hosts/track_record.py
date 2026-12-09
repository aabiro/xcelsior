"""A host's track record: facts the platform recorded, never a score.

Plan Phase 2 (ruling R34: "a track record of facts", not reputation). Every
figure a public profile shows comes from here, and here from the records the
platform already keeps:

- liveness and downtime: ``sla_downtime`` (``core/sla.py``). A host is watched
  from its ``monitoring_started`` row on; before that nothing was measured, so
  it is neither uptime nor downtime;
- the runs a host served: ``job_attempts`` (when each run started and ended),
  ``usage_meters`` (GPU-seconds), and ``job_failure_log`` (failures that were
  the host's fault; a host-fault failure is a **drop**, apart from a hardware
  fault, see ``ladder.fault_class``);
- verification and benchmarks: ``host_verifications`` and ``benchmarks``;
- earnings: ``payout_splits``;
- whether the worker is reporting: the scheduler's own freshness rule
  (``control_plane.scheduler.snapshot.read_fleet``).

Only renters' jobs count. Xcelsior's own jobs (a monitor, the admin key, an
admin's or a verified xcelsior.ca account), a host renting its own machine, and
jobs paid for with credit that had no payment behind it are left out, by the
same rules that decide what a host is paid (``billing/provider_payouts.py``,
commit 4781a7d4).

``host_daily_facts`` holds one row per host per UTC day (:func:`rollup`), so a
profile adds rows up instead of reading every record each time. The rollup is
idempotent and recomputable: it writes whole days, and a record that arrives
late marks its days to be written again.

Every function that reads takes a psycopg dict-row cursor. Money is integer
micros; times are ISO 8601 strings in UTC.
"""

from __future__ import annotations

import datetime as dt
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from ownership import host_ids_owned_by, owner_ids_of, owner_user_id_of_host

log = logging.getLogger("xcelsior.track_record")

UTC = dt.timezone.utc
DAY = 86_400

#: Windows the profile reports over.
WINDOW_DAYS = 30
WEEK_DAYS = 7
#: Fewer host accounts than this and a "top n%" or "held by n%" says nothing.
MIN_HOSTS_TO_COMPARE = 20
#: Re-read a profile's history at most this often (public reads are cheap).
CACHE_SECONDS = 60
#: Records written up to this long before the rollup's last run may not have
#: been visible to it (a transaction still open), so they mark days dirty too.
ROLLUP_OVERLAP_SECONDS = 900

#: Renters that are Xcelsior itself, and a host renting its own machine.
EXCLUDED_KINDS = ("synthetic", "internal", "platform", "own")


# ── Small helpers ────────────────────────────────────────────────────


def _epoch(value: Any) -> float | None:
    if value is None:
        return None
    if hasattr(value, "timestamp"):
        return float(value.timestamp())
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def iso(value: Any) -> str | None:
    """An epoch or datetime as ISO 8601 in UTC (``2026-12-09T14:00:00Z``)."""
    at = _epoch(value)
    if at is None:
        return None
    return dt.datetime.fromtimestamp(at, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_day(at: float) -> dt.date:
    return dt.datetime.fromtimestamp(at, UTC).date()


def day_start(day: dt.date) -> float:
    return dt.datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()


def _days(first: dt.date, last: dt.date) -> list[dt.date]:
    span = (last - first).days
    return [first + dt.timedelta(days=n) for n in range(max(0, span + 1))]


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _merged(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    from sla import _merged as merged

    return merged(spans)


def _pct(numerator: float, denominator: float) -> float:
    return round(100.0 * numerator / denominator, 2)


# ── Who rented: the payout rules, set-based over one account's hosts ──


_ACCOUNT_OF = """
    SELECT user_id, email, role, is_admin, email_verified, preferences,
           customer_id, provider_id
      FROM users
     WHERE customer_id = %(id)s OR user_id = %(id)s OR email = %(id)s
     ORDER BY (customer_id = %(id)s) DESC, (user_id = %(id)s) DESC, created_at ASC
     LIMIT 1
"""


@dataclass
class Owner:
    """The account a set of hosts belongs to, as the renter rules need it."""

    user_id: str
    ids: frozenset[str]  # every identifier a renter column may carry for it


def _owner(cur: Any, user_id: str, host_ids: list[str]) -> Owner:
    ids: set[str] = {user_id}
    cur.execute(
        "SELECT user_id, customer_id, provider_id, email FROM users WHERE user_id = %s",
        (user_id,),
    )
    row = cur.fetchone()
    if row:
        ids.update(owner_ids_of(dict(row)))
    if host_ids:
        cur.execute(
            """SELECT DISTINCT v FROM hosts,
                      LATERAL (VALUES (provider_id), (owner_id),
                                      (payload->>'owner'), (payload->>'provider_id')) x(v)
                WHERE host_id = ANY(%s) AND COALESCE(v, '') <> ''""",
            (host_ids,),
        )
        ids.update(str(r["v"]) for r in cur.fetchall())
    return Owner(user_id=user_id, ids=frozenset(i for i in ids if i))


def renter_kind(cur: Any, renter: str, owner: Owner, cache: dict) -> str:
    """Who rented, as ``provider_payouts._customer_kind`` decides it.

    ``synthetic``/``internal``/``platform`` are Xcelsior itself, ``own`` is the
    host's own account, ``customer`` anyone else.
    """
    from provider_payouts import _platform_account
    from synthetic_accounts import is_synthetic_address, is_synthetic_user

    key = (renter, owner.user_id)
    if key in cache:
        return cache[key]
    user = None
    if renter:
        cur.execute(_ACCOUNT_OF, {"id": renter})
        found = cur.fetchone()
        user = dict(found) if found else None
    if user is None:
        kind = "own" if renter and renter in owner.ids else "internal"
    elif is_synthetic_user(user) and is_synthetic_address(user.get("email")):
        kind = "synthetic"
    elif _platform_account(user):
        kind = "platform"
    elif (
        str(user.get("user_id") or "") == owner.user_id
        or renter in owner.ids
        or str(user.get("provider_id") or "") in owner.ids
        or str(user.get("customer_id") or "") in owner.ids
    ):
        kind = "own"
    else:
        kind = "customer"
    cache[key] = kind
    return kind


def _counted_job_ids(cur: Any, job_ids: list[str], owner: Owner, cache: dict) -> dict[str, str]:
    """The renter's id for each job a renter paid for; excluded jobs are absent.

    A renter who spent only credit given with no payment behind it (the old $10
    welcome bonus, seeds) is left out: ``provider_payouts._funded`` at the job's
    last charge, the same test that writes ``not_revenue:free_credit``. The
    charge is read under the job's owner, the only customer settlement accepts
    for a job (``provider_settlement.reconciled_charge``), which also lets the
    wallet's customer index find it.
    """
    from provider_payouts import _funded

    if not job_ids:
        return {}
    cur.execute(
        """
        SELECT job_id,
               COALESCE(NULLIF(owner_id, ''), NULLIF(tenant_id, ''),
                        payload->>'owner', '') AS renter
          FROM jobs
         WHERE job_id = ANY(%s)
        """,
        (job_ids,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    renters = sorted({str(r["renter"]) for r in rows if r["renter"]})
    cur.execute(
        """
        SELECT job_id, MAX(created_at) AS at
          FROM wallet_transactions
         WHERE customer_id = ANY(%s) AND tx_type = 'charge' AND job_id = ANY(%s)
         GROUP BY job_id
        """,
        (renters, job_ids),
    )
    charged = {str(r["job_id"]): r["at"] for r in cur.fetchall()}
    counted: dict[str, str] = {}
    for row in rows:
        job_id = str(row["job_id"])
        if job_id in cache:
            if cache[job_id]:
                counted[job_id] = cache[job_id]
            continue
        payer = str(row.get("renter") or "")
        kind = renter_kind(cur, payer, owner, cache)
        renter = ""
        if kind == "customer":
            at = _epoch(charged.get(job_id))
            if at is None or _funded(cur, payer, at):
                renter = payer
        cache[job_id] = renter
        if renter:
            counted[job_id] = renter
    return counted


# ── Runs: when each job ended on a host, and how ─────────────────────


@dataclass
class Job:
    """One renter's job on one host, once it ended there."""

    job_id: str
    host_id: str
    renter: str
    started: float
    ended: float
    run_seconds: float
    #: ``completed`` (ended without a fault of the host's), ``drop`` (a
    #: host-fault failure), ``hardware`` (a hardware failure on the host), or
    #: ``other`` (lost, preempted, or a failure nobody can place yet).
    outcome: str


_TERMINAL_JOB = ("completed", "failed", "cancelled", "terminated", "stopped")


def _job_rows(
    cur: Any, host_ids: list[str], since: float | None, until: float | None
) -> list[dict]:
    """Ended (job, host) pairs; a job whose attempt on the host still runs is not ended."""
    cur.execute(
        """
        WITH a AS (
            SELECT job_id, host_id,
                   MIN(EXTRACT(EPOCH FROM started_at)) AS started,
                   MAX(EXTRACT(EPOCH FROM ended_at)) AS ended,
                   SUM(EXTRACT(EPOCH FROM ended_at - started_at)) AS run_seconds,
                   bool_or(ended_at IS NULL) AS running,
                   (array_agg(status ORDER BY attempt_number DESC))[1] AS last_status,
                   (array_agg(failure_code ORDER BY attempt_number DESC))[1] AS failure_code,
                   (array_agg(failure_details ORDER BY attempt_number DESC))[1]
                       AS failure_details
              FROM job_attempts
             WHERE host_id = ANY(%(hosts)s) AND started_at IS NOT NULL
             GROUP BY job_id, host_id
        )
        SELECT a.job_id, a.host_id, a.started, a.ended, a.run_seconds, a.last_status,
               a.failure_code, a.failure_details
          FROM a
         WHERE NOT a.running
           AND (%(since)s::float8 IS NULL OR a.ended >= %(since)s::float8)
           AND (%(until)s::float8 IS NULL OR a.ended < %(until)s::float8)
        """,
        {"hosts": host_ids, "since": since, "until": until},
    )
    rows = [dict(r) for r in cur.fetchall()]
    # Jobs from before attempts were recorded: the job row and its meters.
    cur.execute(
        """
        SELECT j.job_id, j.host_id, j.status, j.payload, j.error_message,
               m.started, m.completed, m.duration
          FROM jobs j
          LEFT JOIN (
                SELECT job_id, host_id, MIN(started_at) AS started,
                       MAX(completed_at) AS completed, SUM(duration_sec) AS duration
                  FROM usage_meters GROUP BY job_id, host_id) m
            ON m.job_id = j.job_id AND m.host_id = j.host_id
         WHERE j.host_id = ANY(%(hosts)s) AND j.status = ANY(%(terminal)s)
           AND NOT EXISTS (SELECT 1 FROM job_attempts a WHERE a.job_id = j.job_id)
        """,
        {"hosts": host_ids, "terminal": list(_TERMINAL_JOB)},
    )
    for raw in cur.fetchall():
        legacy = dict(raw)
        raw_payload = legacy.get("payload")
        payload: dict = raw_payload if isinstance(raw_payload, dict) else {}
        started = _epoch(legacy.get("started")) or _epoch(payload.get("started_at"))
        ended = _epoch(legacy.get("completed")) or next(
            (
                _epoch(payload.get(k))
                for k in ("completed_at", "terminated_at", "stopped_at")
                if _epoch(payload.get(k))
            ),
            None,
        )
        if started is None or ended is None or ended < started:
            continue
        if (since is not None and ended < since) or (until is not None and ended >= until):
            continue
        status = str(legacy.get("status") or "")
        rows.append(
            {
                "job_id": legacy["job_id"],
                "host_id": legacy["host_id"],
                "started": started,
                "ended": ended,
                "run_seconds": _epoch(legacy.get("duration")) or ended - started,
                "last_status": {"completed": "succeeded", "failed": "failed"}.get(
                    status, "cancelled"
                ),
                "failure_code": payload.get("failure_code"),
                "failure_details": {
                    "error": str(
                        legacy.get("error_message")
                        or payload.get("error_message")
                        or payload.get("failure_reason")
                        or ""
                    )
                },
            }
        )
    return rows


def _faults(cur: Any, host_ids: list[str]) -> dict[tuple[str, str], str]:
    """(job, host) -> ``drop`` or ``hardware``, from the host-fault failure log."""
    from ladder import fault_class

    cur.execute(
        "SELECT job_id, host_id, reason FROM job_failure_log WHERE host_id = ANY(%s)",
        (host_ids,),
    )
    out: dict[tuple[str, str], str] = {}
    for row in cur.fetchall():
        key = (str(row["job_id"]), str(row["host_id"]))
        cls = fault_class(str(row.get("reason") or ""))
        if cls == "host_dropped":
            out[key] = "drop"
        elif cls == "host_hardware" and out.get(key) != "drop":
            out[key] = "hardware"
    return out


def _outcome(row: dict, fault: str | None) -> str:
    from failure_fault import CUSTOMER, classify_failure

    if fault:
        return fault
    status = str(row.get("last_status") or "")
    if status in ("succeeded", "cancelled"):
        return "completed"
    if status == "failed":
        details = row.get("failure_details")
        cls = classify_failure(
            row.get("failure_code"), details if isinstance(details, dict) else {}
        )
        return "completed" if cls == CUSTOMER else "other"
    return "other"


@dataclass
class Activity:
    """Renter jobs that ended, and renter GPU time served, on a set of hosts."""

    jobs: list[Job] = field(default_factory=list)
    #: (start, end, GPUs): GPU-seconds served accrue at ``GPUs`` per second.
    spans: list[tuple[str, float, float, float]] = field(default_factory=list)


def renter_activity(
    cur: Any,
    host_ids: list[str],
    owner: Owner,
    *,
    since: float | None = None,
    until: float | None = None,
    now: float | None = None,
    cache: dict | None = None,
) -> Activity:
    """Counted renters' jobs that ended in ``[since, until)``, and their meters
    that overlap it. Excluded renters' jobs are left out of both."""
    current = now if now is not None else time.time()
    cache = {} if cache is None else cache
    if not host_ids:
        return Activity()
    rows = _job_rows(cur, host_ids, since, until)
    cur.execute(
        """
        SELECT m.job_id, m.host_id, m.started_at, m.completed_at, m.duration_sec,
               m.gpu_seconds, m.pricing_snapshot->>'num_gpus' AS num_gpus,
               EXTRACT(EPOCH FROM a.ended_at) AS attempt_ended
          FROM usage_meters m
          LEFT JOIN job_attempts a ON a.attempt_id::text = m.attempt_id
         WHERE m.host_id = ANY(%(hosts)s) AND m.started_at IS NOT NULL
           AND (%(until)s::float8 IS NULL OR m.started_at < %(until)s::float8)
           AND (%(since)s::float8 IS NULL OR m.completed_at IS NULL
                OR m.completed_at > %(since)s::float8)
        """,
        {"hosts": host_ids, "since": since, "until": until},
    )
    meters = [dict(r) for r in cur.fetchall()]
    ids = sorted({str(r["job_id"]) for r in rows} | {str(m["job_id"]) for m in meters})
    counted = _counted_job_ids(cur, ids, owner, cache)
    faults = _faults(cur, host_ids) if rows else {}
    activity = Activity()
    for row in rows:
        job_id, host_id = str(row["job_id"]), str(row["host_id"])
        renter = counted.get(job_id)
        if not renter:
            continue
        started = float(row["started"])
        ended = float(row["ended"])
        activity.jobs.append(
            Job(
                job_id=job_id,
                host_id=host_id,
                renter=renter,
                started=started,
                ended=ended,
                run_seconds=max(0.0, float(row.get("run_seconds") or 0.0)),
                outcome=_outcome(row, faults.get((job_id, host_id))),
            )
        )
    for meter in meters:
        if not counted.get(str(meter["job_id"])):
            continue
        start = float(meter["started_at"])
        closed = _epoch(meter.get("completed_at"))
        if closed is not None and closed > 0:
            length = closed - start
            gpu_seconds = float(meter.get("gpu_seconds") or 0.0)
            if length <= 0 or gpu_seconds <= 0:
                continue
            activity.spans.append((str(meter["host_id"]), start, closed, gpu_seconds / length))
        else:
            # Still running: served so far, at the GPUs the meter was priced for.
            end = _epoch(meter.get("attempt_ended")) or current
            try:
                gpus = max(1, int(meter.get("num_gpus") or 1))
            except (TypeError, ValueError):
                gpus = 1
            if end > start:
                activity.spans.append((str(meter["host_id"]), start, end, float(gpus)))
    return activity


# ── The daily rollup ─────────────────────────────────────────────────


def _liveness(
    cur: Any, host_ids: list[str], since: float, until: float
) -> tuple[dict[str, float], dict[str, list[tuple[float, float]]]]:
    """When the health check first watched each host, and its merged outages."""
    from sla import MONITORING_STARTED

    cur.execute(
        """SELECT host_id, MIN(start_ts) AS since FROM sla_downtime
            WHERE host_id = ANY(%s) AND reason = %s GROUP BY host_id""",
        (host_ids, MONITORING_STARTED),
    )
    watched = {str(r["host_id"]): float(r["since"]) for r in cur.fetchall()}
    cur.execute(
        """SELECT host_id, start_ts, end_ts, resolved FROM sla_downtime
            WHERE host_id = ANY(%s) AND reason <> %s
              AND start_ts < %s AND (end_ts > %s OR resolved = 0)""",
        (host_ids, MONITORING_STARTED, until, since),
    )
    spans: dict[str, list[tuple[float, float]]] = {}
    for row in cur.fetchall():
        start = max(float(row["start_ts"]), since)
        end_ts = row.get("end_ts")
        end = float(end_ts) if row["resolved"] and end_ts else until
        end = min(end, until)
        if end > start:
            spans.setdefault(str(row["host_id"]), []).append((start, end))
    return watched, {h: _merged(s) for h, s in spans.items()}


def compute_days(
    cur: Any,
    host_ids: list[str],
    owner: Owner,
    first: dt.date,
    last: dt.date,
    *,
    now: float,
    cache: dict | None = None,
) -> dict[tuple[str, dt.date], dict]:
    """Every host's facts for every UTC day in ``[first, last]``, zero days included."""
    since, until = day_start(first), min(day_start(last) + DAY, now)
    watched, outages = _liveness(cur, host_ids, since, until)
    activity = renter_activity(cur, host_ids, owner, since=since, until=until, now=now, cache=cache)
    out: dict[tuple[str, dt.date], dict] = {}
    for host_id in host_ids:
        monitored = watched.get(host_id)
        for day in _days(first, last):
            d0, d1 = day_start(day), min(day_start(day) + DAY, now)
            observed = down = 0.0
            if monitored is not None and d1 > d0:
                observed = _overlap(d0, d1, monitored, now)
                lo = max(d0, monitored)
                down = sum(_overlap(lo, d1, s, e) for s, e in outages.get(host_id, []))
            out[(host_id, day)] = {
                "observed_seconds": int(round(observed)),
                "down_seconds": min(int(round(down)), int(round(observed))),
                "served": 0.0,
                "jobs_ended": 0,
                "jobs_completed": 0,
                "jobs_host_fault": 0,
            }
    for host_id, start, end, rate in activity.spans:
        for day in _days(utc_day(max(start, since)), utc_day(max(min(end, until) - 1e-6, since))):
            key = (host_id, day)
            if key in out:
                out[key]["served"] += rate * _overlap(
                    start, end, day_start(day), day_start(day) + DAY
                )
    for job in activity.jobs:
        key = (job.host_id, utc_day(job.ended))
        if key not in out:
            continue
        out[key]["jobs_ended"] += 1
        out[key]["jobs_completed"] += job.outcome == "completed"
        out[key]["jobs_host_fault"] += job.outcome == "drop"
    return out


def _dirty_since(cur: Any, watermark: float) -> float | None:
    """The earliest moment a record written since ``watermark`` can change."""
    cur.execute(
        """
        SELECT MIN(t) AS t FROM (
            SELECT MIN(start_ts) AS t FROM sla_downtime
             WHERE created_at > %(w)s OR end_ts > %(w)s
            UNION ALL
            SELECT MIN(started_at) FROM usage_meters
             WHERE created_at > %(w)s OR completed_at > %(w)s
            UNION ALL
            SELECT MIN(EXTRACT(EPOCH FROM b.started_at)) FROM job_attempts a
              JOIN job_attempts b ON b.job_id = a.job_id
             WHERE a.ended_at > to_timestamp(%(w)s) OR a.started_at > to_timestamp(%(w)s)
            UNION ALL
            SELECT MIN(failed_at) - 86400 FROM job_failure_log WHERE failed_at > %(w)s
        ) x
        """,
        {"w": watermark},
    )
    row = cur.fetchone()
    return _epoch(row["t"]) if row else None


def _first_record(cur: Any, host_ids: list[str]) -> dict[str, float]:
    """Each host's earliest record of any kind the rollup reads."""
    cur.execute(
        """
        SELECT host_id, MIN(t) AS t FROM (
            SELECT host_id, MIN(start_ts) AS t FROM sla_downtime
             WHERE host_id = ANY(%(h)s) GROUP BY host_id
            UNION ALL
            SELECT host_id, MIN(EXTRACT(EPOCH FROM started_at)) FROM job_attempts
             WHERE host_id = ANY(%(h)s) GROUP BY host_id
            UNION ALL
            SELECT host_id, MIN(started_at) FROM usage_meters
             WHERE host_id = ANY(%(h)s) GROUP BY host_id
            UNION ALL
            SELECT host_id, MIN(failed_at) FROM job_failure_log
             WHERE host_id = ANY(%(h)s) GROUP BY host_id
        ) x WHERE t IS NOT NULL GROUP BY host_id
        """,
        {"h": host_ids},
    )
    return {str(r["host_id"]): float(r["t"]) for r in cur.fetchall()}


_UPSERT_DAY = """
    INSERT INTO host_daily_facts (
        host_id, day, owner_user_id, observed_seconds, down_seconds, served_seconds,
        jobs_ended, jobs_completed, jobs_host_fault, computed_at)
    VALUES (%(host_id)s, %(day)s, %(owner)s, %(observed_seconds)s, %(down_seconds)s,
            %(served_seconds)s, %(jobs_ended)s, %(jobs_completed)s, %(jobs_host_fault)s,
            to_timestamp(%(computed_at)s))
    ON CONFLICT (host_id, day) DO UPDATE SET
        owner_user_id = EXCLUDED.owner_user_id,
        observed_seconds = EXCLUDED.observed_seconds,
        down_seconds = EXCLUDED.down_seconds,
        served_seconds = EXCLUDED.served_seconds,
        jobs_ended = EXCLUDED.jobs_ended,
        jobs_completed = EXCLUDED.jobs_completed,
        jobs_host_fault = EXCLUDED.jobs_host_fault,
        computed_at = EXCLUDED.computed_at
"""


def host_owners(cur: Any, host_ids: list[str] | None = None) -> dict[str, str]:
    """host_id -> the ``users.user_id`` that owns it (hosts with no account are left out)."""
    cur.execute(
        """SELECT host_id, owner_id, provider_id, payload FROM hosts
            WHERE (%(ids)s::text[] IS NULL OR host_id = ANY(%(ids)s::text[]))
            ORDER BY host_id""",
        {"ids": host_ids},
    )
    rows = [dict(r) for r in cur.fetchall()]
    owners: dict[str, str] = {}
    for row in rows:
        payload = row.get("payload")
        user_id = owner_user_id_of_host(
            cur,
            {
                "owner_id": row.get("owner_id"),
                "provider_id": row.get("provider_id"),
                "payload": payload if isinstance(payload, dict) else {},
            },
        )
        if user_id:
            owners[str(row["host_id"])] = user_id
    return owners


def rollup(cur: Any, *, now: float | None = None, host_ids: list[str] | None = None) -> dict:
    """Write ``host_daily_facts`` for every host: yesterday and today, earlier
    days a late record touched, and the whole history of a host seen for the
    first time. Idempotent: running it twice writes the same rows.

    Commits after each account's hosts, so one bad account does not hold the
    rest back.
    """
    current = now if now is not None else time.time()
    today = utc_day(current)
    yesterday = today - dt.timedelta(days=1)
    cur.execute("SELECT EXTRACT(EPOCH FROM MAX(computed_at)) AS w FROM host_daily_facts")
    row = cur.fetchone()
    watermark = _epoch(row["w"]) if row else None
    dirty = _dirty_since(cur, watermark - ROLLUP_OVERLAP_SECONDS) if watermark is not None else None
    owners = host_owners(cur, host_ids)
    cur.execute(
        "SELECT DISTINCT host_id FROM host_daily_facts WHERE host_id = ANY(%s)",
        (list(owners),),
    )
    seen = {str(r["host_id"]) for r in cur.fetchall()}
    first_records = _first_record(cur, [h for h in owners if h not in seen])
    by_owner: dict[str, list[str]] = {}
    for host_id, user_id in owners.items():
        by_owner.setdefault(user_id, []).append(host_id)

    written = 0
    for user_id, hosts in sorted(by_owner.items()):
        try:
            owner = _owner(cur, user_id, hosts)
            cache: dict = {}
            for host_id in hosts:
                if host_id in seen:
                    first = yesterday
                    if dirty is not None:
                        first = min(first, utc_day(dirty))
                else:
                    first = utc_day(min(first_records.get(host_id, current), current))
                facts = compute_days(cur, [host_id], owner, first, today, now=current, cache=cache)
                for (h, day), f in sorted(facts.items()):
                    cur.execute(
                        _UPSERT_DAY,
                        {
                            "host_id": h,
                            "day": day,
                            "owner": user_id,
                            "observed_seconds": f["observed_seconds"],
                            "down_seconds": f["down_seconds"],
                            "served_seconds": int(round(f["served"])),
                            "jobs_ended": f["jobs_ended"],
                            "jobs_completed": f["jobs_completed"],
                            "jobs_host_fault": f["jobs_host_fault"],
                            "computed_at": current,
                        },
                    )
                    written += 1
            cur.connection.commit()
        except Exception:
            cur.connection.rollback()
            log.exception("track record rollup failed for an account")
    return {"accounts": len(by_owner), "days_written": written}


# ── One account's history ────────────────────────────────────────────


@dataclass
class DayFacts:
    day: dt.date
    observed: int = 0
    down: int = 0
    served: int = 0
    ended: int = 0
    completed: int = 0
    drops: int = 0

    @property
    def hosted(self) -> bool:
        """The account's machines were up and watched for part of the day, or served."""
        return self.observed - self.down > 0 or self.served > 0


@dataclass
class History:
    """Everything the profile, the ladder and the badges read for one account."""

    user_id: str
    host_ids: list[str]
    now: float
    days: list[DayFacts]
    jobs: list[Job]
    spans: list[tuple[str, float, float, float]]
    admitted_at: float | None

    @property
    def today(self) -> dt.date:
        return utc_day(self.now)

    def window(self, days: int) -> list[DayFacts]:
        first = self.today - dt.timedelta(days=days - 1)
        return [d for d in self.days if d.day >= first]

    def uptime_pct(self, days: int = WINDOW_DAYS) -> float | None:
        rows = self.window(days)
        observed = sum(d.observed for d in rows)
        if observed <= 0:
            return None
        return _pct(observed - sum(d.down for d in rows), observed)

    def success_pct(self, days: int | None = WINDOW_DAYS) -> float | None:
        """Share of ended jobs that were not dropped by the host."""
        rows = self.days if days is None else self.window(days)
        ended = sum(d.ended for d in rows)
        if ended <= 0:
            return None
        return _pct(ended - sum(d.drops for d in rows), ended)

    def drops_in(self, days: int) -> int:
        return sum(d.drops for d in self.window(days))

    def hosted_days(self, *, completed_only: bool = False) -> list[dt.date]:
        return [d.day for d in self.days if d.hosted and (not completed_only or d.day < self.today)]

    def days_since_last_drop(self) -> int:
        """Calendar days without a drop, back to the first day hosted (0 if never hosted)."""
        hosted = self.hosted_days()
        if not hosted:
            return 0
        dropped = [d.day for d in self.days if d.drops]
        start = (dropped[-1] + dt.timedelta(days=1)) if dropped else hosted[0]
        return max(0, (self.today - start).days + (0 if dropped else 1))

    def streaks(
        self, *, completed_only: bool = False
    ) -> tuple[int, int, list[tuple[dt.date, int]]]:
        """(current, best, [(day, run length after it)]): hosted days between drops.

        A day that was not hosted (paused, offline, not yet watched) neither
        counts nor breaks a streak; a day with a drop ends it.
        """
        run = best = 0
        marks: list[tuple[dt.date, int]] = []
        for d in self.days:
            if completed_only and d.day >= self.today:
                break
            if d.drops:
                run = 0
                continue
            if d.hosted:
                run += 1
                best = max(best, run)
                marks.append((d.day, run))
        return run, best, marks

    def served_seconds(self, days: int | None = None) -> int:
        rows = self.days if days is None else self.window(days)
        return sum(d.served for d in rows)

    def ended_jobs(self, days: int | None = None) -> int:
        rows = self.days if days is None else self.window(days)
        return sum(d.ended for d in rows)


_CACHE: dict[str, tuple[float, History]] = {}
_CACHE_LOCK = threading.Lock()


def clear_cache() -> None:
    from badges import clear_cache as clear_badges

    with _CACHE_LOCK:
        _CACHE.clear()
    clear_badges()


def account_host_ids(cur: Any, user: dict) -> list[str]:
    """Hosts the account owns now, and hosts whose recorded days name it."""
    ids = set(host_ids_owned_by(cur, user))
    cur.execute(
        "SELECT DISTINCT host_id FROM host_daily_facts WHERE owner_user_id = %s",
        (str(user.get("user_id") or ""),),
    )
    ids.update(str(r["host_id"]) for r in cur.fetchall())
    return sorted(ids)


def first_admissions(cur: Any) -> dict[str, float]:
    """user_id -> when the account's first host was admitted, for every account.

    From each host's admission decisions (else ``hosts.admitted_at``), and from
    the ladder's ``admitted`` rows, which outlive a removed host.
    """
    cur.execute("""
        SELECT h.host_id, h.owner_id, h.provider_id, h.payload,
               EXTRACT(EPOCH FROM COALESCE(
                   (SELECT MIN(d.created_at) FROM host_admission_decisions d
                     WHERE d.host_id = h.host_id AND d.resulting_state = 'admitted'),
                   h.admitted_at)) AS admitted_at
          FROM hosts h
         WHERE h.admitted_at IS NOT NULL
            OR EXISTS (SELECT 1 FROM host_admission_decisions d
                        WHERE d.host_id = h.host_id AND d.resulting_state = 'admitted')
        """)
    rows = [dict(r) for r in cur.fetchall()]
    first: dict[str, float] = {}
    for row in rows:
        at = _epoch(row.get("admitted_at"))
        if at is None:
            continue
        payload = row.get("payload")
        user_id = owner_user_id_of_host(
            cur,
            {
                "owner_id": row.get("owner_id"),
                "provider_id": row.get("provider_id"),
                "payload": payload if isinstance(payload, dict) else {},
            },
        )
        if user_id:
            first[user_id] = min(at, first.get(user_id, at))
    cur.execute("""SELECT user_id, EXTRACT(EPOCH FROM MIN(effective_at)) AS at
             FROM provider_tier_history WHERE reason = 'admitted' GROUP BY user_id""")
    for row in cur.fetchall():
        at = _epoch(row["at"])
        if at is not None:
            uid = str(row["user_id"])
            first[uid] = min(at, first.get(uid, at))
    return first


def first_admissions_of(cur: Any, user: dict) -> float | None:
    """When the account's first host was admitted, or None if none ever was."""
    host_ids = host_ids_owned_by(cur, user)
    cur.execute(
        """
        SELECT LEAST(
            (SELECT EXTRACT(EPOCH FROM MIN(d.created_at)) FROM host_admission_decisions d
              WHERE d.host_id = ANY(%(hosts)s) AND d.resulting_state = 'admitted'),
            (SELECT EXTRACT(EPOCH FROM MIN(admitted_at)) FROM hosts
              WHERE host_id = ANY(%(hosts)s)),
            (SELECT EXTRACT(EPOCH FROM MIN(effective_at)) FROM provider_tier_history
              WHERE user_id = %(user)s AND reason = 'admitted')) AS at
        """,
        {"hosts": host_ids, "user": str(user.get("user_id") or "")},
    )
    row = cur.fetchone()
    return _epoch(row["at"]) if row else None


def history(cur: Any, user: dict, *, now: float | None = None, fresh: bool = False) -> History:
    """The account's recorded days, its renters' jobs and served time, lifetime."""
    user_id = str(user.get("user_id") or "")
    current = now if now is not None else time.time()
    if not fresh and now is None:
        with _CACHE_LOCK:
            hit = _CACHE.get(user_id)
        if hit and current - hit[0] < CACHE_SECONDS:
            return hit[1]
    host_ids = account_host_ids(cur, user)
    cur.execute(
        """SELECT day, SUM(observed_seconds) AS observed, SUM(down_seconds) AS down,
                  SUM(served_seconds) AS served, SUM(jobs_ended) AS ended,
                  SUM(jobs_completed) AS completed, SUM(jobs_host_fault) AS drops
             FROM host_daily_facts WHERE owner_user_id = %s
            GROUP BY day ORDER BY day""",
        (user_id,),
    )
    days = [
        DayFacts(
            day=r["day"],
            observed=int(r["observed"] or 0),
            down=int(r["down"] or 0),
            served=int(r["served"] or 0),
            ended=int(r["ended"] or 0),
            completed=int(r["completed"] or 0),
            drops=int(r["drops"] or 0),
        )
        for r in cur.fetchall()
        if r["day"] <= utc_day(current)
    ]
    activity = renter_activity(cur, host_ids, _owner(cur, user_id, host_ids), now=current)
    result = History(
        user_id=user_id,
        host_ids=host_ids,
        now=current,
        days=days,
        jobs=sorted(activity.jobs, key=lambda j: (j.ended, j.job_id)),
        spans=activity.spans,
        admitted_at=first_admissions_of(cur, user),
    )
    if now is None:
        with _CACHE_LOCK:
            _CACHE[user_id] = (current, result)
    return result


# ── Profile reads (the C -> B interface) ─────────────────────────────


def _provider_ids(cur: Any, user: dict, host_ids: list[str]) -> list[str]:
    ids = set(owner_ids_of(user))
    if host_ids:
        cur.execute(
            "SELECT DISTINCT provider_id FROM hosts WHERE host_id = ANY(%s) AND provider_id <> ''",
            (host_ids,),
        )
        ids.update(str(r["provider_id"]) for r in cur.fetchall())
    cur.execute(
        "SELECT provider_id FROM provider_accounts WHERE provider_id = ANY(%s)", (sorted(ids),)
    )
    return sorted({str(r["provider_id"]) for r in cur.fetchall()})


def _success_rank(cur: Any, user_id: str, now: float) -> float | None:
    """'Top n%' of host accounts by 30-day success; None with too few to rank."""
    first = utc_day(now) - dt.timedelta(days=WINDOW_DAYS - 1)
    cur.execute(
        """SELECT owner_user_id, SUM(jobs_ended) AS ended, SUM(jobs_host_fault) AS drops
             FROM host_daily_facts WHERE day >= %s
            GROUP BY owner_user_id HAVING SUM(jobs_ended) > 0""",
        (first,),
    )
    rates = {str(r["owner_user_id"]): 1 - int(r["drops"]) / int(r["ended"]) for r in cur.fetchall()}
    if len(rates) < MIN_HOSTS_TO_COMPARE or user_id not in rates:
        return None
    mine = rates[user_id]
    rank = 1 + sum(1 for rate in rates.values() if rate > mine)
    return round(100.0 * rank / len(rates), 1)


def profile_stats(
    cur: Any, user: dict, *, include_earnings: bool, now: float | None = None
) -> dict:
    """``ProfileStats``: the six figures on the card and the counts behind them."""
    h = history(cur, user, now=now)
    current = h.now
    week_ago = current - WEEK_DAYS * DAY
    renters: dict[str, int] = {}
    for job in h.jobs:
        renters[job.renter] = renters.get(job.renter, 0) + 1
    current_streak, best_streak, _ = h.streaks()
    earned = earned_7d = None
    if include_earnings:
        provider_ids = _provider_ids(cur, user, h.host_ids)
        cur.execute(
            """SELECT COALESCE(SUM(provider_share_micros), 0)::bigint AS total,
                      COALESCE(SUM(provider_share_micros) FILTER (
                          WHERE created_at >= to_timestamp(%s)), 0)::bigint AS week
                 FROM payout_splits
                WHERE provider_id = ANY(%s)
                  AND settlement_status IN ('queued', 'pending', 'paid')""",
            (week_ago, provider_ids),
        )
        row = cur.fetchone()
        earned = int(row["total"]) if row else 0
        earned_7d = int(row["week"]) if row else 0
    from sla import SLA_TARGETS

    sla = _sla_of(cur, h.host_ids)
    return {
        "uptime_30d_pct": h.uptime_pct(),
        "sla_target_pct": SLA_TARGETS[sla].availability_pct if sla else None,
        "job_success_pct": h.success_pct(),
        "success_top_pct": _success_rank(cur, h.user_id, current),
        "hours_served": round(h.served_seconds() / 3600, 1),
        "hours_served_7d": round(h.served_seconds(WEEK_DAYS) / 3600, 1),
        "earned_micros": earned,
        "earned_7d_micros": earned_7d,
        "clean_streak_days": current_streak,
        "best_streak_days": best_streak,
        "renters": len(renters),
        "repeat_renters": sum(1 for n in renters.values() if n >= 2),
        "jobs_run": h.ended_jobs(),
        "jobs_7d": h.ended_jobs(WEEK_DAYS),
    }


def _paused_spans(cur: Any, user_id: str, now: float) -> list[tuple[float, float]] | None:
    """When every one of the account's GPUs was paused by its owner, as spans.

    Read from the owner's pause and resume events (``pod_events``) and the
    pauses in force (``gpu_rent_pauses``). None when the account has no GPU.
    """
    cur.execute(
        """SELECT d.gpu_device_id::text AS gpu FROM host_gpu_devices d
             JOIN gpu_rack_bays b ON b.gpu_device_id = d.gpu_device_id
            WHERE b.user_id = %s AND d.retired_at IS NULL""",
        (user_id,),
    )
    gpus = [str(r["gpu"]) for r in cur.fetchall()]
    if not gpus:
        return None
    cur.execute(
        """SELECT gpu_device_id::text AS gpu, kind, EXTRACT(EPOCH FROM at) AS at
             FROM pod_events
            WHERE user_id = %s AND kind IN ('paused', 'resumed')
              AND gpu_device_id::text = ANY(%s)
            ORDER BY at, id""",
        (user_id, gpus),
    )
    events = [dict(r) for r in cur.fetchall()]
    cur.execute(
        """SELECT gpu_device_id::text AS gpu, EXTRACT(EPOCH FROM paused_at) AS at
             FROM gpu_rent_pauses WHERE gpu_device_id::text = ANY(%s)""",
        (gpus,),
    )
    open_now = {str(r["gpu"]): float(r["at"]) for r in cur.fetchall()}
    per_gpu: dict[str, list[tuple[float, float]]] = {}
    for gpu in gpus:
        spans: list[tuple[float, float]] = []
        start: float | None = None
        for e in (x for x in events if x["gpu"] == gpu):
            if e["kind"] == "paused" and start is None:
                start = float(e["at"])
            elif e["kind"] == "resumed" and start is not None:
                spans.append((start, float(e["at"])))
                start = None
        if gpu in open_now:
            spans.append((min(open_now[gpu], start or open_now[gpu]), now))
        elif start is not None:
            spans.append((start, now))
        per_gpu[gpu] = _merged(spans)
    # Intersect: the account is paused only while every GPU is.
    common = per_gpu[gpus[0]]
    for gpu in gpus[1:]:
        common = [
            (max(a0, b0), min(a1, b1))
            for a0, a1 in common
            for b0, b1 in per_gpu[gpu]
            if min(a1, b1) > max(a0, b0)
        ]
    return common


def profile_record(cur: Any, user: dict, *, days: int = 245, now: float | None = None) -> dict:
    """``ProfileRecord``: hours served per day, per month, and jobs by length."""
    h = history(cur, user, now=now)
    count = max(1, min(int(days), 3660))
    by_day = {d.day: d for d in h.days}
    first = h.today - dt.timedelta(days=count - 1)
    paused = _paused_spans(cur, h.user_id, h.now)
    calendar = []
    for day in _days(first, h.today):
        facts = by_day.get(day)
        hours = round((facts.served if facts else 0) / 3600, 2)
        d0, d1 = day_start(day), min(day_start(day) + DAY, h.now)
        whole_day_paused = bool(paused) and any(s <= d0 and e >= d1 for s, e in paused or [])
        calendar.append(
            {"day": day.isoformat(), "hours": hours, "paused": hours == 0 and whole_day_paused}
        )
    months: list[dict] = []
    if h.days:
        totals: dict[str, int] = {}
        for d in h.days:
            key = d.day.strftime("%Y-%m")
            totals[key] = totals.get(key, 0) + d.served
        cursor = h.days[0].day.replace(day=1)
        while cursor <= h.today:
            key = cursor.strftime("%Y-%m")
            months.append({"month": key, "hours": round(totals.get(key, 0) / 3600, 1)})
            cursor = (cursor + dt.timedelta(days=32)).replace(day=1)
    lengths = {"under_1h": 0, "h1_to_8": 0, "h8_to_24": 0, "multi_day": 0}
    for job in h.jobs:
        hours = job.run_seconds / 3600
        bucket = (
            "under_1h"
            if hours < 1
            else "h1_to_8" if hours < 8 else "h8_to_24" if hours < 24 else "multi_day"
        )
        lengths[bucket] += 1
    return {"days": calendar, "months": months, "job_lengths": lengths}


# ── Live state of the machines ───────────────────────────────────────


def _fleet(cur: Any, host_ids: list[str]) -> tuple[list[dict], frozenset[str]]:
    """The scheduler's own view of these hosts, with its freshness rule."""
    from control_plane.scheduler.config import SchedulerConfig
    from control_plane.scheduler.snapshot import read_fleet

    timeout = SchedulerConfig.from_env().host_freshness_timeout_sec
    fleet = read_fleet(cur.connection, host_freshness_timeout_sec=timeout)
    wanted = set(host_ids)
    return [h for h in fleet.hosts if h["host_id"] in wanted], fleet.stale_host_ids


def _verifications(cur: Any, host_ids: list[str], now: float) -> dict[str, dict]:
    """Per host: freshness, check outcomes by name, and when it was last checked."""
    from verification import check_status, verification_freshness

    cur.execute(
        """SELECT host_id, state, checks, last_check_at, next_check_at
             FROM host_verifications WHERE host_id = ANY(%s)""",
        (host_ids,),
    )
    out: dict[str, dict] = {}
    for row in cur.fetchall():
        checks = row.get("checks") if isinstance(row.get("checks"), list) else []
        by_name = {
            str(c.get("check_name")): c
            for c in checks
            if isinstance(c, dict) and c.get("check_name")
        }
        out[str(row["host_id"])] = {
            "state": str(row.get("state") or "unverified"),
            "freshness": verification_freshness(
                row.get("state"), row.get("last_check_at"), row.get("next_check_at"), now=now
            ),
            "checks": by_name,
            "status": {name: check_status(c) for name, c in by_name.items()},
            "last_check_at": _epoch(row.get("last_check_at")),
        }
    return out


def _held(v: dict | None) -> bool:
    """A security re-check is due: the stamp is overdue or the posture check is not a pass."""
    if not v:
        return False
    if v["freshness"] == "overdue":
        return True
    posture = v["status"].get("security_posture")
    return v["state"] in ("verified", "deverified") and posture in ("fail", "unknown")


def host_status(cur: Any, user: dict, *, now: float | None = None) -> dict | None:
    """``HostStatus`` for the account's machines; None when it has no host."""
    host_ids = host_ids_owned_by(cur, user)
    if not host_ids:
        return None
    current = now if now is not None else time.time()
    hosts, stale = _fleet(cur, host_ids)
    verifications = _verifications(cur, host_ids, current)
    cur.execute(
        "SELECT MAX(last_observed_at) AS at FROM hosts WHERE host_id = ANY(%s)", (host_ids,)
    )
    row = cur.fetchone()
    free = 0
    for host in hosts:
        hid = host["host_id"]
        if hid in stale or _held(verifications.get(hid)):
            continue
        if host.get("verification_freshness") != "verified":
            continue
        # The scheduler's own "free": not allocated, held, paused or in the owner's use.
        free += sum(1 for d in host.get("gpu_devices") or [] if d.get("free"))
    cur.execute(
        """SELECT b.gpu_device_id::text AS gpu, d.host_id FROM gpu_rack_bays b
             JOIN host_gpu_devices d ON d.gpu_device_id = b.gpu_device_id
            WHERE b.user_id = %s AND d.retired_at IS NULL AND d.host_id = ANY(%s)""",
        (str(user.get("user_id") or ""), host_ids),
    )
    racked = [dict(r) for r in cur.fetchall()]
    pod = sum(
        1
        for r in racked
        if (verifications.get(str(r["host_id"])) or {}).get("freshness") == "verified"
    )
    return {
        "online": any(h["host_id"] not in stale for h in hosts),
        "last_report_at": iso(row["at"]) if row else None,
        "hold": any(_held(verifications.get(h)) for h in host_ids),
        "free_gpus": free,
        "pod_count": pod,
    }


# ── Facts and protection ─────────────────────────────────────────────


def _sla_of(cur: Any, host_ids: list[str]) -> Any:
    """The account's SLA tier: the lowest target among its hosts' tiers."""
    from sla import SLA_TARGETS, _sla_tier

    if not host_ids:
        return None
    cur.execute(
        "SELECT COALESCE(payload->>'sla_tier', 'community') AS tier FROM hosts "
        "WHERE host_id = ANY(%s)",
        (host_ids,),
    )
    tiers = [_sla_tier(str(r["tier"])) for r in cur.fetchall()]
    if not tiers:
        return None
    return min(tiers, key=lambda t: SLA_TARGETS[t].availability_pct)


def _gpus(cur: Any, host_ids: list[str]) -> list[dict]:
    """The account's physical GPUs, as the worker last reported them."""
    if not host_ids:
        return []
    cur.execute(
        """SELECT gpu_device_id::text AS gpu, host_id FROM host_gpu_devices
            WHERE host_id = ANY(%s) AND retired_at IS NULL AND parent_gpu_device_id IS NULL""",
        (host_ids,),
    )
    return [dict(r) for r in cur.fetchall()]


def _payout_signals(cur: Any, provider_ids: list[str]) -> tuple[bool, bool]:
    """(identity, payouts): from Stripe Connect and Wise, the only real signals.

    A Stripe Connect account is ``active`` only once Stripe has enabled both
    charges and payouts, which it does after verifying the account holder's
    identity (Stripe's KYC). That is the only identity check the platform has;
    an email confirmation is not one. Payouts are verified by that, or by a
    Wise destination that can be paid now.
    """
    if not provider_ids:
        return False, False
    cur.execute(
        """SELECT EXISTS (SELECT 1 FROM provider_accounts
                           WHERE provider_id = ANY(%(ids)s) AND status = 'active'
                             AND COALESCE(stripe_account_id, '') <> '') AS stripe,
                  EXISTS (SELECT 1 FROM provider_wise_recipients
                           WHERE provider_id = ANY(%(ids)s) AND status = 'active'
                             AND payouts_enabled_after <= clock_timestamp()) AS wise""",
        {"ids": provider_ids},
    )
    row = cur.fetchone()
    stripe = bool(row and row["stripe"])
    wise = bool(row and row["wise"])
    return stripe, stripe or wise


def _subdivision_name(country: str, subdivision: str | None) -> str | None:
    """The ISO 3166-2 name of the region a host is in, for any country (a state,
    province, prefecture, county...), so a profile names it to visitors who
    cannot read the location catalog; None when unknown."""
    if not country or not subdivision:
        return None
    from host_metadata import _subdivision

    found = _subdivision(f"{country}-{subdivision}")
    name = getattr(found, "name", None) if found is not None else None
    return str(name) if name else None


def profile_facts(cur: Any, user: dict, *, now: float | None = None) -> dict:
    """``ProfileFacts``: where, since when, founding, SLA, and what is verified."""
    from sla import SLA_TARGETS

    current = now if now is not None else time.time()
    host_ids = host_ids_owned_by(cur, user)
    user_id = str(user.get("user_id") or "")
    location = None
    if host_ids:
        cur.execute(
            """SELECT UPPER(country) AS country, NULLIF(UPPER(province), '') AS sub, COUNT(*) AS n
                 FROM hosts WHERE host_id = ANY(%s) AND COALESCE(country, '') <> ''
                GROUP BY 1, 2 ORDER BY n DESC, 1, 2 LIMIT 1""",
            (host_ids,),
        )
        row = cur.fetchone()
        if row:
            location = {
                "country": row["country"],
                "subdivision": row["sub"],
                "subdivision_name": _subdivision_name(row["country"], row["sub"]),
            }
    admitted = first_admissions_of(cur, user)
    created = _epoch(user.get("created_at"))
    if created is None:
        cur.execute("SELECT created_at FROM users WHERE user_id = %s", (user_id,))
        row = cur.fetchone()
        created = _epoch(row["created_at"]) if row else None
    joined = admitted if admitted is not None else created
    sla = _sla_of(cur, host_ids)
    identity, payouts = _payout_signals(cur, _provider_ids(cur, user, host_ids))
    verifications = _verifications(cur, host_ids, current)
    gpus = _gpus(cur, host_ids)
    from badges import is_founding

    return {
        "location": location,
        "joined_at": iso(joined if joined is not None else current),
        "founding": is_founding(cur, user_id),
        "sla_tier": sla.value if sla else None,
        "sla_target_pct": SLA_TARGETS[sla].availability_pct if sla else None,
        "identity_verified": identity,
        "payouts_verified": payouts,
        "gpus_verified": sum(
            1
            for g in gpus
            if (verifications.get(str(g["host_id"])) or {}).get("freshness") == "verified"
        ),
        "gpus_total": len(gpus),
    }


#: Versions the security check reads, by the name the page shows them under.
_STACK_FIELDS = {
    "runc": "runc",
    "nvidia_toolkit": "container_toolkit",
    "nvidia_driver": "driver",
    "docker": "docker",
}

_RANK = {"due": 2, "unknown": 1, "ok": 0}


def _reported_versions(cur: Any, host_id: str, posture: dict | None) -> dict[str, str]:
    """Component versions the host reported: from its security check, else its registration.

    The check records them as ``"runc 1.2.3, nvidia_toolkit 1.17.8, ..."`` when
    it passes (``verification.check_security_posture``). Nothing is guessed:
    a version that was not reported is left out.
    """
    from verification import REQUIRED_VERSION_KEYS

    versions: dict[str, str] = {}
    actual = str((posture or {}).get("actual") or "")
    for part in actual.split(","):
        bits = part.strip().split(" ", 1)
        if len(bits) == 2 and bits[0] in REQUIRED_VERSION_KEYS and bits[1].strip():
            versions[bits[0]] = bits[1].strip()
    if len(versions) < len(REQUIRED_VERSION_KEYS):
        cur.execute(
            "SELECT payload->'reported_versions' AS v FROM hosts WHERE host_id = %s", (host_id,)
        )
        row = cur.fetchone()
        reported = row["v"] if row and isinstance(row["v"], dict) else {}
        for key in REQUIRED_VERSION_KEYS:
            value = str(reported.get(key) or "").strip()
            if value and key not in versions:
                versions[key] = value
    return versions


def current_worker_release() -> str | None:
    """The sha256 of the worker the API serves, when its signature verifies.

    The same file and detached signature ``/static/worker_agent.py`` serves,
    checked against the published trust root (``agent-signing.pub``).
    """
    import hashlib

    from routes.static import _ALLOWED, _SCRIPTS

    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        data = _ALLOWED["worker_agent.py"].read_bytes()
        public = serialization.load_pem_public_key((_SCRIPTS / "agent-signing.pub").read_bytes())
        if not isinstance(public, Ed25519PublicKey):
            return None
        public.verify((_SCRIPTS / "worker_agent.py.sig").read_bytes(), data)
    except Exception:
        return None
    return hashlib.sha256(data).hexdigest()


def _worker(cur: Any, host_id: str, release: str | None) -> tuple[str, dict]:
    cur.execute(
        """SELECT payload->>'agent_sha256' AS sha,
                  COALESCE((SELECT o.agent_version FROM host_observations o
                             WHERE o.host_id = h.host_id
                             ORDER BY o.received_at DESC LIMIT 1),
                           payload->>'agent_version') AS version
             FROM hosts h WHERE host_id = %s""",
        (host_id,),
    )
    row = cur.fetchone()
    evidence: dict = {}
    if row and row["version"]:
        evidence["worker_version"] = str(row["version"])
    sha = str(row["sha"] or "") if row else ""
    if sha and release:
        evidence["signature_valid"] = sha == release
        return ("ok" if sha == release else "due"), evidence
    return "unknown", evidence


def protection_of(cur: Any, user: dict, *, now: float | None = None) -> dict | None:
    """``Protection``: the five layers around a job and the proof for each.

    Hardware, stack and worker are read from each host's own verification and
    reports; with several machines a layer shows its least current host. The
    container and the volumes are how the worker runs every job and every
    volume on every host, so they carry no per-host evidence.
    """
    from security import MINIMUM_VERSIONS

    host_ids = host_ids_owned_by(cur, user)
    if not host_ids:
        return None
    current = now if now is not None else time.time()
    verifications = _verifications(cur, host_ids, current)
    gpus = _gpus(cur, host_ids)
    release = current_worker_release()
    hardware: list[tuple[str, float | None, dict]] = []
    stack: list[tuple[str, float | None, dict]] = []
    worker: list[tuple[str, float | None, dict]] = []
    for host_id in host_ids:
        v = verifications.get(host_id)
        checked = v["last_check_at"] if v else None
        identity = (v or {}).get("status", {}).get("gpu_identity")
        status = {"pass": "ok", "fail": "due", "unknown": "due"}.get(str(identity), "unknown")
        if status == "ok" and v and v["freshness"] == "overdue":
            status = "due"
        matched = sum(1 for g in gpus if g["host_id"] == host_id) if identity == "pass" else 0
        hardware.append((status, checked, {"gpus_matched": matched} if v else {}))

        posture = (v or {}).get("checks", {}).get("security_posture")
        posture_status = (v or {}).get("status", {}).get("security_posture")
        if posture_status is None:
            s = "unknown"
        else:
            s = "due" if _held(v) else "ok"
        evidence: dict = {}
        for key, value in _reported_versions(cur, host_id, posture).items():
            evidence[_STACK_FIELDS[key]] = value
        if "container_toolkit" in evidence:
            evidence["container_toolkit_required"] = MINIMUM_VERSIONS["nvidia_toolkit"]
        stack.append((s, checked, evidence))

        w_status, w_evidence = _worker(cur, host_id, release)
        worker.append((w_status, checked, w_evidence))

    def worst(entries: list[tuple[str, float | None, dict]]) -> tuple[str, float | None, dict]:
        return max(entries, key=lambda e: (_RANK[e[0]], -(e[1] or 0)))

    layers = []
    for key, entries in (("hardware", hardware), ("stack", stack), ("worker", worker)):
        status, checked, evidence = worst(entries)
        layers.append(
            {"key": key, "status": status, "checked_at": iso(checked), "evidence": evidence}
        )
    for key in ("container", "volumes"):
        layers.append({"key": key, "status": "ok", "checked_at": None, "evidence": {}})
    checks = [v["last_check_at"] for v in verifications.values() if v["last_check_at"]]
    return {"checked_at": iso(max(checks)) if checks else None, "layers": layers}


# ── The ladder and the badges, read through here for one import ──────


def ladder_of(cur: Any, user: dict, *, now: float | None = None) -> dict | None:
    """``Ladder``; None when the account has never had an admitted host."""
    from ladder import ladder_view

    return ladder_view(cur, user, now=now)


def badges_of(cur: Any, user: dict, *, now: float | None = None) -> list[dict]:
    """Every ``Badge`` in the catalog with this account's status."""
    from badges import badges_view

    return badges_view(cur, user, now=now)


def current_tier(cur: Any, user_id: str) -> tuple[str, int] | None:
    """(tier key, platform cut in bps) the account holds now; None if never admitted."""
    from ladder import current

    return current(cur, user_id)


# ── The hourly task ──────────────────────────────────────────────────


def run_cycle(*, now: float | None = None, host_ids: list[str] | None = None) -> dict:
    """Roll up the days, then bring every host account's tier and badges up to date.

    Each account is its own transaction, so one account's error leaves the
    others' changes in place. ``host_ids`` narrows it to those hosts' accounts.
    """
    from badges import award
    from db import auth_connection
    from ladder import evaluate

    current = now if now is not None else time.time()
    changed = awarded = 0
    with auth_connection() as conn:
        cur = conn.cursor()
        result = rollup(cur, now=current, host_ids=host_ids)
        owners = sorted(set(host_owners(cur, host_ids).values()))
        conn.commit()
        for user_id in owners:
            try:
                cur.execute("SELECT * FROM users WHERE user_id = %s", (user_id,))
                row = cur.fetchone()
                if row is None:
                    continue
                user = dict(row)
                h = history(cur, user, now=current, fresh=True)
                if evaluate(cur, user, now=current, history=h):
                    changed += 1
                awarded += len(award(cur, user, now=current, history=h))
                conn.commit()
            except Exception:
                conn.rollback()
                log.exception("ladder and badges failed for an account")
    clear_cache()
    return {**result, "tier_changes": changed, "badges_awarded": awarded}
