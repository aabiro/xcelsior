"""The host ladder: operator, veteran, elite, zenith (plan Phase 6, R46).

A host account climbs by what its machines did, read from the track record
(``hosts/track_record.py``). Every tier pays the same take rate, the base cut
``provider_settlement.platform_cut_bps()`` (20%, so a host keeps 80%); a
higher tier is paid more often and shows its standing on the profile:

=========  ======================  ===================================================
tier       paid                    reached with
=========  ======================  ===================================================
operator   every Monday            a first admitted host
veteran    Mondays and Thursdays   30 days hosted, 25 counted jobs, 98% 30-day success,
                                   no drop in 30
elite      every day               90 days hosted, 150 counted jobs, 99% success, no
                                   drop in 60
zenith     every day               365 days hosted, 2,500 counted jobs, 99.5% success,
                                   99.9% 30-day uptime, no drop in 120
=========  ======================  ===================================================

A **counted job** ended, ran at least 10 minutes, and comes from a renter mix
in which no single renter supplies more than a quarter of the counted jobs
(so one account renting its friend's machine cannot climb it). A **drop** is a
renter's job the host lost through its own fault (``job_failure_log``); a
hardware failure is not a drop, and neither is a failed mount of storage the
platform serves (:func:`fault_class`).

Promotion takes effect when the criteria hold. Demotion is only for cause (plan
D6): two drops in 30 days loses veteran, one drop in 60 days loses elite and
zenith. Abandonment (plan Phase 1.4) is the other cause the plan names; nothing
records it yet, so it demotes nobody. A pause, downtime, a hardware fault and
the platform's own storage failing never demote.

Every change is a ``provider_tier_history`` row with the facts it was decided
on. A payout splits each charge at the cut in force when the charge was made
(``billing/provider_payouts.py``), so a change of take rate never rewrites an
earlier split.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

log = logging.getLogger("xcelsior.ladder")

TIER_KEYS = ("operator", "veteran", "elite", "zenith")
RANK = {key: n for n, key in enumerate(TIER_KEYS)}

#: Weekdays (Monday = 0) the automatic withdrawal runs at each tier. Only the
#: schedule changes: nothing is paid before it has settled.
PAYOUT_WEEKDAYS: dict[str, tuple[int, ...]] = {
    "operator": (0,),
    "veteran": (0, 3),
    "elite": tuple(range(7)),
    "zenith": tuple(range(7)),
}

#: A job shorter than this is not counted toward a tier.
COUNTED_JOB_MIN_SECONDS = 600
#: No single renter may supply more than this share of the counted jobs.
RENTER_SHARE_CAP_PCT = 25
#: Success and uptime are measured over this many days.
RATE_WINDOW_DAYS = 30


@dataclass(frozen=True)
class Criteria:
    days_hosted: int
    counted_jobs: int
    success_pct: float
    no_drops_days: int
    uptime_pct: float | None = None


CRITERIA: dict[str, Criteria] = {
    "veteran": Criteria(days_hosted=30, counted_jobs=25, success_pct=98.0, no_drops_days=30),
    "elite": Criteria(days_hosted=90, counted_jobs=150, success_pct=99.0, no_drops_days=60),
    "zenith": Criteria(
        days_hosted=365, counted_jobs=2500, success_pct=99.5, no_drops_days=120, uptime_pct=99.9
    ),
}

#: Demotion for cause (plan D6): (drops, within days) that lose the tier.
DEMOTION: dict[str, tuple[int, int]] = {"veteran": (2, 30), "elite": (1, 60), "zenith": (1, 60)}

#: What each tier unlocks on the profile card: (backdrop, frame).
UNLOCKS: dict[str, tuple[str | None, str]] = {
    "operator": ("grid", "operator"),
    "veteran": ("aurora", "veteran"),
    "elite": ("foil", "elite"),
    "zenith": (None, "zenith"),
}

#: Perks a tier really gives. "featured" and "priority_support" are in the
#: design but nothing implements them, so no tier lists them.
PERKS: dict[str, tuple[str, ...]] = {
    "operator": ("keep_share", "payout_weekly", "card_art", "frame"),
    "veteran": ("keep_share", "payout_twice_weekly", "card_art", "frame"),
    "elite": ("keep_share", "payout_daily", "card_art", "frame"),
    "zenith": ("keep_share", "payout_daily", "frame"),
}

# ── Fault classes (plan §5.2) ────────────────────────────────────────

#: Every class a failed or interrupted job can have. Only ``host_dropped``
#: counts toward demotion; a test enumerates them all.
FAULT_CLASSES = (
    "customer",
    "renter_cancelled",
    "spot_interrupted",
    "host_dropped",
    "host_hardware",
    "host_environment",
    "network",
    "platform",
    "unknown",
)
DEMOTING_FAULT_CLASSES = frozenset({"host_dropped"})

#: Failure codes that mean the GPU itself was missing: hardware, not a drop.
HARDWARE_FAILURE_CODES = frozenset({"host_gpu_unavailable"})
_HARDWARE_MESSAGES = ("exclusive_gpu acquire failed",)

#: Failures mounting storage the platform serves: the shared NFS dataset
#: (``host_nfs_mount_failed``) and managed volumes, which the worker mounts from
#: the platform's NFS server under its per-host export allow-list. The worker's
#: fixed messages name them, also when an older agent sent no code. A host's
#: own encrypted volumes (``required encrypted volume attach failed``) and its
#: model cache are on the host, so those stay drops.
_PLATFORM_STORAGE_MESSAGES = ("required NFS mount failed", "required volume mount failed")
PLATFORM_STORAGE_FAILURE_CODES = frozenset({"host_nfs_mount_failed"})

#: From agent 2.5.3 a failed mount says whose it was (``worker_nfs``): a
#: refused export is the platform's, a server that did not answer is the
#: network's, and a host that could not mount at all is its own environment.
#: None of them demotes. ``hosts/strikes.py`` counts the host's own (and a
#: repeated network failure) as strikes, but nothing acts on a strike until the
#: consequences are turned on, so until then the host keeps today's terms.
STORAGE_CAUSE_CLASSES = {
    "storage_export_refused": "platform",
    "storage_unreachable": "network",
    "host_nfs_client_failed": "host_environment",
}


def fault_class(reason: str) -> str:
    """The class of one ``job_failure_log`` row.

    The log holds only failures ``failure_fault.classify_failure`` put on the
    host (``code: error``). The GPU missing when the job started is
    ``host_hardware``. A mount of storage the platform serves that failed is
    ``platform``: the server and its export list are the platform's, the record
    cannot say which side failed, and a drop costs a host its tier, so the
    platform does not charge it one. (Verification's failure threshold still
    counts it, so a host whose own NFS client is broken is not rewarded.)
    An agent from 2.5.3 says which side a mount failed on, and its code decides
    (``STORAGE_CAUSE_CLASSES``). Every other host fault is a drop.
    """
    code, _, error = str(reason or "").partition(":")
    code, error = code.strip(), error.strip()
    if code in STORAGE_CAUSE_CLASSES:
        return STORAGE_CAUSE_CLASSES[code]
    if code in HARDWARE_FAILURE_CODES or any(
        error.startswith(m) or code.startswith(m) for m in _HARDWARE_MESSAGES
    ):
        return "host_hardware"
    if code in PLATFORM_STORAGE_FAILURE_CODES or any(
        error.startswith(m) for m in _PLATFORM_STORAGE_MESSAGES
    ):
        return "platform"
    return "host_dropped"


# ── Cuts and cadence ─────────────────────────────────────────────────


def base_cut_bps() -> int:
    from provider_settlement import platform_cut_bps

    return platform_cut_bps()


def cut_bps_for(tier: str | None) -> int:
    """The platform cut at a tier: the one take rate, the same at every tier.

    The definitive billing rules set one take rate for every host, so a tier
    changes how often a host is paid, never what it keeps. The one reader
    every caller uses: payouts, the profile's ladder, and the copy in
    ``core/provider_expectations.py``.
    """
    return base_cut_bps()


def payout_weekdays(tier: str | None) -> tuple[int, ...]:
    return PAYOUT_WEEKDAYS.get(tier or "operator", PAYOUT_WEEKDAYS["operator"])


# ── Counting ─────────────────────────────────────────────────────────


def capped_count(per_renter: list[int]) -> int:
    """The most jobs that can be counted with no renter above the share cap.

    ``n`` jobs can be counted when every renter supplies at most
    ``c = floor(n * cap / 100)`` of them, that is when
    ``sum(min(jobs, c)) >= n``. For each ``c`` the ``n`` that share it form one
    range, so the answer is the best of those ranges. ``c`` runs up to the
    largest any count can have, ``floor(total * cap / 100)``: with many small
    renters that is well above the largest renter's own count, and stopping
    there counted 7 of 30 one-job renters.
    """
    counts = [n for n in per_renter if n > 0]
    best = 0
    for c in range(1, sum(counts) * RENTER_SHARE_CAP_PCT // 100 + 1):
        lowest = -(-100 * c // RENTER_SHARE_CAP_PCT)
        highest = -(-100 * (c + 1) // RENTER_SHARE_CAP_PCT) - 1
        n = min(highest, sum(min(x, c) for x in counts))
        if n >= lowest:
            best = max(best, n)
    return best


def counted_jobs(history: Any) -> int:
    """Counted jobs in an account's history (ended, ran 10 minutes, capped per renter)."""
    per: dict[str, int] = {}
    for job in history.jobs:
        if job.run_seconds >= COUNTED_JOB_MIN_SECONDS:
            per[job.renter] = per.get(job.renter, 0) + 1
    return capped_count(list(per.values()))


def clean_days(history: Any) -> int:
    """Calendar days, ending today, since the last drop (or since first hosting)."""
    hosted = history.hosted_days()
    if not hosted:
        return 0
    dropped = [d.day for d in history.days if d.drops]
    if dropped:
        return max(0, (history.today - dropped[-1]).days)
    return (history.today - hosted[0]).days + 1


def _success(history: Any) -> float | None:
    """30-day success; with no job ended in 30 days, the lifetime rate."""
    pct = history.success_pct(RATE_WINDOW_DAYS)
    return pct if pct is not None else history.success_pct(None)


def facts(history: Any) -> dict:
    """What the ladder decided on, kept with each change.

    Days hosted are completed UTC days, as the badges count them: today is
    not over, so a host admitted at 23:59 is not 30 days hosted 28 days later.
    """
    return {
        "days_hosted": len(history.hosted_days(completed_only=True)),
        "counted_jobs": counted_jobs(history),
        "success_pct": _success(history),
        "uptime_30d_pct": history.uptime_pct(RATE_WINDOW_DAYS),
        "clean_days": clean_days(history),
        "drops_30d": history.drops_in(30),
        "drops_60d": history.drops_in(60),
        "drops_120d": history.drops_in(120),
    }


def requirements(tier: str, f: dict) -> list[dict]:
    """``TierRequirement`` rows for one tier against the facts ``f``.

    A row also says what counts toward it, from this module's own rules, so the
    profile can tell a host how to meet it without a second copy of them.
    """
    c = CRITERIA.get(tier)
    if c is None:
        return []
    success = f["success_pct"]
    rows = [
        {
            "key": "days_hosted",
            "target": c.days_hosted,
            "current": f["days_hosted"],
            "met": f["days_hosted"] >= c.days_hosted,
        },
        {
            "key": "counted_jobs",
            "target": c.counted_jobs,
            "current": f["counted_jobs"],
            "met": f["counted_jobs"] >= c.counted_jobs,
            "min_minutes": COUNTED_JOB_MIN_SECONDS // 60,
            "max_renter_pct": RENTER_SHARE_CAP_PCT,
        },
        {
            "key": "success_pct",
            "target": c.success_pct,
            "current": success if success is not None else 0,
            "met": success is not None and success >= c.success_pct,
            "window_days": RATE_WINDOW_DAYS,
        },
    ]
    if c.uptime_pct is not None:
        uptime = f["uptime_30d_pct"]
        rows.append(
            {
                "key": "uptime_pct",
                "target": c.uptime_pct,
                "current": uptime if uptime is not None else 0,
                "met": uptime is not None and uptime >= c.uptime_pct,
                "window_days": RATE_WINDOW_DAYS,
            }
        )
    rows.append(
        {
            "key": "no_drops_days",
            "target": c.no_drops_days,
            "current": f["clean_days"],
            "met": f["clean_days"] >= c.no_drops_days,
        }
    )
    return rows


def qualifies(tier: str, f: dict) -> bool:
    return tier == "operator" or all(r["met"] for r in requirements(tier, f))


def demoted_tier(tier: str, f: dict) -> str:
    """The tier after demotion for cause, stepping down while a cause holds."""
    while tier in DEMOTION:
        drops, days = DEMOTION[tier]
        if f.get(f"drops_{days}d", 0) < drops:
            break
        tier = TIER_KEYS[RANK[tier] - 1]
    return tier


def decide(current: str, f: dict) -> tuple[str, str] | None:
    """(new tier, reason) when the facts change the tier, else None."""
    lower = demoted_tier(current, f)
    if lower != current:
        return lower, "demoted_for_cause"
    best = max((t for t in TIER_KEYS if qualifies(t, f)), key=RANK.__getitem__)
    if RANK[best] > RANK[current]:
        return best, "promoted"
    return None


# ── Reading and writing tier history ─────────────────────────────────


def _rows(cur: Any, user_id: str) -> list[dict]:
    cur.execute(
        """SELECT tier, cut_bps, reason, EXTRACT(EPOCH FROM effective_at) AS at
             FROM provider_tier_history WHERE user_id = %s ORDER BY effective_at, id""",
        (user_id,),
    )
    return [dict(r) for r in cur.fetchall()]


def tiers_at(cur: Any, user_ids: Any, at: float) -> dict[str, str]:
    """Each account's tier in force at ``at``, in one query.

    An account with no tier recorded by then (before its first admission) is
    left out. ``idx_provider_tier_history_user`` serves the ``DISTINCT ON``.
    """
    ids = sorted({str(user_id) for user_id in user_ids if user_id})
    if not ids:
        return {}
    cur.execute(
        """SELECT DISTINCT ON (user_id) user_id, tier FROM provider_tier_history
            WHERE user_id = ANY(%s) AND effective_at <= to_timestamp(%s)
            ORDER BY user_id, effective_at DESC, id DESC""",
        (ids, float(at)),
    )
    return {str(row["user_id"]): str(row["tier"]) for row in cur.fetchall()}


def tier_at(cur: Any, user_id: str, at: float) -> str | None:
    """The tier in force at ``at``; None before the account's first admission."""
    return tiers_at(cur, [user_id], at).get(str(user_id)) if user_id else None


def cuts_at(cur: Any, user_ids: Any, at: float) -> dict[str, int]:
    """Each account's platform cut on a charge at ``at``, its tier's then, in one query.

    The one reader of the cut an account pays: the split of a charge (as of
    when it was made) and every figure that shows what a host keeps (now).
    An account with no tier yet pays the base cut.
    """
    ids = {str(user_id) for user_id in user_ids if user_id}
    tiers = tiers_at(cur, ids, at)
    return {user_id: cut_bps_for(tiers.get(user_id)) for user_id in ids}


def current_cuts(cur: Any, user_ids: Any, *, now: float | None = None) -> dict[str, int]:
    """Each account's platform cut now (:func:`cuts_at`)."""
    return cuts_at(cur, user_ids, time.time() if now is None else now)


def _admitted_at(cur: Any, user: dict) -> float | None:
    from track_record import first_admissions_of

    return first_admissions_of(cur, user)


def _user(cur: Any, user_id: str) -> dict | None:
    cur.execute(
        "SELECT user_id, email, customer_id, provider_id, created_at FROM users WHERE user_id = %s",
        (user_id,),
    )
    row = cur.fetchone()
    return dict(row) if row else None


def current(cur: Any, user_id: str, *, now: float | None = None) -> tuple[str, int] | None:
    """(tier, cut in bps) in force now; None when the account was never admitted."""
    at = now if now is not None else time.time()
    tier = tier_at(cur, user_id, at)
    if tier is None:
        user = _user(cur, user_id)
        if user is None or _admitted_at(cur, user) is None:
            return None
        tier = "operator"
    return tier, cut_bps_for(tier)


def _write(cur: Any, user_id: str, tier: str, reason: str, at: float, snapshot: dict) -> None:
    cur.execute(
        """INSERT INTO provider_tier_history (user_id, tier, cut_bps, reason, facts, effective_at)
           VALUES (%s, %s, %s, %s, %s::jsonb, to_timestamp(%s))""",
        (user_id, tier, cut_bps_for(tier), reason, json.dumps(snapshot), float(at)),
    )


def evaluate(cur: Any, user: dict, *, now: float | None = None, history: Any = None) -> str | None:
    """Bring one account's tier in line with its record; returns the new tier, if any.

    Writes the ``admitted`` row at the account's first admission (the real
    moment, from the admission records) the first time it is seen. Serialised
    per account, so two runs cannot both promote.
    """
    from track_record import history as load_history

    user_id = str(user.get("user_id") or "")
    if not user_id:
        return None
    at = now if now is not None else time.time()
    cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"ladder:{user_id}",))
    rows = _rows(cur, user_id)
    if not rows:
        admitted = _admitted_at(cur, user)
        if admitted is None:
            return None
        _write(cur, user_id, "operator", "admitted", min(admitted, at), {})
        rows = _rows(cur, user_id)
    in_force = [r for r in rows if float(r["at"]) <= at]
    tier = str(in_force[-1]["tier"]) if in_force else "operator"
    h = history if history is not None else load_history(cur, user, now=at, fresh=True)
    snapshot = facts(h)
    change = decide(tier, snapshot)
    if change is None:
        return None
    new, reason = change
    _write(cur, user_id, new, reason, at, snapshot)
    log.info("ladder: account %s %s to %s", user_id, reason, new)
    return new


# ── The profile's view ───────────────────────────────────────────────


#: An account with no admitted host has done nothing toward any tier yet.
_NOTHING_YET = {
    "days_hosted": 0,
    "counted_jobs": 0,
    "success_pct": None,
    "uptime_30d_pct": None,
    "clean_days": 0,
}


def road_ahead() -> dict:
    """The tiers an account with no admitted host would climb: ``{"steps": [TierStep]}``.

    The same keep shares, requirements, perks and unlocks as :func:`ladder_view`,
    with nothing reached: the first tier is next and the rest are ahead. The
    profile shows it to its owner, so a page with no machine on it still shows
    what hosting unlocks instead of nothing.
    """
    steps = []
    for key in TIER_KEYS:
        backdrop, frame = UNLOCKS[key]
        steps.append(
            {
                "key": key,
                "status": "next" if key == TIER_KEYS[0] else "ahead",
                "keeps_bps": 10_000 - cut_bps_for(key),
                "since": None,
                "requirements": requirements(key, _NOTHING_YET),
                "perks": list(PERKS[key]),
                "unlocks": {"backdrop": backdrop, "frame": frame},
            }
        )
    return {"steps": steps}


def _iso(at: float | None) -> str | None:
    if at is None:
        return None
    return dt.datetime.fromtimestamp(float(at), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ladder_view(cur: Any, user: dict, *, now: float | None = None) -> dict | None:
    """``Ladder`` for the profile; None when the account has never had an admitted host."""
    from track_record import history as load_history

    user_id = str(user.get("user_id") or "")
    at = now if now is not None else time.time()
    rows = [r for r in _rows(cur, user_id) if float(r["at"]) <= at]
    admitted = _admitted_at(cur, user)
    if not rows and admitted is None:
        return None
    tier = str(rows[-1]["tier"]) if rows else "operator"
    f = facts(load_history(cur, user, now=now))
    steps = []
    for key in TIER_KEYS:
        rank, mine = RANK[key], RANK[tier]
        status = (
            "earned"
            if rank < mine
            else "current" if rank == mine else "next" if rank == mine + 1 else "ahead"
        )
        reached = [float(r["at"]) for r in rows if RANK[str(r["tier"])] >= rank]
        if key == "operator" and admitted is not None:
            reached.append(admitted)
        backdrop, frame = UNLOCKS[key]
        steps.append(
            {
                "key": key,
                "status": status,
                "keeps_bps": 10_000 - cut_bps_for(key),
                "since": _iso(min(reached)) if reached else None,
                "requirements": requirements(key, f),
                "perks": list(PERKS[key]),
                "unlocks": {"backdrop": backdrop, "frame": frame},
            }
        )
    return {"current": tier, "steps": steps}
