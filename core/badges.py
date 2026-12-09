"""Host badges: the catalog, who earned what, and when.

A badge is earned once and kept (``user_badges``). Each is read from the track
record (``hosts/track_record.py``), and ``earned_at`` is the moment the record
shows it was reached, not the moment this code first noticed: the hour served
time crossed 100 hours, the end of the 30th clean day, the end of the first
24-hour job.

``founding`` goes to the first ``FOUNDING_COHORT_SIZE`` outside host accounts
by first admission (``core/release_facts.py`` decides the number), with
Xcelsior's own accounts left out. It is a title and a badge, not a tier floor.
"""

from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass
from typing import Any

DAY = 86_400
#: Fewer host accounts than this, and "held by n%" says nothing.
MIN_HOSTS_FOR_SHARE = 20


@dataclass(frozen=True)
class BadgeDef:
    key: str
    rarity: str
    #: (threshold, unit) for copy; None when the badge has no measure.
    requirement: tuple[float, str] | None


CATALOG: tuple[BadgeDef, ...] = (
    BadgeDef("founding", "legendary", None),
    BadgeDef("first_light", "common", (1, "jobs")),
    BadgeDef("century", "common", (100, "hours")),
    BadgeDef("hours_1k", "rare", (1_000, "hours")),
    BadgeDef("hours_5k", "epic", (5_000, "hours")),
    BadgeDef("clean_30", "rare", (30, "days")),
    BadgeDef("clean_60", "epic", (60, "days")),
    BadgeDef("clean_90", "epic", (90, "days")),
    BadgeDef("always_on", "rare", (99.5, "percent")),
    BadgeDef("marathon", "epic", (24, "hours")),
    BadgeDef("one_year", "epic", (365, "days")),
)
BADGE_KEYS = tuple(b.key for b in CATALOG)

#: Always On: this uptime, over this many consecutive whole days, each watched
#: from start to end.
ALWAYS_ON_PCT = 99.5
ALWAYS_ON_DAYS = 30
#: Marathon: one renter job this long that the host did not drop.
MARATHON_SECONDS = 24 * 3600


def _iso(at: float | None) -> str | None:
    if at is None:
        return None
    return dt.datetime.fromtimestamp(float(at), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _day_end(day: dt.date) -> float:
    return dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp() + DAY


# ── Founding ─────────────────────────────────────────────────────────


#: The cohort is read on every profile view; it changes only when a host is
#: admitted, so a public read may reuse it for this long.
COHORT_CACHE_SECONDS = 60
_cohort_cache: tuple[float, dict[str, float]] | None = None


def founding_cohort(cur: Any, *, fresh: bool = False) -> dict[str, float]:
    """user_id -> first admission, for every account in the founding cohort.

    Accounts that already hold the badge keep it; the rest of the cohort is
    the earliest outside accounts by first admission. ``fresh`` skips the
    short cache that profile reads share (the awarding task always reads it).
    """
    global _cohort_cache
    hit = _cohort_cache
    if not fresh and hit is not None and time.time() - hit[0] < COHORT_CACHE_SECONDS:
        return hit[1]
    cohort = _founding_cohort(cur)
    _cohort_cache = (time.time(), cohort)
    return cohort


def clear_cache() -> None:
    global _cohort_cache, _numbers_cache
    _cohort_cache = None
    _numbers_cache = None


def _outside_accounts(cur: Any, user_ids: Any) -> set[str]:
    """The accounts among *user_ids* that are neither Xcelsior's own nor synthetic."""
    from provider_payouts import _platform_account
    from synthetic_accounts import is_synthetic_user

    if not user_ids:
        return set()
    cur.execute(
        """SELECT user_id, email, role, is_admin, email_verified, preferences
             FROM users WHERE user_id = ANY(%s)""",
        (sorted(user_ids),),
    )
    return {
        str(r["user_id"])
        for r in cur.fetchall()
        if not _platform_account(dict(r)) and not is_synthetic_user(dict(r))
    }


def _founding_cohort(cur: Any) -> dict[str, float]:
    from release_facts import FOUNDING_COHORT_SIZE
    from track_record import first_admissions

    admitted = first_admissions(cur)
    cur.execute("""SELECT user_id, EXTRACT(EPOCH FROM earned_at) AS at FROM user_badges
            WHERE badge_key = 'founding'""")
    holders = {str(r["user_id"]): float(r["at"]) for r in cur.fetchall()}
    if not admitted and not holders:
        return holders
    outside = _outside_accounts(cur, admitted)
    cohort = dict(holders)
    for user_id, at in sorted(admitted.items(), key=lambda kv: (kv[1], kv[0])):
        if len(cohort) >= FOUNDING_COHORT_SIZE:
            break
        if user_id in outside and user_id not in cohort:
            cohort[user_id] = at
    return cohort


def is_founding(cur: Any, user_id: str) -> bool:
    return bool(user_id) and user_id in founding_cohort(cur)


# ── Card numbers ─────────────────────────────────────────────────────

_numbers_cache: tuple[float, dict[str, int]] | None = None


def host_numbers(cur: Any, *, fresh: bool = False) -> dict[str, int]:
    """user_id -> the account's number on its card (``N° 0007``), from 1.

    Outside host accounts in the order they were first admitted, with the
    founding cohort first in its own order, so the first
    ``FOUNDING_COHORT_SIZE`` numbers are the Founding badge. Xcelsior's own and
    synthetic accounts, and accounts that never had a host admitted, have no
    number. Shares the cohort's short cache.
    """
    global _numbers_cache
    hit = _numbers_cache
    if not fresh and hit is not None and time.time() - hit[0] < COHORT_CACHE_SECONDS:
        return hit[1]
    from track_record import first_admissions

    cohort = founding_cohort(cur, fresh=fresh)
    admitted = first_admissions(cur)
    outside = _outside_accounts(cur, admitted)
    order = sorted(cohort, key=lambda uid: (cohort[uid], uid))
    order += sorted(
        (uid for uid in outside if uid not in cohort), key=lambda uid: (admitted[uid], uid)
    )
    numbers = {uid: n for n, uid in enumerate(order, start=1)}
    _numbers_cache = (time.time(), numbers)
    return numbers


# ── Earned moments from the record ───────────────────────────────────


def _served_crossing(spans: list[tuple[str, float, float, float]], target: float) -> float | None:
    """When cumulative GPU-seconds served first reached ``target``."""
    events: list[tuple[float, float]] = []
    for _host, start, end, rate in spans:
        if end > start and rate > 0:
            events.append((start, rate))
            events.append((end, -rate))
    events.sort()
    total = rate = 0.0
    last = None
    for at, delta in events:
        if last is not None and rate > 0:
            gained = rate * (at - last)
            if total + gained >= target:
                return last + (target - total) / rate
            total += gained
        rate = max(0.0, rate + delta)
        last = at
    return None


def _earned(h: Any) -> dict[str, float]:
    """Badge key -> the moment the record shows it was reached (founding aside)."""
    out: dict[str, float] = {}
    first_done = next((j for j in h.jobs if j.outcome == "completed"), None)
    if first_done is not None:
        out["first_light"] = first_done.ended
    for key, hours in (("century", 100), ("hours_1k", 1_000), ("hours_5k", 5_000)):
        at = _served_crossing(h.spans, hours * 3600.0)
        if at is not None and at <= h.now:
            out[key] = at
    _, _, marks = h.streaks(completed_only=True)
    for key, days in (("clean_30", 30), ("clean_60", 60), ("clean_90", 90)):
        hit = next((day for day, run in marks if run == days), None)
        if hit is not None:
            out[key] = _day_end(hit)
    hosted = h.hosted_days(completed_only=True)
    if len(hosted) >= 365:
        out["one_year"] = _day_end(hosted[364])
    marathon = next(
        (
            j
            for j in h.jobs
            if j.run_seconds >= MARATHON_SECONDS and j.outcome not in ("drop", "hardware")
        ),
        None,
    )
    if marathon is not None:
        out["marathon"] = marathon.ended
    window = _always_on_window(h)
    if window is not None:
        out["always_on"] = _day_end(window)
    return out


def _whole_days(h: Any) -> list[Any]:
    """Completed days watched from start to end, in order."""
    return [d for d in h.days if d.day < h.today and d.observed >= DAY]


def _always_on_window(h: Any) -> dt.date | None:
    """Last day of the first run of 30 consecutive whole days at >= 99.5% uptime."""
    days = _whole_days(h)
    for n in range(len(days) - ALWAYS_ON_DAYS + 1):
        run = days[n : n + ALWAYS_ON_DAYS]
        if (run[-1].day - run[0].day).days != ALWAYS_ON_DAYS - 1:
            continue
        observed = sum(d.observed for d in run)
        down = sum(d.down for d in run)
        if observed > 0 and 100.0 * (observed - down) / observed >= ALWAYS_ON_PCT:
            return run[-1].day
    return None


def _always_on_progress(h: Any) -> int:
    """Consecutive whole days, ending yesterday, at >= 99.5% uptime together."""
    days = _whole_days(h)
    best = 0
    expected = h.today - dt.timedelta(days=1)
    observed = down = 0
    for d in reversed(days):
        if d.day != expected:
            break
        observed += d.observed
        down += d.down
        if 100.0 * (observed - down) / observed < ALWAYS_ON_PCT:
            break
        best += 1
        expected -= dt.timedelta(days=1)
    return best


def _progress(key: str, h: Any) -> dict | None:
    """Where the account stands toward a badge it does not hold."""
    if key == "first_light":
        return {"current": 0, "target": 1, "unit": "jobs"}
    if key in ("century", "hours_1k", "hours_5k"):
        target = {"century": 100, "hours_1k": 1_000, "hours_5k": 5_000}[key]
        return {"current": round(h.served_seconds() / 3600, 1), "target": target, "unit": "hours"}
    if key in ("clean_30", "clean_60", "clean_90"):
        current, _, _ = h.streaks()
        return {"current": current, "target": int(key.split("_")[1]), "unit": "days"}
    if key == "one_year":
        return {"current": len(h.hosted_days()), "target": 365, "unit": "days"}
    if key == "always_on":
        return {"current": _always_on_progress(h), "target": ALWAYS_ON_DAYS, "unit": "days"}
    if key == "marathon":
        longest = max(
            (j.run_seconds for j in h.jobs if j.outcome not in ("drop", "hardware")), default=0.0
        )
        return {"current": round(longest / 3600, 1), "target": 24, "unit": "hours"}
    return None


# ── Awarding and reading ─────────────────────────────────────────────


def award(cur: Any, user: dict, *, now: float | None = None, history: Any = None) -> list[str]:
    """Record every badge the account's record shows it has reached; returns new keys."""
    from track_record import history as load_history

    user_id = str(user.get("user_id") or "")
    if not user_id:
        return []
    h = history if history is not None else load_history(cur, user, now=now, fresh=True)
    earned = _earned(h)
    cohort = founding_cohort(cur, fresh=True)
    if user_id in cohort:
        earned["founding"] = cohort[user_id]
    new: list[str] = []
    for key, at in sorted(earned.items()):
        cur.execute(
            """INSERT INTO user_badges (user_id, badge_key, earned_at)
               VALUES (%s, %s, to_timestamp(%s))
               ON CONFLICT DO NOTHING RETURNING badge_key""",
            (user_id, key, float(at)),
        )
        if cur.fetchone():
            new.append(key)
    return new


def _held_by(cur: Any) -> dict[str, float] | None:
    """Badge key -> share of host accounts holding it; None with too few hosts."""
    cur.execute("SELECT COUNT(DISTINCT user_id) AS n FROM provider_tier_history")
    row = cur.fetchone()
    hosts = int(row["n"]) if row else 0
    if hosts < MIN_HOSTS_FOR_SHARE:
        return None
    cur.execute("""SELECT b.badge_key, COUNT(*) AS n FROM user_badges b
            WHERE EXISTS (SELECT 1 FROM provider_tier_history t WHERE t.user_id = b.user_id)
            GROUP BY b.badge_key""")
    return {str(r["badge_key"]): round(100.0 * int(r["n"]) / hosts, 1) for r in cur.fetchall()}


def badges_view(cur: Any, user: dict, *, now: float | None = None) -> list[dict]:
    """Every ``Badge`` in the catalog, with this account's status.

    Exactly one badge not yet held is ``next``: the one the account is
    furthest toward.
    """
    from track_record import history as load_history

    user_id = str(user.get("user_id") or "")
    at = now if now is not None else time.time()
    cur.execute(
        """SELECT badge_key, EXTRACT(EPOCH FROM earned_at) AS at FROM user_badges
            WHERE user_id = %s AND earned_at <= to_timestamp(%s)""",
        (user_id, at),
    )
    stored = {str(r["badge_key"]): float(r["at"]) for r in cur.fetchall()}
    h = load_history(cur, user, now=now)
    earned = {**_earned(h), **stored}
    if "founding" not in earned and is_founding(cur, user_id):
        earned["founding"] = founding_cohort(cur)[user_id]
    shares = _held_by(cur)
    out: list[dict] = []
    for b in CATALOG:
        held = b.key in earned
        out.append(
            {
                "key": b.key,
                "status": "earned" if held else "locked",
                "earned_at": _iso(earned[b.key]) if held else None,
                "progress": None if held else _progress(b.key, h),
                "rarity": b.rarity,
                "held_by_pct": (shares or {}).get(b.key, 0.0) if shares is not None else None,
                "requirement": (
                    {"value": b.requirement[0], "unit": b.requirement[1]} if b.requirement else None
                ),
            }
        )
    candidates = [
        (min(1.0, p["current"] / p["target"]) if p["target"] else 0.0, -n, n)
        for n, p in ((n, b["progress"]) for n, b in enumerate(out))
        if p is not None
    ]
    if candidates:
        _, _, best = max(candidates)
        out[best]["status"] = "next"
    return out
