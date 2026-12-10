"""Public profiles: what a person publishes at ``xcelsior.ca/@handle``, and the rules around it.

A profile is the person's choices (``user_profiles``: card art, frame, title,
showcase, tagline, about, links, what to show) laid over the facts the
platform records about them. The facts are never stored here and never
entered by hand: stats, record, ladder, badges, protection and host status
come from ``hosts/track_record.py``; this module only composes them and decides
who may see what.

The shapes match ``api/frontend/src/lib/profile-api.ts`` field for field.

**Who sees a profile.** A private profile, or a handle with no profile row, is
not found for everyone but its owner, who always gets their own (so they can
build it before publishing). Earnings are shown only to the owner unless the
owner chose to show them. Presence is shown only when the owner allows it.

**What a person may choose.** Card art, frames and titles unlock with the
tier (and the nebula art with a pod); the showcase holds up to three earned
badges. A choice that is no longer unlocked (a demotion for cause, a pod taken
apart) is not deleted, it is simply not shown until it unlocks again.

**A partner's path.** LISTED, VERIFIED BY JOBS, CORE, each with the moment it
was reached. Listed is when an admin first made the account a partner
(``user_profiles.partner_since``, written once). Verified by jobs is derived,
never stored: the end of the first completed counted job on a host the partner
owns. Core is an operator's placement (``user_profiles.core_since``), set and
cleared by an admin, and only for a partner a job has verified. A partner's
card number follows the order partners were listed.

**Reviews.** Only the renter of an ended job of at least ten minutes on one of
this person's hosts may review it, once, within ninety days of it ending. Each
review keeps its own stars; nothing here averages them (owner ruling
2026-12-09), and praise is counted per tag.

**Cost.** A public read is one pooled connection. The composed public payload
is cached in process for ``CACHE_TTL_SEC`` per person; everything that depends
on the viewer (owner, earnings, stars, presence, blocks) is applied after the
cache, so the cached copy is the same for every viewer.
"""

from __future__ import annotations

import copy
import threading
import time
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator
from urllib.parse import urlsplit
import re

from psycopg import sql

#: How long a composed public profile is reused before it is composed again.
CACHE_TTL_SEC = 60
#: Last seen this recently reads as online.
ONLINE_WINDOW_SEC = 120
#: A job shorter than this cannot be reviewed (and is not a counted job).
REVIEW_MIN_JOB_SECONDS = 600
#: A job can be reviewed for this long after it ended.
REVIEW_WINDOW_DAYS = 90
REVIEW_BODY_MAX = 1000
REPLY_MAX = 600
REVIEWS_PAGE_SIZE = 20
#: Reviews one account may post per hour.
REVIEW_RATE_LIMIT = 10
REVIEW_RATE_WINDOW_SEC = 3600
SHOWCASE_MAX = 3
TAGLINE_MAX = 120
ABOUT_MAX = 1200
WEBSITE_MAX = 200
PARTNER_FACTS_MAX = 24
PARTNER_FACT_VALUE_MAX = 200
REGULARS_MAX = 48
TEAM_MAX = 48
STARRED_MAX = 100
PUBLIC_INDEX_MAX = 5000

#: The ladder, lowest first. Mirrors ``provider_tier_history.tier`` (184).
TIERS = ("operator", "veteran", "elite", "zenith")
BACKDROPS = ("grid", "aurora", "foil", "nebula")
#: What each card art needs: a tier reached, a pod, or nothing.
BACKDROP_REQUIRES: dict[str, str | None] = {
    "grid": None,
    "aurora": "veteran",
    "foil": "elite",
    "nebula": "pod",
}
#: Verified GPUs racked that make a pod: one, so a single card already has a
#: rack to fill (owner, 2026-12-10; it was two).
POD_MIN_GPUS = 1
REVIEW_TAGS = ("uptime", "speed", "card_choice", "value")
KINDS = ("member", "partner")
#: A partner's path, in the order the profile draws it. Mirrors ``PartnerStage``
#: in ``profile-api.ts``.
PARTNER_STAGES = ("listed", "verified", "core")
#: A job in one of these phases has ended.
ENDED_PHASES = ("succeeded", "failed", "stopped")

_GITHUB_RE = re.compile(r"^[A-Za-z0-9](-?[A-Za-z0-9]){0,38}$")
_HUGGINGFACE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_FACT_KEY_RE = re.compile(r"^[a-z0-9_]{2,40}$")

#: The account columns a profile reads (never credentials), as ``u.<column>``.
#: Composed with ``psycopg.sql`` so no identifier is ever spliced into a string.
USER_FIELDS = (
    "user_id",
    "email",
    "name",
    "role",
    "customer_id",
    "provider_id",
    "country",
    "province",
    "team_id",
    "created_at",
    "is_admin",
    "email_verified",
    "account_type",
    "business_name",
    "business_display_name",
    "username",
    "username_changed_at",
    "last_seen_at",
)
_USER_COLUMNS = sql.SQL(", ").join(sql.Identifier("u", f) for f in USER_FIELDS)

REVIEW_FIELDS = (
    "review_id",
    "job_id",
    "reviewer_id",
    "host_user_id",
    "gpu_model",
    "job_seconds",
    "job_ended_at",
    "stars",
    "body",
    "reply",
    "replied_at",
    "created_at",
)
_REVIEW_COLUMNS = sql.SQL(", ").join(sql.Identifier("r", f) for f in REVIEW_FIELDS)


class ProfileError(Exception):
    """A refusal the API reports with its status and a key the page translates."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def _not_found() -> ProfileError:
    return ProfileError(404, "not_found", "No public profile with that handle")


# ── Connections ───────────────────────────────────────────────────────


@contextmanager
def cursor() -> Iterator[Any]:
    """One pooled connection with a dict-row cursor, committed on success."""
    from psycopg.rows import dict_row

    from db import pg_connection

    with pg_connection() as conn:
        try:
            with conn.cursor(row_factory=dict_row) as cur:
                yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def _track_record() -> Any:
    """``hosts/track_record.py``: every fact a profile shows about hosting."""
    import track_record

    return track_record


def site_origin() -> str:
    """The public site, as every other public link is built (``XCELSIOR_BASE_URL``)."""
    from product_updates import base_url

    return base_url()


# ── Small helpers ─────────────────────────────────────────────────────


def iso(value: Any) -> str | None:
    """UTC ISO 8601 for a timestamp column or an epoch number."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        value = datetime.fromtimestamp(float(value), tz=timezone.utc)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return str(value)


def display_name(user: dict) -> str:
    """The business display name for a business, else the person's name, else the handle."""
    if user.get("account_type") == "business":
        business = str(user.get("business_display_name") or "").strip()
        if business:
            return business
    name = str(user.get("name") or "").strip()
    return name or str(user.get("username") or "")


def tier_index(tier: str | None) -> int:
    return TIERS.index(tier) if tier in TIERS else -1


def _clean_line(raw: str) -> str:
    from business_profile import _clean_line as clean

    return clean(raw)


def _clean_text(raw: str) -> str:
    """Several lines of visible text: line breaks kept, other control characters dropped."""
    text = unicodedata.normalize("NFC", str(raw or "")).replace("\r\n", "\n").replace("\r", "\n")
    kept = []
    for ch in text:
        if ch == "\n" or ch == "\t":
            kept.append(" " if ch == "\t" else ch)
        elif unicodedata.category(ch)[0] != "C" or ch in "‌‍":
            kept.append(ch)
    lines = [" ".join(line.split()) for line in "".join(kept).split("\n")]
    out = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", out)


def avatar_path(handle: str, version: float | int | None) -> str | None:
    if version is None:
        return None
    return f"/api/profiles/{handle}/avatar?v={int(version)}"


def _avatar_versions(cur: Any, user_ids: list[str]) -> dict[str, float]:
    if not user_ids:
        return {}
    cur.execute(
        "SELECT user_id, updated_at FROM user_avatars WHERE user_id = ANY(%(ids)s)",
        {"ids": list(user_ids)},
    )
    return {str(r["user_id"]): float(r["updated_at"] or 0) for r in cur.fetchall()}


# ── The cache ─────────────────────────────────────────────────────────

_CACHE: dict[str, tuple[float, dict]] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 4096


def _cache_get(user_id: str) -> dict | None:
    with _CACHE_LOCK:
        hit = _CACHE.get(user_id)
        if hit and hit[0] > time.monotonic():
            return hit[1]
        if hit:
            _CACHE.pop(user_id, None)
    return None


def _cache_put(user_id: str, entry: dict) -> None:
    now = time.monotonic()
    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_MAX:
            for key in [k for k, (exp, _) in _CACHE.items() if exp <= now]:
                _CACHE.pop(key, None)
            if len(_CACHE) >= _CACHE_MAX:
                _CACHE.clear()
        _CACHE[user_id] = (now + CACHE_TTL_SEC, entry)


def invalidate(user_id: str) -> None:
    """Drop this worker's cached copy (other workers' copies expire within the TTL)."""
    with _CACHE_LOCK:
        _CACHE.pop(str(user_id), None)


def clear_cache() -> None:
    global _partner_numbers_cache
    with _CACHE_LOCK:
        _CACHE.clear()
    _partner_numbers_cache = None


# ── Reading people ────────────────────────────────────────────────────


def user_by_id(cur: Any, user_id: str) -> dict | None:
    cur.execute(
        sql.SQL("SELECT {cols} FROM users u WHERE u.user_id = %(u)s").format(cols=_USER_COLUMNS),
        {"u": user_id},
    )
    row = cur.fetchone()
    return dict(row) if row else None


def profile_row(cur: Any, user_id: str) -> dict | None:
    cur.execute("SELECT * FROM user_profiles WHERE user_id = %(u)s", {"u": user_id})
    row = cur.fetchone()
    return dict(row) if row else None


def _default_profile_row(user_id: str) -> dict:
    """The row a person would get on first save: private, grid art, operator frame."""
    return {
        "user_id": user_id,
        "kind": "member",
        "is_public": False,
        "tagline": "",
        "about": "",
        "title_badge": None,
        "backdrop": "grid",
        "frame": "operator",
        "show_earnings": False,
        "show_presence": True,
        "github": "",
        "huggingface": "",
        "website": "",
        "updated_at": None,
        "partner_since": None,
        "core_since": None,
    }


def resolve_handle(cur: Any, raw: str) -> tuple[str, str] | None:
    from usernames import resolve

    return resolve(cur, raw)


# ── Title-conferring badges ───────────────────────────────────────────


def title_badges(badges: list[dict]) -> list[str]:
    """Earned badge keys the card may carry as its title, in catalog order.

    Every earned badge may be worn as a title: the badge shape the catalog
    returns (``Badge`` in profile-api.ts) carries no title flag, so there is no
    recorded fact that would set one earned badge apart from another. This is
    the one place to narrow it if the catalog ever names title badges.
    """
    return [str(b["key"]) for b in badges if b.get("status") == "earned"]


# ── Composition ───────────────────────────────────────────────────────


def _options(tier: str | None, host: dict | None, badges: list[dict], earned: list[str]) -> dict:
    reached = tier_index(tier)
    pod = int((host or {}).get("pod_count") or 0) >= POD_MIN_GPUS
    backdrops = []
    for key in BACKDROPS:
        needs = BACKDROP_REQUIRES[key]
        if needs is None:
            unlocked = True
        elif needs == "pod":
            unlocked = pod
        else:
            unlocked = reached >= tier_index(needs)
        backdrops.append({"key": key, "unlocked": unlocked, "requires": needs})
    # The operator frame is every card's own (the column's default), so it is
    # never locked; the others unlock with the tier they are named for.
    frames = [
        {"key": key, "unlocked": key == "operator" or reached >= i} for i, key in enumerate(TIERS)
    ]
    titles: list[dict] = []
    if tier in TIERS:
        titles.append({"source": "tier", "key": tier})
    titles.extend({"source": "badge", "key": key} for key in title_badges(badges))
    return {"titles": titles, "backdrops": backdrops, "frames": frames, "earned_badges": earned}


def _earned_keys(cur: Any, user_id: str, badges: list[dict]) -> list[str]:
    """Badges the catalog says are earned and that are recorded as earned (showcase needs both)."""
    cur.execute("SELECT badge_key FROM user_badges WHERE user_id = %(u)s", {"u": user_id})
    recorded = {str(r["badge_key"]) for r in cur.fetchall()}
    return [str(b["key"]) for b in badges if b.get("status") == "earned" and b["key"] in recorded]


def _showcase(cur: Any, user_id: str, earned: list[str]) -> list[str]:
    cur.execute(
        "SELECT badge_key FROM profile_showcase WHERE user_id = %(u)s ORDER BY position",
        {"u": user_id},
    )
    return [str(r["badge_key"]) for r in cur.fetchall() if r["badge_key"] in earned][:SHOWCASE_MAX]


def _gpu_models(cur: Any, host_ids: list[str]) -> list[str]:
    """Distinct GPU models across these hosts, most numerous first."""
    if not host_ids:
        return []
    cur.execute(
        """
        WITH devices AS (
            SELECT d.model FROM host_gpu_devices d
             WHERE d.host_id = ANY(%(h)s) AND d.retired_at IS NULL
               AND d.parent_gpu_device_id IS NULL AND d.model <> ''
        ), fallback AS (
            SELECT h.payload->>'gpu_model' AS model FROM hosts h
             WHERE h.host_id = ANY(%(h)s) AND COALESCE(h.payload->>'gpu_model', '') <> ''
               AND NOT EXISTS (
                   SELECT 1 FROM host_gpu_devices d
                    WHERE d.host_id = h.host_id AND d.retired_at IS NULL AND d.model <> ''
               )
        )
        SELECT model, count(*) AS n FROM (
            SELECT model FROM devices UNION ALL SELECT model FROM fallback
        ) m GROUP BY model ORDER BY n DESC, model
        """,
        {"h": host_ids},
    )
    return [str(r["model"]) for r in cur.fetchall()]


def verified_by_jobs_at(cur: Any, user: dict, host_ids: list[str]) -> float | None:
    """When the first completed counted job ended on one of *host_ids*, or None.

    The jobs are the track record's (a renter's job, paid for, that ended); a
    job counts as the ladder counts one toward a tier (it ran at least
    ``ladder.COUNTED_JOB_MIN_SECONDS``) and it completed: the host did not drop
    or lose it. The ladder's per-renter share cap limits how many jobs count,
    so it cannot apply to the first one. *host_ids* are the hosts the account
    owns now (``hosts.owner_user_id``).
    """
    from ladder import COUNTED_JOB_MIN_SECONDS

    owned = set(host_ids)
    if not owned:
        return None
    ends = [
        float(job.ended)
        for job in _track_record().history(cur, user).jobs
        if job.host_id in owned
        and job.outcome == "completed"
        and float(job.run_seconds) >= COUNTED_JOB_MIN_SECONDS
    ]
    return min(ends) if ends else None


def partner_path(cur: Any, user: dict, row: dict, host_ids: list[str]) -> list[dict]:
    """Every stage of a partner's path in order, each reached (with when) or not (None)."""
    reached = {
        "listed": row.get("partner_since"),
        "verified": verified_by_jobs_at(cur, user, host_ids),
        "core": row.get("core_since"),
    }
    return [{"stage": stage, "reached_at": iso(reached[stage])} for stage in PARTNER_STAGES]


def _partner_section(
    cur: Any, user: dict, row: dict, stats: dict | None, facts: dict, host_ids: list[str]
):
    uid = user["user_id"]
    cur.execute(
        """
        SELECT fact_key, value FROM partner_declared_facts
         WHERE user_id = %(u)s ORDER BY position, fact_key
        """,
        {"u": uid},
    )
    declared = [{"key": str(r["fact_key"]), "value": str(r["value"])} for r in cur.fetchall()]
    cur.execute(
        sql.SQL("""
        SELECT DISTINCT ON (u.user_id) {cols}, tm.role AS team_role
          FROM team_members tm
          JOIN users u ON u.user_id = tm.user_id
          JOIN user_profiles p ON p.user_id = u.user_id AND p.is_public
         WHERE tm.team_id IN (
                 SELECT team_id FROM team_members WHERE user_id = %(u)s
                 UNION SELECT team_id FROM teams WHERE owner_user_id = %(u)s
               )
           AND u.user_id <> %(u)s AND u.username IS NOT NULL
         ORDER BY u.user_id, (tm.role = 'owner') DESC, (tm.role = 'admin') DESC
         LIMIT %(n)s
        """).format(cols=_USER_COLUMNS),
        {"u": uid, "n": TEAM_MAX},
    )
    members = [dict(r) for r in cur.fetchall()]
    avatars = _avatar_versions(cur, [m["user_id"] for m in members])
    rank = {"owner": 0, "admin": 1, "member": 2, "viewer": 3}
    members.sort(key=lambda m: (rank.get(str(m["team_role"]), 4), str(m["username"])))
    team = [
        {
            "handle": str(m["username"]),
            "display_name": display_name(m),
            "avatar_url": avatar_path(str(m["username"]), avatars.get(m["user_id"])),
            "role": str(m["team_role"] or "member"),
        }
        for m in members
    ]
    stats = stats or {}
    observed = {
        "hosts": len(host_ids),
        "gpus": int(facts.get("gpus_total") or 0),
        "gpus_verified": int(facts.get("gpus_verified") or 0),
        "uptime_30d_pct": stats.get("uptime_30d_pct"),
        "job_success_pct": stats.get("job_success_pct"),
        "hours_served": stats.get("hours_served") or 0,
    }
    return {
        "declared": declared,
        "observed": observed,
        "team": team,
        "path": partner_path(cur, user, row, host_ids),
    }


_partner_numbers_cache: tuple[float, dict[str, int]] | None = None


def partner_numbers(cur: Any, *, fresh: bool = False) -> dict[str, int]:
    """user_id -> a partner's number (``N° P-003``): the order the partners were listed."""
    global _partner_numbers_cache
    hit = _partner_numbers_cache
    if not fresh and hit is not None and time.time() - hit[0] < CACHE_TTL_SEC:
        return hit[1]
    cur.execute(
        "SELECT user_id FROM user_profiles WHERE kind = 'partner' ORDER BY partner_since, user_id"
    )
    numbers = {str(r["user_id"]): n for n, r in enumerate(cur.fetchall(), start=1)}
    _partner_numbers_cache = (time.time(), numbers)
    return numbers


def card_number(cur: Any, user_id: str, kind: str) -> str | None:
    """The number printed on the card: ``P-003`` for a partner, ``0007`` for a host.

    A host's comes from ``badges.host_numbers`` (first admission, founding
    cohort first). An account that never had a host admitted has none.
    """
    if kind == "partner":
        n = partner_numbers(cur).get(user_id)
        return f"P-{n:03d}" if n else None
    from badges import host_numbers

    n = host_numbers(cur).get(user_id)
    return f"{n:04d}" if n else None


def _road_ahead() -> dict:
    from ladder import road_ahead

    return road_ahead()


def _compose(cur: Any, user: dict, prof: dict | None) -> dict:
    """The viewer-independent profile, with the owner-only figures still in it."""
    tr = _track_record()
    uid = str(user["user_id"])
    handle = str(user.get("username") or "")
    row = prof or _default_profile_row(uid)

    host = tr.host_status(cur, user)
    ladder = tr.ladder_of(cur, user)
    held = tr.current_tier(cur, uid)
    tier, keeps = (str(held[0]), 10000 - int(held[1])) if held else (None, None)
    badges = list(tr.badges_of(cur, user) or [])
    facts = tr.profile_facts(cur, user)
    protection = tr.protection_of(cur, user)
    # Hosting stats exist once the account has had a host; a renter has none.
    stats = tr.profile_stats(cur, user, include_earnings=True) if (host or ladder) else None

    earned = _earned_keys(cur, uid, badges)
    options = _options(tier, host, badges, earned)
    unlocked_backdrops = {b["key"] for b in options["backdrops"] if b["unlocked"]}
    unlocked_frames = {f["key"] for f in options["frames"] if f["unlocked"]}
    title_keys = {t["key"] for t in options["titles"] if t["source"] == "badge"}

    title: dict | None = None
    if row.get("title_badge") and row["title_badge"] in title_keys:
        title = {"source": "badge", "key": str(row["title_badge"])}
    elif tier:
        title = {"source": "tier", "key": tier}

    avatars = _avatar_versions(cur, [uid])
    host_ids: list[str] = []
    partner = None
    if row.get("kind") == "partner":
        from ownership import host_ids_owned_by

        host_ids = host_ids_owned_by(cur, user)
        partner = _partner_section(cur, user, row, stats, facts, host_ids)

    origin = site_origin()
    payload = {
        "handle": handle,
        "kind": row.get("kind") or "member",
        "card_number": card_number(cur, uid, str(row.get("kind") or "member")),
        "display_name": display_name(user),
        "avatar_url": avatar_path(handle, avatars.get(uid)) if handle else None,
        "is_public": bool(row.get("is_public")),
        "is_owner": False,
        "tagline": row.get("tagline") or "",
        "about": row.get("about") or "",
        "title": title,
        "backdrop": row["backdrop"] if row.get("backdrop") in unlocked_backdrops else "grid",
        "frame": row["frame"] if row.get("frame") in unlocked_frames else "operator",
        "links": {
            "github": row.get("github") or "",
            "huggingface": row.get("huggingface") or "",
            "website": row.get("website") or "",
        },
        "presence": {"state": "hidden", "last_seen_at": None},
        "host": host,
        "tier": tier,
        "keeps_bps": keeps,
        "stats": stats,
        "show_earnings": bool(row.get("show_earnings")),
        "facts": facts,
        "badges": badges,
        "showcase": _showcase(cur, uid, earned),
        "ladder": ladder,
        # What hosting unlocks, for an account that has never had a host admitted.
        "road_ahead": _road_ahead() if host is None and ladder is None else None,
        "protection": protection,
        "stars": {"count": 0, "starred_by_me": False},
        "viewer": {"signed_in": False, "can_message": False, "can_star": False, "blocked": False},
        "partner": partner,
        "share": {
            "url": f"{origin}/@{handle}",
            "badge_svg_url": f"{origin}/@{handle}/badge.svg",
        },
    }
    return {
        "payload": payload,
        "options": options,
        "user": user,
        "row_exists": prof is not None,
        "show_presence": bool(row.get("show_presence", True)),
        "last_seen_at": user.get("last_seen_at"),
    }


def composed(cur: Any, user: dict, *, fresh: bool = False) -> dict:
    """The cached composition for *user* (composed again when stale or *fresh*)."""
    uid = str(user["user_id"])
    if not fresh:
        hit = _cache_get(uid)
        if hit is not None:
            return hit
    entry = _compose(cur, user, profile_row(cur, uid))
    _cache_put(uid, entry)
    return entry


# ── The viewer ────────────────────────────────────────────────────────


def viewer_row(cur: Any, viewer: dict | None) -> dict | None:
    """The viewer's own account row, or None for a visitor (or a credential with no account)."""
    if not viewer:
        return None
    uid = str(viewer.get("user_id") or "")
    if not uid:
        return None
    return user_by_id(cur, uid)


def _presence(entry: dict) -> dict:
    if not entry["show_presence"]:
        return {"state": "hidden", "last_seen_at": None}
    seen = entry.get("last_seen_at")
    if isinstance(seen, datetime):
        if seen.tzinfo is None:
            seen = seen.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - seen).total_seconds()
        state = "online" if age <= ONLINE_WINDOW_SEC else "offline"
        return {"state": state, "last_seen_at": iso(seen)}
    return {"state": "offline", "last_seen_at": None}


def stars_of(cur: Any, user_id: str, viewer_id: str | None) -> dict:
    cur.execute(
        """
        SELECT count(*) AS n,
               COALESCE(bool_or(user_id = %(v)s), FALSE) AS mine
          FROM profile_stars WHERE starred_user_id = %(u)s
        """,
        {"u": user_id, "v": viewer_id or ""},
    )
    row = cur.fetchone() or {"n": 0, "mine": False}
    return {"count": int(row["n"] or 0), "starred_by_me": bool(row["mine"])}


def _blocks(cur: Any, a: str, b: str) -> tuple[bool, bool]:
    """(a blocked b, b blocked a)."""
    cur.execute(
        """
        SELECT blocker_id FROM user_blocks
         WHERE (blocker_id = %(a)s AND blocked_id = %(b)s)
            OR (blocker_id = %(b)s AND blocked_id = %(a)s)
        """,
        {"a": a, "b": b},
    )
    blockers = {str(r["blocker_id"]) for r in cur.fetchall()}
    return a in blockers, b in blockers


def for_viewer(cur: Any, entry: dict, viewer: dict | None) -> dict:
    """The payload as this viewer may see it."""
    payload = copy.deepcopy(entry["payload"])
    owner_id = str(entry["user"]["user_id"])
    viewer_id = str(viewer["user_id"]) if viewer else None
    is_owner = viewer_id == owner_id
    payload["is_owner"] = is_owner
    payload["presence"] = _presence(entry)
    stats = payload.get("stats")
    if isinstance(stats, dict) and not (is_owner or payload["show_earnings"]):
        stats["earned_micros"] = None
        stats["earned_7d_micros"] = None
    payload["stars"] = stars_of(cur, owner_id, viewer_id)
    if viewer_id and not is_owner:
        i_blocked, they_blocked = _blocks(cur, viewer_id, owner_id)
        payload["viewer"] = {
            "signed_in": True,
            "can_message": not (i_blocked or they_blocked) and bool(payload["handle"]),
            "can_star": True,
            "blocked": i_blocked,
        }
    else:
        payload["viewer"] = {
            "signed_in": viewer_id is not None,
            "can_message": False,
            "can_star": False,
            "blocked": False,
        }
    return payload


def visible(entry: dict, viewer: dict | None) -> bool:
    """A profile is seen by its owner, and by everyone else once it is public."""
    if viewer and str(viewer["user_id"]) == str(entry["user"]["user_id"]):
        return True
    return bool(entry["row_exists"] and entry["payload"]["is_public"])


def _target(cur: Any, raw_handle: str, viewer: dict | None) -> dict:
    """The composed entry behind a handle, or not found for this viewer."""
    found = resolve_handle(cur, raw_handle)
    if not found:
        raise _not_found()
    user = user_by_id(cur, found[0])
    if not user:
        raise _not_found()
    is_owner = bool(viewer and str(viewer["user_id"]) == str(user["user_id"]))
    entry = composed(cur, user, fresh=is_owner)
    if not visible(entry, viewer):
        raise _not_found()
    return entry


def public_profile(cur: Any, raw_handle: str, viewer: dict | None) -> dict:
    """``GET /api/profiles/{handle}``. A held old handle answers under the current one."""
    return for_viewer(cur, _target(cur, raw_handle, viewer), viewer)


def daily_uptime_pct(observed: int, down: int) -> float | None:
    """One day's uptime: the observed time not down. None when nothing was observed."""
    if observed <= 0:
        return None
    up = observed - min(max(down, 0), observed)
    return round(100 * up / observed, 2)


def with_daily_uptime(record: dict, days: Any) -> dict:
    """Each calendar day of *record* with ``uptime_pct`` from that day's facts.

    *days* are the account's ``host_daily_facts`` totals across its hosts
    (``track_record.history().days``). A day with no observation is a gap
    (None), never 0 or 100.
    """
    facts = {str(d.day.isoformat()): d for d in days}
    for entry in record.get("days", []):
        d = facts.get(str(entry.get("day")))
        entry["uptime_pct"] = daily_uptime_pct(d.observed, d.down) if d is not None else None
    return record


def profile_record(cur: Any, raw_handle: str, viewer: dict | None) -> dict:
    entry = _target(cur, raw_handle, viewer)
    tr = _track_record()
    record = tr.profile_record(cur, entry["user"])
    return with_daily_uptime(record, getattr(tr.history(cur, entry["user"]), "days", []))


# ── My profile ────────────────────────────────────────────────────────


def my_profile(cur: Any, me: dict) -> dict:
    """``GET /api/profiles/me``: the owner's own profile and what they may choose. Writes nothing."""
    entry = composed(cur, me, fresh=True)
    handle = me.get("username") or None
    return {
        "handle": handle,
        "profile": for_viewer(cur, entry, me) if handle else None,
        "options": entry["options"],
    }


def normalize_github(raw: str) -> str:
    value = str(raw or "").strip()
    for prefix in ("https://", "http://"):
        if value.lower().startswith(prefix):
            value = value[len(prefix) :]
    lowered = value.lower()
    for host in ("www.github.com/", "github.com/"):
        if lowered.startswith(host):
            value = value[len(host) :]
            break
    value = value.lstrip("@").strip("/")
    if value and not _GITHUB_RE.fullmatch(value):
        raise ProfileError(422, "invalid_github", "Enter a GitHub username")
    return value


def normalize_huggingface(raw: str) -> str:
    value = str(raw or "").strip()
    for prefix in ("https://", "http://"):
        if value.lower().startswith(prefix):
            value = value[len(prefix) :]
    lowered = value.lower()
    for host in ("www.huggingface.co/", "huggingface.co/", "hf.co/"):
        if lowered.startswith(host):
            value = value[len(host) :]
            break
    value = value.lstrip("@").strip("/")
    if value and not _HUGGINGFACE_RE.fullmatch(value):
        raise ProfileError(422, "invalid_huggingface", "Enter a Hugging Face username")
    return value


def validate_website(raw: str) -> str:
    """An ``https://`` address or a bare domain, kept as entered (trimmed)."""
    from business_profile import normalize_website

    value = str(raw or "").strip()
    if not value:
        return ""
    if len(value) > WEBSITE_MAX:
        raise ProfileError(422, "invalid_website", "The website is too long")
    if "://" in value and urlsplit(value).scheme.lower() != "https":
        raise ProfileError(422, "invalid_website", "The website must start with https://")
    try:
        normalize_website(value)
    except ValueError as exc:
        raise ProfileError(422, "invalid_website", str(exc)) from exc
    return value


def update_my_profile(cur: Any, me: dict, patch: dict) -> dict:
    """``PATCH /api/profiles/me``: validate against what is unlocked, then upsert."""
    uid = str(me["user_id"])
    if not me.get("username"):
        raise ProfileError(409, "username_required", "Choose a username before editing a profile")
    entry = composed(cur, me, fresh=True)
    options = entry["options"]
    changes: dict[str, Any] = {}

    if patch.get("is_public") is not None:
        changes["is_public"] = bool(patch["is_public"])
    if patch.get("show_earnings") is not None:
        changes["show_earnings"] = bool(patch["show_earnings"])
    if patch.get("show_presence") is not None:
        changes["show_presence"] = bool(patch["show_presence"])
    if patch.get("tagline") is not None:
        tagline = _clean_line(str(patch["tagline"]))
        if len(tagline) > TAGLINE_MAX:
            raise ProfileError(
                422, "tagline_too_long", f"Keep the tagline to {TAGLINE_MAX} characters"
            )
        changes["tagline"] = tagline
    if patch.get("about") is not None:
        about = _clean_text(str(patch["about"]))
        if len(about) > ABOUT_MAX:
            raise ProfileError(422, "about_too_long", f"Keep the about to {ABOUT_MAX} characters")
        changes["about"] = about
    if patch.get("title") is not None:
        title = patch["title"]
        wanted = {"source": title.get("source"), "key": title.get("key")}
        if wanted not in options["titles"]:
            raise ProfileError(422, "title_locked", "That title has not been earned")
        changes["title_badge"] = wanted["key"] if wanted["source"] == "badge" else None
    if patch.get("backdrop") is not None:
        choice = next((b for b in options["backdrops"] if b["key"] == patch["backdrop"]), None)
        if not choice:
            raise ProfileError(422, "invalid_backdrop", "Unknown card art")
        if not choice["unlocked"]:
            raise ProfileError(422, "backdrop_locked", "That card art is not unlocked yet")
        changes["backdrop"] = choice["key"]
    if patch.get("frame") is not None:
        choice = next((f for f in options["frames"] if f["key"] == patch["frame"]), None)
        if not choice:
            raise ProfileError(422, "invalid_frame", "Unknown frame")
        if not choice["unlocked"]:
            raise ProfileError(422, "frame_locked", "That frame is not unlocked yet")
        changes["frame"] = choice["key"]
    links = patch.get("links")
    if links is not None:
        if links.get("github") is not None:
            changes["github"] = normalize_github(links["github"])
        if links.get("huggingface") is not None:
            changes["huggingface"] = normalize_huggingface(links["huggingface"])
        if links.get("website") is not None:
            changes["website"] = validate_website(links["website"])
    showcase: list[str] | None = None
    if patch.get("showcase") is not None:
        showcase = [str(k) for k in patch["showcase"]]
        if len(showcase) > SHOWCASE_MAX:
            raise ProfileError(422, "showcase_too_long", f"Showcase at most {SHOWCASE_MAX} badges")
        if len(set(showcase)) != len(showcase):
            raise ProfileError(422, "showcase_duplicate", "A badge can be showcased once")
        earned = set(options["earned_badges"])
        if any(key not in earned for key in showcase):
            raise ProfileError(422, "showcase_not_earned", "Only earned badges can be showcased")

    columns = ["user_id", *changes]
    sets = [
        sql.SQL("{c} = EXCLUDED.{c}").format(c=sql.Identifier(c)) for c in [*changes, "updated_at"]
    ]
    cur.execute(
        sql.SQL("""
        INSERT INTO user_profiles ({cols}) VALUES ({vals})
        ON CONFLICT (user_id) DO UPDATE SET {sets}
        """).format(
            cols=sql.SQL(", ").join(sql.Identifier(c) for c in [*columns, "updated_at"]),
            vals=sql.SQL(", ").join(
                [*(sql.Placeholder(c) for c in columns), sql.SQL("clock_timestamp()")]
            ),
            sets=sql.SQL(", ").join(sets),
        ),
        {"user_id": uid, **changes},
    )
    if showcase is not None:
        cur.execute("DELETE FROM profile_showcase WHERE user_id = %(u)s", {"u": uid})
        for position, key in enumerate(showcase):
            cur.execute(
                """
                INSERT INTO profile_showcase (user_id, position, badge_key)
                VALUES (%(u)s, %(p)s, %(k)s)
                """,
                {"u": uid, "p": position, "k": key},
            )
    invalidate(uid)
    return my_profile(cur, me)


# ── Stars ─────────────────────────────────────────────────────────────


def set_star(cur: Any, raw_handle: str, me: dict, on: bool) -> dict:
    entry = _target(cur, raw_handle, me)
    target = str(entry["user"]["user_id"])
    mine = str(me["user_id"])
    if target == mine:
        raise ProfileError(409, "own_profile", "You cannot star your own profile")
    if on:
        cur.execute(
            """
            INSERT INTO profile_stars (user_id, starred_user_id) VALUES (%(me)s, %(t)s)
            ON CONFLICT DO NOTHING
            """,
            {"me": mine, "t": target},
        )
    else:
        cur.execute(
            "DELETE FROM profile_stars WHERE user_id = %(me)s AND starred_user_id = %(t)s",
            {"me": mine, "t": target},
        )
    return stars_of(cur, target, mine)


def my_stars(cur: Any, me: dict) -> dict:
    """The public profiles I starred, newest first."""
    from ownership import host_ids_owned_by

    cur.execute(
        sql.SQL("""
        SELECT {cols}, s.created_at AS starred_at
          FROM profile_stars s
          JOIN users u ON u.user_id = s.starred_user_id
          JOIN user_profiles p ON p.user_id = u.user_id AND p.is_public
         WHERE s.user_id = %(me)s AND u.username IS NOT NULL
         ORDER BY s.created_at DESC
         LIMIT %(n)s
        """).format(cols=_USER_COLUMNS),
        {"me": str(me["user_id"]), "n": STARRED_MAX},
    )
    people = [dict(r) for r in cur.fetchall()]
    avatars = _avatar_versions(cur, [p["user_id"] for p in people])
    tr = _track_record()
    items = []
    for person in people:
        user = {k: v for k, v in person.items() if k != "starred_at"}
        held = tr.current_tier(cur, str(user["user_id"]))
        host = tr.host_status(cur, user) or {}
        items.append(
            {
                "handle": str(user["username"]),
                "display_name": display_name(user),
                "avatar_url": avatar_path(str(user["username"]), avatars.get(user["user_id"])),
                "tier": str(held[0]) if held else None,
                "online": bool(host.get("online")),
                "free_gpus": int(host.get("free_gpus") or 0),
                "gpu_models": _gpu_models(cur, host_ids_owned_by(cur, user)),
                "starred_at": iso(person["starred_at"]),
            }
        )
    return {"items": items}


# ── Renters and regulars ──────────────────────────────────────────────


def _renters(cur: Any, host_user: dict) -> list[dict]:
    """Each renter the track record counts on this person's hosts: runs ended, first run.

    The track record decides who is a renter (not Xcelsior's own accounts, not
    the host's own, not free credit alone) and keys each by the id that paid,
    so these counts agree with ``stats.renters`` and ``stats.repeat_renters``
    on the same page.
    """
    by_renter: dict[str, dict] = {}
    for job in _track_record().history(cur, host_user).jobs:
        row = by_renter.setdefault(
            str(job.renter), {"renter": str(job.renter), "runs": 0, "since": job.started}
        )
        row["runs"] += 1
        row["since"] = min(row["since"], job.started)
    return list(by_renter.values())


def _public_renters(cur: Any, keys: list[str]) -> dict[str, dict]:
    """The public account behind each renter key (a user, customer or email id)."""
    if not keys:
        return {}
    cur.execute(
        sql.SQL("""
        SELECT k.id AS renter_key, {cols}
          FROM unnest(%(keys)s::text[]) AS k(id)
          JOIN LATERAL (
                SELECT x.user_id FROM users x
                 WHERE x.user_id = k.id OR x.customer_id = k.id OR x.email = k.id
                 ORDER BY (x.user_id = k.id) DESC, (x.customer_id = k.id) DESC, x.created_at
                 LIMIT 1
               ) m ON TRUE
          JOIN users u ON u.user_id = m.user_id
          JOIN user_profiles p ON p.user_id = u.user_id AND p.is_public
         WHERE u.username IS NOT NULL
        """).format(cols=_USER_COLUMNS),
        {"keys": list(keys)},
    )
    return {str(r["renter_key"]): dict(r) for r in cur.fetchall()}


def regulars(cur: Any, raw_handle: str, viewer: dict | None) -> dict:
    """Everyone who rented here, and how many came back. Only public profiles are named.

    The page draws these as a facepile of the people who ran jobs on this
    profile's GPUs (owner, 2026-12-10), most runs first; renters without a
    public profile are counted in ``others`` and never named.
    """
    entry = _target(cur, raw_handle, viewer)
    renters = _renters(cur, entry["user"])
    returning = [r for r in renters if int(r["runs"]) >= 2]
    public = _public_renters(cur, [str(r["renter"]) for r in renters])
    # One person may have paid under two ids; they are named once, with both runs.
    named: dict[str, dict] = {}
    for r in renters:
        user = public.get(str(r["renter"]))
        if user is None:
            continue
        person = named.setdefault(str(user["user_id"]), {"user": user, "runs": 0, "since": None})
        person["runs"] += int(r["runs"])
        since = float(r["since"] or 0)
        person["since"] = since if person["since"] is None else min(person["since"], since)
    chosen = sorted(named.values(), key=lambda p: (-p["runs"], p["since"]))[:REGULARS_MAX]
    avatars = _avatar_versions(cur, [str(p["user"]["user_id"]) for p in chosen])
    people = [
        {
            "handle": str(p["user"]["username"]),
            "display_name": display_name(p["user"]),
            "avatar_url": avatar_path(
                str(p["user"]["username"]), avatars.get(p["user"]["user_id"])
            ),
            "runs": p["runs"],
            "since": iso(p["since"]),
        }
        for p in chosen
    ]
    return {
        "renters": len(renters),
        "returning": len(returning),
        "people": people,
        "others": sum(1 for r in renters if str(r["renter"]) not in public),
    }


# ── Reviews ───────────────────────────────────────────────────────────


def _reviewable_jobs(cur: Any, host_user: dict, viewer: dict, job_id: str | None) -> list[dict]:
    """The viewer's ended jobs here that may still be reviewed, newest first."""
    from ownership import host_ids_owned_by

    if str(viewer["user_id"]) == str(host_user["user_id"]):
        return []
    hosts = host_ids_owned_by(cur, host_user)
    mine = [
        v for v in {str(viewer.get("user_id") or ""), str(viewer.get("customer_id") or "")} if v
    ]
    if not hosts or not mine:
        return []
    cur.execute(
        """
        SELECT j.job_id, a.seconds, a.ended_at,
               COALESCE(NULLIF(pd.model, ''), NULLIF(ad.model, ''),
                        NULLIF(h.payload->>'gpu_model', '')) AS gpu_model
          FROM jobs j
          JOIN LATERAL (
                SELECT SUM(EXTRACT(EPOCH FROM (ja.ended_at - ja.started_at)))::bigint AS seconds,
                       MAX(ja.ended_at) AS ended_at,
                       (array_agg(ja.host_id ORDER BY ja.ended_at DESC))[1] AS host_id,
                       (array_agg(ja.attempt_id ORDER BY ja.ended_at DESC))[1] AS attempt_id
                  FROM job_attempts ja
                 WHERE ja.job_id = j.job_id AND ja.host_id = ANY(%(hosts)s)
                   AND ja.started_at IS NOT NULL AND ja.ended_at IS NOT NULL
               ) a ON a.ended_at IS NOT NULL
          LEFT JOIN hosts h ON h.host_id = a.host_id
          LEFT JOIN host_gpu_devices pd ON pd.gpu_device_id = j.pinned_gpu_device_id
          LEFT JOIN LATERAL (
                SELECT d.model FROM gpu_device_allocations ga
                  JOIN host_gpu_devices d ON d.gpu_device_id = ga.gpu_device_id
                 WHERE ga.attempt_id = a.attempt_id
                 ORDER BY ga.allocated_at LIMIT 1
               ) ad ON TRUE
         WHERE j.owner_id = ANY(%(mine)s)
           AND j.phase = ANY(%(ended)s)
           AND a.seconds >= %(min_s)s
           AND a.ended_at > now() - make_interval(days => %(days)s)
           AND NOT EXISTS (SELECT 1 FROM host_reviews r WHERE r.job_id = j.job_id)
           AND (%(job)s::text IS NULL OR j.job_id = %(job)s::text)
         ORDER BY a.ended_at DESC
         LIMIT 20
        """,
        {
            "hosts": hosts,
            "mine": mine,
            "ended": list(ENDED_PHASES),
            "min_s": REVIEW_MIN_JOB_SECONDS,
            "days": REVIEW_WINDOW_DAYS,
            "job": job_id,
        },
    )
    return [dict(r) for r in cur.fetchall() if r["gpu_model"]]


def _public_people(cur: Any, ids: list[str]) -> dict[str, dict]:
    """The accounts among *ids* that have a handle and a public profile, by user id."""
    if not ids:
        return {}
    cur.execute(
        sql.SQL("""
        SELECT {cols} FROM users u
          JOIN user_profiles p ON p.user_id = u.user_id AND p.is_public
         WHERE u.user_id = ANY(%(ids)s) AND u.username IS NOT NULL
        """).format(cols=_USER_COLUMNS),
        {"ids": list(ids)},
    )
    return {str(r["user_id"]): dict(r) for r in cur.fetchall()}


def _authors(cur: Any, ids: list[str]) -> dict[str, dict]:
    """Review authors who have a public profile, by user id."""
    found = _public_people(cur, ids)
    avatars = _avatar_versions(cur, list(found))
    out = {}
    for uid, user in found.items():
        out[uid] = {
            "handle": str(user["username"]),
            "display_name": display_name(user),
            "avatar_url": avatar_path(str(user["username"]), avatars.get(uid)),
        }
    return out


_RENTER = {"handle": None, "display_name": "Renter", "avatar_url": None}


def _review_items(cur: Any, rows: list[dict], viewer_id: str | None) -> list[dict]:
    if not rows:
        return []
    ids = [int(r["review_id"]) for r in rows]
    cur.execute(
        "SELECT review_id, tag FROM host_review_tags WHERE review_id = ANY(%(ids)s)",
        {"ids": ids},
    )
    tags: dict[int, list[str]] = {}
    for t in cur.fetchall():
        tags.setdefault(int(t["review_id"]), []).append(str(t["tag"]))
    authors = _authors(cur, sorted({str(r["reviewer_id"]) for r in rows}))
    items = []
    for r in rows:
        rid = int(r["review_id"])
        items.append(
            {
                "id": rid,
                "author": dict(authors.get(str(r["reviewer_id"]), _RENTER)),
                "stars": int(r["stars"]),
                "body": str(r["body"] or ""),
                "tags": [t for t in REVIEW_TAGS if t in tags.get(rid, [])],
                "gpu_model": str(r["gpu_model"]),
                "job_seconds": int(r["job_seconds"]),
                "created_at": iso(r["created_at"]),
                "reply": str(r["reply"]) if r["reply"] else None,
                "replied_at": iso(r["replied_at"]),
                "mine": viewer_id is not None and str(r["reviewer_id"]) == viewer_id,
            }
        )
    return items


def reviews_page(
    cur: Any, raw_handle: str, viewer: dict | None, *, model: str | None, cursor_id: str | None
) -> dict:
    entry = _target(cur, raw_handle, viewer)
    host_id = str(entry["user"]["user_id"])
    viewer_id = str(viewer["user_id"]) if viewer else None
    cur.execute(
        """
        SELECT count(*) AS n FROM host_reviews
         WHERE host_user_id = %(h)s AND hidden_at IS NULL
        """,
        {"h": host_id},
    )
    count = int((cur.fetchone() or {"n": 0})["n"])
    cur.execute(
        """
        SELECT t.tag, count(*) AS n FROM host_review_tags t
          JOIN host_reviews r ON r.review_id = t.review_id
         WHERE r.host_user_id = %(h)s AND r.hidden_at IS NULL
         GROUP BY t.tag
        """,
        {"h": host_id},
    )
    praise = {tag: 0 for tag in REVIEW_TAGS}
    for row in cur.fetchall():
        praise[str(row["tag"])] = int(row["n"])
    cur.execute(
        """
        SELECT gpu_model, count(*) AS n FROM host_reviews
         WHERE host_user_id = %(h)s AND hidden_at IS NULL
         GROUP BY gpu_model ORDER BY n DESC, gpu_model
        """,
        {"h": host_id},
    )
    models = [str(r["gpu_model"]) for r in cur.fetchall()]
    try:
        after = int(cursor_id) if cursor_id else None
    except ValueError as exc:
        raise ProfileError(400, "invalid_cursor", "That page cursor is not valid") from exc
    cur.execute(
        sql.SQL("""
        SELECT {cols} FROM host_reviews r
         WHERE r.host_user_id = %(h)s AND r.hidden_at IS NULL
           AND (%(model)s::text IS NULL OR r.gpu_model = %(model)s::text)
           AND (%(after)s::bigint IS NULL OR r.review_id < %(after)s::bigint)
         ORDER BY r.review_id DESC
         LIMIT %(n)s
        """).format(cols=_REVIEW_COLUMNS),
        {"h": host_id, "model": model or None, "after": after, "n": REVIEWS_PAGE_SIZE + 1},
    )
    rows = [dict(r) for r in cur.fetchall()]
    more = len(rows) > REVIEWS_PAGE_SIZE
    rows = rows[:REVIEWS_PAGE_SIZE]
    renters = _renters(cur, entry["user"])
    eligibility = None
    me = viewer_row(cur, viewer) if viewer else None
    if me:
        jobs = _reviewable_jobs(cur, entry["user"], me, None)
        if jobs:
            job = jobs[0]
            eligibility = {
                "job_id": str(job["job_id"]),
                "gpu_model": str(job["gpu_model"]),
                "job_seconds": int(job["seconds"]),
                "ended_at": iso(job["ended_at"]),
            }
    return {
        "count": count,
        "praise": praise,
        "renters": len(renters),
        "repeat_renters": sum(1 for r in renters if int(r["runs"]) >= 2),
        "models": models,
        "items": _review_items(cur, rows, viewer_id),
        "next_cursor": str(rows[-1]["review_id"]) if more and rows else None,
        "eligibility": eligibility,
    }


def create_review(cur: Any, raw_handle: str, me: dict, body: dict) -> tuple[dict, dict]:
    """Post a review of one ended job. Returns (review, host user) for the notice."""
    entry = _target(cur, raw_handle, me)
    host = entry["user"]
    if str(host["user_id"]) == str(me["user_id"]):
        raise ProfileError(403, "own_profile", "You cannot review your own hosts")
    stars = body.get("stars")
    if not isinstance(stars, int) or isinstance(stars, bool) or not 1 <= stars <= 5:
        raise ProfileError(422, "invalid_stars", "Stars are a whole number from 1 to 5")
    tags = [str(t) for t in body.get("tags") or []]
    if any(t not in REVIEW_TAGS for t in tags) or len(set(tags)) != len(tags):
        raise ProfileError(422, "invalid_tags", "Unknown or repeated praise tag")
    text = _clean_text(str(body.get("body") or ""))
    if len(text) > REVIEW_BODY_MAX:
        raise ProfileError(422, "body_too_long", f"Keep a review to {REVIEW_BODY_MAX} characters")
    job_id = str(body.get("job_id") or "").strip()
    if not job_id:
        raise ProfileError(422, "invalid_job", "Name the job you are reviewing")
    cur.execute("SELECT 1 FROM host_reviews WHERE job_id = %(j)s", {"j": job_id})
    if cur.fetchone():
        raise ProfileError(409, "already_reviewed", "That job has already been reviewed")
    jobs = _reviewable_jobs(cur, host, me, job_id)
    if not jobs:
        raise ProfileError(
            403,
            "not_eligible",
            "Only a renter whose ended job of at least ten minutes ran here may review it, "
            f"within {REVIEW_WINDOW_DAYS} days",
        )
    job = jobs[0]
    from psycopg import errors

    try:
        cur.execute(
            """
            INSERT INTO host_reviews (job_id, reviewer_id, host_user_id, gpu_model, job_seconds,
                                      job_ended_at, stars, body)
            VALUES (%(j)s, %(me)s, %(h)s, %(m)s, %(s)s, %(e)s, %(stars)s, %(body)s)
            RETURNING review_id
            """,
            {
                "j": job_id,
                "me": str(me["user_id"]),
                "h": str(host["user_id"]),
                "m": str(job["gpu_model"]),
                "s": int(job["seconds"]),
                "e": job["ended_at"],
                "stars": stars,
                "body": text,
            },
        )
    except errors.UniqueViolation as exc:
        raise ProfileError(409, "already_reviewed", "That job has already been reviewed") from exc
    row = cur.fetchone()
    review_id = int(row["review_id"]) if row else 0
    for tag in tags:
        cur.execute(
            "INSERT INTO host_review_tags (review_id, tag) VALUES (%(r)s, %(t)s)",
            {"r": review_id, "t": tag},
        )
    return review_by_id(cur, review_id, str(me["user_id"])), host


def review_by_id(cur: Any, review_id: int, viewer_id: str | None) -> dict:
    cur.execute(
        sql.SQL(
            "SELECT {cols} FROM host_reviews r WHERE r.review_id = %(r)s AND r.hidden_at IS NULL"
        ).format(cols=_REVIEW_COLUMNS),
        {"r": review_id},
    )
    row = cur.fetchone()
    if not row:
        raise ProfileError(404, "not_found", "No such review")
    return _review_items(cur, [dict(row)], viewer_id)[0]


def reply_to_review(cur: Any, me: dict, review_id: int, reply: str) -> dict:
    """The host's one reply to a review of their hosts; editing replaces it, blank removes it."""
    text = _clean_text(reply)
    if len(text) > REPLY_MAX:
        raise ProfileError(422, "reply_too_long", f"Keep a reply to {REPLY_MAX} characters")
    cur.execute(
        """
        UPDATE host_reviews
           SET reply = %(t)s,
               replied_at = CASE WHEN %(t)s = '' THEN NULL ELSE clock_timestamp() END,
               updated_at = clock_timestamp()
         WHERE review_id = %(r)s AND host_user_id = %(me)s AND hidden_at IS NULL
        RETURNING review_id
        """,
        {"t": text, "r": review_id, "me": str(me["user_id"])},
    )
    if not cur.fetchone():
        raise ProfileError(404, "not_found", "No review of your hosts with that id")
    return review_by_id(cur, review_id, str(me["user_id"]))


# ── The embeddable badge ──────────────────────────────────────────────

#: The README badge's measures: a monospace advance with the design's tracking,
#: its height, side padding and the X mark's box (the official lockup's glyph).
_CHAR_WIDTH = 7.0
_HEIGHT = 28
_PAD = 11
_MARK_W = 14
_MARK_H = 11
_MARK_GAP = 7
_FONT = "'Geist Mono',ui-monospace,SFMono-Regular,Menlo,Consolas,'DejaVu Sans Mono',monospace"
_X_MARK = (
    "M56.5,54 L92.5,54 L122.9,102 L168.5,54 L204.5,54 L138,120 L183.6,186 L147.6,186 "
    "L117.2,138 L71.6,186 L35.5,186 L102,120 Z"
)


def _pct(value: Any) -> str:
    return f"{float(value):.1f}".rstrip("0").rstrip(".") + "%"


def badge_parts(cur: Any, raw_handle: str) -> tuple[str, str] | None:
    """(label, message) for a public profile, read live from its facts, or None."""
    try:
        entry = _target(cur, raw_handle, None)
    except ProfileError:
        return None
    payload = entry["payload"]
    models: list[str] = []
    if payload.get("host") is not None or payload.get("ladder") is not None:
        from ownership import host_ids_owned_by

        models = _gpu_models(cur, host_ids_owned_by(cur, entry["user"]))
    return badge_text(payload, models)


def badge_text(payload: dict, models: list[str]) -> tuple[str, str]:
    """(label, message) the badge says for a profile and its GPU models, most numerous first."""
    label = "Xcelsior partner" if payload["kind"] == "partner" else "Xcelsior host"
    parts: list[str] = []
    if payload.get("tier"):
        parts.append(str(payload["tier"]).capitalize())
    stats = payload.get("stats") or {}
    if stats.get("uptime_30d_pct") is not None:
        parts.append(f"{_pct(stats['uptime_30d_pct'])} uptime")
    if models:
        parts.append(models[0])
    if not parts:
        label = "Xcelsior"
        parts.append(f"@{payload['handle']}")
    return label, " · ".join(parts)


def badge_svg(label: str, message: str) -> str:
    """The README badge, drawn as the profile design has it: the X mark and the
    label on the page's dark ground, the message on the brand gradient, both in
    upper-case mono. Every value is escaped; ``textLength`` holds each text to
    its measured width whatever monospace face the viewer has."""
    from html import escape

    shown_label, shown_message = label.upper(), message.upper()
    label_w = len(shown_label) * _CHAR_WIDTH
    message_w = len(shown_message) * _CHAR_WIDTH
    lw = int(_PAD + _MARK_W + _MARK_GAP + label_w + _PAD)
    mw = int(_PAD + message_w + _PAD)
    width = lw + mw
    lab, msg = escape(label, quote=True), escape(message, quote=True)
    lab_up, msg_up = escape(shown_label, quote=True), escape(shown_message, quote=True)
    mark_x = _PAD
    mark_y = (_HEIGHT - _MARK_H) / 2
    scale = _MARK_W / 169
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{_HEIGHT}" '
        f'viewBox="0 0 {width} {_HEIGHT}" role="img" aria-label="{lab}: {msg}">'
        f"<title>{lab}: {msg}</title>"
        '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="0">'
        '<stop offset="0" stop-color="#38dbff"/><stop offset="1" stop-color="#9b6dff"/>'
        "</linearGradient>"
        '<linearGradient id="x" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0" stop-color="#00d4ff"/><stop offset="1" stop-color="#9b6dff"/>'
        "</linearGradient>"
        f'<clipPath id="r"><rect width="{width}" height="{_HEIGHT}" rx="7"/></clipPath></defs>'
        '<g clip-path="url(#r)">'
        f'<rect width="{width}" height="{_HEIGHT}" fill="#0c1220"/>'
        f'<rect x="{lw}" width="{mw}" height="{_HEIGHT}" fill="url(#g)"/>'
        "</g>"
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{_HEIGHT - 1}" rx="6.5" '
        'fill="none" stroke="#ffffff" stroke-opacity="0.12"/>'
        f'<g transform="translate({mark_x:.1f} {mark_y:.1f}) scale({scale:.4f}) translate(-35.5 -54)">'
        f'<path d="{_X_MARK}" fill="url(#x)"/></g>'
        f'<g font-family="{_FONT}" font-size="11" font-weight="700">'
        f'<text x="{_PAD + _MARK_W + _MARK_GAP:.1f}" y="{_HEIGHT / 2 + 4:.1f}" fill="#f0f4fa" '
        f'textLength="{label_w:.1f}" lengthAdjust="spacingAndGlyphs">{lab_up}</text>'
        f'<text x="{lw + _PAD:.1f}" y="{_HEIGHT / 2 + 4:.1f}" fill="#05080f" '
        f'textLength="{message_w:.1f}" lengthAdjust="spacingAndGlyphs">{msg_up}</text>'
        "</g></svg>"
    )


# ── The sitemap ───────────────────────────────────────────────────────


def public_index(cur: Any) -> dict:
    cur.execute(
        """
        SELECT u.username, p.kind, p.updated_at
          FROM user_profiles p
          JOIN users u ON u.user_id = p.user_id
         WHERE p.is_public AND u.username IS NOT NULL
         ORDER BY p.updated_at DESC, u.username
         LIMIT %(n)s
        """,
        {"n": PUBLIC_INDEX_MAX},
    )
    return {
        "items": [
            {
                "handle": str(r["username"]),
                "kind": str(r["kind"]),
                "updated_at": iso(r["updated_at"]),
            }
            for r in cur.fetchall()
        ]
    }


# ── The public avatar ─────────────────────────────────────────────────


def avatar_of(cur: Any, raw_handle: str, viewer: dict | None) -> tuple[dict, bool] | None:
    """The avatar bytes behind a visible profile and whether it is public, or None."""
    try:
        entry = _target(cur, raw_handle, viewer)
    except ProfileError:
        return None
    cur.execute(
        "SELECT content_type, data FROM user_avatars WHERE user_id = %(u)s",
        {"u": str(entry["user"]["user_id"])},
    )
    row = cur.fetchone()
    if not row:
        return None
    is_public = bool(entry["row_exists"] and entry["payload"]["is_public"])
    return {"content_type": str(row["content_type"]), "data": bytes(row["data"])}, is_public


# ── Partners ──────────────────────────────────────────────────────────


def set_partner_facts(cur: Any, me: dict, facts: list[dict]) -> dict:
    """Replace a partner's declared facts. Members cannot declare facts."""
    uid = str(me["user_id"])
    row = profile_row(cur, uid)
    if not row or row.get("kind") != "partner":
        raise ProfileError(403, "partner_only", "Only a partner profile declares facts")
    if len(facts) > PARTNER_FACTS_MAX:
        raise ProfileError(422, "too_many_facts", f"Declare at most {PARTNER_FACTS_MAX} facts")
    clean: list[tuple[str, str]] = []
    for fact in facts:
        key = str(fact.get("key") or "").strip()
        value = _clean_line(str(fact.get("value") or ""))
        if not _FACT_KEY_RE.fullmatch(key):
            raise ProfileError(422, "invalid_fact_key", "A fact key is 2-40 of a-z, 0-9 and _")
        if not 1 <= len(value) <= PARTNER_FACT_VALUE_MAX:
            raise ProfileError(
                422, "invalid_fact_value", f"A fact value is 1-{PARTNER_FACT_VALUE_MAX} characters"
            )
        if any(key == k for k, _ in clean):
            raise ProfileError(422, "duplicate_fact_key", "Each fact key once")
        clean.append((key, value))
    cur.execute("DELETE FROM partner_declared_facts WHERE user_id = %(u)s", {"u": uid})
    for position, (key, value) in enumerate(clean):
        cur.execute(
            """
            INSERT INTO partner_declared_facts (user_id, fact_key, value, position)
            VALUES (%(u)s, %(k)s, %(v)s, %(p)s)
            """,
            {"u": uid, "k": key, "v": value, "p": position},
        )
    cur.execute(
        "UPDATE user_profiles SET updated_at = clock_timestamp() WHERE user_id = %(u)s", {"u": uid}
    )
    invalidate(uid)
    return {"declared": [{"key": k, "value": v} for k, v in clean]}


def set_kind(cur: Any, user_id: str, kind: str) -> tuple[str | None, str]:
    """Make an account a member or a partner (admin only). Returns (before, after).

    The first time it becomes a partner is its listed date; made a member and a
    partner again, it keeps that date and so its number. A member is never on
    core, so making a partner a member takes it off core.
    """
    global _partner_numbers_cache
    if kind not in KINDS:
        raise ProfileError(422, "invalid_kind", "A profile is a member or a partner")
    if not user_by_id(cur, user_id):
        raise ProfileError(404, "not_found", "No such user")
    before = profile_row(cur, user_id)
    cur.execute(
        """
        INSERT INTO user_profiles (user_id, kind, partner_since)
        VALUES (%(u)s, %(k)s, CASE WHEN %(k)s::text = 'partner' THEN clock_timestamp() END)
        ON CONFLICT (user_id) DO UPDATE SET
            kind = EXCLUDED.kind,
            partner_since = COALESCE(user_profiles.partner_since, EXCLUDED.partner_since),
            core_since = CASE WHEN EXCLUDED.kind = 'partner' THEN user_profiles.core_since END,
            updated_at = clock_timestamp()
        """,
        {"u": user_id, "k": kind},
    )
    _partner_numbers_cache = None
    invalidate(user_id)
    return (str(before["kind"]) if before else None), kind


def set_core(cur: Any, user_id: str, on: bool) -> tuple[str | None, str | None]:
    """Place a partner on core, or take it off (admin only). Returns (before, after).

    Only a partner goes on core, and only once a job has verified it, so the
    path is never drawn with core reached ahead of its proof. Placing it again
    keeps the first date; taking it off clears the date.
    """
    user = user_by_id(cur, user_id)
    if not user:
        raise ProfileError(404, "not_found", "No such user")
    row = profile_row(cur, user_id)
    if not row or row.get("kind") != "partner":
        raise ProfileError(409, "not_a_partner", "Only a partner is placed in core capacity")
    before = row.get("core_since")
    if on and before is None:
        from ownership import host_ids_owned_by

        if verified_by_jobs_at(cur, user, host_ids_owned_by(cur, user)) is None:
            raise ProfileError(
                409,
                "not_verified",
                "A partner joins core capacity once a completed job on its hosts has verified it",
            )
    cur.execute(
        """
        UPDATE user_profiles
           SET core_since = CASE WHEN %(on)s THEN COALESCE(core_since, clock_timestamp()) END,
               updated_at = clock_timestamp()
         WHERE user_id = %(u)s
        RETURNING core_since
        """,
        {"u": user_id, "on": on},
    )
    after = cur.fetchone()["core_since"]
    invalidate(user_id)
    return iso(before), iso(after)


def _admin_account(cur: Any, user: dict) -> dict:
    from ownership import host_ids_owned_by

    row = profile_row(cur, str(user["user_id"])) or _default_profile_row(str(user["user_id"]))
    host_ids = host_ids_owned_by(cur, user)
    stages = {step["stage"]: step["reached_at"] for step in partner_path(cur, user, row, host_ids)}
    return {
        "user_id": str(user["user_id"]),
        "email": user.get("email") or "",
        "name": display_name(user),
        "handle": user.get("username"),
        "kind": row.get("kind") or "member",
        "hosts": len(host_ids),
        "listed_at": stages["listed"],
        "verified_at": stages["verified"],
        "core_at": stages["core"],
    }


def admin_accounts(cur: Any, query: str | None) -> dict:
    """``GET /api/admin/profiles``: every partner, or the one account *query* names.

    *query* is an account's id, its email or its handle (a held old handle
    finds its owner). Each account carries the dates its partner path reached,
    so an admin sees which action is open: a member can be made a partner, and
    a partner a job has verified can be placed in core capacity.
    """
    q = (query or "").strip()
    if q:
        user = user_by_id(cur, q)
        if user is None and "@" in q:
            cur.execute("SELECT user_id FROM users WHERE lower(email) = lower(%(e)s)", {"e": q})
            found = cur.fetchone()
            user = user_by_id(cur, str(found["user_id"])) if found else None
        if user is None:
            held = resolve_handle(cur, q.lstrip("@"))
            user = user_by_id(cur, held[0]) if held else None
        return {"accounts": [_admin_account(cur, user)] if user else []}
    cur.execute(
        "SELECT user_id FROM user_profiles WHERE kind = 'partner' "
        "ORDER BY partner_since NULLS LAST, user_id"
    )
    ids = [str(r["user_id"]) for r in cur.fetchall()]
    users = [u for u in (user_by_id(cur, uid) for uid in ids) if u]
    return {"accounts": [_admin_account(cur, u) for u in users]}
