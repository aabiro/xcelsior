"""Usernames: one canonical form, the reserved words, and how a handle resolves.

A username is the public handle behind ``xcelsior.ca/@handle``. Its rules are
chosen so that two different strings can never look like the same person:

* **One spelling.** Lower-case ASCII letters and digits, with a single ``-`` or
  ``_`` between runs, 3 to 30 characters. What a person types is folded to that
  form (trimmed, a leading ``@`` dropped, Unicode compatibility-normalised,
  lower-cased) and then has to match it exactly; anything outside ASCII is
  refused rather than transliterated, so there are no look-alike handles.
  ``users.username`` stores only this form, and its unique index is the whole
  uniqueness rule (migration 181).
* **No dots.** A handle sits at the end of a URL, where ``.png`` or ``.svg``
  would read as a file.
* **Reserved words.** Routes of the site, roles and words that would let a
  handle pose as the platform (``admin``, ``support``, ``xcelsior``...). An
  exact match is not enough, because handles write to people in messages:
  a reserved word spelled with separators (``no_reply``), the platform's
  name anywhere inside (``xcelsior-support``, ``xce1si0r``), and a handle
  made only of staff words (``support-team``) are reserved too.
* **Renames are held.** A handle given up stays with its old owner for
  ``HANDLE_HOLD_DAYS`` (``username_history``): nobody else can claim it, and
  links to it keep resolving to the account. A rename can happen at most once
  per ``RENAME_COOLDOWN_DAYS``.
"""

from __future__ import annotations

import re
import secrets
import unicodedata
from datetime import UTC, datetime, timedelta
from typing import Any

MIN_LENGTH = 3
MAX_LENGTH = 30
RENAME_COOLDOWN_DAYS = 30
HANDLE_HOLD_DAYS = 90

#: The stored form. Mirrors ``ck_users_username_shape`` (migration 181).
USERNAME_RE = re.compile(r"^[a-z0-9]+([_-][a-z0-9]+)*$")

#: Words no account may hold. Top-level routes of the site (a handle must never
#: shadow a page), roles, and names that would let an account pose as the
#: platform or its staff.
RESERVED = frozenset(
    {
        # site routes and route-like words
        "about",
        "accept-invite",
        "account",
        "accounts",
        "admin",
        "api",
        "app",
        "apps",
        "auth",
        "billing",
        "blog",
        "dashboard",
        "deactivate",
        "delete-data",
        "device",
        "docs",
        "download",
        "explore",
        "features",
        "feed",
        "forgot-password",
        "gpu",
        "gpu-availability",
        "gpus",
        "help",
        "home",
        "host",
        "hosts",
        "inference",
        "instance",
        "instances",
        "jobs",
        "legal",
        "login",
        "logout",
        "marketplace",
        "mcp",
        "me",
        "messages",
        "new",
        "oauth",
        "onboarding",
        "partner",
        "partners",
        "pricing",
        "privacy",
        "profile",
        "profiles",
        # A route under /api/profiles/: `/@public-index` must never be a person.
        "public-index",
        "receipts",
        "register",
        "reset-password",
        "search",
        "security",
        "settings",
        "setup-2fa",
        "signin",
        "signout",
        "signup",
        "sitemap",
        "static",
        "status",
        "support",
        "terms",
        "u",
        "unsubscribe",
        "user",
        "users",
        "verify-email",
        "verify-email-change",
        "well-known",
        "www",
        # the platform and its people
        "abuse",
        "administrator",
        "billing-team",
        "contact",
        "help-desk",
        "info",
        "mod",
        "moderator",
        "noreply",
        "no-reply",
        "official",
        "operator",
        "ops",
        "root",
        "staff",
        "sysadmin",
        "system",
        "team",
        "xcelsior",
        "xcelsior-ca",
        "xcelsior-gpu",
        "xcelsiorgpu",
        # placeholders
        "anonymous",
        "everyone",
        "null",
        "nobody",
        "undefined",
        "unknown",
        # The sample profiles admins open at /sample-profile (core/sample_profiles.py):
        # no account may hold one, so a sample never stands in for a person.
        "kestrel",
        "fennick",
    }
)

#: Names of the platform. A handle that contains one anywhere is reserved:
#: ``xcelsior-support`` or ``team_xcelsior`` would write to people as staff.
PLATFORM_NAMES = ("xcelsior",)

#: Words that name the platform's people or desks. A handle made only of
#: these (``support-team``, ``official_billing``) is reserved; one that also
#: carries a word of its own (``kestrel-ops``) is a person's.
STAFF_WORDS = frozenset(
    {
        "abuse",
        "account",
        "accounts",
        "admin",
        "administrator",
        "billing",
        "contact",
        "desk",
        "help",
        "helpdesk",
        "info",
        "mod",
        "moderator",
        "noreply",
        "no",
        "official",
        "operator",
        "ops",
        "payments",
        "payouts",
        "reply",
        "root",
        "safety",
        "security",
        "service",
        "staff",
        "support",
        "sysadmin",
        "system",
        "team",
        "trust",
        "verify",
        "verification",
    }
)

#: Reserved words with their separators taken out: ``no_reply`` is ``noreply``.
_RESERVED_COMPACT = frozenset(word.replace("-", "").replace("_", "") for word in RESERVED)

#: Digits read as the letters they stand in for, and ``l`` as ``i``, so
#: ``xce1si0r`` is read as the platform's name. Applied to both sides.
_LOOKALIKES = str.maketrans("0134578l", "oieastbi")

_SEPARATOR_RUNS = re.compile(r"[_-]{2,}")


def _skeleton(text: str) -> str:
    return text.replace("-", "").replace("_", "").translate(_LOOKALIKES)


def _poses_as_the_platform(handle: str) -> bool:
    """A reserved word spelled with separators, the platform's name inside it, or only staff words."""
    if handle.replace("-", "").replace("_", "") in _RESERVED_COMPACT:
        return True
    skeleton = _skeleton(handle)
    if any(_skeleton(name) in skeleton for name in PLATFORM_NAMES):
        return True
    return all(part in STAFF_WORDS for part in re.split(r"[_-]", handle))


def canonical(raw: str) -> str:
    """The stored form of what a person typed, before validation.

    Folding is limited to what cannot change which handle was meant: outer
    space, one leading ``@``, Unicode compatibility forms and case.
    """
    text = unicodedata.normalize("NFKC", str(raw or "")).strip()
    if text.startswith("@"):
        text = text[1:]
    return text.lower()


def problem(handle: str) -> str | None:
    """Why *handle* (already canonical) cannot be a username, or None.

    The reasons are keys the clients translate: ``length``, ``characters``,
    ``reserved``.
    """
    if not (MIN_LENGTH <= len(handle) <= MAX_LENGTH):
        return "length"
    if not handle.isascii() or not USERNAME_RE.fullmatch(handle):
        return "characters"
    if handle in RESERVED or _poses_as_the_platform(handle):
        return "reserved"
    return None


def _stem(source: str) -> str:
    """*source* folded toward the handle alphabet, with no length or word check."""
    text = unicodedata.normalize("NFKD", str(source or "")).split("@")[0]
    text = text.encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[^a-z0-9_-]+", "-", text)
    return _SEPARATOR_RUNS.sub("-", text).strip("-_")[:MAX_LENGTH].strip("-_")


def suggestion_base(*sources: str) -> str:
    """A valid starting point for suggestions from a name, an email or a provider login.

    Returns an empty string when nothing usable survives.
    """
    for source in sources:
        text = _stem(source)
        if problem(text) is None:
            return text
    return ""


#: Words a suggestion may end in. Short, neutral, and none of them reads as
#: staff or the platform.
SUGGESTION_WORDS = ("gpu", "dev", "ai", "labs", "hq", "run")

#: How many suggestions a check offers at most.
MAX_SUGGESTIONS = 3


class UsernameRefused(Exception):
    """A handle that cannot be set, with the reason key the clients translate.

    ``reason`` is one of ``length``, ``characters``, ``reserved``, ``taken`` or
    ``cooldown``. ``can_rename_at`` is set for ``cooldown``.
    """

    def __init__(self, reason: str, *, can_rename_at: datetime | None = None):
        super().__init__(reason)
        self.reason = reason
        self.can_rename_at = can_rename_at


def can_rename_at(
    username: str | None, changed_at: datetime | None, *, now: datetime | None = None
) -> datetime | None:
    """When the holder of *username* may change it again, or None for now.

    Only a rename starts the cooldown: ``username_changed_at`` stays empty after
    a first claim, so a person who picked a handle at sign-up can still change
    it once.
    """
    if not username or changed_at is None:
        return None
    when = changed_at + timedelta(days=RENAME_COOLDOWN_DAYS)
    return when if when > (now or datetime.now(UTC)) else None


def _candidates(stem: str) -> list[str]:
    """Handles built from *stem*: itself, then word and number endings."""
    out: list[str] = []

    def add(suffix: str) -> None:
        head = stem[: MAX_LENGTH - len(suffix)].rstrip("-_")
        candidate = f"{head}{suffix}"
        if head and candidate not in out and problem(candidate) is None:
            out.append(candidate)

    add("")
    for word in SUGGESTION_WORDS:
        add(f"-{word}")
    for digits in (2, 2, 3, 3, 4):
        add(str(10 ** (digits - 1) + secrets.randbelow(9 * 10 ** (digits - 1))))
    return out


def suggestions(
    cur: Any,
    *sources: str,
    for_user_id: str | None = None,
    exclude: str = "",
    limit: int = MAX_SUGGESTIONS,
) -> list[str]:
    """Up to *limit* handles built from the first usable source that nobody holds.

    A source folded to a reserved word gives none: ``admin-dev`` is not a
    suggestion the platform should make. *exclude* is the handle just refused.
    """
    stem = ""
    for source in sources:
        stem = _stem(source)
        if stem:
            break
    if not stem or stem in RESERVED or _poses_as_the_platform(stem):
        return []
    candidates = [c for c in _candidates(stem) if c != exclude]
    if not candidates:
        return []
    cur.execute(
        """
        SELECT username FROM users
         WHERE username = ANY(%(c)s) AND user_id IS DISTINCT FROM %(u)s
        UNION
        SELECT username FROM username_history
         WHERE username = ANY(%(c)s) AND held_until > now()
           AND user_id IS DISTINCT FROM %(u)s
        """,
        {"c": candidates, "u": for_user_id},
    )
    held = {(row["username"] if isinstance(row, dict) else row[0]) for row in cur.fetchall()}
    return [c for c in candidates if c not in held][: max(0, limit)]


def check(
    cur: Any,
    raw: str,
    *,
    user_id: str | None = None,
    current: str | None = None,
    changed_at: datetime | None = None,
) -> dict:
    """Whether *raw* can be claimed, by *user_id* when the caller is signed in.

    Answers ``{available, canonical, reason, suggestions}``. A signed-in caller's
    own handle, and a handle they gave up that is still held for them, count as
    available to them, except while a rename is cooling down.
    """
    handle = canonical(raw)
    reason = problem(handle)
    if reason is None and taken(cur, handle, for_user_id=user_id):
        reason = "taken"
    if reason is None and current and handle != current:
        if can_rename_at(current, changed_at) is not None:
            reason = "cooldown"
    offer: list[str] = []
    if reason in ("length", "characters", "taken"):
        offer = suggestions(cur, raw, for_user_id=user_id, exclude=handle)
    return {
        "available": reason is None,
        "canonical": handle,
        "reason": reason,
        "suggestions": offer,
    }


def taken(cur: Any, handle: str, *, for_user_id: str | None = None) -> bool:
    """Whether *handle* is held by an account other than *for_user_id*.

    Held means in use, or given up less than ``HANDLE_HOLD_DAYS`` ago by
    someone else (a person may take their own old handle back).
    """
    cur.execute(
        """
        SELECT 1 FROM users
         WHERE username = %(h)s AND user_id IS DISTINCT FROM %(u)s
        UNION ALL
        SELECT 1 FROM username_history
         WHERE username = %(h)s AND held_until > now() AND user_id IS DISTINCT FROM %(u)s
        LIMIT 1
        """,
        {"h": handle, "u": for_user_id},
    )
    return cur.fetchone() is not None


def resolve(cur: Any, raw: str) -> tuple[str, str] | None:
    """``(user_id, current_handle)`` for a handle, following a held rename.

    When the returned handle differs from the one asked for, the caller
    redirects to it. None when no account holds the handle.
    """
    handle = canonical(raw)
    if problem(handle) not in (None, "reserved"):
        return None
    cur.execute(
        """
        SELECT u.user_id, u.username
          FROM users u
         WHERE u.username = %(h)s
        UNION ALL
        SELECT u.user_id, u.username
          FROM username_history h
          JOIN users u ON u.user_id = h.user_id
         WHERE h.username = %(h)s AND h.held_until > now() AND u.username IS NOT NULL
        LIMIT 1
        """,
        {"h": handle},
    )
    row = cur.fetchone()
    if not row:
        return None
    if isinstance(row, dict):
        return str(row["user_id"]), str(row["username"])
    return str(row[0]), str(row[1])
