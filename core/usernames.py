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
  handle pose as the platform (``admin``, ``support``, ``xcelsior``...).
* **Renames are held.** A handle given up stays with its old owner for
  ``HANDLE_HOLD_DAYS`` (``username_history``): nobody else can claim it, and
  links to it keep resolving to the account. A rename can happen at most once
  per ``RENAME_COOLDOWN_DAYS``.
"""

from __future__ import annotations

import re
import unicodedata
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
    }
)

_SEPARATOR_RUNS = re.compile(r"[_-]{2,}")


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
    if handle in RESERVED:
        return "reserved"
    return None


def suggestion_base(*sources: str) -> str:
    """A valid starting point for suggestions from a name, an email or a provider login.

    Returns an empty string when nothing usable survives.
    """
    for source in sources:
        text = unicodedata.normalize("NFKD", str(source or "")).split("@")[0]
        text = text.encode("ascii", "ignore").decode().lower()
        text = re.sub(r"[^a-z0-9_-]+", "-", text)
        text = _SEPARATOR_RUNS.sub("-", text).strip("-_")[:MAX_LENGTH].strip("-_")
        if len(text) >= MIN_LENGTH and USERNAME_RE.fullmatch(text) and text not in RESERVED:
            return text
    return ""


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
