"""Browsers a person trusts, so a stranger's failed guesses cannot lock them out.

OWASP's "device cookies" pattern, shown to people as "Trust this browser". A
sign-in with the box ticked leaves a random token (256 bits) in an httpOnly
cookie; the row keeps only its SHA-256, so the table cannot be replayed as
cookies.

The rules this module serves (the login route applies them):

* **A failed sign-in from a trusted browser counts against that browser.** It
  has its own counter with the account's limit and window, and the
  account-wide limit never refuses it, so a stranger who exhausts the account's
  attempts does not keep its owner out.
* **Only a cookie for that account counts.** A token that matches nothing, or
  matches a row of another account, is treated as no cookie.
* **Every sign-in from the browser renews it.** The token is replaced (the row
  keeps its id) and the cookie re-set, so a browser in use stays trusted and a
  copied cookie stops working once its owner signs in again.
* **A password reset or change removes every other trusted browser** on the
  account; the one that made the change keeps its trust.
* **Only a browser that has passed the second factor skips it.** A sign-in that
  passed the account's second factor and trusts (or renews) the browser
  records when (`second_factor_at`). The password sign-in then issues the
  session without the challenge; the password is still asked every time. A
  browser trusted without a second factor (the account had none) has no such
  time, so it is asked for the code once if the account turns one on.
* **A change to the second factor or the password ends every skip.** Each
  trusted browser must pass the code again (`forget_second_factor`).

`label` ("Firefox · Windows") comes from the User-Agent and is only shown to
the person in Settings > Security.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import uuid
from typing import Any

COOKIE_NAME = "xcelsior_trusted_browser"
#: Every route that reads or renews the cookie is under /api/auth: password
#: sign-in, the MFA and passkey steps, the OAuth callback, password reset and
#: change. No other request carries it.
COOKIE_PATH = "/api/auth"
#: Browsers cap a cookie's lifetime at about 400 days (Chrome since 104, and
#: RFC 6265bis's lifetime limit) and silently shorten a longer Max-Age. The
#: cookie is renewed on every sign-in from the browser, so one in use stays
#: trusted with no end date, and one unused for 400 days stops being trusted.
COOKIE_MAX_AGE = 400 * 24 * 60 * 60
#: 32 random bytes: 256 bits, 43 characters of URL-safe base64.
TOKEN_BYTES = 32
#: A presented token longer than this is not one of ours and is never hashed.
_MAX_TOKEN_LENGTH = 128
_LABEL_MAX = 120


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _usable(token: str | None) -> bool:
    return bool(token) and len(str(token)) <= _MAX_TOKEN_LENGTH


def _auth_connection():
    from db import auth_connection

    return auth_connection()


_BROWSERS: tuple[tuple[str, str], ...] = (
    (r"\bEdg(?:e|A|iOS)?/", "Edge"),
    (r"\b(?:OPR|Opera)/", "Opera"),
    (r"\bSamsungBrowser/", "Samsung Internet"),
    (r"\b(?:Firefox|FxiOS)/", "Firefox"),
    (r"\b(?:Chrome|CriOS|Chromium)/", "Chrome"),
    (r"\bVersion/[\d.]+.*\bSafari/", "Safari"),
)
_SYSTEMS: tuple[tuple[str, str], ...] = (
    (r"\biPhone\b", "iPhone"),
    (r"\biPad\b", "iPad"),
    (r"\bAndroid\b", "Android"),
    (r"\bWindows\b", "Windows"),
    (r"\bCrOS\b", "ChromeOS"),
    (r"\bMac OS X\b|\bMacintosh\b", "macOS"),
    (r"\bLinux\b", "Linux"),
)


def label_from_user_agent(user_agent: str | None) -> str:
    """A short browser and system summary, or "" when neither is recognised."""
    ua = str(user_agent or "")[:512]
    browser = next((name for pattern, name in _BROWSERS if re.search(pattern, ua)), "")
    system = next((name for pattern, name in _SYSTEMS if re.search(pattern, ua)), "")
    return " · ".join(part for part in (browser, system) if part)[:_LABEL_MAX]


def recognise(token: str | None, user_id: str) -> str | None:
    """The id of the trusted browser this token names for `user_id`, else None.

    A token that matches nothing, or matches another account's browser, is no
    trusted browser for this account.
    """
    if not _usable(token) or not user_id:
        return None
    with _auth_connection() as conn:
        row = conn.execute(
            "SELECT id FROM trusted_browsers WHERE token_hash = %s AND user_id = %s",
            (_hash(str(token)), str(user_id)),
        ).fetchone()
    return str(row["id"]) if row else None


def remember(
    user_id: str,
    *,
    current_token: str | None,
    user_agent: str | None,
    second_factor: bool = False,
) -> tuple[str, str]:
    """Trust (or renew trust in) this browser for `user_id`.

    Returns ``(browser_id, token)``; the caller sets ``token`` as the cookie.
    When the browser already holds this account's token, that row gets the new
    token and keeps its id. A token for another account is dropped: this
    browser's one cookie is about to name a different account, so that row
    could never be presented again.

    ``second_factor`` says this sign-in passed the account's second factor, so
    the browser may skip it from now on. Without it a renewed row keeps
    whatever it had earned and a new row has earned nothing.
    """
    token = secrets.token_urlsafe(TOKEN_BYTES)
    label = label_from_user_agent(user_agent)
    with _auth_connection() as conn:
        if _usable(current_token):
            old = _hash(str(current_token))
            row = conn.execute(
                "UPDATE trusted_browsers "
                "SET token_hash = %s, label = %s, last_used_at = clock_timestamp(), "
                "second_factor_at = CASE WHEN %s THEN clock_timestamp() "
                "ELSE second_factor_at END "
                "WHERE token_hash = %s AND user_id = %s RETURNING id",
                (_hash(token), label, bool(second_factor), old, str(user_id)),
            ).fetchone()
            if row:
                return str(row["id"]), token
            conn.execute("DELETE FROM trusted_browsers WHERE token_hash = %s", (old,))
        row = conn.execute(
            "INSERT INTO trusted_browsers (user_id, token_hash, label, second_factor_at) "
            "VALUES (%s, %s, %s, CASE WHEN %s THEN clock_timestamp() END) RETURNING id",
            (str(user_id), _hash(token), label, bool(second_factor)),
        ).fetchone()
    return str(row["id"]), token


def passed_second_factor(browser_id: str | None, user_id: str) -> bool:
    """True when this trusted browser of `user_id` may skip the second factor.

    That is, a sign-in from it passed the second factor and neither the second
    factor nor the password has changed since.
    """
    if not browser_id or not user_id:
        return False
    try:
        uuid.UUID(str(browser_id))
    except ValueError:
        return False
    with _auth_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM trusted_browsers "
            "WHERE id = %s AND user_id = %s AND second_factor_at IS NOT NULL",
            (str(browser_id), str(user_id)),
        ).fetchone()
    return row is not None


def forget_second_factor(user_id: str) -> int:
    """Every trusted browser on the account must pass the second factor again.

    Called when the account's second factor or password changes. The browsers
    stay trusted (their own attempt counters, their place in the list); only
    the skip ends.
    """
    if not user_id:
        return 0
    with _auth_connection() as conn:
        cur = conn.execute(
            "UPDATE trusted_browsers SET second_factor_at = NULL "
            "WHERE user_id = %s AND second_factor_at IS NOT NULL",
            (str(user_id),),
        )
        return int(cur.rowcount or 0)


def forget(token: str | None, user_id: str) -> bool:
    """Stop trusting the browser holding `token`, if it is this account's."""
    if not _usable(token) or not user_id:
        return False
    with _auth_connection() as conn:
        cur = conn.execute(
            "DELETE FROM trusted_browsers WHERE token_hash = %s AND user_id = %s",
            (_hash(str(token)), str(user_id)),
        )
        return (cur.rowcount or 0) > 0


def list_for(user_id: str) -> list[dict[str, Any]]:
    """The account's trusted browsers, most recently used first."""
    with _auth_connection() as conn:
        rows = conn.execute(
            "SELECT id, label, created_at, last_used_at FROM trusted_browsers "
            "WHERE user_id = %s ORDER BY last_used_at DESC, created_at DESC",
            (str(user_id),),
        ).fetchall()
    return [dict(row) for row in rows]


def remove(user_id: str, browser_id: str) -> bool:
    """Remove one of the account's trusted browsers; False when it has none by that id."""
    try:
        uuid.UUID(str(browser_id))
    except ValueError:
        return False
    with _auth_connection() as conn:
        cur = conn.execute(
            "DELETE FROM trusted_browsers WHERE id = %s AND user_id = %s",
            (str(browser_id), str(user_id)),
        )
        return (cur.rowcount or 0) > 0


def remove_all(user_id: str, *, except_id: str | None = None) -> int:
    """Remove every trusted browser on the account, but `except_id` when given."""
    with _auth_connection() as conn:
        if except_id:
            cur = conn.execute(
                "DELETE FROM trusted_browsers WHERE user_id = %s AND id <> %s",
                (str(user_id), str(except_id)),
            )
        else:
            cur = conn.execute("DELETE FROM trusted_browsers WHERE user_id = %s", (str(user_id),))
        return int(cur.rowcount or 0)
