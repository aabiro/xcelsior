"""Accounts the synthetic monitor makes to prove sign-up works, kept out of everything real.

The registration canary (api/synthetic/checks/registration.spec.ts) signs up a
new account, verifies its address, uses it and deletes it. A real sign-up sends
a Telegram "New Signup" alert, a live-feed event, a verification email and a
welcome email, and can send a Meta conversion event; a canary that did the same
every few hours would page the owner, mail an address nobody reads and count
fake sign-ups as marketing results.

A sign-up is synthetic only when both hold:

- the request carries ``X-Xcelsior-Synthetic-Signup`` equal to
  ``XCELSIOR_SYNTHETIC_SIGNUP_KEY`` (a secret only the monitor and the server
  hold; unset, no sign-up is synthetic), and
- the address is ``synthetic-canary+<id>@example.com``, a reserved domain that
  never receives mail, so the data says what the account is.

Such an account is marked in ``users.preferences`` (``{"synthetic": true}``),
and registration then skips the alert, the live-feed event, the welcome
notification and the email, and hands the verification token back to the
caller so the monitor can verify through the real endpoint. Mail to a synthetic
address is never sent, whoever asks; Meta events are never sent for a marked
account. An account a canary run left behind (it died before deleting it) is
deleted by the background janitor two hours after it was made.

A synthetic account's card top-up runs in Stripe's test mode, on the live
deployment (billing/stripe_connect.py, ``stripe_for_customer``): the top-up
canary pays with a test card, the test-mode webhook is applied for that account
alone, and the credit is recorded as a credit, never as a deposit, so test money
never counts as revenue or toward FINTRAC's 24-hour total.
"""

from __future__ import annotations

import hmac
import logging
import os
import re
import time
from typing import Any

log = logging.getLogger("xcelsior.synthetic_accounts")

SIGNUP_KEY_ENV = "XCELSIOR_SYNTHETIC_SIGNUP_KEY"
SIGNUP_HEADER = "X-Xcelsior-Synthetic-Signup"
#: Shorter keys are refused: the key is the only thing between anyone and an
#: account whose sign-up nobody is told about.
MIN_KEY_LENGTH = 32
#: How long a canary account may live before the janitor deletes it.
STALE_AFTER_SECONDS = 2 * 3600

_ADDRESS_RE = re.compile(r"synthetic-canary\+[a-z0-9-]{6,64}@example\.com")


def is_synthetic_address(email: Any) -> bool:
    """Whether ``email`` is a canary address (never deliverable: example.com)."""
    return isinstance(email, str) and bool(_ADDRESS_RE.fullmatch(email.strip().lower()))


#: The monitor's standing test accounts (api/synthetic/README.md): the audit
#: account and the tenancy check's second customer. Their addresses have no
#: mailbox, so any mail to them only bounces. A comma-separated override lets
#: an operator change the list without a deploy.
MONITOR_EMAILS_ENV = "XCELSIOR_MONITOR_ACCOUNT_EMAILS"
DEFAULT_MONITOR_EMAILS = ("site-audit@xcelsior.ca", "site-audit-b@xcelsior.ca")


def monitor_account_emails() -> frozenset[str]:
    """The addresses of the monitor's standing test accounts, lower-cased."""
    raw = os.environ.get(MONITOR_EMAILS_ENV)
    items = DEFAULT_MONITOR_EMAILS if raw is None else tuple(raw.split(","))
    return frozenset(item.strip().lower() for item in items if item.strip())


def is_monitor_account(user: Any) -> bool:
    """Whether an account is the monitor's: a canary sign-up or a standing test account."""
    if not isinstance(user, dict):
        return False
    email = str(user.get("email") or "").strip().lower()
    return bool(email) and (is_synthetic_address(email) or email in monitor_account_emails())


def signup_is_synthetic(request: Any, email: str) -> bool:
    """Whether this sign-up request is the monitor's: the key and a canary address."""
    key = os.environ.get(SIGNUP_KEY_ENV, "").strip()
    if len(key) < MIN_KEY_LENGTH or not is_synthetic_address(email):
        return False
    try:
        offered = str(request.headers.get(SIGNUP_HEADER, "") or "").strip()
    except Exception:
        return False
    return bool(offered) and hmac.compare_digest(offered.encode(), key.encode())


def is_synthetic_user(user: Any) -> bool:
    """Whether an account was made by the monitor (marked at sign-up)."""
    if not isinstance(user, dict):
        return False
    prefs = user.get("preferences")
    return isinstance(prefs, dict) and prefs.get("synthetic") is True


def is_synthetic_customer(customer_id: Any) -> bool:
    """Whether a billing customer id belongs to a monitor's account.

    Both the mark and a canary address are required, as the janitor requires
    them: a marked account with a real address is not the monitor's. A lookup
    that fails answers False, so an outage never routes a real customer's money
    to test mode.
    """
    if not isinstance(customer_id, str) or not customer_id.strip():
        return False
    try:
        from db import UserStore

        user = UserStore.get_user_by_customer_id(customer_id.strip())
    except Exception:
        log.exception("could not look up customer %s; treating it as real", customer_id)
        return False
    return is_synthetic_user(user) and is_synthetic_address((user or {}).get("email"))


def sweep_stale_accounts(now: float | None = None, limit: int = 20) -> int:
    """Start deletion for canary accounts older than STALE_AFTER_SECONDS.

    Returns how many deletion requests were started. A request that already
    exists for the account is returned, not duplicated, by
    ``create_deletion_request``.
    """
    from db import auth_connection
    from privacy_deletion import create_deletion_request

    cutoff = (now if now is not None else time.time()) - STALE_AFTER_SECONDS
    with auth_connection() as conn:
        rows = conn.execute(
            """SELECT user_id, email, customer_id FROM users
                WHERE (preferences->>'synthetic') = 'true' AND created_at < %s
                ORDER BY created_at LIMIT %s""",
            (cutoff, int(limit)),
        ).fetchall()
    started = 0
    for row in rows:
        email = str(row["email"] or "")
        if not is_synthetic_address(email):
            # Marked but not a canary address: not the monitor's, never touched.
            log.warning("account %s is marked synthetic but its address is not", row["user_id"])
            continue
        try:
            receipt = create_deletion_request(
                user_id=str(row["user_id"]),
                email=email,
                customer_ids=[str(row["customer_id"] or "")],
                idempotency_key=f"synthetic-janitor-{row['user_id']}",
                requested_by="synthetic-janitor",
                request_source="synthetic_janitor",
            )
        except Exception:
            log.exception("could not start deletion of canary account %s", row["user_id"])
            continue
        if not receipt.already_existed:
            started += 1
    if started:
        log.info("synthetic janitor: started deletion of %d canary account(s)", started)
    return started
