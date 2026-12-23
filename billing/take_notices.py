"""Telling every host that what Xcelsior takes from a rental will change.

The definitive billing rules, "Changing it": hosts get 30 days' notice of a
change to the take, and it applies to new rentals only. The price book holds
the change back until then (``price_book.TAKE_NOTICE``); this module is the
notice itself.

- **What is announced** is every take change still on its way
  (``price_book.take_changes_waiting``), named by the config that first named
  the new take. A config saved over it to fix something else is the same
  change, so nobody is told twice; a different take is a new change. A change
  put back before it started is no longer announced.
- **Who is told** is every account that owns a host. An account that registers
  its first host while a change waits is told on the next sweep.
- **The sweep** (``bg_worker`` task ``take_change_notices``) emails each account
  once per change (``take_change_notices``, migration 225). A send that failed
  is tried again every :data:`RETRY_AFTER_S` until the change starts.

This is a notice the terms promise, so it is sent whatever the account's
notification settings say, except to the synthetic monitor's accounts.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime
from decimal import Decimal

from email_brand import Email, RenderedEmail, compose, greeting, human_date
from take_rate import Take
from take_terms import BP, LEVELS, TakeTerms

log = logging.getLogger("xcelsior.take_notices")

SUPPORT = "support@xcelsior.ca"
#: A failed send, or one a sweep died in the middle of, is tried again after this.
RETRY_AFTER_S = 3600
#: Failed sends to one account before each further one is logged as an error.
LOUD_AFTER = 3
BATCH = 200


def _keeps(take_bp: int) -> str:
    """What the host keeps, as people write it: 2000 -> ``80%``, 1750 -> ``82.5%``."""
    return f"{(Decimal(BP - take_bp) / 100).normalize():f}%"


def take_change_email(
    name: str | None,
    before: Take,
    after: Take,
    terms: TakeTerms,
    starts_at: datetime,
    root: str,
) -> RenderedEmail:
    """To a host: what they keep now, what they keep once ``terms`` start, and when."""
    root = root.rstrip("/")
    now, then = _keeps(before.take_rate_bp), _keeps(after.take_rate_bp)
    starts = human_date(starts_at)
    if before.take_rate_bp == after.take_rate_bp:
        subject = "The share hosts keep is changing"
        caption = "Your share of each rental stays"
        lead = (
            "The share of each rental hosts keep is changing for some host levels. "
            f"At your level today it stays the same: you keep {then}."
        )
    else:
        subject = f"The share you keep is changing to {then}"
        caption = "Your new share of each rental"
        lead = (
            f"You keep {now} of each rental today. When the change starts, you'll keep "
            f"{then} of each rental that starts from then on."
        )
    details = [("You keep today", now), ("You'll keep", then), ("Starts", starts)]
    if terms.single_bp is None:
        details += [
            (f"{level.capitalize()} hosts", _keeps(terms.bp_for(level))) for level in LEVELS
        ]
    return compose(
        Email(
            kind="host",
            kicker="Earnings",
            subject=subject,
            preview="Rentals already running when it starts don't change.",
            caption=caption,
            headline=then,
            greeting=greeting(name),
            lead=(lead,),
            details=tuple(details),
            action=("See your earnings", f"{root}/dashboard/earnings"),
            notes=(
                "A rental already running when the change starts keeps its share until it "
                "ends. A stopped instance that starts again after that is a new run and "
                "gets the new share.",
                f"Questions? Reply to this email or write to {SUPPORT}.",
            ),
            reason=(
                "You're getting this because you host on Xcelsior. Our terms promise you "
                "notice before this changes."
            ),
            footer_links=(("Privacy", f"{root}/privacy"), ("Terms", f"{root}/terms")),
        ),
        root,
    )


def _untold(cur, config_version: int, limit: int) -> list[dict]:
    """The accounts that own a host and are still to be told of this change."""
    return cur.execute(
        """SELECT u.user_id, u.email, u.name, u.role
             FROM users u
            WHERE EXISTS (SELECT 1 FROM hosts h WHERE h.owner_user_id = u.user_id)
              AND NOT EXISTS (
                    SELECT 1 FROM take_change_notices n
                     WHERE n.config_version = %s AND n.user_id = u.user_id
                       AND (n.status IN ('done', 'skipped')
                            OR n.updated_at
                               > clock_timestamp() - make_interval(secs => %s)))
            ORDER BY u.created_at, u.user_id LIMIT %s""",
        (config_version, RETRY_AFTER_S, limit),
    ).fetchall()


def _claim(cur, config_version: int, user_id: str) -> int | None:
    """Take this account's notice; its attempt number, or None when another sweep has it."""
    row = cur.execute(
        """INSERT INTO take_change_notices (config_version, user_id, status)
           VALUES (%s, %s, 'working')
           ON CONFLICT (config_version, user_id) DO UPDATE
              SET status = 'working', attempts = take_change_notices.attempts + 1,
                  updated_at = clock_timestamp()
            WHERE take_change_notices.status IN ('working', 'failed')
              AND take_change_notices.updated_at
                  <= clock_timestamp() - make_interval(secs => %s)
           RETURNING attempts""",
        (config_version, user_id, RETRY_AFTER_S),
    ).fetchone()
    return None if row is None else int(row["attempts"])


def _finish(cur, config_version: int, user_id: str, status: str, detail: str = "") -> None:
    cur.execute(
        """UPDATE take_change_notices
              SET status = %s, detail = %s, updated_at = clock_timestamp()
            WHERE config_version = %s AND user_id = %s""",
        (status, detail[:500], config_version, user_id),
    )


def sweep(
    *,
    send: Callable[[str, str, str, str], bool] | None = None,
    root: str | None = None,
    limit: int = BATCH,
) -> dict[str, int]:
    """Email every host still to be told of a waiting take change. Returns counts.

    ``send(subject, text, html, to)`` delivers an email; by default the
    scheduler's mailer. With no mail server configured nothing is sent or
    recorded, so the notices go out once there is one.
    """
    from psycopg.rows import dict_row

    from db import _get_pg_pool
    from price_book import take_changes_waiting
    from synthetic_accounts import is_monitor_account
    from take_rate import takes_for, terms_in_force

    counts = {"sent": 0, "failed": 0, "skipped": 0}
    if send is None:
        from scheduler import ALERT_CONFIG, send_email

        if not ALERT_CONFIG.get("email_enabled"):
            return counts

        def deliver(message: RenderedEmail, to: str) -> bool:
            return bool(
                send_email(message.subject, message.text, to_email=to, html_body=message.html)
            )

    else:

        def deliver(message: RenderedEmail, to: str) -> bool:
            return send(message.subject, message.text, message.html, to)

    if root is None:
        from ai_assistant_config import BASE_URL

        root = BASE_URL
    with _get_pg_pool().connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        for change in take_changes_waiting(conn):
            accounts = _untold(cur, change.config_version, limit)
            owners = [account["user_id"] for account in accounts]
            at = time.time()
            today = takes_for(conn, owners, terms_in_force(conn), at)
            then = takes_for(conn, owners, change.terms, at)
            conn.commit()
            for account in accounts:
                user_id = account["user_id"]
                attempt = _claim(cur, change.config_version, user_id)
                if attempt is None:
                    conn.commit()
                    continue
                skip = (
                    "synthetic monitor's account"
                    if is_monitor_account(account)
                    else "" if account.get("email") else "no email address"
                )
                if skip:
                    _finish(cur, change.config_version, user_id, "skipped", skip)
                    counts["skipped"] += 1
                    conn.commit()
                    continue
                conn.commit()  # the claim is visible before the email goes out
                try:
                    ok = deliver(
                        take_change_email(
                            account.get("name"),
                            today[user_id],
                            then[user_id],
                            change.terms,
                            change.starts_at,
                            root,
                        ),
                        account["email"],
                    )
                except Exception as exc:  # one address must not stop the others
                    log.warning("take change notice to %s failed: %s", user_id, exc)
                    ok = False
                _finish(
                    cur,
                    change.config_version,
                    user_id,
                    "done" if ok else "failed",
                    "" if ok else "send failed",
                )
                conn.commit()
                counts["sent" if ok else "failed"] += 1
                if not ok and attempt >= LOUD_AFTER:
                    log.error(
                        "host %s is still not told of the take change of config %s, which "
                        "starts %s",
                        user_id,
                        change.config_version,
                        change.starts_at.isoformat(),
                    )
    if any(counts.values()):
        log.info("take change notices: %s", counts)
    return counts
