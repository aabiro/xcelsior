"""At zero balance a customer's disks are held, with an email at zero and a second later, then deleted.

The definitive billing rules ("A stopped disk at zero balance", decided
December 13) and the owner's Phase 5 decisions (2026-12-18): when a balance
reaches zero, that customer's disks are kept for 7 days and nothing more is
charged while the balance stays at zero. The customer gets an email when it
reaches zero and another on day 5, and every disk (stopped instances' stored
disks and volumes) is deleted at the end of day 7 unless they top up first.

How long the hold lasts and when the second email goes out are settings in
the pricing config (``zero_balance_hold_s`` and
``zero_balance_second_email_s``, migration 224; 7 days and 4 days after the
zero, the start of day 5). A hold follows the config in force when its first
step was taken, recorded on each of its steps
(``zero_balance_hold_steps.config_version``), so a later config never moves a
deletion date an email already promised.

- **The clock** is ``wallets.zero_since`` (migration 218), kept by a trigger:
  set when the wallet is suspended for its balance, cleared by a top-up. Day 1
  is the first 24 hours after it; the hold ends ``zero_balance_hold_s`` after it.
- **At zero** (:func:`at_zero`) is that clock, or an empty wallet. Storage of an
  account at zero is recorded as waived, never charged then or later
  (``stored_disks`` and the volume billing in ``billing.py``).
- **The sweep** (``bg_worker`` task ``zero_balance_hold``) walks the wallets at
  zero that hold something and does each step of their hold once
  (``zero_balance_hold_steps``): the email at zero, the second email (step
  ``day5_email``) and, when the hold ends, the deletion. The deletion waits until the
  second email was sent, or there was no one to send it to, so nothing is deleted
  unannounced; the first is not sent after it, and a second email that went out late still gives its full warning
  (:func:`deletion_time`). A step that fails is tried again, further and further
  apart but never given up, and its data is kept, uncharged, until it works. A
  top-up before the deletion clears the clock and nothing happens.
- **The deletion** lets go of every stored disk (reason ``zero_balance``),
  terminates every stopped instance (a stopped instance is its disk), detaches
  and deletes every volume. A volume attached to an instance that is still
  running is left and the step is retried.

The two emails are service notices about the customer's data, so they are sent
whatever the account's notification settings say, except to the synthetic
monitor's accounts.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

from psycopg import sql

from billing_terms import DAY_S, BillingTerms
from email_brand import Email, RenderedEmail, compose, greeting, human_date

log = logging.getLogger("xcelsior.zero_balance_hold")

#: How long a failed step waits for each next try; the last wait repeats. A step
#: is never given up: mail that was down for a day must not leave a customer
#: untold, nor a deletion that could not finish keep their data for good.
RETRY_WAITS_S = (300, 3600, 6 * 3600, DAY_S)
#: Tries after which a failing step is logged as an error, for an operator.
ALARM_AFTER = 3
#: Emails that fail one after another before a sweep takes the mail server to be
#: down and sends no more; each one can wait on it, and the other background
#: jobs, billing among them, wait for the sweep.
MAIL_DOWN_AFTER = 3
#: A second email this much after its time went out late, and moves the deletion.
LATE_S = 3600
#: A claim left ``working`` by a sweep that died mid-step is stale after
#: this: the step is claimable again instead of never being retried.
CLAIM_STALE_S = 3600
SUPPORT = "support@xcelsior.ca"

#: An account is at zero while its zero-balance clock runs, or when it holds nothing.
AT_ZERO_SQL = "(w.zero_since IS NOT NULL OR w.balance_micros <= 0)"

#: Volume statuses that still hold data (``volumes._VALID_TRANSITIONS``).
HELD_VOLUME_STATUSES = ("provisioning", "available", "attached", "error")


def at_zero(wallet: dict | None) -> bool:
    """Whether storage of this wallet's account is waived: its clock runs, or it is empty."""
    if wallet is None:
        return True
    return wallet.get("zero_since") is not None or int(wallet.get("balance_micros") or 0) <= 0


def zero_periods(conn, owner: str, start: float, end: float) -> list[tuple[float, float | None]]:
    """The intervals ``owner`` spent at zero that overlap ``[start, end]``.

    Recorded by the wallet trigger (migration 218) as each interval opens
    and closes, so a top-up does not erase the record of the time before it:
    the storage meters split their slices at these boundaries and waive
    only the part inside an interval.
    """
    rows = conn.execute(
        """SELECT started_at, ended_at FROM wallet_zero_periods
            WHERE customer_id = %s AND started_at < %s
              AND (ended_at IS NULL OR ended_at > %s)
            ORDER BY started_at""",
        (owner, end, start),
    ).fetchall()
    periods: list[tuple[float, float | None]] = []
    for row in rows:
        began = row["started_at"] if isinstance(row, dict) else row[0]
        ended = row["ended_at"] if isinstance(row, dict) else row[1]
        periods.append((float(began), None if ended is None else float(ended)))
    return periods


def in_zero_period(periods: list[tuple[float, float | None]], at: float) -> bool:
    """Whether the instant ``at`` falls inside one of the zero intervals."""
    return any(began <= at and (ended is None or at < ended) for began, ended in periods)


def period_boundary(periods: list[tuple[float, float | None]], start: float, end: float) -> float:
    """The first interval END strictly inside ``(start, end)``, or ``end``.

    Only ends cut: a slice that reaches into a zero interval is waived
    whole (the wallet was empty when the tick read it, and a charge for the
    part before would fail anyway), but time after a top-up is chargeable,
    so the slice stops at the top-up and the rest is billed by later ticks.
    """
    cuts = [ended for _began, ended in periods if ended is not None and start < ended < end]
    return min(cuts) if cuts else end


@dataclass(frozen=True)
class Held:
    """What an account at zero still has stored."""

    disks: int
    disk_bytes: int
    volumes: int
    volume_gb: int

    def __bool__(self) -> bool:
        return bool(self.disks or self.volumes)

    def details(self) -> tuple[tuple[str, str], ...]:
        rows = []
        if self.disks:
            size = self.disk_bytes / 10**9
            rows.append(
                (
                    "Stopped instance disks",
                    f"{self.disks} ({size:,.1f} GB)",
                )
            )
        if self.volumes:
            rows.append(("Volumes", f"{self.volumes} ({self.volume_gb:,} GB)"))
        return tuple(rows)


def held(cur, owner: str) -> Held:
    """The stored disks and volumes ``owner`` still holds."""
    disks = cur.execute(
        """SELECT count(*) AS n, COALESCE(sum(size_bytes), 0)::bigint AS bytes
             FROM instance_disks WHERE owner_id = %s AND deleted_at IS NULL""",
        (owner,),
    ).fetchone()
    volumes = cur.execute(
        """SELECT count(*) AS n, COALESCE(sum(size_gb), 0)::bigint AS gb
             FROM volumes WHERE owner_id = %s AND status = ANY(%s)""",
        (owner, list(HELD_VOLUME_STATUSES)),
    ).fetchone()
    return Held(
        disks=int(disks["n"]),
        disk_bytes=int(disks["bytes"]),
        volumes=int(volumes["n"]),
        volume_gb=int(volumes["gb"]),
    )


# ── The emails ────────────────────────────────────────────────────────


def _email(
    *,
    subject: str,
    preview: str,
    headline: str,
    name: str | None,
    lead: tuple[str, ...],
    stored: Held,
    deletes_at: float,
    root: str,
) -> RenderedEmail:
    root = root.rstrip("/")
    return compose(
        Email(
            kind="money",
            subject=subject,
            preview=preview,
            headline=headline,
            greeting=greeting(name),
            lead=lead,
            details=(*stored.details(), ("Deleted on", human_date(deletes_at))),
            details_label="What is kept until then",
            action=("Add funds", f"{root}/dashboard/billing"),
            notes=(
                "Nothing is charged while your balance is at zero. Adding any amount keeps "
                "everything and starts your billing again.",
                f"Questions? Reply to this email or write to {SUPPORT}.",
            ),
            reason=(
                "You're getting this because your Xcelsior balance is at zero and your "
                "account still stores data."
            ),
            footer_links=(("Privacy", f"{root}/privacy"), ("Terms", f"{root}/terms")),
        ),
        root,
    )


def _days_left(deletes_at: float, now: float) -> str:
    """The days from ``now`` to the deletion, a started day counting whole."""
    count = max(1, math.ceil(round(deletes_at - now) / DAY_S))
    return "1 day" if count == 1 else f"{count} days"


def zero_email(
    name: str | None, stored: Held, deletes_at: float, now: float, root: str
) -> RenderedEmail:
    """The email when the balance reaches zero, as it reads when sent at ``now``."""
    kept = _days_left(deletes_at, now)
    return _email(
        subject=f"Your balance is at zero: your disks are kept for {kept}",
        preview=f"Add funds by {human_date(deletes_at)} to keep your data.",
        headline=f"Your disks are kept for {kept}",
        name=name,
        lead=(
            "Your Xcelsior balance reached zero, so your running instances were stopped. "
            f"Your stopped instances' disks and your volumes are kept for {kept}. If you add "
            f"funds before {human_date(deletes_at)}, everything stays; after that they are "
            "deleted and can't be recovered.",
        ),
        stored=stored,
        deletes_at=deletes_at,
        root=root,
    )


def day5_email(
    name: str | None, stored: Held, deletes_at: float, now: float, root: str
) -> RenderedEmail:
    """The second email of the hold (day 5 under the seeded config), sent at ``now``."""
    left = _days_left(deletes_at, now)
    return _email(
        subject=f"Your disks will be deleted in {left}",
        preview=f"Add funds by {human_date(deletes_at)} to keep your data.",
        headline=f"Your disks are deleted in {left}",
        name=name,
        lead=(
            "Your Xcelsior balance is still at zero. On "
            f"{human_date(deletes_at)} your stopped instances, their disks and your volumes "
            "are deleted and can't be recovered. Adding any amount before then keeps them.",
        ),
        stored=stored,
        deletes_at=deletes_at,
        root=root,
    )


# ── The sweep ─────────────────────────────────────────────────────────


#: The config a hold that has begun follows, or NULL before its first step:
#: the config its steps recorded. A step that records none was taken by a
#: release before migration 224, which held disks 7 days with the second email
#: at 4: in a deploy the old release sweeps on the 224 schema between the
#: migration and the swap. 224 seeded those values into every config there was,
#: and configs are append-only, so such a hold follows the oldest config.
#: Fixed SQL text, composed into the two queries below with ``psycopg.sql``.
_HOLD_CONFIG = sql.SQL("""COALESCE(
    (SELECT min(config_version) FROM zero_balance_hold_steps
      WHERE customer_id = %(owner)s AND zero_since = %(zero_since)s),
    (SELECT min(config_version) FROM pricing_configs
      WHERE EXISTS (SELECT 1 FROM zero_balance_hold_steps
                     WHERE customer_id = %(owner)s AND zero_since = %(zero_since)s)))""")


def hold_terms(cur, owner: str, zero_since: float) -> tuple[int, BillingTerms]:
    """``(config_version, terms)`` this hold follows.

    The config its steps recorded when the first was taken (:data:`_HOLD_CONFIG`);
    before any step, the config in force, which :func:`_claim` then records on
    the first. A hold never changes config once it has begun, so the dates its
    emails give stay true.
    """
    from price_book import billing_terms_of_version, settings_in_force

    row = cur.execute(
        sql.SQL("SELECT {} AS config_version").format(_HOLD_CONFIG),
        {"owner": owner, "zero_since": zero_since},
    ).fetchone()
    version = row["config_version"] if row else None
    conn = cur.connection
    if version is None:
        current = settings_in_force(conn)
        return current.config_version, current.billing_terms
    return int(version), billing_terms_of_version(conn, int(version))


def _claim(
    cur,
    owner: str,
    zero_since: float,
    step: str,
    config_version: int,
    *,
    now: float | None = None,
) -> bool:
    """Take ``step`` of this hold; False when another sweep has it or it is not due.

    Every step of a hold records the config the hold follows
    (:data:`_HOLD_CONFIG`); ``config_version`` (the config the caller read) is
    recorded only by the first. The claim holds the wallet's lock until its
    transaction ends, so two sweeps cannot both find a step due, nor two that
    read the config either side of a publish record two.
    """
    now = time.time() if now is None else now
    cur.execute("SELECT 1 FROM wallets WHERE customer_id = %s FOR UPDATE", (owner,))
    if not _due(cur, owner, zero_since, step, now):
        return False
    cur.execute(
        sql.SQL("""INSERT INTO zero_balance_hold_steps
               (customer_id, zero_since, step, status, config_version, updated_at)
            VALUES (%(owner)s, %(zero_since)s, %(step)s, 'working',
                    COALESCE({}, %(config_version)s), to_timestamp(%(now)s))
            ON CONFLICT (customer_id, zero_since, step) DO UPDATE
               SET status = 'working', attempts = zero_balance_hold_steps.attempts + 1,
                   updated_at = EXCLUDED.updated_at""").format(_HOLD_CONFIG),
        {
            "owner": owner,
            "zero_since": zero_since,
            "step": step,
            "config_version": config_version,
            "now": now,
        },
    )
    return True


def _finish(
    cur,
    owner: str,
    zero_since: float,
    step: str,
    status: str,
    detail: str = "",
    *,
    now: float | None = None,
):
    cur.execute(
        """UPDATE zero_balance_hold_steps
              SET status = %s, detail = %s, updated_at = to_timestamp(%s)
            WHERE customer_id = %s AND zero_since = %s AND step = %s""",
        (status, detail[:500], time.time() if now is None else now, owner, zero_since, step),
    )


def _status(cur, owner: str, zero_since: float, step: str) -> tuple[str | None, int, float]:
    """``(status, tries, when it last changed)`` of a step; no status before its first try."""
    row = cur.execute(
        """SELECT status, attempts, extract(epoch FROM updated_at) AS updated
             FROM zero_balance_hold_steps
            WHERE customer_id = %s AND zero_since = %s AND step = %s""",
        (owner, zero_since, step),
    ).fetchone()
    if row is None:
        return (None, 0, 0.0)
    return (row["status"], int(row["attempts"]), float(row["updated"]))


def _due(cur, owner: str, zero_since: float, step: str, now: float) -> bool:
    """Whether ``step`` is still to do: never tried, failed long enough ago
    (:data:`RETRY_WAITS_S`), or claimed by a sweep that died before finishing it."""
    status, attempts, updated = _status(cur, owner, zero_since, step)
    if status is None:
        return True
    if status == "failed":
        return now - updated >= RETRY_WAITS_S[min(attempts, len(RETRY_WAITS_S)) - 1]
    return status == "working" and now - updated >= CLAIM_STALE_S


def deletion_time(cur, owner: str, zero_since: float, terms: BillingTerms, now: float) -> float:
    """When this hold deletes its disks, as far as is known at ``now``.

    The end of the hold, unless the second email went out late or, its time
    past, has still to go out: then as long after that email as one sent on time
    gives. With no one to warn (the email was skipped) it is the end of the hold.
    """
    ends = zero_since + terms.zero_balance_hold_s
    status, _attempts, updated = _status(cur, owner, zero_since, "day5_email")
    if status == "skipped":
        return ends
    sent = updated if status == "done" else now
    if sent <= zero_since + terms.zero_balance_second_email_s + LATE_S:
        return ends
    return sent + terms.zero_balance_hold_s - terms.zero_balance_second_email_s


def _announced(cur, owner: str, zero_since: float) -> bool:
    """Whether the second email of this hold went out, or there was no one to send it to."""
    return _status(cur, owner, zero_since, "day5_email")[0] in ("done", "skipped")


def _still_at_zero(cur, owner: str, zero_since: float) -> bool:
    """Whether the wallet's clock still reads ``zero_since``, holding the wallet's lock."""
    row = cur.execute(
        "SELECT zero_since FROM wallets WHERE customer_id = %s FOR UPDATE", (owner,)
    ).fetchone()
    return row is not None and row["zero_since"] == zero_since


def _account(cur, owner: str) -> dict | None:
    return cur.execute(
        """SELECT email, name, role FROM users WHERE customer_id = %s
            ORDER BY created_at LIMIT 1""",
        (owner,),
    ).fetchone()


def _email_step(
    conn,
    cur,
    owner: str,
    zero_since: float,
    step: str,
    stored: Held,
    *,
    deliver: Callable[[RenderedEmail, str], bool],
    root: str,
    config_version: int,
    terms: BillingTerms,
    now: float | None = None,
) -> str:
    from synthetic_accounts import is_monitor_account

    now = time.time() if now is None else now
    if not _claim(cur, owner, zero_since, step, config_version, now=now):
        conn.commit()
        return "settled"
    # The hold follows the config its first step recorded. On a hold's first
    # sweep another sweep may have recorded one between this sweep's read and
    # its claim; the email gives that hold's dates, never this sweep's guess.
    _version, terms = hold_terms(cur, owner, zero_since)
    account = _account(cur, owner)
    if account is None or not account.get("email"):
        _finish(cur, owner, zero_since, step, "skipped", "no account for this wallet", now=now)
        conn.commit()
        return "skipped"
    if is_monitor_account(account):
        _finish(cur, owner, zero_since, step, "skipped", "synthetic monitor's account", now=now)
        conn.commit()
        return "skipped"
    deletes_at = deletion_time(cur, owner, zero_since, terms, now)
    tries = _status(cur, owner, zero_since, step)[1]
    conn.commit()  # the claim is visible before the email goes out
    render = zero_email if step == "zero_email" else day5_email
    try:
        ok = deliver(render(account.get("name"), stored, deletes_at, now, root), account["email"])
    except Exception as exc:  # a mail outage must not stop the sweep
        log.warning("zero-balance %s for %s failed: %s", step, owner, exc)
        ok = False
    if not ok and tries >= ALARM_AFTER:
        log.error("zero-balance %s for %s has failed %d times", step, owner, tries)
    _finish(
        cur,
        owner,
        zero_since,
        step,
        "done" if ok else "failed",
        "" if ok else "send failed",
        now=now,
    )
    conn.commit()
    return "sent" if ok else "failed"


def _topped_up(owner: str, zero_since: float) -> bool:
    """Whether the wallet's zero-balance clock no longer reads ``zero_since``.

    The deletion below is several steps in several transactions, and the
    wallet lock of the first check does not span them: a top-up can land
    between the check and a termination or a volume deletion. Each
    destructive step therefore asks again, under the wallet lock, and the
    deletion stops where it is when the answer changes.
    """
    from psycopg.rows import dict_row

    from db import _get_pg_pool

    with _get_pg_pool().connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT zero_since FROM wallets WHERE customer_id = %s FOR UPDATE", (owner,))
        row = cur.fetchone()
        conn.commit()
    return row is None or row["zero_since"] != zero_since


def _delete_everything(owner: str, zero_since: float, *, billing, volumes) -> list[str]:
    """Let go of every disk ``owner`` holds; the problems that are left, if any."""
    from psycopg.rows import dict_row

    from db import _get_pg_pool

    problems: list[str] = []
    pool = _get_pg_pool()
    with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        if not _still_at_zero(cur, owner, zero_since):
            return ["topped up"]
        cur.execute(
            """UPDATE instance_disks
                  SET deleted_at = clock_timestamp(), deleted_reason = 'zero_balance'
                WHERE owner_id = %s AND deleted_at IS NULL""",
            (owner,),
        )
        stopped = [
            row["job_id"]
            for row in cur.execute(
                """SELECT job_id FROM jobs
                    WHERE COALESCE(spec->>'owner', spec->>'owner_id', owner_id) = %s
                      AND status = 'stopped'""",
                (owner,),
            )
        ]
        conn.commit()
    for job_id in stopped:
        if _topped_up(owner, zero_since):
            problems.append("topped up")
            return problems
        try:
            result = billing.terminate_instance(job_id)
            if not result.get("terminated"):
                problems.append(f"{job_id}: not terminated ({result.get('reason')})")
                continue
            volumes.detach_all_for_instance(job_id)
        except Exception as exc:
            problems.append(f"{job_id}: {exc}")
    with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        if not _still_at_zero(cur, owner, zero_since):
            problems.append("topped up")
            conn.commit()
            return problems
        stored = cur.execute(
            """SELECT v.volume_id,
                      (SELECT a.instance_id FROM volume_attachments a
                        WHERE a.volume_id = v.volume_id AND a.detached_at = 0 LIMIT 1)
                        AS instance_id,
                      (SELECT j.status FROM volume_attachments a
                         JOIN jobs j ON j.job_id = a.instance_id
                        WHERE a.volume_id = v.volume_id AND a.detached_at = 0 LIMIT 1)
                        AS instance_status
                 FROM volumes v WHERE v.owner_id = %s AND v.status = ANY(%s)
                ORDER BY v.created_at""",
            (owner, list(HELD_VOLUME_STATUSES)),
        ).fetchall()
        conn.commit()
    for volume in stored:
        if _topped_up(owner, zero_since):
            problems.append("topped up")
            break
        try:
            if volume["instance_id"]:
                if volume["instance_status"] not in (
                    "stopped",
                    "terminated",
                    "cancelled",
                    "failed",
                    "completed",
                ):
                    # Detaching only queues an unmount on the host; deleting
                    # under a live workload would race it. The volume is
                    # left and the step is retried, as the rules say.
                    problems.append(
                        f"{volume['volume_id']}: attached to a "
                        f"{volume['instance_status']} instance; left for a later sweep"
                    )
                    continue
                volumes.detach_all_for_instance(volume["instance_id"])
            volumes.delete_volume(volume["volume_id"], owner)
        except Exception as exc:
            problems.append(f"{volume['volume_id']}: {exc}")
    return problems


def sweep(
    *,
    now: float | None = None,
    send: Callable[[str, str, str, str], bool] | None = None,
    root: str | None = None,
    billing=None,
    volumes=None,
) -> dict[str, int]:
    """Do the due steps of every zero-balance hold. Returns counts.

    Every hold, on every sweep: one that waits on something stays at the front
    by age, so a sweep of only the oldest would keep newer customers untold.

    ``send(subject, text, html, to)`` delivers an email; by default the
    scheduler's mailer, and with no mail server configured the sweep sends
    nothing and deletes nothing.
    """
    from psycopg.rows import dict_row

    from db import _get_pg_pool

    if send is None:
        from scheduler import ALERT_CONFIG, send_email

        if not ALERT_CONFIG.get("email_enabled"):
            return {"sent": 0, "failed": 0, "skipped": 0, "deleted": 0, "waiting": 0}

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
    if billing is None:
        from billing import get_billing_engine

        billing = get_billing_engine()
    if volumes is None:
        from volumes import get_volume_engine

        volumes = get_volume_engine()
    began, started = time.time() if now is None else now, time.monotonic()

    def clock() -> float:
        """The sweep's time: a sweep that sends many emails runs for minutes."""
        return began + time.monotonic() - started

    counts = {"sent": 0, "failed": 0, "skipped": 0, "deleted": 0, "waiting": 0}
    failed_in_a_row = 0
    with _get_pg_pool().connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        holds = cur.execute(
            """SELECT customer_id, zero_since FROM wallets
                WHERE zero_since IS NOT NULL
                  AND (EXISTS (SELECT 1 FROM instance_disks d
                                WHERE d.owner_id = wallets.customer_id
                                  AND d.deleted_at IS NULL)
                       OR EXISTS (SELECT 1 FROM volumes v
                                   WHERE v.owner_id = wallets.customer_id
                                     AND v.status = ANY(%s)))
                ORDER BY zero_since""",
            (list(HELD_VOLUME_STATUSES),),
        ).fetchall()
        conn.commit()
        for hold in holds:
            owner, zero_since = hold["customer_id"], float(hold["zero_since"])
            try:
                stored = held(cur, owner)
                conn.commit()
                if not stored:
                    continue
                for step in ("zero_email", "day5_email"):
                    if failed_in_a_row >= MAIL_DOWN_AFTER:
                        break  # the mail server is down: the next sweep tries again
                    # Each decision reads the hold's terms afresh: another sweep
                    # may have recorded the hold's first step, under the config
                    # it read, since this sweep last looked.
                    version, terms = hold_terms(cur, owner, zero_since)
                    conn.commit()
                    after = 0 if step == "zero_email" else terms.zero_balance_second_email_s
                    now = clock()
                    if now - zero_since < after or not _due(cur, owner, zero_since, step, now):
                        conn.commit()
                        continue
                    # The second email says all the first does, and the date it
                    # gives is the one kept: the first has nothing left to say.
                    if step == "zero_email" and _announced(cur, owner, zero_since):
                        conn.commit()
                        continue
                    if not _still_at_zero(cur, owner, zero_since):
                        conn.commit()
                        break  # topped up since the sweep began
                    outcome = _email_step(
                        conn,
                        cur,
                        owner,
                        zero_since,
                        step,
                        stored,
                        deliver=deliver,
                        root=root,
                        config_version=version,
                        terms=terms,
                        now=now,
                    )
                    if outcome in counts:
                        counts[outcome] += 1
                    if outcome == "failed":
                        failed_in_a_row += 1
                        if failed_in_a_row == MAIL_DOWN_AFTER:
                            log.error("zero-balance emails keep failing: no more in this sweep")
                    elif outcome == "sent":
                        failed_in_a_row = 0
                version, terms = hold_terms(cur, owner, zero_since)
                conn.commit()
                now = clock()
                if now - zero_since < terms.zero_balance_hold_s:
                    continue
                # Nothing is deleted unannounced. While the second email keeps
                # failing the data is kept (its storage is not charged) and the
                # email is tried again.
                announced = _announced(cur, owner, zero_since)
                deletes_at = deletion_time(cur, owner, zero_since, terms, now)
                conn.commit()
                if not announced:
                    counts["waiting"] += 1
                    continue
                # The deletion keeps the date the hold's emails gave.
                if now < deletes_at:
                    continue
                if not _claim(cur, owner, zero_since, "deleted", version, now=now):
                    conn.commit()
                    continue
                conn.commit()
                problems = _delete_everything(owner, zero_since, billing=billing, volumes=volumes)
                if problems == ["topped up"]:
                    _finish(cur, owner, zero_since, "deleted", "skipped", "topped up", now=now)
                elif problems:
                    _finish(
                        cur, owner, zero_since, "deleted", "failed", "; ".join(problems), now=now
                    )
                    log.error("zero-balance deletion for %s left: %s", owner, problems)
                else:
                    _finish(cur, owner, zero_since, "deleted", "done", now=now)
                    counts["deleted"] += 1
                conn.commit()
            except Exception as exc:
                conn.rollback()
                log.error("zero-balance hold for %s failed: %s", owner, exc)
    if any(counts.values()):
        log.info("zero-balance holds: %s", counts)
    return counts


def hold_view(
    wallet: dict[str, Any] | None, conn, *, now: float | None = None
) -> dict[str, Any] | None:
    """The hold an account is in, for the wallet page: when it started and ends.

    Read in ``conn`` under the hold's own config (:func:`hold_terms`) and from
    the same :func:`deletion_time`, so the page gives the date the emails gave.
    """
    if not wallet or wallet.get("zero_since") is None:
        return None
    from psycopg.rows import dict_row

    since = float(wallet["zero_since"])
    with conn.cursor(row_factory=dict_row) as cur:
        owner = str(wallet["customer_id"])
        _version, terms = hold_terms(cur, owner, since)
        deletes_at = deletion_time(cur, owner, since, terms, time.time() if now is None else now)
    return {"zero_since": since, "deletes_at": deletes_at}
