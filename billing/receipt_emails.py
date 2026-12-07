"""Email the run receipt when an instance finishes.

On by default: a renter gets the receipt (billed seconds, the locked rate, what
was debited) without asking. The account's **Run receipts** setting
(``preferences.receipt_emails``) turns it off, and so does turning off email
notifications altogether.

A periodic sweep (``bg_worker`` task ``receipt_emails``) finds finished
customer instances and emails each receipt once (``XCELSIOR_RECEIPT_EMAILS=0``
stops it for the whole service):

* Only runs that ended after ``receipt_email_settings.enabled_since`` (when
  migration 168 ran), so switching the feature on mails nobody about old runs.
* It waits until the receipt is ``final`` and, for up to
  :data:`SETTLE_GRACE_SECONDS`, until it is ``reconciled`` (the last billing
  cycle has charged). After that it sends what the ledger says, outstanding
  amount included, rather than never sending.
* ``receipt_emails.job_id`` is the key: a sweep claims the row before it sends,
  so two sweeps cannot both email one run. A failed send is retried up to
  :data:`MAX_ATTEMPTS` times; opted-out accounts, serverless workers and Slurm
  runs are recorded as ``skipped`` so they are not looked at again.

Every number in the email comes from ``run_receipts.build_receipt``, the one
receipt builder the page, the API and MCP read.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from decimal import Decimal
from html import escape
from typing import Any, Callable
from urllib.parse import quote

from email_brand import (
    BORDER,
    CYAN,
    FONT,
    LEGAL_NAME,
    LOCKUP_LIGHT_PNG,
    NAVY,
    SURFACE,
    TEXT,
    TEXT_MUTED,
    TEXT_SECONDARY,
    VIOLET,
)
from money import MICROS_PER_CAD

log = logging.getLogger("xcelsior.receipt_emails")

PREFERENCE_KEY = "receipt_emails"
SETTLE_GRACE_SECONDS = 1800
MAX_ATTEMPTS = 3
BATCH = 25


def sweep_enabled() -> bool:
    """The operator switch: ``XCELSIOR_RECEIPT_EMAILS=0`` stops every receipt email."""
    return os.environ.get("XCELSIOR_RECEIPT_EMAILS", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def receipts_wanted(user: dict) -> bool:
    """Whether this account gets receipt emails. Default on."""
    if not int(user.get("notifications_enabled", 1) or 0):
        return False
    prefs = user.get("preferences") or {}
    if isinstance(prefs, str):
        try:
            prefs = json.loads(prefs)
        except ValueError:
            prefs = {}
    return (prefs if isinstance(prefs, dict) else {}).get(PREFERENCE_KEY, True) is not False


def _money(micros: int | None, *, exact: bool = False) -> str:
    if micros is None:
        return "Unavailable"
    amount = Decimal(micros) / MICROS_PER_CAD
    precision = exact or 0 < abs(amount) < Decimal("0.01")
    display = (
        f"{amount:,.6f}".rstrip("0").rstrip(".")
        if precision and micros % 10_000
        else f"{amount:,.2f}"
    )
    return f"CA${display}"


def _duration(seconds: float) -> str:
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    remainder = f"{secs:.2f}".rstrip("0").rstrip(".")
    if hours:
        return f"{int(hours)} h {int(minutes)} min {remainder} s"
    if minutes:
        return f"{int(minutes)} min {remainder} s"
    return f"{remainder} s"


@dataclass(frozen=True)
class ReceiptEmail:
    subject: str
    text: str
    html: str


def render_receipt_email(receipt: dict, base_url: str) -> ReceiptEmail:
    """Render the same receipt in the branded HTML and plain-text alternatives."""
    root = base_url.rstrip("/")
    job_id = str(receipt["job_id"])
    name = " ".join(str(receipt.get("name") or job_id).split()) or job_id
    gpu = receipt.get("gpu_model") or "GPU"
    count = int(receipt.get("gpu_count") or 1)
    gpus = f"{count} × {gpu}" if count > 1 else str(gpu)
    subject = "Your GPU run receipt"
    status = str(receipt.get("status") or "")
    outcome = {
        "completed": "Your run completed.",
        "failed": "Your run ended with an error.",
        "preempted": "Your run was interrupted.",
        "cancelled": "Your run was cancelled.",
        "terminated": "Your run was stopped.",
    }.get(status, "Your run has ended.")
    billed_time = _duration(float(receipt.get("billed_seconds") or 0))
    total = _money(receipt.get("total_micros"))
    rate = receipt.get("rate_micros_per_hour")
    rows = [("GPU", gpus), ("Billed time", billed_time)]
    if rate is not None:
        rows.append(("Rate", f"{_money(rate, exact=True)}/hr"))
    pending = receipt.get("outstanding_micros") or 0
    credits = receipt.get("credits_micros") or 0
    debit = receipt.get("wallet_debit_micros")
    note = ""
    if debit is not None and not pending and not credits and debit == receipt.get("total_micros"):
        note = "Paid from your Xcelsior wallet." if debit else "No charge for this run."
    elif debit is not None:
        rows.append(("Paid from wallet", _money(debit)))
    if pending:
        rows.append(("Pending wallet charge", _money(pending)))
    if credits:
        rows.append(("Credits and refunds", _money(credits)))

    receipt_url = f"{root}/dashboard/instances/{quote(job_id, safe='')}"
    settings_url = f"{root}/dashboard/settings"
    text = "\n".join(
        [
            subject,
            "",
            outcome,
            name,
            "",
            f"Run total · {total}",
            *([note] if note else []),
            "",
            *(f"{label} · {value}" for label, value in rows),
            "",
            "View your receipt",
            receipt_url,
            "",
            "Notification settings",
            settings_url,
        ]
    )
    details = "".join(
        f'<tr><th scope="row" align="left" style="padding:9px 14px 9px 0;border-bottom:1px solid {BORDER};'
        f'color:{TEXT_SECONDARY};font-weight:400">{escape(label)}</th>'
        f'<td align="right" style="padding:9px 0;border-bottom:1px solid {BORDER};color:{TEXT}">'
        f"{escape(value)}</td></tr>"
        for label, value in rows
    )
    billing_note = (
        f'<p style="margin:8px 0 0;color:{TEXT_SECONDARY};font-size:14px;line-height:1.5">{note}</p>'
        if note
        else ""
    )
    html = f"""<!doctype html>
<html lang="en-CA" dir="ltr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="dark">
  <meta name="supported-color-schemes" content="dark">
  <title>{subject}</title>
</head>
<body style="margin:0;padding:0;background-color:{NAVY};color:{TEXT};font-family:{FONT}">
<div lang="en-CA" dir="ltr" style="display:none;max-height:0;overflow:hidden;opacity:0;mso-hide:all">{outcome} {escape(gpus)} · {total}</div>
<table role="presentation" lang="en-CA" dir="ltr" width="100%" cellpadding="0" cellspacing="0" bgcolor="{NAVY}">
  <tr><td align="center" style="padding:24px 12px">
    <table role="presentation" width="560" cellpadding="0" cellspacing="0" bgcolor="{SURFACE}" style="width:100%;max-width:560px;border:1px solid {BORDER};border-radius:16px">
      <tr><td style="padding:28px 24px;font-family:{FONT}">
        <a href="{escape(root)}"><img src="{escape(root + LOCKUP_LIGHT_PNG)}" width="150" alt="Xcelsior" style="display:block;width:150px;height:auto;border:0"></a>
        <h1 style="margin:26px 0 8px;font-size:27px;line-height:1.2;color:{TEXT};font-weight:700">{subject}</h1>
        <p style="margin:0 0 4px;font-size:16px;line-height:1.5;color:{TEXT_SECONDARY}">{outcome}</p>
        <p dir="auto" style="margin:0 0 24px;font-size:15px;line-height:1.5;color:{TEXT};overflow-wrap:anywhere;word-break:break-word">{escape(name)}</p>
        <table role="presentation" width="100%" cellpadding="0" cellspacing="0" bgcolor="{NAVY}" style="border:1px solid {BORDER};border-radius:10px">
          <tr><td style="padding:16px 18px">
            <p style="margin:0 0 4px;color:{TEXT_SECONDARY};font-size:14px">Run total</p>
            <p style="margin:0;color:{TEXT};font-size:28px;line-height:1.2;font-weight:700">{total}</p>
            {billing_note}
          </td></tr>
        </table>
        <table aria-label="Billing details" width="100%" cellpadding="0" cellspacing="0" style="margin:12px 0 20px;font-family:{FONT};font-size:15px;line-height:1.45">{details}</table>
        <table role="presentation" cellpadding="0" cellspacing="0"><tr><td bgcolor="{VIOLET}" style="border-radius:8px">
          <a href="{escape(receipt_url)}" style="display:inline-block;padding:12px 20px;color:#ffffff;font-size:16px;line-height:20px;font-weight:600;text-decoration:none;border-radius:8px">View your receipt</a>
        </td></tr></table>
      </td></tr>
      <tr><td style="border-top:1px solid {BORDER};padding:17px 24px;font-family:{FONT};font-size:13px;line-height:1.5;color:{TEXT_MUTED}">
        {LEGAL_NAME} · <a href="{escape(settings_url)}" style="color:{CYAN};text-decoration:underline">Notification settings</a>
      </td></tr>
    </table>
  </td></tr>
</table>
</body>
</html>"""
    return ReceiptEmail(subject, text, html)


def _account_for_wallet(cur, owner_id: str) -> dict | None:
    return cur.execute(
        """SELECT email, preferences, notifications_enabled
             FROM users WHERE customer_id = %s
            ORDER BY created_at LIMIT 1""",
        (owner_id,),
    ).fetchone()


def _record(cur, job_id: str, owner_id: str, status: str, detail: str = "") -> None:
    cur.execute(
        """INSERT INTO receipt_emails (job_id, owner_id, status, detail)
           VALUES (%s, %s, %s, %s)
           ON CONFLICT (job_id) DO UPDATE
              SET status = EXCLUDED.status, detail = EXCLUDED.detail, updated_at = now()""",
        (job_id, owner_id, status, detail[:500]),
    )


def _claim(cur, job_id: str, owner_id: str) -> bool:
    """Take the run for this sweep; False when another sweep has it or it is done."""
    row = cur.execute(
        f"""INSERT INTO receipt_emails (job_id, owner_id, status)
            VALUES (%s, %s, 'sending')
            ON CONFLICT (job_id) DO UPDATE
               SET status = 'sending', attempts = receipt_emails.attempts + 1, updated_at = now()
             WHERE receipt_emails.status = 'failed'
               AND receipt_emails.attempts < {MAX_ATTEMPTS}
            RETURNING job_id""",
        (job_id, owner_id),
    ).fetchone()
    return row is not None


def _candidates(cur, since_epoch: float, limit: int) -> list[str]:
    from run_receipts import TERMINAL_JOB_STATES

    rows = cur.execute(
        f"""SELECT j.job_id FROM jobs j
             WHERE j.status = ANY(%s) AND COALESCE(j.owner_id, '') <> ''
               AND EXISTS (SELECT 1 FROM usage_meters m
                            WHERE m.job_id = j.job_id AND m.completed_at > %s)
               AND NOT EXISTS (SELECT 1 FROM receipt_emails r
                                WHERE r.job_id = j.job_id
                                  AND (r.status <> 'failed' OR r.attempts >= {MAX_ATTEMPTS}))
             ORDER BY j.submitted_at
             LIMIT %s""",
        (sorted(TERMINAL_JOB_STATES), since_epoch, limit),
    ).fetchall()
    return [row["job_id"] for row in rows]


def send_pending_receipt_emails(
    *,
    limit: int = BATCH,
    now: float | None = None,
    send: Callable[[str, str, str], bool] | None = None,
    base_url: str | None = None,
) -> dict[str, int]:
    """Email the receipts of finished runs that have not had one. Returns counts."""
    from psycopg.rows import dict_row

    from db import _get_pg_pool
    from run_receipts import build_receipt
    from scheduler import get_job

    if send is None:
        from scheduler import ALERT_CONFIG, send_email

        if not ALERT_CONFIG.get("email_enabled"):
            # No mail server here: leave every run unclaimed rather than
            # spend its retries on sends that cannot happen.
            return {"sent": 0, "failed": 0, "skipped": 0, "waiting": 0}

        def deliver(message: ReceiptEmail, to: str) -> bool:
            return bool(
                send_email(message.subject, message.text, to_email=to, html_body=message.html)
            )

    else:

        def deliver(message: ReceiptEmail, to: str) -> bool:
            return send(message.subject, message.text, to)

    if base_url is None:
        from ai_assistant_config import BASE_URL

        base_url = BASE_URL.rstrip("/")
    now = time.time() if now is None else now
    counts = {"sent": 0, "failed": 0, "skipped": 0, "waiting": 0}
    with _get_pg_pool().connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        setting = cur.execute(
            "SELECT EXTRACT(EPOCH FROM enabled_since) AS since FROM receipt_email_settings"
        ).fetchone()
        if setting is None:
            return counts
        for job_id in _candidates(cur, float(setting["since"]), limit):
            job = get_job(job_id)
            if not job:
                continue
            owner = str(job.get("owner") or job.get("owner_id") or "")
            if str(job.get("job_type") or "") == "serverless_worker" or job.get("hpc_cluster_id"):
                _record(cur, job_id, owner, "skipped", "not an instance")
                counts["skipped"] += 1
                conn.commit()
                continue
            receipt = build_receipt(cur, job)
            ended = receipt.get("ended_at") or 0
            if not receipt["final"] or (
                not receipt["reconciled"] and now - float(ended) < SETTLE_GRACE_SECONDS
            ):
                counts["waiting"] += 1
                continue
            account = _account_for_wallet(cur, owner)
            if account is None or not account.get("email"):
                _record(cur, job_id, owner, "skipped", "no account for this wallet")
                counts["skipped"] += 1
                conn.commit()
                continue
            if not receipts_wanted(account):
                _record(cur, job_id, owner, "skipped", "receipt emails turned off")
                counts["skipped"] += 1
                conn.commit()
                continue
            if not _claim(cur, job_id, owner):
                conn.commit()
                continue
            conn.commit()  # the claim is visible before the email goes out
            try:
                ok = deliver(render_receipt_email(receipt, base_url), account["email"])
            except Exception as exc:  # a mail outage must not stop the sweep
                log.warning("receipt email for %s failed: %s", job_id, exc)
                ok = False
            _record(cur, job_id, owner, "sent" if ok else "failed", "" if ok else "send failed")
            conn.commit()
            counts["sent" if ok else "failed"] += 1
    if counts["sent"] or counts["failed"]:
        log.info("receipt emails: %s", counts)
    return counts


def receipt_email_status(cur, job_id: str) -> dict[str, Any] | None:
    """What happened to one run's receipt email, for support and tests."""
    return cur.execute(
        "SELECT status, detail, attempts FROM receipt_emails WHERE job_id = %s", (job_id,)
    ).fetchone()
