"""Every email Xcelsior sends, rendered with realistic sample data.

The rules in ``test_every_email_greets_by_first_name_and_keeps_dates_out_of_its_subject``
run over this list, so an email added here is held to them. Add each new
email's builder here when you add the email.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

os.environ.setdefault("XCELSIOR_BASE_URL", "https://xcelsior.ca")

ROOT = "https://xcelsior.ca"
NAME = "Aaryn Biro"
#: 2026-12-10 01:42 UTC. Any sample that shows a date shows this one.
MOMENT = 1_796_866_960.0


def _product_update():
    import product_updates as pu

    issue = pu.load_issue("2026-11")
    return pu.render(issue, NAME, f"{ROOT}/unsubscribe?token=sample", "1 Example St\nToronto, ON")


def _receipt(status: str = "completed", **extra):
    from receipt_emails import render_receipt_email

    receipt = {
        "job_id": "job-7f3a2c",
        "name": "llama-finetune",
        "status": status,
        "gpu_model": "RTX 4090",
        "gpu_count": 1,
        "billed_seconds": 5432.0,
        "rate_micros_per_hour": 420_000,
        "total_micros": 633_733,
        "wallet_debit_micros": 633_733,
        "outstanding_micros": 0,
        "credits_micros": 0,
        "ended_at": MOMENT,
        **extra,
    }
    return render_receipt_email(receipt, ROOT, name=NAME)


def _take_change(*, ladder: bool = False):
    import take_notices
    from take_rate import Take
    from take_terms import LEVELS, TakeTerms

    levels = dict(zip(LEVELS, (2000, 1800, 1500, 1200) if ladder else (1500,) * 4))
    terms = TakeTerms(1500, ladder, levels)
    after = Take(terms.bp_for("veteran"), ladder, "veteran" if ladder else None)
    starts = datetime.fromtimestamp(MOMENT, timezone.utc)
    return take_notices.take_change_email(NAME, Take(2000, False, None), after, terms, starts, ROOT)


def _host_attention(lang: str):
    import host_notices
    from host_issues import describe

    return host_notices.render_attention(
        lang,
        machine="northrig",
        issue=describe("network_quality", lang, measured="1.1 Mbps, 10% packet loss"),
        root=ROOT,
        link=f"{ROOT}/dashboard/hosting?host=northrig&issue=network_quality",
        name=NAME,
    )


def every_email() -> dict:
    """``{name: RenderedEmail}`` for each email, in each shape it takes."""
    import account_emails as a
    import gpu_free_emails
    import host_notices
    import payout_emails
    import provider_expectations
    import support_tickets

    return {
        "verify-email": a.verify_email(NAME, f"{ROOT}/verify-email?token=sample"),
        "verify-email-resend": a.verify_email(
            NAME, f"{ROOT}/verify-email?token=sample", new_account=False
        ),
        "verify-email-no-name": a.verify_email("", f"{ROOT}/verify-email?token=sample"),
        "password-reset": a.password_reset(NAME, f"{ROOT}/reset-password?token=sample"),
        "confirm-new-email": a.confirm_new_email(
            NAME, "aaryn@example.com", f"{ROOT}/verify-email-change?token=sample"
        ),
        "email-changed-to": a.email_changed_to(
            NAME, "aaryn@example.com", f"{ROOT}/dashboard/settings#profile"
        ),
        "email-changed-from": a.email_changed_from(NAME, "old@example.com", "aaryn@example.com"),
        "welcome": a.welcome(NAME, f"{ROOT}/dashboard"),
        "provider-welcome": a.provider_welcome(
            NAME,
            provider_expectations.provider_welcome_paragraphs(),
            "https://docs.xcelsior.ca/earn",
        ),
        "team-added": a.team_added(NAME, "Research Lab", "member", f"{ROOT}/dashboard/settings"),
        "team-invited": a.team_invited(
            "Aaryn Biro", "Research Lab", "member", f"{ROOT}/accept-invite?token=sample"
        ),
        "team-removed": a.team_removed(NAME, "Research Lab", f"{ROOT}/dashboard"),
        "run-receipt": _receipt(),
        "run-receipt-failed": _receipt(
            "failed", wallet_debit_micros=0, outstanding_micros=633_733, credits_micros=0
        ),
        "gpu-free": gpu_free_emails.render(
            "en", handle="northrig", model="RTX 4090", root=ROOT, name=NAME
        ),
        "gpu-free-fr": gpu_free_emails.render(
            "fr", handle="northrig", model="RTX 4090", root=ROOT, name=NAME
        ),
        "payout-destination-changed": payout_emails.destination_changed(
            NAME, "Wise account ending 4821", datetime.fromtimestamp(MOMENT, timezone.utc), ROOT
        ),
        "wise-topup-needed": payout_emails.topup_needed(
            {
                "balance_micros": 2_000_000,
                "committed_micros": 102_000_000,
                "pending_approval_micros": 40_000_000,
                "shortfall_micros": 100_000_000,
                "shortfall_if_all_approved_micros": 140_000_000,
            },
            ROOT,
        ),
        "take-change": _take_change(),
        "take-change-by-level": _take_change(ladder=True),
        "product-update": _product_update(),
        "host-attention": _host_attention("en"),
        "host-attention-fr": _host_attention("fr"),
        "host-ready": host_notices.render_ready(
            "en",
            machine="northrig",
            root=ROOT,
            link=f"{ROOT}/dashboard/hosting?host=northrig",
            name=NAME,
        ),
        "host-ready-fr": host_notices.render_ready(
            "fr",
            machine="northrig",
            root=ROOT,
            link=f"{ROOT}/dashboard/hosting?host=northrig",
            name=NAME,
        ),
        "support-reply": support_tickets.render_reply_email(
            "en",
            number=42,
            subject="My GPU won't connect",
            root=ROOT,
            link=f"{ROOT}/dashboard/support?ticket=sample",
            name=NAME,
        ),
        "support-reply-fr": support_tickets.render_reply_email(
            "fr",
            number=42,
            subject="Mon GPU ne se connecte pas",
            root=ROOT,
            link=f"{ROOT}/dashboard/support?ticket=sample",
            name=NAME,
        ),
    }


def zero_balance_emails():
    """The two emails of a zero-balance hold.

    Kept beside :func:`every_email`: they repeat the day the data is deleted on
    purpose, which the rule that a date appears once does not allow.
    """
    import zero_balance_hold as hold
    from billing_terms import load_in_force_copy

    stored = hold.Held(disks=2, disk_bytes=48_000_000_000, volumes=1, volume_gb=100)
    terms = load_in_force_copy().terms
    return {
        "zero-balance": hold.zero_email(NAME, stored, MOMENT, ROOT, terms),
        "zero-balance-day-5": hold.day5_email(NAME, stored, MOMENT, ROOT, terms),
    }
