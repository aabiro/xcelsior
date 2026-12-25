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
    import topup_emails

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
        "auto-topup-off": topup_emails.auto_topup_off(
            NAME, declines=3, balance_micros=4_200_000, amount_micros=25_000_000, root=ROOT
        ),
        "auto-topup-off-at-zero": topup_emails.auto_topup_off(
            NAME, declines=3, balance_micros=0, amount_micros=25_000_000, root=ROOT
        ),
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
