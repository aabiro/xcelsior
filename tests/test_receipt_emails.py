"""A finished instance's receipt is emailed once, by default, unless turned off.

The email is rendered from the same receipt the page shows; a run that ended
before the feature started is never mailed; two sweeps cannot both email one
run; an opted-out account is recorded as skipped and not looked at again.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from receipt_emails import (  # noqa: E402
    receipts_wanted,
    render_receipt_email,
    send_pending_receipt_emails,
)
from tests.test_run_receipts import billed_run  # noqa: E402,F401  (fixture)


def test_on_by_default_and_off_when_either_setting_is_off():
    assert receipts_wanted({"notifications_enabled": 1, "preferences": {}})
    assert receipts_wanted({"notifications_enabled": 1, "preferences": '{"onboarding": 1}'})
    assert not receipts_wanted(
        {"notifications_enabled": 1, "preferences": {"receipt_emails": False}}
    )
    assert not receipts_wanted({"notifications_enabled": 0, "preferences": {}})


def test_the_monitors_accounts_get_no_receipt(monkeypatch):
    from synthetic_accounts import MONITOR_EMAILS_ENV, is_monitor_account

    monkeypatch.delenv(MONITOR_EMAILS_ENV, raising=False)
    assert is_monitor_account({"email": "site-audit@xcelsior.ca"})
    assert is_monitor_account({"email": " Site-Audit-B@xcelsior.ca "})
    assert is_monitor_account({"email": "synthetic-canary+abc123@example.com"})
    assert not is_monitor_account({"email": "renter@example.org"})
    assert not is_monitor_account({"email": ""})
    assert not is_monitor_account(None)
    monkeypatch.setenv(MONITOR_EMAILS_ENV, "probe@xcelsior.ca")
    assert is_monitor_account({"email": "probe@xcelsior.ca"})
    assert not is_monitor_account({"email": "site-audit@xcelsior.ca"})


def test_the_email_says_what_the_receipt_says():
    receipt = {
        "job_id": "job-1",
        "name": "fine-tune",
        "status": "completed",
        "gpu_model": "RTX 3060",
        "gpu_count": 1,
        "billed_seconds": 5432.0,
        "rate_micros_per_hour": 120_000,
        "total_micros": 181_067,
        "hourly_rounded_micros": 240_000,
        "hourly_rounded_label": "if billed in whole hours at the same rate",
        "wallet_debit_micros": 181_067,
        "outstanding_micros": 0,
        "credits_micros": 0,
        "ended_at": 1_796_867_000.0,
    }
    message = render_receipt_email(receipt, "https://xcelsior.example", name="Ada Lovelace")
    assert message.subject == "Your RTX 3060 run is complete"
    assert message.text.startswith("Paid from your wallet: CA$0.18\n\nHi Ada,\n\n")
    assert "Your run is complete. Here's your receipt." in message.text
    assert "Billed time: 1 h 30 min 32 s" in message.text
    assert "Rate at launch: $0.12/hr" in message.text
    assert "Run name: fine-tune" in message.text
    assert "Ended: Dec 10, 2026, 1:43 AM UTC" in message.text
    for body in (message.text, message.html):
        assert "https://xcelsior.example/dashboard/instances/job-1" in body
        assert "https://xcelsior.example/dashboard/settings" in body
        assert "$0.24" not in body
        assert "Pending charge" not in body
        assert "Manage receipt emails" in body
        # The currency is named once, on the total.
        assert body.count("CA$") == 1, body
    # The mark carries no alt text: the word "Xcelsior" is printed beside it.
    assert '<img src="https://xcelsior.example/site-assets/assets/png/icon-gradient-512.png"' in (
        message.html
    )


def test_failed_run_preserves_fractional_billing_and_escapes_the_email():
    message = render_receipt_email(
        {
            "job_id": "job-2",
            "name": "<b>CUDA test</b>",
            "status": "failed",
            "gpu_model": "RTX 2060",
            "billed_seconds": 26.5,
            "rate_micros_per_hour": 80_000,
            "total_micros": 589,
            "wallet_debit_micros": 0,
            "outstanding_micros": 589,
            "credits_micros": 100,
        },
        "https://xcelsior.example/",
    )
    assert message.subject == "Your RTX 2060 run ended with an error"
    assert "Your run ended with an error." in message.text
    assert "Billed time: 26.5 s" in message.text
    assert "Run total: CA$0.000589" in message.text
    assert "Pending charge: $0.000589" in message.text
    assert "Credits and refunds: $0.0001" in message.text
    assert "<b>CUDA test</b>" not in message.html
    assert "&lt;b&gt;CUDA test&lt;/b&gt;" in message.html


def test_a_stopped_run_with_no_debit_has_one_clear_total():
    message = render_receipt_email(
        {
            "job_id": "job-3",
            "name": "gantry-rtx2060-cuda-smoke-example",
            "status": "terminated",
            "gpu_model": "RTX 2060",
            "billed_seconds": 26,
            "rate_micros_per_hour": 80_000,
            "total_micros": 0,
            "wallet_debit_micros": 0,
        },
        "https://xcelsior.example",
    )
    assert "Your run was stopped." in message.text
    assert "Run total: No charge" in message.text
    assert "Billed time: 26 s" in message.text
    assert "gantry-rtx2060-cuda-smoke-example" not in message.subject
    assert message.html.index('aria-label="Run details"') < message.html.index("View your receipt")
    for body in (message.text, message.html):
        assert "$0.00" not in body
        assert "Paid from wallet" not in body


def _status(job_id):
    from db import _get_pg_pool

    with _get_pg_pool().connection() as conn:
        return conn.execute(
            "SELECT status, attempts FROM receipt_emails WHERE job_id=%s", (job_id,)
        ).fetchone()


def _cleanup(job_id):
    from db import _get_pg_pool

    with _get_pg_pool().connection() as conn:
        conn.execute("DELETE FROM receipt_emails WHERE job_id=%s", (job_id,))


@pytest.fixture
def started_before_the_run():
    """The feature started an hour ago, so the test run counts as new."""
    from db import _get_pg_pool

    with _get_pg_pool().connection() as conn:
        old = conn.execute("SELECT enabled_since FROM receipt_email_settings").fetchone()[0]
        conn.execute("UPDATE receipt_email_settings SET enabled_since = now() - interval '1 hour'")
    yield
    with _get_pg_pool().connection() as conn:
        conn.execute("UPDATE receipt_email_settings SET enabled_since = %s", (old,))


@pytest.mark.needs_db
def test_a_finished_run_is_emailed_once(billed_run, started_before_the_run, monkeypatch):
    import scheduler

    client, headers, customer_id, native = billed_run
    job_id = native["job_id"]
    smtp = MagicMock()
    monkeypatch.setattr(scheduler.smtplib, "SMTP", smtp)
    monkeypatch.setitem(scheduler.ALERT_CONFIG, "email_enabled", True)
    monkeypatch.setitem(scheduler.ALERT_CONFIG, "email_from", "Xcelsior <test@xcelsior.example>")
    capture = smtp.return_value.__enter__.return_value.send_message

    def delivered_receipts():
        messages = [call.args[0] for call in capture.call_args_list]
        return [
            message
            for message in messages
            if any(
                job_id in part.get_payload(decode=True).decode()
                for part in message.walk()
                if part.get_content_type() == "text/plain"
            )
        ]

    try:
        send_pending_receipt_emails(base_url="https://xcelsior.example", limit=1000)
        mine = delivered_receipts()
        assert len(mine) == 1
        receipt = client.get(f"/api/instances/{job_id}/receipt", headers=headers).json()["receipt"]
        me = client.get("/api/auth/me", headers=headers).json()["user"]
        expected = render_receipt_email(receipt, "https://xcelsior.example", name=me.get("name"))
        delivered = mine[0]
        assert delivered["Subject"] == expected.subject
        assert delivered.get_content_type() == "multipart/alternative"
        assert [part.get_content_type() for part in delivered.get_payload()] == [
            "text/plain",
            "text/html",
        ]
        for part, body in zip(delivered.get_payload(), (expected.text, expected.html), strict=True):
            assert part.get_payload(decode=True).decode() == body
        assert tuple(_status(job_id)) == ("sent", 1)
        # A second sweep sends nothing more for this run.
        send_pending_receipt_emails(base_url="https://xcelsior.example", limit=1000)
        assert len(delivered_receipts()) == 1
    finally:
        _cleanup(job_id)


@pytest.mark.needs_db
def test_an_opted_out_account_is_skipped(billed_run, started_before_the_run):
    client, headers, customer_id, native = billed_run
    job_id = native["job_id"]
    r = client.put("/api/users/me/preferences", headers=headers, json={"receipt_emails": False})
    assert r.status_code == 200, r.text
    assert (
        client.get("/api/users/me/preferences", headers=headers).json()["receipt_emails"] is False
    )
    outbox = []
    try:
        send_pending_receipt_emails(send=lambda s, b, t: outbox.append(b) or True, limit=1000)
        assert not [b for b in outbox if job_id in b]
        assert _status(job_id)[0] == "skipped"
    finally:
        _cleanup(job_id)


@pytest.mark.needs_db
def test_a_failed_send_is_retried_then_given_up(billed_run, started_before_the_run):
    _, _, _, native = billed_run
    job_id = native["job_id"]
    try:
        for _ in range(5):
            send_pending_receipt_emails(send=lambda s, b, t: False, limit=1000)
        assert tuple(_status(job_id)) == ("failed", 3)
    finally:
        _cleanup(job_id)


@pytest.mark.needs_db
def test_a_run_from_before_the_feature_is_never_emailed(billed_run):
    """enabled_since is when migration 168 ran; the fixture's run ended after it,
    so move the start past the run."""
    from db import _get_pg_pool

    _, _, _, native = billed_run
    job_id = native["job_id"]
    with _get_pg_pool().connection() as conn:
        old = conn.execute("SELECT enabled_since FROM receipt_email_settings").fetchone()[0]
        conn.execute("UPDATE receipt_email_settings SET enabled_since = now() + interval '1 hour'")
    outbox = []
    try:
        send_pending_receipt_emails(send=lambda s, b, t: outbox.append(b) or True, limit=1000)
        assert not [b for b in outbox if job_id in b]
        assert _status(job_id) is None
    finally:
        with _get_pg_pool().connection() as conn:
            conn.execute("UPDATE receipt_email_settings SET enabled_since = %s", (old,))
        _cleanup(job_id)


def test_the_operator_switch_stops_the_sweep(monkeypatch):
    from receipt_emails import sweep_enabled

    monkeypatch.delenv("XCELSIOR_RECEIPT_EMAILS", raising=False)
    assert sweep_enabled()
    for off in ("0", "false", "OFF"):
        monkeypatch.setenv("XCELSIOR_RECEIPT_EMAILS", off)
        assert not sweep_enabled()
