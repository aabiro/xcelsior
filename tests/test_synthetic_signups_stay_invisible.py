"""The synthetic monitor can sign up for real without anyone being alerted, mailed or counted.

A real sign-up sends a Telegram "New Signup", a live-feed event, a verification
email, a welcome email on verification and, with consent, a Meta conversion
event. The registration canary signs up every few hours, so only a request
carrying the server's synthetic key *and* a canary address
(``synthetic-canary+<id>@example.com``) is treated as the monitor's: the
account is marked, none of those fire, and the verification token comes back
so the canary can verify through the real endpoint. See
core/synthetic_accounts.py.
"""

from __future__ import annotations

import os
import time
import uuid

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ["XCELSIOR_AUTH_RATE_LIMIT_REQUESTS"] = "5000"
os.environ["XCELSIOR_RATE_LIMIT_REQUESTS"] = "5000"

import synthetic_accounts as sa  # noqa: E402

KEY = "k" * 40


class _Req:
    def __init__(self, headers: dict[str, str]):
        self.headers = headers


def _canary_email() -> str:
    return f"synthetic-canary+{uuid.uuid4().hex[:12]}@example.com"


# ── who counts as the monitor ───────────────────────────────────────────


@pytest.mark.parametrize(
    "email, ok",
    [
        ("synthetic-canary+abc123@example.com", True),
        ("SYNTHETIC-CANARY+ABC123@EXAMPLE.COM", True),
        ("synthetic-canary+abc@example.com", False),  # id too short
        ("synthetic-canary@example.com", False),
        ("synthetic-canary+abc123@example.org", False),
        ("someone+synthetic-canary@example.com", False),
        ("synthetic-canary+abc123@example.com.evil.ca", False),
        (None, False),
    ],
)
def test_only_the_canary_address_shape_is_synthetic(email, ok):
    assert sa.is_synthetic_address(email) is ok


def test_a_sign_up_is_the_monitors_only_with_the_key_and_a_canary_address(monkeypatch):
    email = _canary_email()
    good = _Req({sa.SIGNUP_HEADER: KEY})
    monkeypatch.delenv(sa.SIGNUP_KEY_ENV, raising=False)
    assert not sa.signup_is_synthetic(good, email), "no key configured, nothing is synthetic"
    monkeypatch.setenv(sa.SIGNUP_KEY_ENV, "short")
    assert not sa.signup_is_synthetic(_Req({sa.SIGNUP_HEADER: "short"}), email)
    monkeypatch.setenv(sa.SIGNUP_KEY_ENV, KEY)
    assert sa.signup_is_synthetic(good, email)
    assert not sa.signup_is_synthetic(_Req({}), email)
    assert not sa.signup_is_synthetic(_Req({sa.SIGNUP_HEADER: KEY[:-1] + "x"}), email)
    assert not sa.signup_is_synthetic(good, "person@example.ca"), "the key alone is not enough"


def test_a_marked_account_is_synthetic_and_nothing_else_is():
    assert sa.is_synthetic_user({"preferences": {"synthetic": True}})
    assert not sa.is_synthetic_user({"preferences": {"synthetic": "true"}})
    assert not sa.is_synthetic_user({"preferences": {}})
    assert not sa.is_synthetic_user({"email": _canary_email()}), "the address alone marks nothing"
    assert not sa.is_synthetic_user(None)


# ── what the sign-up does ───────────────────────────────────────────────


@pytest.fixture
def side_effects(monkeypatch):
    from fastapi.testclient import TestClient

    from api import app
    import meta_capi
    import routes.auth as auth

    calls: list[str] = []
    monkeypatch.setattr(auth, "alert", lambda *a, **k: calls.append("telegram alert"))
    monkeypatch.setattr(auth, "broadcast_sse", lambda *a, **k: calls.append("live-feed event"))
    monkeypatch.setattr(auth, "_send_team_email", lambda *a, **k: calls.append(f"email {a[1]!r}"))
    monkeypatch.setattr(meta_capi, "track_event", lambda *a, **k: calls.append("meta event"))
    monkeypatch.setenv(sa.SIGNUP_KEY_ENV, KEY)
    return TestClient(app), calls


def test_the_monitors_sign_up_alerts_mails_and_counts_nobody(side_effects):
    from db import UserStore

    client, calls = side_effects
    email = _canary_email()
    res = client.post(
        "/api/auth/register",
        json={"email": email, "password": "Synthetic-pass-123", "name": "Synthetic monitor"},
        headers={sa.SIGNUP_HEADER: KEY},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["synthetic"] is True and body["verification_token"]
    assert calls == [], f"a synthetic sign-up still set off: {calls}"
    user = UserStore.get_user(email)
    assert sa.is_synthetic_user(user)
    assert not user["email_verified"], "the canary verifies through the real endpoint"

    verified = client.post("/api/auth/verify-email", json={"token": body["verification_token"]})
    assert verified.status_code == 200, verified.text
    assert UserStore.get_user(email)["email_verified"]


def test_without_the_key_the_same_address_signs_up_like_anyone(side_effects):
    client, calls = side_effects
    res = client.post(
        "/api/auth/register",
        json={"email": _canary_email(), "password": "Synthetic-pass-123", "name": "Someone"},
    )
    assert res.status_code == 200, res.text
    assert "verification_token" not in res.json()
    assert "telegram alert" in calls and "live-feed event" in calls


def test_mail_to_a_canary_address_is_never_sent(monkeypatch):
    import smtplib
    import threading

    import routes.teams as teams
    import scheduler

    def refuse(*a, **k):
        raise AssertionError("an SMTP connection was opened for a canary address")

    monkeypatch.setitem(scheduler.ALERT_CONFIG, "email_enabled", True)
    monkeypatch.setitem(scheduler.ALERT_CONFIG, "smtp_host", "smtp.invalid")
    monkeypatch.setattr(smtplib, "SMTP", refuse)
    monkeypatch.setattr(smtplib, "SMTP_SSL", refuse)
    monkeypatch.setattr(threading, "Thread", refuse)
    teams._send_team_email(_canary_email(), "Welcome", "body", require_delivery=True)


def test_no_meta_event_is_sent_for_a_marked_account(monkeypatch):
    import meta_capi

    def refuse(*a, **k):
        raise AssertionError("consent was consulted for the monitor's account")

    monkeypatch.setattr(meta_capi, "resolve_consent", refuse)
    meta_capi.track_event(
        "CompleteRegistration", "evt-1", user={"preferences": {"synthetic": True}}
    )


# ── what a dead run leaves behind ───────────────────────────────────────


def _make_user(email: str, created_at: float, marked: bool) -> str:
    from db import UserStore

    user_id = f"user-{uuid.uuid4().hex[:12]}"
    UserStore.create_user(
        {
            "user_id": user_id,
            "email": email,
            "customer_id": f"cust-{uuid.uuid4().hex[:8]}",
            "created_at": created_at,
        }
    )
    if marked:
        UserStore.update_user(email, {"preferences": {"synthetic": True}})
    return user_id


def _deletion_requested(user_id: str) -> bool:
    from privacy_deletion import _pool, subject_reference
    from db import UserStore

    user = UserStore.get_user_by_id(user_id)
    ref = subject_reference(user_id, user["email"])
    with _pool().connection() as conn:
        return bool(
            conn.execute(
                "SELECT 1 FROM privacy_deletion_requests WHERE subject_reference_hash = %s", (ref,)
            ).fetchone()
        )


def test_the_janitor_deletes_only_old_canary_accounts():
    try:
        from privacy_deletion import _pool

        with _pool().connection() as conn:
            if not conn.execute("SELECT to_regclass('privacy_deletion_requests')").fetchone()[0]:
                pytest.skip("privacy deletion schema not present")
    except Exception as exc:  # pragma: no cover - environment without the workflow
        pytest.skip(f"privacy deletion workflow unavailable: {exc}")

    old = time.time() - sa.STALE_AFTER_SECONDS - 60
    stale = _make_user(_canary_email(), old, marked=True)
    fresh = _make_user(_canary_email(), time.time(), marked=True)
    unmarked = _make_user(_canary_email(), old, marked=False)
    impostor = _make_user(f"person-{uuid.uuid4().hex[:6]}@example.ca", old, marked=True)

    sa.sweep_stale_accounts(limit=1000)

    assert _deletion_requested(stale)
    assert not _deletion_requested(fresh), "a run still using its account lost it"
    assert not _deletion_requested(unmarked), "an unmarked account is not the monitor's"
    assert not _deletion_requested(impostor), "a marked account without a canary address"
