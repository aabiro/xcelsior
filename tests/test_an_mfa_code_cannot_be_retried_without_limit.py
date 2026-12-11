"""A wrong MFA code is counted, and a TOTP code works once per step."""

from __future__ import annotations

import os
import time
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pyotp
from fastapi.testclient import TestClient

from api import app
from db import MfaStore, UserStore, auth_connection

client = TestClient(app)


def _user() -> str:
    email = f"mfa-limit-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "AccountGate123!", "name": "MFA"},
    )
    assert reg.status_code == 200, reg.text[:300]
    return email


def _challenge(email: str) -> str:
    challenge_id = f"ch-{uuid.uuid4().hex}"
    MfaStore.create_challenge(
        {
            "challenge_id": challenge_id,
            "email": email,
            "challenge_data": "{}",
            "expires_at": time.time() + 600,
        }
    )
    return challenge_id


def test_five_wrong_codes_end_the_challenge():
    email = _user()
    secret = pyotp.random_base32()
    MfaStore.create_method({"email": email, "method_type": "totp", "secret": secret, "enabled": 1})
    challenge_id = _challenge(email)
    client.cookies.clear()
    try:
        statuses = []
        for _ in range(5):
            response = client.post(
                "/api/auth/mfa/verify",
                json={"challenge_id": challenge_id, "method": "totp", "code": "000000"},
            )
            statuses.append(response.status_code)
        assert statuses[:4] == [400, 400, 400, 400]
        assert statuses[4] == 429
    finally:
        with auth_connection() as conn:
            user_id = UserStore.get_user(email)["user_id"]
            conn.execute("DELETE FROM mfa_challenges WHERE user_id = %s", (user_id,))
            conn.execute("DELETE FROM mfa_methods WHERE user_id = %s", (user_id,))
            conn.execute("DELETE FROM users WHERE email = %s", (email,))


def test_the_same_totp_code_is_refused_the_second_time():
    email = _user()
    secret = pyotp.random_base32()
    MfaStore.create_method({"email": email, "method_type": "totp", "secret": secret, "enabled": 1})
    code = pyotp.TOTP(secret).now()
    first_id = _challenge(email)
    second_id = _challenge(email)
    client.cookies.clear()
    try:
        first = client.post(
            "/api/auth/mfa/verify",
            json={"challenge_id": first_id, "method": "totp", "code": code},
        )
        second = client.post(
            "/api/auth/mfa/verify",
            json={"challenge_id": second_id, "method": "totp", "code": code},
        )
        assert first.status_code == 200, first.text[:300]
        assert second.status_code == 400, second.text[:200]
    finally:
        with auth_connection() as conn:
            user_id = UserStore.get_user(email)["user_id"]
            conn.execute("DELETE FROM mfa_challenges WHERE user_id = %s", (user_id,))
            conn.execute("DELETE FROM mfa_methods WHERE user_id = %s", (user_id,))
            conn.execute("DELETE FROM users WHERE email = %s", (email,))
