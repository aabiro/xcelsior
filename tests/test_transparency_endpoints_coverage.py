"""Smoke coverage for routes/transparency.py (UNTESTED_ENDPOINTS.md)."""

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from fastapi.testclient import TestClient

from api import app
from db import UserStore

client = TestClient(app)


def _admin_headers() -> dict:
    """A person signed in as a platform admin. The ledger refuses everyone else."""
    email = f"transcov-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Transparency"},
    )
    assert reg.status_code == 200, reg.text[:300]
    UserStore.update_user(email, {"is_admin": True})
    return {"Authorization": f"Bearer {reg.json()['access_token']}"}


def test_transparency_legal_request_and_respond():
    headers = _admin_headers()
    r = client.post(
        "/api/transparency/legal-request",
        headers=headers,
        json={
            "request_type": "subpoena",
            "requesting_country": "CA",
            "authority": "Test Court",
            "scope": "coverage smoke",
            "notes": "pytest",
        },
    )
    assert r.status_code == 200
    assert r.json().get("ok") is True
    request_id = r.json().get("request_id")
    assert request_id

    r2 = client.post(
        f"/api/transparency/legal-request/{request_id}/respond",
        params={"complied": False, "challenged": True, "notes": "challenged in test"},
        headers=headers,
    )
    assert r2.status_code == 200
    assert r2.json().get("ok") is True
    assert r2.json().get("request_id") == request_id


def test_transparency_report():
    r = client.get("/api/transparency/report?months=3", headers=_admin_headers())
    assert r.status_code == 200
    assert r.json().get("ok") is True
    assert "summary" in r.json()
    assert r.json().get("period_months") == 3
