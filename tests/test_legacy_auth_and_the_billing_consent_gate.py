"""The legacy password form is loopback-only, and the dead consent header is gone."""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")

from fastapi.testclient import TestClient

from api import app


def test_a_job_post_is_not_refused_for_a_missing_customer_header():
    response = TestClient(app).post("/api/jobs", json={})
    assert "Billing consent required" not in response.text


def test_legacy_auth_refuses_a_public_peer_and_accepts_loopback():
    public = TestClient(app).post("/_internal/legacy-auth/verify", json={})
    assert public.status_code == 403
    loopback = TestClient(app, client=("127.0.0.1", 50000)).post(
        "/_internal/legacy-auth/verify", json={}
    )
    assert loopback.status_code != 403
