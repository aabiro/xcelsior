"""Every API answer says X-Content-Type-Options: nosniff, refusals included.

The synthetic monitor's hardening check (api/synthetic/checks/hardening.spec.ts)
found production's JSON answers without it on 2026-12-06. The header comes
from NoSniffMiddleware in api/api.py, the outermost middleware, so the early
refusals of the auth and rate-limit middleware carry it as well.
"""

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def _nosniff(response) -> list[str]:
    return [v for k, v in response.headers.multi_items() if k.lower() == "x-content-type-options"]


def test_ordinary_answers_say_nosniff():
    for path in ("/healthz", "/api/status", "/api/pricing/reference"):
        response = client.get(path)
        assert response.status_code < 500, path
        assert _nosniff(response) == ["nosniff"], path


def test_refusals_and_missing_routes_say_nosniff():
    refused = client.get(
        "/api/billing/wallet/someone", headers={"Authorization": "Bearer not-a-token"}
    )
    assert refused.status_code in (401, 403)
    assert _nosniff(refused) == ["nosniff"]
    missing = client.get("/api/synthetic-monitor/no-such-route")
    assert missing.status_code == 404
    assert _nosniff(missing) == ["nosniff"]


def test_a_route_that_sets_the_header_keeps_one_copy():
    # /healthz sets it itself (api/routes/health.py) on some answers; never twice.
    response = client.get("/healthz")
    assert len(_nosniff(response)) == 1
