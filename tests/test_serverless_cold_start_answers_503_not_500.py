"""A cold serverless endpoint answers its first request with a retryable 503.

The OpenAI-compatible routes wait up to 45 s for a worker and, when none is
ready, raise 503 `worker_warming_timeout` with the endpoint's warm summary:
the client retries on it while the worker starts. The summary lists the
workers' database rows, and since workers carry a UUID `attempt_id` the error
handler could not render it: every first request to a cold endpoint reached
the customer as a 500 (found by the synthetic monitor's inference canary,
2026-12-08, on a bge-m3 endpoint whose worker was in fact booting).

These drive the real routes and the app's real error handler, with only the
wait replaced by a worker that is still booting.
"""

from __future__ import annotations

import datetime
import os
import uuid

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("XCELSIOR_ENV", "test")

from api import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def _fresh_auth_rate_limits():
    import api as api_mod
    import routes._deps as deps

    api_mod._RATE_BUCKETS.clear()
    deps._AUTH_RATE_BUCKETS.clear()


@pytest.fixture
def headers():
    email = f"sls-cold-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Cold start"},
    )
    assert reg.status_code == 200, reg.text[:300]
    body = reg.json()
    auth = {"Authorization": f"Bearer {body['access_token']}"}
    customer_id = (body.get("user") or {}).get("customer_id")
    dep = client.post(
        f"/api/billing/wallet/{customer_id}/deposit", json={"amount_cad": 50.0}, headers=auth
    )
    assert dep.status_code == 200, dep.text[:300]
    return auth


def _preset(headers: dict, model_ref: str) -> str:
    r = client.post(
        "/api/v2/serverless/endpoints",
        json={
            "name": f"cold-{uuid.uuid4().hex[:6]}",
            "mode": "preset",
            "managed_engine": "vllm",
            "model_ref": model_ref,
            "gpu_tier": "RTX 4090",
            "min_workers": 0,
            "max_workers": 1,
        },
        headers=headers,
    )
    assert r.status_code == 200, r.text[:400]
    return r.json()["endpoint"]["endpoint_id"]


@pytest.fixture
def booting(monkeypatch):
    """No worker is ready; one is booting, as its database row reads."""
    import routes.serverless as sls

    attempt = uuid.uuid4()

    def wait(endpoint_id, ep, **_kw):
        row = {
            "worker_id": "swk-cold",
            "endpoint_id": endpoint_id,
            "state": "booting",
            "attempt_id": attempt,
            "allocated_at": datetime.datetime(2026, 12, 8, 4, 24, tzinfo=datetime.timezone.utc),
        }
        return None, {"endpoint_id": endpoint_id, "state": "booting", "workers": [row]}

    async def wait_async(endpoint_id, ep, **_kw):
        return wait(endpoint_id, ep, **_kw)

    monkeypatch.setattr(sls, "_warm_worker_row", lambda endpoint_id: None)
    monkeypatch.setattr(sls, "_wait_for_warm_worker", wait)
    monkeypatch.setattr(sls, "_wait_for_warm_worker_async", wait_async)
    monkeypatch.setattr(sls._svc(), "warm_endpoint", lambda *a, **k: {}, raising=False)
    monkeypatch.setattr(sls, "_preflight_dashboard_test", lambda ep: None)
    return attempt


@pytest.mark.parametrize(
    ("model_ref", "route", "body"),
    [
        (
            "BAAI/bge-m3",
            "/v1/serverless/{id}/openai/v1/embeddings",
            {"model": "BAAI/bge-m3", "input": ["ready"]},
        ),
        (
            "Qwen/Qwen3-8B-AWQ",
            "/v1/serverless/{id}/openai/v1/chat/completions",
            {"model": "Qwen/Qwen3-8B-AWQ", "messages": [{"role": "user", "content": "hi"}]},
        ),
        (
            "Qwen/Qwen3-8B-AWQ",
            "/api/v2/serverless/endpoints/{id}/test/openai/v1/chat/completions",
            {"model": "Qwen/Qwen3-8B-AWQ", "messages": [{"role": "user", "content": "hi"}]},
        ),
    ],
    ids=["embeddings", "chat", "dashboard-test-chat"],
)
def test_a_cold_endpoint_answers_503_with_its_warm_summary(
    headers, booting, model_ref, route, body
) -> None:
    endpoint_id = _preset(headers, model_ref)
    r = client.post(route.format(id=endpoint_id), json=body, headers=headers)
    assert r.status_code == 503, f"a booting worker answered {r.status_code}: {r.text[:300]}"
    error = r.json()["error"]
    assert error["code"] == "worker_warming_timeout"
    worker = error["warm"]["workers"][0]
    assert worker["state"] == "booting"
    assert worker["attempt_id"] == str(booting)
    assert worker["allocated_at"].startswith("2026-12-08T04:24")
