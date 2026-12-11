"""A streamed chat is charged for the tokens it sent.

Upstream is asked for a usage chunk even when the client did not ask. The
client sees that chunk only when it asked. A client that leaves after N
content events is charged for those N, and the ledger says the count was
estimated.
"""

from __future__ import annotations

import os
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from api import app  # noqa: E402
from serverless.repo import ServerlessRepo  # noqa: E402
from tests.fixtures.fake_vllm_upstream import _VLLMHandler  # noqa: E402

client = TestClient(app)


def _headers() -> dict:
    email = f"stream-bill-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Stream"},
    )
    assert reg.status_code == 200, reg.text[:300]
    login = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text[:200]
    body = login.json()
    user = reg.json().get("user") or body.get("user") or {}
    headers = {"Authorization": f"Bearer {body['access_token']}"}
    deposit = client.post(
        f"/api/billing/wallet/{user['customer_id']}/deposit",
        json={"amount_cad": 20.0, "description": "stream billing"},
        headers=headers,
    )
    assert deposit.status_code == 200, deposit.text[:200]
    return headers


def _endpoint(headers: dict) -> str:
    created = client.post(
        "/api/v2/serverless/endpoints",
        headers=headers,
        json={
            "gpu_type": "RTX 4090",
            "name": f"stream-{uuid.uuid4().hex[:6]}",
            "mode": "preset",
            "model_name": "Qwen/Qwen3-8B",
            "min_workers": 0,
            "max_workers": 1,
        },
    )
    assert created.status_code == 200, created.text[:300]
    return created.json()["endpoint"]["endpoint_id"]


def _chat(headers: dict, endpoint_id: str, *, stream_options: dict | None, key: str) -> str:
    payload = {
        "model": "Qwen/Qwen3-8B",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
    }
    if stream_options is not None:
        payload["stream_options"] = stream_options
    with client.stream(
        "POST",
        f"/v1/serverless/{endpoint_id}/openai/v1/chat/completions",
        headers={**headers, "idempotency-key": key},
        json=payload,
    ) as resp:
        assert resp.status_code == 200, resp.read()
        return "".join(resp.iter_text())


@pytest.fixture
def endpoint(fake_vllm_port):
    headers = _headers()
    endpoint_id = _endpoint(headers)
    yield headers, endpoint_id
    client.delete(f"/api/v2/serverless/endpoints/{endpoint_id}", headers=headers)


def test_a_stream_without_stream_options_is_still_charged(endpoint):
    headers, endpoint_id = endpoint
    body = _chat(headers, endpoint_id, stream_options=None, key="stream-no-options")
    assert "Signal" in body
    assert '"usage"' not in body
    rows = ServerlessRepo().list_token_ledger(endpoint_id)
    assert len(rows) == 1
    prof = _VLLMHandler.usage_profiles["chat"]
    assert rows[0]["input_tokens"] == prof["prompt_tokens"]
    assert rows[0]["output_tokens"] == prof["completion_tokens"]
    assert rows[0]["usage_estimated"] is False


def test_a_client_that_asked_for_usage_receives_it_and_one_that_did_not_receives_none(endpoint):
    headers, endpoint_id = endpoint
    asked = _chat(
        headers,
        endpoint_id,
        stream_options={"include_usage": True},
        key="stream-asked",
    )
    silent = _chat(headers, endpoint_id, stream_options=None, key="stream-silent")
    assert '"usage"' in asked
    assert '"usage"' not in silent


async def test_a_stream_cut_off_after_n_chunks_is_charged_for_n(endpoint):
    headers, endpoint_id = endpoint
    _VLLMHandler.stream_contents = ["one", "two", "three", "four"]
    _VLLMHandler.hold_after_chunks = 2
    _VLLMHandler.hold_timeout_sec = 0.4
    _VLLMHandler.stream_release.clear()
    seen = 0
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            async with http.stream(
                "POST",
                f"/v1/serverless/{endpoint_id}/openai/v1/chat/completions",
                headers={**headers, "idempotency-key": "stream-cut"},
                json={
                    "model": "Qwen/Qwen3-8B",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            ) as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if '"content"' in line:
                        seen += 1
                    if seen >= 2:
                        break
    finally:
        _VLLMHandler.stream_release.set()
        _VLLMHandler.hold_after_chunks = 0
        _VLLMHandler.hold_timeout_sec = 15
        _VLLMHandler.stream_contents = ["Signal"]

    assert seen == 2
    rows = ServerlessRepo().list_token_ledger(endpoint_id)
    assert len(rows) == 1, rows
    assert rows[0]["output_tokens"] == 2
    assert rows[0]["usage_estimated"] is True
