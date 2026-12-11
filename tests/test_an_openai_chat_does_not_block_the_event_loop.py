"""An OpenAI chat does not block the event loop.

A chat that is waiting on its worker must leave the loop free for every
other request. A thread watches the worker for the request, and the loop
has to notice that watch while the worker is still waiting.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from api import app  # noqa: E402
from tests.fixtures.fake_vllm_upstream import _VLLMHandler  # noqa: E402

client = TestClient(app)


@pytest.fixture
def funded(fake_vllm_port):
    email = f"loop-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Loop"},
    )
    assert reg.status_code == 200, reg.text[:300]
    login = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text[:200]
    body = login.json()
    user = reg.json().get("user") or body.get("user") or {}
    headers = {"Authorization": f"Bearer {body['access_token']}"}
    deposit = client.post(
        f"/api/billing/wallet/{user['customer_id']}/deposit",
        json={"amount_cad": 20.0, "description": "event loop"},
        headers=headers,
    )
    assert deposit.status_code == 200, deposit.text[:200]
    return headers


def _endpoint(headers: dict, *, model: str) -> str:
    created = client.post(
        "/api/v2/serverless/endpoints",
        headers=headers,
        json={
            "gpu_type": "RTX 4090",
            "name": f"loop-{uuid.uuid4().hex[:6]}",
            "mode": "preset",
            "model_name": model,
            "min_workers": 0,
            "max_workers": 1,
        },
    )
    assert created.status_code == 200, created.text[:300]
    return created.json()["endpoint"]["endpoint_id"]


async def _loop_notices_the_wait(
    http: httpx.AsyncClient, method_path: str, headers: dict, body: dict
):
    """The loop must observe the worker's wait, not sit inside it."""
    before = len(_VLLMHandler.requests_log)
    seen = threading.Event()

    def watch() -> None:
        deadline = time.perf_counter() + 5
        while len(_VLLMHandler.requests_log) <= before and time.perf_counter() < deadline:
            time.sleep(0.01)
        seen.set()

    threading.Thread(target=watch, daemon=True).start()
    _VLLMHandler.delay_sec = 1.2
    try:
        call = asyncio.create_task(http.post(method_path, headers=headers, json=body))
        started = time.perf_counter()
        while not seen.is_set():
            await asyncio.sleep(0.02)
            if time.perf_counter() - started > 3:
                break
        noticed = time.perf_counter() - started
        assert seen.is_set(), "the worker never saw the request"
        assert noticed < 0.5, noticed
        other = await http.get("/api/v2/serverless/enabled")
        assert other.status_code == 200, other.text[:200]
        result = await call
        assert result.status_code == 200, result.text[:300]
    finally:
        _VLLMHandler.delay_sec = 0


async def test_a_slow_openai_chat_leaves_the_event_loop_free(funded, fake_vllm_port):
    headers = funded
    endpoint_id = _endpoint(headers, model="Qwen/Qwen3-8B")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        await _loop_notices_the_wait(
            http,
            f"/v1/serverless/{endpoint_id}/openai/v1/chat/completions",
            headers,
            {"model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": "hi"}]},
        )
    client.delete(f"/api/v2/serverless/endpoints/{endpoint_id}", headers=headers)


async def test_a_slow_openai_embedding_leaves_the_event_loop_free(funded, fake_vllm_port):
    headers = funded
    endpoint_id = _endpoint(headers, model="BAAI/bge-m3")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        await _loop_notices_the_wait(
            http,
            f"/v1/serverless/{endpoint_id}/openai/v1/embeddings",
            headers,
            {"model": "BAAI/bge-m3", "input": "hi"},
        )
    client.delete(f"/api/v2/serverless/endpoints/{endpoint_id}", headers=headers)
