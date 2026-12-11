"""An OpenAI chat keeps the fields the worker supports.

stop, tools, top_p, response_format and the other standard OpenAI fields are
sent upstream. max_completion_tokens becomes max_tokens, and user is never
sent to the host. A field the worker is not given is refused, rather than
dropped.
"""

from __future__ import annotations

import os
import uuid

from fastapi.testclient import TestClient

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from api import app  # noqa: E402
from tests.fixtures.fake_vllm_upstream import _VLLMHandler  # noqa: E402

client = TestClient(app)


def test_supported_chat_fields_are_forwarded_and_unknown_fields_are_refused(fake_vllm_port):
    email = f"fields-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "ChatFields123!", "name": "Fields"},
    )
    assert reg.status_code == 200, reg.text[:300]
    login = client.post("/api/auth/login", json={"email": email, "password": "ChatFields123!"})
    assert login.status_code == 200, login.text[:200]
    body = login.json()
    user = reg.json().get("user") or body.get("user") or {}
    headers = {"Authorization": f"Bearer {body['access_token']}"}
    deposit = client.post(
        f"/api/billing/wallet/{user['customer_id']}/deposit",
        json={"amount_cad": 20.0, "description": "chat fields"},
        headers=headers,
    )
    assert deposit.status_code == 200, deposit.text[:200]
    created = client.post(
        "/api/v2/serverless/endpoints",
        headers=headers,
        json={
            "gpu_type": "RTX 4090",
            "name": f"fields-{uuid.uuid4().hex[:6]}",
            "mode": "preset",
            "model_name": "Qwen/Qwen3-8B",
            "min_workers": 0,
            "max_workers": 1,
        },
    )
    assert created.status_code == 200, created.text[:300]
    endpoint_id = created.json()["endpoint"]["endpoint_id"]
    url = f"/v1/serverless/{endpoint_id}/openai/v1/chat/completions"
    messages = [{"role": "user", "content": "hi"}]
    before = len(_VLLMHandler.requests_log)
    ok = client.post(
        url,
        headers=headers,
        json={
            "model": "Qwen/Qwen3-8B",
            "messages": messages,
            "stop": ["END"],
            "tools": [{"type": "function", "function": {"name": "ping"}}],
            "top_p": 0.2,
            "response_format": {"type": "text"},
        },
    )
    assert ok.status_code == 200, ok.text[:300]
    sent = _VLLMHandler.requests_log[before]["body"]
    assert sent["stop"] == ["END"]
    assert sent["top_p"] == 0.2
    assert sent["tools"][0]["function"]["name"] == "ping"
    assert sent["response_format"] == {"type": "text"}

    before = len(_VLLMHandler.requests_log)
    common = client.post(
        url,
        headers=headers,
        json={
            "model": "Qwen/Qwen3-8B",
            "messages": messages,
            "tools": [{"type": "function", "function": {"name": "ping"}}],
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "seed": 7,
            "presence_penalty": 0.1,
            "frequency_penalty": 0.2,
            "n": 1,
            "user": "end-user-42",
            "max_completion_tokens": 64,
        },
    )
    assert common.status_code == 200, common.text[:300]
    sent = _VLLMHandler.requests_log[before]["body"]
    assert sent["tool_choice"] == "auto"
    assert sent["parallel_tool_calls"] is False
    assert sent["seed"] == 7
    assert sent["presence_penalty"] == 0.1
    assert sent["frequency_penalty"] == 0.2
    assert sent["max_tokens"] == 64
    assert "max_completion_tokens" not in sent
    assert "user" not in sent

    more_than_one = client.post(
        url,
        headers=headers,
        json={"model": "Qwen/Qwen3-8B", "messages": messages, "n": 2},
    )
    assert more_than_one.status_code == 422, more_than_one.text[:300]
    refused = client.post(
        url,
        headers=headers,
        json={"model": "Qwen/Qwen3-8B", "messages": messages, "frobnicate": True},
    )
    assert refused.status_code == 400, refused.text[:300]
    assert "frobnicate" in refused.text
    client.delete(f"/api/v2/serverless/endpoints/{endpoint_id}", headers=headers)
