"""A streamed chat is one event per block, and one done marker.

Each server-sent event is ``data: <json>`` followed by a blank line, and the
stream ends with exactly one ``data: [DONE]`` block.
"""

from __future__ import annotations

import json
import os
import uuid

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from api import app  # noqa: E402

client = TestClient(app)


def _events(body: str) -> list[str]:
    """Split an SSE body on the blank line that ends each event."""
    return [block for block in body.split("\n\n") if block != ""]


@pytest.fixture
def endpoint(fake_vllm_port):
    email = f"sse-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "SSE"},
    )
    assert reg.status_code == 200, reg.text[:300]
    login = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text[:200]
    body = login.json()
    user = reg.json().get("user") or body.get("user") or {}
    headers = {"Authorization": f"Bearer {body['access_token']}"}
    deposit = client.post(
        f"/api/billing/wallet/{user['customer_id']}/deposit",
        json={"amount_cad": 20.0, "description": "sse framing"},
        headers=headers,
    )
    assert deposit.status_code == 200, deposit.text[:200]
    created = client.post(
        "/api/v2/serverless/endpoints",
        headers=headers,
        json={
            "gpu_type": "RTX 4090",
            "name": f"sse-{uuid.uuid4().hex[:6]}",
            "mode": "preset",
            "model_name": "Qwen/Qwen3-8B",
            "min_workers": 0,
            "max_workers": 1,
        },
    )
    assert created.status_code == 200, created.text[:300]
    endpoint_id = created.json()["endpoint"]["endpoint_id"]
    yield headers, endpoint_id
    client.delete(f"/api/v2/serverless/endpoints/{endpoint_id}", headers=headers)


def test_a_stream_is_one_event_per_block_and_exactly_one_done(endpoint):
    headers, endpoint_id = endpoint
    with client.stream(
        "POST",
        f"/v1/serverless/{endpoint_id}/openai/v1/chat/completions",
        headers={**headers, "idempotency-key": "sse-frame"},
        json={
            "model": "Qwen/Qwen3-8B",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    ) as resp:
        assert resp.status_code == 200, resp.read()
        raw = "".join(resp.iter_text())

    assert raw.endswith("\n\n")
    assert raw.count("data: [DONE]") == 1
    blocks = _events(raw)
    assert blocks[-1] == "data: [DONE]"
    assert len(blocks) >= 2
    for block in blocks[:-1]:
        assert "\n" not in block, block
        assert block.startswith("data: ")
        parsed = json.loads(block[len("data: ") :])
        assert isinstance(parsed, dict)
        assert "choices" in parsed
