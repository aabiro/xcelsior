"""An OpenAI chat or embedding stops at the endpoint spend limit.

The native run route already refuses once accrued cost reaches the limit.
The OpenAI chat and embeddings routes have to apply that same check.
"""

from __future__ import annotations

import os
import uuid

from fastapi.testclient import TestClient

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from api import app  # noqa: E402
from serverless.repo import ServerlessRepo  # noqa: E402

client = TestClient(app)


def _funded() -> dict:
    email = f"cap-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "SpendLimit123!", "name": "Cap"},
    )
    assert reg.status_code == 200, reg.text[:300]
    login = client.post("/api/auth/login", json={"email": email, "password": "SpendLimit123!"})
    assert login.status_code == 200, login.text[:200]
    body = login.json()
    user = reg.json().get("user") or body.get("user") or {}
    headers = {"Authorization": f"Bearer {body['access_token']}"}
    deposit = client.post(
        f"/api/billing/wallet/{user['customer_id']}/deposit",
        json={"amount_cad": 20.0, "description": "spend limit"},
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
            "name": f"cap-{uuid.uuid4().hex[:6]}",
            "mode": "preset",
            "model_name": model,
            "min_workers": 0,
            "max_workers": 1,
        },
    )
    assert created.status_code == 200, created.text[:300]
    endpoint_id = created.json()["endpoint"]["endpoint_id"]
    repo = ServerlessRepo()
    with repo._conn() as conn:
        conn.execute(
            "UPDATE serverless_endpoints SET spend_limit_micros = %s, "
            "total_cost_micros = %s WHERE endpoint_id = %s",
            (1_000_000, 2_000_000, endpoint_id),
        )
    return endpoint_id


def test_an_openai_chat_and_embedding_stop_at_the_spend_limit(fake_vllm_port):
    headers = _funded()
    chat_id = _endpoint(headers, model="Qwen/Qwen3-8B")
    embed_id = _endpoint(headers, model="BAAI/bge-m3")
    chat = client.post(
        f"/v1/serverless/{chat_id}/openai/v1/chat/completions",
        headers=headers,
        json={"model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": "hi"}]},
    )
    embed = client.post(
        f"/v1/serverless/{embed_id}/openai/v1/embeddings",
        headers=headers,
        json={"model": "BAAI/bge-m3", "input": "hi"},
    )
    assert chat.status_code == 402, chat.text[:300]
    assert embed.status_code == 402, embed.text[:300]
    assert "budget_exhausted" in chat.text
    assert "budget_exhausted" in embed.text
    client.delete(f"/api/v2/serverless/endpoints/{chat_id}", headers=headers)
    client.delete(f"/api/v2/serverless/endpoints/{embed_id}", headers=headers)
