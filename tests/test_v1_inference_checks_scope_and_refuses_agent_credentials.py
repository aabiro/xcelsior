"""v1 inference checks scope and refuses an agent credential.

Both the synchronous route and the asynchronous route require inference:write,
and an agent credential is refused even when it holds that scope.
"""

from __future__ import annotations

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from api import app
from db import UserStore, auth_connection
from oauth_service import issue_agent_api_key

client = TestClient(app)
BODY = {"model": "Qwen/Qwen3-8B", "inputs": "hello"}


@pytest.fixture
def keys():
    email = f"inf-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "InferenceScope123!", "name": "Inf"},
    )
    assert reg.status_code == 200, reg.text[:300]
    owner = dict(UserStore.get_user(email) or {})
    client_id = f"inf-{uuid.uuid4().hex[:8]}"
    with auth_connection() as conn:
        conn.execute(
            "INSERT INTO oauth_clients (client_id, client_name, client_type, scopes, "
            "created_at, updated_at) VALUES (%s, %s, 'public', %s, 0, 0)",
            (client_id, "inference scope", Jsonb(["inference:write", "billing:read"])),
        )
    billing = issue_agent_api_key(
        user=owner, client_id=client_id, scopes=["billing:read"], name="billing"
    )
    writer = issue_agent_api_key(
        user=owner, client_id=client_id, scopes=["inference:write"], name="write"
    )
    yield {
        "billing": {"Authorization": f"Bearer {billing['access_token']}"},
        "writer": {"Authorization": f"Bearer {writer['access_token']}"},
    }
    with auth_connection() as conn:
        conn.execute("DELETE FROM agent_api_keys WHERE client_id = %s", (client_id,))
        conn.execute("DELETE FROM oauth_clients WHERE client_id = %s", (client_id,))
        conn.execute("DELETE FROM users WHERE email = %s", (email,))


def test_a_token_without_inference_write_cannot_call_v1_inference(keys):
    sync = client.post("/v1/inference", headers=keys["billing"], json=BODY)
    async_resp = client.post("/v1/inference/async", headers=keys["billing"], json=BODY)
    assert sync.status_code == 403, sync.text[:240]
    assert async_resp.status_code == 403, async_resp.text[:240]
    assert "inference:write" in sync.text
    assert "inference:write" in async_resp.text


def test_an_agent_credential_cannot_call_v1_inference(keys):
    sync = client.post("/v1/inference", headers=keys["writer"], json=BODY)
    async_resp = client.post("/v1/inference/async", headers=keys["writer"], json=BODY)
    assert sync.status_code == 403, sync.text[:240]
    assert async_resp.status_code == 403, async_resp.text[:240]
    assert "Agent credentials" in sync.text
    assert "Agent credentials" in async_resp.text
