"""A read-only agent key cannot ask the assistant to launch, or approve one."""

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
from db import auth_connection
from oauth_service import issue_agent_api_key

client = TestClient(app)


async def _quiet(*_args, **_kwargs):
    yield b"data: ok\n\n"


@pytest.fixture
def chat_on(monkeypatch):
    monkeypatch.setattr("routes.chat.FEATURE_AI_ASSISTANT", True)
    monkeypatch.setattr("routes.chat.stream_ai_response", _quiet)
    monkeypatch.setattr("routes.chat.execute_confirmed_action", _quiet)


def test_a_read_only_agent_key_cannot_ask_for_or_approve_a_launch(chat_on):
    email = f"chat-gate-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "ChatGate123!", "name": "Chat"},
    )
    assert reg.status_code == 200, reg.text[:300]
    from db import UserStore

    user = dict(UserStore.get_user(email) or {})
    client_id = f"chat-{uuid.uuid4().hex[:8]}"
    try:
        with auth_connection() as conn:
            conn.execute(
                "INSERT INTO oauth_clients (client_id, client_name, client_type, scopes, "
                "created_at, updated_at) VALUES (%s, %s, 'public', %s, 0, 0)",
                (client_id, "chat", Jsonb(["instances:read"])),
            )
        agent = issue_agent_api_key(
            user=user, client_id=client_id, scopes=["instances:read"], name="reader"
        )
        client.cookies.clear()
        browser = {"Authorization": f"Bearer {reg.json()['access_token']}"}
        reader = {"Authorization": f"Bearer {agent['access_token']}"}
        asked = client.post(
            "/api/ai/chat", json={"message": "please launch an instance"}, headers=reader
        )
        approved = client.post(
            "/api/ai/confirm",
            json={"confirmation_id": "missing", "approved": True},
            headers=reader,
        )
        person = client.post(
            "/api/ai/chat", json={"message": "please launch an instance"}, headers=browser
        )
        assert asked.status_code == 403, asked.text[:200]
        assert approved.status_code == 403, approved.text[:200]
        assert person.status_code == 200, person.text[:200]
    finally:
        with auth_connection() as conn:
            conn.execute("DELETE FROM agent_api_keys WHERE client_id = %s", (client_id,))
            conn.execute("DELETE FROM oauth_clients WHERE client_id = %s", (client_id,))
            conn.execute("DELETE FROM users WHERE email = %s", (email,))
