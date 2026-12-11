"""Deleting an account, changing its email, exporting it or erasing it needs a person.

A connector token and an agent key are delegations. They used to pass the
interactive-session check, so an `instances:read` grant could start account
deletion. The same rule covers the other account acts: password, MFA, session
revoke, OAuth clients and agent keys.
"""

from __future__ import annotations

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_API_TOKEN", "test-token-not-for-production")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from api import app
from db import UserStore, auth_connection
from oauth_service import issue_agent_api_key, issue_user_tokens

client = TestClient(app)

_CLIENT_BODY = {
    "client_name": "person-present probe",
    "redirect_uris": ["https://example.com/cb"],
    "grant_types": ["client_credentials"],
    "scopes": ["instances:read"],
    "client_type": "public",
}


def _register(tag: str) -> dict:
    email = f"person-present-{tag}-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "PersonPresent123!", "name": "Person"},
    )
    assert reg.status_code == 200, reg.text[:400]
    user = dict(UserStore.get_user(email))
    client_id = f"pp-{uuid.uuid4().hex[:8]}"
    with auth_connection() as conn:
        conn.execute(
            "INSERT INTO oauth_clients (client_id, client_name, client_type, "
            "scopes, created_at, updated_at) VALUES (%s, %s, 'public', %s, 0, 0)",
            (client_id, "Person present probe", Jsonb(["instances:read", "offline_access"])),
        )
    connector = issue_user_tokens(
        user,
        None,
        client_id=client_id,
        scopes=["instances:read", "offline_access"],
        session_type="browser",
    )
    agent = issue_agent_api_key(
        user=user,
        client_id=client_id,
        scopes=["instances:read"],
        name="person present probe",
    )
    return {
        "email": email,
        "client_id": client_id,
        "browser": {"Authorization": f"Bearer {reg.json()['access_token']}"},
        "connector": {"Authorization": f"Bearer {connector['access_token']}"},
        "agent": {"Authorization": f"Bearer {agent['access_token']}"},
    }


def _cleanup(account: dict) -> None:
    with auth_connection() as conn:
        conn.execute(
            "DELETE FROM oauth_refresh_tokens WHERE client_id = %s", (account["client_id"],)
        )
        conn.execute("DELETE FROM agent_api_keys WHERE client_id = %s", (account["client_id"],))
        conn.execute("DELETE FROM sessions WHERE client_id = %s", (account["client_id"],))
        conn.execute("DELETE FROM oauth_clients WHERE client_id = %s", (account["client_id"],))
        conn.execute("DELETE FROM users WHERE email = %s", (account["email"],))


def _call(method: str, path: str, headers: dict, body: dict | None):
    headers = {**headers, "Idempotency-Key": f"person-{uuid.uuid4().hex}"}
    if method == "GET":
        return client.get(path, headers=headers)
    if method == "DELETE":
        return client.delete(path, headers=headers)
    if method == "PUT":
        return client.put(path, headers=headers, json=body)
    if method == "PATCH":
        return client.patch(path, headers=headers, json=body)
    return client.post(path, headers=headers, json=body)


# method, path, body, browser status that means the person was allowed through
_FOUR = (
    ("DELETE", "/api/auth/me", None, {202}),
    ("POST", "/api/auth/me/email-change", {"new_email": "changed-{tag}@xcelsior.ca"}, {200}),
    ("GET", "/api/auth/me/data-export", None, {200}),
    ("POST", "/api/v2/privacy/erase", None, {202}),
)


@pytest.mark.parametrize(("method", "path", "body", "ok"), _FOUR)
def test_a_connector_token_cannot_perform_an_account_act(method, path, body, ok, monkeypatch):
    monkeypatch.setattr("routes.auth._send_team_email", lambda *a, **k: None)
    account = _register("connector")
    try:
        payload = body
        if isinstance(body, dict) and "new_email" in body:
            payload = {"new_email": body["new_email"].format(tag=uuid.uuid4().hex[:8])}
        r = _call(method, path, account["connector"], payload)
        assert r.status_code == 403, r.text[:300]
    finally:
        _cleanup(account)


@pytest.mark.parametrize(("method", "path", "body", "ok"), _FOUR)
def test_an_agent_key_cannot_perform_an_account_act(method, path, body, ok, monkeypatch):
    monkeypatch.setattr("routes.auth._send_team_email", lambda *a, **k: None)
    account = _register("agent")
    try:
        payload = body
        if isinstance(body, dict) and "new_email" in body:
            payload = {"new_email": body["new_email"].format(tag=uuid.uuid4().hex[:8])}
        r = _call(method, path, account["agent"], payload)
        assert r.status_code == 403, r.text[:300]
    finally:
        _cleanup(account)


@pytest.mark.parametrize(("method", "path", "body", "ok"), _FOUR)
def test_a_browser_session_can_still_perform_an_account_act(method, path, body, ok, monkeypatch):
    monkeypatch.setattr("routes.auth._send_team_email", lambda *a, **k: None)
    account = _register("browser")
    try:
        payload = body
        if isinstance(body, dict) and "new_email" in body:
            payload = {"new_email": body["new_email"].format(tag=uuid.uuid4().hex[:8])}
        r = _call(method, path, account["browser"], payload)
        assert r.status_code in ok, r.text[:400]
    finally:
        _cleanup(account)


_OTHER_ACTS = (
    ("POST", "/api/oauth/clients", _CLIENT_BODY),
    ("GET", "/api/mcp/quick-connect", None),
    ("PUT", "/api/mcp/quick-connect/permissions", {"preset": "read"}),
    ("DELETE", "/api/agent-keys/does-not-exist", None),
    ("DELETE", "/api/oauth/clients/does-not-exist", None),
    ("PATCH", "/api/oauth/clients/does-not-exist", {"client_name": "renamed"}),
    ("POST", "/api/oauth/clients/does-not-exist/rotate-secret", None),
    (
        "POST",
        "/api/auth/change-password",
        {"current_password": "nope", "new_password": "Another123!"},
    ),
    ("DELETE", "/api/auth/sessions/deadbeef", None),
    ("POST", "/api/auth/mfa/totp/setup", None),
    ("DELETE", "/api/auth/mfa/totp", None),
    ("POST", "/api/auth/mfa/backup-codes/regenerate", None),
    ("POST", "/api/auth/mfa/passkey/register-options", {"device_name": "laptop"}),
    ("POST", "/api/auth/mfa/passkey/delete", {"method_id": 1}),
)


@pytest.mark.parametrize(("method", "path", "body"), _OTHER_ACTS)
def test_a_connector_cannot_perform_the_other_account_acts(method, path, body):
    account = _register("other-connector")
    try:
        r = _call(method, path, account["connector"], body)
        assert r.status_code == 403, (path, r.text[:300])
    finally:
        _cleanup(account)


@pytest.mark.parametrize(("method", "path", "body"), _OTHER_ACTS)
def test_an_agent_key_cannot_perform_the_other_account_acts(method, path, body):
    account = _register("other-agent")
    try:
        r = _call(method, path, account["agent"], body)
        assert r.status_code == 403, (path, r.text[:300])
    finally:
        _cleanup(account)


@pytest.mark.parametrize(("method", "path", "body"), _OTHER_ACTS)
def test_a_browser_session_is_allowed_through_the_other_account_acts(method, path, body):
    account = _register("other-browser")
    try:
        r = _call(method, path, account["browser"], body)
        assert r.status_code != 403, (path, r.status_code, r.text[:300])
    finally:
        _cleanup(account)
