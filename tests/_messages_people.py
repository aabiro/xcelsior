"""People for the direct-message tests: accounts with handles and sessions.

Accounts are written straight to the database (registration has its own
tests and its own rules about handles), each with a unique id, and removed
with everything they own: deleting a user cascades to their conversations,
messages, read state, blocks, notifications and sessions.
"""

from __future__ import annotations

import os
import time
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from db import UserStore, auth_connection  # noqa: E402


def make_person(
    *,
    handle: bool = True,
    name: str = "",
    public: bool | None = None,
    show_presence: bool | None = None,
    notifications: bool = True,
) -> dict:
    tag = uuid.uuid4().hex[:12]
    user_id = f"user-dm-{tag}"
    email = f"dm-{tag}@example.com"
    username = f"dm-{tag}" if handle else None
    with auth_connection() as conn:
        conn.execute(
            "INSERT INTO users (email, user_id, name, created_at, username, notifications_enabled) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (email, user_id, name, time.time(), username, 1 if notifications else 0),
        )
        if public is not None or show_presence is not None:
            conn.execute(
                "INSERT INTO user_profiles (user_id, is_public, show_presence) VALUES (%s, %s, %s)",
                (user_id, bool(public), True if show_presence is None else show_presence),
            )
    token = f"sess-dm-{uuid.uuid4().hex}"
    UserStore.create_session({"token": token, "user_id": user_id, "expires_at": time.time() + 3600})
    return {
        "user_id": user_id,
        "email": email,
        "handle": username,
        "headers": {"Authorization": f"Bearer {token}"},
    }


def remove(*people: dict) -> None:
    ids = [p["user_id"] for p in people]
    with auth_connection() as conn:
        conn.execute("DELETE FROM users WHERE user_id = ANY(%s)", (ids,))


def admin_headers() -> dict:
    token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
    return {"Authorization": f"Bearer {token}"}


def open_with(client, sender: dict, recipient: dict) -> str:
    r = client.post(
        "/api/messages/conversations",
        json={"handle": recipient["handle"]},
        headers=sender["headers"],
    )
    assert r.status_code == 200, r.text
    return r.json()["conversation"]["conversation_id"]


def say(client, sender: dict, conversation_id: str, body: str = "hello") -> dict:
    r = client.post(
        f"/api/messages/conversations/{conversation_id}/messages",
        json={"body": body},
        headers=sender["headers"],
    )
    assert r.status_code == 200, r.text
    return r.json()["message"]


def error_code(response) -> str:
    return (response.json().get("error") or {}).get("code", "")
