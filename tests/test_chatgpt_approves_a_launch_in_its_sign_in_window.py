"""ChatGPT gets a launch approved through its own sign-in window.

ChatGPT can't show an approval link and wait for it. People approved on the
plan page in another tab, came back, and found the chat still asking; they
approved again and went in circles. What ChatGPT does do well is sign in: it
opens the Xcelsior window, and once that window hands back, the chat carries
on by itself.

So a launch waiting for approval is asked about there. The MCP server records
the plan (approval-challenge) and answers the tool call with
`insufficient_scope`; ChatGPT reopens its sign-in; the window shows the launch
with "Approve and start" and "Don't start"; either way it hands back to
ChatGPT with a working connection, and the retried tool call starts the
instance or says it was declined.
"""

from __future__ import annotations

import re

import pytest

from oauth_service import MCP_RESOURCE_AUDIENCE
from tests.test_mcp_connector_flow import (  # noqa: F401 - _clean_state is an autouse fixture
    _clean_state,
    _consent_key,
    _pkce,
    _register_user,
    client,
)

SCOPES = "instances:read instances:write instances:operate offline_access"

#: The launch's spending limit. A limit must cover five minutes at the quoted
#: rate, and the rate is the imported catalog's: CA$0.05 covered five minutes of
#: an RTX 4090 at the live price and not at the synthetic catalog's, so the test
#: failed wherever that catalog is imported (hosted CI, and local runs without
#: the live export). CA$1.00 covers five minutes at either, many times over.
SPEND_LIMIT_MICROS = 1_000_000


@pytest.fixture
def chatgpt(monkeypatch):
    import oauth_registration
    from tests.test_mcp_connector_auth import CHATGPT_DOCUMENT

    oauth_registration.reset_cimd_cache()
    monkeypatch.setattr(
        oauth_registration, "_fetch_cimd_document", lambda _: dict(CHATGPT_DOCUMENT)
    )
    return CHATGPT_DOCUMENT


@pytest.fixture
def plans():
    made: list[str] = []
    yield made
    from db import _get_pg_pool

    with _get_pg_pool().connection() as conn:
        for plan_id in made:
            conn.execute("DELETE FROM action_plans WHERE plan_id = %s", (plan_id,))
        conn.commit()


def _authorize(document: dict) -> tuple[str, str]:
    """Open ChatGPT's sign-in window; return the page and the PKCE verifier."""
    verifier, challenge = _pkce()
    page = client.get(
        "/oauth/authorize",
        params={
            "response_type": "code",
            "client_id": document["client_id"],
            "redirect_uri": document["redirect_uris"][0],
            "state": "chatgpt-state",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            # ChatGPT reconnects with the scopes it first linked with, not the
            # ones a challenge names, so nothing here may depend on a new scope.
            "scope": SCOPES,
            "resource": MCP_RESOURCE_AUDIENCE,
        },
        headers={"Accept": "text/html"},
        follow_redirects=False,
    )
    assert page.status_code == 200, page.text
    return page.text, verifier


def _token(document: dict, location: str, verifier: str) -> str:
    assert location.startswith(document["redirect_uris"][0]), location
    code = re.search(r"[?&]code=([^&]+)", location).group(1)
    token = client.post(
        "/oauth/token",
        data={
            "grant_type": "authorization_code",
            "client_id": document["client_id"],
            "code": code,
            "redirect_uri": document["redirect_uris"][0],
            "code_verifier": verifier,
            "resource": MCP_RESOURCE_AUDIENCE,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert token.status_code == 200, token.text
    return token.json()["access_token"]


def _connect(document: dict) -> str:
    _register_user("chatgpt-launch@xcelsior.ca")
    page, verifier = _authorize(document)
    decided = client.post(
        "/oauth/authorize",
        data={"consent_key": _consent_key(page), "decision": "approve"},
        follow_redirects=False,
    )
    assert decided.status_code == 302, decided.text
    return _token(document, decided.headers["location"], verifier)


def _prepare_launch(token: str, plans: list[str]) -> str:
    made = client.post(
        "/api/v1/launch-plans",
        json={
            "name": "ten-minute-gpu",
            "gpu_model": "RTX 4090",
            "num_gpus": 1,
            "interactive": True,
            "image": "nvidia/cuda:12.4.1-devel-ubuntu22.04",
            "max_spend_micros": SPEND_LIMIT_MICROS,
        },
        headers={"Authorization": f"Bearer {token}"},
    )
    assert made.status_code == 200, made.text
    plan_id = made.json()["plan_id"]
    plans.append(plan_id)
    return plan_id


def _plan(token: str, plan_id: str) -> dict:
    read = client.get(
        f"/api/v1/launch-plans/{plan_id}", headers={"Authorization": f"Bearer {token}"}
    )
    assert read.status_code == 200, read.text
    return read.json()["plan"]


def _ask(token: str, plan_id: str):
    return client.post(
        f"/api/v1/launch-plans/{plan_id}/approval-challenge",
        headers={"Authorization": f"Bearer {token}"},
    )


@pytest.mark.parametrize(
    ("decision", "status", "heading"),
    [("approve_plan", "approved", "Approved"), ("decline_plan", "revoked", "Not started")],
)
def test_the_sign_in_window_asks_and_hands_back_either_way(
    chatgpt, plans, decision, status, heading
):
    token = _connect(chatgpt)
    plan_id = _prepare_launch(token, plans)

    asked = _ask(token, plan_id)
    assert asked.status_code == 200, asked.text
    assert "RTX 4090" in asked.json()["summary"]
    assert "at most CA$1.00" in asked.json()["summary"]

    page, verifier = _authorize(chatgpt)
    assert "Approve a launch" in page
    assert "RTX 4090" in page
    assert 'value="approve_plan"' in page and 'value="decline_plan"' in page
    # Asking is not approving.
    assert _plan(token, plan_id)["status"] in ("quoted", "awaiting_approval")

    decided = client.post(
        "/oauth/authorize",
        data={
            "consent_key": _consent_key(page),
            "decision": decision,
            "ui": "1",
            "scope_selection": "1",
            **{f"scope:{scope}": "1" for scope in SCOPES.split()},
        },
        follow_redirects=False,
    )
    assert decided.status_code == 200, decided.text
    assert f"<h1>{heading}</h1>" in decided.text
    callback = re.search(r'location\.replace\("([^"]+)"\)', decided.text).group(1)
    renewed = _token(chatgpt, callback.encode().decode("unicode_escape"), verifier)

    # The connection still works, and the plan says what the person chose.
    assert _plan(renewed, plan_id)["status"] == status

    # Asked once: the next sign-in is an ordinary one.
    page, _ = _authorize(chatgpt)
    assert "Approve a launch" not in page


def test_a_plan_that_is_no_longer_waiting_is_not_asked_about(chatgpt, plans):
    token = _connect(chatgpt)
    plan_id = _prepare_launch(token, plans)
    assert _ask(token, plan_id).status_code == 200
    revoked = client.post(
        f"/api/v1/launch-plans/{plan_id}/revoke",
        json={"reason": "changed my mind"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert revoked.status_code == 200, revoked.text

    page, _ = _authorize(chatgpt)
    assert "Approve a launch" not in page
    refused = _ask(token, plan_id)
    assert refused.status_code == 409
    assert refused.json()["code"] == "plan_not_waiting"


def test_only_an_app_that_signed_in_can_ask(plans):
    # The person's own dashboard session has no app sign-in window to ask in.
    session = _register_user("chatgpt-launch-key@xcelsior.ca")
    plan_id = _prepare_launch(session, plans)
    refused = _ask(session, plan_id)
    assert refused.status_code == 409
    assert refused.json()["code"] == "no_sign_in_window"
