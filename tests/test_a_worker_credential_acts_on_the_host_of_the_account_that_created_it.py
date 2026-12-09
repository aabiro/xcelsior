"""A worker credential acts on the hosts of the account that created it.

A host's owner is ``hosts.owner_user_id``, an account. A worker credential (an
OAuth client-credentials principal) has the ``user_id`` ``client:<id>``, which
never names an account, so comparing the owner with the principal's own id
refused every worker credential on its own host. The agent gate compares the
owner with the account acting through the principal
(``routes.hosts.account_user_id``): for a worker credential, its creator.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
from fastapi import HTTPException, Request

from control_plane.identity import allow_shared_bearer_for_host

OWNER = "acct-owner"
STRANGER = "acct-stranger"
WORKER = {
    "auth_type": "client_credentials",
    "grant_type": "client_credentials",
    "client_id": "worker-1",
    "user_id": "client:worker-1",
    "role": "machine",
    "is_admin": False,
}
HOST = {"host_id": "host-1", "admitted": True, "owner_user_id": OWNER}


def _request() -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/agent/commands/host-1",
            "headers": [],
            "query_string": b"",
            "client": ("127.0.0.1", 12345),
        }
    )


def _env(env: str) -> dict[str, str]:
    keep = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("XCELSIOR_AGENT_") and k not in ("XCELSIOR_ENV",)
    }
    return {**keep, "XCELSIOR_ENV": env}


def _gate(env: str, creator: str | None):
    from routes.agent import _require_agent_auth

    with (
        patch.dict(os.environ, _env(env), clear=True),
        patch("routes.agent._get_current_user", return_value=dict(WORKER)),
        patch("routes.agent.list_hosts", return_value=[dict(HOST)]),
        patch(
            "routes.hosts._oauth_client_creator",
            return_value={"user_id": creator} if creator else None,
        ),
    ):
        return _require_agent_auth(_request(), host_id="host-1")


def test_the_owner_is_matched_by_the_account_behind_the_principal(monkeypatch):
    monkeypatch.delenv("XCELSIOR_AGENT_SHARED_BEARER_MIGRATION", raising=False)
    assert allow_shared_bearer_for_host(
        WORKER, host_id="host-1", host_owner=OWNER, principal_account=OWNER
    ) == (True, "owner")
    assert allow_shared_bearer_for_host(
        WORKER, host_id="host-1", host_owner=OWNER, principal_account=STRANGER
    ) == (False, "not_owner")


@pytest.mark.parametrize("env", ["production", "staging"])
def test_a_worker_credential_its_owner_created_acts_on_the_host(env):
    principal = _gate(env, OWNER)
    assert principal["user_id"] == "client:worker-1"


@pytest.mark.parametrize("env", ["production", "staging"])
def test_a_worker_credential_another_account_created_is_refused(env):
    with pytest.raises(HTTPException) as refused:
        _gate(env, STRANGER)
    assert refused.value.status_code == 403


@pytest.mark.parametrize("env", ["production", "staging"])
def test_a_worker_credential_with_no_account_behind_it_is_refused(env):
    with pytest.raises(HTTPException) as refused:
        _gate(env, None)
    assert refused.value.status_code == 403
