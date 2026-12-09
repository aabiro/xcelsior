"""The "your GPU is free" email can be turned off in Settings, and the choice sticks.

`hosts/gpu_free_emails.py` emails a person when a GPU they asked to hear about
is free, unless `preferences.gpu_free_emails` is false. The settings endpoint
must accept that key: one it does not know is dropped without a word, and the
toggle would flip back on the next page load. It reads back as on until the
person turns it off, and only a true or false is stored.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest

import gpu_free_emails
from db import UserStore
from tests._trusted_browsers import account, client, session_headers

pytestmark = pytest.mark.needs_db

__all__ = ["account"]  # a fixture, used by name

ROUTE = "/api/users/me/preferences"


def _read(headers: dict) -> dict:
    r = client.get(ROUTE, headers=headers)
    client.cookies.clear()
    assert r.status_code == 200, r.text
    return r.json()


def _save(headers: dict, body: dict):
    r = client.put(ROUTE, json=body, headers=headers)
    client.cookies.clear()
    return r


def test_the_gpu_free_email_reads_as_on_until_it_is_turned_off(account):
    assert _read(session_headers(account))["gpu_free_emails"] is True


@pytest.mark.parametrize(
    "body",
    [{"gpu_free_emails": False}, {"preferences": {"gpu_free_emails": False}}],
    ids=["top_level", "in_preferences"],
)
def test_turning_the_gpu_free_email_off_saves_and_reads_back(account, body):
    headers = session_headers(account)

    assert _save(headers, body).status_code == 200

    assert _read(headers)["gpu_free_emails"] is False
    assert not gpu_free_emails.wanted(
        UserStore.get_user(account["email"])
    ), "the saved choice is not the one the email reads"
    assert _save(headers, {"gpu_free_emails": True}).status_code == 200
    assert _read(headers)["gpu_free_emails"] is True


def test_the_gpu_free_email_setting_takes_only_true_or_false(account):
    headers = session_headers(account)

    assert _save(headers, {"gpu_free_emails": "no"}).status_code == 400
    assert _read(headers)["gpu_free_emails"] is True
