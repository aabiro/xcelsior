"""A handle that would let an account write to people as Xcelsior is reserved.

Handles sign direct messages, reviews and replies, so an exact match against
the reserved words is not enough: ``xcelsior-support`` messaging someone about
their payout reads as staff. The platform's name anywhere in a handle (with
look-alike digits read as letters), a reserved word spelled with separators,
and a handle made only of staff words are all refused with ``reserved``, at
sign-up, in the live check and in what the check suggests. A handle that
carries a word of its own beside a staff word stays a person's.
"""

from __future__ import annotations

import pytest

import usernames

POSING = (
    "xcelsior-support",
    "xcelsior_admin",
    "support-xcelsior",
    "team-xcelsior-billing",
    "the-xcelsior-team",
    "xce1sior",
    "xcels1or-help",
    "xcelsi0r",
    "x-celsior",
    "no_reply",
    "no-reply",
    "help_desk",
    "sys-admin",
    "support-team",
    "admin-team",
    "official-support",
    "billing_support",
    "trust-safety",
)

PEOPLE = (
    "kestrel",
    "kestrel-ops",
    "admin-kestrel",
    "support-42",
    "lab-team-7",
    "gpu-ninja",
    "celsius",
    "xcel-labs",
)


@pytest.mark.parametrize("handle", POSING)
def test_a_handle_that_poses_as_the_platform_is_reserved(handle):
    assert usernames.problem(usernames.canonical(handle)) == "reserved"


@pytest.mark.parametrize("handle", PEOPLE)
def test_a_handle_with_a_word_of_its_own_is_a_persons(handle):
    assert usernames.problem(usernames.canonical(handle)) is None


def test_no_suggestion_is_built_on_a_handle_that_poses_as_the_platform():
    class NoDatabase:
        def execute(self, *_args, **_kwargs):
            raise AssertionError("a refused stem must not reach the database")

    for source in ("support-team", "xcelsior-fan", "no_reply"):
        assert usernames.suggestions(NoDatabase(), source) == []
    assert usernames.suggestion_base("xcelsior-support", "Kestrel") == "kestrel"


@pytest.mark.needs_db
def test_sign_up_and_the_live_check_refuse_it_as_reserved():
    from fastapi.testclient import TestClient

    from api import app
    from routes._deps import _AUTH_RATE_BUCKETS, _RATE_BUCKETS

    # The per-address limits are in memory and shared by every test file; run
    # late in a long session, this call was refused 429 before the route.
    _RATE_BUCKETS.clear()
    _AUTH_RATE_BUCKETS.clear()
    client = TestClient(app)
    check = client.get("/api/auth/username/check", params={"u": "xcelsior-support"})
    assert check.status_code == 200, check.text
    assert check.json()["available"] is False
    assert check.json()["reason"] == "reserved"

    r = client.post(
        "/api/auth/register",
        json={
            "email": "poses-as-staff@example.com",
            "password": "StrongPass123!",
            "name": "Not Staff",
            "username": "Xcelsior_Support",
        },
    )
    client.cookies.clear()
    assert r.status_code == 422, r.text
    assert r.json()["error"]["reason"] == "reserved"
