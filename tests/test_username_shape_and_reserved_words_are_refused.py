"""A username has one spelling, and words that would pose as the platform are refused.

The rules live in `core/usernames.py`. These tests hold them at the doors a
handle comes through: sign-up, the live availability check, and the claim.
Each refusal carries a reason key (`length`, `characters`, `reserved`) that
the clients translate, and every suggestion offered instead is one nobody
holds.
"""

from __future__ import annotations

import os
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

import pytest
from fastapi.testclient import TestClient

import usernames
from api import app

pytestmark = pytest.mark.needs_db

client = TestClient(app)
PASSWORD = "StrongPass123!"
_created: list[str] = []


def _handle() -> str:
    return f"shape{uuid.uuid4().hex[:10]}"


def _register(username: str | None = None):
    body = {
        "email": f"uname-shape-{uuid.uuid4().hex[:10]}@xcelsior.ca",
        "password": PASSWORD,
        "name": "Shape Test",
    }
    if username is not None:
        body["username"] = username
    response = client.post("/api/auth/register", json=body)
    client.cookies.clear()
    if response.status_code == 200:
        _created.append(response.json()["user"]["user_id"])
    return response


@pytest.fixture(autouse=True)
def _a_fresh_request_allowance():
    """The API's per-address limit is in memory and shared by every test file.

    Run after enough other files inside one minute, these calls were answered
    429 by the middleware before reaching the route.
    """
    from routes._deps import _AUTH_RATE_BUCKETS, _RATE_BUCKETS

    _RATE_BUCKETS.clear()
    _AUTH_RATE_BUCKETS.clear()


@pytest.fixture(scope="module", autouse=True)
def _forget_accounts():
    yield
    from db import auth_connection

    with auth_connection() as conn:
        conn.execute("DELETE FROM username_history WHERE user_id = ANY(%s)", (_created,))
        conn.execute("UPDATE users SET username = NULL WHERE user_id = ANY(%s)", (_created,))
        conn.execute("DELETE FROM state WHERE namespace LIKE 'test.username_check.%%'")


# ── The rule itself ──────────────────────────────────────────────────


def test_what_a_person_types_is_folded_to_one_spelling():
    assert usernames.canonical("  @Kestrel ") == "kestrel"
    assert usernames.canonical("ＫＥＳＴＲＥＬ") == "kestrel"  # full-width forms


@pytest.mark.parametrize(
    "handle, reason",
    [
        ("ab", "length"),
        ("a" * 31, "length"),
        ("kes.trel", "characters"),
        ("kes--trel", "characters"),
        ("-kestrel", "characters"),
        ("kestrel_", "characters"),
        ("kes trel", "characters"),
        ("kеstrel", "characters"),  # Cyrillic e: a look-alike is refused, not folded
        ("admin", "reserved"),
        ("xcelsior", "reserved"),
        ("login", "reserved"),
        ("support", "reserved"),
    ],
)
def test_a_handle_outside_the_one_spelling_is_refused_with_its_reason(handle, reason):
    assert usernames.problem(usernames.canonical(handle)) == reason


def test_a_handle_inside_the_rule_is_accepted():
    for handle in ("kestrel", "k3s", "kes-trel", "kes_trel_9", "a" * 30):
        assert usernames.problem(handle) is None, handle


def test_suggestions_are_valid_handles_and_never_built_on_a_reserved_word():
    class _NobodyHoldsAnything:
        def execute(self, *_args, **_kwargs):
            return None

        def fetchall(self):
            return []

    offered = usernames.suggestions(_NobodyHoldsAnything(), "Jo.Smith" * 6)
    assert 1 <= len(offered) <= usernames.MAX_SUGGESTIONS
    assert all(usernames.problem(s) is None for s in offered), offered
    assert usernames.suggestions(_NobodyHoldsAnything(), "admin") == []


# ── Sign-up ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw, reason",
    [("ab", "length"), ("Bad.Name", "characters"), ("admin", "reserved")],
)
def test_sign_up_refuses_a_malformed_or_reserved_handle_with_422_and_its_reason(raw, reason):
    response = _register(raw)
    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["reason"] == reason
    assert error["code"] == f"username_{reason}"


def test_sign_up_stores_the_canonical_form_of_the_handle():
    handle = _handle()
    response = _register(f"  @{handle.upper()} ")
    assert response.status_code == 200, response.text
    assert response.json()["user"]["username"] == handle
    from db import UserStore

    assert UserStore.get_user_by_username(handle)["user_id"] == response.json()["user"]["user_id"]


def test_sign_up_without_a_handle_still_works_for_older_clients():
    response = _register()
    assert response.status_code == 200, response.text
    assert response.json()["user"]["username"] is None


# ── The live check ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw, reason",
    [("ab", "length"), ("Bad.Name!", "characters"), ("admin", "reserved")],
)
def test_the_check_names_the_reason_a_handle_cannot_be_used(raw, reason):
    response = client.get("/api/auth/username/check", params={"u": raw})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["available"] is False
    assert body["reason"] == reason
    assert body["canonical"] == usernames.canonical(raw)
    assert len(body["suggestions"]) <= usernames.MAX_SUGGESTIONS


def test_a_malformed_handle_is_offered_free_valid_alternatives():
    body = client.get("/api/auth/username/check", params={"u": "Jo.Smith"}).json()
    assert body["suggestions"], body
    for suggestion in body["suggestions"]:
        again = client.get("/api/auth/username/check", params={"u": suggestion}).json()
        assert again["available"] is True, (suggestion, again)


def test_a_free_well_formed_handle_is_available_with_no_reason():
    handle = _handle()
    body = client.get("/api/auth/username/check", params={"u": handle}).json()
    assert body == {"available": True, "canonical": handle, "reason": None, "suggestions": []}


def test_the_check_is_rate_limited_per_address(monkeypatch):
    import routes.auth as auth

    monkeypatch.setattr(auth, "_USERNAME_CHECK_LIMIT", 2)
    monkeypatch.setattr(
        auth, "_USERNAME_CHECK_NAMESPACE", f"test.username_check.{uuid.uuid4().hex}"
    )
    codes = [
        client.get("/api/auth/username/check", params={"u": _handle()}).status_code
        for _ in range(3)
    ]
    assert codes == [200, 200, 429]
