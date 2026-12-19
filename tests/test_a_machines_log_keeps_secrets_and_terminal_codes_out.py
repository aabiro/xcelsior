"""A line from a machine is cleaned before it is stored and shown.

The worker and the installer post their own lines to the host panel
(``host_events``). A command's output can carry a key, a bearer token, a signed
URL or the setup token itself, and terminal colour codes; none of it may reach
the panel, a ticket or the database.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

import host_events  # noqa: E402

SECRET = "sk_live_" + "Q" * 40


@pytest.mark.parametrize(
    "raw, leaked",
    [
        ("Authorization: Bearer abcdef0123456789", "abcdef0123456789"),
        ("curl -H 'token=supersecretvalue'", "supersecretvalue"),
        ("api_key: hunter2hunter2", "hunter2hunter2"),
        ("password hunter2", "hunter2"),
        (
            "GET https://b2.example/file?X-Amz-Signature=deadbeefcafe&x=1",
            "deadbeefcafe",
        ),
        ("XCELSIOR_SETUP_TOKEN=xcs_abcdefghijklmnop bash", "xcs_abcdefghijklmnop"),
        (f"key {SECRET} in a line", SECRET),
    ],
)
def test_a_secret_in_a_line_is_redacted(raw, leaked):
    cleaned = host_events.clean_text(raw)
    assert leaked not in cleaned
    assert "[redacted]" in cleaned


def test_terminal_codes_are_stripped_and_long_lines_are_cut():
    assert host_events.clean_text("\x1b[31m[✗]\x1b[0m failed\x07") == "[✗] failed"
    long = host_events.clean_text("word " * 1000, 100)
    assert len(long) <= 100 and long.endswith("…")


def test_data_is_bounded_and_cleaned():
    data = host_events._clean_data({"token": "x", "nested": {"line": f"Bearer {SECRET}"}})
    assert SECRET not in str(data)
    assert host_events._clean_data({"blob": ["word " * 80] * 40}) == {"truncated": True}


def test_what_a_log_names_on_purpose_is_kept():
    line = (
        "GPU-f22a551d-2bee-2f17-22af-454481edcdc7 runs worker "
        "3f1c2a9d0e8b7c6a5f4e3d2c1b0a99887766554433221100ffeeddccbbaa0099"
    )
    assert host_events.clean_text(line) == line


# ── Stored lines (database) ──────────────────────────────────────────


@pytest.fixture
def host_id():
    h = f"hev-{uuid.uuid4().hex[:10]}"
    yield h
    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        conn.execute("DELETE FROM host_events WHERE host_id = %s", (h,))


@pytest.mark.needs_db
def test_lines_come_back_in_order_after_the_last_one_seen(host_id):
    first = host_events.record(host_id, "check.started", "Checking", source="agent")
    second = host_events.record(
        host_id,
        "check.step",
        f"network failed, Bearer {SECRET}",
        source="agent",
        level="error",
        issue_code="network_quality",
    )
    assert first and second and second > first
    lines = host_events.list_events(host_id)
    assert [e["event_id"] for e in lines] == [first, second]
    assert SECRET not in lines[1]["message"]
    assert lines[1]["issue_code"] == "network_quality"
    assert [e["event_id"] for e in host_events.list_events(host_id, after_id=first)] == [second]
    assert host_events.last_event(host_id, ["check.started"])["event_id"] == first


@pytest.mark.needs_db
def test_an_unknown_issue_code_is_dropped_and_a_bad_source_is_refused(host_id):
    event_id = host_events.record(host_id, "note", "x", issue_code="made_up")
    assert host_events.list_events(host_id)[0]["issue_code"] is None
    assert event_id
    assert host_events.record(host_id, "note", "x", source="someone") is None


@pytest.mark.needs_db
def test_a_machine_clock_cannot_date_a_line_into_the_future(host_id):
    future = (datetime.now(timezone.utc) + timedelta(days=3)).timestamp()
    host_events.record(host_id, "note", "from the future", at=future)
    stored = host_events.list_events(host_id)[0]["at"]
    assert stored <= (datetime.now(timezone.utc) + timedelta(minutes=1)).timestamp()


@pytest.mark.needs_db
def test_an_install_token_opens_only_its_own_session_until_it_expires():
    from control_plane.db import control_plane_transaction

    user_id = f"user-{uuid.uuid4().hex[:8]}"
    session = host_events.create_session(user_id)
    try:
        assert session["token"].startswith("xcs_")
        found = host_events.session_for_token(session["token"])
        assert found and found["session_id"] == session["session_id"]
        assert host_events.session_for_token("xcs_not-a-real-token") is None
        assert host_events.session_for_token("") is None
        later = datetime.now(timezone.utc) + host_events.SESSION_TTL + timedelta(minutes=1)
        assert host_events.session_for_token(session["token"], now=later) is None
        # Only the token's hash is kept.
        with control_plane_transaction() as conn:
            row = conn.execute(
                "SELECT token_sha256 FROM host_setup_sessions WHERE session_id = %s",
                (session["session_id"],),
            ).fetchone()
        stored = row[0] if not isinstance(row, dict) else row["token_sha256"]
        assert session["token"] not in stored and len(stored) == 64
        assert host_events.get_session(session["session_id"], "someone-else") is None
    finally:
        with control_plane_transaction() as conn:
            conn.execute(
                "DELETE FROM host_setup_sessions WHERE session_id = %s", (session["session_id"],)
            )


@pytest.mark.needs_db
def test_a_session_binds_only_to_a_machine_its_own_account_owns():
    from control_plane.db import control_plane_transaction
    from tests._db_helpers import HOST_OWNER, insert_host_row

    mine = f"hev-mine-{uuid.uuid4().hex[:8]}"
    theirs = f"hev-theirs-{uuid.uuid4().hex[:8]}"
    session = host_events.create_session(HOST_OWNER)
    stranger = host_events.create_session(f"user-{uuid.uuid4().hex[:8]}")
    try:
        with control_plane_transaction() as conn:
            insert_host_row(conn, mine)
            insert_host_row(conn, theirs)
        found = host_events.session_for_token(session["token"])
        other = host_events.session_for_token(stranger["token"])
        with control_plane_transaction() as conn:
            assert (
                host_events.note_session_step(other, state="running", host_id=theirs, conn=conn)
                is None
            )
            assert (
                host_events.note_session_step(found, state="running", host_id=mine, conn=conn)
                == mine
            )
        assert host_events.get_session(session["session_id"], HOST_OWNER)["host_id"] == mine
    finally:
        with control_plane_transaction() as conn:
            conn.execute(
                "DELETE FROM host_setup_sessions WHERE session_id = ANY(%s)",
                ([session["session_id"], stranger["session_id"]],),
            )
            conn.execute("DELETE FROM hosts WHERE host_id = ANY(%s)", ([mine, theirs],))
