"""Xcel AI reads and fixes a host's machine through the same rules as the panel.

* it reads the owner's machines with each issue in the panel's words, and
  another account learns nothing about them;
* "check again", "update the worker", "pause or resume" and "open a ticket"
  act, so each waits for the person's yes (``WRITE_TOOLS``), and each is
  refused for a machine that is not the caller's;
* a pause is the same pause the panel's switch makes, and the machine's log
  says who asked for it;
* a check on a machine that is offline is refused in words, not queued.
"""

from __future__ import annotations

import os
import time
import uuid

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

from tests._db_helpers import db_now, insert_host_row  # noqa: E402

pytestmark = pytest.mark.needs_db

HOST_TOOLS = (
    "get_host_health",
    "check_host_again",
    "update_host_agent",
    "set_host_accepting_jobs",
    "open_support_ticket",
)


def _person() -> dict:
    from db import UserStore

    email = f"xai-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    UserStore.create_user(
        {
            "user_id": f"user-{uuid.uuid4().hex[:10]}",
            "email": email,
            "name": "Assistant Host",
            "role": "provider",
            "created_at": time.time(),
        }
    )
    user = UserStore.get_user(email)
    assert user
    return user


def _machine(owner: dict, *, online: bool = True) -> str:
    from control_plane.db import control_plane_transaction

    host_id = f"xai-{uuid.uuid4().hex[:10]}"
    columns = {
        "payload": {"hostname": "assistant-rig", "gpu_model": "RTX 3060", "num_gpus": 1},
        "admission_state": "admitted",
        "admitted_at": db_now(),
    }
    if online:
        columns["last_observed_at"] = db_now()
    with control_plane_transaction() as conn:
        insert_host_row(conn, host_id, owner_user_id=str(owner["user_id"]), **columns)
    return host_id


def _forget(host_id: str) -> None:
    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        for table in ("host_events", "agent_commands", "hosts"):
            conn.execute(f"DELETE FROM {table} WHERE host_id = %s", (host_id,))


def _call(name: str, args: dict, user: dict) -> dict:
    from ai_assistant import _TOOL_HANDLERS

    return _TOOL_HANDLERS[name](args, user)


def test_every_host_tool_has_a_schema_and_a_handler_and_the_fixes_wait_for_a_yes():
    from ai_assistant import _TOOL_HANDLERS, _build_tools
    from ai_assistant_config import WRITE_TOOLS

    described = {t["name"]: t for t in _build_tools()}
    for name in HOST_TOOLS:
        assert name in described and name in _TOOL_HANDLERS, name
        assert (name in WRITE_TOOLS) is (name != "get_host_health"), name


def test_the_owner_reads_their_machine_and_a_stranger_reads_nothing():
    owner, stranger = _person(), _person()
    host_id = _machine(owner)
    try:
        mine = _call("get_host_health", {}, owner)
        assert [m["host_id"] for m in mine["machines"]] == [host_id]
        machine = mine["machines"][0]
        assert machine["online"] is True and machine["paused"] is False
        assert "check_again" in machine["can_do_now"] and mine["support_email"]

        assert _call("get_host_health", {}, stranger)["machines"] == []
        refused = _call("get_host_health", {"host_id": host_id}, stranger)
        assert refused == {"error": "That machine is not one of yours."}
        for name, args in (
            ("check_host_again", {"host_id": host_id}),
            ("update_host_agent", {"host_id": host_id}),
            ("set_host_accepting_jobs", {"host_id": host_id, "accepting": False}),
            (
                "open_support_ticket",
                {"host_id": host_id, "category": "hosting", "subject": "x", "body": "x"},
            ),
        ):
            assert _call(name, args, stranger) == {"error": "That machine is not one of yours."}
    finally:
        _forget(host_id)


def test_a_pause_from_the_assistant_is_the_panels_pause_and_the_log_says_who_asked():
    import host_events
    from host_health import host_views

    owner = _person()
    host_id = _machine(owner)
    try:
        paused = _call("set_host_accepting_jobs", {"host_id": host_id, "accepting": False}, owner)
        assert paused["ok"] is True and paused["accepting_jobs"] is False
        view = host_views([host_id], "en")[0]
        assert view["paused"] is True and view["readiness"]["ready"] is False

        resumed = _call("set_host_accepting_jobs", {"host_id": host_id, "accepting": True}, owner)
        assert resumed["accepting_jobs"] is True
        assert host_views([host_id], "en")[0]["paused"] is False
        lines = [e for e in host_events.list_events(host_id) if e["kind"].startswith("host.")]
        assert [e["kind"] for e in lines] == ["host.paused", "host.resumed"]
        assert all(e["source"] == "owner" and e["data"]["by"] == "assistant" for e in lines)
    finally:
        _forget(host_id)


def test_a_check_on_an_offline_machine_is_refused_in_words():
    from control_plane.db import control_plane_transaction

    owner = _person()
    host_id = _machine(owner, online=False)
    try:
        with control_plane_transaction() as conn:
            conn.execute(
                "UPDATE hosts SET last_observed_at = clock_timestamp() - interval '1 hour'"
                " WHERE host_id = %s",
                (host_id,),
            )
        refused = _call("check_host_again", {"host_id": host_id}, owner)
        assert "offline" in refused["error"]
        with control_plane_transaction() as conn:
            queued = conn.execute(
                "SELECT count(*) FROM agent_commands WHERE host_id = %s", (host_id,)
            ).fetchone()
        assert (queued[0] if not isinstance(queued, dict) else queued["count"]) == 0
    finally:
        _forget(host_id)


def test_a_ticket_from_the_assistant_carries_the_machine_and_reaches_staff(monkeypatch):
    import support_tickets as st

    told: list[str] = []
    monkeypatch.setattr(st, "notify_staff", lambda ticket, what: told.append(what))
    owner = _person()
    host_id = _machine(owner)
    try:
        opened = _call(
            "open_support_ticket",
            {
                "host_id": host_id,
                "issue_code": "offline",
                "category": "hosting",
                "subject": "My machine shows offline",
                "body": "The worker is running but the panel says offline.",
            },
            owner,
        )
        assert opened["ok"] is True and opened["link"].endswith(opened["ticket_id"])
        assert told == ["new"]
        from db import auth_connection

        with auth_connection() as conn:
            ticket = st.thread(conn, opened["ticket_id"], staff=True)
        assert ticket["ticket"]["host_id"] == host_id
        assert ticket["ticket"]["context"]["host"]["host_id"] == host_id
    finally:
        _forget(host_id)
