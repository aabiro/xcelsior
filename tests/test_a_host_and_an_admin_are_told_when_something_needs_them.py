"""Notices nobody has to look for.

* A host is told once (bell, push and, with email on, an email in the brand
  template) when a machine stops taking rentals, and again when it is ready,
  only if they were told it was not;
* a machine that goes quiet gets a line in its log at once and a notice after
  ten minutes; coming back writes its own line;
* each admin gets one in-app notice for an untriaged alert or an open error
  finding, however many passes run (the reconciliation finding that reached
  only the pager on 2026-12-19).
"""

from __future__ import annotations

import os
import time
import uuid
from datetime import datetime, timezone

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

from tests._db_helpers import insert_host_row  # noqa: E402

pytestmark = pytest.mark.needs_db

ROOT = "https://xcelsior.ca"


def _owner() -> dict:
    from db import UserStore

    email = f"notice-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    user_id = f"user-{uuid.uuid4().hex[:10]}"
    UserStore.create_user(
        {
            "user_id": user_id,
            "email": email,
            "name": "Notice Owner",
            "password_hash": "",
            "role": "provider",
            "created_at": time.time(),
        }
    )
    user = UserStore.get_user(email)
    assert user
    return user


def _notices(email: str) -> list[dict]:
    from db import NotificationStore

    return NotificationStore.list_for_user(email)


def _machine(owner_id: str, **columns) -> str:
    from control_plane.db import control_plane_transaction

    host_id = f"notice-{uuid.uuid4().hex[:10]}"
    with control_plane_transaction() as conn:
        insert_host_row(
            conn,
            host_id,
            owner_user_id=owner_id,
            payload={"hostname": "notice-rig", "gpu_model": "RTX 3060"},
            **columns,
        )
    return host_id


def _forget(host_id: str) -> None:
    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        conn.execute("DELETE FROM host_events WHERE host_id = %s", (host_id,))
        conn.execute("DELETE FROM hosts WHERE host_id = %s", (host_id,))


def test_an_owner_is_told_once_with_the_fix_and_then_that_it_is_ready():
    import host_notices

    owner = _owner()
    host_id = _machine(str(owner["user_id"]))
    sent: list[tuple[str, str]] = []

    def send(subject, text, html, to):
        sent.append((subject, to))
        assert "Open the host panel" in html and "Hi Notice," in text
        return True

    try:
        assert host_notices.notify_issue(
            host_id, "network_quality", send=send, root=ROOT, facts={"measured": "1.1 Mbps"}
        )
        assert not host_notices.notify_issue(host_id, "network_quality", send=send, root=ROOT)
        assert [s for s, _ in sent] == ["Your machine notice-rig needs attention"]
        bell = [n for n in _notices(owner["email"]) if n["type"] == "host_issue"]
        assert len(bell) == 1
        assert bell[0]["action_url"] == f"/dashboard/hosting?host={host_id}&issue=network_quality"

        assert host_notices.notify_ready(host_id, after="network_quality", send=send, root=ROOT)
        assert sent[-1][0] == "Your machine notice-rig is ready again"
        assert not host_notices.notify_ready(
            host_id, after="offline", send=send, root=ROOT
        ), "told it was ready after a problem nobody was told about"
    finally:
        _forget(host_id)


def test_an_owner_who_turned_host_emails_off_still_gets_the_bell():
    import host_notices
    from db import UserStore

    owner = _owner()
    UserStore.update_user(owner["email"], {"preferences": {"host_alert_emails": False}})
    host_id = _machine(str(owner["user_id"]))
    sent: list = []
    try:
        assert host_notices.notify_issue(
            host_id, "offline", send=lambda *a: sent.append(a) or True, root=ROOT
        )
        assert sent == []
        assert any(n["type"] == "host_issue" for n in _notices(owner["email"]))
    finally:
        _forget(host_id)


def test_both_emails_render_in_both_languages():
    import host_notices
    from host_issues import describe

    for lang in ("en", "fr"):
        mail = host_notices.render_attention(
            lang,
            machine="rig",
            issue=describe("network_quality", lang, measured="1.1 Mbps"),
            root=ROOT,
            link=f"{ROOT}/dashboard/hosting?host=h",
            name="Aaryn Biro",
        )
        assert "rig" in mail.subject and mail.html and mail.text
        ready = host_notices.render_ready(
            lang, machine="rig", root=ROOT, link=f"{ROOT}/dashboard/hosting?host=h"
        )
        assert "rig" in ready.subject


def test_a_machine_that_goes_quiet_is_logged_at_once_and_noticed_after_ten_minutes(monkeypatch):
    import host_events
    import host_notices
    import host_watch
    from control_plane.db import control_plane_transaction

    owner = _owner()
    host_id = _machine(str(owner["user_id"]))
    monkeypatch.setattr(host_notices, "_smtp", lambda: None)
    try:
        with control_plane_transaction() as conn:
            conn.execute(
                "UPDATE hosts SET last_observed_at = clock_timestamp() - interval '6 minutes'"
                " WHERE host_id = %s",
                (host_id,),
            )
        host_watch.run()
        kinds = [e["kind"] for e in host_events.list_events(host_id)]
        assert kinds == ["host.offline"], kinds
        assert not [n for n in _notices(owner["email"]) if n["type"] == "host_issue"]

        with control_plane_transaction() as conn:
            conn.execute(
                "UPDATE hosts SET last_observed_at = clock_timestamp() - interval '20 minutes'"
                " WHERE host_id = %s",
                (host_id,),
            )
        host_watch.run()
        host_watch.run()
        kinds = [e["kind"] for e in host_events.list_events(host_id)]
        assert kinds.count("host.offline") == 1 and kinds.count("notice.sent") == 1
        assert len([n for n in _notices(owner["email"]) if n["type"] == "host_issue"]) == 1

        with control_plane_transaction() as conn:
            conn.execute(
                "UPDATE hosts SET last_observed_at = clock_timestamp() WHERE host_id = %s",
                (host_id,),
            )
        host_watch.run()
        kinds = [e["kind"] for e in host_events.list_events(host_id)]
        assert kinds[-2:] == ["host.online", "notice.sent"], kinds
        assert any(n["type"] == "host_ready" for n in _notices(owner["email"]))
    finally:
        _forget(host_id)


def test_each_admin_is_told_once_about_an_open_error_finding():
    from control_plane.admin_notices import FINDING_ENTITY, run
    from control_plane.db import control_plane_transaction
    from db import NotificationStore, UserStore, auth_connection

    email = f"admin-{uuid.uuid4().hex[:8]}@xcelsior.ca"
    UserStore.create_user(
        {
            "user_id": f"user-{uuid.uuid4().hex[:10]}",
            "email": email,
            "name": "Notice Admin",
            "role": "admin",
            "is_admin": 1,
            "created_at": time.time(),
        }
    )
    with control_plane_transaction() as conn:
        row = conn.execute(
            """INSERT INTO reconciliation_findings
                   (resource_type, resource_id, finding_type, severity, summary)
               VALUES ('artifact', %s, 'missing_bytes', 'error', 'The bytes are gone')
               RETURNING finding_id::text""",
            (f"art-{uuid.uuid4().hex[:8]}",),
        ).fetchone()
    finding_id = row[0] if not isinstance(row, dict) else row["finding_id"]
    try:
        run(datetime.now(timezone.utc))
        run(datetime.now(timezone.utc))
        mine = [
            n
            for n in NotificationStore.list_for_user(email, limit=200)
            if n.get("entity_type") == FINDING_ENTITY and n.get("entity_id") == finding_id
        ]
        assert len(mine) == 1, "an admin was told twice, or not at all"
        assert "missing bytes" in mine[0]["title"]
        assert mine[0]["action_url"].endswith(f"finding={finding_id}")
    finally:
        with control_plane_transaction() as conn:
            conn.execute(
                "DELETE FROM reconciliation_findings WHERE finding_id = %s::uuid", (finding_id,)
            )
        with auth_connection() as conn:
            conn.execute(
                "DELETE FROM notifications WHERE entity_type = %s AND entity_id = %s",
                (FINDING_ENTITY, finding_id),
            )
            conn.execute("DELETE FROM users WHERE email = %s", (email,))
