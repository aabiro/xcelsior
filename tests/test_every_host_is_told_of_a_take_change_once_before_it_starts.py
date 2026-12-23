"""Every host is told of a change to the take, once, while its 30 days' notice runs.

The terms promise a provider 30 days' notice before a new fee applies, and the
price book holds a take change back that long. ``take_notices.sweep`` is what
tells them: every account that owns a host, once per change, with what they
keep now, what they will keep and when it starts.

Real PostgreSQL and the real pricing config write path; emails go to a list.
"""

from __future__ import annotations

import os
import time
import uuid
from datetime import datetime, timezone

os.environ.setdefault("XCELSIOR_ENV", "test")

import pytest
from psycopg.rows import tuple_row

import price_book
import take_notices
from db import _get_pg_pool
from email_brand import human_date
from take_rate import Take
from take_terms import LEVELS, TakeTerms
from tests._db_helpers import (
    config_back_to,
    insert_host_row,
    new_test_config,
    newest_test_config,
    publish_test_book,
)

pytestmark = pytest.mark.needs_db

ROOT = "https://xcelsior.example"


def _sql(query: str, params=()) -> list[tuple]:
    with _get_pg_pool().connection() as conn, conn.cursor(row_factory=tuple_row) as cur:
        cur.execute(query, params)
        return cur.fetchall() if cur.description else []


def _flat(bp: int) -> dict:
    return {
        "take_rate_bp": bp,
        "take_ladder_on": False,
        "take_ladder_bp": dict.fromkeys(LEVELS, bp),
    }


class Outbox:
    """The emails sent, by address; ``down`` makes every send fail."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str, str]] = []
        self.down = False

    def __call__(self, subject: str, text: str, html: str, to: str) -> bool:
        if self.down:
            raise OSError("mail server is down")
        self.sent.append((to, subject, text))
        return True

    def to(self, email: str) -> list[tuple[str, str]]:
        return [(subject, text) for address, subject, text in self.sent if address == email]


@pytest.fixture
def outbox():
    return Outbox()


@pytest.fixture
def pricing():
    """The newest config in force, put back after the test."""
    before = newest_test_config()
    publish_test_book()
    with _get_pg_pool().connection() as conn:
        assert price_book.take_changes_waiting(conn) == []
    yield before
    _sql("DELETE FROM take_change_notices")
    config_back_to(before, reason="the take notice tests")


@pytest.fixture
def account():
    """Makes accounts; each owns a host unless told not to."""
    users: list[str] = []
    hosts: list[str] = []

    def make(*, host: bool = True, **columns) -> str:
        user_id = f"u-notice-{uuid.uuid4().hex[:10]}"
        row = {
            "user_id": user_id,
            "email": f"{user_id}@tests.invalid",
            "name": "Robin Tester",
            "created_at": time.time(),
            **columns,
        }
        _sql(
            f"INSERT INTO users ({', '.join(row)}) VALUES ({', '.join(['%s'] * len(row))})",
            tuple(row.values()),
        )
        users.append(user_id)
        if host:
            own(user_id)
        return row["email"]

    def own(user_id: str) -> None:
        host_id = f"notice-host-{uuid.uuid4().hex[:10]}"
        with _get_pg_pool().connection() as conn:
            insert_host_row(conn, host_id, owner_user_id=user_id, status="active")
        hosts.append(host_id)

    make.own = own
    yield make
    _sql("DELETE FROM hosts WHERE host_id = ANY(%s)", (hosts,))
    _sql("DELETE FROM provider_tier_history WHERE user_id = ANY(%s)", (users,))
    _sql("DELETE FROM users WHERE user_id = ANY(%s)", (users,))


def _sweep(outbox: Outbox) -> dict[str, int]:
    return take_notices.sweep(send=outbox, root=ROOT, limit=10_000)


def _an_hour_later() -> None:
    _sql("UPDATE take_change_notices SET updated_at = updated_at - interval '1 hour 1 minute'")


def test_every_host_is_told_once_what_they_keep_and_when_it_starts(pricing, account, outbox):
    host, renter = account(), account(host=False)
    assert _sweep(outbox) == {"sent": 0, "failed": 0, "skipped": 0}, "nothing is waiting"

    new_test_config(_flat(1750), reason="a take change")
    with _get_pg_pool().connection() as conn:
        [change] = price_book.take_changes_waiting(conn)
    _sweep(outbox)

    [(subject, text)] = outbox.to(host)
    assert subject == "The share you keep is changing to 82.5%"
    assert "You keep 80% of each rental today" in text
    assert human_date(change.starts_at) in text
    assert "keeps its share until it ends" in text
    assert outbox.to(renter) == [], "a renter is not a host"

    _an_hour_later()
    assert _sweep(outbox)["sent"] == 0
    assert len(outbox.to(host)) == 1


def test_the_date_a_host_is_given_is_the_first_publish_that_uses_the_change(pricing):
    version = new_test_config(_flat(1500), reason="a take change")
    with _get_pg_pool().connection() as conn:
        [change] = price_book.take_changes_waiting(conn)
        assert change.config_version == version
        assert change.starts_at - datetime.now(timezone.utc) >= (
            price_book.TAKE_NOTICE - (datetime.now(timezone.utc) - _saved(version))
        )
        assert price_book.settings_to_publish(conn, change.starts_at).config_version == version


def _saved(version: int) -> datetime:
    [(at,)] = _sql("SELECT created_at FROM pricing_configs WHERE config_version = %s", (version,))
    return at


def test_a_send_that_failed_is_tried_again_an_hour_later(pricing, account, outbox):
    host = account()
    new_test_config(_flat(1500), reason="a take change")
    outbox.down = True
    assert _sweep(outbox)["failed"] >= 1
    outbox.down = False
    assert _sweep(outbox)["sent"] == 0, "not before the hour is up"
    _an_hour_later()
    _sweep(outbox)
    assert len(outbox.to(host)) == 1


def test_a_config_that_fixes_something_else_tells_nobody_twice(pricing, account, outbox):
    host = account()
    first = new_test_config(_flat(1500), reason="a take change")
    _sweep(outbox)
    new_test_config(
        {"disk_storage_rate_micros": pricing["disk_storage_rate_micros"] + 1},
        reason="a disk rate fixed while a take change waits",
    )
    with _get_pg_pool().connection() as conn:
        [change] = price_book.take_changes_waiting(conn)
    assert change.config_version == first
    _an_hour_later()
    _sweep(outbox)
    assert len(outbox.to(host)) == 1


def test_a_different_take_is_a_new_change_and_both_are_told(pricing, account, outbox):
    host = account()
    first = new_test_config(_flat(1500), reason="a take change")
    second = new_test_config(_flat(1200), reason="another")
    with _get_pg_pool().connection() as conn:
        waiting = [c.config_version for c in price_book.take_changes_waiting(conn)]
    assert waiting == [first, second], "the first starts, then the second"
    _sweep(outbox)
    assert [s for s, _ in outbox.to(host)] == [
        "The share you keep is changing to 85%",
        "The share you keep is changing to 88%",
    ]


def test_a_change_put_back_before_anyone_was_told_is_not_announced(pricing, account, outbox):
    host = account()
    new_test_config(_flat(1500), reason="a take change")
    new_test_config(_flat(pricing["take_rate_bp"]), reason="withdrawn")
    with _get_pg_pool().connection() as conn:
        assert price_book.take_changes_waiting(conn) == []
    _sweep(outbox)
    assert outbox.to(host) == []


def test_an_account_that_becomes_a_host_while_a_change_waits_is_told(pricing, account, outbox):
    email = account(host=False)
    new_test_config(_flat(1500), reason="a take change")
    _sweep(outbox)
    assert outbox.to(email) == []
    account.own(email.split("@")[0])
    _sweep(outbox)
    assert len(outbox.to(email)) == 1


def test_a_notice_ignores_notification_settings(pricing, account, outbox):
    """The terms promise it, so turning notifications off does not lose it."""
    quiet = account(notifications_enabled=0)
    new_test_config(_flat(1500), reason="a take change")
    _sweep(outbox)
    assert len(outbox.to(quiet)) == 1


def test_with_no_mail_server_nothing_is_recorded_as_told(pricing, account, monkeypatch):
    import scheduler

    account()
    new_test_config(_flat(1500), reason="a take change")
    monkeypatch.setitem(scheduler.ALERT_CONFIG, "email_enabled", False)
    assert take_notices.sweep() == {"sent": 0, "failed": 0, "skipped": 0}
    assert _sql("SELECT count(*) FROM take_change_notices") == [(0,)]


def test_with_the_ladder_on_each_host_is_told_their_own_level(pricing, account, outbox):
    new_host, elite = account(), account()
    _sql(
        "INSERT INTO provider_tier_history (user_id, tier, reason, effective_at)"
        " VALUES (%s, 'elite', 'promoted', clock_timestamp() - interval '1 day')",
        (elite.split("@")[0],),
    )
    ladder = {"operator": 2000, "veteran": 1800, "elite": 1500, "zenith": 1200}
    new_test_config({"take_ladder_on": True, "take_ladder_bp": ladder}, reason="the ladder on")
    _sweep(outbox)
    [(subject, text)] = outbox.to(elite)
    assert subject == "The share you keep is changing to 85%"
    assert "Zenith hosts" in text and "88%" in text
    [(subject, text)] = outbox.to(new_host)
    assert subject == "The share hosts keep is changing"
    assert "you keep 80%" in text


def test_a_share_is_written_without_trailing_zeros():
    assert [take_notices._keeps(bp) for bp in (2000, 1750, 1001, 9000)] == [
        "80%",
        "82.5%",
        "89.99%",
        "10%",
    ]


def test_a_lower_share_is_said_as_plainly_as_a_higher_one():
    terms = TakeTerms(2500, False, dict.fromkeys(LEVELS, 2500))
    email = take_notices.take_change_email(
        None,
        Take(2000, False, None),
        Take(2500, False, None),
        terms,
        datetime(2027, 1, 22, tzinfo=timezone.utc),
        ROOT,
    )
    assert "You keep 80% of each rental today" in email.text
    assert "you'll keep 75%" in email.text
