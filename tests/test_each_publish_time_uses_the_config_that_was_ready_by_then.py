"""A price book uses the config that was ready by its publish time, and a change waits for the next.

The definitive billing rules publish once a day, and a saved config "takes
effect at the next publish". Two ways a config used to take effect sooner than
its preview said, both found on 24 December 2026:

* A new publish time made yesterday's publish time, at the new time of day, a
  slot with no book, so the next check (every five minutes) published at once:
  every changed rate was in force within minutes, and prices moved twice in a day.
* A config saved between a publish time and the check that writes its book went
  into that book, a day before the time its preview gave.
"""

from __future__ import annotations

import os
import random
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import price_book
import pytest

from tests._db_helpers import (
    config_back_to,
    config_in_force,
    new_test_config,
    newest_test_config,
    publish_test_book,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("XCELSIOR_POSTGRES_DSN"), reason="needs the test database"
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _time_of_day(at: datetime) -> dict[str, str]:
    """The setting that publishes daily at the local time of ``at``."""
    zone = ZoneInfo(newest_test_config()["publish_time_zone"])
    return {"publish_local_time": at.astimezone(zone).strftime("%H:%M")}


def _preview(changes: dict) -> dict:
    from db import pg_transaction

    with pg_transaction() as conn:
        return price_book.preview_config(conn, changes)


def _next_publish(now: datetime) -> tuple[str, int]:
    from db import pg_transaction

    with pg_transaction() as conn:
        at, settings = price_book.next_publish(conn, now)
    return price_book.utc_instant(at), settings.config_version


def _volume_rate() -> int:
    return price_book.billing_terms_in_force().volume_storage_rate_micros


@pytest.fixture
def config_restored():
    """The newest config's values, put back in force after the test."""
    before = newest_test_config()
    publish_test_book()  # nothing left waiting by another test
    yield before
    config_back_to(before, reason="the publish time tests")


@pytest.mark.parametrize("moved", ["later today", "earlier today"])
def test_a_new_publish_time_publishes_when_its_preview_said_and_not_before(config_restored, moved):
    price_book.publish_due(_now())  # today's book, if this database has none yet
    minutes = random.randint(60, 300) * (1 if moved == "later today" else -1)
    was = _volume_rate()
    changes = {
        **_time_of_day(_now() + timedelta(minutes=minutes)),
        "volume_storage_rate_micros": was + 1_000,
    }
    promised = _preview(changes)["takes_effect_at"]
    version = new_test_config(changes, reason="another publish time")
    takes_effect = datetime.fromisoformat(promised)

    for check in (_now() + timedelta(minutes=5), takes_effect - timedelta(seconds=1)):
        assert price_book.publish_due(check)["published"] is False, f"published early, at {check}"
        assert _volume_rate() == was
        assert _next_publish(check) == (promised, version)

    result = price_book.publish_due(takes_effect + timedelta(minutes=5))
    assert result["published"] is True
    assert (result["slot_at"], result["config_version"]) == (takes_effect, version)
    assert _volume_rate() == was + 1_000
    assert price_book.publish_due(takes_effect + timedelta(minutes=10))["published"] is False


def test_a_config_saved_before_a_late_book_is_written_waits_for_the_next_publish(config_restored):
    past = _now() - timedelta(minutes=random.randint(5, 600))
    with config_in_force(_time_of_day(past), reason="a publish time just past") as in_force:
        was = _volume_rate()
        changes = {"volume_storage_rate_micros": was + 1_000}
        promised = _preview(changes)["takes_effect_at"]
        version = new_test_config(changes, reason="saved after the publish time")

        late = price_book.publish_due(_now() + timedelta(seconds=30))
        assert late["published"] is True, "a late book is still written"
        assert late["slot_at"] == past.replace(second=0, microsecond=0)
        assert late["config_version"] == in_force
        assert _volume_rate() == was

        assert _next_publish(_now()) == (promised, version)
        on_time = price_book.publish_due(datetime.fromisoformat(promised))
        assert on_time["published"] and on_time["config_version"] == version
        assert _volume_rate() == was + 1_000


def test_the_next_publish_names_the_config_whose_notice_ends_before_it(config_restored):
    """A take change's own notice can end between now and the next publish."""
    with config_in_force(
        _time_of_day(_now() + timedelta(hours=6)), reason="a publish time hours away"
    ) as in_force:
        flat = 1_000 if config_restored["take_rate_bp"] != 1_000 else 1_100
        changes = {"take_ladder_on": False, "take_rate_bp": flat}
        version = new_test_config(changes, reason="a take change")
        from db import pg_transaction

        with pg_transaction() as conn:
            view = price_book.config_view(conn)
        assert view["next_publish_config_version"] == in_force
        ends = datetime.fromisoformat(view["waiting"]["take_notice_ends_at"])
        assert _next_publish(ends - timedelta(days=2))[1] == in_force
        soon, config_version = _next_publish(ends - timedelta(minutes=30))
        assert config_version == version
        assert datetime.fromisoformat(soon) > ends
