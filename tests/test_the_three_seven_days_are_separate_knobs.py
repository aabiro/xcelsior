"""The three former "7 days" are three settings, and changing one changes only its own rule.

Three different rules each said seven days, and each was written as its own
seven: a host's first withdrawal waits 7 days from the first request; a
customer at a zero balance has their disks held 7 days before they are
deleted; a stopped run keeps its rates, and its stored disk the rate of the day
it stopped, for 7 days. They are three settings in the pricing config
(``payout_first_hold_s``, ``zero_balance_hold_s``, ``stopped_lock_s``), each read
through its own reader, so the owner can change one without moving the others.
"""

from __future__ import annotations

import os
import time
import uuid

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

import decisions  # noqa: E402
from tests._db_helpers import config_in_force, newest_test_config  # noqa: E402

pytestmark = pytest.mark.needs_db

DAY = 86_400
SEVEN_DAYS = ("payout_first_hold_s", "zero_balance_hold_s", "stopped_lock_s")


def _each_rule_now() -> dict[str, int]:
    """What each rule runs with, read through the reader each rule decides with."""
    import provider_payouts
    import zero_balance_hold
    from control_plane.rate_lock import _stopped_lock_s
    from db import pg_transaction
    from psycopg.rows import dict_row

    with pg_transaction() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            # A hold that has not begun follows the config in force.
            _version, hold = zero_balance_hold.hold_terms(
                cur, f"seven-days-{uuid.uuid4().hex[:8]}", time.time()
            )
        return {
            "payout_first_hold_s": provider_payouts.first_hold_seconds(conn),
            "zero_balance_hold_s": hold.zero_balance_hold_s,
            "stopped_lock_s": _stopped_lock_s(conn),
        }


def test_they_are_three_registered_decisions_with_three_readers():
    by_setting = decisions.by_setting()
    assert len({by_setting[setting].reader for setting in SEVEN_DAYS}) == 3
    for setting in SEVEN_DAYS:
        assert set(by_setting[setting].not_the_same_as) == set(SEVEN_DAYS) - {setting}


def test_each_is_seven_days_as_seeded():
    assert {setting: newest_test_config()[setting] for setting in SEVEN_DAYS} == dict.fromkeys(
        SEVEN_DAYS, 7 * DAY
    )
    assert _each_rule_now() == dict.fromkeys(SEVEN_DAYS, 7 * DAY)


@pytest.mark.parametrize("changed", SEVEN_DAYS)
def test_changing_one_changes_only_its_own_rule(changed):
    with config_in_force({changed: 10 * DAY}, reason=f"only {changed} moves"):
        assert _each_rule_now() == {
            setting: 10 * DAY if setting == changed else 7 * DAY for setting in SEVEN_DAYS
        }
    assert _each_rule_now() == dict.fromkeys(SEVEN_DAYS, 7 * DAY)
