"""The new provider's 0% platform-fee window, stored once per account.

An account's window opens at its first marketplace listing and lasts the
``XCELSIOR_PROVIDER_INTRO_FEE_DAYS`` in force then
(``scheduler.PROVIDER_INTRO_FEE_DAYS``). It is a row in
``provider_intro_windows`` (migration 188), written once and never moved:
delisting and listing again does not open it again, a listing rewritten or lost
does not close it, and changing the setting later does not change a window
already open. An account that first listed while the incentive was off has a
row with no length, so turning it on later opens nothing.

A charge made before ``ends_at`` takes no platform cut. Every reader goes
through :func:`window_end`: the payout split (``provider_payouts.cut_schedule``),
the earnings banner (``routes.providers``) and the listing's displayed cut
(``scheduler``). A failed read raises, so a payout is retried rather than
charged the cut a new provider does not owe.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

DAY = 86_400


def _first(row: Any) -> Any:
    if row is None:
        return None
    return next(iter(row.values())) if isinstance(row, dict) else row[0]


def _epoch(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.timestamp()
    return float(value)


def open_window(cur: Any, user_id: str | None, listed_at: float, days: int) -> None:
    """Record ``user_id``'s window from a listing made at ``listed_at``, if it has none yet.

    Idempotent: the first listing wins, so calling this on every listing write
    (a release serving beside an older one, a listing updated after the
    migration) never moves a window.
    """
    if not user_id or not listed_at:
        return
    # Days of 86,400 s, as the window always counted them: an interval of days
    # added to a timestamptz would follow the session's daylight-saving shifts.
    start = float(listed_at)
    cur.execute(
        """INSERT INTO provider_intro_windows (user_id, started_at, ends_at)
           VALUES (%s, to_timestamp(%s), to_timestamp(%s))
           ON CONFLICT (user_id) DO NOTHING""",
        (user_id, start, start + max(0, int(days)) * DAY),
    )


def window_end(cur: Any, user_id: str | None) -> float | None:
    """When ``user_id``'s 0% window closes, as epoch seconds; None when it has none."""
    if not user_id:
        return None
    cur.execute(
        """SELECT ends_at FROM provider_intro_windows
            WHERE user_id = %s AND ends_at > started_at""",
        (user_id,),
    )
    return _epoch(_first(cur.fetchone()))


def status(cur: Any, user_id: str | None, now: float) -> dict:
    """The earnings banner's view: whether the window is open and whole days left in it."""
    end = window_end(cur, user_id)
    if end is None or now >= end:
        return {"active": False, "days_remaining": 0, "ends_at": end}
    return {"active": True, "days_remaining": int(math.ceil((end - now) / DAY)), "ends_at": end}
