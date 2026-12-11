"""A billing month is the UTC month, on a machine set to another zone.

The bounds used to come from the process clock, so the same month started
five hours earlier in New York than it did in UTC, and a host's uptime
changed with the server's timezone.
"""

import os
import time
from datetime import datetime, timezone

from sla import month_bounds, month_of


def test_a_month_starts_at_utc_midnight_when_the_process_zone_is_not_utc():
    previous = os.environ.get("TZ")
    os.environ["TZ"] = "Pacific/Auckland"
    time.tzset()
    try:
        start, end = month_bounds("2026-06")
        utc_start = datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp()
        assert start == utc_start
        assert end == datetime(2026, 7, 1, tzinfo=timezone.utc).timestamp()
        assert month_of(start) == "2026-06"
        assert month_of(end - 1) == "2026-06"
    finally:
        if previous is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = previous
        time.tzset()
