"""A counted job ran at least 10 minutes, and no renter supplies over 25% of them.

So one account renting a friend's machine cannot climb the ladder for it:
the count is the most jobs that can be chosen with every renter at or under
a quarter of the total.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import time

import pytest

from ladder import COUNTED_JOB_MIN_SECONDS, capped_count, counted_jobs
from tests._track_record_world import history_of, jobs_of


@pytest.mark.parametrize(
    "per_renter, counted",
    [
        ([], 0),
        ([100], 0),  # one renter is always all of them
        ([10, 10, 10], 0),  # three renters are a third each
        ([10, 10, 10, 10], 40),
        ([1, 1, 1, 1], 4),
        ([30, 1, 1, 1, 1], 5),  # 1 of 5 is 20%; 2 of 6 is 33%
        ([8, 9, 9, 9], 32),
        ([10, 10, 10, 10, 10, 10, 10, 100], 93),  # 23 of 93 is under a quarter
    ],
)
def test_the_cap_keeps_every_renter_at_or_under_a_quarter(per_renter, counted):
    assert capped_count(per_renter) == counted


def test_the_count_is_the_largest_that_keeps_the_cap():
    for per_renter in ([3, 5, 7, 11], [2, 2, 9, 9, 9], [50, 40, 1, 1, 1, 1, 1]):
        n = capped_count(per_renter)
        assert sum(min(x, n // 4) for x in per_renter) >= n
        for more in range(n + 1, sum(per_renter) + 1):
            assert sum(min(x, more // 4) for x in per_renter) < more


def test_a_job_under_ten_minutes_is_not_counted():
    now = time.time()
    short = jobs_of(now, 4, 10, seconds=COUNTED_JOB_MIN_SECONDS - 1)
    long = jobs_of(now, 4, 10, seconds=COUNTED_JOB_MIN_SECONDS)
    assert counted_jobs(history_of("u", now, hosted_days=30, jobs=short)) == 0
    assert counted_jobs(history_of("u", now, hosted_days=30, jobs=long)) == 40


def test_a_dropped_job_still_ended_and_counts():
    now = time.time()
    jobs = jobs_of(now, 4, 1, outcome="drop")
    assert counted_jobs(history_of("u", now, hosted_days=30, jobs=jobs)) == 4
