"""A host with many small renters has every one of their jobs counted.

No renter above a quarter of the counted jobs is a cap on the largest renter,
so it binds only when one renter supplies too much. The count once stopped
looking at the largest renter's own count: 30 renters with one job each
counted 7, and a host with 40 renters of 5 jobs each counted 23 of 200, so
the hosts the cap exists to favour could not climb.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import random

import pytest

from ladder import RENTER_SHARE_CAP_PCT, capped_count


def _largest_count_that_keeps_the_cap(per_renter: list[int]) -> int:
    """Every n tried: the most jobs with no renter above the cap."""
    best = 0
    for n in range(sum(per_renter) + 1):
        if sum(min(x, n * RENTER_SHARE_CAP_PCT // 100) for x in per_renter) >= n:
            best = n
    return best


@pytest.mark.parametrize(
    "per_renter, counted",
    [
        ([1] * 30, 30),  # 30 renters, one job each: 1 of 30 is 3%
        ([2] * 50, 100),  # 50 renters, two jobs each
        ([5] * 40, 200),  # 40 renters, five jobs each: enough for elite
        ([1] * 8, 8),  # 8 renters: 1 of 8 is 12.5%
    ],
)
def test_many_small_renters_have_every_job_counted(per_renter, counted):
    assert capped_count(per_renter) == counted


def test_one_renter_who_supplies_most_jobs_is_still_capped_at_a_quarter():
    # 100 jobs from one renter and one each from three others: 1 of 4 jobs
    # each is the most that keeps that renter at or under a quarter.
    assert capped_count([100, 1, 1, 1]) == 4
    # Among many small renters too: 40 renters of 1 and one of 100 count the
    # 40 and 13 of the large renter's (13 of 53 is under a quarter).
    assert capped_count([100] + [1] * 40) == 53


def test_the_count_matches_trying_every_count_for_any_renter_mix():
    rng = random.Random(20261209)
    for _ in range(300):
        renters = rng.randint(1, 60)
        per_renter = [rng.randint(1, rng.choice((3, 10, 60))) for _ in range(renters)]
        assert capped_count(per_renter) == _largest_count_that_keeps_the_cap(per_renter), per_renter
