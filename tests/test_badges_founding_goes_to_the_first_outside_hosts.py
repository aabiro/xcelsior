"""Founding goes to the first ``FOUNDING_COHORT_SIZE`` outside host accounts.

Ordered by first admission, with Xcelsior's own accounts (an admin, a
verified xcelsior.ca address) left out. Accounts that hold it keep it. The
size is decided once, in ``core/release_facts.py``, and nothing else in the
tree writes the number down.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import json
import re
import time
from pathlib import Path

import pytest

import badges
import release_facts
from tests._track_record_world import World

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def world():
    w = World(time.time())
    yield w
    w.cleanup()


@pytest.mark.needs_db
def test_the_earliest_outside_accounts_are_the_cohort(world, monkeypatch):
    [row] = world.sql("SELECT COUNT(*) AS n FROM user_badges WHERE badge_key = 'founding'")
    monkeypatch.setattr(release_facts, "FOUNDING_COHORT_SIZE", int(row["n"]) + 2)
    # Admitted long before anything else in the database, in this order.
    staff = world.person(admin=True)
    first, second, third = world.person(), world.person(), world.person()
    for n, person in enumerate((staff, first, second, third)):
        world.host(person, admitted_days_ago=40_000 - n)

    cohort = world.cursor_call(badges.founding_cohort, fresh=True)
    assert first["user_id"] in cohort and second["user_id"] in cohort
    assert staff["user_id"] not in cohort and third["user_id"] not in cohort
    assert world.cursor_call(badges.is_founding, first["user_id"])

    world.cursor_call(badges.award, first, now=world.now)
    [held] = world.sql(
        "SELECT EXTRACT(EPOCH FROM earned_at) AS at FROM user_badges "
        "WHERE user_id = %s AND badge_key = 'founding'",
        (first["user_id"],),
    )
    assert float(held["at"]) == pytest.approx(cohort[first["user_id"]])


def test_the_cohort_size_reaches_the_frontend_from_its_one_source():
    facts = json.loads((ROOT / "api/frontend/src/lib/release-facts.json").read_text())
    assert facts["foundingCohortSize"] == release_facts.FOUNDING_COHORT_SIZE
    assert release_facts.render("the first {foundingCohortSize}") == (
        f"the first {release_facts.FOUNDING_COHORT_SIZE}"
    )


#: Copy that states the cohort size as a literal instead of reading it.
_COPY = re.compile(
    r"(first|premiers?|premières?)\s+\d+\s+(outside\s+)?(hosts?|hôtes?|providers?)"
    r"|founding[^.\n]{0,40}\b\d{2}\b",
    re.I,
)


def test_no_copy_writes_the_cohort_size_down():
    tracked = [
        *ROOT.glob("api/frontend/src/**/*.ts"),
        *ROOT.glob("api/frontend/src/**/*.tsx"),
        *ROOT.glob("api/fern/**/*.mdx"),
        *ROOT.glob("core/*.py"),
        *ROOT.glob("hosts/*.py"),
    ]
    found = []
    for path in tracked:
        if path.name in ("release_facts.py",) or "__tests__" in path.parts:
            continue
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if _COPY.search(line) and str(release_facts.FOUNDING_COHORT_SIZE) in line:
                found.append(f"{path.relative_to(ROOT)}: {line.strip()}")
    assert not found, "read foundingCohortSize instead:\n" + "\n".join(found)
