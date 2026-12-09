"""Tests create hosts only through the shared helpers in ``tests/_db_helpers.py``.

Migration 185 added a column every new ``hosts`` row must carry, and about
ninety test files each created hosts their own way: a raw ``INSERT INTO
hosts``, a direct ``scheduler.register_host(...)`` or
``DatabaseOps.upsert_host(...)``. Every one had to change. ``make_host`` (the
scheduler's registration), ``upsert_host_row`` (the writer under it) and
``insert_host_row`` (a raw row) now own host creation, so the next change to
the table is made once.

The exceptions write hosts on purpose, not for convenience:

* the tests of host ownership itself, which register with and without an
  owner, and write rows as they stood before 185, to hold exactly that rule;
* the migration tests whose databases sit at an older schema revision, where
  the helpers' columns do not exist yet;
* the SQLite store's own tests, whose ``hosts`` table has no owner column.
"""

from __future__ import annotations

import ast
import re

from tests._source_tree import iter_source_files, read_source

INSERT_INTO_HOSTS = re.compile(r"\bINSERT\s+INTO\s+hosts\b", re.I)
REGISTRATION = {"register_host", "register_host_located", "upsert_host"}

ALLOWED = {
    # The helpers themselves.
    "tests/_db_helpers.py",
    # This file, whose docstring names what it forbids.
    "tests/test_tests_create_hosts_only_through_the_shared_helpers.py",
    # Host ownership: registration with and without an owner, and pre-185 rows.
    "tests/test_a_host_registered_by_an_account_carries_that_account_as_owner.py",
    "tests/test_a_host_without_an_owner_is_refused_on_insert.py",
    "tests/test_backfill_names_a_host_owner_only_when_every_legacy_field_agrees.py",
    # Databases at an older schema revision than the helpers write.
    "tests/test_data_population.py",
    "tests/test_durable_observation_sessions.py",
    "tests/test_historical_spec_qualification.py",
    "tests/test_migration_from_production_snapshot.py",
    "tests/test_projection_trigger_retirement.py",
    "tests/test_runtime_metadata_contract.py",
    # The SQLite store: no owner column.
    "tests/test_db.py",
}


def _host_writes(source: str) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and INSERT_INTO_HOSTS.search(node.value)
        ):
            found.append(f"line {node.lineno}: INSERT INTO hosts")
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name in REGISTRATION:
                found.append(f"line {node.lineno}: {name}(...)")
    return found


def test_tests_create_hosts_only_through_the_shared_helpers():
    offenders = []
    for path, rel in iter_source_files(include_prefixes=("tests/",), include_tests=True):
        if not rel.startswith("tests/") or rel in ALLOWED:
            continue
        for write in _host_writes(read_source(path)):
            offenders.append(f"{rel} {write}")
    assert (
        not offenders
    ), "Create test hosts with make_host, upsert_host_row or insert_host_row:\n" + "\n".join(
        offenders
    )


def test_every_exception_still_writes_hosts_itself():
    """An exception that no longer writes hosts is stale and must be removed."""
    stale = []
    for path, rel in iter_source_files(include_prefixes=("tests/",), include_tests=True):
        if rel in ALLOWED - {"tests/_db_helpers.py"} and not _host_writes(read_source(path)):
            stale.append(rel)
    assert not stale, f"These no longer write hosts directly; drop them from ALLOWED: {stale}"
