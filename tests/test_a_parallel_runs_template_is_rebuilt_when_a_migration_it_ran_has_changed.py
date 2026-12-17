"""A parallel run rebuilds its test template when a migration the template already ran has changed.

Alembic trusts a database's revision number. After the history rewrite of
2026-12-16 renumbered the migrations, the local template said it was at 211 yet
held the five tables the new migration 204 drops: ``upgrade head`` had nothing
to run and reported success. Every worker copied it, and 185 role tests failed
on tables no domain claims. The template now keeps a hash of each migration file
it was built with, and is rebuilt from empty when one of them has changed or
gone. Added files are applied on top, as before.
"""

from __future__ import annotations

from pathlib import Path

from tests._parallel_db import migration_fingerprint, template_is_stale

ROOT = Path(__file__).resolve().parent.parent
BUILT = {"203_a.py": "aaaa", "204_b.py": "bbbb"}


def test_a_template_with_no_record_of_its_migrations_is_rebuilt():
    assert template_is_stale(None, BUILT)


def test_a_template_whose_applied_migration_changed_is_rebuilt():
    assert template_is_stale(BUILT, {"203_a.py": "aaaa", "204_b.py": "cccc"})


def test_a_template_whose_applied_migration_was_renamed_or_removed_is_rebuilt():
    assert template_is_stale(BUILT, {"203_a.py": "aaaa", "204_renumbered.py": "bbbb"})


def test_a_template_is_kept_when_migrations_were_only_added():
    assert not template_is_stale(BUILT, {**BUILT, "205_c.py": "dddd"})
    assert not template_is_stale(BUILT, dict(BUILT))


def test_the_fingerprint_covers_every_migration_file_and_changes_with_its_contents(tmp_path):
    versions = ROOT / "api" / "migrations" / "versions"
    assert set(migration_fingerprint(ROOT)) == {p.name for p in versions.glob("*.py")}

    copy = tmp_path / "api" / "migrations" / "versions"
    copy.mkdir(parents=True)
    (copy / "204_b.py").write_text("revision = '204'\n")
    before = migration_fingerprint(tmp_path)
    (copy / "204_b.py").write_text("revision = '204'\n# drops the spot tables\n")
    assert template_is_stale(before, migration_fingerprint(tmp_path))
