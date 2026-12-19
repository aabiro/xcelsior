#!/usr/bin/env python3
"""Write ``core/take_in_force.json`` from a database's pricing config in force.

The take is a setting in the pricing config (``pricing_configs``, migration
221), and the config in force is the one the live price book was published
with (``price_book.in_force``). Copy that cannot read the database at run time
(the frontend build, the wizard, the public docs, ``core/release_facts.py``)
quotes the take from this written copy instead. After a new config that
changes the take is in force, write the copy again and regenerate what is
built from it::

    python3 api/scripts/snapshot_take_in_force.py
    python3 api/scripts/generate_release_facts.py

It reads the database the environment names, as the API does (``core/db.py``),
and writes nothing to it. ``--check``
writes no file either and exits 1 when the copy is not the database's take in
force. The API's startup check reports the same as a warning
(``take_copy_stale``).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for name in ("", "api", "core", "billing", "hosts"):
    path = str(ROOT / name) if name else str(ROOT)
    if path not in sys.path:
        sys.path.insert(0, path)

from take_terms import IN_FORCE_COPY, InForceCopy, load_in_force_copy  # noqa: E402


def in_force_copy() -> InForceCopy:
    """The written copy as the database's config in force makes it."""
    from db import pg_connection
    from price_book import in_force
    from take_rate import terms_of

    with pg_connection() as conn:
        _book, settings = in_force(conn)
    return InForceCopy(terms=terms_of(settings), config_version=settings.config_version)


def main(argv: list[str]) -> int:
    if argv not in ([], ["--check"]):
        print("usage: snapshot_take_in_force.py [--check]", file=sys.stderr)
        return 2
    wanted = in_force_copy()
    if argv == ["--check"]:
        written = load_in_force_copy()
        if written.terms != wanted.terms:
            print(
                f"stale: {IN_FORCE_COPY.relative_to(ROOT)} holds config "
                f"{written.config_version}'s take; config {wanted.config_version} is in force",
                file=sys.stderr,
            )
            return 1
        return 0
    text = wanted.to_json()
    if not IN_FORCE_COPY.exists() or IN_FORCE_COPY.read_text(encoding="utf-8") != text:
        IN_FORCE_COPY.write_text(text, encoding="utf-8")
        print(
            f"wrote {IN_FORCE_COPY.relative_to(ROOT)} from pricing config {wanted.config_version}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
