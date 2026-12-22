#!/usr/bin/env python3
"""Write the copies of the pricing config in force that copy is built from.

The take (migration 221) and the billing settings beside it (migration 224:
the payout terms, the zero-balance hold, the volume rate, the smallest top-up
and the failure credit) are settings in the pricing config
(``pricing_configs``), and the config in force is the one the live price book
was published with (``price_book.in_force``). Copy that cannot read the
database at run time (the frontend build, the wizard, the public docs, the
Stripe product text, ``core/release_facts.py``) quotes them from two written
copies instead: ``core/take_in_force.json`` and
``core/billing_terms_in_force.json``. After a new config is in force, write
the copies again and regenerate what is built from them::

    python3 api/scripts/snapshot_take_in_force.py
    python3 api/scripts/generate_release_facts.py

It reads the database the environment names, as the API does (``core/db.py``),
and writes nothing to it. ``--check`` writes no file either and exits 1 when a
copy is not the database's config in force. The API's startup check reports
the same as a warning (``take_copy_stale``, ``billing_terms_copy_stale``).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# The import path pyproject.toml gives the suite (``pythonpath``), so ``db``
# finds what it imports (``auth/oauth_delegation.py``) when this runs alone.
for name in ("", "archive", "billing", "workers", "auth", "hosts", "privacy", "api", "core"):
    path = str(ROOT / name) if name else str(ROOT)
    if path not in sys.path:
        sys.path.insert(0, path)

import billing_terms  # noqa: E402
from take_terms import IN_FORCE_COPY, InForceCopy, load_in_force_copy  # noqa: E402

BILLING_TERMS_COPY = billing_terms.IN_FORCE_COPY


def _settings_in_force():
    from db import pg_connection
    from price_book import in_force

    with pg_connection() as conn:
        _book, settings = in_force(conn)
    return settings


def in_force_copy(settings=None) -> InForceCopy:
    """The take's written copy as the database's config in force (or ``settings``) makes it."""
    from take_rate import terms_of

    settings = settings if settings is not None else _settings_in_force()
    return InForceCopy(terms=terms_of(settings), config_version=settings.config_version)


def billing_terms_copy(settings=None) -> billing_terms.BillingTermsCopy:
    """The billing settings' written copy as the database's config in force (or ``settings``) makes it."""
    settings = settings if settings is not None else _settings_in_force()
    return billing_terms.BillingTermsCopy(
        terms=settings.billing_terms, config_version=settings.config_version
    )


def _write(path: Path, text: str, version: int) -> None:
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)} from pricing config {version}")


def main(argv: list[str]) -> int:
    if argv not in ([], ["--check"]):
        print("usage: snapshot_take_in_force.py [--check]", file=sys.stderr)
        return 2
    # One read: both copies come from the same config, whatever a publish does meanwhile.
    settings = _settings_in_force()
    wanted = in_force_copy(settings)
    wanted_terms = billing_terms_copy(settings)
    if argv == ["--check"]:
        stale = 0
        written = load_in_force_copy()
        if written.terms != wanted.terms:
            print(
                f"stale: {IN_FORCE_COPY.relative_to(ROOT)} holds config "
                f"{written.config_version}'s take; config {wanted.config_version} is in force",
                file=sys.stderr,
            )
            stale = 1
        written_terms = billing_terms.load_in_force_copy()
        if written_terms.terms != wanted_terms.terms:
            print(
                f"stale: {BILLING_TERMS_COPY.relative_to(ROOT)} holds config "
                f"{written_terms.config_version}'s settings; config "
                f"{wanted_terms.config_version} is in force",
                file=sys.stderr,
            )
            stale = 1
        return stale
    _write(IN_FORCE_COPY, wanted.to_json(), wanted.config_version)
    _write(BILLING_TERMS_COPY, wanted_terms.to_json(), wanted_terms.config_version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
