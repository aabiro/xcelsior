#!/usr/bin/env python3
"""Write the billing settings page's test fixture from the code and a database.

The page's tests (``api/frontend/src/__tests__``) render every setting with
the rules that guard it. They read them from this fixture, not from rules
written by hand, so a test cannot pass on a rule the server never sends:

* ``catalog``: every setting as ``GET /api/admin/price-book/config`` sends it
  (``price_book.settings_catalog``), from the code;
* ``config``: the newest config of the database the environment names, as the
  API reads it (``core/db.py``), so the page is tested on a config the code
  and the database both took;
* ``preview``: what ``POST /api/admin/price-book/configs`` previews for one
  change over it (:func:`_previewed`), computed by ``price_book.preview_config``;
* ``history``: the newest configs as ``GET /api/admin/price-book/configs``
  lists them (``price_book.config_history``).

``tests/test_the_settings_page_shows_each_setting_with_the_limits_that_are_enforced.py``
fails when the catalog is not the code's, or the config is not one the code
takes. Run it against the test database after a rule, a label or a unit
changes::

    set -a; . ./.env.test; set +a
    python3 api/scripts/write_settings_page_fixture.py

It writes nothing to the database.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for name in ("", "archive", "billing", "workers", "auth", "hosts", "privacy", "api", "core"):
    path = str(ROOT / name) if name else str(ROOT)
    if path not in sys.path:
        sys.path.insert(0, path)

FIXTURE = ROOT / "api" / "frontend" / "src" / "__tests__" / "fixtures" / "billing-settings.json"


def _previewed(catalog: list[dict], config: dict) -> dict[str, int]:
    """The change the fixture's preview is of, chosen from the rules, not named here.

    The first money setting the page shows with both a least and a most, moved
    to whichever of the two it is not at, so the preview always moves something.
    """
    for item in catalog:
        if item["edited_as"] != "money":
            continue
        for rule in item["rules"]:
            if rule["entry"] is None and rule["least"] is not None and rule["most"] is not None:
                value = rule["least"] if config[item["setting"]] != rule["least"] else rule["most"]
                return {item["setting"]: value}
    raise SystemExit("no money setting has both a least and a most to preview a change to")


def fixture() -> dict:
    import price_book
    from db import pg_connection

    catalog = price_book.settings_catalog()
    with pg_connection() as conn:
        newest = price_book.settings_for_next_publish(conn)
        config = {"config_version": newest.config_version, **price_book.settings_view(newest)}
        previewed = _previewed(catalog, config)
        preview = price_book.preview_config(conn, previewed)
        history = price_book.config_history(conn, limit=3)
        conn.rollback()  # it only read
    return {
        "generated_by": "api/scripts/write_settings_page_fixture.py",
        "catalog": catalog,
        "config": config,
        "previewed": previewed,
        "preview": preview,
        "history": history,
    }


def main() -> int:
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(fixture(), indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"wrote {FIXTURE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
