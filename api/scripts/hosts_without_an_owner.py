#!/usr/bin/env python3
"""List the hosts with no owner account, and what their old owner fields say.

Migration 185 gave every host ``hosts.owner_user_id`` and filled it only where
every legacy owner field (``hosts.owner_id``, the payload's ``owner`` and
``provider_id``, ``hosts.provider_id``) named one and the same account. Every
other row was left without an owner. This lists those rows, each legacy value,
and the accounts that value names, so an operator can decide the owner:

    docker exec xcelsior-bg-worker-1 python api/scripts/hosts_without_an_owner.py
    docker exec xcelsior-bg-worker-1 python api/scripts/hosts_without_an_owner.py --json

and then record it:

    UPDATE hosts SET owner_user_id = '<users.user_id>' WHERE host_id = '<host_id>';

It only reads. When it prints nothing to resolve, the contract step in
185's docstring can run.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# The search path the app runs with (pyproject's pythonpath; the image sets the same).
for directory in tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["pytest"][
    "ini_options"
]["pythonpath"] + [""]:
    if str(ROOT / directory) not in sys.path:
        sys.path.insert(0, str(ROOT / directory))

#: The legacy fields, read here only to explain a row the backfill left alone.
SOURCES = """
    SELECT h.host_id, h.status, s.field, btrim(s.v) AS value,
           COALESCE(array_agg(u.user_id ORDER BY u.user_id)
                    FILTER (WHERE u.user_id IS NOT NULL), '{}') AS accounts
      FROM hosts h
      CROSS JOIN LATERAL (VALUES ('hosts.owner_id', h.owner_id),
                                 ('payload.owner', h.payload->>'owner'),
                                 ('payload.provider_id', h.payload->>'provider_id'),
                                 ('hosts.provider_id', h.provider_id)) AS s(field, v)
      LEFT JOIN users u
        ON u.user_id = btrim(s.v) OR u.customer_id = btrim(s.v)
        OR u.provider_id = btrim(s.v) OR u.email = btrim(s.v)
     WHERE h.owner_user_id IS NULL
     GROUP BY h.host_id, h.status, s.field, s.v
     ORDER BY h.host_id, s.field
"""


def hosts_without_an_owner(conn) -> list[dict]:
    """One entry per ownerless host, with each legacy field and the accounts it names."""
    from psycopg.rows import dict_row

    hosts: dict[str, dict] = {}
    for row in conn.cursor(row_factory=dict_row).execute(SOURCES).fetchall():
        entry = hosts.setdefault(
            row["host_id"], {"host_id": row["host_id"], "status": row["status"], "fields": []}
        )
        if row["value"]:
            entry["fields"].append(
                {"field": row["field"], "value": row["value"], "accounts": list(row["accounts"])}
            )
    return list(hosts.values())


def _why(entry: dict) -> str:
    named = {account for field in entry["fields"] for account in field["accounts"]}
    if not entry["fields"]:
        return "no owner field is set"
    if any(not field["accounts"] for field in entry["fields"]):
        return "a field names no account"
    return f"the fields name {len(named)} accounts"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    from db import pg_connection

    with pg_connection() as conn:
        found = hosts_without_an_owner(conn)
    if args.json:
        print(json.dumps(found, indent=2))
        return 0
    if not found:
        print("Every host has an owner.")
        return 0
    print(f"{len(found)} host(s) without an owner:")
    for entry in found:
        print(f"\n{entry['host_id']}  ({entry['status']}): {_why(entry)}")
        for field in entry["fields"]:
            accounts = ", ".join(field["accounts"]) or "no account"
            print(f"    {field['field']:<20} {field['value']!r} -> {accounts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
