#!/usr/bin/env python3
"""Say, before the deploy, whether migration 202 will convert this database's wallet rows.

Migration 202 replays every ``wallet_transactions`` row into the double-entry
ledger and refuses, changing nothing, if a row has an unknown type, a payment
notice has no recorded amount, a customer has rows but no wallet, or any
wallet's balance differs from its replay less its write-offs. A charge the old
wallet let overdraw is converted with a write-off of the shortfall; this
reports how many and how much, by customer count only. The hourly wallet reconciler checks only that each balance equals its
rows' sum, so a database it calls clean can still be refused here. Run this
first; it runs the migration's own ``check_conversion`` on one consistent,
read-only snapshot and writes nothing.

Usage (the maintainer, against the database the deploy will migrate):
  python scripts/ledger_conversion_dry_run.py
  # On production:
  docker compose exec -T api-blue python scripts/ledger_conversion_dry_run.py

Exit status: 0 if the rows convert, 1 if the migration would refuse (the
reason is printed), 2 if there is nothing to convert or the check could not run.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

MIGRATION = PROJECT / "migrations" / "versions" / "202_double_entry_ledger.py"


def _load_migration():
    spec = importlib.util.spec_from_file_location("migration_202_dry_run", MIGRATION)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {MIGRATION}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(conn, migration) -> dict:
    """The dry-run verdict for one connection, read in one read-only snapshot."""
    conn.execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
    try:
        found = conn.execute("SELECT to_regclass('wallet_transactions') AS t").fetchone()
        if (found["t"] if isinstance(found, dict) else found[0]) is None:
            return {
                "convertible": None,
                "reason": "no wallet_transactions table: already converted",
            }
        rows = [dict(r) for r in conn.execute("SELECT * FROM wallet_transactions").fetchall()]
        wallets = {
            r["customer_id"]: int(r["balance_micros"] or 0)
            for r in conn.execute("SELECT customer_id, balance_micros FROM wallets").fetchall()
        }
    finally:
        conn.execute("ROLLBACK")

    tied = Counter(
        (row["customer_id"], float(row["created_at"] or 0))
        for row in rows
        if migration._moves_money(row)
    )
    summary = {
        "wallet_rows": len(rows),
        "wallets": len(wallets),
        "rows_sharing_a_timestamp": sum(n for n in tied.values() if n > 1),
    }
    try:
        transactions, notices, _balances = migration.check_conversion(rows, wallets)
    except migration.ConversionRefused as refused:
        return {"convertible": False, "reason": str(refused), **summary}
    write_offs = migration.written_off(transactions)
    by_kind: Counter[str] = Counter()
    for tx in transactions:
        for account, micros in tx["postings"].items():
            if account in migration.SPEND_ORDER:
                by_kind[account] += micros
    return {
        "convertible": True,
        "ledger_transactions": len(transactions),
        "payment_notices": len(notices),
        "credit_by_kind_micros": dict(sorted(by_kind.items())),
        "write_offs": sum(
            1
            for tx in transactions
            if tx["idempotency_key"].startswith(migration.WRITE_OFF_KEY_PREFIX)
        ),
        "written_off_micros": sum(write_offs.values()),
        "customers_written_off": len(write_offs),
        "wallets_below_zero": sum(1 for micros in wallets.values() if micros < 0),
        **summary,
    }


def main() -> int:
    from psycopg.rows import dict_row

    from db import _get_pg_pool

    migration = _load_migration()
    with _get_pg_pool().connection() as conn:
        conn.row_factory = dict_row
        conn.autocommit = True
        verdict = check(conn, migration)
    print(json.dumps(verdict, indent=2, sort_keys=True))
    if verdict["convertible"] is True:
        return 0
    return 1 if verdict["convertible"] is False else 2


if __name__ == "__main__":
    raise SystemExit(main())
