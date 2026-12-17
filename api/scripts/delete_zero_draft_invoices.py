#!/usr/bin/env python3
"""Delete never-issued $0 draft invoices, in batches, after a dry run.

Invoices that were saved as drafts with nothing on them, and never issued, are
leftovers: nothing references ``invoices``, and no read route saves a draft any
more (each one calls ``generate_invoice(..., persist=False)``). This deletes a
row only when its status is ``draft`` and its subtotal, tax and total are all
exactly zero. A draft with any amount, and every issued, paid or void invoice,
is kept.

With no arguments it changes nothing: it prints how many rows it would delete,
their date range, and how many non-zero drafts it leaves. ``--execute`` also
needs ``--expect N``, the count the dry run printed. It refuses if the count has
changed since, and deletes at most N rows, each batch in its own transaction.

Usage (the maintainer, after a fresh backup of the database):
  docker exec xcelsior-bg-worker-1 python api/scripts/delete_zero_draft_invoices.py
  docker exec xcelsior-bg-worker-1 python api/scripts/delete_zero_draft_invoices.py \\
      --execute --expect <count from the dry run>

Exit status: 0 on a dry run or a completed delete, 1 if it refused, 2 on a usage error.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# The image's PYTHONPATH, so the script also runs from a checkout.
ROOT = Path(__file__).resolve().parents[2]
for _sub in ("", "api", "core", "billing", "workers", "auth", "hosts", "privacy", "archive"):
    if str(ROOT / _sub) not in sys.path:
        sys.path.append(str(ROOT / _sub))

#: Rows deleted per transaction.
BATCH = 5_000

# A zero draft: status draft, and subtotal, tax and total all exactly zero.
# The two statements below must say the same thing.
_SURVEY_SQL = """
    SELECT count(*) FILTER (WHERE zero) AS zero_drafts,
           count(DISTINCT customer_id) FILTER (WHERE zero) AS customers,
           min(created_at) FILTER (WHERE zero) AS oldest,
           max(created_at) FILTER (WHERE zero) AS newest,
           count(*) FILTER (WHERE NOT zero) AS other_drafts_kept
      FROM (SELECT customer_id, created_at,
                   COALESCE(subtotal_micros = 0 AND tax_amount_micros = 0
                            AND total_micros = 0, false) AS zero
              FROM invoices WHERE status = 'draft') AS drafts
"""

_DELETE_SQL = """
    DELETE FROM invoices
     WHERE invoice_id IN (
        SELECT invoice_id FROM invoices
         WHERE status = 'draft' AND subtotal_micros = 0 AND tax_amount_micros = 0
           AND total_micros = 0
         ORDER BY created_at, invoice_id
         LIMIT %s
         FOR UPDATE SKIP LOCKED)
"""


def _iso(epoch) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(float(epoch), timezone.utc).isoformat(timespec="seconds")


def survey(conn) -> dict:
    """What a delete would remove and what it would keep, read in one statement."""
    row = conn.execute(_SURVEY_SQL).fetchone()
    conn.commit()
    return {
        "zero_drafts": int(row["zero_drafts"]),
        "customers": int(row["customers"]),
        "oldest": _iso(row["oldest"]),
        "newest": _iso(row["newest"]),
        "other_drafts_kept": int(row["other_drafts_kept"]),
    }


def delete_zero_drafts(conn, *, expect: int, batch: int = BATCH) -> dict:
    """Delete up to ``expect`` zero drafts, refusing if the dry-run count no longer holds."""
    if expect < 0 or batch <= 0:
        raise ValueError("expect must be zero or more and batch must be positive")
    found = survey(conn)
    if found["zero_drafts"] != expect:
        return {
            "deleted": 0,
            "refused": (
                f"expected {expect} zero drafts, found {found['zero_drafts']}; "
                "run the dry run again and pass its count"
            ),
        }
    deleted = 0
    while deleted < expect:
        count = conn.execute(_DELETE_SQL, (min(batch, expect - deleted),)).rowcount or 0
        conn.commit()
        if count <= 0:
            break
        deleted += count
    return {"deleted": deleted, "left": survey(conn)["zero_drafts"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--execute", action="store_true", help="delete; without it, a dry run")
    parser.add_argument("--expect", type=int, help="the dry run's count (required to delete)")
    parser.add_argument("--batch", type=int, default=BATCH, help="rows per transaction")
    args = parser.parse_args(argv)
    if args.execute and args.expect is None:
        parser.error("--execute needs --expect, the count the dry run printed")

    from psycopg.rows import dict_row

    from control_plane.db_roles import service_scope
    from db import _get_pg_pool

    # Invoices belong to billing. Inside bg-worker the process is the
    # reconciler, which may only read them when database roles are enforced.
    with service_scope("billing"), _get_pg_pool().connection() as conn:
        conn.row_factory = dict_row
        if not args.execute:
            print(json.dumps({"dry_run": True, **survey(conn)}, indent=2))
            return 0
        result = delete_zero_drafts(conn, expect=args.expect, batch=args.batch)
    print(json.dumps(result, indent=2))
    return 1 if "refused" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())
