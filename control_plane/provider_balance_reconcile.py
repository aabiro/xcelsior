"""A host's balances are the sum of its platform ledger postings, and agree with its rows.

``provider_balances`` holds each host's three balances (available, held,
withdrawing), written only by ``billing/platform_ledger.py`` in the same
transaction as the postings that move them (migration 220). Two things are
checked, each in one statement so it reads one snapshot:

* **The cache is the ledger.** For every host and account,
  ``provider_balances.<column> == SUM(platform_ledger_postings)`` over that
  host's lines to that account. A statement that set a balance by hand breaks it.
* **The ledger is the rows.** What the payout rows say the host is owed:
  available is its queued balance rows no withdrawal took plus its deductions
  no withdrawal took; held is its rows waiting for review; withdrawing is its
  open withdrawals. A movement that changed a row without posting, or posted
  without changing its row, breaks it. A withdrawal is refused while it is
  broken (``provider_payouts.request_withdrawal``).

**Findings are recorded, never repaired**, as the wallet sweep's are
(``control_plane/wallet_reconcile.py``): which side is wrong is a person's
decision. A finding resolves itself once the two agree again.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

from psycopg import Connection
from psycopg.rows import dict_row

from control_plane.reconcile import _open_finding
from platform_ledger import BALANCE_COLUMNS

log = logging.getLogger("xcelsior.control_plane.provider_balance_reconcile")

RESOURCE_TYPE = "provider_balance"
FINDING_CACHE_NOT_POSTINGS = "provider_balances_not_ledger_postings"
FINDING_LEDGER_NOT_ROWS = "provider_ledger_not_payout_rows"

DEFAULT_REPORT_LIMIT = int(
    os.environ.get("XCELSIOR_PROVIDER_BALANCE_RECONCILE_LIMIT", "").strip() or 500
)

#: The balance columns in a fixed order, each with its account. The statements
#: below spell them out; this fails at import if they drift.
_COLUMNS = (
    ("available_micros", "host_available"),
    ("held_micros", "host_held"),
    ("withdrawing_micros", "host_withdrawing"),
)
if sorted(_COLUMNS) != sorted((column, account) for account, column in BALANCE_COLUMNS.items()):
    raise RuntimeError("provider_balance_reconcile names other accounts than platform_ledger")

_LEDGER = """
    SELECT t.provider_id,
           COALESCE(SUM(p.amount_micros) FILTER (WHERE p.account = 'host_available'), 0)::bigint
               AS available_micros,
           COALESCE(SUM(p.amount_micros) FILTER (WHERE p.account = 'host_held'), 0)::bigint
               AS held_micros,
           COALESCE(SUM(p.amount_micros) FILTER (WHERE p.account = 'host_withdrawing'), 0)::bigint
               AS withdrawing_micros
      FROM platform_ledger_transactions t
      JOIN platform_ledger_postings p ON p.tx_id = t.tx_id
     WHERE t.provider_id IS NOT NULL
       AND (%(ids)s::text[] IS NULL OR t.provider_id = ANY(%(ids)s::text[]))
     GROUP BY t.provider_id
"""

#: Every host whose cached balances are not its postings.
_CACHE_NOT_POSTINGS_SQL = "WITH ledger AS (" + _LEDGER + """)
    SELECT COALESCE(b.provider_id, l.provider_id) AS provider_id,
           COALESCE(b.available_micros, 0)::bigint AS c_available_micros,
           COALESCE(l.available_micros, 0)::bigint AS l_available_micros,
           COALESCE(b.held_micros, 0)::bigint AS c_held_micros,
           COALESCE(l.held_micros, 0)::bigint AS l_held_micros,
           COALESCE(b.withdrawing_micros, 0)::bigint AS c_withdrawing_micros,
           COALESCE(l.withdrawing_micros, 0)::bigint AS l_withdrawing_micros
      FROM (SELECT * FROM provider_balances
             WHERE %(ids)s::text[] IS NULL OR provider_id = ANY(%(ids)s::text[])) b
      FULL JOIN ledger l ON l.provider_id = b.provider_id
     WHERE COALESCE(b.available_micros, 0) <> COALESCE(l.available_micros, 0)
        OR COALESCE(b.held_micros, 0) <> COALESCE(l.held_micros, 0)
        OR COALESCE(b.withdrawing_micros, 0) <> COALESCE(l.withdrawing_micros, 0)
     ORDER BY 1
     LIMIT %(limit)s
"""

#: Every host whose ledger balances are not what its rows say it is owed.
_LEDGER_NOT_ROWS_SQL = "WITH ledger AS (" + _LEDGER + """),
    rows AS (
        SELECT provider_id,
               SUM(available)::bigint AS available_micros,
               SUM(held)::bigint AS held_micros,
               SUM(withdrawing)::bigint AS withdrawing_micros
          FROM (
                SELECT provider_id,
                       provider_share_micros AS available, 0 AS held,
                       0 AS withdrawing
                  FROM payout_splits
                 WHERE payment_rail = 'balance' AND settlement_status = 'queued'
                   AND withdrawal_id IS NULL
                UNION ALL
                SELECT provider_id, 0, provider_share_micros, 0
                  FROM payout_splits
                 WHERE payment_rail = 'balance' AND settlement_status = 'manual_review'
                UNION ALL
                SELECT provider_id, amount_micros, 0, 0
                  FROM provider_balance_adjustments WHERE withdrawal_id IS NULL
                UNION ALL
                SELECT provider_id, 0, 0, amount_micros
                  FROM provider_withdrawals WHERE status IN ('held', 'review', 'processing')
               ) r
         WHERE %(ids)s::text[] IS NULL OR provider_id = ANY(%(ids)s::text[])
         GROUP BY provider_id
    )
    SELECT COALESCE(r.provider_id, l.provider_id) AS provider_id,
           COALESCE(r.available_micros, 0)::bigint AS r_available_micros,
           COALESCE(l.available_micros, 0)::bigint AS l_available_micros,
           COALESCE(r.held_micros, 0)::bigint AS r_held_micros,
           COALESCE(l.held_micros, 0)::bigint AS l_held_micros,
           COALESCE(r.withdrawing_micros, 0)::bigint AS r_withdrawing_micros,
           COALESCE(l.withdrawing_micros, 0)::bigint AS l_withdrawing_micros
      FROM rows r
      FULL JOIN ledger l ON l.provider_id = r.provider_id
     WHERE COALESCE(r.available_micros, 0) <> COALESCE(l.available_micros, 0)
        OR COALESCE(r.held_micros, 0) <> COALESCE(l.held_micros, 0)
        OR COALESCE(r.withdrawing_micros, 0) <> COALESCE(l.withdrawing_micros, 0)
     ORDER BY 1
     LIMIT %(limit)s
"""

_CHECKS = (
    (FINDING_CACHE_NOT_POSTINGS, _CACHE_NOT_POSTINGS_SQL, "c", "the balance row"),
    (FINDING_LEDGER_NOT_ROWS, _LEDGER_NOT_ROWS_SQL, "r", "the payout rows"),
)


@dataclass
class ProviderBalanceReconcileResult:
    opened: list[str] = field(default_factory=list)
    resolved: int = 0
    disagreeing: dict[str, int] = field(default_factory=dict)
    truncated: bool = False


def _disagreeing(conn: Connection, statement: str, *, ids, limit: int) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(statement, {"ids": ids, "limit": limit}).fetchall()


def _side(row: dict, side: str) -> dict[str, int]:
    return {column: int(row[f"{side}_{column}"]) for column, _ in _COLUMNS}


def _summary(row: dict, side: str, label: str) -> str:
    other, ledger = _side(row, side), _side(row, "l")
    return "; ".join(
        f"{column}: {label} say {other[column]} micros, the ledger {ledger[column]} "
        f"({other[column] - ledger[column]:+d})"
        for column in other
        if other[column] != ledger[column]
    )


def reconcile_provider_balances(
    conn: Connection, *, limit: int = DEFAULT_REPORT_LIMIT
) -> ProviderBalanceReconcileResult:
    """Record each host whose balances disagree; resolve the findings that agree again.

    Reads the platform ledger, ``provider_balances`` and the payout rows; writes
    only ``reconciliation_findings``.
    """

    limit = max(1, int(limit))
    result = ProviderBalanceReconcileResult()
    for finding_type, statement, side, label in _CHECKS:
        rows = _disagreeing(conn, statement, ids=None, limit=limit)
        result.disagreeing[finding_type] = len(rows)
        result.truncated = result.truncated or len(rows) >= limit
        for row in rows:
            provider_id = str(row["provider_id"])
            opened = _open_finding(
                conn,
                resource_type=RESOURCE_TYPE,
                resource_id=provider_id,
                tenant_id=provider_id,
                finding_type=finding_type,
                severity="error",
                summary=_summary(row, side, label),
                desired=_side(row, "l"),
                observed=_side(row, side),
            )
            if opened:
                result.opened.append(opened)

        with conn.cursor(row_factory=dict_row) as cur:
            open_findings = cur.execute(
                """
                SELECT finding_id, resource_id FROM reconciliation_findings
                 WHERE resource_type = %s AND finding_type = %s AND resolved_at IS NULL
                """,
                (RESOURCE_TYPE, finding_type),
            ).fetchall()
        if not open_findings:
            continue
        ids = sorted({str(row["resource_id"]) for row in open_findings})
        still = {
            str(row["provider_id"])
            for row in _disagreeing(conn, statement, ids=ids, limit=len(ids))
        }
        for row in open_findings:
            if str(row["resource_id"]) in still:
                continue
            conn.execute(
                "UPDATE reconciliation_findings SET resolved_at = clock_timestamp() "
                "WHERE finding_id = %s",
                (row["finding_id"],),
            )
            result.resolved += 1
    return result


def reconcile_provider_balances_task() -> None:
    """Durable ``scheduled_tasks`` entry point (one replica per interval)."""

    from db import pg_transaction

    with pg_transaction() as conn:
        result = reconcile_provider_balances(conn)
    if result.opened or result.resolved or result.truncated:
        log.warning(
            "provider balance reconcile: disagreeing=%s opened=%d resolved=%d truncated=%s",
            result.disagreeing,
            len(result.opened),
            result.resolved,
            result.truncated,
        )
