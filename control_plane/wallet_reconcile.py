"""A wallet's balance is the sum of its ledger rows, to the micro.

Every path that moves ``wallets.balance_micros`` writes the matching
``wallet_transactions`` row in the same transaction (a deposit, a credit, a
charge, a refund, a wallet reset that deletes both). So for every customer:

    wallets.balance_micros == SUM(wallet_transactions.amount_micros)

Nothing checked that. A path that moved the balance without its row, or wrote
a row without moving the balance, would leave a customer able to spend money
they never paid, or unable to spend money they did, and no test or sweep would
notice. This sweep compares the two for every wallet in one statement, so it
sees one consistent snapshot: a charge committing mid-sweep is either wholly
counted or wholly not.

**Findings are recorded, never repaired** (Track B B0.3 rule 17). Which side is
wrong is a person's decision; rewriting a balance from here would be a second,
untested money path. A finding resolves itself once the two agree again.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

from psycopg import Connection
from psycopg.rows import dict_row

from control_plane.reconcile import _open_finding

log = logging.getLogger("xcelsior.control_plane.wallet_reconcile")

RESOURCE_TYPE = "wallet"
FINDING_BALANCE_NOT_LEDGER_SUM = "wallet_balance_not_ledger_sum"

#: The most disagreeing wallets one sweep records. A bound keeps one sweep's
#: transaction short if something went badly wrong across many wallets; the
#: next sweep records the rest.
DEFAULT_REPORT_LIMIT = int(os.environ.get("XCELSIOR_WALLET_RECONCILE_LIMIT", "500"))

#: Every customer whose balance and ledger disagree, or who has ledger rows and
#: no wallet. ``%(ids)s`` narrows the comparison to given customers, or is NULL
#: for all of them. One statement, so one snapshot.
_DISAGREEING_SQL = """
    WITH ledger AS (
        SELECT customer_id,
               SUM(amount_micros)::bigint AS ledger_micros,
               COUNT(*)::bigint AS ledger_rows
          FROM wallet_transactions
         WHERE %(ids)s::text[] IS NULL OR customer_id = ANY(%(ids)s::text[])
         GROUP BY customer_id
    ), balances AS (
        SELECT customer_id, balance_micros
          FROM wallets
         WHERE %(ids)s::text[] IS NULL OR customer_id = ANY(%(ids)s::text[])
    )
    SELECT COALESCE(b.customer_id, l.customer_id) AS customer_id,
           b.customer_id IS NOT NULL AS has_wallet,
           COALESCE(b.balance_micros, 0)::bigint AS balance_micros,
           COALESCE(l.ledger_micros, 0)::bigint AS ledger_micros,
           COALESCE(l.ledger_rows, 0)::bigint AS ledger_rows
      FROM balances b
      FULL JOIN ledger l ON l.customer_id = b.customer_id
     WHERE b.customer_id IS NULL
        OR COALESCE(b.balance_micros, 0) <> COALESCE(l.ledger_micros, 0)
     ORDER BY 1
     LIMIT %(limit)s
"""


@dataclass
class WalletReconcileResult:
    opened: list[str] = field(default_factory=list)
    resolved: int = 0
    disagreeing: int = 0
    truncated: bool = False


def _disagreeing(conn: Connection, *, ids: list[str] | None, limit: int) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(_DISAGREEING_SQL, {"ids": ids, "limit": limit}).fetchall()


def _summary(row: dict) -> str:
    if not row["has_wallet"]:
        return (
            f"{row['ledger_rows']} ledger rows summing to {row['ledger_micros']} micros "
            "belong to a customer with no wallet"
        )
    difference = int(row["balance_micros"]) - int(row["ledger_micros"])
    return (
        f"balance is {row['balance_micros']} micros but its ledger rows sum to "
        f"{row['ledger_micros']} micros ({difference:+d} micros)"
    )


def reconcile_wallet_balances(
    conn: Connection, *, limit: int = DEFAULT_REPORT_LIMIT
) -> WalletReconcileResult:
    """Record each wallet whose balance is not its ledger sum; resolve ones that agree again.

    Reads ``wallets`` and ``wallet_transactions``; writes only
    ``reconciliation_findings``.
    """

    limit = max(1, int(limit))
    result = WalletReconcileResult()
    rows = _disagreeing(conn, ids=None, limit=limit)
    result.disagreeing = len(rows)
    result.truncated = len(rows) >= limit
    for row in rows:
        customer_id = str(row["customer_id"])
        opened = _open_finding(
            conn,
            resource_type=RESOURCE_TYPE,
            resource_id=customer_id,
            tenant_id=customer_id,
            finding_type=FINDING_BALANCE_NOT_LEDGER_SUM,
            severity="error",
            summary=_summary(row),
            desired={"balance_micros": int(row["ledger_micros"])},
            observed={
                "has_wallet": bool(row["has_wallet"]),
                "balance_micros": int(row["balance_micros"]),
                "ledger_micros": int(row["ledger_micros"]),
                "ledger_rows": int(row["ledger_rows"]),
            },
        )
        if opened:
            result.opened.append(opened)

    # A finding resolves only when its own wallet is checked again and agrees.
    # Absence from a truncated sweep proves nothing, so the open ones are
    # checked by id rather than inferred from the sweep above.
    with conn.cursor(row_factory=dict_row) as cur:
        open_findings = cur.execute(
            """
            SELECT finding_id, resource_id FROM reconciliation_findings
             WHERE resource_type = %s AND finding_type = %s AND resolved_at IS NULL
            """,
            (RESOURCE_TYPE, FINDING_BALANCE_NOT_LEDGER_SUM),
        ).fetchall()
    if open_findings:
        ids = sorted({str(row["resource_id"]) for row in open_findings})
        still = {str(row["customer_id"]) for row in _disagreeing(conn, ids=ids, limit=len(ids))}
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


def reconcile_wallet_balances_task() -> None:
    """Durable ``scheduled_tasks`` entry point (one replica per interval)."""

    from db import pg_transaction

    with pg_transaction() as conn:
        result = reconcile_wallet_balances(conn)
    if result.opened or result.resolved or result.truncated:
        log.warning(
            "wallet reconcile: disagreeing=%d opened=%d resolved=%d truncated=%s",
            result.disagreeing,
            len(result.opened),
            result.resolved,
            result.truncated,
        )
