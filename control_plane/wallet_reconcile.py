"""Each of a wallet's credit balances is the sum of its ledger postings, to the micro.

A wallet holds three balances, one per credit kind (``paid_credit_micros``,
``platform_credit_micros``, ``unfunded_credit_micros``), and ``balance_micros``
is generated from their sum. The only writer of those columns is
``billing/double_entry.py``, which changes them in the same transaction as the
ledger transaction and postings that move them. So for every customer and kind:

    wallets.<kind column> == SUM(ledger_postings.amount_micros)
                             over that customer's postings to that kind's account

The database already refuses an unbalanced transaction and any change to a
posted one. What it cannot refuse is a statement that updates a kind column by
hand. This sweep would see one: it compares every wallet's columns with its
postings in one statement, so it reads one consistent snapshot, and a charge
committing mid-sweep is either wholly counted or wholly not.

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
from double_entry import KIND_COLUMNS

log = logging.getLogger("xcelsior.control_plane.wallet_reconcile")

RESOURCE_TYPE = "wallet"
FINDING_KINDS_NOT_POSTINGS = "wallet_kinds_not_ledger_postings"

#: The most disagreeing wallets one sweep records. A bound keeps one sweep's
#: transaction short if something went badly wrong across many wallets; the
#: next sweep records the rest. An empty setting takes the default.
DEFAULT_REPORT_LIMIT = int(os.environ.get("XCELSIOR_WALLET_RECONCILE_LIMIT", "").strip() or 500)

#: The wallet's kind columns, in a fixed order, each with its ledger account.
#: The statement below spells them out; this fails at import if they drift.
_KINDS = (
    ("paid_credit_micros", "customer_paid"),
    ("platform_credit_micros", "customer_platform"),
    ("unfunded_credit_micros", "customer_unfunded"),
)
if sorted(_KINDS) != sorted((column, account) for account, column in KIND_COLUMNS.items()):
    raise RuntimeError("wallet_reconcile names other credit kinds than double_entry.KIND_COLUMNS")

#: Every wallet whose kind columns disagree with its postings. ``%(ids)s``
#: narrows the comparison to given customers, or is NULL for all of them. One
#: statement, so one snapshot. Every ledger transaction belongs to a wallet
#: (a foreign key), so scanning the wallets finds every disagreement.
_DISAGREEING_SQL = """
    WITH ledger AS (
        SELECT t.customer_id,
               SUM(p.amount_micros) FILTER (WHERE p.account = 'customer_paid')::bigint
                   AS paid_credit_micros,
               SUM(p.amount_micros) FILTER (WHERE p.account = 'customer_platform')::bigint
                   AS platform_credit_micros,
               SUM(p.amount_micros) FILTER (WHERE p.account = 'customer_unfunded')::bigint
                   AS unfunded_credit_micros
          FROM ledger_transactions t
          JOIN ledger_postings p ON p.tx_id = t.tx_id
         WHERE p.account IN ('customer_paid', 'customer_platform', 'customer_unfunded')
           AND (%(ids)s::text[] IS NULL OR t.customer_id = ANY(%(ids)s::text[]))
         GROUP BY t.customer_id
    )
    SELECT w.customer_id,
           w.paid_credit_micros AS w_paid_credit_micros,
           COALESCE(l.paid_credit_micros, 0)::bigint AS l_paid_credit_micros,
           w.platform_credit_micros AS w_platform_credit_micros,
           COALESCE(l.platform_credit_micros, 0)::bigint AS l_platform_credit_micros,
           w.unfunded_credit_micros AS w_unfunded_credit_micros,
           COALESCE(l.unfunded_credit_micros, 0)::bigint AS l_unfunded_credit_micros
      FROM wallets w
      LEFT JOIN ledger l ON l.customer_id = w.customer_id
     WHERE (%(ids)s::text[] IS NULL OR w.customer_id = ANY(%(ids)s::text[]))
       AND (w.paid_credit_micros <> COALESCE(l.paid_credit_micros, 0)
            OR w.platform_credit_micros <> COALESCE(l.platform_credit_micros, 0)
            OR w.unfunded_credit_micros <> COALESCE(l.unfunded_credit_micros, 0))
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


def _kinds(row: dict, side: str) -> dict[str, int]:
    return {column: int(row[f"{side}_{column}"]) for column, _ in _KINDS}


def _summary(row: dict) -> str:
    wallet, ledger = _kinds(row, "w"), _kinds(row, "l")
    return "; ".join(
        f"{column} is {wallet[column]} micros but its postings sum to {ledger[column]} "
        f"({wallet[column] - ledger[column]:+d})"
        for column in wallet
        if wallet[column] != ledger[column]
    )


def reconcile_wallet_balances(
    conn: Connection, *, limit: int = DEFAULT_REPORT_LIMIT
) -> WalletReconcileResult:
    """Record each wallet whose kind balances are not its postings; resolve ones that agree again.

    Reads ``wallets``, ``ledger_transactions`` and ``ledger_postings``; writes
    only ``reconciliation_findings``.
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
            finding_type=FINDING_KINDS_NOT_POSTINGS,
            severity="error",
            summary=_summary(row),
            desired=_kinds(row, "l"),
            observed=_kinds(row, "w"),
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
            (RESOURCE_TYPE, FINDING_KINDS_NOT_POSTINGS),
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
