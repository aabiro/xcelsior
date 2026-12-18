"""Migration 220 carries every host's money into the ledger, or refuses and changes nothing.

The conversion replays the payout rows (each earning a host has, each
deduction, each withdrawal that was not cancelled and its payment) into the
platform ledger in the transaction that creates it, and refuses if the replay
and the rows disagree about any host, or if a per-job settlement is still
unpaid on a rail this revision deletes. Driven on a throwaway database through
the shipped Alembic path: rows written at 219, upgraded, read back, downgraded
and upgraded again.
"""

from __future__ import annotations

import psycopg
import pytest
from psycopg.rows import dict_row

from tests.test_from_empty_bootstrap import empty_db  # noqa: F401
from tests.test_migration_from_production_snapshot import _alembic

P1, P2, P3, P4 = "prov-220-kept", "prov-220-drifted", "prov-220-per-job", "prov-220-wise"
PAUSED = ["provider_payout_cycle", "provider_auto_withdraw"]


class _Rows:
    def __init__(self, conn):
        self.conn = conn
        self.n = 0

    def split(
        self,
        provider: str,
        share: int,
        *,
        status: str = "queued",
        rail: str = "balance",
        withdrawal: int | None = None,
        subsidy: int = 0,
    ) -> int:
        self.n += 1
        # The renter paid the host's share and the platform's fee; a subsidy
        # is the part of an earning above what the renter paid.
        platform = 0 if subsidy else share // 4
        total = share + platform
        return self.conn.execute(
            """
            INSERT INTO payout_splits (
                job_id, provider_id, tenant_id, currency, source_total_micros, total_micros,
                provider_share_micros, platform_share_micros, platform_subsidy_micros,
                payment_rail, settlement_status, withdrawal_id)
            VALUES (%s, %s, %s, 'CAD', %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                f"job-220-{self.n}",
                provider,
                provider,
                total - subsidy,
                total,
                share,
                platform,
                subsidy,
                rail,
                status,
                withdrawal,
            ),
        ).fetchone()["id"]

    def withdrawal(
        self, provider: str, earnings: int, *, adjustments: int = 0, status: str, rail="stripe"
    ) -> int:
        self.n += 1
        return self.conn.execute(
            """
            INSERT INTO provider_withdrawals (
                tenant_id, provider_id, rail, amount_micros, earnings_micros, adjustments_micros,
                split_count, status, requested_by, idempotency_key, paid_at)
            VALUES (%s, %s, %s, %s, %s, %s, 1, %s, 'host', %s,
                    CASE WHEN %s = 'paid' THEN clock_timestamp() END)
            RETURNING id
            """,
            (
                provider,
                provider,
                rail,
                earnings + adjustments,
                earnings,
                adjustments,
                status,
                f"withdrawal-220-{self.n}",
                status,
            ),
        ).fetchone()["id"]

    def deduction(self, provider: str, owed: int, *, withdrawal: int | None = None) -> int:
        self.n += 1
        return self.conn.execute(
            """
            INSERT INTO provider_balance_adjustments (
                tenant_id, provider_id, amount_micros, reason, created_by, idempotency_key,
                withdrawal_id)
            VALUES (%s, %s, %s, 'dispute', 'admin', %s, %s)
            RETURNING id
            """,
            (provider, provider, -owed, f"deduction-220-{self.n}", withdrawal),
        ).fetchone()["id"]


def _upgrade_refused(dsn: str) -> str:
    result = _alembic(dsn, "upgrade", "220", check=False)
    assert result.returncode != 0, result.stdout
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT version_num FROM alembic_version").fetchone() == ("219",)
        for table in ("platform_ledger_transactions", "provider_balances"):
            assert conn.execute("SELECT to_regclass(%s)", (table,)).fetchone() == (None,)
    return result.stdout + result.stderr


def _balances(conn) -> dict[str, tuple[int, int, int]]:
    return {
        row["provider_id"]: (
            row["available_micros"],
            row["held_micros"],
            row["withdrawing_micros"],
        )
        for row in conn.execute("SELECT * FROM provider_balances").fetchall()
    }


def _movements(conn, provider: str) -> dict[str, dict]:
    rows = conn.execute(
        """
        SELECT t.idempotency_key, t.tx_type, t.amount_micros, p.account, p.amount_micros AS line
          FROM platform_ledger_transactions t JOIN platform_ledger_postings p USING (tx_id)
         WHERE t.provider_id = %s
        """,
        (provider,),
    ).fetchall()
    movements: dict[str, dict] = {}
    for row in rows:
        tx = movements.setdefault(
            row["idempotency_key"],
            {"tx_type": row["tx_type"], "amount": row["amount_micros"], "lines": {}},
        )
        tx["lines"][row["account"]] = row["line"]
    return movements


def test_host_money_is_carried_into_the_ledger_once_and_only_when_the_rows_agree(
    empty_db,  # noqa: F811
):
    _alembic(empty_db, "upgrade", "219")
    with psycopg.connect(empty_db, autocommit=True, row_factory=dict_row) as conn:
        rows = _Rows(conn)
        conn.execute(
            "INSERT INTO scheduled_tasks (task_name, enabled, interval_seconds) "
            "VALUES ('provider_settlement_daily', TRUE, 86400), "
            "('provider_payout_cycle', TRUE, 600), ('provider_auto_withdraw', TRUE, 3600), "
            "('wise_payout_cycle', TRUE, 120)"
        )
        # P1: withdrawable (part of it paid for by the platform), held, forfeited,
        # paid out, in an open withdrawal with a deduction it nets, a deduction
        # still owed, and a withdrawal cancelled before.
        e1 = rows.split(P1, 10_000_000, subsidy=1_000_000)
        e2 = rows.split(P1, 2_000_000, status="manual_review")
        rows.split(P1, 3_000_000, status="superseded")
        w1 = rows.withdrawal(P1, 5_000_000, status="paid")
        e4 = rows.split(P1, 5_000_000, status="paid", withdrawal=w1)
        w2 = rows.withdrawal(P1, 6_000_000, adjustments=-2_000_000, status="processing")
        e6 = rows.split(P1, 6_000_000, status="pending", withdrawal=w2)
        d1 = rows.deduction(P1, 2_000_000, withdrawal=w2)
        d2 = rows.deduction(P1, 1_000_000)
        w3 = rows.withdrawal(P1, 1_000_000, status="cancelled")
        # P2: a withdrawal for more than the rows it took.
        w4 = rows.withdrawal(P2, 3_000_000, status="processing")
        rows.split(P2, 2_000_000, status="pending", withdrawal=w4)
        # P3: a per-job Stripe settlement nobody will pay after 220.
        unpaid = rows.split(P3, 4_000_000, status="pending", rail="stripe")
        # P4: a Wise withdrawal whose rows Wise has not batched yet.
        w5 = rows.withdrawal(P4, 3_000_000, status="processing", rail="wise")
        rows.split(P4, 3_000_000, status="queued", rail="wise", withdrawal=w5)
        splits_before = conn.execute("SELECT COUNT(*) AS n FROM payout_splits").fetchone()["n"]

    refused = _upgrade_refused(empty_db)
    assert "migration 220 refused: 1 payout_splits rows wait on a per-job Stripe" in refused

    with psycopg.connect(empty_db, autocommit=True) as conn:
        conn.execute(
            "UPDATE payout_splits SET settlement_status = 'superseded' WHERE id = %s", (unpaid,)
        )
    refused = _upgrade_refused(empty_db)
    assert f"provider {P2}'s rows say available 0, held 0, withdrawing 3000000" in refused
    assert "replaying them gives -1000000, 0, 3000000" in refused

    with psycopg.connect(empty_db, autocommit=True) as conn:
        conn.execute(
            "UPDATE provider_withdrawals SET amount_micros = 2000000, earnings_micros = 2000000 "
            "WHERE id = %s",
            (w4,),
        )
    _alembic(empty_db, "upgrade", "220")

    expected = {
        P1: (9_000_000, 2_000_000, 4_000_000),
        P2: (0, 0, 2_000_000),
        P4: (0, 0, 3_000_000),
    }
    with psycopg.connect(empty_db, autocommit=True, row_factory=dict_row) as conn:
        assert _balances(conn) == expected  # P3 had nothing owed: no balance row
        kept = _movements(conn, P1)
        assert set(kept) == {
            f"host-earning:split:{e1}",
            f"host-earning:split:{e2}",
            f"host-earning:split:{e4}",
            f"host-earning:split:{e6}",
            f"host-deduction:adjustment:{d1}",
            f"host-deduction:adjustment:{d2}",
            f"withdrawal:{w1}",
            f"withdrawal-paid:{w1}",
            f"withdrawal:{w2}",
        }
        assert f"withdrawal:{w3}" not in kept
        for tx in kept.values():
            assert sum(tx["lines"].values()) == 0, tx
        assert kept[f"host-earning:split:{e1}"]["lines"] == {
            "host_available": 10_000_000,
            "usage_revenue": -9_000_000,
            "platform_promotions": -1_000_000,
        }
        assert kept[f"host-earning:split:{e2}"]["lines"] == {
            "host_held": 2_000_000,
            "usage_revenue": -2_000_000,
        }
        assert kept[f"withdrawal-paid:{w1}"] == {
            "tx_type": "withdrawal_paid",
            "amount": -5_000_000,
            "lines": {"host_withdrawing": -5_000_000, "payout_clearing": 5_000_000},
        }
        # The retired task stays off; the running release's host money tasks
        # wait for the new worker to switch them back on; the rest run on.
        enabled = {
            row["task_name"]: row["enabled"]
            for row in conn.execute(
                "SELECT task_name, enabled FROM scheduled_tasks WHERE task_name = ANY(%s)",
                (["provider_settlement_daily", *PAUSED, "wise_payout_cycle"],),
            ).fetchall()
        }
        assert enabled == {
            "provider_settlement_daily": False,
            "provider_payout_cycle": False,
            "provider_auto_withdraw": False,
            "wise_payout_cycle": True,
        }
        assert (
            conn.execute("SELECT COUNT(*) AS n FROM payout_splits").fetchone()["n"] == splits_before
        )

        # What the running code reads agrees with what the conversion wrote.
        from control_plane.provider_balance_reconcile import (
            FINDING_CACHE_NOT_POSTINGS,
            FINDING_LEDGER_NOT_ROWS,
            reconcile_provider_balances,
        )

        swept = reconcile_provider_balances(conn, limit=100)
        assert swept.disagreeing == {FINDING_CACHE_NOT_POSTINGS: 0, FINDING_LEDGER_NOT_ROWS: 0}

        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="append-only"):
            conn.execute(
                "UPDATE platform_ledger_postings SET amount_micros = 1 WHERE account = 'host_held'"
            )

    _alembic(empty_db, "downgrade", "219")
    with psycopg.connect(empty_db, autocommit=True) as conn:
        for name in (
            "platform_ledger_transactions",
            "platform_ledger_postings",
            "provider_balances",
        ):
            assert conn.execute("SELECT to_regclass(%s)", (name,)).fetchone() == (None,)
        assert conn.execute(
            "SELECT to_regprocedure('platform_ledger_transaction_must_balance()')"
        ).fetchone() == (None,)
        assert conn.execute("SELECT to_regprocedure('ledger_append_only()')").fetchone() != (
            None,
        )  # the customer ledger's, from 202, stays

    _alembic(empty_db, "upgrade", "220")
    with psycopg.connect(empty_db, row_factory=dict_row) as conn:
        assert _balances(conn) == expected
