"""Credits require exact historical evidence and preserve source financial rows."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import pathlib
import time
import uuid

import pytest
from psycopg.errors import InsufficientPrivilege

import double_entry
from db import _get_pg_pool
from control_plane.financial_history import apply_cluster, qualify_cluster
from tests.test_db_role_workflows import restricted_logins  # noqa: F401
from tests.test_db_service_roles import provisioned_roles  # noqa: F401
from tests.test_from_empty_bootstrap import empty_db  # noqa: F401
from tests._ledger import charge, fund, ledger_sum, unique_customer
from tests._parallel_db import POSTGRES_ROLES_GROUP

pytestmark = pytest.mark.xdist_group(POSTGRES_ROLES_GROUP)

CHARGE_MICROS = 100


@pytest.fixture
def duplicate_cluster():
    """Three charged volume cycles for one tick of one job, each debited once.

    The wallet is funded with a card deposit and every debit is a ledger
    charge, written by the same writer the billing loop uses. Ledger rows are
    append-only and the ids are fresh, so only the cycle and receipt rows go.
    """
    owner, job = unique_customer("historical"), "historical-" + uuid.uuid4().hex
    start = time.time() - 10000
    with _get_pg_pool().connection() as conn:
        fund(conn, owner, 1_000_000, kind="paid", now=start - 100)
        for index in range(3):
            end = start + 62 + index * 0.02
            conn.execute(
                """INSERT INTO billing_cycles(cycle_id,job_id,customer_id,host_id,resource_type,period_start,period_end,duration_seconds,rate_per_hour,amount_micros,status,created_at)
                VALUES(%s,%s,%s,'','volume',%s,%s,%s,0.004795,%s,'charged',%s)""",
                (job + str(index), job, owner, start, end, end - start, CHARGE_MICROS, end),
            )
            charge(conn, owner, CHARGE_MICROS, job_id=job, now=end + 0.2)
    try:
        yield owner, job, start
    finally:
        with _get_pg_pool().connection() as conn:
            conn.execute("DELETE FROM billing_history_dispositions WHERE job_id=%s", (job,))
            conn.execute("DELETE FROM billing_cycles WHERE job_id=%s", (job,))


def source_rows(conn, job):
    return (
        conn.execute(
            "SELECT to_jsonb(b) FROM billing_cycles b WHERE job_id=%s ORDER BY cycle_id", (job,)
        ).fetchall(),
        conn.execute(
            "SELECT to_jsonb(t) FROM ledger_transactions t WHERE job_id=%s AND tx_type='charge' ORDER BY tx_id",
            (job,),
        ).fetchall(),
    )


def test_credit_is_atomic_idempotent_and_preserves_source(duplicate_cluster):
    owner, job, start = duplicate_cluster
    with _get_pg_pool().connection() as conn:
        before = source_rows(conn, job)
        plan = qualify_cluster(conn, job, start)
        # The actual CLI round-trips the qualified private plan through JSON.
        plan = json.loads(json.dumps(plan))
        assert plan["credit_micros"] == 200
        result = apply_cluster(conn, plan, max_credit_micros=200)
        assert not result["replayed"]
    with _get_pg_pool().connection() as conn:
        assert apply_cluster(conn, plan, max_credit_micros=200)["replayed"]
        assert source_rows(conn, job) == before
        # The two duplicate debits come back to the card credit they were spent from.
        assert conn.execute(
            "SELECT balance_micros,paid_credit_micros,total_refunded_micros FROM wallets WHERE customer_id=%s",
            (owner,),
        ).fetchone() == (999900, 999900, 200)
        assert ledger_sum(conn, owner) == 999900
        assert ledger_sum(conn, owner, tx_type="refund", job_id=job) == 200


def test_failed_receipt_rolls_back_credit(duplicate_cluster):
    owner, job, start = duplicate_cluster
    with _get_pg_pool().connection() as conn:
        plan = qualify_cluster(conn, job, start)
        before = conn.execute(
            "SELECT balance_micros FROM wallets WHERE customer_id=%s", (owner,)
        ).fetchone()
        conn.execute("SAVEPOINT before_credit")
        apply_cluster(conn, plan, max_credit_micros=200)
        conn.execute("ROLLBACK TO SAVEPOINT before_credit")
        assert (
            conn.execute(
                "SELECT balance_micros FROM wallets WHERE customer_id=%s", (owner,)
            ).fetchone()
            == before
        )
        assert conn.execute(
            "SELECT count(*) FROM billing_history_dispositions WHERE job_id=%s", (job,)
        ).fetchone() == (0,)


def test_concurrent_disposition_credits_once(duplicate_cluster):
    _, job, start = duplicate_cluster
    with _get_pg_pool().connection() as conn:
        plan = qualify_cluster(conn, job, start)

    def apply(_):
        with _get_pg_pool().connection() as conn:
            return apply_cluster(conn, plan, max_credit_micros=200)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(apply, range(2)))
    assert sum(not row["replayed"] for row in results) == 1


def _a_further_debit_inside_the_tick(conn, owner, job, start):
    charge(conn, owner, CHARGE_MICROS, job_id=job, now=start + 62.5)


def _a_refund_already_on_the_job(conn, owner, job, start):
    double_entry.post_refund(
        conn, owner, CHARGE_MICROS, job_id=job, description="Earlier job refund"
    )


def _a_cycle_amount_changed(conn, owner, job, start):
    conn.execute("UPDATE billing_cycles SET amount_micros=200 WHERE cycle_id=%s", (job + "1",))


def _a_cycle_end_moved(conn, owner, job, start):
    conn.execute(
        "UPDATE billing_cycles SET period_end=period_end+60 WHERE cycle_id=%s", (job + "1",)
    )


@pytest.mark.parametrize(
    "change",
    [
        _a_further_debit_inside_the_tick,
        _a_refund_already_on_the_job,
        _a_cycle_amount_changed,
        _a_cycle_end_moved,
    ],
)
def test_ambiguous_or_changed_evidence_never_credits(duplicate_cluster, change):
    owner, job, start = duplicate_cluster
    with _get_pg_pool().connection() as conn:
        plan = qualify_cluster(conn, job, start)
        change(conn, owner, job, start)
        with pytest.raises(ValueError):
            apply_cluster(conn, plan, max_credit_micros=200)
        assert conn.execute(
            "SELECT count(*) FROM billing_history_dispositions WHERE job_id=%s", (job,)
        ).fetchone() == (0,)
        assert ledger_sum(conn, owner, tx_type="refund", job_id=job) == (
            CHARGE_MICROS if change is _a_refund_already_on_the_job else 0
        )


def test_credit_budget_cannot_be_exceeded(duplicate_cluster):
    _, job, start = duplicate_cluster
    with _get_pg_pool().connection() as conn:
        with pytest.raises(ValueError, match="budget"):
            apply_cluster(conn, qualify_cluster(conn, job, start), max_credit_micros=199)


def test_runtime_cannot_rewrite_disposition_receipts(restricted_logins):
    import psycopg

    for dsn in restricted_logins.values():
        with psycopg.connect(dsn) as conn:
            with pytest.raises(InsufficientPrivilege):
                conn.execute("DELETE FROM billing_history_dispositions")


def test_the_receipt_table_round_trips_while_it_holds_no_receipt(empty_db):
    import psycopg
    from tests.test_migration_from_production_snapshot import _alembic

    _alembic(empty_db, "upgrade", "137")
    _alembic(empty_db, "upgrade", "138")
    _alembic(empty_db, "downgrade", "137")
    _alembic(empty_db, "upgrade", "138")
    with psycopg.connect(empty_db) as conn:
        assert conn.execute("SELECT count(*) FROM billing_history_dispositions").fetchone() == (0,)


def _migration(name):
    path = pathlib.Path(__file__).resolve().parent.parent / "api/migrations/versions" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_receipt_table_is_kept_while_it_holds_a_receipt_for_a_ledger_credit(empty_db):
    """Migration 138's downgrade refuses to drop a retained receipt, as the ledger keeps it."""
    import psycopg
    from sqlalchemy import create_engine
    from tests.test_migration_from_production_snapshot import _alembic

    _alembic(empty_db, "upgrade", "head")
    owner, job = "history-migration", "historic-volume"
    with psycopg.connect(empty_db) as conn:
        conn.execute("INSERT INTO wallets(customer_id) VALUES(%s)", (owner,))
        double_entry.post_deposit(
            conn,
            owner,
            CHARGE_MICROS,
            description="Card deposit",
            idempotency_key="stripe:history-migration",
        )
        double_entry.post_charge(conn, owner, CHARGE_MICROS, description="Volume tick", job_id=job)
        refund = double_entry.post_refund(
            conn,
            owner,
            CHARGE_MICROS,
            job_id=job,
            description="Qualified duplicate historical volume interval",
            tx_id="TX-history-migration",
        )
        conn.execute(
            """INSERT INTO billing_history_dispositions(disposition_key,tenant_id,job_id,policy_version,disposition,evidence,evidence_sha256,credit_micros,credit_tx_id,created_by)
            VALUES('test',%s,%s,'volume_overlap/v1','credited_duplicate_interval','{}',repeat('a',64),%s,%s,current_user)""",
            (owner, job, CHARGE_MICROS, refund.tx_id),
        )

    engine = create_engine(empty_db.replace("postgresql://", "postgresql+psycopg://", 1))
    try:
        with engine.connect() as conn:
            with pytest.raises(RuntimeError, match="retain financial disposition evidence"):
                _migration("138_billing_history_dispositions.py")._contract(conn)
            conn.rollback()
    finally:
        engine.dispose()
    with psycopg.connect(empty_db) as conn:
        assert conn.execute("SELECT credit_tx_id FROM billing_history_dispositions").fetchall() == [
            ("TX-history-migration",)
        ]
