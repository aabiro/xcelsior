"""A host's money is kept in the platform ledger: every movement balances, and the rows agree.

Phase 6's gate (migration 220, ``billing/platform_ledger.py``): every posting
sums to zero, and its lines to the host's accounts are the transaction's
amount; a host's total for a run is its frozen rate times the run's
GPU-seconds, rounded down to the cent once, however the run was split into
passes; a dispute after the money left is owed back and comes off the next
withdrawal. The database refuses a movement that does not balance and any
change to one already written. The sweep that compares the ledger with its
cache and with the payout rows records each disagreement and never repairs it.

Everything is real except Stripe, which is the fake ``tests/test_provider_payouts.py``
pays withdrawals through and a stub that answers what a payment intent cost.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import time
import uuid
from decimal import Decimal

import psycopg
import pytest
from psycopg.rows import dict_row

import card_fees
import double_entry
import platform_ledger
import provider_payouts as payouts
from control_plane import provider_balance_reconcile as sweep
from tests._ledger import open_wallet
from tests.test_provider_payouts import (  # noqa: F401
    _accrue,
    _no_hold,
    _pool,
    _rows,
    _splits,
    provider,
    stripe_fake,
)

CENT = 10_000
HOST_ACCOUNTS = set(platform_ledger.HOST_ACCOUNTS)


def _movements(provider_id: str) -> list[dict]:
    """The host's transactions in the order they were written, each with its lines."""

    rows = _rows(
        """
        SELECT t.tx_id, t.tx_type, t.amount_micros, t.idempotency_key, t.created_at,
               p.account, p.amount_micros AS line
          FROM platform_ledger_transactions t
          JOIN platform_ledger_postings p ON p.tx_id = t.tx_id
         WHERE t.provider_id = %s
         ORDER BY t.created_at, t.tx_id, p.account
        """,
        (provider_id,),
    )
    movements: dict[str, dict] = {}
    for row in rows:
        tx = movements.setdefault(
            row["tx_id"],
            {
                "tx_type": row["tx_type"],
                "amount": int(row["amount_micros"]),
                "key": row["idempotency_key"],
                "lines": {},
            },
        )
        tx["lines"][row["account"]] = int(row["line"])
    return list(movements.values())


def _balanced(provider_id: str) -> dict[str, int]:
    """Assert every movement balances; return the host's balances the lines add up to."""

    held = {account: 0 for account in platform_ledger.HOST_ACCOUNTS}
    for tx in _movements(provider_id):
        lines = tx["lines"]
        assert len(lines) >= 2, tx
        assert sum(lines.values()) == 0, tx
        assert sum(v for k, v in lines.items() if k in HOST_ACCOUNTS) == tx["amount"], tx
        for account in HOST_ACCOUNTS & set(lines):
            held[account] += lines[account]
    with _pool().connection() as conn:
        cached = platform_ledger.balances(conn, provider_id)
    by_column = {platform_ledger.BALANCE_COLUMNS[a]: micros for a, micros in held.items()}
    assert cached == by_column
    return by_column


def _types(provider_id: str) -> list[str]:
    return [tx["tx_type"] for tx in _movements(provider_id)]


# ── Every movement balances ──────────────────────────────────────────


def test_the_database_and_the_ledger_module_name_the_same_movements_and_accounts():
    import importlib.util
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1]
        / "api/migrations/versions/220_host_money_is_kept_in_the_ledger.py"
    )
    spec = importlib.util.spec_from_file_location("migration_220", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    assert migration.TX_TYPES == platform_ledger.TX_TYPES
    assert migration.ACCOUNTS == platform_ledger.ACCOUNTS
    assert migration.HOST_ACCOUNTS == platform_ledger.HOST_ACCOUNTS
    signs = " ".join(migration.CREATE_TRANSACTIONS.split())
    for tx_type, sign in platform_ledger.TX_SIGNS.items():
        clause = {1: "amount_micros > 0", -1: "amount_micros < 0", 0: "amount_micros = 0"}[sign]
        group = signs[: signs.index(clause)].rsplit("(tx_type", 1)[1]
        assert f"'{tx_type}'" in group, (tx_type, clause)


def test_every_movement_of_a_hosts_money_balances_and_moves_its_balance(provider, stripe_fake):
    _no_hold(provider.provider_id)
    paid = provider.job(10_000)  # $100 charged, $85 earned at the fixture's 15%
    released = provider.job(
        1_000, status="failed", phase="failed", failure_code="stuck-no-progress"
    )
    forfeited = provider.job(
        1_000, status="failed", phase="failed", failure_code="stuck-no-progress"
    )
    _accrue(provider)
    assert _balanced(provider.provider_id) == {
        "available_micros": 85_000_000,
        "held_micros": 17_000_000,
        "withdrawing_micros": 0,
    }

    assert payouts.resolve_held_earning(released, pay=True, actor="admin-1") == 1
    assert payouts.resolve_held_earning(forfeited, pay=False, actor="admin-1") == 1
    assert _balanced(provider.provider_id) == {
        "available_micros": 93_500_000,
        "held_micros": 0,
        "withdrawing_micros": 0,
    }

    withdrawal = payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    assert withdrawal["status"] == "paid" and withdrawal["amount_micros"] == 93_500_000
    assert stripe_fake.transfers[0]["amount"] == 9_350
    assert _balanced(provider.provider_id) == {
        "available_micros": 0,
        "held_micros": 0,
        "withdrawing_micros": 0,
    }
    assert _types(provider.provider_id) == [
        "host_earning",
        "host_earning",
        "host_earning",
        "host_release",
        "host_forfeit",
        "withdrawal",
        "withdrawal_paid",
    ]
    keys = {tx["key"] for tx in _movements(provider.provider_id)}
    assert {f"withdrawal:{withdrawal['id']}", f"withdrawal-paid:{withdrawal['id']}"} <= keys
    with _pool().connection() as conn:
        assert platform_ledger.totals(conn, provider.provider_id) == {
            "earned": 93_500_000,  # the forfeited $8.50 earned and was taken back
            "deducted": 0,
            "paid": 93_500_000,
            "earnings": 3,
        }
    balance = payouts.get_balance(provider.provider_id)
    assert (balance["lifetime_micros"], balance["paid_micros"]) == (93_500_000, 93_500_000)
    assert paid in {row["job_id"] for row in _splits(provider.provider_id)}


def test_a_movement_is_posted_once_however_often_it_is_retried(provider):
    provider.job(10_000)
    _accrue(provider)
    [split] = _rows(
        "SELECT id, job_id, attempt_id, provider_id, provider_share_micros, "
        "platform_subsidy_micros FROM payout_splits WHERE provider_id = %s",
        (provider.provider_id,),
    )
    with _pool().connection() as conn:
        again = platform_ledger.post_earning(conn, dict(split), held=False)
        conn.commit()
    assert again is not None and again.dedup is True
    with _pool().connection() as conn, pytest.raises(platform_ledger.IdempotencyConflict):
        platform_ledger.post_earning(
            conn, {**split, "provider_share_micros": split["provider_share_micros"] + 1}, held=False
        )
    assert _types(provider.provider_id) == ["host_earning"]
    assert _balanced(provider.provider_id)["available_micros"] == 85_000_000


def test_the_ledger_module_refuses_a_movement_that_does_not_balance():
    with _pool().connection() as conn:
        for postings, tx_type, provider_id in (
            ({"host_available": -100, "host_recoveries": 50}, "host_deduction", "p-x"),
            ({"host_available": 100}, "host_earning", "p-x"),
            ({"card_fees": -100, "host_available": 100}, "card_fee", None),
            ({"usage_revenue": -100, "payout_clearing": 100}, "host_earning", "p-x"),
            ({"host_available": 100, "usage_revenue": -100}, "host_deduction", "p-x"),
        ):
            with pytest.raises(platform_ledger.PlatformLedgerError):
                platform_ledger.post(
                    conn,
                    tx_type=tx_type,
                    provider_id=provider_id,
                    postings=postings,
                    idempotency_key=f"refused:{uuid.uuid4()}",
                )
        conn.rollback()


def _raw_movement(
    conn, *, amount: int, lines: dict[str, int], tx_type="host_deduction", provider="p"
):
    tx_id = f"PL-test-{uuid.uuid4().hex}"
    conn.execute(
        """
        INSERT INTO platform_ledger_transactions
            (tx_id, tx_type, provider_id, amount_micros, idempotency_key, created_at)
        VALUES (%s, %s, %s, %s, %s, %s)
        """,
        (tx_id, tx_type, provider, amount, f"raw:{tx_id}", time.time()),
    )
    for account, micros in lines.items():
        conn.execute(
            "INSERT INTO platform_ledger_postings (tx_id, account, amount_micros) "
            "VALUES (%s, %s, %s)",
            (tx_id, account, micros),
        )
    return tx_id


@pytest.mark.parametrize(
    "amount, lines, tx_type, provider_id",
    [
        # Lines that do not sum to zero.
        (-100, {"host_available": -100, "host_recoveries": 50}, "host_deduction", "p-raw"),
        # Host lines that are not the amount.
        (-50, {"host_available": -100, "host_recoveries": 100}, "host_deduction", "p-raw"),
        # A fee that names no host posting to a host's account.
        (0, {"card_fees": -100, "host_available": 100}, "card_fee", None),
        # One line.
        (0, {"card_fees": -100}, "card_fee", None),
    ],
)
def test_the_database_refuses_a_movement_that_does_not_balance(amount, lines, tx_type, provider_id):
    with _pool().connection() as conn:
        with pytest.raises(psycopg.errors.CheckViolation, match="does not balance"):
            _raw_movement(conn, amount=amount, lines=lines, tx_type=tx_type, provider=provider_id)
            conn.commit()
        conn.rollback()


def test_the_database_refuses_any_change_to_a_movement_already_written():
    with _pool().connection() as conn:
        tx_id = _raw_movement(
            conn,
            amount=0,
            lines={"card_fees": -100, "payments_clearing": 100},
            tx_type="card_fee",
            provider=None,
        )
        conn.commit()
    for statement in (
        "UPDATE platform_ledger_transactions SET description = 'edited' WHERE tx_id = %(tx)s",
        "DELETE FROM platform_ledger_transactions WHERE tx_id = %(tx)s",
        "UPDATE platform_ledger_postings SET amount_micros = -200 WHERE tx_id = %(tx)s "
        "AND account = 'card_fees'",
        "DELETE FROM platform_ledger_postings WHERE tx_id = %(tx)s",
        "TRUNCATE platform_ledger_postings",
        "TRUNCATE platform_ledger_transactions, platform_ledger_postings",
    ):
        params = {"tx": tx_id} if "%(tx)s" in statement else None
        with _pool().connection() as conn:
            with pytest.raises(psycopg.errors.InsufficientPrivilege, match="append-only"):
                conn.execute(statement, params)
            conn.rollback()
    assert len(_rows("SELECT 1 FROM platform_ledger_postings WHERE tx_id = %s", (tx_id,))) == 2


# ── Withdrawals and disputes ─────────────────────────────────────────


def test_a_cancelled_withdrawal_gives_the_balance_back(provider, stripe_fake):
    provider.job(10_000)
    _accrue(provider)
    first = payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    assert first["status"] == "held"  # the first withdrawal waits seven days
    assert _balanced(provider.provider_id) == {
        "available_micros": 0,
        "held_micros": 0,
        "withdrawing_micros": 85_000_000,
    }

    payouts.cancel_withdrawal(first["id"], actor="p", provider_id=provider.provider_id)
    assert _balanced(provider.provider_id) == {
        "available_micros": 85_000_000,
        "held_micros": 0,
        "withdrawing_micros": 0,
    }
    assert _types(provider.provider_id) == ["host_earning", "withdrawal", "withdrawal_return"]
    assert stripe_fake.transfers == []


def test_a_dispute_after_the_money_left_is_owed_back_from_the_next_withdrawal(
    provider, stripe_fake
):
    _no_hold(provider.provider_id)
    provider.job(10_000)
    _accrue(provider)
    first = payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    assert first["status"] == "paid"

    # The renter disputes the charge after the host was paid: the host owes $20.
    after = payouts.add_deduction(
        provider.provider_id, amount_cad="20", reason="dispute", actor="admin-1"
    )
    assert after["available_micros"] == -20_000_000
    assert _balanced(provider.provider_id)["available_micros"] == -20_000_000
    with pytest.raises(payouts.PayoutError) as refused:
        payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    assert refused.value.reason == "below_minimum"

    provider.job(10_000)
    _accrue(provider)
    second = payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    assert (second["status"], second["earnings_micros"], second["adjustments_micros"]) == (
        "paid",
        85_000_000,
        -20_000_000,
    )
    assert [t["amount"] for t in stripe_fake.transfers] == [8_500, 6_500]
    assert _balanced(provider.provider_id) == {
        "available_micros": 0,
        "held_micros": 0,
        "withdrawing_micros": 0,
    }
    [deduction] = [
        tx for tx in _movements(provider.provider_id) if tx["tx_type"] == "host_deduction"
    ]
    assert deduction["lines"] == {"host_available": -20_000_000, "host_recoveries": 20_000_000}
    with _pool().connection() as conn:
        totals = platform_ledger.totals(conn, provider.provider_id)
    assert totals["earned"] + totals["deducted"] - totals["paid"] == 0


# ── A run's earning is its rate times its seconds, rounded down once ──


def _host_rate(customer_rate: int) -> dict[str, int]:
    from control_plane.attempt_billing import host_rate_micros
    from tests.test_provider_payouts import TAKE_BP

    take = TAKE_BP  # the take the provider fixture's runs are placed at
    return {
        "billed_gpu_count": 1,
        "max_rate_micros": customer_rate,
        "customer_rate_micros": customer_rate,
        "list_rate_micros": customer_rate,
        "host_rate_micros": host_rate_micros(customer_rate, take),
        "payout_topup_micros": 0,
        "take_rate_bp": take,
    }


def _cents(rate: int, seconds: float) -> int:
    return max(1, round(rate * seconds / 3600 / CENT))


@pytest.mark.parametrize(
    "passes",
    [
        (4_904,),
        (37, 1_201, 59, 3_600, 7),
        (7, 7, 7, 7, 4_876),
        (1_000, 1_000, 1_000, 1_000, 904),
    ],
)
def test_a_runs_earning_is_its_rate_times_its_seconds_rounded_down_once(provider, passes):
    """However a run is split into passes, the host's total is the same cents."""

    customer_rate = 1_234_567  # per GPU-hour: no pass lands on a whole cent
    rates = _host_rate(customer_rate)
    job = provider.job(_cents(customer_rate, passes[0]), attempt_rates=rates, gpu_seconds=passes[0])
    payouts.accrue_earnings(job_id=job)
    for seconds in passes[1:]:
        provider.charge(job, _cents(customer_rate, seconds), gpu_seconds=seconds)
        payouts.accrue_earnings(job_id=job)

    exact = Decimal(rates["host_rate_micros"]) * sum(passes) / 3600
    expected = int(exact // CENT) * CENT
    splits = _splits(provider.provider_id)
    assert sum(int(row["provider_share_micros"]) for row in splits) == expected
    assert all(int(row["provider_share_micros"]) % CENT == 0 for row in splits)
    assert sum(int(row["source_total_micros"]) for row in splits) == CENT * sum(
        _cents(customer_rate, s) for s in passes
    )
    earned = [tx for tx in _movements(provider.provider_id) if tx["tx_type"] == "host_earning"]
    assert sum(tx["amount"] for tx in earned) == expected
    assert _balanced(provider.provider_id)["available_micros"] == expected


def test_a_run_that_earns_under_a_cent_is_split_once_and_posts_nothing(provider):
    rates = _host_rate(1_000_000)  # $0.85 an hour to the host: 20 seconds earn 0.47 of a cent
    job = provider.job(_cents(1_000_000, 20), attempt_rates=rates, gpu_seconds=20)
    assert payouts.accrue_earnings(job_id=job) == {"nothing": 1}
    [row] = _splits(provider.provider_id)
    assert (row["settlement_status"], row["settlement_error"], row["provider_share_micros"]) == (
        "superseded",
        "below_one_cent",
        0,
    )
    assert payouts.accrue_earnings(job_id=job) == {}  # the sweep does not come back for it
    assert _movements(provider.provider_id) == []


def test_a_run_from_before_rates_were_frozen_is_refused_and_a_new_run_on_it_earns(provider):
    """The charge x (1 - cut) formula is deleted. A run with no host rate waits for a
    person; once its usage is accrued (here as 220's conversion finds it), a run
    started after it earns its own frozen rate."""

    job = provider.job(10_000, legacy=True)
    assert payouts.accrue_earnings(job_id=job) == {"no_frozen_host_rate": 1}
    assert _splits(provider.provider_id) == []

    with _pool().connection() as conn:
        # What an accrual before 220 wrote for the old run: no attempt, all of
        # it (forfeited here, so it moves no balance either side of 220).
        conn.execute(
            """
            INSERT INTO payout_splits (
                job_id, provider_id, customer_id, tenant_id, currency, source_total_micros,
                total_micros, provider_share_micros, platform_share_micros, payment_rail,
                settlement_status, settlement_key, rail_idempotency_key, platform_cut_bps)
            VALUES (%s, %s, %s, %s, 'CAD', 100000000, 100000000, 85000000, 15000000,
                    'balance', 'superseded', %s, %s, 1500)
            """,
            (
                job,
                provider.provider_id,
                f"customer-pay-{provider.tag}",
                f"customer-pay-{provider.tag}",
                f"provider-job:{job}",
                f"provider-settlement:{job}",
            ),
        )
        conn.commit()
    # The instance starts again: a new attempt, its rate frozen at placement.
    rates = _host_rate(1_200_000)
    provider.charge(job, _cents(1_200_000, 3_600), gpu_seconds=3_600, new_run=True)
    [frozen] = _rows(
        "SELECT host_rate_micros FROM job_attempts WHERE attempt_id = %s", (provider.attempts[job],)
    )
    assert frozen["host_rate_micros"] == rates["host_rate_micros"]
    assert payouts.accrue_earnings(job_id=job) == {"accrued": 1}
    new = [row for row in _splits(provider.provider_id) if row["settlement_status"] == "queued"]
    assert [int(row["provider_share_micros"]) for row in new] == [
        rates["host_rate_micros"] // CENT * CENT
    ]


# ── The sweep: the cache is the ledger, and the ledger is the rows ───


def _findings(conn, provider_id: str, finding_type: str) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            """
            SELECT desired, observed, resolved_at FROM reconciliation_findings
             WHERE resource_type = %s AND resource_id = %s AND finding_type = %s
             ORDER BY created_at
            """,
            (sweep.RESOURCE_TYPE, provider_id, finding_type),
        ).fetchall()


#: Past any number of hosts a test database holds; the sweep reads them all.
EVERY_HOST = 10_000_000


def test_a_withdrawal_waits_while_the_rows_and_the_ledger_disagree_and_the_sweep_says_so(
    provider, stripe_fake
):
    _no_hold(provider.provider_id)
    provider.job(10_000)
    _accrue(provider)
    with _pool().connection() as conn:
        conn.row_factory = dict_row
        # A writer that changed the rows and did not post: $5 the ledger never saw.
        stray = conn.execute(
            """
            INSERT INTO payout_splits (
                job_id, provider_id, tenant_id, currency, source_total_micros, total_micros,
                provider_share_micros, platform_share_micros, payment_rail, settlement_status)
            VALUES (%s, %s, %s, 'CAD', 5000000, 5000000, 5000000, 0, 'balance', 'queued')
            RETURNING id
            """,
            (f"job-pay-{provider.tag}-stray", provider.provider_id, provider.provider_id),
        ).fetchone()["id"]
        conn.commit()

    with pytest.raises(payouts.PayoutError) as refused:
        payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    assert (refused.value.reason, refused.value.status_code) == ("balance_not_reconciled", 409)
    assert stripe_fake.transfers == []

    # The sweep's findings are looked at and then rolled back, so no other
    # test's leftover hosts keep one.
    with _pool().connection() as conn:
        result = sweep.reconcile_provider_balances(conn, limit=EVERY_HOST)
        assert not result.truncated
        [finding] = _findings(conn, provider.provider_id, sweep.FINDING_LEDGER_NOT_ROWS)
        assert finding["observed"]["available_micros"] == 90_000_000
        assert finding["desired"]["available_micros"] == 85_000_000
        assert finding["resolved_at"] is None
        assert _findings(conn, provider.provider_id, sweep.FINDING_CACHE_NOT_POSTINGS) == []

        again = sweep.reconcile_provider_balances(conn, limit=EVERY_HOST)
        assert len(_findings(conn, provider.provider_id, sweep.FINDING_LEDGER_NOT_ROWS)) == 1
        assert not set(result.opened) & set(again.opened)

        conn.execute("DELETE FROM payout_splits WHERE id = %s", (stray,))
        sweep.reconcile_provider_balances(conn, limit=EVERY_HOST)
        [finding] = _findings(conn, provider.provider_id, sweep.FINDING_LEDGER_NOT_ROWS)
        assert finding["resolved_at"] is not None
        conn.rollback()

    with _pool().connection() as conn:
        conn.execute("DELETE FROM payout_splits WHERE id = %s", (stray,))
        conn.commit()
    withdrawal = payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    assert withdrawal["amount_micros"] == 85_000_000


def test_a_balance_set_by_hand_is_found_and_left_for_a_person(provider):
    provider.job(10_000)
    _accrue(provider)
    with _pool().connection() as conn:
        conn.execute(
            "UPDATE provider_balances SET available_micros = available_micros + 1 "
            "WHERE provider_id = %s",
            (provider.provider_id,),
        )
        sweep.reconcile_provider_balances(conn, limit=EVERY_HOST)
        [finding] = _findings(conn, provider.provider_id, sweep.FINDING_CACHE_NOT_POSTINGS)
        assert finding["observed"]["available_micros"] == 85_000_001
        assert finding["desired"]["available_micros"] == 85_000_000
        with conn.cursor(row_factory=dict_row) as cur:
            cached = cur.execute(
                "SELECT available_micros FROM provider_balances WHERE provider_id = %s",
                (provider.provider_id,),
            ).fetchone()
        assert cached["available_micros"] == 85_000_001  # recorded, not repaired
        conn.rollback()


# ── What the host is shown ───────────────────────────────────────────


def test_the_earnings_a_host_is_shown_count_only_what_it_earned(provider):
    from stripe_connect import get_stripe_manager

    provider.job(10_000)  # paid by card: earns $85
    provider.job(10_000, paid=False)  # free credit: never revenue, earns nothing
    _accrue(provider)
    statuses = sorted(row["settlement_status"] for row in _splits(provider.provider_id))
    assert statuses == ["queued", "superseded"]

    earnings = get_stripe_manager().get_provider_earnings(provider.provider_id)
    assert earnings["total_earned_cad"] == 85.0
    assert earnings["total_jobs"] == 1
    assert earnings["total_platform_cad"] == 15.0


# ── Card fees ────────────────────────────────────────────────────────


class _Intents:
    """Answers ``PaymentIntent.retrieve`` with what each charge's balance transaction says."""

    def __init__(self, answers: dict[str, object]):
        self.answers = answers
        self.asked: list[str] = []

    def retrieve(self, intent_id, expand=None):
        assert expand == ["latest_charge.balance_transaction"]
        self.asked.append(intent_id)
        return self.answers.get(intent_id, {"latest_charge": {"balance_transaction": None}})


class _Stripe:
    def __init__(self, answers: dict[str, object]):
        self.PaymentIntent = _Intents(answers)


def _top_up(conn, *, customer_id: str, deposit: bool, by_payment: bool = False) -> str:
    """One Stripe top-up the webhook recorded: a deposit, or a test-mode grant."""

    event_id = f"evt_fee_{uuid.uuid4().hex}"
    intent_id = f"pi_fee_{uuid.uuid4().hex}"
    conn.execute(
        """
        INSERT INTO stripe_event_inbox (event_id, event_type, created_unix, received_at, payload,
                                        status, livemode)
        VALUES (%s, 'payment_intent.succeeded', %s, %s,
                jsonb_build_object('data', jsonb_build_object('object',
                    jsonb_build_object('id', %s::text))), 'processed', %s)
        """,
        (event_id, int(time.time()), time.time(), intent_id, deposit),
    )
    open_wallet(conn, customer_id)
    if deposit:
        double_entry.post_deposit(
            conn,
            customer_id,
            20_000_000,
            description="Stripe deposit",
            idempotency_key=f"stripe:{intent_id if by_payment else event_id}",
        )
    else:
        double_entry.post_credit(
            conn,
            customer_id,
            20_000_000,
            kind="unfunded",
            description="Stripe test-mode top-up",
            idempotency_key=f"stripe:{intent_id if by_payment else event_id}",
        )
    return intent_id


def test_a_top_up_keyed_by_its_payment_and_told_twice_has_its_fee_posted_once():
    """The deposit's key is the payment (``stripe_connect._deposit_key``), not either event."""
    customer = f"customer-fee-{uuid.uuid4().hex[:10]}"
    with _pool().connection() as conn:
        intent_id = _top_up(conn, customer_id=customer, deposit=True, by_payment=True)
        conn.execute(
            """
            INSERT INTO stripe_event_inbox (event_id, event_type, created_unix, received_at,
                                            payload, status, livemode)
            SELECT event_id || '_again', event_type, created_unix, received_at, payload, status,
                   livemode
              FROM stripe_event_inbox WHERE payload->'data'->'object'->>'id' = %s
            """,
            (intent_id,),
        )
        conn.commit()
    stripe = _Stripe(
        {intent_id: {"latest_charge": {"balance_transaction": {"fee": 88, "currency": "cad"}}}}
    )
    assert card_fees.sweep_card_fees(limit=EVERY_HOST, stripe_mod=stripe)["posted"] == 1
    assert stripe.PaymentIntent.asked.count(intent_id) == 1


def test_what_stripe_kept_of_a_top_up_is_posted_once(monkeypatch):
    customer = f"customer-fee-{uuid.uuid4().hex[:10]}"
    with _pool().connection() as conn:
        settled = _top_up(conn, customer_id=customer, deposit=True)
        unsettled = _top_up(conn, customer_id=customer, deposit=True)
        granted = _top_up(conn, customer_id=customer, deposit=False)
        conn.commit()
    stripe = _Stripe(
        {
            settled: {"latest_charge": {"balance_transaction": {"fee": 88, "currency": "cad"}}},
            unsettled: {"latest_charge": {"balance_transaction": "txn_not_expanded"}},
            granted: {"latest_charge": {"balance_transaction": {"fee": 88, "currency": "cad"}}},
        }
    )

    first = card_fees.sweep_card_fees(limit=EVERY_HOST, stripe_mod=stripe)
    assert first["posted"] == 1
    assert first["pending"] >= 1
    assert granted not in stripe.PaymentIntent.asked  # a grant is not money that arrived

    second = card_fees.sweep_card_fees(limit=EVERY_HOST, stripe_mod=stripe)
    assert second["posted"] == 0
    assert stripe.PaymentIntent.asked.count(settled) == 1
    assert stripe.PaymentIntent.asked.count(unsettled) == 2  # asked again until it settles

    rows = _rows(
        """
        SELECT t.tx_type, t.provider_id, t.amount_micros, p.account, p.amount_micros AS line
          FROM platform_ledger_transactions t JOIN platform_ledger_postings p USING (tx_id)
         WHERE t.idempotency_key = %s ORDER BY p.account
        """,
        (platform_ledger.card_fee_key(settled),),
    )
    assert [(r["account"], int(r["line"])) for r in rows] == [
        ("card_fees", -880_000),
        ("payments_clearing", 880_000),
    ]
    assert {(r["tx_type"], r["provider_id"], int(r["amount_micros"])) for r in rows} == {
        ("card_fee", None, 0)
    }


def test_a_fee_in_another_currency_is_left_for_a_person():
    customer = f"customer-fee-{uuid.uuid4().hex[:10]}"
    with _pool().connection() as conn:
        intent = _top_up(conn, customer_id=customer, deposit=True)
        conn.commit()
    stripe = _Stripe(
        {intent: {"latest_charge": {"balance_transaction": {"fee": 88, "currency": "usd"}}}}
    )
    outcome = card_fees.sweep_card_fees(limit=EVERY_HOST, stripe_mod=stripe)
    assert outcome["failed"] >= 1 and outcome["posted"] == 0
    assert (
        _rows(
            "SELECT 1 FROM platform_ledger_transactions WHERE idempotency_key = %s",
            (platform_ledger.card_fee_key(intent),),
        )
        == []
    )
