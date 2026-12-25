"""Provider balances and withdrawals: what accrues, what is held, what is paid.

Stripe and Wise are fakes here. Everything else is real: the jobs, charges
and meters a balance accrues from, the constraints of migration 180, and the
functions the routes and the background cycle call.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import datetime as dt
import json
import time
import uuid

import psycopg
import pytest
from psycopg.rows import dict_row

import double_entry
import provider_payouts as payouts
from tests._db_helpers import insert_host_row
from tests._ledger import fund, open_wallet


def _pool():
    from db import _get_pg_pool

    return _get_pg_pool()


def _rows(sql: str, params: tuple = ()) -> list[dict]:
    with _pool().connection() as conn:
        conn.row_factory = dict_row
        rows = conn.execute(sql, params).fetchall()
        conn.commit()
    return rows


def _require_180() -> None:
    if not _rows("SELECT to_regclass('public.provider_withdrawals') AS t")[0]["t"]:
        pytest.skip("migration 180 is not installed on the test database")


#: The take these runs were placed at: 15%, frozen onto each attempt as a
#: placement freezes it, whatever the config in force takes.
TAKE_BP = 1500


def _rates_for(cents: int, gpu_seconds: float) -> dict[str, int]:
    """Frozen rates for one GPU charged ``cents`` over ``gpu_seconds``, placed at :data:`TAKE_BP`."""
    from control_plane.attempt_billing import host_rate_micros

    rate = max(1, round(cents * 10_000 * 3600 / max(gpu_seconds, 1)))
    take = TAKE_BP
    return {
        "billed_gpu_count": 1,
        "max_rate_micros": rate,
        "customer_rate_micros": rate,
        "list_rate_micros": rate,
        "host_rate_micros": host_rate_micros(rate, take),
        "payout_topup_micros": 0,
        "take_rate_bp": take,
    }


class Seeder:
    """Hosts, jobs, charges and meters for one provider, removed afterwards."""

    def __init__(self, tag: str, provider_id: str):
        self.tag = tag
        self.provider_id = provider_id
        self.host_id = f"host-pay-{tag}"
        self.count = 0
        self.users: dict[str, dict | None] = {}
        self.attempts: dict[str, str | None] = {}

    def job(
        self,
        cents: int,
        *,
        status: str = "completed",
        phase: str = "succeeded",
        customer: str | None = None,
        failure_code: str | None = None,
        attempt: tuple[str, str, dict] | None = None,
        attempt_rates: dict[str, int] | None = None,
        gpu_seconds: float = 60,
        paid: bool = True,
        legacy: bool = False,
    ) -> str:
        """A finished job charged ``cents``, on an attempt placed at the rate it was charged.

        ``legacy``: a job from before rates were frozen (213): no attempt, a
        meter without an attempt id.
        """
        self.count += 1
        job_id = f"job-pay-{self.tag}-{self.count}"
        customer_id = customer or f"customer-pay-{self.tag}"
        now = time.time()
        payload = {"owner": customer_id}
        if failure_code:
            payload["failure_code"] = failure_code
            payload["error_message"] = "stuck in 'assigned' state for >180s"
        with _pool().connection() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, status, priority, submitted_at, host_id, payload,
                    tenant_id, owner_id, desired_state, phase, effective_priority, queued_at)
                VALUES (%s, %s, 0, %s, %s, %s::jsonb, %s, %s, 'stopped', %s, 0, NULL)
                """,
                (
                    job_id,
                    status,
                    now - 60,
                    self.host_id,
                    json.dumps(payload),
                    customer_id,
                    customer_id,
                    phase,
                ),
            )
            attempt_id = None
            if not legacy:
                # A failed job's attempt failed the way the job did; a job
                # that only has the scheduler's reason carries it.
                attempt_status, code, details = attempt or (
                    ("failed", failure_code or "", {"error": payload.get("error_message", "")})
                    if status == "failed"
                    else ("succeeded", "", {})
                )
                attempt_id = str(uuid.uuid4())
                # Placed at the rate this charge is for, the host's frozen rate
                # that less the take rate in force: a renter paying for the
                # run's GPU-seconds, as a placement freezes it.
                rates = attempt_rates or _rates_for(cents, gpu_seconds)
                conn.execute(
                    """
                    INSERT INTO job_attempts (
                        attempt_id, job_id, attempt_number, status, host_id,
                        fencing_token, failure_code, failure_details,
                        billed_gpu_count, max_rate_micros, customer_rate_micros,
                        list_rate_micros, host_rate_micros, payout_topup_micros,
                        take_rate_bp)
                    VALUES (%s, %s, 1, %s, %s, %s, %s, %s::jsonb,
                            %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        attempt_id,
                        job_id,
                        attempt_status,
                        self.host_id,
                        uuid.uuid4().int % 2**62,
                        code,
                        json.dumps(details),
                        rates.get("billed_gpu_count"),
                        rates.get("max_rate_micros"),
                        rates.get("customer_rate_micros"),
                        rates.get("list_rate_micros"),
                        rates.get("host_rate_micros"),
                        rates.get("payout_topup_micros"),
                        rates.get("take_rate_bp"),
                    ),
                )
            conn.commit()
        self.attempts[job_id] = attempt_id
        self.charge(
            job_id,
            cents,
            customer_id,
            paid=paid,
            attempt_id=attempt_id,
            gpu_seconds=gpu_seconds,
        )
        return job_id

    def charge(
        self,
        job_id: str,
        cents: int,
        customer_id: str | None = None,
        *,
        paid: bool = True,
        attempt_id: str | None = None,
        gpu_seconds: float = 60,
        host_id: str | None = None,
        new_run: bool = False,
    ) -> None:
        """One more charge on the job, with the closed meter that matches it.

        On the job's attempt the charge is more of the same run: its meter
        grows by ``gpu_seconds`` and the charge. ``new_run``: the instance
        started again, so the charge is a new attempt's, placed at the rate it
        was charged.

        ``paid``: the customer first tops up the same amount by card (a
        Stripe deposit). Otherwise the charge spends the credit the wallet
        already holds, and whatever it lacks is unfunded credit (an admin or
        test grant), so the charge spends free credit.
        """

        customer_id = customer_id or f"customer-pay-{self.tag}"
        if new_run:
            attempt_id = self._new_attempt(job_id, cents, gpu_seconds)
        elif attempt_id is None:
            attempt_id = self.attempts.get(job_id)
        micros = cents * 10_000
        now = time.time()
        n = uuid.uuid4().hex[:8]
        with _pool().connection() as conn:
            if paid:
                fund(conn, customer_id, micros, kind="paid", now=now - 2)
            else:
                open_wallet(conn, customer_id)
                with conn.cursor(row_factory=dict_row) as cur:
                    held = cur.execute(
                        "SELECT balance_micros FROM wallets WHERE customer_id = %s",
                        (customer_id,),
                    ).fetchone()["balance_micros"]
                if micros > held:
                    fund(conn, customer_id, micros - held, kind="unfunded", now=now - 2)
            double_entry.post_charge(
                conn,
                customer_id,
                micros,
                description="payout test charge",
                job_id=job_id,
                now=now - 1,
            )
            grown = conn.execute(
                """
                UPDATE usage_meters
                   SET duration_sec = duration_sec + %s, gpu_seconds = gpu_seconds + %s,
                       total_cost_micros = total_cost_micros + %s, completed_at = %s
                 WHERE attempt_id = %s
                RETURNING meter_id
                """,
                (gpu_seconds, gpu_seconds, micros, now, attempt_id),
            ).fetchone()
            if grown is None:
                conn.execute(
                    """
                INSERT INTO usage_meters (
                    meter_id, job_id, host_id, owner, started_at, completed_at,
                    duration_sec, gpu_seconds, total_cost_micros, created_at, attempt_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                    (
                        f"meter-pay-{self.tag}-{n}",
                        job_id,
                        host_id or self.host_id,
                        customer_id,
                        now - gpu_seconds,
                        now,
                        gpu_seconds,
                        gpu_seconds,
                        micros,
                        now,
                        attempt_id,
                    ),
                )
            conn.commit()

    def _new_attempt(self, job_id: str, cents: int, gpu_seconds: float) -> str:
        attempt_id = str(uuid.uuid4())
        rates = _rates_for(cents, gpu_seconds)
        with _pool().connection() as conn:
            conn.execute(
                """
                INSERT INTO job_attempts (
                    attempt_id, job_id, attempt_number, status, host_id, fencing_token,
                    billed_gpu_count, max_rate_micros, customer_rate_micros,
                    list_rate_micros, host_rate_micros, payout_topup_micros, take_rate_bp)
                VALUES (%s, %s,
                        (SELECT COALESCE(MAX(attempt_number), 0) + 1 FROM job_attempts
                          WHERE job_id = %s),
                        'succeeded', %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    attempt_id,
                    job_id,
                    job_id,
                    self.host_id,
                    uuid.uuid4().int % 2**62,
                    *(
                        rates[k]
                        for k in (
                            "billed_gpu_count",
                            "max_rate_micros",
                            "customer_rate_micros",
                            "list_rate_micros",
                            "host_rate_micros",
                            "payout_topup_micros",
                            "take_rate_bp",
                        )
                    ),
                ),
            )
            conn.commit()
        self.attempts[job_id] = attempt_id
        return attempt_id


@pytest.fixture
def provider(monkeypatch):
    _require_180()
    # The minimum, the first withdrawal's wait and the review thresholds are the
    # pricing config in force's ($20, 7 days, $250 and 3x as seeded).
    tag = uuid.uuid4().hex[:10]
    provider_id = f"provider-pay-{tag}"
    seeder = Seeder(tag, provider_id)
    # Every customer is an ordinary renter's account unless a test says otherwise
    # (None: no account at all).
    import db

    def _user(customer_id):
        if customer_id in seeder.users:
            return seeder.users[customer_id]
        return {"customer_id": customer_id, "email": "renter@example.org", "preferences": {}}

    monkeypatch.setattr(db.UserStore, "get_user_by_customer_id", staticmethod(_user))
    with _pool().connection() as conn:
        conn.execute(
            """
            INSERT INTO provider_accounts (
                provider_id, provider_type, stripe_account_id, status, email,
                legal_name, country, province, created_at, default_currency)
            VALUES (%s, 'individual', %s, 'active', %s, 'Pat Provider', 'CA', 'ON', %s, 'cad')
            """,
            (provider_id, f"acct_{tag}", f"{provider_id}@example.test", time.time()),
        )
        insert_host_row(
            conn,
            seeder.host_id,
            status="active",
            registered_at=time.time(),
            payload=json.dumps({"provider_id": provider_id}),
            provider_id=provider_id,
            owner_id=provider_id,
            country="CA",
            province="ON",
            admission_state="admitted",
            administrative_state="admitted",
            availability_state="ready",
        )
        conn.commit()
    yield seeder

    with _pool().connection() as conn:
        conn.execute("DELETE FROM payout_splits WHERE provider_id = %s", (provider_id,))
        conn.execute("DELETE FROM wise_payouts WHERE provider_id = %s", (provider_id,))
        conn.execute("DELETE FROM provider_wise_recipients WHERE provider_id = %s", (provider_id,))
        conn.execute(
            "DELETE FROM provider_balance_adjustments WHERE provider_id = %s", (provider_id,)
        )
        conn.execute("DELETE FROM provider_withdrawals WHERE provider_id = %s", (provider_id,))
        conn.execute("DELETE FROM usage_meters WHERE meter_id LIKE %s", (f"meter-pay-{tag}-%",))
        conn.execute("DELETE FROM job_attempts WHERE job_id LIKE %s", (f"job-pay-{tag}-%",))
        conn.execute("DELETE FROM jobs WHERE job_id LIKE %s", (f"job-pay-{tag}-%",))
        conn.execute("DELETE FROM hosts WHERE host_id = %s", (seeder.host_id,))
        conn.execute("DELETE FROM provider_accounts WHERE provider_id = %s", (provider_id,))
        conn.commit()


def _splits(provider_id: str) -> list[dict]:
    return _rows(
        "SELECT job_id, settlement_key, payment_rail, settlement_status, settlement_error, "
        "source_total_micros, provider_share_micros, withdrawal_id "
        "FROM payout_splits WHERE provider_id = %s ORDER BY id",
        (provider_id,),
    )


def _accrue(seeder: Seeder) -> dict:
    out: dict[str, int] = {}
    for n in range(1, seeder.count + 1):
        for key, value in payouts.accrue_earnings(job_id=f"job-pay-{seeder.tag}-{n}").items():
            out[key] = out.get(key, 0) + value
    return out


class FakeStripe:
    """Transfers and a platform balance, the way the withdrawal path calls them."""

    class _Api:
        def __init__(self, outer):
            self.outer = outer

    def __init__(self, available_cents: int = 1_000_000):
        self.available = available_cents
        self.transfers: list[dict] = []
        self.fail_next: Exception | None = None
        outer = self

        class Balance:
            @staticmethod
            def retrieve():
                return {"available": [{"currency": "cad", "amount": outer.available}]}

        class Transfer:
            @staticmethod
            def create(**kwargs):
                if outer.fail_next is not None:
                    exc, outer.fail_next = outer.fail_next, None
                    raise exc
                for made in outer.transfers:
                    if made["idempotency_key"] == kwargs["idempotency_key"]:
                        return {"id": made["id"]}
                made = {**kwargs, "id": f"tr_{len(outer.transfers) + 1}"}
                outer.transfers.append(made)
                return {"id": made["id"]}

            @staticmethod
            def list(transfer_group, limit=10):
                return {
                    "data": [
                        {"id": t["id"], "metadata": t["metadata"]}
                        for t in outer.transfers
                        if t.get("transfer_group") == transfer_group
                    ]
                }

        self.Balance = Balance
        self.Transfer = Transfer


@pytest.fixture
def stripe_fake(monkeypatch):
    """The fake is the platform's Stripe, switched on.

    ``stripe_connect`` resolves ``STRIPE_ENABLED`` when it is imported, and
    the tests that reimport it under another environment can leave it off for
    the rest of a worker's session; the platform balance then reads as zero
    and a withdrawal waits for funds it has.
    """
    import stripe_connect

    fake = FakeStripe()
    monkeypatch.setattr(payouts, "_stripe_client", lambda provider_id: fake)
    monkeypatch.setattr(stripe_connect, "STRIPE_ENABLED", True)
    return fake


def _no_hold(provider_id: str) -> None:
    """Pretend the provider was paid once before, so no first-withdrawal hold."""

    with _pool().connection() as conn:
        conn.execute(
            """
            INSERT INTO provider_withdrawals (
                tenant_id, provider_id, rail, amount_micros, earnings_micros, split_count,
                status, requested_by, idempotency_key, paid_at, stripe_transfer_id)
            VALUES (%s, %s, 'stripe', 100000000, 100000000, 1, 'paid', 'test', %s,
                    clock_timestamp(), %s)
            """,
            (provider_id, provider_id, f"seed:{uuid.uuid4()}", f"tr_seed_{uuid.uuid4().hex[:8]}"),
        )
        conn.commit()


# ── Accrual ──────────────────────────────────────────────────────────


def test_jobs_the_sweep_must_refuse_never_keep_a_later_job_from_being_paid(provider, caplog):
    """A refused job stays in the sweep until a person decides it. The sweep took
    the first 200 jobs by id, so 200 refused ones would have stopped the
    earnings of every job after them, and nobody was told."""

    provider.count = 1000  # job ids of one length sort in the order they are made
    refused = [provider.job(10, legacy=True) for _ in range(200)]
    paid = provider.job(10_000)
    assert max(refused) < paid

    with caplog.at_level("WARNING", logger="xcelsior.payouts"):
        outcome = payouts.accrue_earnings()

    assert outcome["no_frozen_host_rate"] >= 200
    assert [row["job_id"] for row in _splits(provider.provider_id)] == [paid]
    assert "no_frozen_host_rate" in caplog.text and refused[0] in caplog.text


def test_a_finished_job_accrues_once_with_the_platform_fee(provider):
    job = provider.job(10_000)  # $100.00 charged
    assert _accrue(provider) == {"accrued": 1}
    assert _accrue(provider) == {}
    [row] = _splits(provider.provider_id)
    assert row["job_id"] == job
    assert row["payment_rail"] == "balance" and row["settlement_status"] == "queued"
    assert row["provider_share_micros"] == 85_000_000
    balance = payouts.get_balance(provider.provider_id)
    assert balance["available_micros"] == 85_000_000 and balance["jobs"] == 1
    assert balance["can_withdraw"] is True


def test_frozen_attempt_terms_pay_the_host_above_the_customer_charge(provider, stripe_fake):
    rates = {
        "billed_gpu_count": 1,
        "max_rate_micros": 1_000_000,
        "customer_rate_micros": 1_000_000,
        "list_rate_micros": 2_000_000,
        "host_rate_micros": 1_600_000,
        "payout_topup_micros": 0,
        "take_rate_bp": 2000,
    }
    job = provider.job(100, attempt_rates=rates, gpu_seconds=3600)
    assert _accrue(provider) == {"accrued": 1}
    [row] = _rows(
        "SELECT source_total_micros, total_micros, provider_share_micros, "
        "platform_share_micros, platform_subsidy_micros, attempt_id "
        "FROM payout_splits WHERE job_id = %s",
        (job,),
    )
    assert row["source_total_micros"] == 1_000_000
    assert row["total_micros"] == 1_600_000
    assert row["provider_share_micros"] == 1_600_000
    assert row["platform_share_micros"] == 0
    assert row["platform_subsidy_micros"] == 600_000
    assert row["attempt_id"] is not None
    payouts.set_minimum(provider.provider_id, "1")
    _no_hold(provider.provider_id)
    withdrawal = payouts.request_withdrawal(
        provider.provider_id, method="stripe", requested_by="provider"
    )
    assert withdrawal["earnings_micros"] == 1_600_000
    assert stripe_fake.transfers[0]["amount"] == 160
    statement = payouts.withdrawal_statement(withdrawal["id"], provider_id=provider.provider_id)
    assert statement["totals"] == {
        "charged_micros": 1_000_000,
        "platform_subsidy_micros": 600_000,
        "platform_fee_micros": 0,
        "earnings_micros": 1_600_000,
        "deductions_micros": 0,
        "paid_micros": 1_600_000,
    }


def test_frozen_price_book_topup_is_added_to_the_host_earning(provider):
    rates = {
        "billed_gpu_count": 1,
        "max_rate_micros": 1_000_000,
        "customer_rate_micros": 1_000_000,
        "list_rate_micros": 2_000_000,
        "host_rate_micros": 1_600_000,
        "payout_topup_micros": 200_000,
        "take_rate_bp": 2000,
    }
    job = provider.job(100, attempt_rates=rates, gpu_seconds=3600)
    assert _accrue(provider) == {"accrued": 1}
    [row] = _rows(
        "SELECT provider_share_micros, platform_subsidy_micros "
        "FROM payout_splits WHERE job_id = %s",
        (job,),
    )
    assert row == {"provider_share_micros": 1_800_000, "platform_subsidy_micros": 800_000}


def test_frozen_attempt_terms_accrue_incrementally_without_repaying_old_usage(provider):
    rates = {
        "billed_gpu_count": 1,
        "max_rate_micros": 1_000_000,
        "customer_rate_micros": 1_000_000,
        "list_rate_micros": 2_000_000,
        "host_rate_micros": 1_600_000,
        "payout_topup_micros": 0,
        "take_rate_bp": 2000,
    }
    job = provider.job(100, attempt_rates=rates, gpu_seconds=3600)
    assert _accrue(provider) == {"accrued": 1}
    customer_id = f"customer-pay-{provider.tag}"
    now = time.time()
    with _pool().connection() as conn:
        fund(conn, customer_id, 1_000_000, kind="paid", now=now - 2)
        double_entry.post_charge(
            conn,
            customer_id,
            1_000_000,
            description="incremental payout test charge",
            job_id=job,
            now=now - 1,
        )
        conn.execute(
            """
            UPDATE usage_meters
               SET started_at = %s, completed_at = %s, duration_sec = 7200,
                   gpu_seconds = 7200, total_cost_micros = 2000000
             WHERE job_id = %s
            """,
            (now - 7200, now, job),
        )
        conn.commit()
    assert _accrue(provider) == {"accrued": 1}
    rows = _rows(
        "SELECT source_total_micros, provider_share_micros, platform_subsidy_micros "
        "FROM payout_splits WHERE job_id = %s ORDER BY id",
        (job,),
    )
    assert rows == [
        {
            "source_total_micros": 1_000_000,
            "provider_share_micros": 1_600_000,
            "platform_subsidy_micros": 600_000,
        },
        {
            "source_total_micros": 1_000_000,
            "provider_share_micros": 1_600_000,
            "platform_subsidy_micros": 600_000,
        },
    ]
    assert _accrue(provider) == {}


def test_relaunch_attempts_accrue_to_their_own_providers(provider):
    suffix = uuid.uuid4().hex[:10]
    other_provider_id = f"provider-pay-other-{suffix}"
    other_host_id = f"host-pay-other-{suffix}"
    other_customer_id = f"customer-pay-{provider.tag}"
    now = time.time()
    with _pool().connection() as conn:
        conn.execute(
            """
            INSERT INTO provider_accounts (
                provider_id, provider_type, stripe_account_id, status, email,
                legal_name, country, province, created_at, default_currency)
            VALUES (%s, 'individual', %s, 'active', %s, 'Other Provider',
                    'CA', 'ON', %s, 'cad')
            """,
            (
                other_provider_id,
                f"acct_{suffix}",
                f"{other_provider_id}@example.test",
                now,
            ),
        )
        insert_host_row(
            conn,
            other_host_id,
            status="active",
            registered_at=now,
            payload=json.dumps({"provider_id": other_provider_id}),
            provider_id=other_provider_id,
            owner_id=other_provider_id,
            country="CA",
            province="ON",
            admission_state="admitted",
            administrative_state="admitted",
            availability_state="ready",
        )
        conn.commit()
    job = None
    try:
        first_rates = {
            "billed_gpu_count": 1,
            "max_rate_micros": 1_000_000,
            "customer_rate_micros": 1_000_000,
            "list_rate_micros": 2_000_000,
            "host_rate_micros": 1_600_000,
            "payout_topup_micros": 0,
            "take_rate_bp": 2000,
        }
        job = provider.job(100, attempt_rates=first_rates, gpu_seconds=3600)
        with _pool().connection() as conn:
            second_attempt = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO job_attempts (
                    attempt_id, job_id, attempt_number, status, host_id,
                    fencing_token, failure_code, failure_details,
                    billed_gpu_count, max_rate_micros, customer_rate_micros,
                    list_rate_micros, host_rate_micros, payout_topup_micros,
                    take_rate_bp)
                VALUES (%s, %s, 2, 'succeeded', %s, %s, '', '{}'::jsonb,
                        1, 1_000_000, 1_000_000, 1_750_000, 1_400_000, 0, 2000)
                """,
                (
                    second_attempt,
                    job,
                    other_host_id,
                    uuid.uuid4().int % 2**62,
                ),
            )
            conn.commit()
        provider.charge(
            job,
            100,
            other_customer_id,
            attempt_id=second_attempt,
            gpu_seconds=3600,
            host_id=other_host_id,
        )
        assert _accrue(provider) == {"accrued": 1}
        rows = _rows(
            "SELECT provider_id, attempt_id, source_total_micros, "
            "provider_share_micros, platform_subsidy_micros "
            "FROM payout_splits WHERE job_id = %s ORDER BY provider_id",
            (job,),
        )
        assert [
            (row["provider_id"], row["source_total_micros"], row["provider_share_micros"])
            for row in rows
        ] == [
            (provider.provider_id, 1_000_000, 1_600_000),
            (other_provider_id, 1_000_000, 1_400_000),
        ]
        assert all(row["attempt_id"] is not None for row in rows)
        assert [row["platform_subsidy_micros"] for row in rows] == [600_000, 400_000]
    finally:
        if job is not None:
            with _pool().connection() as conn:
                conn.execute("DELETE FROM payout_splits WHERE job_id = %s", (job,))
                conn.execute("DELETE FROM usage_meters WHERE job_id = %s", (job,))
                conn.execute("DELETE FROM job_attempts WHERE job_id = %s", (job,))
                conn.execute("DELETE FROM jobs WHERE job_id = %s", (job,))
                conn.execute("DELETE FROM hosts WHERE host_id = %s", (other_host_id,))
                conn.execute(
                    "DELETE FROM provider_accounts WHERE provider_id = %s", (other_provider_id,)
                )
                conn.commit()


def test_a_stopped_instance_pays_for_the_time_it_ran_and_again_after_a_restart(provider):
    job = provider.job(2_000, status="stopped", phase="stopped")
    assert _accrue(provider) == {"accrued": 1}
    first_run = provider.attempts[job]
    provider.charge(job, 1_000, new_run=True)  # started again, billed again, stopped again
    assert _accrue(provider) == {"accrued": 1}
    rows = _splits(provider.provider_id)
    assert [r["settlement_key"] for r in rows] == [
        f"provider-job:{job}:attempt:{first_run}",
        f"provider-job:{job}:attempt:{provider.attempts[job]}",
    ]
    assert [r["source_total_micros"] for r in rows] == [20_000_000, 10_000_000]
    assert [r["provider_share_micros"] for r in rows] == [17_000_000, 8_500_000]
    assert _accrue(provider) == {}


def test_a_run_billed_again_earns_its_new_usage_at_the_rate_it_was_placed_at(provider):
    from tests._db_helpers import config_in_force

    job = provider.job(1_000)
    assert _accrue(provider) == {"accrued": 1}
    levels = ("operator", "veteran", "elite", "zenith")
    with config_in_force(  # a new take changes no run already placed
        {"take_rate_bp": 2500, "take_ladder_bp": dict.fromkeys(levels, 2500)},
        reason="a new take changes no run already placed",
    ):
        provider.charge(job, 1_000)
        assert _accrue(provider) == {"accrued": 1}
    rows = _rows(
        "SELECT source_total_micros, provider_share_micros "
        "FROM payout_splits WHERE job_id = %s ORDER BY id",
        (job,),
    )
    assert rows == [
        {"source_total_micros": 10_000_000, "provider_share_micros": 8_500_000},
        {"source_total_micros": 10_000_000, "provider_share_micros": 8_500_000},
    ]


def test_a_job_still_running_or_with_an_open_meter_does_not_accrue(provider):
    provider.job(1_000, status="running", phase="running")
    stopped = provider.job(1_000, status="stopped", phase="stopped")
    with _pool().connection() as conn:
        conn.execute("UPDATE usage_meters SET completed_at = NULL WHERE job_id = %s", (stopped,))
        conn.commit()
    assert _accrue(provider) == {"open_usage_meter": 1}
    assert _splits(provider.provider_id) == []


def test_failed_jobs_pay_by_fault(provider):
    customer = provider.job(
        1_000,
        status="failed",
        phase="failed",
        attempt=("failed", "container_exited", {"exit_code": 1}),
    )
    host = provider.job(
        1_000,
        status="failed",
        phase="failed",
        attempt=("failed", "host_disk_full", {}),
    )
    unclear = provider.job(1_000, status="failed", phase="failed", failure_code="stuck-no-progress")
    assert _accrue(provider) == {"accrued": 1, "held": 2}
    by_job = {r["job_id"]: r for r in _splits(provider.provider_id)}
    assert by_job[customer]["settlement_status"] == "queued"
    assert by_job[host]["settlement_status"] == "manual_review"
    assert by_job[host]["settlement_error"] == "fault:host"
    assert by_job[unclear]["settlement_error"] == "fault:unknown"

    balance = payouts.get_balance(provider.provider_id)
    assert balance["available_micros"] == 8_500_000
    assert balance["held_micros"] == 17_000_000 and balance["held_jobs"] == 2

    assert payouts.resolve_held_earning(unclear, pay=True, actor="admin-1") == 1
    assert payouts.resolve_held_earning(host, pay=False, actor="admin-1") == 1
    balance = payouts.get_balance(provider.provider_id)
    assert balance["available_micros"] == 17_000_000 and balance["held_micros"] == 0
    with pytest.raises(payouts.PayoutError):
        payouts.resolve_held_earning(host, pay=True, actor="admin-1")


def _ours(provider) -> dict[str, str]:
    """Xcelsior's own renters: a monitor, the admin key, an admin, a staff address."""

    tag = provider.tag
    monitor = f"customer-monitor-{tag}"
    provider.users[monitor] = {
        "customer_id": monitor,
        "email": f"synthetic-canary+{tag}@example.com",
        "preferences": {"synthetic": True},
    }
    admin_key = f"api-admin-{tag}"
    provider.users[admin_key] = None
    admin = f"customer-admin-{tag}"
    provider.users[admin] = {"customer_id": admin, "email": "ops@example.org", "is_admin": 1}
    staff = f"customer-staff-{tag}"
    provider.users[staff] = {
        "customer_id": staff,
        "email": f"audit-bot-{tag}@xcelsior.ca",
        "email_verified": 1,
    }
    return {"monitor": monitor, "admin_key": admin_key, "admin": admin, "staff": staff}


def test_xcelsiors_own_jobs_on_its_own_machines_are_not_revenue(provider):
    # The provider is the platform owner's account: an admin.
    provider.users[provider.provider_id] = {
        "customer_id": provider.provider_id,
        "email": "owner@example.org",
        "is_admin": 1,
        "role": "provider",
    }
    ours = _ours(provider)
    jobs = {who: provider.job(1_000, customer=cid, paid=False) for who, cid in ours.items()}
    jobs["owner"] = provider.job(1_000, customer=provider.provider_id)
    outsider = provider.job(1_000)  # a renter who paid: the owner's machine earns it
    assert _accrue(provider) == {"not_revenue": 5, "accrued": 1}

    by_job = {r["job_id"]: r for r in _splits(provider.provider_id)}
    assert by_job[jobs["monitor"]]["settlement_error"] == "not_revenue:synthetic"
    for who in ("admin_key", "admin", "staff", "owner"):
        assert by_job[jobs[who]]["settlement_status"] == "superseded"
        assert by_job[jobs[who]]["settlement_error"] == "not_revenue:internal"
    assert by_job[outsider]["settlement_status"] == "queued"

    provider.charge(jobs["monitor"], 500, ours["monitor"], paid=False)  # billed again
    assert _accrue(provider) == {"not_revenue": 1}
    balance = payouts.get_balance(provider.provider_id)
    assert balance["available_micros"] == 8_500_000 and balance["held_micros"] == 0
    held = payouts.list_held_earnings(limit=500)
    assert not any(h["provider_id"] == provider.provider_id for h in held)


def test_xcelsiors_own_jobs_on_someone_elses_machine_pay_that_host(provider):
    ours = _ours(provider)
    # An unverified xcelsior.ca address is anyone's: an ordinary renter.
    unverified = f"customer-unverified-{provider.tag}"
    provider.users[unverified] = {
        "customer_id": unverified,
        "email": f"someone-{provider.tag}@xcelsior.ca",
        "email_verified": 0,
    }
    jobs = {who: provider.job(1_000, customer=cid, paid=False) for who, cid in ours.items()}
    stranger = provider.job(1_000, customer=unverified, paid=False)
    assert _accrue(provider) == {"accrued": 4, "not_revenue": 1}
    by_job = {r["job_id"]: r for r in _splits(provider.provider_id)}
    for job in jobs.values():
        assert by_job[job]["settlement_status"] == "queued"
    assert by_job[stranger]["settlement_error"] == "not_revenue:free_credit"


def test_a_provider_renting_their_own_machine_is_held(provider):
    own_account = f"customer-own-{provider.tag}"
    provider.users[own_account] = {
        "customer_id": own_account,
        "email": "pat@example.org",
        "provider_id": provider.provider_id,
    }
    own = provider.job(1_000, customer=own_account)
    own_by_id = provider.job(1_000, customer=provider.provider_id)
    real = provider.job(1_000)
    assert _accrue(provider) == {"held": 2, "accrued": 1}
    by_job = {r["job_id"]: r for r in _splits(provider.provider_id)}
    for job in (own, own_by_id):
        assert by_job[job]["settlement_status"] == "manual_review"
        assert by_job[job]["settlement_error"] == "hold:own_job"
    assert by_job[real]["settlement_status"] == "queued"
    held = {h["job_id"]: h["fault"] for h in payouts.list_held_earnings(limit=500)}
    assert held[own] == "own_job"
    reasons = {
        e["job_id"]: e["held_reason"] for e in payouts.balance_earnings(provider.provider_id)
    }
    assert "own machine" in reasons[own]


def test_only_unfunded_credit_is_kept_from_a_host_and_a_mix_waits_for_an_admin(provider):
    """Paid and platform credit pay the host; unfunded credit never leaves as cash."""

    tag = provider.tag
    now = time.time()
    unfunded = f"customer-unfunded-{tag}"
    bonus = f"customer-bonus-{tag}"
    sla = f"customer-sla-{tag}"
    goodwill = f"customer-goodwill-{tag}"
    test_mode = f"customer-testmode-{tag}"
    mixed = f"customer-mixed-{tag}"
    with _pool().connection() as conn:
        # A seed or demo grant: unfunded credit with nothing behind it.
        fund(conn, unfunded, 10_000_000, kind="unfunded", now=now - 5)
        # A $5 card top-up, then the $5 welcome credit Xcelsior pays for.
        fund(conn, bonus, 5_000_000, kind="paid", now=now - 6)
        fund(conn, bonus, 5_000_000, kind="platform", now=now - 5)
        # An SLA credit, also Xcelsior's to pay for.
        fund(conn, sla, 2_000_000, kind="platform", now=now - 5)
        # An admin's goodwill grant and a test-mode top-up are unfunded.
        fund(conn, goodwill, 3_000_000, kind="unfunded", now=now - 5)
        fund(conn, test_mode, 5_000_000, kind="unfunded", now=now - 5)
        # $5 by card and $5 of unfunded credit, spent together on one job.
        fund(conn, mixed, 5_000_000, kind="paid", now=now - 6)
        fund(conn, mixed, 5_000_000, kind="unfunded", now=now - 5)
        conn.commit()

    free = {
        provider.job(500, customer=unfunded, paid=False),
        provider.job(300, customer=goodwill, paid=False),
        provider.job(500, customer=test_mode, paid=False),
    }
    welcome = provider.job(1_000, customer=bonus, paid=False)  # $5 paid + $5 welcome
    sla_job = provider.job(200, customer=sla, paid=False)
    paid = provider.job(1_000)
    both = provider.job(1_000, customer=mixed, paid=False)
    assert _accrue(provider) == {"not_revenue": 3, "accrued": 3, "held": 1}
    by_job = {r["job_id"]: r for r in _splits(provider.provider_id)}
    for job in free:
        assert by_job[job]["settlement_status"] == "superseded"
        assert by_job[job]["settlement_error"] == "not_revenue:free_credit"
    for job in (welcome, sla_job, paid):
        assert by_job[job]["settlement_status"] == "queued"
    # A job bought with platform credit alone pays the host its full share.
    assert by_job[sla_job]["source_total_micros"] == 2_000_000
    assert by_job[sla_job]["provider_share_micros"] == 1_700_000
    assert by_job[welcome]["provider_share_micros"] == 8_500_000
    # Nothing about free credit waits for an admin: the rule decided it.
    held = {h["job_id"] for h in payouts.list_held_earnings(limit=500)}
    assert not held & free

    # Part paid, part unfunded: an admin decides, and nothing is paid until then.
    assert by_job[both]["settlement_status"] == "manual_review"
    assert by_job[both]["settlement_error"] == "hold:partly_unfunded"
    assert both in held
    balance = payouts.get_balance(provider.provider_id)
    assert balance["held_micros"] == 8_500_000 and balance["held_jobs"] == 1

    # Spending past what was paid and granted is spending unfunded credit.
    over = provider.job(100, customer=bonus, paid=False)
    assert _accrue(provider) == {"not_revenue": 1}
    assert {r["job_id"]: r for r in _splits(provider.provider_id)}[over][
        "settlement_error"
    ] == "not_revenue:free_credit"

    # Once the unfunded renter pays by card, what they spend after that is paid
    # credit, which is spent before what is left of the grant.
    with _pool().connection() as conn:
        fund(conn, unfunded, 10_000_000, kind="paid", now=time.time() - 1.5)
        conn.commit()
    later = provider.job(500, customer=unfunded, paid=False)
    assert _accrue(provider) == {"accrued": 1}
    assert {r["job_id"]: r for r in _splits(provider.provider_id)}[later][
        "settlement_status"
    ] == "queued"

    # Every payment rail makes paid credit; a deposit under any other key does not.
    for key in ("paypal-ORDER1", "btc-deposit:d1", "ln-deposit:l1", "stripe:evt_1"):
        assert double_entry.is_paid_deposit_key(key)
    assert not double_entry.is_paid_deposit_key("free-credits-x")


def test_an_admins_decision_on_a_held_share_says_who_made_it(provider):
    unclear = provider.job(1_000, status="failed", phase="failed", failure_code="stuck-no-progress")
    other = provider.job(1_000, status="failed", phase="failed", failure_code="stuck-no-progress")
    assert _accrue(provider) == {"held": 2}
    assert payouts.resolve_held_earning(unclear, pay=True, actor="admin-1") == 1
    assert payouts.resolve_held_earning(other, pay=False, actor="admin-2") == 1
    by_job = {r["job_id"]: r for r in _splits(provider.provider_id)}
    assert by_job[unclear]["settlement_status"] == "queued"
    assert by_job[unclear]["settlement_error"] == "paid by admin-1"
    assert by_job[other]["settlement_status"] == "superseded"
    assert by_job[other]["settlement_error"] == "forfeited by admin-2"


def test_a_failed_lookup_of_the_customer_pays_nothing_until_it_answers(provider, monkeypatch):
    import db

    def _down(_customer_id):
        raise psycopg.OperationalError("auth database unavailable")

    provider.job(1_000)
    monkeypatch.setattr(db.UserStore, "get_user_by_customer_id", staticmethod(_down))
    assert _accrue(provider) == {"error": 1}
    assert _splits(provider.provider_id) == []


def test_a_balance_row_cannot_be_pending_without_a_withdrawal(provider):
    provider.job(1_000)
    _accrue(provider)
    with pytest.raises(psycopg.errors.CheckViolation):
        with _pool().connection() as conn:
            conn.execute(
                "UPDATE payout_splits SET settlement_status = 'pending' WHERE provider_id = %s",
                (provider.provider_id,),
            )


# ── Withdrawals ──────────────────────────────────────────────────────


def test_below_the_minimum_cannot_withdraw_unless_an_admin_lowers_it(provider, stripe_fake):
    provider.job(500)  # $4.25 earned
    _accrue(provider)
    with pytest.raises(payouts.PayoutError) as caught:
        payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    assert caught.value.reason == "below_minimum"
    assert "Withdrawals start at $20.00" in str(caught.value)

    payouts.set_minimum(provider.provider_id, "1")
    _no_hold(provider.provider_id)
    withdrawal = payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    assert withdrawal["status"] == "paid"
    assert withdrawal["amount_micros"] == 4_250_000
    [transfer] = stripe_fake.transfers
    assert transfer["amount"] == 425 and transfer["destination"] == f"acct_{provider.tag}"
    assert transfer["idempotency_key"].startswith("withdrawal:")


def test_the_first_withdrawal_waits_seven_days_from_the_first_ask(provider, stripe_fake):
    provider.job(10_000)
    _accrue(provider)
    first = payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    assert first["status"] == "held"
    assert {r["settlement_status"] for r in _splits(provider.provider_id)} == {"pending"}
    assert payouts.get_balance(provider.provider_id)["can_withdraw"] is False
    with pytest.raises(payouts.PayoutError) as caught:
        payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    assert caught.value.reason == "withdrawal_open"

    payouts.cancel_withdrawal(first["id"], actor="p", provider_id=provider.provider_id)
    assert {r["settlement_status"] for r in _splits(provider.provider_id)} == {"queued"}
    again = payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    # Cancelling and asking again does not restart the seven days.
    assert again["hold_until"] == first["hold_until"]

    with _pool().connection() as conn:
        conn.execute(
            "UPDATE provider_withdrawals SET hold_until = clock_timestamp() - interval '1 second' "
            "WHERE id = %s",
            (again["id"],),
        )
        conn.commit()
    assert payouts.release_due_withdrawals() == [again["id"]]
    [row] = _rows(
        "SELECT status, stripe_transfer_id FROM provider_withdrawals WHERE id = %s", (again["id"],)
    )
    assert row["status"] == "paid" and row["stripe_transfer_id"] == "tr_1"
    assert {r["settlement_status"] for r in _splits(provider.provider_id)} == {"paid"}
    assert payouts.get_balance(provider.provider_id)["paid_micros"] >= 85_000_000


def test_a_stripe_withdrawal_waits_for_platform_funds_and_never_pays_twice(provider, stripe_fake):
    _no_hold(provider.provider_id)
    provider.job(10_000)
    _accrue(provider)
    stripe_fake.available = 100  # $1.00 on the platform
    withdrawal = payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    assert withdrawal["status"] == "processing"
    assert withdrawal["error"] == "insufficient_platform_balance"
    assert stripe_fake.transfers == []

    stripe_fake.available = 1_000_000
    with _pool().connection() as conn:
        conn.execute(
            "UPDATE provider_withdrawals SET next_attempt_at = NULL WHERE id = %s",
            (withdrawal["id"],),
        )
        conn.commit()
    # A transfer that went through but whose answer was lost.
    stripe_fake.transfers.append(
        {
            "id": "tr_lost",
            "transfer_group": f"withdrawal-{withdrawal['id']}",
            "metadata": {"withdrawal_id": str(withdrawal["id"])},
            "idempotency_key": "other",
        }
    )
    assert payouts.execute_stripe_withdrawals() == {"paid": 1}
    assert len(stripe_fake.transfers) == 1
    [row] = _rows(
        "SELECT status, stripe_transfer_id FROM provider_withdrawals WHERE id = %s",
        (withdrawal["id"],),
    )
    assert row == {"status": "paid", "stripe_transfer_id": "tr_lost"}


def test_a_deduction_comes_off_the_next_stripe_withdrawal_and_blocks_wise(provider, stripe_fake):
    _no_hold(provider.provider_id)
    provider.job(10_000)
    _accrue(provider)
    payouts.add_deduction(provider.provider_id, amount_cad="20", reason="dispute", actor="admin-1")
    balance = payouts.get_balance(provider.provider_id)
    assert balance["available_micros"] == 65_000_000 and balance["deductions_micros"] == -20_000_000

    _link_wise(provider.provider_id)
    with pytest.raises(payouts.PayoutError) as caught:
        payouts.request_withdrawal(provider.provider_id, method="wise", requested_by="p")
    assert caught.value.reason == "deduction_outstanding"

    withdrawal = payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    assert withdrawal["status"] == "paid"
    assert withdrawal["earnings_micros"] == 85_000_000
    assert withdrawal["adjustments_micros"] == -20_000_000
    assert stripe_fake.transfers[0]["amount"] == 6_500
    statement = payouts.withdrawal_statement(withdrawal["id"], provider_id=provider.provider_id)
    assert statement["totals"] == {
        "charged_micros": 100_000_000,
        "platform_subsidy_micros": 0,
        "platform_fee_micros": 15_000_000,
        "earnings_micros": 85_000_000,
        "deductions_micros": -20_000_000,
        "paid_micros": 65_000_000,
    }
    assert statement["reference"] == "tr_1"
    assert statement["deductions"][0]["reason"] == "dispute"
    with pytest.raises(payouts.PayoutError):
        payouts.withdrawal_statement(withdrawal["id"], provider_id="someone-else")


def test_a_withdrawal_far_above_any_before_waits_for_review(provider, stripe_fake):
    _no_hold(provider.provider_id)  # largest paid so far: $100
    provider.job(40_000)  # $340 earned: over $300, three times the largest
    _accrue(provider)
    withdrawal = payouts.request_withdrawal(provider.provider_id, method="stripe", requested_by="p")
    assert withdrawal["status"] == "review"
    assert "$340.00 is over $300.00" in withdrawal["review_reason"]
    assert stripe_fake.transfers == []
    approved = payouts.approve_withdrawal(withdrawal["id"], approver="admin-1")
    assert approved["status"] == "paid" and approved["approved_by"] == "admin-1"


def _link_wise(provider_id: str) -> None:
    with _pool().connection() as conn:
        conn.execute(
            """
            INSERT INTO provider_wise_recipients (
                provider_id, wise_recipient_id, target_currency, recipient_type,
                display_hint, fingerprint, status, payouts_enabled_after, updated_by)
            VALUES (%s, %s, 'CAD', 'interac', 'CAD account ending in 4242', %s, 'active',
                    clock_timestamp() - interval '1 second', 'test')
            """,
            (
                provider_id,
                50_000_000 + int(time.time() * 1000) % 1_000_000,
                uuid.uuid4().hex + uuid.uuid4().hex,
            ),
        )
        conn.commit()


def test_a_wise_withdrawal_rides_the_wise_batch_and_is_paid_when_wise_pays(provider, monkeypatch):
    import wise_payouts

    monkeypatch.setenv("XCELSIOR_WISE_API_TOKEN", "test-wise-token")
    monkeypatch.setenv("XCELSIOR_WISE_PROFILE_ID", "30000000")
    monkeypatch.setenv("XCELSIOR_WISE_ENV", "sandbox")
    _no_hold(provider.provider_id)
    _link_wise(provider.provider_id)
    provider.job(10_000)
    _accrue(provider)

    withdrawal = payouts.request_withdrawal(provider.provider_id, method="wise", requested_by="p")
    assert withdrawal["status"] == "processing"
    [row] = _splits(provider.provider_id)
    assert row["payment_rail"] == "wise" and row["withdrawal_id"] == withdrawal["id"]
    assert row["settlement_status"] == "in_transit"
    [payout] = _rows(
        "SELECT id, amount_micros, status FROM wise_payouts WHERE provider_id = %s",
        (provider.provider_id,),
    )
    assert payout["amount_micros"] == 85_000_000 and payout["status"] == "pending_approval"
    assert payouts.sync_wise_withdrawals() == []

    with _pool().connection() as conn:
        conn.execute(
            "UPDATE payout_splits SET settlement_status = 'paid', settled_at = clock_timestamp() "
            "WHERE wise_payout_id = %s",
            (payout["id"],),
        )
        conn.commit()
    assert payouts.sync_wise_withdrawals() == [withdrawal["id"]]
    # One minimum on every rail: Wise states the one the withdrawal was checked against.
    minimum = payouts.get_balance(provider.provider_id)["minimum_micros"]
    status = wise_payouts.get_recipient_status(provider.provider_id)
    assert status["minimum_payout_cad"] * 1_000_000 == minimum


def test_automatic_withdrawals_run_on_mondays_once_a_week(provider, stripe_fake):
    """An operator-tier provider (no tier recorded) is paid on Mondays; other
    levels' days are in tests/test_the_ladder_sets_only_how_often_a_host_is_paid.py."""
    _no_hold(provider.provider_id)
    provider.job(10_000)
    _accrue(provider)
    with pytest.raises(payouts.PayoutError):
        payouts.set_payout_settings(provider.provider_id, auto_withdraw=True, payout_method="")
    payouts.set_payout_settings(provider.provider_id, auto_withdraw=True, payout_method="stripe")

    tuesday = dt.datetime(2026, 12, 8, 12, tzinfo=dt.timezone.utc)
    monday = dt.datetime(2026, 12, 14, 9, tzinfo=dt.timezone.utc)
    assert payouts.get_balance(provider.provider_id)["auto_withdraw_days"] == [0]
    assert payouts.auto_withdraw_cycle(now=tuesday).get("requested") is None
    assert not [
        w
        for w in payouts.get_balance(provider.provider_id)["withdrawals"]
        if w["requested_by"] == "auto"
    ]
    assert payouts.auto_withdraw_cycle(now=monday).get("requested") == 1
    provider.job(10_000)
    _accrue(provider)
    assert payouts.auto_withdraw_cycle(now=monday).get("duplicate") == 1
    [w] = [
        w
        for w in payouts.get_balance(provider.provider_id)["withdrawals"]
        if w["requested_by"] == "auto"
    ]
    assert w["status"] == "paid" and w["amount_micros"] == 85_000_000


# ── Routes ───────────────────────────────────────────────────────────


def test_no_provider_payout_route_accepts_an_amount():
    import routes.payouts as routes_payouts

    seen: set[str] = set()
    for route in routes_payouts.router.routes:
        if route.path.startswith("/api/admin/"):
            continue  # an admin's deduction is the one amount anyone types
        names = {p.name for p in route.dependant.query_params + route.dependant.path_params}
        for body in route.dependant.body_params:
            names |= set(getattr(body.field_info.annotation, "model_fields", {}) or {})
        assert not {
            n for n in names if "amount" in n or "micros" in n or n.endswith("_cad")
        }, route.path
        seen.update(names)
    assert {"method", "auto_withdraw", "payout_method", "withdrawal_id"} <= seen


@pytest.mark.parametrize("auth_type", ["api_key", "master_token", "agent_api_key"])
def test_a_key_or_token_can_read_the_balance_but_not_withdraw(monkeypatch, auth_type):
    from fastapi import HTTPException

    import routes.payouts as routes_payouts

    user = {"user_id": "user-1", "auth_type": auth_type}
    monkeypatch.setattr(routes_payouts, "_require_provider_access", lambda _r, _p: user)
    monkeypatch.setattr(routes_payouts, "_require_scope", lambda _u, _s: None)
    monkeypatch.setattr(payouts, "request_withdrawal", lambda *a, **k: pytest.fail("withdrew"))
    with pytest.raises(HTTPException) as caught:
        routes_payouts.api_provider_withdraw(
            "provider-1", routes_payouts.WithdrawRequest(method="stripe"), object()
        )
    assert caught.value.status_code == 403


def test_a_wise_withdrawal_can_be_cancelled_until_wise_batches_it(provider, monkeypatch):
    monkeypatch.delenv("XCELSIOR_WISE_API_TOKEN", raising=False)  # no batch runs
    _no_hold(provider.provider_id)
    _link_wise(provider.provider_id)
    provider.job(10_000)
    _accrue(provider)
    withdrawal = payouts.request_withdrawal(provider.provider_id, method="wise", requested_by="p")
    [row] = _splits(provider.provider_id)
    assert (row["payment_rail"], row["settlement_status"]) == ("wise", "queued")

    payouts.cancel_withdrawal(withdrawal["id"], actor="p", provider_id=provider.provider_id)
    [row] = _splits(provider.provider_id)
    assert (row["payment_rail"], row["settlement_status"], row["withdrawal_id"]) == (
        "balance",
        "queued",
        None,
    )
    assert payouts.get_balance(provider.provider_id)["available_micros"] == 85_000_000


def test_held_earnings_are_listed_for_an_admin(provider):
    job = provider.job(1_000, status="failed", phase="failed", failure_code="stuck-no-progress")
    _accrue(provider)
    held = [h for h in payouts.list_held_earnings() if h["job_id"] == job]
    assert held == [
        {
            "job_id": job,
            "provider_id": provider.provider_id,
            "customer_id": f"customer-pay-{provider.tag}",
            "earnings_micros": 8_500_000,
            "charged_micros": 10_000_000,
            "platform_subsidy_micros": 0,
            "fault": "unknown",
            "created_at": held[0]["created_at"],
        }
    ]


def test_the_default_withdrawal_minimum_is_twenty_dollars():
    """The owner's decision (2026-12-08, plan D29, kept within $12 to $20 on
    2026-12-19): the pricing config's minimum as seeded."""
    assert payouts.default_minimum_micros() == 20_000_000
