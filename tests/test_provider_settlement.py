"""A host's earning is accrued from exact evidence: the charges equal the meters, and the rate is frozen.

The per-job settlement this file once drove on Stripe, PayPal and Wise is
deleted (Phase 6); the balance accrual is the one path, and these are its
evidence checks.
"""

from __future__ import annotations

import inspect
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from psycopg.rows import dict_row

from provider_settlement import payout_split_from_earnings
import double_entry
from tests._db_helpers import insert_host_row
from tests._ledger import fund


def _pool():
    from db import _get_pg_pool

    return _get_pg_pool()


def _require_080() -> None:
    with _pool().connection() as conn:
        exists = conn.execute("""
            SELECT 1
              FROM information_schema.columns
             WHERE table_name = 'payout_splits'
               AND column_name = 'settlement_key'
            """).fetchone()
    if not exists:
        pytest.skip("migration 080 is not installed on the test database")


@pytest.fixture
def settlement_authority(request):
    """One finished job a renter paid for by card, metered and charged.

    Parametrize indirectly with a micros amount to charge something other
    than $10.005.
    """
    _require_080()
    suffix = uuid.uuid4().hex[:12]
    provider_id = f"provider-settle-{suffix}"
    customer_id = f"customer-settle-{suffix}"
    host_id = f"host-settle-{suffix}"
    job_id = f"job-settle-{suffix}"
    meter_id = f"meter-settle-{suffix}"
    # $10.005 by default -> one explicit rail-cent adjustment.
    source_micros = getattr(request, "param", 10_005_000)
    now = time.time()

    with _pool().connection() as conn:
        conn.row_factory = dict_row
        conn.execute(
            """
            INSERT INTO provider_accounts (
                provider_id, provider_type, stripe_account_id, status,
                email, legal_name, country, province, created_at,
                default_currency, paypal_status, paypal_merchant_id
            )
            VALUES (%s, 'individual', %s, 'active', %s, 'Settlement Provider',
                    'CA', 'ON', %s, 'cad', 'active', %s)
            """,
            (
                provider_id,
                f"acct_{suffix}",
                f"{provider_id}@example.test",
                now,
                f"merchant-{suffix}",
            ),
        )
        insert_host_row(
            conn,
            host_id,
            status="active",
            registered_at=now,
            payload=f'{{"provider_id":"{provider_id}","owner":"{provider_id}"}}',
            provider_id=provider_id,
            owner_id=provider_id,
            country="CA",
            province="ON",
            admission_state="admitted",
            administrative_state="admitted",
            availability_state="ready",
        )
        conn.execute(
            """
            INSERT INTO jobs (
                job_id, status, priority, submitted_at, host_id, payload,
                tenant_id, owner_id, desired_state, phase
            , effective_priority, queued_at)
            VALUES (%s, 'completed', 0, %s, %s, %s::jsonb,
                    %s, %s, 'stopped', 'succeeded', 0, NULL)
            """,
            (
                job_id,
                now - 60,
                host_id,
                f'{{"owner":"{customer_id}"}}',
                customer_id,
                customer_id,
            ),
        )
        fund(conn, customer_id, source_micros, kind="paid", now=now - 2)
        double_entry.post_charge(
            conn,
            customer_id,
            source_micros,
            description="settlement test charge",
            job_id=job_id,
            now=now - 1,
        )
        conn.execute(
            """
            INSERT INTO usage_meters (
                meter_id, job_id, host_id, owner,
                started_at, completed_at, duration_sec, gpu_seconds,
                total_cost_micros, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, 60, 60, %s, %s)
            """,
            (
                meter_id,
                job_id,
                host_id,
                customer_id,
                now - 60,
                now,
                source_micros,
                now,
            ),
        )
        conn.commit()

    authority = {
        "provider_id": provider_id,
        "customer_id": customer_id,
        "host_id": host_id,
        "job_id": job_id,
        "meter_id": meter_id,
        "source_micros": source_micros,
    }
    yield authority

    with _pool().connection() as conn:
        conn.execute("DELETE FROM payout_splits WHERE job_id = %s", (job_id,))
        conn.execute("DELETE FROM usage_meters WHERE meter_id = %s", (meter_id,))
        conn.execute("DELETE FROM job_attempts WHERE job_id = %s", (job_id,))
        conn.execute("DELETE FROM jobs WHERE job_id = %s", (job_id,))
        conn.execute("DELETE FROM hosts WHERE host_id = %s", (host_id,))
        conn.execute(
            "DELETE FROM provider_accounts WHERE provider_id = %s",
            (provider_id,),
        )
        conn.commit()


def _attempt(
    a: dict, *, host_rate: int = 96_000_000, take: int = 2000, list_rate: int = 120_000_000
) -> str:
    """Place the fixture's run on an attempt at a frozen rate per GPU-hour, as a placement does."""
    attempt_id = str(uuid.uuid4())
    with _pool().connection() as conn:
        conn.execute(
            """
            INSERT INTO job_attempts (
                attempt_id, job_id, attempt_number, status, host_id,
                fencing_token, failure_code, failure_details,
                billed_gpu_count, max_rate_micros, customer_rate_micros,
                list_rate_micros, host_rate_micros, payout_topup_micros,
                take_rate_bp)
            VALUES (%s, %s, 1, 'succeeded', %s, %s, '', '{}'::jsonb,
                    1, %s, %s, %s, %s, 0, %s)
            """,
            (
                attempt_id,
                a["job_id"],
                a["host_id"],
                uuid.uuid4().int % 2**62,
                list_rate,
                list_rate,
                list_rate,
                host_rate,
                take,
            ),
        )
        conn.execute(
            "UPDATE usage_meters SET attempt_id = %s WHERE meter_id = %s",
            (attempt_id, a["meter_id"]),
        )
        conn.commit()
    return attempt_id


def _accrue(a: dict) -> str:
    import provider_payouts

    with _pool().connection() as conn:
        conn.row_factory = dict_row
        result = provider_payouts._accrue_job(conn, a["job_id"])
        conn.commit()
    return result


def _splits(a: dict) -> list[dict]:
    with _pool().connection() as conn:
        conn.row_factory = dict_row
        return conn.execute(
            "SELECT * FROM payout_splits WHERE job_id = %s ORDER BY id", (a["job_id"],)
        ).fetchall()


def test_a_split_has_zero_residual_and_an_explicit_cent_adjustment():
    split = payout_split_from_earnings(10_005_000, 8_500_000, cut_bps=1500, tax_bps=1300)
    assert split.source_total_micros == 10_005_000
    assert split.total_micros == 10_010_000
    assert split.rounding_adjustment_micros == 5_000
    assert split.provider_share_micros == 8_500_000
    assert split.platform_share_micros == 1_510_000
    assert split.provider_share_micros + split.platform_share_micros == split.total_micros
    assert split.gst_hst_micros == 1_300_000


def test_a_split_of_an_earning_above_the_charge_says_what_the_platform_paid():
    split = payout_split_from_earnings(1_000_000, 1_600_000, cut_bps=2000, tax_bps=0)
    assert (split.total_micros, split.provider_share_micros) == (1_600_000, 1_600_000)
    assert (split.platform_share_micros, split.platform_subsidy_micros) == (0, 600_000)


def test_a_split_that_earned_no_cent_gives_the_platform_the_charge():
    split = payout_split_from_earnings(8_000, 0, cut_bps=2000, tax_bps=0)
    assert (split.provider_share_micros, split.platform_share_micros) == (0, 10_000)
    assert split.rounding_adjustment_micros == 2_000


def test_the_accrual_takes_money_owner_currency_and_tax_from_postgres(settlement_authority):
    a = settlement_authority
    # $10.005 a minute is $600.30 an hour; the host's 85% of it, $510.255, earns
    # $8.50425 in the minute, rounded down to $8.50.
    _attempt(a, host_rate=510_255_000, take=1500, list_rate=600_300_000)
    assert _accrue(a) == "accrued"
    [row] = _splits(a)
    assert row["customer_id"] == a["customer_id"]
    assert row["currency"] == "CAD"
    assert row["source_total_micros"] == a["source_micros"]
    assert row["provider_share_micros"] == 8_500_000  # $8.50, rounded down
    assert row["provider_share_micros"] + row["platform_share_micros"] == row["total_micros"]
    assert row["tax_rate_bps"] == 1300


def test_the_accrual_earns_the_attempts_frozen_host_rate(settlement_authority):
    a = settlement_authority
    attempt_id = _attempt(a)
    assert _accrue(a) == "accrued"
    [row] = _splits(a)
    assert row["source_total_micros"] == a["source_micros"]
    assert row["provider_share_micros"] == 1_600_000  # $96/hr for a minute
    assert row["platform_subsidy_micros"] == 0
    assert str(row["attempt_id"]) == attempt_id


def test_a_run_from_before_rates_were_frozen_earns_nothing_new(settlement_authority):
    """The charge x (1 - cut) formula is deleted: a run with no host rate is refused."""
    a = settlement_authority
    assert _accrue(a) == "no_frozen_host_rate"
    assert _splits(a) == []


@pytest.mark.parametrize("completion", [None, 0])
def test_the_accrual_refuses_open_usage_even_with_a_matching_charge(
    settlement_authority, completion
):
    a = settlement_authority
    _attempt(a)
    with _pool().connection() as conn:
        conn.execute(
            "UPDATE usage_meters SET completed_at=%s WHERE meter_id=%s", (completion, a["meter_id"])
        )
        conn.commit()
    assert _accrue(a) == "open_usage_meter"
    assert _splits(a) == []


@pytest.mark.parametrize("meter_drift_micros", [1, -1])
def test_a_host_is_not_paid_while_the_charges_and_the_meter_differ_by_a_micro(
    settlement_authority, meter_drift_micros
):
    """Phase 0 pin (invariant I9): host pay waits for charges to equal the meter exactly."""
    a = settlement_authority
    _attempt(a)
    with _pool().connection() as conn:
        conn.execute(
            "UPDATE usage_meters SET total_cost_micros=total_cost_micros+%s WHERE meter_id=%s",
            (meter_drift_micros, a["meter_id"]),
        )
        conn.commit()
    assert _accrue(a) == "billing_not_reconciled"
    assert _splits(a) == []


def test_two_sweeps_at_once_accrue_a_run_once(settlement_authority):
    a = settlement_authority
    _attempt(a)
    barrier = threading.Barrier(2)

    def sweep() -> str:
        barrier.wait()
        return _accrue(a)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = sorted(pool.map(lambda _i: sweep(), range(2)))
    assert results == ["accrued", "nothing"]
    assert len(_splits(a)) == 1


def test_payout_api_signature_has_no_caller_amount():
    from routes.billing import PayPalMarketplaceCreateRequest
    from routes.providers import api_provider_payout

    assert "total_cad" not in inspect.signature(api_provider_payout).parameters
    request = PayPalMarketplaceCreateRequest(
        customer_id="customer",
        provider_id="provider",
        job_id="job",
        amount_cad=9_999_999,
    )
    assert "amount_cad" not in request.model_dump()


def test_the_payout_tool_publishes_the_idempotency_this_file_proves():
    """`request_provider_payout` advertises `idempotency: "keyed"`.

    Gate P6's wording is *"a payout is bound to job, amount, currency,
    destination state, and idempotency key. Replay produces one payout"*. The
    tool once settled one job, and the evidence was the rest of this file: the
    settlement lock, `ON CONFLICT (settlement_key) DO NOTHING` and the per-job
    `provider-settlement:{job_id}`. It now withdraws the whole balance, so the
    evidence is in `test_provider_payouts.py`: the provider row is locked, a
    second withdrawal while one is open is refused (`withdrawal_open`), and
    the rail gets the withdrawal's own `withdrawal:` key. Every row the balance
    is made of still carries this file's `settlement_key`.

    The claim and its evidence live in different languages and different
    directories, so nothing otherwise stops the contract being relaxed to
    `"none"`, or tightened elsewhere, without anyone revisiting these tests. If
    this fails, decide which side is wrong before changing either — a write that
    advertises "retrying is free" when it is not is the defect that put seven
    tools in the Unreleased changelog's Breaking section.
    """
    import pathlib
    import re

    # Read from the contract, not tool-surface.json: since 2026-11-24 the
    # public connector does not publish this tool (Connectors Directory money
    # rule). It is still served on the operator profile and to agent keys that
    # hold providers:write, with this contract.
    mcp = pathlib.Path(__file__).resolve().parent.parent / "api" / "mcp" / "src"
    row = re.search(
        r"^  request_provider_payout: \{([^}]*)\}",
        (mcp / "tools" / "contracts.ts").read_text(encoding="utf-8"),
        re.M,
    )
    assert row, "request_provider_payout has no row in contracts.ts"
    assert 'idempotency: "keyed"' in row[1], (
        f"the payout tool's contract now says {row[1].strip()!r}, "
        "which disagrees with the settlement guarantees this file asserts"
    )
    scopes = (mcp / "auth" / "scopes.ts").read_text(encoding="utf-8")
    assert re.search(
        r"request_provider_payout:[^\n]*providers:write", scopes
    ), "request_provider_payout no longer requires providers:write"
