"""Authoritative provider settlement: exact money, rails, and concurrency."""

from __future__ import annotations

import inspect
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from psycopg.rows import dict_row

import paypal_connect
import stripe_connect
from provider_settlement import (
    SettlementConflict,
    SettlementNotEligible,
    SettlementNotFound,
    claim_settlements,
    get_settlement,
    prepare_settlement,
    split_source_micros,
)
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


def test_exact_split_has_zero_residual_and_explicit_cent_adjustment():
    split = split_source_micros(10_005_000, cut_bps=1500, tax_bps=1300)
    assert split.source_total_micros == 10_005_000
    assert split.total_micros == 10_010_000
    assert split.rounding_adjustment_micros == 5_000
    assert split.provider_share_micros == 8_510_000
    assert split.platform_share_micros == 1_500_000
    assert split.provider_share_micros + split.platform_share_micros == split.total_micros
    assert split.gst_hst_micros == 1_300_000


def test_prepare_derives_money_owner_currency_and_tax_from_postgres(
    settlement_authority,
):
    authority = settlement_authority
    with _pool().connection() as conn:
        conn.row_factory = dict_row
        row = prepare_settlement(
            conn,
            job_id=authority["job_id"],
            provider_id=authority["provider_id"],
            rail="stripe",
            expected_customer_id=authority["customer_id"],
            cut_bps=1500,
        )
        conn.commit()

    assert row["customer_id"] == authority["customer_id"]
    assert row["currency"] == "CAD"
    assert row["source_total_micros"] == authority["source_micros"]
    assert row["total_micros"] == 10_010_000
    assert row["provider_share_micros"] + row["platform_share_micros"] == row["total_micros"]
    assert row["tax_rate_bps"] == 1300
    assert row["settlement_key"] == f"provider-job:{authority['job_id']}"


def test_prepare_uses_the_attempts_frozen_host_rate(settlement_authority):
    a = settlement_authority
    with _pool().connection() as conn:
        conn.row_factory = dict_row
        attempt_id = str(uuid.uuid4())
        conn.execute(
            """
            INSERT INTO job_attempts (
                attempt_id, job_id, attempt_number, status, host_id,
                fencing_token, failure_code, failure_details,
                billed_gpu_count, max_rate_micros, customer_rate_micros,
                list_rate_micros, host_rate_micros, payout_topup_micros,
                take_rate_bp)
            VALUES (%s, %s, 1, 'succeeded', %s, %s, '', '{}'::jsonb,
                    1, 10000000, 10000000, 120000000, 96000000, 0, 2000)
            """,
            (
                attempt_id,
                a["job_id"],
                a["host_id"],
                uuid.uuid4().int % 2**62,
            ),
        )
        conn.execute(
            "UPDATE usage_meters SET attempt_id=%s WHERE meter_id=%s",
            (attempt_id, a["meter_id"]),
        )
        row = prepare_settlement(
            conn,
            job_id=a["job_id"],
            provider_id=a["provider_id"],
            rail="stripe",
        )
        conn.commit()
    assert row["source_total_micros"] == a["source_micros"]
    assert row["provider_share_micros"] == 1_600_000
    assert row["platform_subsidy_micros"] == 0
    assert row["attempt_id"] == attempt_id


@pytest.mark.parametrize("completion", [None, 0])
def test_provider_settlement_refuses_open_usage_even_with_matching_charge(
    settlement_authority, completion
):
    a = settlement_authority
    with _pool().connection() as conn:
        conn.row_factory = dict_row
        conn.execute(
            "UPDATE usage_meters SET completed_at=%s WHERE meter_id=%s", (completion, a["meter_id"])
        )
        with pytest.raises(SettlementNotEligible, match="All attempt usage must be terminal"):
            prepare_settlement(
                conn, job_id=a["job_id"], provider_id=a["provider_id"], rail="stripe"
            )
        assert (
            conn.execute(
                "SELECT count(*) AS n FROM payout_splits WHERE job_id=%s", (a["job_id"],)
            ).fetchone()["n"]
            == 0
        )


@pytest.mark.parametrize("meter_drift_micros", [1, -1])
def test_a_host_is_not_paid_while_the_charges_and_the_meter_differ_by_a_micro(
    settlement_authority, meter_drift_micros
):
    """Phase 0 pin (invariant I9): host pay waits for charges to equal the meter exactly.

    Only the meter moves here, so the same test holds when the ledger replaces
    the wallet rows that record the charge.
    """
    a = settlement_authority
    with _pool().connection() as conn:
        conn.row_factory = dict_row
        conn.execute(
            "UPDATE usage_meters SET total_cost_micros=total_cost_micros+%s WHERE meter_id=%s",
            (meter_drift_micros, a["meter_id"]),
        )
        with pytest.raises(SettlementNotEligible, match="do not reconcile") as refused:
            prepare_settlement(
                conn,
                job_id=a["job_id"],
                provider_id=a["provider_id"],
                rail="stripe",
                expected_customer_id=a["customer_id"],
                cut_bps=1500,
            )
        assert refused.value.reason == "billing_not_reconciled"
        assert (
            conn.execute(
                "SELECT count(*) AS n FROM payout_splits WHERE job_id=%s", (a["job_id"],)
            ).fetchone()["n"]
            == 0
        )


@pytest.mark.parametrize("settlement_authority", [4_000], indirect=True)
def test_a_charge_under_one_cent_is_not_eligible_rather_than_an_error(settlement_authority):
    """A launch canary's minute costs a fraction of a cent: the payout route
    answered 500 with split_source_micros's ValueError (2026-12-08)."""
    a = settlement_authority
    with _pool().connection() as conn:
        conn.row_factory = dict_row
        with pytest.raises(SettlementNotEligible) as refused:
            prepare_settlement(conn, job_id=a["job_id"], provider_id=a["provider_id"], rail="wise")
        assert refused.value.reason == "below_minimum_unit"
        assert refused.value.status_code == 409
        conn.rollback()


def test_customer_and_provider_authorization_are_checked_in_authority_query(
    settlement_authority,
):
    authority = settlement_authority
    with _pool().connection() as conn:
        conn.row_factory = dict_row
        with pytest.raises(SettlementNotFound):
            prepare_settlement(
                conn,
                job_id=authority["job_id"],
                provider_id="another-provider",
                rail="stripe",
            )
        conn.rollback()
    with _pool().connection() as conn:
        conn.row_factory = dict_row
        with pytest.raises(SettlementNotFound):
            prepare_settlement(
                conn,
                job_id=authority["job_id"],
                provider_id=authority["provider_id"],
                rail="paypal",
                expected_customer_id="another-customer",
            )
        conn.rollback()


def test_concurrent_cross_rail_prepare_creates_one_settlement(
    settlement_authority,
):
    authority = settlement_authority
    barrier = threading.Barrier(2)

    def _prepare(rail: str) -> str:
        barrier.wait(timeout=5)
        try:
            with _pool().connection() as conn:
                conn.row_factory = dict_row
                prepare_settlement(
                    conn,
                    job_id=authority["job_id"],
                    provider_id=authority["provider_id"],
                    rail=rail,
                    expected_customer_id=authority["customer_id"],
                )
                conn.commit()
            return f"created:{rail}"
        except SettlementConflict:
            return f"conflict:{rail}"

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(_prepare, ("stripe", "paypal")))
    assert sum(value.startswith("created:") for value in outcomes) == 1
    assert sum(value.startswith("conflict:") for value in outcomes) == 1

    with _pool().connection() as conn:
        count = conn.execute(
            "SELECT count(*) FROM payout_splits WHERE settlement_key = %s",
            (f"provider-job:{authority['job_id']}",),
        ).fetchone()[0]
    assert count == 1


def test_concurrent_workers_claim_a_settlement_once(settlement_authority):
    authority = settlement_authority
    with _pool().connection() as conn:
        conn.row_factory = dict_row
        prepare_settlement(
            conn,
            job_id=authority["job_id"],
            provider_id=authority["provider_id"],
            rail="stripe",
        )
        conn.commit()

    barrier = threading.Barrier(2)

    def _claim(owner: str) -> list[dict]:
        barrier.wait(timeout=5)
        with _pool().connection() as conn:
            conn.row_factory = dict_row
            rows = claim_settlements(
                conn,
                rail="stripe",
                owner=owner,
                limit=1,
                job_id=authority["job_id"],
            )
            conn.commit()
            return rows

    with ThreadPoolExecutor(max_workers=2) as executor:
        claims = list(executor.map(_claim, ("worker-a", "worker-b")))
    assert sorted(len(rows) for rows in claims) == [0, 1]
    winner = next(rows[0] for rows in claims if rows)
    assert winner["settlement_status"] == "processing"
    assert winner["claim_token"]
    assert winner["claim_expires_at"] is not None


def test_expired_processing_lease_is_reclaimed(settlement_authority):
    authority = settlement_authority
    with _pool().connection() as conn:
        conn.row_factory = dict_row
        prepare_settlement(
            conn,
            job_id=authority["job_id"],
            provider_id=authority["provider_id"],
            rail="stripe",
        )
        first = claim_settlements(
            conn,
            rail="stripe",
            owner="worker-before-crash",
            limit=1,
            job_id=authority["job_id"],
        )[0]
        conn.execute(
            """
            UPDATE payout_splits
               SET claim_expires_at = clock_timestamp() - interval '1 second'
             WHERE id = %s
            """,
            (first["id"],),
        )
        conn.commit()

    with _pool().connection() as conn:
        conn.row_factory = dict_row
        reclaimed = claim_settlements(
            conn,
            rail="stripe",
            owner="recovery-worker",
            limit=1,
            job_id=authority["job_id"],
        )
        conn.commit()

    assert len(reclaimed) == 1
    assert reclaimed[0]["claim_owner"] == "recovery-worker"
    assert reclaimed[0]["claim_token"] != first["claim_token"]
    assert reclaimed[0]["attempt_count"] == 2


def test_stripe_transfer_uses_exact_db_amount_and_is_idempotent(
    settlement_authority,
    monkeypatch,
):
    authority = settlement_authority
    fake_stripe = MagicMock()
    fake_stripe.Balance.retrieve.return_value = SimpleNamespace(
        available=[{"currency": "cad", "amount": 100_000}]
    )
    fake_stripe.Transfer.create.return_value = SimpleNamespace(id="tr_exact_080")
    monkeypatch.setattr(stripe_connect, "STRIPE_ENABLED", True)
    monkeypatch.setattr(stripe_connect, "stripe", fake_stripe)

    manager = stripe_connect.StripeConnectManager()
    first = manager.split_payout(authority["job_id"], authority["provider_id"])
    second = manager.split_payout(authority["job_id"], authority["provider_id"])

    assert first["settlement_status"] == "paid"
    assert first["source_total_micros"] == authority["source_micros"]
    assert first["provider_share_micros"] == 8_010_000
    assert second["stripe_transfer_id"] == "tr_exact_080"
    assert "claim_token" not in first
    assert "rail_idempotency_key" not in first
    fake_stripe.Transfer.create.assert_called_once()
    kwargs = fake_stripe.Transfer.create.call_args.kwargs
    assert kwargs["amount"] == 801
    assert kwargs["currency"] == "cad"
    assert kwargs["idempotency_key"] == f"provider-settlement:{authority['job_id']}"


def test_paypal_order_and_capture_use_persisted_exact_authority(
    settlement_authority,
    monkeypatch,
):
    authority = settlement_authority
    order_id = f"ORDER-{uuid.uuid4().hex[:10]}"
    capture_id = f"CAPTURE-{uuid.uuid4().hex[:10]}"
    posts: list[tuple[str, dict]] = []

    class Response:
        def __init__(self, payload: dict, status_code: int = 200):
            self._payload = payload
            self.status_code = status_code
            self.text = ""

        def json(self):
            return self._payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError("http error")

    approved = {
        "status": "APPROVED",
        "purchase_units": [
            {
                "custom_id": f"{authority['provider_id']}:{authority['job_id']}",
                "amount": {"currency_code": "CAD", "value": "10.01"},
            }
        ],
    }
    completed = {
        "status": "COMPLETED",
        "purchase_units": [
            {
                "custom_id": f"{authority['provider_id']}:{authority['job_id']}",
                "amount": {"currency_code": "CAD", "value": "10.01"},
                "payments": {
                    "captures": [
                        {
                            "id": capture_id,
                            "amount": {"currency_code": "CAD", "value": "10.01"},
                        }
                    ]
                },
            }
        ],
    }

    def _post(url: str, **kwargs):
        posts.append((url, kwargs))
        if url.endswith("/capture"):
            return Response(completed)
        return Response({"id": order_id})

    monkeypatch.setattr(paypal_connect, "PAYPAL_ENABLED", True)
    monkeypatch.setattr(paypal_connect, "_access_token", lambda: "paypal-token")
    monkeypatch.setattr(paypal_connect.httpx, "post", _post)
    monkeypatch.setattr(
        paypal_connect.httpx,
        "get",
        lambda *args, **kwargs: Response(approved),
    )

    manager = paypal_connect.PayPalConnectManager()
    created = manager.create_marketplace_order(
        authority["provider_id"],
        authority["job_id"],
        expected_customer_id=authority["customer_id"],
    )
    purchase = posts[0][1]["json"]["purchase_units"][0]
    assert created["order_id"] == order_id
    assert purchase["amount"]["value"] == "10.01"
    assert purchase["payment_instruction"]["platform_fees"][0]["amount"]["value"] == "2.00"
    assert (
        posts[0][1]["headers"]["PayPal-Request-Id"] == f"provider-settlement:{authority['job_id']}"
    )

    paid = manager.capture_marketplace_order(
        authority["provider_id"],
        order_id,
        expected_customer_id=authority["customer_id"],
    )
    replay = manager.capture_marketplace_order(
        authority["provider_id"],
        order_id,
        expected_customer_id=authority["customer_id"],
    )
    assert paid["settlement_status"] == "paid"
    assert paid["paypal_capture_id"] == capture_id
    assert replay["capture_id"] == capture_id
    assert sum(url.endswith("/capture") for url, _kwargs in posts) == 1

    with _pool().connection() as conn:
        conn.row_factory = dict_row
        with pytest.raises(SettlementConflict, match="already bound"):
            prepare_settlement(
                conn,
                job_id=authority["job_id"],
                provider_id=authority["provider_id"],
                rail="stripe",
            )
        conn.rollback()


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
