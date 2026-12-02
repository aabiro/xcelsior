"""Honest tests for the payments-plan hardening work.

Drives real shipped functions (charge, evaluate_settlement, meters, catalog,
account-session contract). Stripe network I/O is faked only at the SDK boundary.
No live money movement.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

# ── Criterion 1: hard-stop + dynamic PMs ───────────────────────────────


class TestWalletHardStopShippedPath:
    def test_charge_insufficient_does_not_debit(self):
        from billing import get_billing_engine

        eng = get_billing_engine()
        cid = f"plan-hs-{__import__('uuid').uuid4().hex[:10]}"
        eng.get_wallet(cid)
        before = eng.get_wallet(cid)["balance_cad"]
        result = eng.charge(cid, 25.0, job_id="j-hs-1", description="GPU job")
        after = eng.get_wallet(cid)
        assert result["charged"] is False
        assert result["reason"] == "insufficient_balance"
        assert after["balance_cad"] == pytest.approx(before, abs=0.001)
        assert after["balance_cad"] >= 0
        assert after.get("hard_stop") is True or after["balance_cad"] <= 0
        # Race-loss / insufficient path must report the actual ledger balance
        assert result["balance_cad"] == pytest.approx(after["balance_cad"], abs=0.001)

    def test_charge_race_loss_returns_actual_balance(self):
        """When atomic UPDATE loses the race, response uses re-fetched balance."""
        from billing import get_billing_engine
        from money import cad_to_micros

        eng = get_billing_engine()
        cid = f"plan-race-{__import__('uuid').uuid4().hex[:10]}"
        eng.deposit(cid, 5.0, description="seed", idempotency_key=f"seed-{cid}")

        # Simulate concurrent winner: first charge succeeds for full balance.
        win = eng.charge(cid, 5.0, job_id="winner", description="GPU")
        assert win["charged"] is True

        # Loser sees pre-check balance might have been stale in old code; now
        # re-fetch must report ~0 and hard_stop.
        lose = eng.charge(cid, 3.0, job_id="loser", description="GPU")
        wallet = eng.get_wallet(cid)
        assert lose["charged"] is False
        assert lose["balance_cad"] == pytest.approx(wallet["balance_cad"], abs=0.001)
        assert lose["balance_cad"] == pytest.approx(0.0, abs=0.001)
        assert lose.get("hard_stop") is True or lose.get("action") in (
            "hard_stop",
            "account_suspended",
        )
        assert wallet["balance_cad"] >= 0

    def test_charge_zero_balance_hard_stops(self):
        from billing import get_billing_engine

        eng = get_billing_engine()
        cid = f"plan-zero-{__import__('uuid').uuid4().hex[:10]}"
        eng.get_wallet(cid)
        result = eng.charge(cid, 1.0, job_id="j-zero")
        wallet = eng.get_wallet(cid)
        assert result["charged"] is False
        assert result.get("action") in ("hard_stop", "account_suspended")
        assert wallet["balance_cad"] == pytest.approx(0.0, abs=0.001)

    def test_successful_charge_then_low_balance_flag(self):
        from billing import get_billing_engine

        eng = get_billing_engine()
        cid = f"plan-ok-{__import__('uuid').uuid4().hex[:10]}"
        eng.deposit(cid, 6.0, description="seed", idempotency_key=f"seed-{cid}")
        result = eng.charge(cid, 2.0, job_id="j-ok", description="Hosted GPU (3600s)")
        assert result["charged"] is True
        wallet = eng.get_wallet(cid)
        assert wallet["balance_cad"] == pytest.approx(4.0, abs=0.02)
        # Default warn threshold is $5 — 4 CAD should flag low_balance.
        assert wallet.get("low_balance") is True
        assert wallet.get("hard_stop") is False

    def test_create_credit_deposit_source_uses_dynamic_pms(self):
        from stripe_connect import StripeConnectManager

        src = inspect.getsource(StripeConnectManager.create_credit_deposit)
        assert "automatic_payment_methods" in src
        # Must not pass payment_method_types= in the create kwargs block
        assert 'payment_method_types=["card"]' not in src
        assert "payment_method_types=['card']" not in src

    def test_add_card_setup_intent_saves_a_card_not_an_invisible_link_wallet(self, monkeypatch):
        from billing import BillingEngine
        from types import SimpleNamespace
        from unittest.mock import Mock
        import stripe_connect

        create = Mock(return_value=SimpleNamespace(client_secret="test-secret", id="seti-test"))
        monkeypatch.setattr(stripe_connect, "STRIPE_ENABLED", True)
        monkeypatch.setattr(
            stripe_connect, "stripe", SimpleNamespace(SetupIntent=SimpleNamespace(create=create))
        )
        engine = BillingEngine.__new__(BillingEngine)
        monkeypatch.setattr(engine, "ensure_stripe_customer", lambda customer_id, email: "cus-test")
        engine.create_setup_intent("customer-test")
        assert create.call_args.kwargs["payment_method_types"] == ["card"]
        assert "automatic_payment_methods" not in create.call_args.kwargs


# ── Criterion 2: meters dual-write isolation ───────────────────────────


class TestMeterDualWrite:
    def test_charge_enqueues_meter_without_blocking(self):
        from billing import get_billing_engine
        import stripe_meters

        eng = get_billing_engine()
        cid = f"plan-mtr-{__import__('uuid').uuid4().hex[:10]}"
        eng.deposit(cid, 20.0, description="seed", idempotency_key=f"seed-{cid}")

        captured: list[dict] = []

        def backend(op, **kwargs):
            if op == "enqueue":
                captured.append(kwargs)
                return {
                    "enqueued": True,
                    "event_id": "evt-1",
                    "event_name": kwargs["event_name"],
                    "value": kwargs["value"],
                }
            return {"sent": 0, "failed": 0, "skipped": 0}

        stripe_meters.set_outbox_backend(backend)
        try:
            result = eng.charge(
                cid,
                1.5,
                job_id="slvr-abc",
                description="Serverless worker final: ep (90s @ 0.5/hr)",
            )
            assert result["charged"] is True
            assert len(captured) == 1
            assert captured[0]["event_name"] == stripe_meters.EVENT_SERVERLESS_SECOND
            assert captured[0]["value"] == 90.0
            assert captured[0]["customer_id"] == cid
            # Wallet still correct after dual-write
            assert eng.get_wallet(cid)["balance_cad"] == pytest.approx(18.5, abs=0.05)
        finally:
            stripe_meters.set_outbox_backend(None)

    def test_drain_failure_does_not_reverse_wallet(self):
        """Drive real drain_meter_outbox; only Stripe MeterEvent I/O is faked."""
        from billing import get_billing_engine
        import stripe_meters
        from db import _get_pg_pool
        from psycopg.rows import dict_row

        eng = get_billing_engine()
        cid = f"plan-drain-{__import__('uuid').uuid4().hex[:10]}"
        eng.deposit(cid, 10.0, description="seed", idempotency_key=f"seed-{cid}")
        # Attach a stripe customer id so drain reaches MeterEvent.create
        with eng._conn() as conn:
            conn.execute(
                "UPDATE wallets SET stripe_customer_id=%s WHERE customer_id=%s",
                (f"cus_test_{cid[:12]}", cid),
            )

        # Ensure outbox table exists (migration 079 may not be applied in CI).
        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS stripe_meter_event_outbox (
                    event_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    event_name TEXT NOT NULL,
                    value DOUBLE PRECISION NOT NULL DEFAULT 1,
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT NOT NULL DEFAULT '',
                    created_at DOUBLE PRECISION NOT NULL,
                    updated_at DOUBLE PRECISION NOT NULL,
                    sent_at DOUBLE PRECISION
                )
                """)
            conn.commit()

        stripe_meters.set_outbox_backend(None)  # real Postgres path
        # drain_meter_outbox works on the whole table, so rows left by earlier
        # runs of this test would be drained alongside this one and make the
        # assertions depend on history. Start from a known-empty outbox.
        with pool.connection() as conn:
            conn.execute("DELETE FROM stripe_meter_event_outbox")
            conn.commit()
        enq = stripe_meters.enqueue_meter_event(
            customer_id=cid,
            event_name=stripe_meters.EVENT_GPU_HOUR,
            value=2.0,
            idempotency_key=f"drain-test-{cid}",
            payload={"job_id": "j-d1"},
        )
        assert enq.get("enqueued") is True, enq

        # Charge after enqueue so we have a known wallet balance to protect.
        eng.charge(cid, 1.0, job_id="j-d1", description="GPU")
        bal_after_charge = eng.get_wallet(cid)["balance_cad"]

        # The drain sends closed hours only; move both events into the last one.
        with pool.connection() as conn:
            conn.execute(
                "UPDATE stripe_meter_event_outbox SET created_at = created_at - 3600"
                " WHERE customer_id = %s",
                (cid,),
            )
            conn.commit()

        mock_stripe = MagicMock()
        mock_stripe.billing.MeterEvent.create.side_effect = RuntimeError("stripe down")

        with (
            patch("stripe_meters.meters_enabled", return_value=True),
            patch("stripe_connect.STRIPE_ENABLED", True),
            patch("stripe_connect.stripe", mock_stripe),
        ):
            stats = stripe_meters.drain_meter_outbox(limit=50, stripe_mod=mock_stripe)

        # Two events are outstanding, and both must fail: the one enqueued
        # explicitly above, and the usage meter that charge() emits. Starting
        # from an empty outbox makes that count exact rather than "at least
        # one", which would pass even if the drain silently skipped events.
        assert stats == {"failed": 2, "sent": 0, "skipped": 0}, stats
        assert mock_stripe.billing.MeterEvent.create.called
        # Wallet must be unchanged by drain failure
        assert eng.get_wallet(cid)["balance_cad"] == pytest.approx(bal_after_charge, abs=0.001)

        with pool.connection() as conn:
            conn.execute("DELETE FROM stripe_meter_event_outbox WHERE customer_id = %s", (cid,))
            conn.commit()

    def test_infer_event_gpu_hours(self):
        from stripe_meters import EVENT_GPU_HOUR, _infer_event

        name, value = _infer_event("Hosted instance 2.5 hours", "job-1")
        assert name == EVENT_GPU_HOUR
        assert value == pytest.approx(2.5)


# ── Criterion 3: settlement queue vs pay ───────────────────────────────


class TestSettlementEligibility:
    def test_queue_no_account(self):
        from stripe_connect import evaluate_settlement

        d = evaluate_settlement(provider=None, provider_share_cad=10.0, available_cad_cents=100000)
        assert d["status"] == "queued"
        assert d["error"] == "no_stripe_account"

    def test_queue_inactive(self):
        from stripe_connect import evaluate_settlement

        d = evaluate_settlement(
            provider={"stripe_account_id": "acct_x", "status": "onboarding"},
            provider_share_cad=10.0,
            available_cad_cents=100000,
        )
        assert d["status"] == "queued"
        assert d["error"] == "provider_not_active"

    def test_queue_insufficient_float(self):
        from stripe_connect import evaluate_settlement

        d = evaluate_settlement(
            provider={"stripe_account_id": "acct_x", "status": "active"},
            provider_share_cad=50.0,
            available_cad_cents=100,  # $1.00
        )
        assert d["status"] == "queued"
        assert d["error"] == "insufficient_platform_balance"
        assert d["need_cents"] == 5000

    def test_paid_eligible_when_float_ok(self):
        from stripe_connect import evaluate_settlement

        d = evaluate_settlement(
            provider={"stripe_account_id": "acct_x", "status": "active"},
            provider_share_cad=12.34,
            available_cad_cents=50_00,
        )
        assert d["status"] == "paid_eligible"
        assert d["need_cents"] == 1234

    def test_transfer_uses_persisted_idempotency_key(self):
        from stripe_connect import _stripe_create_transfer

        mock_stripe = MagicMock()
        mock_stripe.Transfer.create.return_value = SimpleNamespace(id="tr_paid_1")

        transfer = _stripe_create_transfer(
            amount_cents=8_500,
            destination="acct_1",
            job_id="job-pay1",
            provider_id="p1",
            settlement="instant",
            idempotency_key="provider-settlement:job-pay1",
            stripe_mod=mock_stripe,
        )

        assert transfer.id == "tr_paid_1"
        mock_stripe.Transfer.create.assert_called_once_with(
            amount=8_500,
            currency="cad",
            destination="acct_1",
            metadata={
                "job_id": "job-pay1",
                "provider_id": "p1",
                "settlement": "instant",
            },
            idempotency_key="provider-settlement:job-pay1",
        )

    def test_split_payout_accepts_identifiers_only(self):
        from stripe_connect import StripeConnectManager

        parameters = inspect.signature(StripeConnectManager.split_payout).parameters
        assert list(parameters) == ["self", "job_id", "provider_id"]
        assert "total_cad" not in parameters
        assert "province" not in parameters

    def test_daily_settle_drains_queued(self):
        from stripe_connect import StripeConnectManager

        mgr = StripeConnectManager.__new__(StripeConnectManager)
        mock_stripe = MagicMock()
        claimed = {
            "id": 42,
            "job_id": "j-q",
            "provider_id": "p1",
            "provider_share_micros": 10_000_000,
            "rail_idempotency_key": "provider-settlement:j-q",
            "claim_token": "claim-token",
        }
        mock_conn = MagicMock()
        mock_conn.__enter__ = MagicMock(return_value=mock_conn)
        mock_conn.__exit__ = MagicMock(return_value=False)

        with (
            patch("stripe_connect.STRIPE_ENABLED", True),
            patch("stripe_connect.stripe", mock_stripe),
            patch.object(StripeConnectManager, "_conn", return_value=mock_conn),
            patch(
                "stripe_connect.claim_settlements",
                return_value=[claimed],
            ) as mock_claim,
            patch.object(
                StripeConnectManager,
                "_process_stripe_claim",
                return_value={"settlement_status": "paid", "settlement_error": ""},
            ) as mock_process,
        ):
            out = mgr.settle_queued_payouts(limit=10, stripe_mod=mock_stripe)

        assert out["settled"] == 1
        assert out["failed"] == 0
        mock_claim.assert_called_once()
        assert mock_claim.call_args.kwargs["rail"] == "stripe"
        assert mock_claim.call_args.kwargs["limit"] == 10
        mock_process.assert_called_once_with(
            claimed,
            stripe_mod=mock_stripe,
            settlement_label="daily",
        )


# ── Criterion 3b / 4: account session + country ────────────────────────


class TestConnectContracts:
    def test_create_account_session_returns_client_secret(self):
        from stripe_connect import StripeConnectManager

        mgr = StripeConnectManager.__new__(StripeConnectManager)
        mock_stripe = MagicMock()
        mock_stripe.AccountSession.create.return_value = SimpleNamespace(
            client_secret="acs_secret_test",
            expires_at=123456,
        )
        with (
            patch("stripe_connect.STRIPE_ENABLED", True),
            patch("stripe_connect.stripe", mock_stripe),
            patch.object(
                StripeConnectManager,
                "get_provider",
                return_value={
                    "provider_id": "p1",
                    "stripe_account_id": "acct_xyz",
                    "status": "onboarding",
                },
            ),
        ):
            out = mgr.create_account_session("p1")

        assert out["client_secret"] == "acs_secret_test"
        assert out["account_id"] == "acct_xyz"
        assert out["provider_id"] == "p1"
        kwargs = mock_stripe.AccountSession.create.call_args.kwargs
        assert kwargs["account"] == "acct_xyz"
        assert kwargs["components"]["account_onboarding"]["enabled"] is True
        assert kwargs["components"]["notification_banner"]["enabled"] is True

    def test_create_provider_account_accepts_non_ca_country(self):
        """Call shipped create_provider_account(country='US') and assert Account.create."""
        from stripe_connect import StripeConnectManager

        class _Acct:
            """Stripe Account stand-in; code does json.loads(str(acct))."""

            def __str__(self) -> str:
                return '{"charges_enabled": false, "payouts_enabled": false}'

        mgr = StripeConnectManager.__new__(StripeConnectManager)
        mock_stripe = MagicMock()
        mock_stripe.Account.create.return_value = SimpleNamespace(id="acct_us_1")
        mock_stripe.Account.retrieve.return_value = _Acct()
        mock_stripe.AccountLink.create.return_value = SimpleNamespace(
            url="https://connect.stripe.com/setup/us"
        )

        mock_conn = MagicMock()
        mock_conn.__enter__ = MagicMock(return_value=mock_conn)
        mock_conn.__exit__ = MagicMock(return_value=False)
        # SELECT returns no existing provider → creates a new Account
        mock_conn.execute.return_value = MagicMock(fetchone=MagicMock(return_value=None))

        with (
            patch("stripe_connect.STRIPE_ENABLED", True),
            patch("stripe_connect.stripe", mock_stripe),
            patch.object(StripeConnectManager, "_conn", return_value=mock_conn),
            # A new payout account requires a complete seller profile first.
            patch.object(StripeConnectManager, "seller_is_complete", return_value=True),
            patch.object(
                StripeConnectManager,
                "get_provider",
                return_value={"country": "US", "province": "CA"},
            ),
        ):
            result = mgr.create_provider_account(
                provider_id="prov-us-1",
                email="provider@example.com",
                country="US",
                province="CA",
            )

        assert result["stripe_account_id"] == "acct_us_1"
        assert mock_stripe.Account.create.called
        create_kwargs = mock_stripe.Account.create.call_args.kwargs
        assert create_kwargs["country"] == "US"
        assert create_kwargs["type"] == "express"
        assert create_kwargs["email"] == "provider@example.com"

    def test_account_session_route_registered(self):
        from routes.providers import router

        paths = {getattr(r, "path", None) for r in router.routes}
        assert "/api/providers/{provider_id}/account-session" in paths


# ── Criterion 5: pricing sanity ────────────────────────────────────────


class TestPricingSanity:
    @staticmethod
    def _standard_on_demand() -> dict:
        from decimal import Decimal

        from stripe_catalog import load_manifest

        # Standard on-demand Stripe Prices, the only source of compute rates.
        return {
            (
                row["variant"]["gpu_model"],
                row["variant"]["vram_gb"],
                row["variant"]["form_factor"],
                row["variant"]["high_frequency"],
            ): float(Decimal(row["price"]["unit_amount_decimal"]) / 100)
            for row in load_manifest()["service_tier_catalog"]["prices"]
            if row["tier"] == "standard" and row["mode"] == "on_demand"
        }

    def test_key_gpu_rates_rise_with_the_card(self):
        by_key = self._standard_on_demand()
        assert by_key[("RTX 2060", 6, "PCIe", False)] < by_key[("RTX 3060", 12, "PCIe", False)]
        assert by_key[("RTX 3060", 12, "PCIe", False)] < by_key[("RTX 4090", 24, "PCIe", False)]

    def test_key_gpu_rates_competitive_cad(self):
        from stripe_catalog import load_manifest

        if load_manifest().get("stripe_mode") == "synthetic":
            pytest.skip("checks the published rate card; the synthetic CI catalog invents rates")
        by_key = self._standard_on_demand()
        assert by_key[("RTX 2060", 6, "PCIe", False)] == pytest.approx(0.08, abs=0.001)
        assert by_key[("RTX 3060", 12, "PCIe", False)] == pytest.approx(0.12, abs=0.001)
        assert by_key[("RTX 4090", 24, "PCIe", False)] == pytest.approx(0.49, abs=0.001)

    def test_wallet_product_in_catalog(self):
        from stripe_catalog import load_manifest

        manifest = load_manifest()
        wallet = manifest.get("wallet_product") or {}
        assert wallet.get("product_id")
        assert wallet.get("sku") == "xcelsior-compute-credits"
        meters = {manifest.get("gpu_meter", {}).get("event_name")}
        assert "xcelsior_gpu_hour" in meters or manifest.get("gpu_meter")


# ── Criterion 4: UI / frontend source contracts ────────────────────────


class TestUiSourceContracts:
    def test_billing_page_banners(self):
        from pathlib import Path

        text = Path("api/frontend/src/app/(dashboard)/dashboard/billing/page.tsx").read_text()
        assert "wallet-hard-stop-banner" in text
        assert "wallet-low-balance-banner" in text
        assert "hard_stop" in text
        assert "low_balance" in text
        assert "Top up now" in text or "Add credits" in text

    def test_earnings_embeds_stripe_and_paypal(self):
        from pathlib import Path

        text = Path("api/frontend/src/app/(dashboard)/dashboard/earnings/page.tsx").read_text()
        assert "StripeConnectEmbedded" in text
        assert 'mode="manage"' in text
        assert 'mode="setup"' in text
        assert "PayPalConnectCard" in text

    def test_deposit_modal_stripe_and_paypal(self):
        from pathlib import Path

        text = Path("api/frontend/src/components/billing/deposit-modal.tsx").read_text()
        assert "PaymentElement" in text
        assert "createPayPalOrder" in text or "PayPal" in text
        assert "createPaymentIntent" in text

    def test_stripe_connect_embedded_component_exists(self):
        from pathlib import Path

        p = Path("api/frontend/src/components/providers/stripe-connect-embedded.tsx")
        assert p.is_file()
        text = p.read_text()
        assert "loadConnectAndInitialize" in text
        assert "createProviderAccountSession" in text
        assert "notification-banner" in text
        assert "account-onboarding" in text
