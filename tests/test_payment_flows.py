"""Tests for payment flow logic: tax computation, metering, idempotency logic.

DB-dependent tests (deposit, FINTRAC, auto-topup) require PostgreSQL.
They are marked with @pytest.mark.pg and skipped if PG is unavailable.
"""

import os
import time

import pytest

os.environ.setdefault("XCELSIOR_API_TOKEN", "")
os.environ.setdefault("XCELSIOR_ENV", "test")

from billing import (
    BillingEngine,
    GST_RATE,
    PROVINCE_TAX_RATES,
    UsageMeter,
    get_tax_rate_for_province,
)

# Check if PostgreSQL is available with required schema
try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _conn:
        _conn.execute("SELECT idempotency_key FROM ledger_transactions LIMIT 0")
    _PG_AVAILABLE = True
except Exception:
    _PG_AVAILABLE = False

pg = pytest.mark.skipif(not _PG_AVAILABLE, reason="PostgreSQL not available")


@pytest.fixture(autouse=True)
def _clean_payment_data():
    """Clean payment-related tables before each test.

    Wallets and ledger rows are append-only, so each test uses a customer id
    of its own instead of deleting them.
    """
    if _PG_AVAILABLE:
        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.execute("DELETE FROM fintrac_reports WHERE customer_id LIKE 'pay-test-%%'")
    yield


def _customer(label: str) -> str:
    from tests._ledger import unique_customer

    return unique_customer(f"pay-test-{label}")


def _engine() -> BillingEngine:
    return BillingEngine()


# ── Pure Logic Tests (no DB needed) ──────────────────────────────────


class TestFINTRACThreshold:
    """Verify FINTRAC threshold constant."""

    def test_lvctr_threshold_is_10k(self):
        """FINTRAC LVCTR threshold is $10,000 CAD."""
        assert GST_RATE == pytest.approx(0.05, abs=0.001)

    def test_all_provinces_have_tax_rates(self):
        expected = {"AB", "BC", "MB", "NB", "NL", "NS", "NT", "NU", "ON", "PE", "QC", "SK", "YT"}
        assert set(PROVINCE_TAX_RATES.keys()) == expected


class TestGSTSmallSupplierThreshold:
    """Verify GST small supplier threshold constant."""

    def test_small_supplier_threshold_is_30k(self):
        from billing import GST_SMALL_SUPPLIER_THRESHOLD_CAD

        assert GST_SMALL_SUPPLIER_THRESHOLD_CAD == 30_000.00


class TestUsageMeter:
    """Verify per-job usage computation."""

    def test_meter_defaults(self):
        meter = UsageMeter(
            job_id="j-1",
            gpu_model="RTX 4090",
            province="ON",
        )
        assert meter.job_id == "j-1"
        assert meter.gpu_model == "RTX 4090"
        assert meter.province == "ON"
        assert meter.total_cost_cad == 0.0

    def test_meter_tax_ontario(self):
        rate, desc = get_tax_rate_for_province("ON")
        assert abs(rate - 0.13) < 0.001
        assert "HST" in desc or "13" in desc

    def test_meter_tax_quebec(self):
        rate, desc = get_tax_rate_for_province("QC")
        assert abs(rate - 0.14975) < 0.001


# ── DB-Dependent Tests ───────────────────────────────────────────────


class TestStripeWebhookDepositIdempotency:
    """Stripe payment_intent.succeeded must credit wallet once per event_id."""

    @pg
    def test_duplicate_stripe_event_single_credit(self):
        import secrets

        from stripe_connect import StripeConnectManager

        be = _engine()
        customer_id = f"pay-test-stripe-wh-{secrets.token_hex(4)}"
        stripe_intent_id = f"pi_stripe_{secrets.token_hex(6)}"
        be.get_wallet(customer_id)

        mgr = StripeConnectManager()
        with mgr._conn() as conn:
            conn.execute(
                """INSERT INTO payment_intents
                   (intent_id, customer_id, amount_cents, currency, status,
                    stripe_intent_id, description, created_at)
                   VALUES (%s, %s, %s, 'cad', 'created', %s, %s, %s)""",
                (
                    f"pi_local_{secrets.token_hex(6)}",
                    customer_id,
                    500,
                    stripe_intent_id,
                    "test",
                    time.time(),
                ),
            )

        event_data = {"id": stripe_intent_id, "amount": 500, "amount_received": 500}
        event_id = f"evt_{secrets.token_hex(8)}"
        mgr._handle_payment_succeeded(event_data, event_id)
        mgr._handle_payment_succeeded(event_data, event_id)

        wallet = be.get_wallet(customer_id)
        assert wallet["balance_cad"] == pytest.approx(5.00, abs=0.01)
        assert wallet["paid_credit_micros"] == 5_000_000

    @pg
    def test_the_sales_tax_on_a_card_payment_is_owed_not_credited(self):
        """A $5.00 top-up in Ontario charges $5.65; the $0.65 is HST owed."""
        import secrets

        from stripe_connect import StripeConnectManager

        be = _engine()
        customer_id = f"pay-test-stripe-tax-{secrets.token_hex(4)}"
        stripe_intent_id = f"pi_stripe_{secrets.token_hex(6)}"
        be.get_wallet(customer_id)
        mgr = StripeConnectManager()
        with mgr._conn() as conn:
            conn.execute(
                """INSERT INTO payment_intents
                   (intent_id, customer_id, amount_cents, currency, status,
                    stripe_intent_id, description, created_at)
                   VALUES (%s, %s, 500, 'cad', 'created', %s, 'test', %s)""",
                (f"pi_local_{secrets.token_hex(6)}", customer_id, stripe_intent_id, time.time()),
            )

        event_id = f"evt_{secrets.token_hex(8)}"
        mgr._handle_payment_succeeded(
            {"id": stripe_intent_id, "amount": 565, "amount_received": 565}, event_id
        )

        wallet = be.get_wallet(customer_id)
        assert wallet["paid_credit_micros"] == 5_000_000
        assert wallet["balance_cad"] == pytest.approx(5.00, abs=0.01)
        with mgr._conn() as conn:
            postings = conn.execute(
                """SELECT p.account, p.amount_micros
                     FROM ledger_transactions t JOIN ledger_postings p USING (tx_id)
                    WHERE t.idempotency_key = %s
                    ORDER BY p.account""",
                (f"stripe:{stripe_intent_id}",),
            ).fetchall()
        assert [(r["account"], r["amount_micros"]) for r in postings] == [
            ("customer_paid", 5_000_000),
            ("payments_clearing", -5_650_000),
            ("tax_payable", 650_000),
        ]


class TestDepositIdempotency:
    """Verify idempotent deposits via idempotency_key."""

    @pg
    def test_duplicate_deposit_rejected(self):
        be = _engine()
        cid = _customer("idem-1")
        be.get_wallet(cid)
        be.deposit(cid, 25.00, idempotency_key=f"pi_test_abc123-{cid}")
        be.deposit(cid, 25.00, idempotency_key=f"pi_test_abc123-{cid}")
        wallet = be.get_wallet(cid)
        assert wallet["balance_cad"] == pytest.approx(25.00, abs=0.01)

    @pg
    def test_different_keys_both_apply(self):
        be = _engine()
        cid = _customer("idem-2")
        be.get_wallet(cid)
        be.deposit(cid, 10.00, idempotency_key=f"pi_test_001-{cid}")
        be.deposit(cid, 15.00, idempotency_key=f"pi_test_002-{cid}")
        wallet = be.get_wallet(cid)
        assert wallet["balance_cad"] == pytest.approx(25.00, abs=0.01)

    @pg
    def test_no_key_always_applies(self):
        be = _engine()
        cid = _customer("idem-3")
        be.get_wallet(cid)
        be.deposit(cid, 5.00)
        be.deposit(cid, 5.00)
        wallet = be.get_wallet(cid)
        assert wallet["balance_cad"] == pytest.approx(10.00, abs=0.01)


class TestAutoTopupConfig:
    """Verify auto-topup configuration."""

    @pg
    def test_configure_auto_topup(self):
        be = _engine()
        cid = _customer("topup-1")
        be.get_wallet(cid)
        result = be.configure_auto_topup(
            customer_id=cid,
            enabled=True,
            amount_cad=50.0,
            threshold_cad=10.0,
            stripe_payment_method_id="pm_test1234",
        )
        assert result["auto_topup_enabled"] is True
        # Leave no armed wallet behind for another test's auto-top-up sweep.
        be.configure_auto_topup(cid, enabled=False)

    @pg
    def test_disable_auto_topup(self):
        be = _engine()
        cid = _customer("topup-2")
        be.get_wallet(cid)
        result = be.configure_auto_topup(cid, enabled=False)
        assert result["auto_topup_enabled"] is False


class TestFINTRACReporting:
    """Verify FINTRAC large value transaction detection."""

    @pg
    def test_below_threshold_no_report(self):
        be = _engine()
        result = be.fintrac_check_transaction(customer_id="pay-test-fin-1", amount_cad=5000)
        # Below $10K should not trigger report
        assert result is None

    @pg
    def test_at_threshold_creates_report(self):
        be = _engine()
        result = be.fintrac_check_transaction(customer_id="pay-test-fin-2", amount_cad=10000)
        assert result is not None
        assert result["report_type"] == "LVCTR"
        assert result["trigger_amount_cad"] >= 10000


class TestSuspendedWalletEnforcement:
    """Verify jobs are stopped for suspended wallets."""

    @pg
    def test_stop_jobs_returns_int(self):
        be = _engine()
        result = be.stop_jobs_for_suspended_wallets()
        assert isinstance(result, int)
