# residency-guard: documents-removal
"""Tests for Xcelsior billing engine — tax rates, wallets, invoices, CAF exports."""

import os
import tempfile
import time
import uuid

import pytest

_tmp_ctx = tempfile.TemporaryDirectory(prefix="xcelsior_billing_test_")
_tmpdir = _tmp_ctx.name
os.environ.setdefault("XCELSIOR_API_TOKEN", "")
os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ["XCELSIOR_BILLING_DB"] = os.path.join(_tmpdir, "billing_test.db")

from billing import (
    BillingEngine,
    GST_RATE,
    PROVINCE_TAX_RATES,
    UsageMeter,
    get_tax_rate_for_province,
)
from rate_quote import UnquotedJob
from tests._db_helpers import placed_test_attempt, quote_test_launch
from tests._ledger import charge, fund, unique_customer


def _engine() -> BillingEngine:
    """Isolated billing engine per test group."""
    return BillingEngine(db_path=os.path.join(_tmpdir, f"billing_{os.urandom(4).hex()}.db"))


# ── Province Tax Rates ───────────────────────────────────────────────


class TestProvinceTaxRates:
    """Verify all 13 provinces/territories have correct GST/HST/QST rates."""

    EXPECTED_PROVINCES = {
        "AB",
        "BC",
        "MB",
        "NB",
        "NL",
        "NS",
        "NT",
        "NU",
        "ON",
        "PE",
        "QC",
        "SK",
        "YT",
    }

    def test_all_13_present(self):
        assert set(PROVINCE_TAX_RATES.keys()) == self.EXPECTED_PROVINCES

    def test_ontario_hst_13pct(self):
        rate, _desc = PROVINCE_TAX_RATES["ON"]
        assert abs(rate - 0.13) < 0.001

    def test_quebec_combined_14975(self):
        rate, _desc = PROVINCE_TAX_RATES["QC"]
        assert abs(rate - 0.14975) < 0.001

    def test_alberta_gst_only_5pct(self):
        rate, _desc = PROVINCE_TAX_RATES["AB"]
        assert abs(rate - 0.05) < 0.001

    def test_bc_12pct(self):
        rate, _desc = PROVINCE_TAX_RATES["BC"]
        assert abs(rate - 0.12) < 0.001

    def test_atlantic_provinces_15pct(self):
        for prov in ("NB", "NL", "PE"):
            rate, _desc = PROVINCE_TAX_RATES[prov]
            assert abs(rate - 0.15) < 0.001, f"{prov} should be 15%"

    def test_nova_scotia_hst_14pct(self):
        rate, description = PROVINCE_TAX_RATES["NS"]
        assert rate == pytest.approx(0.14)
        assert description == "HST 14%"

    def test_territories_5pct(self):
        for terr in ("NT", "NU", "YT"):
            rate, _desc = PROVINCE_TAX_RATES[terr]
            assert abs(rate - 0.05) < 0.001, f"{terr} should be 5%"

    def test_all_have_description(self):
        for code, (rate, desc) in PROVINCE_TAX_RATES.items():
            assert desc, f"{code} missing description"


# ── Tax Rate Lookup ──────────────────────────────────────────────────


class TestGetTaxRate:
    """Tax rate lookup for different provinces."""

    def test_ontario_rate(self):
        rate, desc = get_tax_rate_for_province("ON")
        assert abs(rate - 0.13) < 0.001
        assert "13" in desc

    def test_alberta_rate(self):
        rate, desc = get_tax_rate_for_province("AB")
        assert abs(rate - 0.05) < 0.001

    def test_quebec_rate(self):
        rate, desc = get_tax_rate_for_province("QC")
        assert abs(rate - 0.14975) < 0.001

    def test_unknown_province_defaults_gst(self):
        rate, desc = get_tax_rate_for_province("XX")
        assert abs(rate - GST_RATE) < 0.001

    def test_case_insensitive(self):
        rate1, _ = get_tax_rate_for_province("on")
        rate2, _ = get_tax_rate_for_province("ON")
        assert rate1 == rate2


# ── Wallet Operations ────────────────────────────────────────────────


def _unique_cust(prefix: str) -> str:
    """Generate a unique customer ID to avoid PG state leaking across runs."""
    return f"{prefix}-{os.urandom(4).hex()}"


class TestWallets:
    """Customer wallet deposit/charge/balance via BillingEngine."""

    def test_get_wallet_creates_new(self):
        eng = _engine()
        cid = _unique_cust("cust-new")
        w = eng.get_wallet(cid)
        assert w["customer_id"] == cid
        assert w["balance_cad"] == 0.0

    def test_deposit_increases_balance(self):
        eng = _engine()
        cid = _unique_cust("cust-dep")
        eng.get_wallet(cid)
        eng.deposit(cid, 50.0)
        w = eng.get_wallet(cid)
        assert w["balance_cad"] == pytest.approx(50.0, abs=0.01)

    def test_charge_reduces_balance(self):
        eng = _engine()
        cid = _unique_cust("cust-charge")
        eng.get_wallet(cid)
        eng.deposit(cid, 100.0)
        result = eng.charge(cid, 30.0, job_id="j1")
        assert result["charged"] is True
        assert result["balance_cad"] == pytest.approx(70.0, abs=0.01)

    def test_insufficient_balance_hard_stops(self):
        eng = _engine()
        cid = _unique_cust("cust-grace")
        eng.get_wallet(cid)
        result = eng.charge(cid, 10.0)
        assert result["charged"] is False
        assert result.get("reason") == "insufficient_balance"
        # Zero balance → hard stop / suspend (no free-ride grace charges).
        assert result.get("action") in ("hard_stop", "account_suspended")

    def test_a_wallet_keeps_its_history_and_the_engine_offers_no_way_to_wipe_it(self):
        """A wallet's history is its ledger, which is append-only.

        This once proved a testing helper could zero a wallet and delete its
        history. Migration 202 removed that helper with the old wallet rows: a
        balance is the sum of its postings, and a mistake is corrected by a new
        transaction. So the engine has no method that resets a wallet, and both
        deposits stay in the history the customer sees.
        """
        eng = _engine()
        cid = _unique_cust("cust-history")
        eng.deposit(cid, 10.0, idempotency_key=f"free-credits-{cid}")
        eng.deposit(cid, 5.0, description="Manual top-up")
        wallet = eng.get_wallet(cid)

        assert wallet["balance_cad"] == pytest.approx(15.0, abs=0.01)
        assert wallet["total_deposited_cad"] == pytest.approx(15.0, abs=0.01)
        history = eng.get_wallet_history(cid)
        assert sorted(h["amount_micros"] for h in history) == [5_000_000, 10_000_000]
        assert not [
            name
            for name in dir(eng)
            if not name.startswith("__") and "reset" in name.lower() and "wallet" in name.lower()
        ]


# ── Metering ─────────────────────────────────────────────────────────


def _quote(rate_cad: float = 0.5) -> dict:
    """A real launch quote for a GPU of the test's own, at ``rate_cad`` per GPU-hour."""
    return quote_test_launch(f"Meter GPU {uuid.uuid4().hex[:10]}", rate_cad=rate_cad)


class TestMetering:
    """Per-job usage metering."""

    def test_meter_job_bills_the_jobs_own_quote(self):
        eng = _engine()
        now = time.time()
        job_id = f"j-meter-{uuid.uuid4().hex[:8]}"
        job = {
            "job_id": job_id,
            "started_at": now - 3600,
            "completed_at": now,
            "owner": "u1",
            "service_tier_quote": _quote(0.5),
        }
        host = {"host_id": "h1", "gpu_model": "RTX 4090", "cost_per_hour": 9.0, "country": "CA"}
        placed_test_attempt(job, host["host_id"])
        meter = eng.meter_job(job, host)
        assert isinstance(meter, UsageMeter)
        assert meter.job_id == job_id
        assert meter.base_rate_per_hour == 0.5
        assert meter.total_cost_cad == pytest.approx(0.5, abs=0.001)

    def test_a_job_without_a_quote_is_refused_and_never_billed_at_a_guess(self):
        eng = _engine()
        now = time.time()
        job_id = f"j-unquoted-{uuid.uuid4().hex[:8]}"
        job = {"job_id": job_id, "started_at": now - 3600, "completed_at": now, "owner": "u1"}
        for host in ({"host_id": "h1", "cost_per_hour": 0.5}, {"host_id": "h1"}):
            with pytest.raises(UnquotedJob):
                eng.meter_job(job, host)
        with eng._conn() as conn:
            assert (
                conn.execute(
                    "SELECT count(*) AS n FROM usage_meters WHERE job_id=%s", (job_id,)
                ).fetchone()["n"]
                == 0
            )

    def test_meters_do_not_classify_compute_by_country(self):
        """A meter records what ran and what it cost — not which country it was in.

        This asserted the meter carried a country flag set for a CA host. That
        flag existed only to split spend for the AI Compute Access Fund, which
        has closed, and it encoded a Canada-vs-rest distinction the platform no
        longer makes. The column is dropped in migration 092.
        """
        eng = _engine()
        now = time.time()
        job = {
            "job_id": f"j-ca-{uuid.uuid4().hex[:8]}",
            "started_at": now - 60,
            "completed_at": now,
            "owner": "u1",
            "service_tier_quote": _quote(),
        }
        host = {"host_id": "h-ca", "gpu_model": "A100", "country": "CA"}
        placed_test_attempt(job, host["host_id"])
        meter = eng.meter_job(job, host)
        assert not hasattr(meter, "is_canadian_compute")  # noqa: E501 - name under test


# ── Invoice Generation ───────────────────────────────────────────────


class TestInvoicing:
    """Invoice generation with tax breakdown."""

    def test_generate_invoice_empty(self):
        eng = _engine()
        inv = eng.generate_invoice("cust-inv-1", "Test User", 0, time.time())
        assert inv.customer_id == "cust-inv-1"
        assert inv.subtotal_cad == 0.0

    def test_invoice_has_tax_fields(self):
        eng = _engine()
        inv = eng.generate_invoice(
            "cust-inv-2", "Test", 0, time.time(), tax_rate=None, customer_province="ON"
        )
        assert abs(inv.tax_rate - 0.13) < 0.001


# ── Payout ────────────────────────────────────────────────────────────


class TestPayouts:
    """Stripe Connect–ready payout recording."""

    def test_record_payout_structure(self):
        eng = _engine()
        from provider_settlement import platform_cut_bps

        result = eng.record_payout("prov-1", "j-pay", 100.0)
        cut = platform_cut_bps() / 100
        assert result["provider_id"] == "prov-1"
        assert result["platform_fee_cad"] == pytest.approx(cut, abs=0.01)
        assert result["provider_payout_cad"] == pytest.approx(100.0 - cut, abs=0.01)


# ── Refunds ──────────────────────────────────────────────────────────


class TestRefunds:
    """Automated refund processing based on failure classification."""

    def test_no_usage_record_returns_false(self):
        eng = _engine()
        result = eng.process_refund("nonexistent-job", exit_code=1)
        assert result["refund"] is False

    def test_hardware_error_full_refund(self):
        eng = _engine()
        now = time.time()
        # Unique per run: a job is refunded at most once, and the database
        # outlives the test process.
        job_id = f"j-ref-hw-{uuid.uuid4().hex[:8]}"
        owner = unique_customer("u-ref-hw")
        job = {
            "job_id": job_id,
            "started_at": now - 60,
            "completed_at": now,
            "owner": owner,
            "service_tier_quote": _quote(1.0),
        }
        host = {"host_id": "h1", "gpu_model": "A100"}
        placed_test_attempt(job, host["host_id"])
        eng.meter_job(job, host)
        # A refund returns what the job was charged, so charge it first.
        with eng._conn() as conn:
            cost = int(
                conn.execute(
                    "SELECT SUM(total_cost_micros) AS c FROM usage_meters WHERE job_id = %s",
                    (job_id,),
                ).fetchone()["c"]
            )
            fund(conn, owner, cost, kind="paid")
            charge(conn, owner, cost, job_id=job_id)
        result = eng.process_refund(job_id, exit_code=-1, failure_reason="hardware failure")
        assert cost > 0
        assert result["refund"] is True
        assert result["refund_percentage"] == 1.0
        assert eng.get_wallet(owner)["paid_credit_micros"] == cost

    def test_user_oom_no_refund(self):
        eng = _engine()
        now = time.time()
        job_id = f"j-ref-oom-{uuid.uuid4().hex[:8]}"
        job = {
            "job_id": job_id,
            "started_at": now - 60,
            "completed_at": now,
            "owner": "u1",
            "service_tier_quote": _quote(1.0),
        }
        host = {"host_id": "h1", "gpu_model": "A100"}
        placed_test_attempt(job, host["host_id"])
        eng.meter_job(job, host)
        result = eng.process_refund(job_id, exit_code=137)
        assert result["refund"] is False
        assert result["classification"] == "user_oom"


# ── CAF Export ────────────────────────────────────────────────────────


class TestFundProgramClosed:
    """The AI Compute Access Fund has ended.

    The claim-form exports that existed to feed it (report / CSV / HTML / PDF)
    were removed rather than left emitting $0.00 next to a hardcoded "67%
    eligible" rate. This guards against them being reintroduced by a revert.
    """

    def test_caf_export_methods_are_gone(self):
        eng = _engine()
        for name in (
            "export_caf_report",
            "export_caf_csv",
            "export_caf_html",
            "export_caf_pdf",
        ):
            assert not hasattr(eng, name), f"{name} was reintroduced"

    def test_invoices_carry_no_fund_fields_at_all(self):
        """The fund fields are removed, not zeroed.

        They previously asserted ``fund_eligible_reimbursement_cad == 0.0``,
        which kept four float money columns alive to hold a constant zero.
        Migration 092 drops them.
        """
        eng = _engine()
        inv = eng.generate_invoice("cust-fund", "", 0, time.time(), 0.13)
        for field in (
            "fund_eligible_reimbursement_cad",
            "effective_cost_after_fund_cad",
            "canadian_compute_total_cad",
            "non_canadian_compute_total_cad",
        ):
            assert not hasattr(inv, field), f"{field} was reintroduced"
