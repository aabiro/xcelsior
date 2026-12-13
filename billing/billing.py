# Xcelsior Billing & Metering — CAD-first
# Implements REPORT_FEATURE_FINAL.md + REPORT_MARKETING_FINAL.md:
#   - CAD pricing (competitors price in USD = procurement friction for CA buyers)
#   - Per-job metering
#   - Stripe Connect–ready payout structure
#   - Provider attestation bundle for compliance

import json
import logging
import math
import os
import time

from money import cad_to_micros, micros_to_cad, cad_to_minor, minor_to_cad
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Any, Optional, cast
from psycopg.types.json import Jsonb

log = logging.getLogger("xcelsior")

#: How often the periodic biller charges running compute (the bg_worker
#: ``billing_cycle`` task). One slice is this much time at the workload's rate.
PERIODIC_BILLING_INTERVAL_SEC = 300


# ── Currency ─────────────────────────────────────────────────────────


class Currency(str, Enum):
    CAD = "CAD"
    USD = "USD"


# Default: price in CAD. This is a deliberate strategic decision per
# REPORT_MARKETING_FINAL.md — most competitors price in USD, which
# creates currency risk and procurement complexity for Canadian buyers.
DEFAULT_CURRENCY = Currency.CAD

# Approximate CAD/USD rate for display purposes (not for billing)
CAD_USD_RATE = float(os.environ.get("XCELSIOR_CAD_USD_RATE", "0.73"))


# ── Province-Aware GST/HST Rates ─────────────────────────────────────
# From REPORT_FEATURE_FINAL.md: "Canadian GST/HST rules for digital-economy
# distribution platform operators can impose collection obligations."
# Digital services in Canada are subject to GST/HST. Rates vary by province.

# How long an unresolved auto-top-up intent holds its wallet back from another
# charge. Longer than the 300s sweep so a confirmation that is merely slow never
# races a second charge, short enough that an intent abandoned by Stripe does not
# disable top-up for the rest of the day.
_TOPUP_INFLIGHT_SECONDS = 900


def is_plausible_payment_method_id(value: str | None) -> bool:
    """Could this string be a Stripe payment method id at all?

    A shape check, not a validity check — only Stripe can say whether a
    well-formed id actually exists. The point is to catch values that could
    never exist, such as the `pm_x` placeholder that test fixtures leave on
    production wallets, before they are sent to the live API and counted as
    payment failures.

    The rule is that the id needs a meaningful body after its prefix. Stripe's
    own are 24 characters (`pm_1MqLiJLkdIwHu7ixUEgbFdYF`), but requiring
    anything close to that would reject the readable stand-ins that tests use
    with a mocked Stripe, and a guard that forces test doubles to be edited is
    a guard that will be loosened later by someone in a hurry. Eight is well
    below anything real and well above the degenerate placeholders this exists
    to catch.
    """
    pm = str(value or "")
    for prefix in ("pm_", "card_", "src_"):
        if pm.startswith(prefix):
            return len(pm) - len(prefix) >= 8
    return False


GST_RATE = 0.05  # Federal GST: 5%

PROVINCE_TAX_RATES = {
    # Province: (combined_rate, description)
    "AB": (0.05, "GST 5% (no PST)"),
    "BC": (0.12, "GST 5% + PST 7%"),
    "MB": (0.12, "GST 5% + RST 7%"),
    "NB": (0.15, "HST 15%"),
    "NL": (0.15, "HST 15%"),
    # CRA: Nova Scotia HST decreased to 14% on April 1, 2025.
    # https://www.canada.ca/en/revenue-agency/services/tax/businesses/topics/gst-hst-businesses/charge-collect-which-rate/calculator.html
    "NS": (0.14, "HST 14%"),
    "NT": (0.05, "GST 5% (no PST)"),
    "NU": (0.05, "GST 5% (no PST)"),
    "ON": (0.13, "HST 13%"),
    "PE": (0.15, "HST 15%"),
    "QC": (0.14975, "GST 5% + QST 9.975%"),
    "SK": (0.11, "GST 5% + PST 6%"),
    "YT": (0.05, "GST 5% (no PST)"),
}


def get_tax_rate_for_province(province: str) -> tuple[float, str]:
    """Get the combined GST/HST/PST rate for a Canadian province.

    Returns:
        (rate, description) — e.g., (0.13, "HST 13%")
        Falls back to GST-only (5%) for unknown provinces.
    """
    code = province.upper().strip()
    if code in PROVINCE_TAX_RATES:
        return PROVINCE_TAX_RATES[code]
    return (GST_RATE, f"GST {GST_RATE*100:.0f}% (province unknown)")


# ── Small-Supplier Threshold ─────────────────────────────────────────
# Per Excise Tax Act: a distribution platform operator must register for
# GST/HST once total taxable revenue exceeds $30,000 over any four
# consecutive calendar quarters.

GST_SMALL_SUPPLIER_THRESHOLD_CAD = 30_000.00


def resolve_job_pricing_mode(job: dict) -> str:
    """Normalized pricing mode for billing (on_demand | spot | reserved)."""
    mode = str(job.get("pricing_mode") or "").strip().lower()
    if mode in ("on_demand", "spot", "reserved"):
        return mode
    if job.get("preemptible") or job.get("spot") or job.get("tier") == "spot":
        return "spot"
    return "on_demand"


def resolve_compute_rate_cad(job: dict, host: dict | None = None) -> tuple[float, str]:
    """Effective CAD/hr for billing and pricing_mode label.

    Spot jobs bill at locked ``spot_rate_cad`` (per GPU) × ``num_gpus``.
    On-demand keeps the host ``cost_per_hour`` path unchanged.
    """
    pricing_mode = resolve_job_pricing_mode(job)
    if job.get("service_tier_quote"):
        from service_tier_pricing import validate_tier_snapshot

        return micros_to_cad(validate_tier_snapshot(job["service_tier_quote"])), pricing_mode
    num_gpus = max(1, int(job.get("num_gpus", 1) or 1))

    if pricing_mode == "spot":
        locked = job.get("spot_rate_cad")
        if locked is not None:
            return round(float(locked) * num_gpus, 6), "spot"
        gpu_model = (
            (job.get("gpu_model") or "")
            or (job.get("host_gpu_model") or "")
            or ((host or {}).get("gpu_model") or "")
            or "RTX 4090"
        )
        try:
            from spot_pricing import compute_live_spot_quote

            return round(compute_live_spot_quote(gpu_model).rate_cad * num_gpus, 6), "spot"
        except Exception:
            base = float((host or {}).get("cost_per_hour", 0.20))
            return round(base * 0.4 * num_gpus, 6), "spot"

    return round(float((host or {}).get("cost_per_hour", 0.20)), 6), "on_demand"


# ── Metering ─────────────────────────────────────────────────────────


@dataclass
class UsageMeter:
    """Per-job resource usage metering record."""

    meter_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    job_id: str = ""
    host_id: str = ""
    owner: str = ""
    # Placement attempt that owned the billed period (fenced work). NULL
    # for pure-legacy jobs that never had a job_attempts row.
    attempt_id: str | None = None

    # Time
    started_at: float = 0.0
    completed_at: float = 0.0
    duration_sec: float = 0.0
    gpu_seconds: float = 0.0  # Actual GPU utilization time

    # Resources
    gpu_model: str = ""
    vram_gb: float = 0.0
    gpu_utilization_pct: float = 0.0  # Average GPU util during job

    # Compute score (XCU)
    xcu_score: float = 0.0

    # Host location (invoice metadata only)
    country: str = ""
    province: str = ""

    # Trust tier
    trust_tier: str = "community"

    # Cost breakdown
    base_rate_per_hour: float = 0.0
    spot_discount: float = 0.0
    pricing_mode: str = "on_demand"
    total_cost_cad: float = 0.0
    pricing_snapshot: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def resolve_meter_attempt_id(job: dict) -> str | None:
    """Resolve the placement attempt that owns this meter close.

    Preference order:
    1. Explicit attempt keys on the job dict (caller already knows authority)
    2. ``jobs.active_attempt_id`` when still bound
    3. Latest ``job_attempts`` row for the job (fenced history after clear)

    Returns None for pure-legacy jobs with no attempt history.
    """
    for key in ("attempt_id", "active_attempt_id", "_attempt_id"):
        raw = job.get(key)
        if raw is not None and str(raw).strip():
            return str(raw).strip()

    job_id = str(job.get("job_id") or "").strip()
    if not job_id:
        return None

    try:
        from db import _get_pg_pool

        pool = _get_pg_pool()
        with pool.connection() as conn:
            # Prefer live authority when present.
            row = conn.execute(
                "SELECT active_attempt_id FROM jobs WHERE job_id = %s",
                (job_id,),
            ).fetchone()
            if row is not None:
                active = row[0] if not isinstance(row, dict) else row.get("active_attempt_id")
                if active is not None and str(active).strip():
                    return str(active).strip()

            # Fenced history after active_attempt_id cleared (terminal settle).
            hist = conn.execute(
                """
                SELECT attempt_id FROM job_attempts
                 WHERE job_id = %s
                 ORDER BY attempt_number DESC NULLS LAST,
                          fencing_token DESC NULLS LAST
                 LIMIT 1
                """,
                (job_id,),
            ).fetchone()
            if hist is not None:
                aid = hist[0] if not isinstance(hist, dict) else hist.get("attempt_id")
                if aid is not None and str(aid).strip():
                    return str(aid).strip()
    except Exception as exc:
        log.debug("resolve_meter_attempt_id failed job=%s: %s", job_id, exc)
    return None


def _usage_meter_from_row(row: Any) -> UsageMeter:
    """Hydrate UsageMeter from a usage_meters DB row (dict preferred)."""
    if not isinstance(row, dict):
        # Best-effort sequence mapping for non-dict_row connections.
        keys = (
            "meter_id",
            "job_id",
            "host_id",
            "owner",
            "started_at",
            "completed_at",
            "duration_sec",
            "gpu_seconds",
            "gpu_model",
            "vram_gb",
            "gpu_utilization_pct",
            "xcu_score",
            "country",
            "province",
            "trust_tier",
            "base_rate_per_hour",
            "spot_discount",
            "total_cost_cad",
            "created_at",
            "pricing_mode",
            "attempt_id",
        )
        row = {keys[i]: row[i] for i in range(min(len(keys), len(row)))}

    attempt = row.get("attempt_id")
    if attempt is not None:
        attempt = str(attempt).strip() or None
    return UsageMeter(
        meter_id=str(row.get("meter_id") or ""),
        job_id=str(row.get("job_id") or ""),
        host_id=str(row.get("host_id") or ""),
        owner=str(row.get("owner") or ""),
        attempt_id=attempt,
        started_at=float(row.get("started_at") or 0),
        completed_at=float(row.get("completed_at") or 0),
        duration_sec=float(row.get("duration_sec") or 0),
        gpu_seconds=float(row.get("gpu_seconds") or 0),
        gpu_model=str(row.get("gpu_model") or ""),
        vram_gb=float(row.get("vram_gb") or 0),
        gpu_utilization_pct=float(row.get("gpu_utilization_pct") or 0),
        xcu_score=float(row.get("xcu_score") or 0),
        country=str(row.get("country") or ""),
        province=str(row.get("province") or ""),
        trust_tier=str(row.get("trust_tier") or "community"),
        base_rate_per_hour=float(row.get("base_rate_per_hour") or 0),
        spot_discount=float(row.get("spot_discount") or 0),
        pricing_mode=str(row.get("pricing_mode") or "on_demand"),
        pricing_snapshot=dict(row.get("pricing_snapshot") or {}),
        # Derived from the integer column; the float twin was dropped in 087.
        total_cost_cad=micros_to_cad(row.get("total_cost_micros") or 0),
    )


def settle_attempt_meter(conn, attempt_id: str, meter_id: str) -> UsageMeter | None:
    """Close an open meter from terminal attempt evidence, in the caller's txn.

    Never substitute wall-clock time or today's price for missing evidence.
    The captured start/rate (including an explicit zero rate) are immutable.
    Row locking serializes completion deliveries and controller repairs.
    """
    from psycopg.rows import dict_row
    from control_plane.attempt_billing import billable_attempt_seconds, billable_end_sql

    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(
            f"""SELECT m.*, a.job_id AS attempt_job_id, a.host_id AS attempt_host_id,
                      a.status AS attempt_status,
                      {billable_end_sql("a")} AS attempt_ended,
                      j.payload->'automatic_resume' AS automatic_resume,
                      EXTRACT(EPOCH FROM clock_timestamp())::float8 AS checked_at
                 FROM usage_meters m
                 JOIN job_attempts a ON a.attempt_id::text = m.attempt_id
                 LEFT JOIN jobs j ON j.job_id = a.job_id
                WHERE m.meter_id = %s AND m.attempt_id = %s
                  FOR UPDATE OF m""",
            (meter_id, attempt_id),
        ).fetchone()
        if row is None:
            return None
        if row["job_id"] != row["attempt_job_id"] or row["host_id"] != row["attempt_host_id"]:
            return None
        if row["completed_at"] is not None and row["completed_at"] > 0:
            return _usage_meter_from_row(row)
        if row["attempt_status"] not in (
            "succeeded",
            "failed",
            "cancelled",
            "preempted",
            "lost",
            "fenced",
        ):
            return None
        values = [
            row[k]
            for k in (
                "started_at",
                "attempt_ended",
                "base_rate_per_hour",
                "spot_discount",
            )
        ]
        if any(v is None or not math.isfinite(float(v)) for v in values):
            return None
        started, ended, rate, discount = map(float, values)
        if (
            started <= 0
            or not started <= ended <= row["checked_at"]
            or rate < 0
            or not 0 <= discount <= 1
        ):
            return None
        from control_plane.attempt_billing import sync_serverless_meter

        # A serverless worker's meter is what its slices charged, not this
        # attempt's running time at the host's rate (see sync_serverless_meter).
        serverless = sync_serverless_meter(conn, meter_id, ended=ended)
        if serverless is not None:
            return _usage_meter_from_row(serverless)
        # Automatic Resume pauses are not billed. The wallet slices take out the
        # same seconds (_gpu_attempt_owed), or settlement would refuse the job.
        duration = billable_attempt_seconds(
            row.get("automatic_resume"), row["attempt_id"], started, ended
        )
        gpu_count = int((row.get("pricing_snapshot") or {}).get("num_gpus") or 1)
        cost = round(duration / 3600 * rate * (1 - discount), 4)
        if row.get("pricing_snapshot"):
            from service_tier_pricing import validate_tier_snapshot, usage_charge_micros

            cost = micros_to_cad(
                usage_charge_micros(validate_tier_snapshot(row["pricing_snapshot"]), duration)
            )
        updated = cur.execute(
            """UPDATE usage_meters SET completed_at=%s, duration_sec=%s,
                      gpu_seconds=%s, total_cost_micros=%s
                 WHERE meter_id=%s RETURNING *""",
            (
                ended,
                round(duration, 2),
                round(duration * gpu_count, 2),
                cad_to_micros(cost),
                meter_id,
            ),
        ).fetchone()
        return _usage_meter_from_row(updated)


# ── Invoice ──────────────────────────────────────────────────────────


@dataclass
class InvoiceLineItem:
    """Single line item on an invoice."""

    description: str = ""
    category: str = ""  # "compute", "storage", "monitoring", "security"
    quantity: float = 0.0
    unit: str = "GPU-hours"
    unit_price_cad: float = 0.0
    subtotal_cad: float = 0.0
    trust_tier: str = "community"
    job_id: str = ""
    host_id: str = ""
    province: str = ""
    line_type: str = "compute"  # compute | serverless | storage
    pricing_mode: str = ""
    gpu_model: str = ""
    stripe_product_id: str = ""
    service_tier: str = ""
    stripe_price_id: str = ""
    gpu_exclusive_price_id: str = ""
    queue_bid_price_id: str = ""
    queue_bid_units: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Invoice:
    """Customer invoice, broken out by cost category.

    Line items map to:
    - Core compute
    - Storage
    - Monitoring
    - Compute-specific security requirements
    """

    invoice_id: str = field(default_factory=lambda: f"INV-{int(time.time())}-{os.urandom(8).hex()}")
    customer_id: str = ""
    customer_name: str = ""
    currency: str = Currency.CAD

    # Period
    period_start: float = 0.0
    period_end: float = 0.0

    # Line items
    line_items: list = field(default_factory=list)

    # Totals
    subtotal_cad: float = 0.0
    tax_rate: float = 0.0  # GST/HST rate
    tax_amount_cad: float = 0.0
    total_cad: float = 0.0

    # Metadata
    created_at: float = field(default_factory=time.time)
    status: str = "draft"  # draft, issued, paid, void
    notes: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["line_items"] = [li if isinstance(li, dict) else li for li in self.line_items]
        return d


# ── Provider Attestation ─────────────────────────────────────────────
# From REPORT_MARKETING_FINAL.md: customers need supplier qualification
# evidence for procurement and compliance review.


@dataclass
class ProviderAttestation:
    """Supplier attestation bundle for procurement and compliance review."""

    attestation_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    provider_name: str = "Xcelsior"
    incorporated_in: str = "Canada"
    registration_number: str = ""
    attested_at: float = field(default_factory=time.time)
    valid_until: float = 0.0

    # Compliance
    privacy_officer_designated: bool = False
    privacy_officer_contact: str = ""
    security_posture: str = "defense-in-depth"

    def to_dict(self) -> dict:
        return asdict(self)


# ── Billing Engine ────────────────────────────────────────────────────


class BillingEngine:
    """Production billing engine with CAD pricing.

    Features:
    - Per-job metering
    - Invoice generation with auditable line items
    - Stripe Connect–ready payout structure
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path  # Legacy compat — no longer used

    @contextmanager
    def _conn(self):
        from db import _get_pg_pool
        from psycopg.rows import dict_row

        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def meter_job(
        self,
        job: dict,
        host: dict,
        host_location: Optional[dict] = None,
        trust_tier: str = "community",
        *,
        conn=None,
        active: bool = False,
    ) -> UsageMeter:
        """Create or settle the one metering record owned by this attempt.

        This is the source of truth for billing. Every completed job
        gets a usage meter that records exactly what resources were
        consumed, where they ran, and at what tier.

        Attempt-owned work stamps ``attempt_id`` and is idempotent under
        re-call for the same attempt (partial unique on attempt_id).
        Pure-legacy jobs meter by job/meter_id as before. Active repair callers
        must supply their authority-checked transaction, explicit attempt/start,
        owner and rate. Open meters have NULL completion and zero cost; closing
        them uses terminal database evidence and the captured rate. A supplied
        connection is never committed or rolled back here.
        """
        if active:
            if conn is None or not job.get("attempt_id") or not str(job.get("owner") or "").strip():
                raise ValueError("active metering requires transaction, attempt and owner")
            mode = resolve_job_pricing_mode(job)
            rate_source = job.get("spot_rate_cad") if mode == "spot" else host.get("cost_per_hour")
            if (
                rate_source is None
                or not math.isfinite(float(rate_source))
                or float(rate_source) < 0
            ):
                raise ValueError("active metering requires an explicit finite nonnegative rate")
            if mode == "spot" and (not isinstance(job.get("num_gpus"), int) or job["num_gpus"] < 1):
                raise ValueError("active spot metering requires an explicit positive GPU count")
        started = float(job.get("started_at", 0))
        if active and (not math.isfinite(started) or started <= 0):
            raise ValueError("active metering requires an authoritative start")
        completed = 0.0 if active else float(job.get("completed_at", 0))
        duration = completed - started if completed > started else 0

        # Host location is recorded on the invoice line. It never affects placement.
        country = ""
        province = ""
        if host_location:
            country = host_location.get("country", "")
            province = host_location.get("province", "")
        else:
            country = host.get("country", "")

        pricing_mode = resolve_job_pricing_mode(job)
        base_rate, _ = resolve_compute_rate_cad(job, host)
        # Paid attempts use their Stripe snapshot; historical rows keep their
        # captured rate. Host location never changes the compute amount.
        spot_discount = 0.0

        duration_hr = duration / 3600
        cost = round(duration_hr * base_rate, 4)
        if job.get("service_tier_quote"):
            from service_tier_pricing import validate_tier_snapshot, usage_charge_micros

            cost = micros_to_cad(
                usage_charge_micros(validate_tier_snapshot(job["service_tier_quote"]), duration)
            )

        attempt_id = resolve_meter_attempt_id(job)

        meter = UsageMeter(
            job_id=job.get("job_id", ""),
            host_id=host.get("host_id", ""),
            owner=job.get("owner", ""),
            attempt_id=attempt_id,
            started_at=started,
            completed_at=completed,
            duration_sec=round(duration, 2),
            gpu_seconds=round(
                duration * int((job.get("service_tier_quote") or {}).get("num_gpus") or 1), 2
            ),
            gpu_model=host.get("gpu_model", ""),
            vram_gb=float(job.get("vram_needed_gb", 0)),
            xcu_score=float(host.get("compute_score", 0)),
            country=country,
            province=province,
            trust_tier=trust_tier,
            base_rate_per_hour=base_rate,
            spot_discount=spot_discount,
            pricing_mode=pricing_mode,
            total_cost_cad=cost,
            pricing_snapshot=dict(job.get("service_tier_quote") or {}),
        )

        # One INSERT authority for legacy, terminal and active usage. ON
        # CONFLICT waits for a competing insert without aborting the caller's
        # transaction or discarding unrelated work/evidence.
        with nullcontext(conn) if conn is not None else self._conn() as meter_conn:
            from psycopg.rows import dict_row
            from psycopg.types.json import Jsonb

            with meter_conn.cursor(row_factory=dict_row) as cur:
                conflict = (
                    "(attempt_id) WHERE attempt_id IS NOT NULL" if attempt_id else "(meter_id)"
                )
                inserted = cur.execute(
                    f"""INSERT INTO usage_meters
                       (meter_id, job_id, host_id, owner, started_at, completed_at,
                        duration_sec, gpu_seconds, gpu_model, vram_gb,
                        gpu_utilization_pct, xcu_score, country, province,
                        trust_tier, base_rate_per_hour, spot_discount, pricing_mode,
                        total_cost_micros, created_at, attempt_id, pricing_snapshot)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                               %s, %s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT {conflict} DO NOTHING RETURNING *""",
                    (
                        meter.meter_id,
                        meter.job_id,
                        meter.host_id,
                        meter.owner,
                        meter.started_at,
                        None if active else meter.completed_at,
                        meter.duration_sec,
                        meter.gpu_seconds,
                        meter.gpu_model,
                        meter.vram_gb,
                        meter.gpu_utilization_pct,
                        meter.xcu_score,
                        meter.country,
                        meter.province,
                        meter.trust_tier,
                        meter.base_rate_per_hour,
                        meter.spot_discount,
                        meter.pricing_mode,
                        cad_to_micros(meter.total_cost_cad),
                        time.time(),
                        attempt_id,
                        Jsonb(meter.pricing_snapshot),
                    ),
                ).fetchone()
                if inserted is None:
                    existing = cur.execute(
                        (
                            "SELECT * FROM usage_meters WHERE attempt_id=%s FOR UPDATE"
                            if attempt_id
                            else "SELECT * FROM usage_meters WHERE meter_id=%s FOR UPDATE"
                        ),
                        (attempt_id or meter.meter_id,),
                    ).fetchone()
                    prior = _usage_meter_from_row(existing)
                    if prior.job_id != meter.job_id or prior.host_id != meter.host_id:
                        raise ValueError("meter ownership does not match attempt caller")
                    if not active and prior.completed_at <= 0 and attempt_id:
                        settled = settle_attempt_meter(meter_conn, attempt_id, prior.meter_id)
                        if settled is None:
                            raise ValueError("open meter requires valid terminal attempt evidence")
                        return settled
                    return prior

        log.info(
            "METERED job=%s attempt=%s cost=$%.4f CAD mode=%s tier=%s",
            meter.job_id,
            (attempt_id or "")[:8] or "—",
            meter.total_cost_cad,
            pricing_mode,
            trust_tier,
        )
        return meter

    def generate_invoice(
        self,
        customer_id: str,
        customer_name: str,
        period_start: float,
        period_end: float,
        tax_rate: Optional[float] = 0.0,  # Usage spends pretax wallet credit.
        customer_province: str = "",  # Only used for an explicit tax calculation.
        *,
        persist: bool = True,
    ) -> Invoice:
        """Generate an itemized usage invoice for a billing period.

        Wallet debits happen continuously; this invoice is what customers see
        on request or on monthly summaries. Line items are grouped (not per-job
        pickers): GPU by model × tier × mode, serverless by GPU tier, storage
        by volume. A charge belongs to the half-open period containing its
        completion time, including usage that started in an earlier month.
        Read endpoints use persist=False to preview without issuing records.
        """
        if tax_rate is None:
            if customer_province.strip().upper() not in PROVINCE_TAX_RATES:
                raise ValueError(
                    "A valid Canadian province is required for a provincial tax calculation"
                )
            tax_rate, _desc = get_tax_rate_for_province(customer_province)
        if not (
            math.isfinite(period_start)
            and math.isfinite(period_end)
            and 0 <= period_start < period_end
        ):
            raise ValueError("Invoice period must have finite, increasing timestamps")
        if not math.isfinite(tax_rate) or not 0 <= tax_rate <= 1:
            raise ValueError("Invoice tax rate must be between zero and one")
        # Numeric spellings (0, 0.0, -0.0) represent the same statement and
        # must not produce different deterministic preview identifiers.
        tax_rate = 0.0 if tax_rate == 0 else float(tax_rate)

        line_items: list[dict] = []
        subtotal_micros = 0

        def _mode_label(mode: str) -> str:
            labels = {
                "on_demand": "On-Demand",
                "spot": "Spot",
                "reserved_1mo": "Reserved 1 Month",
                "reserved_3mo": "Reserved 3 Months",
                "reserved_1yr": "Reserved 1 Year",
            }
            return labels.get(mode, mode.replace("_", " ").title())

        with self._conn() as conn:
            # ── GPU instances (grouped) ──
            gpu_rows = conn.execute(
                """SELECT
                    gpu_model,
                    trust_tier,
                    COALESCE(pricing_mode, 'on_demand') AS pricing_mode,
                    COALESCE(pricing_snapshot->>'tier','') AS service_tier,
                    COALESCE(pricing_snapshot->>'stripe_price_id','') AS stripe_price_id,
                    COALESCE(pricing_snapshot->>'gpu_exclusive_price_id','') AS gpu_exclusive_price_id,
                    COALESCE(pricing_snapshot->>'queue_bid_price_id','') AS queue_bid_price_id,
                    COALESCE((pricing_snapshot->>'queue_bid_units')::bigint,0) AS queue_bid_units,
                    SUM(CASE WHEN pricing_snapshot ? 'stripe_price_id'
                             THEN gpu_seconds ELSE duration_sec END) / 3600.0 AS gpu_hours,
                    SUM(total_cost_micros) AS subtotal_micros,
                    MAX(province) AS province
                FROM usage_meters
                WHERE owner = %s
                  AND NOT EXISTS (SELECT 1 FROM jobs j WHERE j.job_id=usage_meters.job_id
                      AND j.spec->>'job_type'='serverless_worker')
                  AND completed_at >= %s
                  AND completed_at < %s
                  AND total_cost_micros > 0
                GROUP BY gpu_model, trust_tier, COALESCE(pricing_mode, 'on_demand'),
                         pricing_snapshot->>'tier', pricing_snapshot->>'stripe_price_id',
                         pricing_snapshot->>'gpu_exclusive_price_id',
                         pricing_snapshot->>'queue_bid_price_id',pricing_snapshot->>'queue_bid_units'
                HAVING SUM(total_cost_micros) / 1000000.0 > 0
                ORDER BY subtotal_micros DESC, gpu_model, trust_tier, pricing_mode""",
                (customer_id, period_start, period_end),
            ).fetchall()

            for row in gpu_rows:
                cost_micros = int(row["subtotal_micros"])
                cost = micros_to_cad(cost_micros)
                hours = float(row["gpu_hours"])
                mode = str(row["pricing_mode"])
                li = InvoiceLineItem(
                    description=(
                        f"{row['gpu_model']} — {_mode_label(mode)} "
                        f"({row['service_tier'] or row['trust_tier']} tier)"
                        + (" + GPU exclusivity" if row["gpu_exclusive_price_id"] else "")
                        + (" + queue bid" if row["queue_bid_price_id"] else "")
                    ),
                    category="compute",
                    quantity=hours,
                    unit="GPU-hours",
                    unit_price_cad=cost / hours if hours > 0 else 0.0,
                    subtotal_cad=cost,
                    trust_tier=row["trust_tier"],
                    province=row["province"] or "",
                    line_type="compute",
                    pricing_mode=mode,
                    gpu_model=row["gpu_model"],
                    service_tier=row["service_tier"],
                    stripe_price_id=row["stripe_price_id"],
                    gpu_exclusive_price_id=row["gpu_exclusive_price_id"],
                    queue_bid_price_id=row["queue_bid_price_id"],
                    queue_bid_units=int(row["queue_bid_units"]),
                )
                line_items.append(li.to_dict())
                subtotal_micros += cost_micros

            # ── Serverless inference (grouped by GPU tier) ──
            sl_rows = conn.execute(
                """SELECT
                    gpu_model,
                    resource_type,
                    COALESCE(SUM(duration_seconds), 0) AS worker_seconds,
                    SUM(amount_micros) AS subtotal_micros
                FROM billing_cycles
                WHERE customer_id = %s
                  AND resource_type IN ('serverless_gpu', 'serverless_gpu_cold_start')
                  AND status = 'charged'
                  AND period_end >= %s
                  AND period_end < %s
                GROUP BY gpu_model, resource_type
                HAVING SUM(amount_micros) > 0
                ORDER BY subtotal_micros DESC, gpu_model, resource_type""",
                (customer_id, period_start, period_end),
            ).fetchall()

            for row in sl_rows:
                cost_micros = int(row["subtotal_micros"])
                cost = micros_to_cad(cost_micros)
                gpu_tier = str(row["gpu_model"] or "serverless")
                rtype = str(row["resource_type"])
                cold = " (cold start)" if rtype == "serverless_gpu_cold_start" else ""
                hours = float(row["worker_seconds"] or 0) / 3600.0
                li = InvoiceLineItem(
                    description=f"Serverless — {gpu_tier}{cold}",
                    category="compute",
                    quantity=hours,
                    unit="GPU-hours",
                    unit_price_cad=cost / hours if hours > 0 else 0.0,
                    subtotal_cad=cost,
                    line_type="serverless",
                    gpu_model=gpu_tier,
                    pricing_mode="on_demand",
                )
                line_items.append(li.to_dict())
                subtotal_micros += cost_micros

            # ── Persistent storage (per volume) ──
            vol_rows = conn.execute(
                """SELECT
                    bc.job_id,
                    COALESCE(v.name, bc.job_id) AS volume_name,
                    COALESCE(SUM(bc.duration_seconds), 0) AS billed_seconds,
                    SUM(bc.amount_micros) AS subtotal_micros
                FROM billing_cycles bc
                LEFT JOIN volumes v ON v.volume_id = bc.job_id
                WHERE bc.customer_id = %s
                  AND bc.resource_type = 'volume'
                  AND bc.status = 'charged'
                  AND bc.period_end >= %s
                  AND bc.period_end < %s
                GROUP BY bc.job_id, v.name
                HAVING SUM(bc.amount_micros) > 0
                ORDER BY subtotal_micros DESC, bc.job_id""",
                (customer_id, period_start, period_end),
            ).fetchall()

            for row in vol_rows:
                cost_micros = int(row["subtotal_micros"])
                cost = micros_to_cad(cost_micros)
                hours = float(row["billed_seconds"] or 0) / 3600.0
                li = InvoiceLineItem(
                    description=f"Storage — {row['volume_name']}",
                    category="storage",
                    quantity=hours,
                    # Cycles record time and charge, not historical volume size.
                    # The present size cannot reconstruct billed GB-hours.
                    unit="volume-hours",
                    unit_price_cad=round(cost / hours, 6) if hours > 0 else 0.0,
                    subtotal_cad=cost,
                    job_id=row["job_id"],
                    line_type="storage",
                    gpu_model="storage",
                )
                line_items.append(li.to_dict())
                subtotal_micros += cost_micros

        try:
            from stripe_catalog import enrich_invoice_lines_with_catalog

            enrich_invoice_lines_with_catalog(line_items)
        except Exception as exc:
            log.debug("Stripe catalog enrichment skipped: %s", exc)

        # Preserve micro-CAD across groups, then round the displayed subtotal
        # and tax once using the same half-up currency rule as wallet money.
        subtotal_minor = cad_to_minor(Decimal(subtotal_micros) / 1_000_000)
        tax_minor = cad_to_minor(Decimal(subtotal_minor) / 100 * Decimal(str(tax_rate)))
        subtotal = minor_to_cad(subtotal_minor)
        tax = minor_to_cad(tax_minor)
        total = minor_to_cad(subtotal_minor + tax_minor)

        invoice = Invoice(
            customer_id=customer_id,
            customer_name=customer_name,
            period_start=period_start,
            period_end=period_end,
            line_items=line_items,
            subtotal_cad=subtotal,
            tax_rate=tax_rate,
            tax_amount_cad=tax,
            total_cad=total,
        )

        if not persist:
            # A draft identifies a customer/period, not a new issued document
            # on each read. Its contents may change as usage completes.
            identity = json.dumps([customer_id, float(period_start), float(period_end), tax_rate])
            invoice.invoice_id = f"DRAFT-{uuid.uuid5(uuid.NAMESPACE_URL, identity).hex}"
            return invoice

        # Persist
        with self._conn() as conn:
            from psycopg.types.json import Jsonb

            conn.execute(
                """INSERT INTO invoices
                   (invoice_id, customer_id, customer_name, currency,
                    period_start, period_end, line_items, subtotal_micros,
                    tax_rate, tax_amount_micros, total_micros,
                    created_at, status, notes)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    invoice.invoice_id,
                    invoice.customer_id,
                    invoice.customer_name,
                    invoice.currency,
                    invoice.period_start,
                    invoice.period_end,
                    Jsonb(invoice.line_items),
                    # Integer micros in storage; the dataclass keeps CAD, which
                    # is what the API and the PDF renderer speak.
                    round(invoice.subtotal_cad * 1_000_000),
                    invoice.tax_rate,
                    round(invoice.tax_amount_cad * 1_000_000),
                    round(invoice.total_cad * 1_000_000),
                    invoice.created_at,
                    invoice.status,
                    invoice.notes,
                ),
            )

        log.info(
            "INVOICE %s customer=%s total=$%.2f CAD",
            invoice.invoice_id,
            customer_id,
            total,
        )
        return invoice

    def record_payout(
        self,
        provider_id: str,
        job_id: str,
        gross_amount_cad: float,
        platform_fee_pct: float = 0.15,  # 15% platform fee
    ) -> dict:
        """Record a payout to a compute provider (Stripe Connect ready).

        Platform takes a percentage; remainder goes to provider.
        """
        fee = round(gross_amount_cad * platform_fee_pct, 4)
        payout = round(gross_amount_cad - fee, 4)
        payout_id = f"PAY-{int(time.time())}-{os.urandom(8).hex()}"

        with self._conn() as conn:
            conn.execute(
                """INSERT INTO payout_ledger
                   (payout_id, provider_id, job_id, amount_micros,
                    platform_fee_micros, provider_payout_micros, status, created_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    payout_id,
                    provider_id,
                    job_id,
                    round(gross_amount_cad * 1_000_000),
                    round(fee * 1_000_000),
                    round(payout * 1_000_000),
                    "pending",
                    time.time(),
                ),
            )

        log.info(
            "PAYOUT %s provider=%s job=%s gross=$%.4f fee=$%.4f payout=$%.4f",
            payout_id,
            provider_id,
            job_id,
            gross_amount_cad,
            fee,
            payout,
        )

        return {
            "payout_id": payout_id,
            "provider_id": provider_id,
            "job_id": job_id,
            "gross_amount_cad": gross_amount_cad,
            "platform_fee_cad": fee,
            "provider_payout_cad": payout,
            "status": "pending",
        }

    def get_usage_summary(
        self,
        customer_id: str,
        period_start: float,
        period_end: float,
    ) -> dict:
        """Usage summary for dashboard / reporting."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT
                    COUNT(*) as job_count,
                    SUM(duration_sec) as total_duration_sec,
                    SUM(gpu_seconds) as total_gpu_seconds,
                    SUM(total_cost_micros) / 1000000.0 AS total_cost_cad,
                    SUM(CASE WHEN COALESCE(pricing_mode, 'on_demand') = 'spot'
                        THEN total_cost_micros / 1000000.0 ELSE 0 END) as spot_cost,
                    SUM(CASE WHEN COALESCE(pricing_mode, 'on_demand') != 'spot'
                        THEN total_cost_micros / 1000000.0 ELSE 0 END) as on_demand_cost,
                    COUNT(DISTINCT host_id) as hosts_used,
                    COUNT(DISTINCT trust_tier) as tiers_used
                FROM usage_meters
                WHERE owner = %s AND started_at >= %s AND completed_at <= %s""",
                (customer_id, period_start, period_end),
            ).fetchone()

        return {
            "customer_id": customer_id,
            "period_start": period_start,
            "period_end": period_end,
            "job_count": rows["job_count"] or 0,
            "total_gpu_hours": round((rows["total_gpu_seconds"] or 0) / 3600, 2),
            "total_cost_cad": round(rows["total_cost_cad"] or 0, 2),
            "spot_spend_cad": round(rows["spot_cost"] or 0, 2),
            "on_demand_spend_cad": round(rows["on_demand_cost"] or 0, 2),
            "hosts_used": rows["hosts_used"] or 0,
            "tiers_used": rows["tiers_used"] or 0,
            "currency": "CAD",
        }

    # ── Reserved Commitments (UI-5.2) ─────────────────────────────────

    def record_reservation(self, c: dict) -> None:
        """Persist a reserved pricing commitment.

        Idempotent on ``commitment_id`` so a retried POST does not create
        duplicate commitments. Caller supplies the fully-priced commitment
        dict (see ``routes/billing.py:api_reserve_commitment``).

        Callers speak CAD; storage is integer micros. Converting here keeps the
        unit boundary in one place instead of at every call site.
        """
        c = {
            **c,
            "base_rate_micros": round(float(c["base_rate_cad"]) * 1_000_000),
            "discounted_rate_micros": round(float(c["discounted_rate_cad"]) * 1_000_000),
        }
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO reserved_commitments
                    (commitment_id, customer_id, commitment_type, gpu_model,
                     quantity, province, base_rate_micros, discounted_rate_micros,
                     discount_pct, min_hours_per_day, status, created_at,
                     start_at, end_at)
                   VALUES (%(commitment_id)s, %(customer_id)s, %(commitment_type)s,
                           %(gpu_model)s, %(quantity)s, %(province)s,
                           %(base_rate_micros)s, %(discounted_rate_micros)s,
                           %(discount_pct)s, %(min_hours_per_day)s, %(status)s,
                           %(created_at)s, %(start_at)s, %(end_at)s)
                   ON CONFLICT (commitment_id) DO NOTHING""",
                c,
            )

    def list_reservations(self, customer_id: str) -> list[dict]:
        """Return a customer's reserved commitments with realized savings.

        Realized savings are grounded in actual consumption: GPU-hours
        metered on the committed GPU model during the commitment window,
        times the per-hour gap between on-demand and discounted rates. A
        commitment past its ``end_at`` that is still ``active`` is reported
        as ``expired`` (the row is not mutated).
        """
        now = time.time()
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT *, "
                "  base_rate_micros::double precision / 1000000.0 AS base_rate_cad, "
                "  discounted_rate_micros::double precision / 1000000.0 AS discounted_rate_cad "
                "FROM reserved_commitments WHERE customer_id = %s "
                "ORDER BY created_at DESC",
                (customer_id,),
            ).fetchall()
            out: list[dict] = []
            for row in rows:
                r = dict(row)
                used = conn.execute(
                    "SELECT COALESCE(SUM(gpu_seconds), 0) AS secs "
                    "FROM usage_meters "
                    "WHERE owner = %s AND gpu_model = %s "
                    "AND started_at >= %s AND started_at < %s",
                    (customer_id, r["gpu_model"], r["start_at"], r["end_at"]),
                ).fetchone()
                used_hours = float(used["secs"] or 0) / 3600.0
                per_hour_savings = max(
                    0.0, float(r["base_rate_cad"]) - float(r["discounted_rate_cad"])
                )
                r["realized_hours"] = round(used_hours, 2)
                r["realized_savings_cad"] = round(used_hours * per_hour_savings, 2)
                if r["status"] == "active" and now >= float(r["end_at"]):
                    r["status"] = "expired"
                r["is_active"] = r["status"] == "active"
                out.append(r)
            return out

    def generate_attestation(self) -> ProviderAttestation:
        """Generate a provider attestation bundle for procurement and compliance review."""
        return ProviderAttestation(
            valid_until=time.time() + 365 * 86400,  # 1 year validity
        )

    # ── Refund Logic (REPORT_FEATURE_1.md) ────────────────────────────

    def process_refund(self, job_id: str, exit_code: int, failure_reason: str = "") -> dict:
        """Determine and process refund for a failed job.

        From REPORT_FEATURE_1.md:
          - Hardware error → full refund
          - User OOM (exit 137) → zero refund
          - Network timeout → partial refund (50%)
        """
        with self._conn() as conn:
            row = conn.execute(
                """SELECT MIN(owner) AS owner,
                          COALESCE(SUM(total_cost_micros), 0) AS total_cost_micros,
                          COUNT(*) AS n
                     FROM usage_meters WHERE job_id = %s""",
                (job_id,),
            ).fetchone()
            charged = conn.execute(
                """SELECT COALESCE(SUM(-amount_micros), 0) AS charged_micros
                     FROM wallet_transactions
                    WHERE job_id = %s AND tx_type = 'charge' AND amount_micros < 0""",
                (job_id,),
            ).fetchone()
            already = conn.execute(
                """SELECT COALESCE(SUM(amount_micros), 0) AS refunded_micros
                     FROM wallet_transactions
                    WHERE job_id = %s AND tx_type = 'refund' AND amount_micros > 0""",
                (job_id,),
            ).fetchone()

        if not row or not row["n"]:
            return {"refund": False, "reason": "No usage record found"}

        meter_micros = int(row["total_cost_micros"] or 0)
        charged_micros = int(charged["charged_micros"] or 0) if charged else 0
        refunded_micros = int(already["refunded_micros"] or 0) if already else 0
        # A job is the sum of its attempts. When the wallet was actually
        # charged, the refund cannot exceed that charge minus what was
        # already returned. A meter with no charge row still refunds the meter.
        if charged_micros:
            room = max(0, charged_micros - refunded_micros)
            basis_micros = min(meter_micros, room)
        else:
            basis_micros = meter_micros
        cost = micros_to_cad(basis_micros)

        # Classify failure type and determine refund
        if exit_code == 137:
            # User-side OOM — no refund
            refund_pct = 0.0
            classification = "user_oom"
        elif exit_code in (139, 134, 136):
            # SEGFAULT / SIGABRT / SIGFPE — likely user code error
            refund_pct = 0.0
            classification = "user_code_error"
        elif exit_code in (-1, 255) or "hardware" in failure_reason.lower():
            # Hardware error — full refund
            refund_pct = 1.0
            classification = "hardware_error"
        elif "timeout" in failure_reason.lower() or "network" in failure_reason.lower():
            # Network/timeout — partial refund
            refund_pct = 0.5
            classification = "network_error"
        elif "gpu" in failure_reason.lower() or "cuda" in failure_reason.lower():
            # GPU/CUDA error — full refund (host-side)
            refund_pct = 1.0
            classification = "gpu_error"
        else:
            # Unknown — partial refund, review needed
            refund_pct = 0.5
            classification = "unknown"

        refund_amount = round(cost * refund_pct, 4)

        result = {
            "job_id": job_id,
            "exit_code": exit_code,
            "failure_reason": failure_reason,
            "classification": classification,
            "original_cost_cad": cost,
            "refund_percentage": refund_pct,
            "refund_amount_cad": refund_amount,
            "refund": refund_amount > 0,
            "is_host_fault": classification in ("hardware_error", "gpu_error", "network_error"),
        }

        if refund_amount > 0:
            # One refund per job. The key is the job, not the classification:
            # a second call with a different exit code is a second claim on
            # the same spend, and crediting it would refund money twice.
            credited = self._credit_wallet(
                row["owner"],
                refund_amount,
                f"Refund for job {job_id} ({classification})",
                idempotency_key=f"refund:{job_id}",
            )
            if credited.get("dedup"):
                result["refund"] = False
                result["refund_amount_cad"] = 0.0
                result["already_refunded"] = True
                result["reason"] = "This job has already been refunded"

        log.info(
            "REFUND job=%s classification=%s refund=$%.4f CAD (%.0f%%)",
            job_id,
            classification,
            refund_amount,
            refund_pct * 100,
        )
        return result

    # ── Credit/Wallet System (REPORT_FEATURE_1.md) ────────────────────

    def _ensure_wallet_table(self):
        pass  # Tables managed by Alembic migrations

    def get_wallet(self, customer_id: str, *, conn=None) -> dict:
        """Get or create a customer wallet.

        Includes ``held_cad`` and ``available_cad`` (ledger − active holds)
        when the ``wallet_holds`` table is present.
        """
        from psycopg.rows import dict_row

        self._ensure_wallet_table()
        with nullcontext(conn) if conn is not None else self._conn() as connection:
            with connection.cursor(row_factory=dict_row) as cursor:
                row = cursor.execute(
                    "SELECT * FROM wallets WHERE customer_id = %s",
                    (customer_id,),
                ).fetchone()
            if not row:
                # Create new wallet
                now = time.time()
                connection.execute(
                    """INSERT INTO wallets
                       (customer_id, balance_micros, total_deposited_micros,
                        total_spent_micros, total_refunded_micros,
                        grace_until, status, created_at, updated_at)
                       VALUES (%s, 0, 0, 0, 0, 0, 'active', %s, %s)""",
                    (customer_id, now, now),
                )
                row = {
                    "customer_id": customer_id,
                    "balance_cad": 0.0,
                    "total_deposited_cad": 0.0,
                    "total_spent_cad": 0.0,
                    "total_refunded_cad": 0.0,
                    "grace_until": 0.0,
                    "status": "active",
                }
            else:
                row = dict(row)

            # The CAD keys are a presentation view derived from the integer
            # columns, not a second stored representation. Deriving them here
            # keeps every caller's row["balance_cad"] working while the
            # database holds exactly one authoritative number.
            for base in ("balance", "total_deposited", "total_spent", "total_refunded"):
                row[f"{base}_cad"] = micros_to_cad(row.get(f"{base}_micros") or 0)

            held = self._active_holds_total(connection, customer_id)
            row["held_cad"] = held
            row["available_micros"] = max(
                0, int(row.get("balance_micros") or 0) - cad_to_micros(held)
            )
            row["available_cad"] = micros_to_cad(row["available_micros"])
            # Low-balance UX signals (warning before hard stop at zero).
            warn_at = micros_to_cad(row.get("auto_topup_threshold_micros") or 0) or float(
                os.environ.get("XCELSIOR_LOW_BALANCE_WARN_CAD", "5.0")
            )
            row["low_balance_threshold_cad"] = warn_at
            row["low_balance"] = row["available_cad"] <= warn_at
            row["hard_stop"] = row["available_cad"] <= 0 or (row.get("status") == "suspended")
            return row

    def _active_holds_total(
        self, conn: Any, customer_id: str, *, now: float | None = None
    ) -> float:
        """Sum of non-expired held amount for a customer (expires stale holds)."""
        now = time.time() if now is None else now
        try:
            conn.execute(
                """
                UPDATE wallet_holds
                   SET status = 'expired',
                       updated_at = %s,
                       released_at = COALESCE(released_at, %s)
                 WHERE customer_id = %s
                   AND status = 'held'
                   AND expires_at <= %s
                """,
                (now, now, customer_id, now),
            )
            row = conn.execute(
                """
                SELECT COALESCE(SUM(amount_micros) / 1000000.0, 0) AS held
                  FROM wallet_holds
                 WHERE customer_id = %s
                   AND status = 'held'
                   AND expires_at > %s
                """,
                (customer_id, now),
            ).fetchone()
        except Exception as exc:
            # Table missing mid-rollout: treat as zero holds.
            log.debug("wallet_holds sum skipped: %s", exc)
            return 0.0
        if row is None:
            return 0.0
        return float(row["held"] if isinstance(row, dict) else row[0] or 0)

    def available_balance_cad(self, customer_id: str) -> float:
        """Ledger balance minus durable active holds."""
        wallet = self.get_wallet(customer_id)
        return float(wallet.get("available_cad", wallet.get("balance_cad", 0)) or 0)

    def expire_stale_wallet_holds(self, *, limit: int = 500) -> int:
        """CAS held→expired for past-due holds. Idempotent; multi-replica safe.

        Returns the number of rows transitioned. Expired holds no longer
        reduce available balance. Safe to call from a durable scheduled
        task and from lazy balance reads (via ``_active_holds_total``).
        """
        now = time.time()
        try:
            with self._conn() as conn:
                rows = conn.execute(
                    """
                    UPDATE wallet_holds
                       SET status = 'expired',
                           updated_at = %s,
                           released_at = COALESCE(released_at, %s)
                     WHERE hold_id IN (
                         SELECT hold_id FROM wallet_holds
                          WHERE status = 'held'
                            AND expires_at <= %s
                          ORDER BY expires_at ASC
                          LIMIT %s
                          FOR UPDATE SKIP LOCKED
                     )
                     RETURNING hold_id
                    """,
                    (now, now, now, max(1, int(limit))),
                ).fetchall()
            n = len(rows or [])
            if n:
                log.info("WALLET HOLD EXPIRE count=%d", n)
            return n
        except Exception as exc:
            log.debug("expire_stale_wallet_holds skipped: %s", exc)
            return 0

    # A hold whose launch never became a job, or whose job has already ended,
    # is not protecting anything. Leave a live job's hold alone. The grace
    # period is long enough that a launch still placing is not swept.
    ORPHAN_HOLD_GRACE_SEC = 900
    ORPHAN_HOLD_ALERT_AT = 25
    _TERMINAL_JOB_STATUSES = (
        "succeeded",
        "failed",
        "cancelled",
        "canceled",
        "preempted",
        "lost",
        "fenced",
        "completed",
        "stopped",
        "expired",
    )

    def release_orphaned_wallet_holds(
        self,
        *,
        grace_sec: int | None = None,
        limit: int = 500,
        alert_at: int | None = None,
    ) -> dict:
        """Release active holds whose job is terminal or was never placed."""
        now = time.time()
        grace = self.ORPHAN_HOLD_GRACE_SEC if grace_sec is None else int(grace_sec)
        threshold = self.ORPHAN_HOLD_ALERT_AT if alert_at is None else int(alert_at)
        cutoff = now - grace
        with self._conn() as conn:
            rows = conn.execute(
                """
                UPDATE wallet_holds
                   SET status = 'released', released_at = %s, updated_at = %s
                 WHERE hold_id IN (
                     SELECT h.hold_id
                       FROM wallet_holds h
                       LEFT JOIN jobs j ON j.job_id = h.job_id
                      WHERE h.status = 'held'
                        AND h.created_at <= %s
                        AND (j.job_id IS NULL OR j.status = ANY(%s))
                      ORDER BY h.created_at
                      LIMIT %s
                        FOR UPDATE OF h SKIP LOCKED
                 )
                 RETURNING hold_id, job_id, customer_id, amount_micros
                """,
                (now, now, cutoff, list(self._TERMINAL_JOB_STATUSES), max(1, int(limit))),
            ).fetchall()
        released = [
            {
                "hold_id": str(r["hold_id"]),
                "job_id": r["job_id"],
                "customer_id": r["customer_id"],
                "amount_micros": int(r["amount_micros"] or 0),
            }
            for r in rows or []
        ]
        if released:
            log.info(
                "ORPHAN HOLD RELEASE count=%d holds=%s",
                len(released),
                ",".join(item["hold_id"] for item in released),
            )
        if len(released) > threshold:
            self._alert_orphan_holds(len(released))
        return {"released": released, "count": len(released)}

    def _alert_orphan_holds(self, count: int) -> None:
        from datetime import datetime, timezone

        from control_plane import ops_alerts
        from control_plane.db import control_plane_transaction

        try:
            when = datetime.now(timezone.utc)
            with control_plane_transaction() as conn:
                ops_alerts.record_scheduler_alert(
                    conn,
                    kind="orphan_wallet_holds",
                    subject="sweep",
                    started_at=when,
                    ended_at=when,
                    summary=f"Released {count} wallet holds whose jobs were terminal or never placed.",
                    labels={"count": str(count)},
                    severity="warning",
                )
        except Exception as exc:
            log.warning("orphan hold sweep was not alerted: %s", exc)

    def wallet_has_available_funds(
        self, customer_id: str, *, required_cad: float = 0.0, own_job_id: str | None = None
    ) -> dict:
        """Fund gate for start/restart: not suspended, and available covers ``required_cad``.

        Available must always be positive. Start and restart pass one billing
        slice of the workload, so a resumed attempt can pay for its first
        slice instead of running it unpaid and being stopped afterwards.

        ``own_job_id`` counts that job's own holds as available to it: an
        instance with a spending limit keeps its budget held while stopped, and
        that money is reserved for exactly this restart.

        Returns ``{ok, reason?, available_cad, balance_cad, held_cad, status}``.
        """
        wallet = self.get_wallet(customer_id)
        status = wallet.get("status") or "active"
        balance = float(wallet.get("balance_cad") or 0)
        available = float(wallet.get("available_cad", balance) or 0)
        held = float(wallet.get("held_cad") or 0)
        if own_job_id:
            own = self._job_holds_micros(own_job_id, customer_id)
            if own:
                available = micros_to_cad(
                    min(cad_to_micros(balance), cad_to_micros(available) + own)
                )
                held = micros_to_cad(max(0, cad_to_micros(held) - own))
        if status == "suspended":
            return {
                "ok": False,
                "reason": "wallet_suspended",
                "available_cad": available,
                "balance_cad": balance,
                "held_cad": held,
                "status": status,
            }
        if available <= 0 or cad_to_micros(available) < cad_to_micros(max(0.0, required_cad)):
            return {
                "ok": False,
                "reason": "insufficient_available",
                "available_cad": available,
                "balance_cad": balance,
                "held_cad": held,
                "required_cad": required_cad,
                "status": status,
            }
        return {
            "ok": True,
            "available_cad": available,
            "balance_cad": balance,
            "held_cad": held,
            "status": status,
        }

    def _job_holds_micros(self, job_id: str, customer_id: str) -> int:
        """Live holds linked to one job, in micros."""
        with self._conn() as conn:
            row = conn.execute(
                """SELECT COALESCE(SUM(amount_micros), 0)::bigint AS held FROM wallet_holds
                    WHERE job_id = %s AND customer_id = %s AND status = 'held'
                      AND expires_at > %s""",
                (job_id, customer_id, time.time()),
            ).fetchone()
        return int((row["held"] if isinstance(row, dict) else row[0]) or 0) if row else 0

    def resume_slice_cad(self, conn: Any, job: dict) -> float:
        """One periodic billing slice of an admitted workload, for the start gate.

        Priced at the rate its latest attempt was captured at. A workload that
        never ran uses its approved ceiling, else the launch estimate.
        """
        from control_plane.attempt_billing import bound_billing_inputs

        raw_spec = job.get("spec")
        spec: dict = raw_spec if isinstance(raw_spec, dict) else {}
        rate: float | None = None
        latest = conn.execute(
            """SELECT a.host_id,a.spec_hash AS attempt_hash,
                      a.placement_explanation->'billing_snapshot' AS quote
                 FROM job_attempts a
                WHERE a.job_id=%s AND a.placement_explanation->'billing_snapshot' IS NOT NULL
                ORDER BY a.attempt_number DESC LIMIT 1""",
            (job["job_id"],),
        ).fetchone()
        if latest is not None:
            try:
                inputs, host = bound_billing_inputs(
                    spec,
                    job.get("spec_hash"),
                    latest["attempt_hash"],
                    latest["quote"],
                    latest["host_id"],
                )
                rate = resolve_compute_rate_cad(inputs, host)[0]
            except (TypeError, ValueError, KeyError, OverflowError):
                rate = None
        if rate is None:
            ceiling = spec.get("max_price_per_hour")
            if (
                isinstance(ceiling, (int, float))
                and not isinstance(ceiling, bool)
                and math.isfinite(float(ceiling))
                and float(ceiling) > 0
            ):
                rate = float(ceiling)
            else:
                rate = self.estimate_launch_hold_cad(
                    pricing_mode=resolve_job_pricing_mode(spec),
                    gpu_model=spec.get("gpu_model") or None,
                    num_gpus=int(spec.get("num_gpus") or 1),
                )
        return round(max(0.0, rate) * PERIODIC_BILLING_INTERVAL_SEC / 3600, 6)

    def estimate_launch_hold_cad(
        self,
        *,
        pricing_mode: str = "on_demand",
        gpu_model: str | None = None,
        num_gpus: int = 1,
        host: dict | None = None,
        tier: str = "standard",
        service_tier_price_id: str | None = None,
        gpu_exclusive_price_id: str | None = None,
        queue_bid_units: int = 0,
        queue_bid_price_id: str | None = None,
        gpu_exclusive: bool = False,
    ) -> float:
        """CAD amount to reserve for one launch (≈ one hour of compute)."""
        n = max(1, int(num_gpus or 1))
        mode = (pricing_mode or "on_demand").strip().lower()
        if gpu_model:
            from service_tier_pricing import quote_tier

            return quote_tier(
                gpu_model,
                mode,
                tier=tier,
                num_gpus=n,
                price_id=service_tier_price_id,
                gpu_exclusive=gpu_exclusive,
                gpu_exclusive_price_id=gpu_exclusive_price_id,
                queue_bid_units=queue_bid_units,
                queue_bid_price_id=queue_bid_price_id,
            )["total_per_hour_cad"]
        if tier != "standard" or service_tier_price_id or gpu_exclusive or queue_bid_units:
            raise ValueError("A priced service tier requires a GPU model")
        if mode == "spot":
            model = (gpu_model or "").strip() or "RTX 4090"
            try:
                from spot_pricing import compute_live_spot_quote

                return round(max(0.01, compute_live_spot_quote(model).rate_cad * n), 4)
            except Exception:
                return round(max(0.01, 0.20 * n), 4)
        # On-demand: prefer host rate, else a conservative default per GPU.
        if host and host.get("cost_per_hour") is not None:
            return round(max(0.01, float(host["cost_per_hour"]) * n), 4)
        return round(max(0.01, 0.20 * n), 4)

    def create_wallet_hold(
        self,
        customer_id: str,
        amount_cad: float,
        *,
        idempotency_key: str | None = None,
        job_id: str | None = None,
        expires_in_sec: int = 3600,
        reason: str = "launch",
    ) -> dict:
        """Create a durable fund hold if available balance is sufficient.

        Locks the wallet row so concurrent creates see each other's holds.
        Returns ``{held, hold_id, amount_cad, available_cad, reason?}``.
        """
        amount = micros_to_cad(cad_to_micros(amount_cad))
        if amount <= 0:
            return {
                "held": False,
                "reason": "invalid_amount",
                "available_cad": self.available_balance_cad(customer_id),
            }

        self._ensure_wallet_table()
        # Ensure wallet row exists before locking.
        self.get_wallet(customer_id)
        now = time.time()
        expires_at = now + max(60, int(expires_in_sec))
        hold_id = str(uuid.uuid4())
        idemp = (idempotency_key or "").strip() or None

        with self._conn() as conn:
            if idemp:
                prior = conn.execute(
                    """
                    SELECT hold_id, status, amount_micros / 1000000.0 AS amount_cad, expires_at
                      FROM wallet_holds
                     WHERE customer_id = %s AND idempotency_key = %s
                     LIMIT 1
                    """,
                    (customer_id, idemp),
                ).fetchone()
                if prior is not None:
                    st = prior["status"] if isinstance(prior, dict) else prior[1]
                    hid = str(prior["hold_id"] if isinstance(prior, dict) else prior[0])
                    prior_expiry = float(
                        prior["expires_at"] if isinstance(prior, dict) else prior[3]
                    )
                    if st == "held" and prior_expiry > now:
                        return {
                            "held": True,
                            "hold_id": hid,
                            "amount_cad": float(
                                prior["amount_cad"] if isinstance(prior, dict) else prior[2]
                            ),
                            "available_cad": self._available_locked(conn, customer_id, now=now),
                            "idempotent_replay": True,
                        }
                    # Terminal prior (released/consumed/expired): free the
                    # idempotency key so a new attempt can reserve again.
                    conn.execute(
                        """
                        UPDATE wallet_holds
                           SET idempotency_key = NULL,
                               status = CASE WHEN status='held' THEN 'expired' ELSE status END,
                               updated_at = %s
                         WHERE hold_id = %s::uuid
                           AND (status <> 'held' OR expires_at <= %s)
                        """,
                        (now, hid, now),
                    )

            wallet = conn.execute(
                """
                SELECT balance_micros / 1000000.0 AS balance_cad, status FROM wallets
                 WHERE customer_id = %s
                 FOR UPDATE
                """,
                (customer_id,),
            ).fetchone()
            if wallet is None:
                return {"held": False, "reason": "wallet_missing", "available_cad": 0.0}
            wstatus = wallet["status"] if isinstance(wallet, dict) else wallet[1]
            if wstatus == "suspended":
                return {
                    "held": False,
                    "reason": "wallet_suspended",
                    "available_cad": 0.0,
                }

            available = self._available_locked(conn, customer_id, now=now)
            if available + 1e-9 < amount:
                return {
                    "held": False,
                    "reason": "insufficient_available",
                    "available_cad": available,
                    "required_cad": amount,
                }

            try:
                conn.execute(
                    """
                    INSERT INTO wallet_holds
                        (hold_id, customer_id, amount_micros, status, job_id,
                         idempotency_key, created_at, expires_at, updated_at)
                    VALUES (%s, %s, %s, 'held', %s, %s, %s, %s, %s)
                    """,
                    (
                        hold_id,
                        customer_id,
                        cad_to_micros(amount),
                        job_id,
                        idemp,
                        now,
                        expires_at,
                        now,
                    ),
                )
            except Exception as exc:
                # Concurrent create with same key: replay the winner.
                if idemp and getattr(exc, "sqlstate", None) == "23505":
                    conn.rollback()
                    winner = conn.execute(
                        """
                        SELECT hold_id, status, amount_micros / 1000000.0 AS amount_cad
                          FROM wallet_holds
                         WHERE customer_id = %s AND idempotency_key = %s
                         LIMIT 1
                        """,
                        (customer_id, idemp),
                    ).fetchone()
                    if winner is not None:
                        st = winner["status"] if isinstance(winner, dict) else winner[1]
                        if st == "held":
                            whid = str(winner["hold_id"] if isinstance(winner, dict) else winner[0])
                            return {
                                "held": True,
                                "hold_id": whid,
                                "amount_cad": float(
                                    winner["amount_cad"] if isinstance(winner, dict) else winner[2]
                                ),
                                "available_cad": self._available_locked(
                                    conn, customer_id, now=time.time()
                                ),
                                "idempotent_replay": True,
                            }
                raise
            remaining = micros_to_cad(cad_to_micros(available) - cad_to_micros(amount))

        log.info(
            "WALLET HOLD %s hold=%s amount=$%.4f reason=%s available_after=$%.4f",
            customer_id,
            hold_id[:8],
            amount,
            reason,
            remaining,
        )
        return {
            "held": True,
            "hold_id": hold_id,
            "amount_cad": amount,
            "available_cad": remaining,
            "expires_at": expires_at,
        }

    def _available_locked(self, conn: Any, customer_id: str, *, now: float) -> float:
        row = conn.execute(
            "SELECT balance_micros / 1000000.0 AS balance_cad FROM wallets WHERE customer_id = %s",
            (customer_id,),
        ).fetchone()
        balance = float((row["balance_cad"] if isinstance(row, dict) else row[0]) if row else 0)
        held = self._active_holds_total(conn, customer_id, now=now)
        return micros_to_cad(max(0, cad_to_micros(balance) - cad_to_micros(held)))

    def link_wallet_hold_to_job(self, hold_id: str, job_id: str) -> bool:
        """Stamp job.wallet_hold_id and hold.job_id (best-effort durable link)."""
        if not hold_id or not job_id:
            return False
        now = time.time()
        try:
            with self._conn() as conn:
                row = conn.execute(
                    """
                    UPDATE wallet_holds
                       SET job_id = %s, updated_at = %s
                     WHERE hold_id = %s::uuid
                       AND status = 'held'
                     RETURNING hold_id
                    """,
                    (job_id, now, hold_id),
                ).fetchone()
                if row is None:
                    return False
                conn.execute(
                    """
                    UPDATE jobs
                       SET wallet_hold_id = %s::uuid
                     WHERE job_id = %s
                    """,
                    (hold_id, job_id),
                )
            return True
        except Exception as exc:
            log.warning(
                "link_wallet_hold_to_job failed hold=%s job=%s: %s",
                hold_id[:8],
                job_id,
                exc,
            )
            return False

    def release_wallet_hold(self, hold_id: str, *, reason: str = "release") -> dict:
        """Release a held amount once (idempotent if already terminal)."""
        if not hold_id:
            return {"released": False, "reason": "missing_hold_id"}
        now = time.time()
        with self._conn() as conn:
            row = conn.execute(
                """
                UPDATE wallet_holds
                   SET status = 'released',
                       released_at = %s,
                       updated_at = %s
                 WHERE hold_id = %s::uuid
                   AND status = 'held'
                 RETURNING hold_id, customer_id, amount_micros / 1000000.0 AS amount_cad, job_id
                """,
                (now, now, hold_id),
            ).fetchone()
            if row is None:
                existing = conn.execute(
                    "SELECT status FROM wallet_holds WHERE hold_id = %s::uuid",
                    (hold_id,),
                ).fetchone()
                if existing is None:
                    return {"released": False, "reason": "not_found"}
                st = existing["status"] if isinstance(existing, dict) else existing[0]
                return {
                    "released": True,
                    "already_terminal": True,
                    "status": st,
                    "hold_id": hold_id,
                }
            # Clear job pointer when present (does not fail release).
            jid = row["job_id"] if isinstance(row, dict) else row[3]
            if jid:
                conn.execute(
                    """
                    UPDATE jobs
                       SET wallet_hold_id = NULL
                     WHERE job_id = %s
                       AND wallet_hold_id = %s::uuid
                    """,
                    (jid, hold_id),
                )
        log.info("WALLET HOLD RELEASE hold=%s reason=%s", hold_id[:8], reason)
        return {"released": True, "hold_id": hold_id, "reason": reason}

    def release_wallet_hold_for_job(self, job_id: str, *, reason: str = "job_terminal") -> dict:
        """Release the hold linked to a job (by jobs.wallet_hold_id or hold.job_id).

        Idempotent: if the hold was already released/consumed/expired, still
        returns ``released=True`` with ``already_terminal``.
        """
        if not job_id:
            return {"released": False, "reason": "missing_job_id"}
        try:
            with self._conn() as conn:
                row = conn.execute(
                    "SELECT wallet_hold_id FROM jobs WHERE job_id = %s",
                    (job_id,),
                ).fetchone()
                hold_id = None
                if row is not None:
                    hold_id = row["wallet_hold_id"] if isinstance(row, dict) else row[0]
                if not hold_id:
                    alt = conn.execute(
                        """
                        SELECT hold_id FROM wallet_holds
                         WHERE job_id = %s
                         ORDER BY
                           CASE status
                             WHEN 'held' THEN 0
                             ELSE 1
                           END,
                           created_at DESC
                         LIMIT 1
                        """,
                        (job_id,),
                    ).fetchone()
                    if alt is not None:
                        hold_id = alt["hold_id"] if isinstance(alt, dict) else alt[0]
            if not hold_id:
                return {"released": False, "reason": "no_hold"}
            released = self.release_wallet_hold(str(hold_id), reason=reason)
            # A job with a spending limit can hold more than once: the launch
            # hold, and one for each approved extension. They all end with it.
            # Those last as long as the budget can run, so leaving one behind
            # would keep money reserved for an instance that no longer exists.
            with self._conn() as conn:
                others = conn.execute(
                    """SELECT hold_id FROM wallet_holds
                        WHERE job_id = %s AND status = 'held' AND hold_id <> %s::uuid""",
                    (job_id, str(hold_id)),
                ).fetchall()
            for other in others or []:
                self.release_wallet_hold(
                    str(other["hold_id"] if isinstance(other, dict) else other[0]),
                    reason=reason,
                )
            return released
        except Exception as exc:
            log.debug("release_wallet_hold_for_job %s: %s", job_id, exc)
            return {"released": False, "reason": "error"}

    def deposit(
        self,
        customer_id: str,
        amount_cad: float,
        description: str = "Credit deposit",
        idempotency_key: str = "",
    ) -> dict:
        """Deposit credits into a customer wallet.

        If idempotency_key is provided, the deposit is deduplicated:
        a second call with the same key returns the original result.
        """
        return self._add_to_wallet(
            customer_id, amount_cad, description, idempotency_key, tx_type="deposit"
        )

    def grant_credit(
        self,
        customer_id: str,
        amount_cad: float,
        description: str,
        idempotency_key: str = "",
    ) -> dict:
        """Credit a wallet with no payment behind it — a platform admin's grant.

        Recorded as ``tx_type='credit'``, never ``'deposit'``: the admin revenue
        reports sum deposits as cash received, and the FINTRAC 24-hour aggregate
        sums them toward the LVCTR threshold. A grant is neither, and
        ``total_deposited_micros`` stays a count of money actually paid in.
        """
        return self._add_to_wallet(
            customer_id, amount_cad, description, idempotency_key, tx_type="credit"
        )

    def _add_to_wallet(
        self,
        customer_id: str,
        amount_cad: float,
        description: str,
        idempotency_key: str,
        *,
        tx_type: str,
    ) -> dict:
        self._ensure_wallet_table()
        paid_in = tx_type == "deposit"

        # Idempotency check
        if idempotency_key and paid_in:
            with self._conn() as conn:
                existing = conn.execute(
                    "SELECT tx_id, balance_after_micros / 1000000.0 AS balance_after_cad FROM wallet_transactions WHERE idempotency_key = %s",
                    (idempotency_key,),
                ).fetchone()
                if existing:
                    log.info(
                        "Idempotent deposit skipped (key=%s, existing tx=%s)",
                        idempotency_key,
                        existing["tx_id"],
                    )
                    return {
                        "tx_id": existing["tx_id"],
                        "balance_cad": existing["balance_after_cad"],
                        "dedup": True,
                    }

        wallet = self.get_wallet(customer_id)
        tx_id = f"TX-{int(time.time())}-{os.urandom(8).hex()}"

        with self._conn() as conn:
            if not paid_in:
                # Serialize grant retries with the balance update. Checking in
                # a separate transaction lets two requests both miss the key.
                wallet_row = conn.execute(
                    "SELECT customer_id FROM wallets WHERE customer_id = %s FOR UPDATE",
                    (customer_id,),
                ).fetchone()
                if not wallet_row:
                    raise ValueError("Wallet no longer exists")
                if idempotency_key:
                    existing = conn.execute(
                        "SELECT tx_id, customer_id, amount_micros, tx_type, description, "
                        "balance_after_micros FROM wallet_transactions WHERE idempotency_key = %s",
                        (idempotency_key,),
                    ).fetchone()
                    if existing:
                        if (
                            existing["customer_id"] != customer_id
                            or existing["amount_micros"] != cad_to_micros(amount_cad)
                            or existing["tx_type"] != tx_type
                            or existing["description"] != description
                        ):
                            raise ValueError(
                                "This request ID was already used for a different credit grant"
                            )
                        return {
                            "tx_id": existing["tx_id"],
                            "balance_cad": micros_to_cad(existing["balance_after_micros"]),
                            "dedup": True,
                        }
            # Atomic: increment balance and get new value in one statement
            row = conn.execute(
                # Integer minor units: the arithmetic itself must be exact
                # (companion §4.4 rule 6). 087 dropped the balance_cad column
                # and the trigger that projected it, so the float for legacy
                # readers is derived in the RETURNING clause instead — it is a
                # presentation value and never the accumulator.
                """UPDATE wallets
                   SET balance_micros = balance_micros + %s,
                       total_deposited_micros = total_deposited_micros + %s,
                       updated_at = %s
                   WHERE customer_id = %s
                   RETURNING balance_micros, balance_micros / 1000000.0 AS balance_cad""",
                (
                    cad_to_micros(amount_cad),
                    cad_to_micros(amount_cad) if paid_in else 0,
                    time.time(),
                    customer_id,
                ),
            ).fetchone()
            # Read the derived float for the legacy response shape; the
            # authoritative value is balance_micros.
            new_balance = (
                micros_to_cad(row["balance_micros"])
                if row and row.get("balance_micros") is not None
                else round(wallet["balance_cad"] + amount_cad, 4)
            )
            conn.execute(
                """INSERT INTO wallet_transactions
                   (tx_id, customer_id, tx_type, amount_micros,
                    balance_after_micros, description, created_at, idempotency_key)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    tx_id,
                    customer_id,
                    tx_type,
                    cad_to_micros(amount_cad),
                    cad_to_micros(new_balance),
                    description,
                    time.time(),
                    idempotency_key or "",
                ),
            )
            self._reactivate_after_credit(
                conn, customer_id, balance_before_micros=int(wallet.get("balance_micros") or 0)
            )

        log.info(
            "%s %s +$%.2f CAD balance=$%.2f", tx_type.upper(), customer_id, amount_cad, new_balance
        )
        return {"tx_id": tx_id, "balance_cad": new_balance}

    def low_balance_threshold_cad(self, customer_id: str) -> float:
        """Warn when available balance falls at or below this CAD amount.

        Uses auto-topup threshold when configured; otherwise $5 CAD default.
        """
        wallet = self.get_wallet(customer_id)
        threshold = micros_to_cad(wallet.get("auto_topup_threshold_micros") or 0)
        if threshold > 0:
            return threshold
        return float(os.environ.get("XCELSIOR_LOW_BALANCE_WARN_CAD", "5.0"))

    def maybe_warn_low_balance(self, customer_id: str, balance_cad: float) -> dict:
        """Commit the warning watermark and durable notice intent together.

        Warns only when the balance the caller observed and the locked balance
        are both at or below the threshold, at most once per six hours. This is
        a warning, never a suspension notice: only a charge path that actually
        suspends the wallet tells the customer it is suspended.
        """
        from control_plane.billing_effects import publish_committed_effects
        from psycopg.rows import dict_row

        threshold = self.low_balance_threshold_cad(customer_id)
        if float(balance_cad) > threshold:
            return {"warned": False, "threshold_cad": threshold}
        with self._conn() as conn:
            conn.row_factory = dict_row
            wallet = conn.execute(
                "SELECT * FROM wallets WHERE customer_id=%s FOR UPDATE", (customer_id,)
            ).fetchone()
            if not wallet:
                return {"warned": False, "threshold_cad": threshold}
            actual = micros_to_cad(wallet["balance_micros"])
            if actual > threshold:
                return {"warned": False, "threshold_cad": threshold}
            notice = self._record_low_balance_notice(
                conn, customer_id, wallet, wallet["balance_micros"]
            )
        if notice is None:
            return {
                "warned": False,
                "threshold_cad": threshold,
                "balance_cad": actual,
                "reason": "rate_limited",
            }
        publish_committed_effects(notice_ids=[notice])
        return {"warned": True, "threshold_cad": threshold, "balance_cad": actual}

    def charge(
        self,
        customer_id: str,
        amount_cad: float,
        job_id: str = "",
        description: str = "Compute charge",
        *,
        conn=None,
        collect_partial: bool = False,
    ) -> dict:
        """Charge a customer wallet from prepaid credits.

        Hard stop: never debit more than available balance (no free-ride grace).
        Low-balance warnings fire before zero so customers can top up.
        ``collect_partial`` applies only to a caller-owned ``conn`` (see
        :meth:`_charge_on_connection`).
        """
        if conn is not None:
            return self._charge_on_connection(
                conn,
                customer_id,
                amount_cad,
                job_id=job_id,
                description=description,
                collect_partial=collect_partial,
            )
        self._ensure_wallet_table()
        wallet = self.get_wallet(customer_id)
        balance = float(wallet["balance_cad"] or 0)
        status = wallet.get("status") or "active"
        amount_cad = micros_to_cad(cad_to_micros(amount_cad))

        if status == "suspended":
            return {
                "charged": False,
                "reason": "wallet_suspended",
                "balance_cad": balance,
                "action": "account_suspended",
            }

        # The low-balance warning follows a successful debit (below). A refused
        # charge sends its own insufficient-balance notice instead.
        if amount_cad <= 0:
            return {"charged": False, "reason": "invalid_amount", "balance_cad": balance}

        if balance + 1e-9 < amount_cad:
            # Hard stop at zero / insufficient funds — never run free compute.
            now = time.time()
            action = "hard_stop"
            if balance <= 0:
                try:
                    with self._conn() as conn:
                        conn.execute(
                            "UPDATE wallets SET status = 'suspended', "
                            "suspension_reason = COALESCE(suspension_reason, 'low_balance'), "
                            "updated_at = %s WHERE customer_id = %s",
                            (now, customer_id),
                        )
                    from db import NotificationStore

                    NotificationStore.create(
                        user_email=customer_id,
                        notif_type="billing_suspended",
                        title="Account suspended — zero balance",
                        body=(
                            "Your wallet balance is $0.00 CAD. Running workloads will be "
                            "stopped. Top up to reactivate."
                        ),
                        data={"balance_cad": balance, "job_id": job_id},
                    )
                except Exception:
                    pass
                action = "account_suspended"
            else:
                try:
                    from db import NotificationStore

                    NotificationStore.create(
                        user_email=customer_id,
                        notif_type="billing_insufficient",
                        title="Insufficient balance — charge blocked",
                        body=(
                            f"Charge of ${amount_cad:.2f} CAD blocked "
                            f"(balance ${balance:.2f} CAD). Top up to continue."
                        ),
                        data={
                            "balance_cad": balance,
                            "required_cad": amount_cad,
                            "job_id": job_id,
                        },
                    )
                except Exception:
                    pass
            log.warning(
                "WALLET %s hard-stop insufficient ($%.4f < $%.4f) job=%s action=%s",
                customer_id,
                balance,
                amount_cad,
                job_id,
                action,
            )
            return {
                "charged": False,
                "reason": "insufficient_balance",
                "balance_cad": balance,
                "required_cad": amount_cad,
                "action": action,
            }

        tx_id = f"TX-{int(time.time())}-{os.urandom(8).hex()}"
        amount_micros = cad_to_micros(amount_cad)
        now = time.time()

        with self._conn() as conn:
            # Atomic floor: refuse concurrent races that would go negative.
            row = conn.execute(
                """UPDATE wallets
                   SET balance_micros = balance_micros - %s,
                       total_spent_micros = total_spent_micros + %s,
                       grace_until = 0,
                       updated_at = %s
                   WHERE customer_id = %s
                     AND balance_micros >= %s
                   RETURNING balance_micros, balance_micros / 1000000.0 AS balance_cad""",
                (amount_micros, amount_micros, now, customer_id, amount_micros),
            ).fetchone()
            if not row:
                # Concurrent winner already debited — re-read actual balance.
                log.warning(
                    "WALLET %s hard-stop race ($%.4f needed) job=%s",
                    customer_id,
                    amount_cad,
                    job_id,
                )
                fresh = self.get_wallet(customer_id)
                actual = float(fresh.get("balance_cad") or 0)
                suspended = (fresh.get("status") or "") == "suspended" or actual <= 0
                if actual <= 0 and (fresh.get("status") or "") != "suspended":
                    try:
                        with self._conn() as conn2:
                            conn2.execute(
                                "UPDATE wallets SET status = 'suspended', "
                                "suspension_reason = COALESCE(suspension_reason, 'low_balance'), "
                                "updated_at = %s "
                                "WHERE customer_id = %s AND balance_micros <= 0",
                                (time.time(), customer_id),
                            )
                    except Exception:
                        pass
                    suspended = True
                return {
                    "charged": False,
                    "reason": "insufficient_balance",
                    "balance_cad": actual,
                    "required_cad": amount_cad,
                    "action": "account_suspended" if suspended else "hard_stop",
                    "hard_stop": suspended or actual <= 0,
                    "low_balance": actual <= self.low_balance_threshold_cad(customer_id),
                }
            new_balance = (
                micros_to_cad(row["balance_micros"])
                if row.get("balance_micros") is not None
                else round(balance - amount_cad, 4)
            )
            conn.execute(
                """INSERT INTO wallet_transactions
                   (tx_id, customer_id, tx_type, amount_micros,
                    balance_after_micros, description, job_id, created_at)
                   VALUES (%s, %s, 'charge', %s, %s, %s, %s, %s)""",
                (
                    tx_id,
                    customer_id,
                    -cad_to_micros(amount_cad),
                    cad_to_micros(new_balance),
                    description,
                    job_id,
                    now,
                ),
            )

        log.info(
            "CHARGE %s -$%.4f CAD job=%s balance=$%.4f",
            customer_id,
            amount_cad,
            job_id,
            new_balance,
        )
        # Non-blocking Stripe Billing Meter dual-write (wallet remains SoT).
        try:
            from stripe_meters import enqueue_usage_from_charge

            enqueue_usage_from_charge(
                customer_id=customer_id,
                amount_cad=amount_cad,
                job_id=job_id or "",
                description=description or "",
                tx_id=tx_id,
            )
        except Exception as exc:
            log.warning("meter dual-write enqueue failed (charge kept): %s", exc)
        if new_balance > 0:
            self.maybe_warn_low_balance(customer_id, new_balance)
        elif new_balance <= 0:
            # Exact zero after charge → hard-stop state for UI/consumers.
            try:
                with self._conn() as conn:
                    conn.execute(
                        "UPDATE wallets SET status = 'suspended', "
                        "suspension_reason = COALESCE(suspension_reason, 'low_balance'), "
                        "updated_at = %s "
                        "WHERE customer_id = %s AND balance_micros <= 0",
                        (time.time(), customer_id),
                    )
            except Exception:
                pass
        return {
            "charged": True,
            "tx_id": tx_id,
            "balance_cad": new_balance,
            "hard_stop": new_balance <= 0,
            "low_balance": new_balance <= self.low_balance_threshold_cad(customer_id),
        }

    def _charge_on_connection(
        self, conn, customer_id, amount_cad, *, job_id, description, collect_partial=False
    ):
        """Debit and journal inside the caller's billing-cycle transaction.

        Notices commit with the debit and cycle; push delivery follows commit.
        A failed cycle insert must roll the wallet debit and notices back too.

        A charge the wallet cannot cover suspends it, whatever balance remains.
        That is the hard stop: the stop paths fence its running work and the
        start/resume gates refuse until a top-up reactivates it. Leaving a
        positive-but-insufficient wallet active let a customer stop and start
        again for another unpaid slice indefinitely.

        With ``collect_partial`` the remaining balance is collected before the
        suspension and reported as ``collected_micros`` with its ``tx_id``. The
        caller must record the paid part and the unpaid shortfall separately,
        so a retry collects only the shortfall. Callers whose cycle record has
        no place for a partial payment leave it off and nothing is debited.
        """
        if not customer_id:
            return {"charged": False, "reason": "missing_customer"}
        self.get_wallet(customer_id)  # Ensure the ordinary zero-funded row exists.
        # Exact to the ledger micro. Callers round their own prices; GPU slices
        # pass an exact remainder that a second 4-decimal rounding would skew.
        amount_micros = cad_to_micros(amount_cad)
        wallet = conn.execute(
            "SELECT balance_micros,status,auto_topup_threshold_micros,low_balance_warned_at "
            "FROM wallets WHERE customer_id=%s FOR UPDATE",
            (customer_id,),
        ).fetchone()
        balance = int(wallet["balance_micros"] or 0)
        was_suspended = wallet["status"] == "suspended"
        if was_suspended or amount_micros <= 0 or balance < amount_micros:
            notification_ids = []
            collected, tx_id = 0, None
            if amount_micros > 0 and not was_suspended:
                now = time.time()
                if collect_partial and balance > 0:
                    collected = balance
                    tx_id = f"TX-{int(now)}-{os.urandom(6).hex()}"
                    conn.execute(
                        "UPDATE wallets SET balance_micros=0,"
                        "total_spent_micros=total_spent_micros+%s,grace_until=0,"
                        "updated_at=%s,status='suspended',"
                        "suspension_reason=COALESCE(suspension_reason, 'low_balance') "
                        "WHERE customer_id=%s",
                        (collected, now, customer_id),
                    )
                    conn.execute(
                        "INSERT INTO wallet_transactions(tx_id,customer_id,tx_type,amount_micros,"
                        "balance_after_micros,description,job_id,created_at) "
                        "VALUES(%s,%s,'charge',%s,0,%s,%s,%s)",
                        (
                            tx_id,
                            customer_id,
                            -collected,
                            f"{description} (partial: balance exhausted)",
                            job_id,
                            now,
                        ),
                    )
                else:
                    conn.execute(
                        "UPDATE wallets SET status='suspended',"
                        "suspension_reason=COALESCE(suspension_reason, 'low_balance'),"
                        "updated_at=%s WHERE customer_id=%s",
                        (now, customer_id),
                    )
            if amount_micros > 0:
                notification_ids = self._record_wallet_alerts(
                    conn,
                    customer_id,
                    wallet,
                    balance - collected,
                    job_id=job_id,
                    suspending=not was_suspended,
                )
            result = {
                "charged": False,
                "balance_cad": micros_to_cad(balance - collected),
                "action": (
                    "account_suspended"
                    if amount_micros > 0 or was_suspended or balance <= 0
                    else "hard_stop"
                ),
                "hard_stop": amount_micros > 0,
                "notification_ids": notification_ids,
                "reason": (
                    "wallet_suspended"
                    if was_suspended
                    else "invalid_amount" if amount_micros <= 0 else "insufficient_balance"
                ),
            }
            if collected:
                result.update(
                    collected_micros=collected,
                    shortfall_micros=amount_micros - collected,
                    amount_cad=micros_to_cad(collected),
                    tx_id=tx_id,
                )
            return result
        now = time.time()
        remaining = balance - amount_micros
        conn.execute(
            "UPDATE wallets SET balance_micros=%s,total_spent_micros=total_spent_micros+%s,"
            "grace_until=0,updated_at=%s,status=CASE WHEN %s=0 THEN 'suspended' ELSE status END "
            "WHERE customer_id=%s",
            (remaining, amount_micros, now, remaining, customer_id),
        )
        tx_id = f"TX-{int(now)}-{os.urandom(6).hex()}"
        conn.execute(
            "INSERT INTO wallet_transactions(tx_id,customer_id,tx_type,amount_micros,"
            "balance_after_micros,description,job_id,created_at) "
            "VALUES(%s,%s,'charge',%s,%s,%s,%s,%s)",
            (tx_id, customer_id, -amount_micros, remaining, description, job_id, now),
        )
        return {
            "charged": True,
            "balance_cad": micros_to_cad(remaining),
            "amount_cad": micros_to_cad(amount_micros),
            "tx_id": tx_id,
            "hard_stop": remaining == 0,
            "notification_ids": self._record_wallet_alerts(
                conn, customer_id, wallet, remaining, job_id=job_id
            ),
        }

    def _publish_committed_charge(self, result):
        """Deliver durable notifications after the billing transaction commits."""
        from control_plane.billing_effects import publish_committed_effects

        publish_committed_effects(
            notice_ids=result.pop("notification_ids", []),
            stop_event_ids=result.pop("stop_event_ids", []),
        )

    def _record_low_balance_notice(self, conn, customer_id, wallet, remaining):
        """Queue one rate-limited low-balance notice under the caller's wallet lock.

        Returns the notice id, or None when the balance is above the threshold
        or a warning was already sent within six hours.
        """
        from control_plane.billing_effects import queue_wallet_notice

        threshold = micros_to_cad(wallet.get("auto_topup_threshold_micros") or 0)
        if threshold <= 0:
            threshold = float(os.environ.get("XCELSIOR_LOW_BALANCE_WARN_CAD", "5.0"))
        balance_cad = micros_to_cad(remaining)
        now = time.time()
        last = float(wallet.get("low_balance_warned_at") or 0)
        if balance_cad > threshold or (last and now - last < 6 * 3600):
            return None
        conn.execute(
            "UPDATE wallets SET low_balance_warned_at=%s WHERE customer_id=%s",
            (now, customer_id),
        )
        return queue_wallet_notice(
            conn,
            customer_id,
            "billing_low_balance",
            "Low balance warning",
            f"Your wallet is ${balance_cad:.2f} CAD (warning at ${threshold:.2f} CAD). "
            "Top up to avoid hard stop.",
            {"balance_cad": balance_cad, "threshold_cad": threshold},
        )

    def _record_wallet_alerts(
        self, conn, customer_id, wallet, remaining, *, job_id, suspending=None
    ):
        """Persist rate-limited notices while the billing transaction owns the wallet lock.

        ``wallet`` is the row as locked before this charge. The suspension
        notice is queued once, on the transition: by default when the balance
        reaches zero, or when the caller says it is suspending the wallet.
        """
        from control_plane.billing_effects import queue_wallet_notice

        balance_cad = micros_to_cad(remaining)
        notices = []
        low = self._record_low_balance_notice(conn, customer_id, wallet, remaining)
        if low is not None:
            notices.append(low)
        if suspending is None:
            suspending = remaining <= 0
        if suspending and wallet["status"] != "suspended":
            notices.append(
                queue_wallet_notice(
                    conn,
                    customer_id,
                    "billing_suspended",
                    "Wallet suspended",
                    (
                        "Your wallet is empty. Top up to resume compute."
                        if remaining <= 0
                        else f"Your balance of ${balance_cad:.2f} CAD cannot cover running "
                        "compute. Top up to resume compute."
                    ),
                    {"balance_cad": balance_cad, "job_id": job_id},
                )
            )
        return notices

    def _credit_wallet(
        self,
        customer_id: str,
        amount_cad: float,
        description: str = "Refund credit",
        idempotency_key: str = "",
    ) -> dict:
        """Internal: credit a wallet (for refunds).

        With an ``idempotency_key``, a repeat credits nothing and returns the
        original transaction with ``dedup=True``. The check runs under the
        wallet row lock, so two concurrent calls cannot both miss the key.
        """
        credit = self.refund_micros(
            customer_id,
            cad_to_micros(amount_cad),
            description=description,
            idempotency_key=idempotency_key,
        )
        return {
            "tx_id": credit["tx_id"],
            "balance_cad": micros_to_cad(credit["balance_micros"]),
            "dedup": credit["dedup"],
        }

    def refund_micros(
        self,
        customer_id: str,
        amount_micros: int,
        *,
        description: str,
        idempotency_key: str = "",
        job_id: str = "",
        conn=None,
    ) -> dict:
        """Credit a refund to a wallet, on the caller's connection when given one.

        With an ``idempotency_key``, a repeat credits nothing and returns the
        original transaction with ``dedup=True``. The check runs under the
        wallet row lock, so two concurrent calls cannot both miss the key.
        """
        if type(amount_micros) is not int or amount_micros < 0:
            raise ValueError("a refund is a non-negative whole number of micros")
        self._ensure_wallet_table()
        tx_id = f"TX-{int(time.time())}-{os.urandom(8).hex()}"

        with nullcontext(conn) if conn is not None else self._conn() as conn:
            if idempotency_key:
                conn.execute(
                    "SELECT customer_id FROM wallets WHERE customer_id = %s FOR UPDATE",
                    (customer_id,),
                ).fetchone()
                existing = conn.execute(
                    "SELECT tx_id, balance_after_micros FROM wallet_transactions "
                    "WHERE idempotency_key = %s",
                    (idempotency_key,),
                ).fetchone()
                if existing:
                    return {
                        "tx_id": existing["tx_id"],
                        "balance_micros": int(existing["balance_after_micros"]),
                        "dedup": True,
                    }
            row = conn.execute(
                """UPDATE wallets
                   SET balance_micros = balance_micros + %s,
                       total_refunded_micros = total_refunded_micros + %s,
                       updated_at = %s
                   WHERE customer_id = %s
                   RETURNING balance_micros""",
                (amount_micros, amount_micros, time.time(), customer_id),
            ).fetchone()
            new_balance = (
                int(row["balance_micros"])
                if row and row.get("balance_micros") is not None
                else amount_micros
            )
            conn.execute(
                """INSERT INTO wallet_transactions
                   (tx_id, customer_id, tx_type, amount_micros,
                    balance_after_micros, description, created_at, idempotency_key, job_id)
                   VALUES (%s, %s, 'refund', %s, %s, %s, %s, %s, %s)""",
                (
                    tx_id,
                    customer_id,
                    amount_micros,
                    new_balance,
                    description,
                    time.time(),
                    idempotency_key or "",
                    job_id,
                ),
            )
        return {"tx_id": tx_id, "balance_micros": new_balance, "dedup": False}

    def get_wallet_history(
        self,
        customer_id: str,
        limit: int = 50,
        *,
        before: tuple[float, str] | None = None,
    ) -> list:
        """Transaction history for a wallet, newest first.

        `before` is a keyset cursor, `(created_at, tx_id)` of the last row of
        the previous page. Keyset rather than offset because this is a ledger
        that grows at the head while someone pages: with offsets, every charge
        that lands shifts the rows under the reader, so page two repeats rows
        from page one. `tx_id` breaks ties between rows written in the same
        instant, and is in the ORDER BY so the cursor and the order agree.
        """
        self._ensure_wallet_table()
        with self._conn() as conn:
            if before is None:
                rows = conn.execute(
                    """SELECT * FROM wallet_transactions
                       WHERE customer_id = %s
                       ORDER BY created_at DESC, tx_id DESC LIMIT %s""",
                    (customer_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT * FROM wallet_transactions
                       WHERE customer_id = %s AND (created_at, tx_id) < (%s, %s)
                       ORDER BY created_at DESC, tx_id DESC LIMIT %s""",
                    (customer_id, before[0], before[1], limit),
                ).fetchall()
            return [dict(r) for r in rows]

    def count_wallet_history(self, customer_id: str) -> int:
        """How many transactions the wallet has, for "21-40 of 134"."""
        self._ensure_wallet_table()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM wallet_transactions WHERE customer_id = %s",
                (customer_id,),
            ).fetchone()
        if row is None:
            return 0
        return int(row["n"] if isinstance(row, dict) else row[0])

    def reset_wallet_testing_state(self, customer_id: str) -> dict:
        """Reset a wallet to a clean promo-testing state.

        This intentionally clears wallet transactions so any one-time promo
        idempotency markers, such as the signup credit, can be exercised again.
        """
        self._ensure_wallet_table()
        self.get_wallet(customer_id)

        with self._conn() as conn:
            cleared = (
                conn.execute(
                    "DELETE FROM wallet_transactions WHERE customer_id = %s",
                    (customer_id,),
                ).rowcount
                or 0
            )
            conn.execute(
                """UPDATE wallets
                   -- Write the integer columns. The _cad pair is a projection
                   -- maintained by wallets_project_money; every other money
                   -- path already writes micros, and writing the float here
                   -- was the last place application code touched one.
                   SET balance_micros = 0,
                       total_deposited_micros = 0,
                       total_spent_micros = 0,
                       total_refunded_micros = 0,
                       grace_until = 0,
                       status = 'active',
                       updated_at = %s
                   WHERE customer_id = %s""",
                (time.time(), customer_id),
            )

        wallet = self.get_wallet(customer_id)
        log.info(
            "WALLET RESET %s cleared_transactions=%s",
            customer_id,
            cleared,
        )
        return {
            "wallet": wallet,
            "cleared_transactions": cleared,
            "promo_available": True,
        }

    # ── Instance Lifecycle: Stop / Start / Restart / Terminate ───────

    _VALID_STOP_REASONS = frozenset(
        {
            "user_stopped",
            "low_balance",
            "billing_suspended",
            "paused_low_balance",
            "spend_cap_reached",
        }
    )

    def stop_instance(
        self, job_id: str, reason: str = "user_stopped", *, expected_authority: dict | None = None
    ) -> dict:
        """Request a fenced stop; only worker settlement projects stopped."""
        if reason not in self._VALID_STOP_REASONS:
            return {
                "stopped": False,
                "reason": f"invalid_reason: must be one of {sorted(self._VALID_STOP_REASONS)}",
            }

        from db import _get_pg_pool
        from psycopg.rows import dict_row

        now = time.time()
        if reason in ("paused_low_balance", "low_balance"):
            stop_reason_tag = "low_balance"
        elif reason == "billing_suspended":
            stop_reason_tag = "billing_suspended"
        elif reason == "spend_cap_reached":
            stop_reason_tag = "spend_cap"
        else:
            stop_reason_tag = "user"
        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            job = conn.execute(
                """SELECT job_id, status, host_id, active_attempt_id,
                          COALESCE(spec->>'owner_id', spec->>'owner') AS owner,
                          spec, spec_hash, history_disposition,
                          payload->>'name' AS name,
                          payload->>'container_name' AS container_name, generation
                   FROM jobs WHERE job_id = %s AND status = 'running' FOR UPDATE""",
                (job_id,),
            ).fetchone()
            if not job:
                return {"stopped": False, "reason": "not_running"}

            from control_plane.lifecycle import native_admission_problem

            admission_problem = native_admission_problem(job)
            if admission_problem:
                return {"stopped": False, "reason": admission_problem, "job_id": job_id}

            owner = job.get("owner") or ""
            host_id = job.get("host_id") or ""
            active_attempt_id = job.get("active_attempt_id")
            container_name = job.get("container_name") or f"xcl-{job_id}"
            # Release lock before fenced controller.
            conn.commit()

        # ── Attempt-owned: single fenced domain path (no dual raw SQL) ──
        if active_attempt_id:
            from control_plane.lifecycle import request_fenced_stop

            fenced = request_fenced_stop(
                job_id=job_id,
                created_by="billing_stop",
                container_name=container_name,
                reason_tag=stop_reason_tag,
                wallet_evidence=(
                    (
                        expected_authority
                        or {
                            "attempt_id": str(active_attempt_id),
                            "generation": job["generation"],
                            "owner": owner,
                        }
                    )
                    if reason == "billing_suspended"
                    else None
                ),
            )
            if not fenced.ok:
                return {
                    "stopped": False,
                    "reason": fenced.reason or "enqueue_failed",
                    "job_id": job_id,
                    "status": fenced.status or None,
                }
            if fenced.command_created:
                cycle_id = f"BC-stop-{int(now)}-{os.urandom(8).hex()}"
                with pool.connection() as conn:
                    conn.execute(
                        """INSERT INTO billing_cycles
                           (cycle_id, job_id, customer_id, host_id, resource_type,
                            period_start, period_end, duration_seconds, rate_per_hour,
                            gpu_model, tier, amount_micros, status, created_at)
                           VALUES (%s, %s, %s, %s, 'gpu', %s, %s, 0, 0, '', '',
                                   0, 'stopped', %s)""",
                        (cycle_id, job_id, owner, host_id, now, now, now),
                    )
                    conn.commit()
            try:
                from db import NotificationStore

                at_cap = reason == "spend_cap_reached"
                NotificationStore.create(
                    user_email=owner,
                    notif_type="instance_stopped",
                    title=(
                        f"Instance reached its spending limit: {job.get('name', job_id)}"
                        if at_cap
                        else f"Instance stopped: {job.get('name', job_id)}"
                    ),
                    body=(
                        "Your instance stopped at the spending limit you approved, and "
                        "nothing more is charged for its GPU time. Add to its budget to "
                        "start it again. Volumes you attached are billed separately until "
                        "you delete them."
                        if at_cap
                        else "Your instance has been stopped. Storage continues to be billed. "
                        "Start it again anytime."
                    ),
                    data={"job_id": job_id, **({"reason": "spend_cap_reached"} if at_cap else {})},
                )
            except Exception:
                pass
            log.info(
                "STOP fenced job=%s reason=%s owner=%s attempt=%s",
                job_id,
                reason,
                owner,
                (fenced.attempt_id or "")[:8],
            )
            # Keep response shape stable for API/clients; extras are optional.
            out = {"stopped": True, "job_id": job_id, "status": "stopping"}
            if fenced.attempt_id:
                out["attempt_id"] = fenced.attempt_id
            if fenced.command_id:
                out["command_id"] = fenced.command_id
            return out

        return {"stopped": False, "reason": "native_attempt_required", "job_id": job_id}

    def _spend_cap_blocks_start(self, conn, job: dict) -> dict | None:
        """A stopped instance at its spending limit cannot be started again.

        Starting it would bill until the control loop noticed, which is past
        the limit. The person adds to its budget first (an ``extend_spend_cap``
        plan); a wallet top-up does not count.
        """
        from control_plane.launch import spend_cap

        launch_cap = spend_cap.launch_cap_of(job.get("spec"))
        if not launch_cap:
            return None
        job_id = str(job["job_id"])
        cap = launch_cap + spend_cap.extensions_by_job(conn, [job_id]).get(job_id, 0)
        spent = self.charged_gpu_micros(conn, job_id)
        rate = conn.execute(
            """SELECT rate_per_hour FROM billing_cycles
                WHERE job_id=%s AND resource_type='gpu' AND status='charged'
                ORDER BY period_end DESC LIMIT 1""",
            (job_id,),
        ).fetchone()
        rate_cad = (
            float((rate["rate_per_hour"] if isinstance(rate, dict) else rate[0]) or 0)
            if rate
            else 0.0
        )
        if spend_cap.should_stop(
            spent_micros=spent, cap_micros=cap, hourly_burn_micros=cad_to_micros(rate_cad)
        ):
            return {"cap_micros": cap, "spent_micros": spent}
        return None

    def start_instance(self, job_id: str) -> dict:
        """Queue an admitted stopped workload for a fresh placement attempt."""
        from db import _get_pg_pool
        from psycopg.rows import dict_row

        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            job = conn.execute(
                """SELECT job_id, status, host_id, active_attempt_id,
                          COALESCE(spec->>'owner_id', spec->>'owner') AS owner,
                          spec, spec_hash, history_disposition,
                          payload->>'name' AS name,
                          payload->>'container_name' AS container_name,
                          EXISTS (
                              SELECT 1 FROM job_attempts a
                               WHERE a.job_id = jobs.job_id
                          ) AS has_fenced_history
                   FROM jobs
                   WHERE job_id = %s
                     AND status IN ('stopped', 'queued')
                   FOR UPDATE""",
                (job_id,),
            ).fetchone()
            if not job:
                return {"started": False, "reason": "not_stopped"}

            from control_plane.lifecycle import native_admission_problem

            admission_problem = native_admission_problem(job)
            if admission_problem:
                return {"started": False, "reason": admission_problem, "job_id": job_id}

            at_cap = self._spend_cap_blocks_start(conn, job)
            if at_cap:
                return {"started": False, "reason": "spend_cap_reached", "job_id": job_id, **at_cap}

            owner = job.get("owner") or ""
            fund = self.wallet_has_available_funds(
                owner,
                required_cad=self.resume_slice_cad(conn, job),
                own_job_id=str(job["job_id"]),
            )
            if not fund.get("ok"):
                return {
                    "started": False,
                    "reason": (
                        "wallet_suspended"
                        if fund.get("reason") == "wallet_suspended"
                        else "insufficient_balance"
                    ),
                    "available_cad": fund.get("available_cad"),
                    "held_cad": fund.get("held_cad"),
                    "required_cad": fund.get("required_cad"),
                }

            # Fenced history: fresh-attempt resume (requeue), not container revive.
            if job.get("has_fenced_history"):
                conn.commit()
                from control_plane.lifecycle import request_fresh_attempt_resume

                resumed = request_fresh_attempt_resume(
                    job_id=job_id,
                    created_by="billing_start",
                    intent="resume",
                )
                if not resumed.ok:
                    return {
                        "started": False,
                        "reason": resumed.reason or "fenced_resume_failed",
                        "job_id": job_id,
                        "status": resumed.status or None,
                    }
                log.info("START fenced resume → queued job=%s", job_id)
                return {
                    "started": True,
                    "job_id": job_id,
                    "status": "queued",
                    "fresh_attempt": True,
                }

        return {"started": False, "reason": "native_attempt_required", "job_id": job_id}

    def restart_instance(self, job_id: str) -> dict:
        """Settle the current attempt, then queue a fresh fenced attempt."""
        from db import _get_pg_pool
        from psycopg.rows import dict_row

        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            job = conn.execute(
                """SELECT job_id, status, host_id, active_attempt_id,
                          COALESCE(spec->>'owner_id', spec->>'owner') AS owner,
                          spec, spec_hash, history_disposition,
                          payload->>'name' AS name,
                          payload->>'container_name' AS container_name,
                          EXISTS (
                              SELECT 1 FROM job_attempts a
                               WHERE a.job_id = jobs.job_id
                          ) AS has_fenced_history
                   FROM jobs
                   WHERE job_id = %s
                     AND status IN ('running', 'stopped', 'stopping', 'queued')
                   FOR UPDATE""",
                (job_id,),
            ).fetchone()
            if not job:
                return {"restarted": False, "reason": "not_restartable"}

            from control_plane.lifecycle import native_admission_problem

            admission_problem = native_admission_problem(job)
            if admission_problem:
                return {"restarted": False, "reason": admission_problem, "job_id": job_id}

            at_cap = self._spend_cap_blocks_start(conn, job)
            if at_cap:
                return {
                    "restarted": False,
                    "reason": "spend_cap_reached",
                    "job_id": job_id,
                    **at_cap,
                }

            owner = job.get("owner") or ""
            fund = self.wallet_has_available_funds(
                owner,
                required_cad=self.resume_slice_cad(conn, job),
                own_job_id=str(job["job_id"]),
            )
            if not fund.get("ok"):
                return {
                    "restarted": False,
                    "reason": (
                        "wallet_suspended"
                        if fund.get("reason") == "wallet_suspended"
                        else "insufficient_balance"
                    ),
                    "available_cad": fund.get("available_cad"),
                    "held_cad": fund.get("held_cad"),
                    "required_cad": fund.get("required_cad"),
                }

            has_fenced = bool(job.get("has_fenced_history") or job.get("active_attempt_id"))
            if has_fenced:
                conn.commit()
                status = job.get("status")
                # Live attempt: fenced tear-down; ACK projects to queued.
                if job.get("active_attempt_id") and status in ("running", "stopping"):
                    from control_plane.lifecycle import request_fenced_stop_remove

                    fenced = request_fenced_stop_remove(
                        job_id=job_id,
                        intent="restart",
                        created_by="billing_restart",
                        container_name=job.get("container_name") or f"xcl-{job_id}",
                        reason_tag="user_restart",
                    )
                    if not fenced.ok:
                        return {
                            "restarted": False,
                            "reason": fenced.reason or "fenced_restart_failed",
                            "job_id": job_id,
                            "status": fenced.status or None,
                        }
                    log.info(
                        "RESTART fenced stop_attempt job=%s attempt=%s",
                        job_id,
                        (fenced.attempt_id or "")[:8],
                    )
                    return {
                        "restarted": True,
                        "job_id": job_id,
                        "status": "stopping",
                        "attempt_id": fenced.attempt_id,
                        "command_id": fenced.command_id,
                        "fresh_attempt": True,
                    }

                # Already stopped / queued / authority released: re-admit.
                from control_plane.lifecycle import request_fresh_attempt_resume

                resumed = request_fresh_attempt_resume(
                    job_id=job_id,
                    created_by="billing_restart",
                    intent="restart",
                )
                if not resumed.ok:
                    return {
                        "restarted": False,
                        "reason": resumed.reason or "fenced_restart_failed",
                        "job_id": job_id,
                        "status": resumed.status or None,
                    }
                log.info("RESTART fenced resume → queued job=%s", job_id)
                return {
                    "restarted": True,
                    "job_id": job_id,
                    "status": "queued",
                    "fresh_attempt": True,
                }

        return {"restarted": False, "reason": "native_attempt_required", "job_id": job_id}

    def terminate_instance(self, job_id: str) -> dict:
        """Request fenced removal, or terminate an admitted unplaced job."""
        from db import _get_pg_pool
        from psycopg.rows import dict_row

        now = time.time()
        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            job = conn.execute(
                """SELECT job_id, status, host_id, active_attempt_id,
                          COALESCE(spec->>'owner_id', spec->>'owner') AS owner,
                          spec, spec_hash, history_disposition,
                          payload->>'name' AS name,
                          payload->>'container_name' AS container_name
                   FROM jobs
                   WHERE job_id = %s
                     AND status NOT IN ('terminated', 'completed', 'failed', 'preempted', 'cancelled')
                   FOR UPDATE""",
                (job_id,),
            ).fetchone()
            if not job:
                return {"terminated": False, "reason": "already_terminal_or_not_found"}

            # Snapshot under lock, then release before fenced enqueue.
            active_attempt_id = job.get("active_attempt_id")
            from control_plane.lifecycle import native_admission_problem

            admission_problem = native_admission_problem(job)
            if admission_problem:
                return {"terminated": False, "reason": admission_problem, "job_id": job_id}

            owner = job.get("owner") or ""
            host_id = job.get("host_id") or ""
            container_name = job.get("container_name") or f"xcl-{job_id}"
            conn.commit()

        # Attempt-owned: fenced stop/remove via lifecycle controller.
        # Do NOT mark terminal or detach volumes here — that races the
        # worker. Intermediate ``stopping`` + durable stop_attempt
        # (preserve=False, intent=terminate); ACK projects terminated.
        if active_attempt_id:
            from control_plane.lifecycle import request_fenced_stop_remove

            fenced = request_fenced_stop_remove(
                job_id=job_id,
                intent="terminate",
                created_by="billing_terminate",
                container_name=container_name,
                reason_tag="user_terminated",
            )
            if not fenced.ok:
                return {
                    "terminated": False,
                    "reason": fenced.reason or "fenced_terminate_failed",
                    "job_id": job_id,
                    "status": fenced.status or None,
                }
            # Billing anchor once per attempt: only when this call first
            # owns the durable command (idempotent re-entry reuses the
            # command without a second BC-term row). Deterministic cycle_id
            # is a second line of defense against concurrent double-insert.
            if fenced.command_created and fenced.attempt_id:
                cycle_id = f"BC-term-{fenced.attempt_id}"
                with pool.connection() as bconn:
                    bconn.execute(
                        """INSERT INTO billing_cycles
                           (cycle_id, job_id, customer_id, host_id, resource_type,
                            period_start, period_end, duration_seconds, rate_per_hour,
                            gpu_model, tier, amount_micros, status, created_at)
                           VALUES (%s, %s, %s, %s, 'gpu', %s, %s, 0, 0, '', '',
                                   0, 'terminated', %s)
                           ON CONFLICT (cycle_id) DO NOTHING""",
                        (cycle_id, job_id, owner, host_id, now, now, now),
                    )
                    bconn.commit()
            log.info(
                "TERMINATE fenced stop_attempt queued job=%s attempt=%s created=%s",
                job_id,
                (fenced.attempt_id or "")[:8],
                fenced.command_created,
            )
            return {
                "terminated": True,
                "job_id": job_id,
                "status": "stopping",
                "attempt_id": fenced.attempt_id,
                "command_id": fenced.command_id,
            }

        from control_plane.lifecycle import request_unplaced_termination

        terminated = request_unplaced_termination(job_id=job_id, created_by="billing_terminate")
        return {
            "terminated": terminated.ok,
            "job_id": job_id,
            "status": terminated.status,
            **({"reason": terminated.reason} if terminated.reason else {}),
        }

    # ── Wallet Lifecycle ──────────────────────────────────────────────

    def _reactivate_after_credit(
        self, conn, customer_id: str, *, balance_before_micros: int
    ) -> bool:
        """Bring a low-balance suspension back once the balance is above zero.

        A fraud or admin hold stays suspended. A row suspended before the
        reason was recorded counts as low balance only when it was at or
        below zero before this credit.
        """
        row = conn.execute(
            """UPDATE wallets
                  SET status = 'active', suspension_reason = NULL,
                      grace_until = 0, updated_at = %s
                WHERE customer_id = %s
                  AND status = 'suspended'
                  AND balance_micros > 0
                  AND (
                        suspension_reason = 'low_balance'
                        OR (suspension_reason IS NULL AND %s <= 0)
                  )
                RETURNING customer_id""",
            (time.time(), customer_id, int(balance_before_micros)),
        ).fetchone()
        if row:
            log.info("WALLET %s reactivated", customer_id)
        return row is not None

    def reactivate_wallet(self, customer_id: str) -> dict:
        """Reactivate a wallet suspended for low balance, after a deposit."""
        with self._conn() as conn:
            wallet = conn.execute(
                "SELECT balance_micros, status FROM wallets WHERE customer_id = %s FOR UPDATE",
                (customer_id,),
            ).fetchone()
            if not wallet:
                return {"customer_id": customer_id, "status": "active"}
            if wallet["status"] != "suspended":
                return {"customer_id": customer_id, "status": wallet["status"]}
            reactivated = self._reactivate_after_credit(
                conn,
                customer_id,
                balance_before_micros=int(wallet["balance_micros"] or 0),
            )
        return {
            "customer_id": customer_id,
            "status": "active" if reactivated else "suspended",
        }

    def configure_auto_topup(
        self,
        customer_id: str,
        enabled: bool,
        amount_cad: float = 50.0,
        threshold_cad: float = 10.0,
        stripe_payment_method_id: str = "",
    ) -> dict:
        """Configure auto-top-up for a customer wallet."""
        wallet = self.get_wallet(customer_id)
        supplied = str(stripe_payment_method_id or "").strip()
        if supplied:
            if not is_plausible_payment_method_id(supplied):
                raise ValueError("That payment method id is not a saved card")
            payment_method = supplied
        else:
            # A missing or empty id is "keep the card", not "erase it".
            payment_method = str(wallet.get("stripe_payment_method_id") or "")
        with self._conn() as conn:
            conn.execute(
                """UPDATE wallets
                   SET auto_topup_enabled = %s,
                       auto_topup_amount_micros = %s,
                       auto_topup_threshold_micros = %s,
                       stripe_payment_method_id = %s,
                       updated_at = %s
                   WHERE customer_id = %s""",
                (
                    enabled,
                    # Convert once, at the edge. Storing money as float lets
                    # rounding drift accumulate every time it is read back.
                    cad_to_micros(amount_cad),
                    cad_to_micros(threshold_cad),
                    payment_method,
                    time.time(),
                    customer_id,
                ),
            )
        log.info(
            "Auto-topup configured for %s: enabled=%s amount=$%.2f threshold=$%.2f",
            customer_id,
            enabled,
            amount_cad,
            threshold_cad,
        )
        return {
            "customer_id": customer_id,
            "auto_topup_enabled": enabled,
            # The API contract stays in CAD; only the stored representation
            # became integer micros.
            "auto_topup_amount_cad": amount_cad,
            "auto_topup_threshold_cad": threshold_cad,
        }

    def ensure_stripe_customer(self, customer_id: str, email: str = "", stripe_mod=None) -> str:
        """Return the Stripe customer id for a wallet, creating it on first use.

        Persisted on ``wallets.stripe_customer_id`` so off-session auto-top-up
        charges target a real Stripe Customer. Raises RuntimeError if Stripe is
        not configured. ``stripe_mod`` is the client to use when the caller
        chose one (``stripe_connect.stripe_for_customer``).
        """
        from stripe_connect import STRIPE_ENABLED, stripe as _default_stripe

        _stripe_mod = stripe_mod if stripe_mod is not None else _default_stripe
        if not STRIPE_ENABLED or not _stripe_mod:
            raise RuntimeError("Stripe is not configured")

        from db import UserStore
        from host_metadata import profile_address_values, profile_missing_fields

        profile = UserStore.get_user_by_customer_id(customer_id)
        if profile is None and "@" in customer_id:
            profile = UserStore.get_user(customer_id)
        if not profile or profile_missing_fields(profile):
            raise ValueError("Complete your account profile before setting up billing.")
        address, errors = profile_address_values(profile)
        if errors:
            raise ValueError("Complete your account address before setting up billing.")
        customer_fields = {
            "email": profile["email"],
            "name": (
                profile.get("business_name")
                if profile["account_type"] == "business"
                else profile["name"]
            ),
            "address": {
                "country": address["country"],
                "state": address["province"],
                "line1": address["address_line1"],
                "line2": address["address_line2"],
                "city": address["city"],
                "postal_code": address["postal_code"],
            },
        }
        wallet = self.get_wallet(customer_id)
        existing = (wallet.get("stripe_customer_id") or "").strip()
        if existing:
            _stripe_mod.Customer.modify(existing, **customer_fields)
            return existing

        create_kwargs: dict = {
            **customer_fields,
            "metadata": {"xcelsior_customer_id": customer_id},
            "preferred_locales": ["en-CA", "en"],
        }
        # Invoice PDF/email/hosted page defaults from brand config (footer keeps
        # support phone + address; custom fields surface contact on the header).
        from pathlib import Path

        _repo_root = Path(__file__).resolve().parent.parent
        dash_path = (
            _repo_root / "api" / "config" / "stripe_dashboard.json"
            if (_repo_root / "api" / "config" / "stripe_dashboard.json").exists()
            else _repo_root / "config" / "stripe_dashboard.json"
        )
        if dash_path.exists():
            try:
                dash = json.loads(dash_path.read_text())
                inv_settings: dict = {}
                if dash.get("invoice_footer"):
                    inv_settings["footer"] = dash["invoice_footer"]
                if dash.get("invoice_custom_fields"):
                    inv_settings["custom_fields"] = dash["invoice_custom_fields"]
                inv_settings["rendering_options"] = {
                    "amount_tax_display": "include_inclusive_tax",
                }
                if inv_settings:
                    create_kwargs["invoice_settings"] = inv_settings
            except Exception as exc:
                log.debug("Could not load invoice branding defaults: %s", exc)

        cust = _stripe_mod.Customer.create(**create_kwargs)

        with self._conn() as conn:
            conn.execute(
                "UPDATE wallets SET stripe_customer_id = %s, updated_at = %s "
                "WHERE customer_id = %s",
                (cust.id, time.time(), customer_id),
            )
        log.info("Created Stripe customer %s for %s", cust.id, customer_id)
        return cust.id

    def create_billing_portal_session(self, customer_id: str, email: str = "") -> dict:
        """Open Stripe Customer Portal (invoices, payment methods, profile)."""
        import json
        from pathlib import Path

        from stripe_connect import STRIPE_ENABLED, stripe as _stripe_mod

        if not STRIPE_ENABLED or not _stripe_mod:
            raise RuntimeError("Stripe is not configured")

        stripe_customer_id = self.ensure_stripe_customer(customer_id, email)
        base_url = os.environ.get("XCELSIOR_BASE_URL", "https://xcelsior.ca").rstrip("/")
        kwargs: dict = {
            "customer": stripe_customer_id,
            "return_url": f"{base_url}/dashboard/billing",
        }
        _repo_root = Path(__file__).resolve().parent.parent
        dash_path = (
            _repo_root / "api" / "config" / "stripe_dashboard.json"
            if (_repo_root / "api" / "config" / "stripe_dashboard.json").exists()
            else _repo_root / "config" / "stripe_dashboard.json"
        )
        if dash_path.exists():
            try:
                portal_cfg = json.loads(dash_path.read_text()).get(
                    "billing_portal_configuration_id"
                )
                if portal_cfg:
                    kwargs["configuration"] = portal_cfg
            except Exception as exc:
                log.debug("Could not load portal configuration: %s", exc)

        session = _stripe_mod.billing_portal.Session.create(**kwargs)
        return {
            "url": session.url,
            "session_id": session.id,
            "stripe_customer_id": stripe_customer_id,
        }

    def create_setup_intent(self, customer_id: str, email: str = "") -> dict:
        """Create a Stripe SetupIntent so the client can save a card off-session."""
        from stripe_connect import STRIPE_ENABLED, stripe as _stripe_mod

        if not STRIPE_ENABLED or not _stripe_mod:
            raise RuntimeError("Stripe is not configured")

        stripe_customer_id = self.ensure_stripe_customer(customer_id, email)
        si = _stripe_mod.SetupIntent.create(
            customer=stripe_customer_id,
            usage="off_session",
            payment_method_types=["card"],
            metadata={"xcelsior_customer_id": customer_id},
        )
        return {
            "client_secret": si.client_secret,
            "setup_intent_id": si.id,
            "stripe_customer_id": stripe_customer_id,
        }

    def list_payment_methods(self, customer_id: str) -> list[dict]:
        """List the saved card payment methods for a customer wallet."""
        from stripe_connect import STRIPE_ENABLED, stripe as _stripe_mod

        if not STRIPE_ENABLED or not _stripe_mod:
            return []

        wallet = self.get_wallet(customer_id)
        stripe_customer_id = (wallet.get("stripe_customer_id") or "").strip()
        if not stripe_customer_id:
            return []

        default_pm = (wallet.get("stripe_payment_method_id") or "").strip()
        methods = _stripe_mod.PaymentMethod.list(customer=stripe_customer_id, type="card")
        out: list[dict] = []
        # **Subscript, not `.get()`.** The previous comment here read "Stripe
        # objects are dict-like at runtime but typed without .get()", and that
        # is false for the installed SDK (15.3.1): `StripeObject.__getattr__`
        # raises `AttributeError: get`.
        #
        # The shape of that bug is why it survived. With **zero** saved cards
        # the loop body never runs and this returns `[]` harmlessly; it only
        # raises for a customer who actually has a card. So every caller saw
        # "no saved cards" — including the manual top-up and the auto-top-up
        # sweep, both of which resolve a payment method through here. P1's
        # headline behaviour, a top-up on a saved card, could not work at all.
        #
        # Subscript access is what the SDK supports on both `StripeObject` and
        # the plain dicts a test double is likely to supply.
        for pm in cast("list[Any]", methods.data):
            card = pm["card"] if "card" in pm else {}
            out.append(
                {
                    "id": pm["id"],
                    "brand": card["brand"] if "brand" in card else "",
                    "last4": card["last4"] if "last4" in card else "",
                    "exp_month": card["exp_month"] if "exp_month" in card else None,
                    "exp_year": card["exp_year"] if "exp_year" in card else None,
                    "is_default": pm["id"] == default_pm,
                }
            )
        return out

    def list_wallet_payment_methods(self, customer_id: str) -> list[dict]:
        """Display saved Link wallets separately from directly chargeable cards."""
        from stripe_connect import STRIPE_ENABLED, stripe as stripe_mod

        if not STRIPE_ENABLED or not stripe_mod:
            return []
        customer = (self.get_wallet(customer_id).get("stripe_customer_id") or "").strip()
        if not customer:
            return []
        methods = stripe_mod.PaymentMethod.list(customer=customer, type="link", limit=100)
        return [
            {"id": pm["id"], "type": "link", "email": pm["link"]["email"]} for pm in methods.data
        ]

    def welcome_bonus_eligible(self, customer_id: str) -> bool:
        """Require a saved card and a settled, unrefunded $5 CAD card top-up.

        Wallet balances and total_deposited include historical promotions and
        manual deposits. Only our registered Stripe intents, checked against
        Stripe's current charge state, are proof of payment. Errors propagate
        so callers cannot turn a Stripe outage into free compute.
        """
        from stripe_connect import STRIPE_ENABLED, stripe as stripe_mod

        if not STRIPE_ENABLED or not stripe_mod:
            return False
        wallet = self.get_wallet(customer_id)
        stripe_customer_id = wallet.get("stripe_customer_id") or ""
        if not stripe_customer_id or not self.list_payment_methods(customer_id):
            return False
        with self._conn() as conn:
            intents = conn.execute(
                """SELECT stripe_intent_id FROM payment_intents
                   WHERE customer_id = %s AND status = 'succeeded'
                     AND currency = 'cad' AND amount_cents >= 500
                     AND stripe_intent_id IS NOT NULL AND stripe_intent_id <> ''
                   ORDER BY created_at DESC""",
                (customer_id,),
            ).fetchall()
        for row in intents:
            intent = stripe_mod.PaymentIntent.retrieve(
                row["stripe_intent_id"], expand=["latest_charge"]
            )
            # StripeObject supports subscripting, not dict.get in our SDK.
            if (
                intent["customer"] != stripe_customer_id
                or intent["status"] != "succeeded"
                or intent["currency"] != "cad"
                or intent["amount_received"] < 500
            ):
                continue
            charge = intent["latest_charge"]
            if (
                charge
                and not isinstance(charge, str)
                and charge["customer"] == stripe_customer_id
                and charge["payment_intent"] == row["stripe_intent_id"]
                and charge["currency"] == "cad"
                and charge["paid"]
                and charge["captured"]
                and charge["amount_captured"] >= 500
                and charge["amount_refunded"] == 0
                and not charge["disputed"]
                and charge["payment_method_details"]["type"] == "card"
            ):
                return True
        return False

    def resolve_payment_method(
        self,
        customer_id: str,
        *,
        payment_method_id: str = "",
        last4: str = "",
        brand: str = "",
    ) -> dict:
        """Pick the card the caller meant, or explain why it cannot.

        Nobody says `pm_1QxYz...`. They say "my Visa" or "the one ending 4242",
        so the selector has to be resolvable from what `list_payment_methods`
        already returns: brand, last four, and which is default.

        Resolution is server-side rather than left to the model. If a user says
        "Visa" and two Visas are on file, the right answer is to ask which —
        not to pick one. Charging the wrong card is not undone by an apology.

        Order:

        1. An explicit `payment_method_id`, which must belong to this customer.
           A card id that is not on the caller's account is refused rather than
           passed to Stripe.
        2. A `last4` and/or `brand` selector, which must match exactly one.
        3. Nothing — use the account's default card, which is the sensible
           reading of "top up my account".

        Returns `{"ok": True, "payment_method": {...}}` or `{"ok": False,
        "reason": ..., "candidates": [...]}` so the caller can tell the user
        what to choose between.
        """
        methods = self.list_payment_methods(customer_id)
        if not methods:
            return {
                "ok": False,
                "reason": "no_saved_cards",
                "message": (
                    "No cards are saved on this account. Add one in the "
                    "dashboard first — cards cannot be added through the API."
                ),
                "candidates": [],
            }

        wanted_id = (payment_method_id or "").strip()
        if wanted_id:
            match = next((m for m in methods if m.get("id") == wanted_id), None)
            if not match:
                # Deliberately does not distinguish "no such card" from "not
                # yours": both answer the same way, so this cannot be used to
                # probe whether a payment method id exists.
                return {
                    "ok": False,
                    "reason": "unknown_payment_method",
                    "message": "That payment method is not saved on this account.",
                    "candidates": methods,
                }
            return {"ok": True, "payment_method": match}

        wanted_last4 = (last4 or "").strip()[-4:]
        wanted_brand = (brand or "").strip().lower()
        if wanted_last4 or wanted_brand:
            candidates = [
                m
                for m in methods
                if (not wanted_last4 or str(m.get("last4") or "") == wanted_last4)
                and (not wanted_brand or str(m.get("brand") or "").lower() == wanted_brand)
            ]
            if not candidates:
                return {
                    "ok": False,
                    "reason": "no_matching_card",
                    "message": "No saved card matches that description.",
                    "candidates": methods,
                }
            if len(candidates) > 1:
                return {
                    "ok": False,
                    "reason": "ambiguous_card",
                    "message": (
                        "More than one saved card matches. Say which one — the "
                        "last four digits are enough."
                    ),
                    "candidates": candidates,
                }
            return {"ok": True, "payment_method": candidates[0]}

        default = next((m for m in methods if m.get("is_default")), None)
        if default:
            return {"ok": True, "payment_method": default}
        if len(methods) == 1:
            # One card and no default flag is unambiguous.
            return {"ok": True, "payment_method": methods[0]}
        return {
            "ok": False,
            "reason": "no_default_card",
            "message": (
                "No default card is set and more than one is saved. Say which "
                "one to use — the last four digits are enough."
            ),
            "candidates": methods,
        }

    def detach_payment_method(self, customer_id: str, payment_method_id: str) -> dict:
        """Detach a saved card. If it was the auto-top-up default, disable auto-top-up."""
        from stripe_connect import STRIPE_ENABLED, stripe as _stripe_mod

        if not STRIPE_ENABLED or not _stripe_mod:
            raise RuntimeError("Stripe is not configured")

        wallet = self.get_wallet(customer_id)
        stripe_customer_id = (wallet.get("stripe_customer_id") or "").strip()

        # Verify the payment method belongs to this customer BEFORE detaching.
        # Stripe's detach() works on any pm_ id regardless of owner, so without
        # this check a user could detach another customer's card by id (IDOR).
        # retrieve() also raises for unknown ids — convert to a clean ValueError
        # (404 at the route) instead of letting it bubble up as a 500.
        try:
            pm = _stripe_mod.PaymentMethod.retrieve(payment_method_id)
        except Exception as e:
            raise ValueError("Payment method not found") from e
        pm_customer = getattr(pm, "customer", None)
        if not stripe_customer_id or pm_customer != stripe_customer_id:
            raise ValueError("Payment method not found")

        _stripe_mod.PaymentMethod.detach(payment_method_id)

        if (wallet.get("stripe_payment_method_id") or "").strip() == payment_method_id:
            with self._conn() as conn:
                conn.execute(
                    "UPDATE wallets SET stripe_payment_method_id = '', "
                    "auto_topup_enabled = false, updated_at = %s WHERE customer_id = %s",
                    (time.time(), customer_id),
                )
            log.info("Detached default payment method for %s; auto-topup disabled", customer_id)
        return {"ok": True, "payment_method_id": payment_method_id}

    # ── Auto-Billing Cycle (Running Instances) ────────────────────────

    def _gpu_attempt_owed(
        self,
        conn,
        job_row: dict,
        rate_per_hour: float,
        attempt_started: float,
        period_end: float,
    ) -> tuple[dict, int, int]:
        """What one attempt owes from its start through ``period_end``.

        Returns ``(pricing_snapshot, owed_micros, hourly_micros)``. The one
        authority for the amount, shared by periodic billing and the spending
        limit, so a limit is judged in exactly the money the bill will charge.
        """
        from service_tier_pricing import validate_tier_snapshot, usage_charge_micros
        from control_plane.attempt_billing import billable_attempt_seconds

        snapshot_row = conn.execute(
            """SELECT a.placement_explanation->'billing_snapshot'->'service_tier_quote' AS pricing_snapshot,
                      a.attempt_id::text AS attempt_id,
                      j.payload->'automatic_resume' AS automatic_resume
                 FROM jobs j JOIN job_attempts a ON a.job_id=j.job_id
                   AND a.attempt_id=COALESCE(%s::uuid,j.active_attempt_id)
                WHERE j.job_id=%s AND a.host_id=%s""",
            (job_row.get("_terminal_attempt_id"), job_row["job_id"], job_row.get("host_id") or ""),
        ).fetchone()
        pricing_snapshot = (snapshot_row or {}).get("pricing_snapshot") or {}
        hourly_micros = validate_tier_snapshot(pricing_snapshot) if pricing_snapshot else None
        # Bill the attempt cumulatively: a slice is what the attempt owes from
        # its start through period_end, rounded once, less what it has already
        # paid. Rounding every slice separately drifted from the meter, which
        # rounds the whole duration once, and provider settlement refuses any
        # job whose charges differ from its meter by a single micro. It also
        # means an earlier unpaid shortfall is owed again by the next slice.
        # Automatic Resume pauses are taken out exactly as the meter takes them.
        billed_seconds = billable_attempt_seconds(
            (snapshot_row or {}).get("automatic_resume"),
            (snapshot_row or {}).get("attempt_id"),
            attempt_started,
            period_end,
        )
        if hourly_micros is not None:
            owed_micros = usage_charge_micros(hourly_micros, billed_seconds)
        else:
            owed_micros = cad_to_micros(round((billed_seconds / 3600) * rate_per_hour, 4))
            hourly_micros = cad_to_micros(rate_per_hour)
        return pricing_snapshot, int(owed_micros), int(hourly_micros)

    def _bill_gpu_period(
        self,
        conn,
        job_row: dict,
        period_start: float,
        period_end: float,
        *,
        min_seconds: float = 60.0,
        description_prefix: str = "Auto-billing",
    ) -> dict | None:
        """Charge one GPU billing period and insert billing_cycles row."""
        from psycopg.rows import dict_row

        conn.row_factory = dict_row

        job_id = job_row["job_id"]
        customer_id = job_row.get("owner") or ""
        if not customer_id:
            return None

        if period_end - period_start < min_seconds:
            return None

        duration_sec = period_end - period_start
        host_id = job_row.get("host_id") or ""
        gpu_model = job_row.get("gpu_model") or ""
        tier = job_row.get("tier", "free")

        from control_plane.attempt_billing import pinned_period_rate

        rate_per_hour, pricing_mode, attempt_started, end_cap = pinned_period_rate(
            conn,
            job_id,
            customer_id,
            host_id,
            terminal_attempt_id=job_row.get("_terminal_attempt_id"),
        )
        if not math.isfinite(period_start) or not math.isfinite(period_end):
            raise ValueError("billing period must be finite")
        period_end = min(period_end, end_cap)
        period_start = max(period_start, attempt_started)
        duration_sec = period_end - period_start
        if duration_sec <= 0 or duration_sec < min_seconds:
            return None

        pricing_snapshot, owed_micros, _hourly = self._gpu_attempt_owed(
            conn, job_row, rate_per_hour, attempt_started, period_end
        )
        paid_micros = int(
            conn.execute(
                """SELECT COALESCE(SUM(amount_micros),0)::bigint AS paid FROM billing_cycles
                    WHERE job_id=%s AND resource_type='gpu' AND status='charged'
                      AND period_end>%s AND period_start<%s""",
                (job_id, attempt_started, period_end),
            ).fetchone()["paid"]
        )
        amount_micros = max(0, owed_micros - paid_micros)
        amount_cad = micros_to_cad(amount_micros)
        if amount_micros <= 0:
            if not job_row.get("_terminal_attempt_id"):
                return None
            # The remaining confirmed interval is below monetary precision.
            # Record its zero-cost settlement so it cannot starve later rows.
            charge_result = {"charged": True, "amount_cad": 0, "reason": "below_monetary_precision"}
        else:
            charge_result = self.charge(
                customer_id,
                amount_cad,
                job_id=job_id,
                description=f"{description_prefix}: {gpu_model} ({duration_sec/60:.1f}min)",
                conn=conn,
                collect_partial=True,
            )

        now = time.time()
        collected = int(charge_result.get("collected_micros") or 0)
        if charge_result.get("charged"):
            rows = [("charged", period_start, period_end, amount_micros)]
            paid_seconds = duration_sec
        elif 0 < collected < amount_micros:
            # The balance paid for the start of the period. The rest is an
            # unpaid shortfall: the stop keys on it, and because the paid
            # cursor ends at the split, a retry bills only what is still owed.
            split = period_start + duration_sec * collected / amount_micros
            rows = [
                ("charged", period_start, split, collected),
                ("failed", split, period_end, amount_micros - collected),
            ]
            paid_seconds = split - period_start
        else:
            rows = [("failed", period_start, period_end, amount_micros)]
            paid_seconds = 0.0

        cycle_id = ""
        for status, row_start, row_end, row_micros in rows:
            cycle_id = f"BC-{int(now)}-{os.urandom(8).hex()}"
            conn.execute(
                """INSERT INTO billing_cycles
                   (cycle_id, job_id, customer_id, host_id, resource_type, period_start,
                    period_end, duration_seconds, rate_per_hour, gpu_model, tier,
                    amount_micros, status, pricing_mode, created_at, pricing_snapshot)
                   VALUES (%s, %s, %s, %s, 'gpu', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    cycle_id,
                    job_id,
                    customer_id,
                    host_id,
                    row_start,
                    row_end,
                    row_end - row_start,
                    rate_per_hour,
                    gpu_model,
                    tier,
                    row_micros,
                    status,
                    pricing_mode,
                    now,
                    Jsonb(pricing_snapshot),
                ),
            )
        if charge_result.get("tx_id") and paid_seconds > 0:
            from stripe_meters import enqueue_metered_usage

            gpus = max(1, int(pricing_snapshot.get("num_gpus") or job_row.get("num_gpus") or 1))
            charge_result["meter_usage"] = {
                "resource_type": "gpu",
                "quantity": paid_seconds / 3600 * gpus,
            }
            enqueue_metered_usage(
                conn=conn,
                customer_id=customer_id,
                job_id=job_id,
                tx_id=charge_result["tx_id"],
                amount_cad=charge_result["amount_cad"],
                **charge_result["meter_usage"],
            )
        return {
            "job_id": job_id,
            "amount_cad": amount_cad,
            "cycle_id": cycle_id,
            "charge_result": charge_result,
            "pricing_mode": pricing_mode,
        }

    def bill_running_period(
        self,
        job_id: str,
        period_end: float | None = None,
        *,
        min_seconds: float = 0.0,
    ) -> dict:
        """Bill a running job from its last cycle (or started_at) through period_end.

        Used on preemption to close compute billing pro-rata.
        """
        from db import _get_pg_pool
        from psycopg.rows import dict_row
        from control_plane.billing_effects import lock_period

        period_end = period_end or time.time()
        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            if not lock_period(conn, "gpu", job_id):
                return {"billed": False, "reason": "billing_in_progress"}
            job = conn.execute(
                """SELECT j.job_id,j.status,j.host_id,
                          COALESCE(j.spec->>'owner_id',j.spec->>'owner') AS owner,
                          EXTRACT(EPOCH FROM a.started_at)::float8 AS started_at,
                          j.spec->>'gpu_model' AS gpu_model,
                          j.spec->>'gpu_model' AS host_gpu_model,
                          COALESCE((j.spec->>'num_gpus')::int, 1) AS num_gpus,
                          COALESCE(j.spec->>'pricing_mode', 'on_demand') AS pricing_mode,
                          (j.spec->>'spot_rate_cad')::double precision AS spot_rate_cad,
                          j.spec->>'preemptible' AS preemptible,
                          j.spec->>'spot' AS spot,
                          COALESCE(j.spec->>'tier', 'free') AS tier
                   FROM jobs j JOIN job_attempts a ON a.attempt_id=j.active_attempt_id
                   WHERE j.job_id=%s AND j.phase='running' AND a.status='running'
                     AND j.spec->>'execution_spec_version'='v1'
                     AND COALESCE(j.spec->>'job_type','') <> 'serverless_worker'
                   """,
                (job_id,),
            ).fetchone()
            if not job:
                return {"billed": False, "reason": "not_running"}

            last = conn.execute(
                """SELECT period_end FROM billing_cycles
                   WHERE job_id=%s AND resource_type='gpu' AND status='charged' ORDER BY period_end DESC LIMIT 1""",
                (job_id,),
            ).fetchone()
            period_start = last["period_end"] if last else float(job["started_at"] or 0)
            if period_start <= 0:
                return {"billed": False, "reason": "no_start_time"}

            result = self._bill_gpu_period(
                conn,
                job,
                period_start,
                period_end,
                min_seconds=min_seconds,
                description_prefix="Preempt billing",
            )
            conn.commit()
            if not result:
                return {"billed": False, "reason": "below_minimum"}
            self._publish_committed_charge(result["charge_result"])
            return {"billed": bool(result["charge_result"].get("charged")), **result}

    def _settle_terminal_gpu_periods(self, pool):
        """Normal terminal slices retry from durable native evidence, never observations.

        This does not repair historical/unadmitted work. It is the final interval
        of an ordinary native admission, including completion without an API stop.
        """
        from psycopg.rows import dict_row
        from control_plane.attempt_billing import billable_end_sql

        # A final slice that already failed is retried only once the wallet can
        # cover the amount that failed. Retrying on any wallet change let one
        # unpayable customer re-fail (and re-record) every tick, and ordering by
        # age with a fixed LIMIT let 200 such rows starve every newer final
        # slice platform-wide. Keyset pages cover the whole pending set.
        pending_sql = f"""SELECT a.job_id,a.attempt_id,a.ended_at AS page_ended
                  FROM job_attempts a
                  JOIN jobs j ON j.job_id=a.job_id
                  JOIN usage_meters m ON m.attempt_id=a.attempt_id::text
                  JOIN wallets w ON w.customer_id=COALESCE(j.spec->>'owner_id',j.spec->>'owner')
                  CROSS JOIN LATERAL (SELECT {billable_end_sql("a")} AS ended) e
                 WHERE a.started_at IS NOT NULL AND a.ended_at IS NOT NULL
                   AND j.spec->>'execution_spec_version'='v1'
                   AND COALESCE(j.spec->>'job_type','')<>'serverless_worker'
                   AND m.total_cost_micros>0 AND w.status<>'suspended' AND w.balance_micros>0
                   AND NOT EXISTS (SELECT 1 FROM billing_cycles b WHERE b.job_id=a.job_id
                       AND b.resource_type='gpu' AND b.status='charged'
                       AND b.period_start<e.ended AND b.period_end>=e.ended)
                   AND COALESCE((SELECT b.amount_micros FROM billing_cycles b
                        WHERE b.job_id=a.job_id AND b.resource_type='gpu' AND b.status='failed'
                          AND b.period_start<e.ended AND b.period_end>=e.ended
                        ORDER BY b.created_at DESC,b.cycle_id DESC LIMIT 1),0)<=w.balance_micros
                   AND (%(after_ended)s::timestamptz IS NULL
                        OR (a.ended_at,a.attempt_id)>(%(after_ended)s,%(after_attempt)s::uuid))
                 ORDER BY a.ended_at,a.attempt_id LIMIT %(page)s"""
        page_size, max_pages = 200, 50
        pending: list[dict] = []
        cursor: dict[str, Any] = {"after_ended": None, "after_attempt": None, "page": page_size}
        with pool.connection() as conn:
            conn.row_factory = dict_row
            for _ in range(max_pages):
                page = conn.execute(pending_sql, cursor).fetchall()
                pending.extend(page)
                if len(page) < page_size:
                    break
                cursor["after_ended"] = page[-1]["page_ended"]
                cursor["after_attempt"] = str(page[-1]["attempt_id"])
        settled, errors = 0, 0
        for item in pending:
            try:
                with pool.connection() as conn:
                    conn.row_factory = dict_row
                    from control_plane.billing_effects import lock_period

                    if not lock_period(conn, "gpu", item["job_id"]):
                        continue
                    row = conn.execute(
                        f"""SELECT j.job_id,a.host_id,a.attempt_id AS _terminal_attempt_id,
                            COALESCE(j.spec->>'owner_id',j.spec->>'owner') AS owner,
                            j.spec->>'gpu_model' AS gpu_model,j.spec->>'tier' AS tier,
                            COALESCE((j.spec->>'num_gpus')::int,1) AS num_gpus,
                            EXTRACT(EPOCH FROM a.started_at)::float8 AS started,
                            {billable_end_sql("a")} AS ended
                          FROM jobs j JOIN job_attempts a ON a.job_id=j.job_id
                         WHERE j.job_id=%s AND a.attempt_id=%s""",
                        (item["job_id"], item["attempt_id"]),
                    ).fetchone()
                    if row is None:
                        continue
                    last = conn.execute(
                        """SELECT max(period_end) AS paid_end FROM billing_cycles
                         WHERE job_id=%s AND resource_type='gpu' AND status='charged'
                           AND period_start<%s AND period_end>%s""",
                        (row["job_id"], row["ended"], row["started"]),
                    ).fetchone()["paid_end"]
                    start = max(row["started"], last if last is not None else row["started"])
                    result = self._bill_gpu_period(
                        conn,
                        row,
                        start,
                        row["ended"],
                        min_seconds=0,
                        description_prefix="Native final billing",
                    )
                if result:
                    self._publish_committed_charge(result["charge_result"])
                    settled += int(
                        bool(result["charge_result"].get("charged")) and result["amount_cad"] > 0
                    )
            except Exception as exc:
                errors += 1
                log.error("native terminal billing pending (%s)", type(exc).__name__)
        return settled, errors

    def auto_billing_cycle(self) -> dict:
        """Bill all running instances for the current billing period.

        Called periodically (every 5 minutes) by the background scheduler.
        For each running job, computes the charge since the last billing
        cycle and creates a billing_cycles record.
        """
        from db import _get_pg_pool
        from psycopg.rows import dict_row
        from control_plane.billing_effects import lock_period, queue_failed_cycle_stop
        from service_tier_pricing import refresh_pending_tier_funding

        # Billing owns wallet mutation. Renew queued holds here, outside any
        # placement transaction, retaining the accepted Price and FIFO time.
        refresh_pending_tier_funding()

        now = time.time()
        billed = 0
        suspended = 0
        errors = 0

        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            # Find all running jobs
            running = conn.execute(
                """SELECT j.job_id, j.active_attempt_id, j.generation,
                          COALESCE(j.spec->>'owner',
                                   j.spec->>'owner_id',j.owner_id) AS owner,
                          EXTRACT(EPOCH FROM a.started_at)::float8 AS started_at,
                          j.host_id,
                          j.spec->>'gpu_model' AS gpu_model,
                          j.spec->>'gpu_model' AS host_gpu_model,
                          COALESCE((j.spec->>'num_gpus')::int, 1) AS num_gpus,
                          COALESCE(j.spec->>'pricing_mode', 'on_demand') AS pricing_mode,
                          (j.spec->>'spot_rate_cad')::double precision AS spot_rate_cad,
                          j.spec->>'preemptible' AS preemptible,
                          j.spec->>'spot' AS spot,
                          COALESCE(j.spec->>'tier', 'free') AS tier
                   FROM jobs j JOIN job_attempts a ON a.attempt_id=j.active_attempt_id
                   WHERE j.phase='running' AND a.status='running'
                     AND j.spec->>'execution_spec_version'='v1'
                     AND COALESCE(j.spec->>'job_type','') <> 'serverless_worker'
                     AND a.started_at IS NOT NULL""",
            ).fetchall()

        # A container the resource-abuse response has paused is not computing:
        # it is not billed while suspended, and after a resume the clock
        # restarts at the resume (CVP-01 §3, suspend rung).
        paused_episodes: dict = {}
        try:
            from db import DatabaseOps
            from mining_review import JOB_NS

            with pool.connection() as conn:
                conn.row_factory = dict_row
                paused_episodes = DatabaseOps.get_states(
                    conn, [f"{JOB_NS}{j['job_id']}" for j in running], backend="postgres"
                )
        except Exception as e:
            log.warning("AUTO-BILLING: suspension lookup failed, billing as running: %s", e)

        for job in running:
            try:
                job_id = job["job_id"]
                customer_id = job["owner"]
                if not customer_id:
                    log.warning("AUTO-BILLING: skipping job %s — no owner set", job_id)
                    continue
                episode = paused_episodes.get(f"{JOB_NS}{job_id}") or {}
                if episode.get("rung") == "suspend" and not episode.get("closed"):
                    suspended += 1
                    continue
                with pool.connection() as conn:
                    conn.row_factory = dict_row
                    if not lock_period(conn, "gpu", job_id):
                        continue

                    last = conn.execute(
                        """SELECT period_end FROM billing_cycles
                           WHERE job_id=%s AND resource_type='gpu' AND status='charged' ORDER BY period_end DESC LIMIT 1""",
                        (job_id,),
                    ).fetchone()

                    period_start = last["period_end"] if last else float(job["started_at"])
                    resumed_at = episode.get("resumed_at")
                    if isinstance(resumed_at, (int, float)) and resumed_at > float(period_start):
                        period_start = float(resumed_at)
                    period_end = now

                    result = self._bill_gpu_period(
                        conn,
                        job,
                        period_start,
                        period_end,
                        min_seconds=60.0,
                    )
                    if not result:
                        continue
                    charge_result = result["charge_result"]
                    if not charge_result.get("charged") and (
                        charge_result.get("hard_stop")
                        or charge_result.get("action") == "account_suspended"
                    ):
                        event_id = queue_failed_cycle_stop(conn, job, result)
                        charge_result["stop_event_ids"] = [event_id] if event_id else []
                        suspended += 1
                    conn.commit()

                billed += int(bool(charge_result.get("charged")))
                self._publish_committed_charge(charge_result)

            except Exception as e:
                errors += 1
                log.error("Auto-billing error for job %s: %s", job.get("job_id", "?"), e)

        final_billed, final_errors = self._settle_terminal_gpu_periods(pool)
        billed += final_billed
        errors += final_errors

        # ── Bill active volumes (real-time storage charges) ──────────
        volume_billed = 0
        try:
            # Fetch suspended wallets to skip their volumes
            suspended_owners: set[str] = set()
            _skip_volume_billing = False
            try:
                with pool.connection() as conn:
                    conn.row_factory = dict_row
                    rows = conn.execute(
                        "SELECT DISTINCT customer_id FROM wallets WHERE status = 'suspended'"
                    ).fetchall()
                    suspended_owners = {r["customer_id"] for r in rows}
            except Exception as e:
                # Fail-closed: if we can't check suspended wallets, skip all volume
                # billing this cycle rather than accidentally charging suspended users.
                log.error(
                    "Suspended wallet lookup failed — skipping volume billing this cycle: %s", e
                )
                _skip_volume_billing = True

            active_volumes = []
            if not _skip_volume_billing:
                with pool.connection() as conn:
                    conn.row_factory = dict_row
                    active_volumes = conn.execute(
                        """SELECT volume_id, owner_id, name, size_gb, created_at
                           FROM volumes WHERE status IN ('available', 'attached')""",
                    ).fetchall()

            for vol in active_volumes:
                try:
                    vid = vol["volume_id"]
                    vol_owner = vol["owner_id"]
                    size_gb = vol.get("size_gb", 0)
                    if size_gb <= 0:
                        continue
                    if vol_owner in suspended_owners:
                        log.debug("Skipping volume billing for %s: wallet suspended", vid)
                        continue

                    # Financial advisory lock serializes the paid cursor without
                    # granting the billing login UPDATE on volume control state.
                    with pool.connection() as conn:
                        conn.row_factory = dict_row
                        if not lock_period(conn, "volume", vid):
                            continue
                        locked = conn.execute(
                            "SELECT volume_id,owner_id,name,size_gb,created_at FROM volumes WHERE volume_id = %s AND status IN ('available', 'attached') ",
                            (vid,),
                        ).fetchone()
                        if not locked:
                            continue  # Another tick already processing this volume
                        vol = dict(locked)
                        vol_owner, size_gb = vol["owner_id"], vol["size_gb"]
                        if size_gb <= 0:
                            continue

                        last_vc = conn.execute(
                            """SELECT period_end FROM billing_cycles
                               WHERE job_id=%s AND resource_type='volume' AND status='charged' ORDER BY period_end DESC LIMIT 1""",
                            (vid,),
                        ).fetchone()

                        vperiod_start = (
                            last_vc["period_end"] if last_vc else float(vol["created_at"])
                        )
                        vperiod_end = now

                        if vperiod_end - vperiod_start < 60:
                            continue

                        vduration_sec = vperiod_end - vperiod_start

                        from volumes import VOLUME_PRICE_PER_GB_MONTH_CAD

                        HOURS_PER_MONTH = 730  # industry standard (365.25 × 24 / 12)
                        rate_per_sec = (VOLUME_PRICE_PER_GB_MONTH_CAD * size_gb) / (
                            HOURS_PER_MONTH * 3600
                        )
                        vamount = round(rate_per_sec * vduration_sec, 4)

                        if vamount <= 0:
                            continue

                        # Charge the wallet
                        vcharge = self.charge(
                            vol_owner,
                            vamount,
                            job_id=vid,
                            description=f"Volume storage: {vol.get('name', vid)} ({size_gb} GB, {vduration_sec/60:.1f}min)",
                            conn=conn,
                        )

                        vcycle_id = f"VC-{int(now)}-{os.urandom(8).hex()}"
                        vstatus = "charged" if vcharge.get("charged") else "failed"
                        if vcharge.get("charged"):
                            from stripe_meters import enqueue_metered_usage

                            # GB-months, the storage meter's unit ($/GB-month).
                            enqueue_metered_usage(
                                conn=conn,
                                customer_id=vol_owner,
                                job_id=vid,
                                tx_id=vcharge["tx_id"],
                                amount_cad=vcharge["amount_cad"],
                                resource_type="volume",
                                quantity=size_gb * vduration_sec / (HOURS_PER_MONTH * 3600),
                            )

                        # Record the billing cycle (inside same locked transaction)
                        conn.execute(
                            """INSERT INTO billing_cycles
                               (cycle_id, job_id, customer_id, host_id, resource_type, period_start, period_end,
                                duration_seconds, rate_per_hour, gpu_model, tier,
                                amount_micros, status, created_at)
                               VALUES (%s, %s, %s, %s, 'volume', %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                            (
                                vcycle_id,
                                vid,
                                vol_owner,
                                "",
                                vperiod_start,
                                vperiod_end,
                                vduration_sec,
                                round(VOLUME_PRICE_PER_GB_MONTH_CAD * size_gb / HOURS_PER_MONTH, 6),
                                "storage",
                                "volume",
                                round(vamount * 1_000_000),
                                vstatus,
                                now,
                            ),
                        )
                        conn.commit()

                    self._publish_committed_charge(vcharge)
                    volume_billed += int(bool(vcharge.get("charged")))
                except Exception as e:
                    errors += 1
                    log.error("Volume billing error for %s: %s", vol.get("volume_id", "?"), e)
        except Exception as e:
            log.error("Volume billing scan error: %s", e)

        # ── Bill active serverless workers (incremental GPU-seconds) ──
        inference_billed = 0
        try:
            from serverless.metering import bill_active_serverless_workers

            inference_billed = bill_active_serverless_workers(self, now=now)
        except Exception as e:
            log.error("Serverless billing scan error: %s", e)

        # Storage is billed once from normalized volume records above.
        # Retained job observations do not authorize a second storage charge.
        storage_billed = 0  # response compatibility; volume_billed is authoritative

        if billed or suspended or errors or volume_billed or inference_billed or storage_billed:
            log.info(
                "AUTO-BILLING: %d compute, %d storage, %d volumes, %d inference, %d suspended, %d errors",
                billed,
                storage_billed,
                volume_billed,
                inference_billed,
                suspended,
                errors,
            )

        return {
            "billed": billed,
            "storage_billed": storage_billed,
            "volume_billed": volume_billed,
            "inference_billed": inference_billed,
            "suspended": suspended,
            "errors": errors,
        }

    def _register_payment_intent(
        self,
        *,
        intent_id: str,
        customer_id: str,
        amount_cents: int,
        stripe_intent_id: str,
        description: str,
        created_at: float,
        status: str = "created",
    ) -> bool:
        """Record an intent so the confirmation webhook knows who to credit.

        `_handle_payment_succeeded` matches the Stripe intent id against this
        table and credits the wallet it finds. Without the row the customer is
        charged and the credit is silently dropped — the defect `601cb05`
        fixed, which existed because the only writer of this table was the
        dashboard path and auto-top-up called Stripe directly.

        `ON CONFLICT DO NOTHING` makes a repeated registration harmless, which
        matters because a retried charge returns Stripe's *original* intent for
        the same idempotency key.

        **Returns whether the row was new**, which is the only signal available
        that Stripe replayed a charge rather than making one. Stripe answers a
        repeated idempotency key with the original PaymentIntent and no
        indication that it is doing so, so a caller cannot otherwise tell "I
        charged the card" from "I was handed the receipt for an earlier
        charge". Discarding it is how a second top-up can look successful while
        no second charge exists.
        """
        from db import _get_pg_pool
        from psycopg.rows import dict_row

        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            cur = conn.execute(
                """INSERT INTO payment_intents
                     (intent_id, customer_id, amount_cents, currency,
                      status, stripe_intent_id, description, created_at)
                   VALUES (%s, %s, %s, 'cad', %s, %s, %s, %s)
                   ON CONFLICT (stripe_intent_id)
                     WHERE stripe_intent_id IS NOT NULL
                       AND stripe_intent_id <> ''
                   DO NOTHING""",
                (
                    intent_id,
                    customer_id,
                    amount_cents,
                    status,
                    stripe_intent_id,
                    description,
                    created_at,
                ),
            )
            # 0 means the conflict fired: this Stripe intent was already
            # registered, so the charge that produced it happened earlier.
            inserted = cur.rowcount == 1
            conn.commit()
        return inserted

    def charge_saved_card(
        self,
        customer_id: str,
        amount_micros: int,
        *,
        stripe_customer_id: str,
        payment_method_id: str,
        idempotency_key: str,
        description: str,
        metadata: dict | None = None,
    ) -> dict:
        """Charge a card already on file, off-session, and register the intent.

        One implementation for both callers — the auto-top-up sweep and the
        manual top-up route. A second copy is how `601cb05` happened: the
        charge and the `payment_intents` registration have to stay together,
        and two copies means two places to forget the second half.

        **Order matters and is asserted.** The intent is registered immediately
        after Stripe accepts the charge and before this returns, so a
        confirmation webhook that arrives promptly finds the row rather than
        falling through and dropping the credit.

        Raises whatever Stripe raises. The callers' recovery differs — the
        sweep counts failures and eventually disables unattended top-up; a
        manual charge does neither — so the decision belongs to them, not here.
        """
        from stripe_connect import STRIPE_ENABLED, stripe as _stripe_mod

        if not STRIPE_ENABLED or not _stripe_mod:
            raise RuntimeError("Stripe is not enabled on this deployment")

        # 10_000 micros == 1 cent. Integer division keeps the charged amount
        # exact; float * 100 did not.
        amount_cents = int(amount_micros) // 10_000
        if amount_cents <= 0:
            raise ValueError("amount must be greater than zero")

        # Refuse a stored payment method that cannot possibly be a Stripe id
        # before spending a network round trip on it.
        #
        # Test fixtures reach production wallets — `pm_x` on `topup-test-*`
        # customers is in the live database right now — and every auto-top-up
        # sweep was sending them to the *live* Stripe API, once per wallet per
        # cycle, forever. Each one comes back `No such PaymentMethod` and is
        # counted as a genuine payment failure, so the sweep walks the wallet
        # through its 3-strike budget and disables auto-top-up on it. A wallet
        # that never had a chargeable card ends up indistinguishable from one
        # whose card was declined, and the real failures are buried in the
        # noise.
        #
        # Checked here rather than in the sweep so the manual top-up route
        # gets it too, and checked on shape rather than on a `topup-test`
        # prefix: the defect is "this is not a payment method", not "this is a
        # fixture". Anything Stripe would recognise passes.
        if not is_plausible_payment_method_id(payment_method_id):
            raise ValueError(
                f"stored payment method {payment_method_id!r} is not a valid "
                "Stripe payment method id — not attempting a charge"
            )

        # Off-session saved PM: do not hardcode payment_method_types.
        #
        # The idempotency key is the last line of defence against
        # double-charging: Stripe returns the *original* intent for a repeated
        # key, so a retry cannot produce a second charge.
        try:
            intent = _stripe_mod.PaymentIntent.create(
                amount=amount_cents,
                currency="cad",
                customer=stripe_customer_id,
                payment_method=payment_method_id,
                off_session=True,
                confirm=True,
                metadata={
                    "customer_id": customer_id,
                    "product_type": "wallet_deposit",
                    "xcelsior_sku": "xcelsior-compute-credits",
                    **(metadata or {}),
                },
                idempotency_key=idempotency_key,
            )
        except Exception as exc:
            # An `authentication_required` decline is not the end of the
            # charge — Stripe has *already created* the PaymentIntent and
            # attached it to the error. The cardholder can complete the
            # challenge in a browser, at which point Stripe fires
            # `payment_intent.succeeded` for that same intent id.
            #
            # `_handle_payment_succeeded` credits the wallet only if it can
            # match that id to a `payment_intents` row. Without this
            # registration the customer completes the challenge, is charged,
            # and the credit is silently dropped — `601cb05`'s defect arriving
            # by the SCA path instead of the auto-top-up one.
            #
            # Registered here rather than in either caller so the sweep gets it
            # too: §0.3 of the plan is about auto-top-up silently not working
            # for any card whose issuer demands SCA.
            pending = getattr(getattr(exc, "error", None), "payment_intent", None)
            pending_id = ""
            if pending is not None:
                pending_id = str(
                    (pending.get("id") if hasattr(pending, "get") else getattr(pending, "id", ""))
                    or ""
                )
            if pending_id:
                self._register_payment_intent(
                    intent_id=f"pi_topup_{uuid.uuid4().hex[:16]}",
                    customer_id=customer_id,
                    amount_cents=amount_cents,
                    stripe_intent_id=pending_id,
                    description=f"{description} (awaiting cardholder verification)",
                    created_at=time.time(),
                    # Not `created`. This intent is not in flight — it is
                    # stopped, waiting for the cardholder to satisfy their
                    # bank's challenge, and it will stay that way until they
                    # do. Recording it as `created` made an SCA decline
                    # indistinguishable from an ordinary new charge, so
                    # "which of my payments need me to act?" had no answer,
                    # and the wallet UI had nothing to show a pending state
                    # from. `check_low_balance_and_topup` already treats
                    # `requires_action` as in-flight for suppression, so the
                    # value is understood elsewhere in this file.
                    status="requires_action",
                )
                log.warning(
                    "Charge for %s requires cardholder verification; intent %s "
                    "registered so the credit lands if they complete it",
                    customer_id,
                    pending_id,
                )
            raise

        inserted = self._register_payment_intent(
            intent_id=f"pi_topup_{uuid.uuid4().hex[:16]}",
            customer_id=customer_id,
            amount_cents=amount_cents,
            stripe_intent_id=intent.id,
            description=description,
            created_at=time.time(),
        )

        return {
            "ok": True,
            "stripe_intent_id": intent.id,
            "amount_cents": amount_cents,
            "status": getattr(intent, "status", "") or "",
            # This intent was already on file, so Stripe answered a repeated
            # idempotency key with the original charge instead of making a new
            # one. Nothing failed and nothing was charged twice — but the
            # caller has not moved any additional money, and a response that
            # does not say so reads as if it has.
            "replayed": not inserted,
        }

    def check_low_balance_and_topup(self) -> dict:
        """Check all wallets for low balance and trigger auto-top-up if configured.

        Called periodically by the background scheduler.
        For wallets with auto_topup_enabled and balance below threshold,
        creates a Stripe PaymentIntent to charge the saved payment method.

        Retry schedule (Phase 1.4): 1min, 5min, 30min, then disable auto-topup.
        """
        from db import _get_pg_pool
        from psycopg.rows import dict_row

        # Backoff schedule in seconds: attempt 1→60s, 2→300s, 3→1800s
        TOPUP_BACKOFF_SCHEDULE = [60, 300, 1800]
        inflight_cutoff = time.time() - _TOPUP_INFLIGHT_SECONDS

        topped_up = 0
        warnings = 0
        errors = 0
        skipped = 0

        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            # A charge does not raise the balance — only Stripe's confirmation
            # does, minutes later. So a wallet that was just topped up still
            # satisfies every condition below, and the next sweep would charge
            # the card again. At a 300s cadence that is 288 charges a day
            # against one threshold breach. `NOT EXISTS` holds the wallet back
            # while an intent is unresolved; the cutoff releases it if an intent
            # is abandoned so a stuck row cannot disable top-up forever.
            wallets = conn.execute(
                """SELECT w.* FROM wallets w
                   WHERE w.status = 'active'
                     AND w.auto_topup_enabled = true
                     AND w.balance_micros <= w.auto_topup_threshold_micros
                     AND w.stripe_payment_method_id != ''
                     AND w.stripe_customer_id != ''
                     AND w.auto_topup_failures < 3
                     AND NOT EXISTS (
                           SELECT 1 FROM payment_intents p
                            WHERE p.customer_id = w.customer_id
                              AND p.status IN ('created', 'processing',
                                               'requires_action')
                              AND p.created_at > %s
                         )""",
                (inflight_cutoff,),
            ).fetchall()

        now = time.time()
        for w in wallets:
            customer_id = w["customer_id"]
            failures = w.get("auto_topup_failures", 0) or 0
            last_attempt = w.get("last_topup_attempt_at", 0) or 0

            # Exponential backoff: wait required interval before retrying
            if failures > 0 and failures <= len(TOPUP_BACKOFF_SCHEDULE):
                required_wait = TOPUP_BACKOFF_SCHEDULE[failures - 1]
                if now - last_attempt < required_wait:
                    continue

            # A wallet whose stored payment method could never be a Stripe id
            # is skipped outright rather than charged and counted as a failure.
            #
            # Counting it would spend the wallet's 3-strike budget and then set
            # `auto_topup_enabled = false`, which is the same end state as a
            # card that was genuinely declined three times. That conflates bad
            # data with a bad card: the operator sees top-up disabled and goes
            # looking for a payment problem that does not exist, while the
            # actual problem — a fixture row in a production table — leaves no
            # distinguishable trace. Skipping keeps the wallet's real failure
            # history intact and leaves the data fault visible as itself.
            if not is_plausible_payment_method_id(w.get("stripe_payment_method_id")):
                log.warning(
                    "Auto-topup skipped for %s: stored payment method %r cannot "
                    "be a Stripe id (data fault, not a payment failure)",
                    customer_id,
                    w.get("stripe_payment_method_id"),
                )
                skipped += 1
                continue

            try:
                from stripe_connect import STRIPE_ENABLED

                if not STRIPE_ENABLED:
                    continue

                amount_cents = int(w["auto_topup_amount_micros"]) // 10_000
                # Off-session saved PM: do not hardcode payment_method_types.
                #
                # The idempotency key is the last line of defence against
                # double-charging. The balance does not move until Stripe
                # confirms, so a wallet stays eligible for the whole interval
                # between the charge and the confirmation. In-flight suppression
                # in the query above is the primary guard; this makes a
                # duplicate impossible even if that guard is bypassed, because
                # Stripe returns the *original* intent for a repeated key.
                # Bucketed by sweep interval so a genuinely later top-up gets a
                # new key.
                # The shared charge, so a fix to the charge-and-register pair
                # lands on both this sweep and the manual top-up route. The
                # idempotency key is bucketed by sweep interval, so a genuinely
                # later top-up gets a new key while a retry within the interval
                # returns Stripe's original intent.
                charge = self.charge_saved_card(
                    customer_id,
                    int(w["auto_topup_amount_micros"]),
                    stripe_customer_id=w["stripe_customer_id"],
                    payment_method_id=w["stripe_payment_method_id"],
                    idempotency_key=(
                        f"autotopup:{customer_id}:{amount_cents}:"
                        f"{int(now // _TOPUP_INFLIGHT_SECONDS)}"
                    ),
                    description="Automatic wallet top-up",
                    metadata={"xcelsior_auto_topup": "true"},
                )
                log.info(
                    "Auto-topup PaymentIntent created for %s: %s ($%.2f)",
                    customer_id,
                    charge["stripe_intent_id"],
                    micros_to_cad(w["auto_topup_amount_micros"]),
                )
                topped_up += 1

                # The `payment_intents` row is written by `charge_saved_card`,
                # which is what marks the charge in-flight so the next sweep
                # leaves this wallet alone. Only the sweep's own bookkeeping
                # remains here.
                with pool.connection() as conn:
                    conn.row_factory = dict_row
                    conn.execute(
                        "UPDATE wallets SET last_topup_attempt_at = %s, auto_topup_failures = 0 WHERE customer_id = %s",
                        (now, customer_id),
                    )
                    conn.commit()

            except Exception as e:
                errors += 1
                new_failures = failures + 1
                log.error(
                    "Auto-topup failed for %s (attempt %d/3): %s", customer_id, new_failures, e
                )

                with pool.connection() as conn:
                    conn.row_factory = dict_row
                    if new_failures >= 3:
                        # Max retries exhausted — disable auto-topup; unpaid native cycles
                        # persist their own fenced stop intent. Funded work stays eligible.
                        conn.execute(
                            """UPDATE wallets
                               SET auto_topup_failures = %s,
                                   auto_topup_enabled = false,
                                   last_topup_attempt_at = %s
                               WHERE customer_id = %s""",
                            (new_failures, now, customer_id),
                        )
                        log.warning(
                            "Auto-topup DISABLED for %s after 3 failures",
                            customer_id,
                        )
                    else:
                        conn.execute(
                            """UPDATE wallets
                               SET auto_topup_failures = %s,
                                   last_topup_attempt_at = %s
                               WHERE customer_id = %s""",
                            (new_failures, now, customer_id),
                        )
                    conn.commit()

        if topped_up or errors:
            log.info(
                "AUTO-TOPUP: %d topped up, %d errors, %d skipped (invalid stored card)",
                topped_up,
                errors,
                skipped,
            )

        return {"topped_up": topped_up, "warnings": warnings, "errors": errors}

    # ── FINTRAC Compliance ────────────────────────────────────────────

    def fintrac_check_transaction(
        self, customer_id: str, amount_cad: float, currency: str = "CAD"
    ) -> Optional[dict]:
        """Check if a transaction triggers FINTRAC reporting requirements.

        Per REPORT_FEATURE_FINAL.md:
        - LVCTR (Large Value Cash Transaction Report): >= $10,000 CAD
        - STR (Suspicious Transaction Report): unusual patterns
        - 24-hour aggregate rule: multiple transactions totaling >= $10,000

        Returns report dict if threshold triggered, None otherwise.
        """
        LVCTR_THRESHOLD = 10_000.0
        report = None

        if amount_cad >= LVCTR_THRESHOLD:
            report = self._create_fintrac_report(
                customer_id=customer_id,
                report_type="LVCTR",
                trigger_amount=amount_cad,
                trigger_currency=currency,
            )

        # 24-hour aggregate check
        now = time.time()
        window_start = now - 86400
        with self._conn() as conn:
            row = conn.execute(
                """SELECT COALESCE(SUM(ABS(amount_micros / 1000000.0)), 0) as total_24h
                   FROM wallet_transactions
                   WHERE customer_id = %s AND created_at >= %s AND tx_type = 'deposit'""",
                (customer_id, window_start),
            ).fetchone()

        total_24h = float(row["total_24h"]) if row else 0.0
        if total_24h + amount_cad >= LVCTR_THRESHOLD and amount_cad < LVCTR_THRESHOLD:
            report = self._create_fintrac_report(
                customer_id=customer_id,
                report_type="LVCTR",
                trigger_amount=total_24h + amount_cad,
                trigger_currency=currency,
                notes=f"24-hour aggregate: {total_24h + amount_cad:.2f} CAD",
            )

        return report

    def _create_fintrac_report(
        self,
        customer_id: str,
        report_type: str,
        trigger_amount: float,
        trigger_currency: str = "CAD",
        notes: str = "",
    ) -> dict:
        now = time.time()
        report_id = f"FIN-{int(now)}-{os.urandom(3).hex()}"
        with self._conn() as conn:
            from psycopg.types.json import Jsonb

            conn.execute(
                """INSERT INTO fintrac_reports
                   (report_id, customer_id, report_type, trigger_amount_micros,
                    trigger_currency, aggregate_window_start, aggregate_window_end,
                    status, created_at, notes)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, 'pending', %s, %s)""",
                (
                    report_id,
                    customer_id,
                    report_type,
                    round(trigger_amount * 1_000_000),
                    trigger_currency,
                    now - 86400,
                    now,
                    now,
                    notes,
                ),
            )
        log.warning(
            "FINTRAC %s report created: %s customer=%s amount=$%.2f %s",
            report_type,
            report_id,
            customer_id,
            trigger_amount,
            trigger_currency,
        )
        return {
            "report_id": report_id,
            "report_type": report_type,
            "customer_id": customer_id,
            "trigger_amount_cad": trigger_amount,
            "status": "pending",
        }

    def charge_serverless_execution(
        self,
        worker: dict,
        endpoint: dict,
        *,
        period_end: float | None = None,
        final: bool = False,
    ) -> dict:
        """Bill an unbilled serverless worker uptime slice (Novita: $/s × running seconds)."""
        from serverless.metering import charge_serverless_execution as _charge
        from serverless.repo import ServerlessRepo

        return _charge(
            self,
            ServerlessRepo(),
            worker,
            endpoint,
            period_end=period_end,
            final=final,
        )

    def stop_jobs_for_suspended_wallets(self) -> int:
        """Find suspended wallets and stop their running jobs.

        Called by the billing cycle background task. When a wallet is
        suspended (grace period expired), all running jobs for that
        customer must be stopped.
        """
        from db import _get_pg_pool
        from psycopg.rows import dict_row

        stopped = 0
        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            # One join, not one jobs scan per empty wallet: most wallets at
            # zero have nothing running, and this runs every 30 seconds.
            running = conn.execute(
                """SELECT j.job_id,j.active_attempt_id,j.generation,w.customer_id
                     FROM jobs j
                     JOIN wallets w
                       ON w.customer_id=COALESCE(j.spec->>'owner_id',j.spec->>'owner')
                    WHERE (w.status='suspended' OR w.balance_micros<=0)
                      AND j.spec->>'execution_spec_version'='v1'
                      AND j.history_disposition IS NULL AND j.status='running'
                      AND j.active_attempt_id IS NOT NULL
                    ORDER BY w.customer_id,j.job_id""",
            ).fetchall()
            running_job_ids: list[tuple[str, str, dict]] = [
                (
                    str(job["job_id"]),
                    str(job["customer_id"]),
                    {
                        "attempt_id": str(job["active_attempt_id"]),
                        "generation": job["generation"],
                        "owner": str(job["customer_id"]),
                    },
                )
                for job in running
            ]

        # The shared service revalidates native admission and fences delivery.
        for job_id, cid, authority in running_job_ids:
            result = self.stop_instance(
                job_id, reason="billing_suspended", expected_authority=authority
            )
            if result.get("stopped"):
                stopped += 1
                log.warning("Stopped job %s for suspended wallet %s", job_id, cid)
            else:
                log.warning(
                    "Suspended-wallet stop failed job=%s reason=%s",
                    job_id,
                    result.get("reason"),
                )

        # The native job query includes running serverless attempts. Their
        # worker projection closes only on fenced settlement. Unclaimed offers
        # remain subject to admission and the normal bounded claim deadline.

        if stopped:
            log.info("ENFORCEMENT: Stopped %d jobs for suspended wallets", stopped)
        return stopped

    # ── Spending limits ───────────────────────────────────────────────

    def gpu_spend_to_date(self, conn, job_row: dict, *, now: float | None = None) -> dict:
        """GPU money a job has spent, to the second, and the rate it is spending at.

        Charged periods of earlier attempts plus what the running attempt owes
        through ``now``, computed by the same authority periodic billing uses.
        Periodic billing charges every five minutes; this does not wait for it.
        ``job_row`` needs ``job_id``, ``owner`` and ``host_id``; a job with no
        running attempt reports only what has been charged.
        """
        from control_plane.attempt_billing import pinned_period_rate

        job_id = str(job_row["job_id"])
        now = time.time() if now is None else float(now)
        rate_per_hour, _mode, attempt_started, end_cap = pinned_period_rate(
            conn, job_id, str(job_row.get("owner") or ""), str(job_row.get("host_id") or "")
        )
        _snapshot, owed_current, hourly_micros = self._gpu_attempt_owed(
            conn, job_row, rate_per_hour, attempt_started, min(now, end_cap)
        )
        earlier = conn.execute(
            """SELECT COALESCE(SUM(amount_micros),0)::bigint AS paid FROM billing_cycles
                WHERE job_id=%s AND resource_type='gpu' AND status='charged'
                  AND period_end<=%s""",
            (job_id, attempt_started),
        ).fetchone()
        earlier_micros = int((earlier["paid"] if isinstance(earlier, dict) else earlier[0]) or 0)
        return {
            "spent_micros": earlier_micros + max(0, owed_current),
            "hourly_burn_micros": hourly_micros,
        }

    def charged_gpu_micros(self, conn, job_id: str) -> int:
        """GPU money charged for a job so far (no running accrual)."""
        row = conn.execute(
            """SELECT COALESCE(SUM(amount_micros),0)::bigint AS paid FROM billing_cycles
                WHERE job_id=%s AND resource_type='gpu' AND status='charged'""",
            (job_id,),
        ).fetchone()
        return int((row["paid"] if isinstance(row, dict) else row[0]) or 0)

    def stop_jobs_over_spend_cap(self, *, now: float | None = None) -> int:
        """Stop running instances whose spending limit is about to be reached.

        Runs in the 30-second billing control loop beside the suspended-wallet
        sweep. Spend is computed live (see :meth:`gpu_spend_to_date`), and an
        instance stops while :data:`spend_cap.STOP_MARGIN_SECONDS` of its burn
        is still left, so the bill lands at or under the limit the person
        approved. The limit is the launch spec's ``max_spend_micros`` plus every
        applied ``extend_spend_cap`` plan; a wallet top-up never raises it.
        """
        from db import _get_pg_pool
        from psycopg.rows import dict_row
        from control_plane.launch import spend_cap

        now = time.time() if now is None else float(now)
        stopped = 0
        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            running = conn.execute(
                """SELECT j.job_id, j.host_id, j.spec,
                          COALESCE(j.spec->>'owner', j.spec->>'owner_id', j.owner_id) AS owner
                     FROM jobs j JOIN job_attempts a ON a.attempt_id=j.active_attempt_id
                    WHERE j.status='running' AND a.status='running'
                      AND a.started_at IS NOT NULL
                      AND j.history_disposition IS NULL
                      AND j.spec->>'execution_spec_version'='v1'
                      AND j.spec->'launch_spec'->>'max_spend_micros' IS NOT NULL
                    ORDER BY j.job_id""",
            ).fetchall()
            extensions = spend_cap.extensions_by_job(conn, [str(r["job_id"]) for r in running])
            over: list[tuple[str, int, int]] = []
            for job in running:
                job_id = str(job["job_id"])
                launch_cap = spend_cap.launch_cap_of(job["spec"])
                if not launch_cap:
                    continue
                cap = launch_cap + extensions.get(job_id, 0)
                try:
                    spend = self.gpu_spend_to_date(conn, job, now=now)
                except Exception as exc:
                    # Not billable right now (no live lease, attempt changing).
                    # Billing does not accrue without a lease either, so nothing
                    # is spent while this is skipped.
                    log.warning("Spend-cap check skipped job=%s: %s", job_id, exc)
                    continue
                if spend_cap.should_stop(
                    spent_micros=spend["spent_micros"],
                    cap_micros=cap,
                    hourly_burn_micros=spend["hourly_burn_micros"],
                ):
                    over.append((job_id, spend["spent_micros"], cap))
                    continue
                # Still within its limit: keep its held money equal to what is
                # left, so the wallet does not count spent money twice (once
                # charged, once still held), and keep the hold alive for as
                # long as the rest can run.
                left = spend_cap.budget_left(cap, 0, spend["spent_micros"])
                try:
                    self._fit_job_holds(
                        conn,
                        job_id,
                        str(job.get("owner") or ""),
                        target_micros=left,
                        expires_at=now
                        + spend_cap.hold_seconds(left, int(spend["hourly_burn_micros"] or 0)),
                        now=now,
                    )
                except Exception as exc:
                    log.warning("Spend-cap hold upkeep skipped job=%s: %s", job_id, exc)
            conn.commit()

        for job_id, spent, cap in over:
            result = self.stop_instance(job_id, reason="spend_cap_reached")
            if result.get("stopped"):
                stopped += 1
                log.warning(
                    "Stopped job %s at its spending limit (spent=%d cap=%d micros)",
                    job_id,
                    spent,
                    cap,
                )
            else:
                log.warning("Spend-cap stop failed job=%s reason=%s", job_id, result.get("reason"))
        if stopped:
            log.info("ENFORCEMENT: Stopped %d jobs at their spending limit", stopped)
        return stopped

    def _fit_job_holds(
        self,
        conn,
        job_id: str,
        owner: str,
        *,
        target_micros: int,
        expires_at: float,
        now: float,
    ) -> None:
        """Shrink a job's live holds to ``target_micros`` and keep them until ``expires_at``.

        Oldest first, so the launch hold goes before an extension's. Never
        grows a hold: that would need a funds check, and the limit is enforced
        by stopping the instance whatever is held.
        """
        rows = conn.execute(
            """SELECT hold_id, amount_micros FROM wallet_holds
                WHERE job_id = %s AND customer_id = %s AND status = 'held' AND expires_at > %s
                ORDER BY created_at, hold_id FOR UPDATE""",
            (job_id, owner, now),
        ).fetchall()
        holds = [
            (
                str(r["hold_id"] if isinstance(r, dict) else r[0]),
                int((r["amount_micros"] if isinstance(r, dict) else r[1]) or 0),
            )
            for r in rows or []
        ]
        excess = sum(amount for _, amount in holds) - max(0, int(target_micros))
        for hold_id, amount in holds:
            if excess <= 0:
                break
            cut = min(amount, excess)
            if cut == amount:
                conn.execute(
                    """UPDATE wallet_holds SET status = 'released', released_at = %s,
                              updated_at = %s
                        WHERE hold_id = %s::uuid AND status = 'held'""",
                    (now, now, hold_id),
                )
            else:
                conn.execute(
                    """UPDATE wallet_holds SET amount_micros = amount_micros - %s, updated_at = %s
                        WHERE hold_id = %s::uuid AND status = 'held'""",
                    (cut, now, hold_id),
                )
            excess -= cut
        conn.execute(
            """UPDATE wallet_holds SET expires_at = GREATEST(expires_at, %s), updated_at = %s
                WHERE job_id = %s AND customer_id = %s AND status = 'held' AND expires_at > %s""",
            (expires_at, now, job_id, owner, now),
        )

    def credit_spend_cap_overshoot(self, *, since_seconds: float = 2 * 86400) -> int:
        """Give back any GPU charge past an instance's spending limit.

        The control loop stops an instance a minute of its burn before the
        limit, but billing runs until the host confirms the stop, and charges
        must equal the host's meter or provider settlement refuses the job. So
        the charge is never trimmed. A host slower than the margin can carry a
        job past its limit, and Xcelsior pays that difference instead of the
        person who approved the limit: a refund to the wallet, linked to the
        job, so what the person paid never exceeds what they approved.

        Idempotent: the key is the job and its total overshoot so far, so a
        repeat credits nothing and a later overshoot credits only the new part.
        Runs after each billing cycle, over jobs charged in the last two days.
        Returns the number of credits made.
        """
        from db import _get_pg_pool
        from psycopg.rows import dict_row
        from control_plane.launch import spend_cap

        since = time.time() - float(since_seconds)
        credits = 0
        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            rows = conn.execute(
                """SELECT j.job_id, j.spec, bc.customer_id,
                          COALESCE(SUM(bc.amount_micros), 0)::bigint AS charged
                     FROM billing_cycles bc JOIN jobs j ON j.job_id = bc.job_id
                    WHERE bc.resource_type = 'gpu' AND bc.status = 'charged'
                      AND j.spec->'launch_spec'->>'max_spend_micros' IS NOT NULL
                      AND bc.job_id IN (SELECT job_id FROM billing_cycles
                                         WHERE resource_type = 'gpu' AND status = 'charged'
                                           AND created_at > %s)
                    GROUP BY j.job_id, j.spec, bc.customer_id""",
                (since,),
            ).fetchall()
            extensions = spend_cap.extensions_by_job(conn, [str(r["job_id"]) for r in rows])
            owed: list[tuple[str, str, int, int]] = []
            for row in rows:
                job_id = str(row["job_id"])
                launch_cap = spend_cap.launch_cap_of(row["spec"])
                if not launch_cap:
                    continue
                overshoot = int(row["charged"]) - (launch_cap + extensions.get(job_id, 0))
                if overshoot <= 0:
                    continue
                credited = conn.execute(
                    """SELECT COALESCE(SUM(amount_micros), 0)::bigint AS credited
                         FROM wallet_transactions
                        WHERE job_id = %s AND tx_type = 'refund' AND idempotency_key LIKE %s""",
                    (job_id, f"spend-cap:{job_id}:%"),
                ).fetchone()
                due = overshoot - int((credited or {}).get("credited") or 0)
                if due > 0:
                    owed.append((job_id, str(row["customer_id"]), due, overshoot))
            conn.commit()
        for job_id, customer_id, due, overshoot in owed:
            try:
                credit = self.refund_micros(
                    customer_id,
                    due,
                    description=(
                        f"Spending limit: GPU time past the limit you approved for {job_id}, "
                        "paid by Xcelsior"
                    ),
                    idempotency_key=f"spend-cap:{job_id}:{overshoot}",
                    job_id=job_id,
                )
                if not credit.get("dedup"):
                    credits += 1
                    log.warning("Credited %d micros past the spending limit of job %s", due, job_id)
            except Exception as exc:
                log.error("Spend-cap credit failed job=%s: %s", job_id, exc)
        return credits

    # ── Time-to-Zero Depletion Projection ─────────────────────────────

    def time_to_zero(self, customer_id: str) -> dict:
        """Compute real-time balance depletion projection.

        Per Phase 1.3: `balance_cad / current_burn_rate_per_second`
        Returns seconds until zero, burn rate, and alert thresholds.
        """
        from db import _get_pg_pool
        from psycopg.rows import dict_row

        wallet = self.get_wallet(customer_id)
        balance = wallet["balance_cad"]

        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            running = conn.execute(
                """SELECT j.job_id,j.spec,j.spec_hash,a.spec_hash AS attempt_hash,
                          a.host_id,a.placement_explanation->'billing_snapshot' AS quote
                   FROM jobs j LEFT JOIN job_attempts a ON a.attempt_id=j.active_attempt_id
                   WHERE COALESCE(j.spec->>'owner_id',j.spec->>'owner')=%s
                     AND j.status='running' AND j.history_disposition IS NULL""",
                (customer_id,),
            ).fetchall()

        from control_plane.attempt_billing import bound_billing_inputs

        burn_per_hour = 0.0
        instance_burns = []
        unpriced = 0
        for job in running:
            try:
                admitted, host = bound_billing_inputs(
                    job["spec"],
                    job["spec_hash"],
                    job["attempt_hash"],
                    job["quote"],
                    job["host_id"],
                )
                rate, _ = resolve_compute_rate_cad(admitted, host)
            except (TypeError, ValueError, KeyError):
                unpriced += 1
                continue
            burn_per_hour += rate
            instance_burns.append(
                {
                    "job_id": job["job_id"],
                    "gpu_model": admitted.get("gpu_model", ""),
                    "rate_per_hour": rate,
                }
            )

        burn_per_second = burn_per_hour / 3600 if burn_per_hour > 0 else 0
        seconds_to_zero = balance / burn_per_second if burn_per_second > 0 else float("inf")

        # Alert thresholds
        # A partial burn gives only an upper bound on remaining time. It
        # cannot clear a warning. Zero balance is known independently of rates.
        alert_30min = balance <= 0 or unpriced > 0 or seconds_to_zero <= 1800
        alert_5min = balance <= 0 or unpriced > 0 or seconds_to_zero <= 300
        alert_depleted = balance <= 0

        return {
            "customer_id": customer_id,
            "balance_cad": balance,
            "burn_rate_per_hour": round(burn_per_hour, 4),
            "burn_rate_per_second": round(burn_per_second, 6),
            "seconds_to_zero": (
                round(seconds_to_zero, 1)
                if seconds_to_zero != float("inf") and not unpriced
                else None
            ),
            "running_instances": len(running),
            "estimate_complete": unpriced == 0,
            "unpriced_running_instances": unpriced,
            "instance_burns": instance_burns,
            "alert_estimate_unavailable": unpriced > 0,
            "alert_30min": alert_30min,
            "alert_5min": alert_5min,
            "alert_depleted": alert_depleted,
        }


# ── Singleton ─────────────────────────────────────────────────────────

_billing_engine: Optional[BillingEngine] = None


def get_billing_engine() -> BillingEngine:
    global _billing_engine
    if _billing_engine is None:
        _billing_engine = BillingEngine()
    return _billing_engine
