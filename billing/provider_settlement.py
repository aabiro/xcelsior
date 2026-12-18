"""The evidence a host's earning is accrued from, and the split it is written as.

The balance accrual (``billing/provider_payouts.py``) is the only caller: a
host's money reaches its balance from there and leaves by withdrawal, kept in
the platform ledger (``billing/platform_ledger.py``). The per-job settlement
that once paid one job at a time on Stripe, PayPal or Wise is deleted (Phase 6).
No caller supplies money; the earning is reconstructed under a job row lock
from:

* ``ledger_transactions.amount_micros`` — exact amount actually charged;
* ``usage_meters.total_cost_micros`` — terminal usage evidence (for a
  serverless worker, the slices its biller charged; see
  ``control_plane.attempt_billing.sync_serverless_meter``);
* for a serverless worker, the biller's record that its last slice is settled;
* ``jobs`` / ``hosts`` — terminal state and normalized provider ownership; and
* ``job_attempts`` / ``usage_meters`` — the exact host, frozen host rate,
  payout top-up, and billable GPU-seconds for each provider earning; and
* ``provider_accounts`` — payout currency and tax province.

The earning is the attempt's frozen host rate and top-up times its billable
GPU-seconds (:func:`payout_attempts`), rounded down to the cent by the accrual;
:func:`payout_split_from_earnings` writes it against what the renter paid.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from money import MICROS_PER_CAD, micros_to_cad

MICROS_PER_CENT = MICROS_PER_CAD // 100


class SettlementError(RuntimeError):
    """Base error carrying a stable API-safe reason."""

    def __init__(self, reason: str, message: str, *, status_code: int = 409):
        super().__init__(message)
        self.reason = reason
        self.status_code = status_code


class SettlementNotFound(SettlementError):
    def __init__(self, message: str = "Settlement source not found"):
        super().__init__("not_found", message, status_code=404)


class SettlementNotEligible(SettlementError):
    def __init__(self, reason: str, message: str):
        super().__init__(reason, message, status_code=409)


@dataclass(frozen=True)
class ExactSettlementSplit:
    """Cent-payable rail split represented in integer micro-CAD."""

    source_total_micros: int
    total_micros: int
    provider_share_micros: int
    platform_share_micros: int
    gst_hst_micros: int
    rounding_adjustment_micros: int
    platform_cut_bps: int
    tax_rate_bps: int
    platform_subsidy_micros: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def _half_up_div(numerator: int, denominator: int) -> int:
    if numerator < 0 or denominator <= 0:
        raise ValueError("settlement division requires non-negative numerator")
    return (numerator + denominator // 2) // denominator


#: The cut as a plain decimal fraction: ``0``, ``0.20``, ``.2``. No sign,
#: exponent, percent or whole number, so a value can mean only one thing.
_CUT_FRACTION = re.compile(r"0(\.\d+)?|0?\.\d+")
#: The take rate: 20% of every rental, one rate for every host, so a host keeps
#: 80% (definitive billing rules, "Hosts: floors and the take rate").
_DEFAULT_CUT = "0.20"


def platform_cut_bps(raw: str | Decimal | None = None) -> int:
    """The configured take rate (``XCELSIOR_PLATFORM_CUT``) in integer basis points.

    Only a finite decimal fraction from 0 up to, not including, 1 is accepted:
    ``0.20`` is 20%. Anything else raises ``ValueError``. "1", "1.0" and "1e2"
    were once all read as a 100% cut (a whole number counted as a percent), and
    "NaN" raised a decimal error from deep inside a payout. An unset or blank
    variable is the default, 0.20. ``control_plane.startup_validation`` checks
    the value when the API starts, so a bad one refuses the boot instead.
    """

    if raw is None:
        raw = os.environ.get("XCELSIOR_PLATFORM_CUT", "").strip() or _DEFAULT_CUT
    if isinstance(raw, Decimal):
        decimal = raw
    elif isinstance(raw, str) and _CUT_FRACTION.fullmatch(raw.strip()):
        decimal = Decimal(raw.strip())
    else:
        decimal = None
    if decimal is None or not decimal.is_finite() or not Decimal(0) <= decimal < Decimal(1):
        raise ValueError(
            "XCELSIOR_PLATFORM_CUT must be a decimal fraction from 0 up to, not including, "
            f"1 (0.20 is a 20% cut); got {raw!r}"
        )
    return int((decimal * Decimal(10_000)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def host_share_bps() -> int:
    """What every host keeps of every rental, in basis points: all but the take rate.

    The same for every host at every ladder tier, from the first rental. The
    one reader of what a host keeps: the listing, the profile, the ladder's
    steps and the copy in ``core/provider_expectations.py``.
    """

    return 10_000 - platform_cut_bps()


def tax_rate_bps_for_province(province: str) -> tuple[int, str]:
    """Return tax basis points and description using the billing tax table.

    ``get_tax_rate_for_province`` returns ``(rate, description)``.  Keeping the
    unpack here prevents the historic tuple-as-number payout failure.
    """

    from billing import get_tax_rate_for_province

    result = get_tax_rate_for_province(province)
    if isinstance(result, tuple):
        rate, description = result
    else:  # Compatibility with narrow test doubles; production returns a tuple.
        rate, description = result, ""
    bps = int((Decimal(str(rate)) * Decimal(10_000)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    if bps < 0 or bps > 10_000:
        raise ValueError("province tax rate is outside the supported range")
    return bps, str(description or "")


def payout_attempts(conn, *, job_id: str, job_host_id: str) -> list[dict]:
    """Return each terminal meter's source, provider and frozen payout terms.

    A legacy meter without an attempt id is only attributable to the job's
    recorded host. An attempt-bound meter must match its attempt's host. This
    keeps relaunches on different hosts from being paid to the job's latest
    host. An attempt from before rates were frozen has no host rate
    (``payout_exact_micros`` is None); the accrual earns nothing new on it.
    """

    rows = conn.execute(
        """
        SELECT m.attempt_id, m.host_id, h.provider_id,
               pa.default_currency, pa.province,
               COALESCE(SUM(m.total_cost_micros), 0)::bigint AS source_micros,
               COALESCE(SUM(m.gpu_seconds), 0)::float8 AS gpu_seconds,
               COALESCE(SUM(m.duration_sec), 0)::float8 AS duration_seconds,
               COUNT(*)::integer AS meter_rows,
               COUNT(*) FILTER (
                   WHERE m.completed_at IS NULL OR m.completed_at = 0
               )::integer AS open_meters,
               a.attempt_id AS matched_attempt_id,
               a.host_id AS attempt_host_id,
               a.billed_gpu_count, a.customer_rate_micros, a.list_rate_micros,
               a.host_rate_micros, a.payout_topup_micros, a.take_rate_bp
          FROM usage_meters m
          JOIN hosts h ON h.host_id = m.host_id
          JOIN provider_accounts pa ON pa.provider_id = h.provider_id
          LEFT JOIN job_attempts a
            ON a.attempt_id::text = m.attempt_id AND a.job_id = m.job_id
         WHERE m.job_id = %s
         GROUP BY m.attempt_id, m.host_id, h.provider_id, pa.default_currency, pa.province,
                  a.attempt_id, a.host_id,
                  a.billed_gpu_count, a.customer_rate_micros, a.list_rate_micros,
                  a.host_rate_micros, a.payout_topup_micros, a.take_rate_bp
         ORDER BY MIN(m.started_at), m.attempt_id, m.host_id
        """,
        (job_id,),
    ).fetchall()
    result = []
    for raw in rows:
        row = _as_dict(raw)
        attempt_id = row.get("attempt_id")
        host_id = str(row.get("host_id") or "")
        if attempt_id is not None:
            if (
                row.get("matched_attempt_id") is None
                or str(row.get("attempt_host_id") or "") != host_id
            ):
                raise SettlementNotEligible(
                    "attempt_meter_mismatch",
                    "Attempt usage does not match the host recorded by that attempt",
                )
        elif host_id != str(job_host_id or ""):
            raise SettlementNotEligible(
                "attempt_meter_mismatch",
                "Historical usage without an attempt id does not match the job's recorded host",
            )
        if int(row.get("open_meters") or 0):
            raise SettlementNotEligible(
                "open_usage_meter",
                "All attempt usage must be terminal before provider settlement",
            )

        host_rate = row.get("host_rate_micros")
        take = row.get("take_rate_bp")
        topup = row.get("payout_topup_micros")
        count = row.get("billed_gpu_count")
        frozen = host_rate is not None
        if frozen and (
            take is None
            or topup is None
            or count is None
            or int(count) < 1
            or int(host_rate) < 0
            or int(topup) < 0
            or not 0 <= int(take) < 10_000
        ):
            raise SettlementNotEligible(
                "invalid_attempt_payout_terms",
                "The attempt's frozen provider payout terms are incomplete",
            )
        if not frozen and any(value is not None for value in (take, topup)):
            raise SettlementNotEligible(
                "invalid_attempt_payout_terms",
                "The attempt's provider payout terms are incomplete",
            )
        seconds = Decimal(str(row.get("gpu_seconds") or 0))
        duration = Decimal(str(row.get("duration_seconds") or 0))
        if not seconds.is_finite() or seconds < 0 or not duration.is_finite() or duration < 0:
            raise SettlementNotEligible(
                "invalid_attempt_duration",
                "The attempt meter has no valid billable GPU duration",
            )
        exact_payout = None
        if frozen:
            billable_gpu_seconds = duration * int(count or 0)
            # Each meter row stores duration and GPU-seconds rounded to two
            # decimals independently, so the summed GPU-seconds can drift
            # from duration x count by up to half a hundredth per stored
            # value: the duration's rounding grows by the GPU count, and
            # the GPU-seconds carry their own rounding, per meter row.
            tolerance = Decimal("0.005") * (int(count or 0) + 1) * int(row.get("meter_rows") or 1)
            if (int(row.get("source_micros") or 0) > 0 and (duration <= 0 or seconds <= 0)) or abs(
                seconds - billable_gpu_seconds
            ) > tolerance:
                raise SettlementNotEligible(
                    "invalid_attempt_duration",
                    "The attempt's billable duration and GPU-seconds do not reconcile",
                )
            exact_payout = (
                Decimal(int(host_rate or 0) + int(topup or 0))
                * billable_gpu_seconds
                / Decimal(3600)
            )
        result.append(
            {
                "attempt_id": str(attempt_id) if attempt_id is not None else None,
                "host_id": host_id,
                "provider_id": str(row.get("provider_id") or ""),
                "default_currency": str(row.get("default_currency") or ""),
                "province": str(row.get("province") or ""),
                "source_micros": int(row.get("source_micros") or 0),
                "gpu_seconds": seconds,
                "host_rate_micros": int(host_rate or 0) if frozen else None,
                "payout_topup_micros": int(topup or 0) if frozen else None,
                "take_rate_bp": int(take or 0) if frozen else None,
                "payout_exact_micros": exact_payout,
            }
        )
    return result


def payout_split_from_earnings(
    source_total_micros: int,
    provider_earning_micros: int,
    *,
    cut_bps: int,
    tax_bps: int,
) -> ExactSettlementSplit:
    """Split customer proceeds and a platform-funded host shortfall safely.

    The provider's frozen earning can exceed the renter's charge. In that case
    the platform subsidy is explicit; it is not hidden in the rounding field
    or used to cap the host's payout.
    """

    source = int(source_total_micros)
    earning = int(provider_earning_micros)
    cut = int(cut_bps)
    tax = int(tax_bps)
    if source < 0 or earning < 0:
        raise ValueError("provider payout needs non-negative proceeds and earning")
    if not 0 <= cut <= 10_000 or not 0 <= tax <= 10_000:
        raise ValueError("cut_bps and tax_bps must be between 0 and 10000")
    customer_cents = _half_up_div(source, MICROS_PER_CENT)
    # The accrual passes whole cents (rounded down); a zero earning splits a
    # run's last charge that did not reach another cent for the host.
    earning_cents = _half_up_div(earning, MICROS_PER_CENT)
    total_cents = max(customer_cents, earning_cents)
    total = total_cents * MICROS_PER_CENT
    provider_share = earning_cents * MICROS_PER_CENT
    subsidy = max(0, provider_share - customer_cents * MICROS_PER_CENT)
    platform_share = total - provider_share
    tax_cents = _half_up_div(customer_cents * tax, 10_000)
    return ExactSettlementSplit(
        source_total_micros=source,
        total_micros=total,
        provider_share_micros=provider_share,
        platform_share_micros=platform_share,
        gst_hst_micros=tax_cents * MICROS_PER_CENT,
        rounding_adjustment_micros=total - source - subsidy,
        platform_cut_bps=(_half_up_div(platform_share * 10_000, total) if total else cut),
        tax_rate_bps=tax,
        platform_subsidy_micros=subsidy,
    )


def settlement_key(job_id: str) -> str:
    return f"provider-job:{job_id}"


def rail_idempotency_key(job_id: str) -> str:
    return f"provider-settlement:{job_id}"


def _as_dict(row: Any) -> dict:
    if row is None:
        return {}
    if isinstance(row, dict):
        return dict(row)
    try:
        return dict(row)
    except (TypeError, ValueError):
        raise TypeError("settlement queries require dict-like rows") from None


def reconciled_charge(
    conn,
    *,
    job_id: str,
    auth: dict,
    expected_customer_id: str | None = None,
    allow_attempt_hosts: bool = False,
) -> tuple[str, int]:
    """The job's one paying customer and the exact amount charged.

    Raises ``SettlementNotEligible`` unless the wallet charges, the terminal
    usage meters and the job's ownership all agree. ``auth`` is the job row
    locked by the caller, with ``job_type``, ``job_owner`` and ``host_id``.
    The balance accrual (``billing/provider_payouts.py``) pays on nothing
    less.
    """

    if auth.get("job_type") == "serverless_worker":
        from serverless.billing_authority import final_billing_recorded_sql

        workers = conn.execute(
            f"""
            SELECT {final_billing_recorded_sql("w", "e", "a")} AS billed
              FROM serverless_workers w
              JOIN serverless_endpoints e ON e.endpoint_id = w.endpoint_id
              LEFT JOIN job_attempts a ON a.attempt_id = w.attempt_id
             WHERE w.scheduler_job_id = %s
            """,
            (job_id,),
        ).fetchall()
        if not workers or not all(_as_dict(row).get("billed") for row in workers):
            # Its meter follows the slices charged so far, so it agrees with
            # the wallet before the last slice is billed too. Paying then
            # would leave that slice's share unpaid: one settlement per job.
            raise SettlementNotEligible(
                "billing_in_progress",
                "The serverless worker's last slice has not been billed yet",
            )

    charge_rows = conn.execute(
        """
        SELECT customer_id, -SUM(amount_micros)::bigint AS charged_micros
          FROM ledger_transactions
         WHERE job_id = %s
           AND tx_type = 'charge'
           AND amount_micros < 0
         GROUP BY customer_id
         ORDER BY customer_id
        """,
        (job_id,),
    ).fetchall()
    charges = [_as_dict(row) for row in charge_rows]
    if len(charges) != 1:
        reason = "no_paid_charge" if not charges else "multiple_charge_owners"
        raise SettlementNotEligible(
            reason,
            "The job does not have one reconciled, exact wallet charge owner",
        )
    customer_id = str(charges[0].get("customer_id") or "")
    charged_micros = int(charges[0].get("charged_micros") or 0)
    if charged_micros <= 0:
        raise SettlementNotEligible("no_paid_charge", "The job has no paid wallet charge")

    job_owner = str(auth.get("job_owner") or "")
    if job_owner and job_owner != customer_id:
        raise SettlementNotEligible(
            "customer_mismatch",
            "Job ownership and the exact wallet charge owner do not reconcile",
        )
    if expected_customer_id and expected_customer_id != customer_id:
        raise SettlementNotFound("No eligible settlement exists for this customer")

    meter = _as_dict(
        conn.execute(
            """
            SELECT COALESCE(SUM(total_cost_micros), 0)::bigint AS metered_micros,
                   COUNT(*)::integer AS meter_count,
                   COUNT(*) FILTER (WHERE completed_at IS NULL OR completed_at=0)::integer AS open_meter_count,
                   COUNT(DISTINCT host_id)::integer AS host_count,
                   MIN(host_id) AS meter_host_id,
                   COUNT(DISTINCT owner)::integer AS owner_count,
                   MIN(owner) AS meter_owner
              FROM usage_meters
             WHERE job_id = %s
            """,
            (job_id,),
        ).fetchone()
    )
    metered_micros = int(meter.get("metered_micros") or 0)
    if int(meter.get("open_meter_count") or 0):
        raise SettlementNotEligible(
            "open_usage_meter",
            "All attempt usage must be terminal before provider settlement",
        )
    if metered_micros <= 0:
        raise SettlementNotEligible(
            "no_terminal_meter",
            "The job has no positive exact terminal usage meter",
        )
    if allow_attempt_hosts:
        # A relaunch may legitimately run on another provider's host. Every
        # meter must still be tied to the exact attempt and host that produced
        # it; only legacy meters without attempt ids use jobs.host_id.
        if int(meter.get("meter_count") or 0):
            mismatches = conn.execute(
                """
                SELECT COUNT(*)::integer AS n
                  FROM usage_meters m
                  LEFT JOIN job_attempts a
                    ON a.attempt_id::text = m.attempt_id AND a.job_id = m.job_id
                 WHERE m.job_id = %s
                   AND (
                       (m.attempt_id IS NOT NULL AND
                           (a.attempt_id IS NULL OR a.host_id IS DISTINCT FROM m.host_id))
                       OR
                       (m.attempt_id IS NULL AND m.host_id IS DISTINCT FROM %s)
                   )
                """,
                (job_id, auth.get("host_id")),
            ).fetchone()
            if int(_as_dict(mismatches).get("n") or 0):
                raise SettlementNotEligible(
                    "meter_host_mismatch",
                    "Terminal meter host does not match its exact attempt",
                )
    elif int(meter.get("host_count") or 0) != 1 or str(meter.get("meter_host_id") or "") != str(
        auth.get("host_id") or ""
    ):
        raise SettlementNotEligible(
            "meter_host_mismatch",
            "Terminal meter host ownership is ambiguous",
        )
    if (
        int(meter.get("owner_count") or 0) != 1
        or str(meter.get("meter_owner") or "") != customer_id
    ):
        raise SettlementNotEligible(
            "meter_customer_mismatch",
            "Terminal meter and wallet customer do not reconcile",
        )
    if metered_micros != charged_micros:
        raise SettlementNotEligible(
            "billing_not_reconciled",
            "Exact terminal meter and paid wallet charge totals do not reconcile",
        )

    return customer_id, charged_micros


def settlement_response(row: dict) -> dict:
    """Stable public response without worker lease or fencing credentials."""

    public_fields = (
        "job_id",
        "provider_id",
        "currency",
        "source_total_micros",
        "total_micros",
        "provider_share_micros",
        "platform_share_micros",
        "gst_hst_micros",
        "rounding_adjustment_micros",
        "platform_cut_bps",
        "tax_rate_bps",
        "payment_rail",
        "settlement_status",
        "settlement_error",
        "stripe_transfer_id",
        "paypal_order_id",
        "paypal_capture_id",
        "wise_payout_id",
        "created_at",
        "updated_at",
        "settled_at",
    )
    result = {key: row.get(key) for key in public_fields if key in row}
    for micros_key, cad_key in (
        ("source_total_micros", "source_total_cad"),
        ("total_micros", "total_cad"),
        ("provider_share_micros", "provider_share_cad"),
        ("platform_share_micros", "platform_share_cad"),
        ("gst_hst_micros", "gst_hst_cad"),
    ):
        micros = result.get(micros_key)
        if micros is not None:
            result[cad_key] = micros_to_cad(int(micros))
    result["tax_rate"] = int(result.get("tax_rate_bps") or 0) / 10_000
    return result
