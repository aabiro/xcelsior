"""Exact, PostgreSQL-authoritative provider settlement primitives.

The public payout APIs identify a job and a rail; they never supply money.
Eligibility is reconstructed under a job row lock from:

* ``ledger_transactions.amount_micros`` — exact amount actually charged;
* ``usage_meters.total_cost_micros`` — terminal usage evidence (for a
  serverless worker, the slices its biller charged; see
  ``control_plane.attempt_billing.sync_serverless_meter``);
* for a serverless worker, the biller's record that its last slice is settled;
* ``jobs`` / ``hosts`` — terminal state and normalized provider ownership; and
* ``job_attempts`` / ``usage_meters`` — the exact host, frozen host rate,
  payout top-up, and billable GPU-seconds for each provider earning; and
* ``provider_accounts`` — payout currency and tax province.

The resulting row in ``payout_splits`` is the single cross-rail authority for
the job.  External calls happen only after a durable leased claim is committed.
"""

from __future__ import annotations

import os
import re
import time
import uuid
from dataclasses import asdict, dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Iterable

from money import CURRENCY, MICROS_PER_CAD, micros_to_cad

MICROS_PER_CENT = MICROS_PER_CAD // 100
_ALLOWED_RAILS = {"stripe", "paypal", "wise"}
_CLAIMABLE_RAILS = {"stripe", "paypal"}
_ELIGIBLE_JOB_STATUSES = {"completed", "terminated"}
_ELIGIBLE_JOB_PHASES = {"succeeded"}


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


class SettlementConflict(SettlementError):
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


def split_source_micros(
    source_total_micros: int,
    *,
    cut_bps: int | None = None,
    tax_bps: int = 0,
) -> ExactSettlementSplit:
    """Create a deterministic, zero-residual settlement split at one cut.

    The cut is the take rate (:func:`platform_cut_bps`) unless ``cut_bps`` names
    one, and the split stores it, so a later change of the rate never rewrites
    a split already written. Stripe and PayPal settle CAD in cents. The paid
    source stays preserved in micro-CAD, while the rail total is rounded
    half-up once to a cent. The explicit adjustment makes that boundary
    auditable. Platform commission is rounded once to cents and the provider
    receives the exact residual, so:

    ``provider_share_micros + platform_share_micros == total_micros``.
    """

    source = int(source_total_micros)
    if source <= 0:
        raise ValueError("source_total_micros must be positive")
    cut = platform_cut_bps() if cut_bps is None else int(cut_bps)
    tax = int(tax_bps)
    if not 0 <= cut <= 10_000:
        raise ValueError("cut_bps must be between 0 and 10000")
    if not 0 <= tax <= 10_000:
        raise ValueError("tax_bps must be between 0 and 10000")

    total_cents = _half_up_div(source, MICROS_PER_CENT)
    if total_cents <= 0:
        raise ValueError("source amount is below the minimum payable rail unit")
    platform_cents = _half_up_div(total_cents * cut, 10_000)
    provider_cents = total_cents - platform_cents
    tax_cents = _half_up_div(total_cents * tax, 10_000)

    total = total_cents * MICROS_PER_CENT
    return ExactSettlementSplit(
        source_total_micros=source,
        total_micros=total,
        provider_share_micros=provider_cents * MICROS_PER_CENT,
        platform_share_micros=platform_cents * MICROS_PER_CENT,
        gst_hst_micros=tax_cents * MICROS_PER_CENT,
        rounding_adjustment_micros=total - source,
        platform_cut_bps=cut,
        tax_rate_bps=tax,
    )


def payout_attempts(conn, *, job_id: str, job_host_id: str) -> list[dict]:
    """Return each terminal meter's source, provider and frozen payout terms.

    A legacy meter without an attempt id is only attributable to the job's
    recorded host. An attempt-bound meter must match its attempt's host. This
    keeps relaunches on different hosts from being paid to the job's latest
    host. Historical attempts have no frozen host rate; callers use the
    explicit legacy charge-split fallback for those rows.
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
    earning_cents = _half_up_div(earning, MICROS_PER_CENT)
    if earning_cents <= 0:
        raise ValueError("provider payout is below the minimum payable rail unit")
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


def _validate_existing(
    row: dict,
    *,
    provider_id: str,
    rail: str,
    expected_customer_id: str | None,
) -> dict:
    if str(row.get("provider_id") or "") != provider_id:
        raise SettlementConflict(
            "provider_mismatch",
            "The job is already bound to a different provider settlement",
        )
    if str(row.get("payment_rail") or "") == "balance" and rail != "balance":
        raise SettlementConflict(
            "earnings_in_balance",
            "This job's earnings are in the provider's balance: withdraw them "
            "from the earnings page",
        )
    if str(row.get("payment_rail") or "") != rail:
        raise SettlementConflict(
            "rail_already_selected",
            f"The job is already bound to the {row.get('payment_rail')} payout rail",
        )
    customer_id = str(row.get("customer_id") or "")
    if expected_customer_id and customer_id != expected_customer_id:
        raise SettlementNotFound("No eligible settlement exists for this customer")
    return row


def get_settlement(
    conn,
    *,
    job_id: str,
    provider_id: str | None = None,
    rail: str | None = None,
    expected_customer_id: str | None = None,
) -> dict | None:
    # Attempt-attributed balance accruals key their splits
    # ``provider-job:<id>:attempt:<attempt>``; a per-job settlement must see
    # them, or it would pay usage the balance already holds. The exact key
    # sorts first, so an existing per-job row wins over an accrual row.
    row = conn.execute(
        """
        SELECT * FROM payout_splits
         WHERE settlement_key = %s OR starts_with(settlement_key, %s)
         ORDER BY settlement_key = %s DESC
         LIMIT 1
        """,
        (
            settlement_key(job_id),
            settlement_key(job_id) + ":attempt:",
            settlement_key(job_id),
        ),
    ).fetchone()
    if row is None:
        return None
    result = _as_dict(row)
    if result.get("attempt_id") is not None:
        # The column is a uuid; every other reader of a split names the
        # attempt as text, as payout_attempts does.
        result["attempt_id"] = str(result["attempt_id"])
    if provider_id is not None and rail is not None:
        return _validate_existing(
            result,
            provider_id=provider_id,
            rail=rail,
            expected_customer_id=expected_customer_id,
        )
    return result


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
    Shared by the per-job settlement and the balance accrual
    (``billing/provider_payouts.py``), so both pay on the same evidence.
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


def prepare_settlement(
    conn,
    *,
    job_id: str,
    provider_id: str,
    rail: str,
    expected_customer_id: str | None = None,
    cut_bps: int | None = None,
) -> dict:
    """Create or return one exact cross-rail settlement under a job lock.

    Internal only: no provider route reaches it (``POST
    /api/providers/{id}/payout`` answers 410, and provider money leaves through
    the balance and its withdrawals, ``billing/provider_payouts.py``). It pays
    only what the balance accrual would pay: a job the accrual holds (the
    provider's own) or refuses (credit no payment stood behind, Xcelsior's own
    work) raises ``SettlementNotEligible`` with the accrual's reason, through
    the same decision (``provider_payouts.payout_decision``).

    A single attempt is represented by one settlement row. Its provider share
    comes from the attempt's frozen host rate and top-up; an old attempt with
    no host snapshot uses the historical customer-charge split. Jobs with
    multiple attempt/provider rows accrue through the provider balance path,
    which can represent each provider independently.
    """

    job_id = str(job_id or "").strip()
    provider_id = str(provider_id or "").strip()
    rail = str(rail or "").strip().lower()
    if not job_id or not provider_id:
        raise SettlementNotEligible("invalid_identity", "job_id and provider_id are required")
    if rail not in _ALLOWED_RAILS:
        raise SettlementNotEligible(
            "unsupported_rail", "payment rail must be stripe, paypal or wise"
        )

    authority = conn.execute(
        """
        SELECT j.job_id, j.status AS job_status, j.phase AS job_phase,
               j.host_id, j.owner_id, j.spec->>'job_type' AS job_type,
               NULLIF(j.owner_id, '') AS job_owner,
               h.provider_id AS host_provider_id,
               pa.default_currency, pa.province
          FROM jobs j
          JOIN hosts h ON h.host_id = j.host_id
          JOIN provider_accounts pa ON pa.provider_id = h.provider_id
         WHERE j.job_id = %s
         FOR UPDATE OF j
        """,
        (job_id,),
    ).fetchone()
    if authority is None:
        raise SettlementNotFound("Job, host, or provider settlement authority was not found")
    auth = _as_dict(authority)

    existing = get_settlement(
        conn,
        job_id=job_id,
        provider_id=provider_id,
        rail=rail,
        expected_customer_id=expected_customer_id,
    )
    if existing is not None:
        return existing

    authoritative_provider = str(auth.get("host_provider_id") or "")
    if authoritative_provider != provider_id:
        # Return not-found rather than revealing another provider's earning.
        raise SettlementNotFound("No eligible settlement exists for this provider")

    status = str(auth.get("job_status") or "").lower()
    phase = str(auth.get("job_phase") or "").lower()
    if status not in _ELIGIBLE_JOB_STATUSES and phase not in _ELIGIBLE_JOB_PHASES:
        raise SettlementNotEligible(
            "job_not_terminal",
            "Provider settlement is available only after authoritative terminal completion",
        )

    currency = str(auth.get("default_currency") or "").upper()
    if currency != CURRENCY:
        raise SettlementNotEligible(
            "unsupported_currency",
            "Provider settlement currently requires a PostgreSQL currency of CAD",
        )

    customer_id, charged_micros = reconciled_charge(
        conn, job_id=job_id, auth=auth, expected_customer_id=expected_customer_id
    )

    attempts = payout_attempts(conn, job_id=job_id, job_host_id=str(auth.get("host_id") or ""))
    if len(attempts) != 1 or attempts[0]["provider_id"] != provider_id:
        raise SettlementNotEligible(
            "multiple_provider_attempts",
            "This settlement rail cannot combine multiple attempts or providers; "
            "use provider balance accrual",
        )
    # Imported here: provider_payouts imports this module.
    from provider_payouts import refuse_unpayable

    refuse_unpayable(conn, customer_id=customer_id, provider_id=provider_id, job_id=job_id)
    attempt = attempts[0]
    tax_bps, _description = tax_rate_bps_for_province(attempt["province"])
    if attempt["payout_exact_micros"] is None:
        if _half_up_div(charged_micros, MICROS_PER_CENT) <= 0:
            # split_source_micros raises ValueError for this, which reached
            # the payout route as a 500 (2026-12-08, a $0.0008 launch-canary
            # job). A historical attempt pays only out of its charge, so a
            # sub-cent charge leaves nothing payable on this path either.
            raise SettlementNotEligible(
                "below_minimum_unit",
                "The job's charge is under one cent, which no payout rail can pay",
            )
        cut = platform_cut_bps() if cut_bps is None else int(cut_bps)
        earning = split_source_micros(charged_micros, cut_bps=cut).provider_share_micros
    else:
        cut = int(attempt["take_rate_bp"])
        earning = (
            int(
                (attempt["payout_exact_micros"] / Decimal(MICROS_PER_CENT)).quantize(
                    Decimal("1"), rounding=ROUND_HALF_UP
                )
            )
            * MICROS_PER_CENT
        )
    if _half_up_div(earning, MICROS_PER_CENT) <= 0:
        # The payable minimum is the host's earning, not the customer's
        # charge: a platform-subsidised rental can charge under a cent
        # while its host is owed dollars, and a charge with no earning
        # behind it pays nothing.
        raise SettlementNotEligible(
            "below_minimum_unit",
            "The host's earning is under one cent, which no payout rail can pay",
        )
    exact = payout_split_from_earnings(
        charged_micros,
        earning,
        cut_bps=cut,
        tax_bps=tax_bps,
    )
    values = exact.to_dict()
    now = time.time()
    conn.execute(
        """
        INSERT INTO payout_splits (
            job_id, provider_id, customer_id, tenant_id, currency,
            attempt_id,
            source_total_micros, total_micros, provider_share_micros,
            platform_share_micros, gst_hst_micros, rounding_adjustment_micros,
            platform_subsidy_micros, platform_cut_bps, tax_rate_bps,
            stripe_transfer_id, paypal_capture_id, paypal_order_id,
            payment_rail, settlement_status, settlement_error,
            settlement_key, rail_idempotency_key,
            attempt_count, created_at, updated_at, legacy_imported
        )
        VALUES (
            %(job_id)s, %(provider_id)s, %(customer_id)s,
            %(customer_id)s, %(currency)s,
            %(attempt_id)s,
            %(source_total_micros)s, %(total_micros)s,
            %(provider_share_micros)s, %(platform_share_micros)s,
            %(gst_hst_micros)s, %(rounding_adjustment_micros)s,
            %(platform_subsidy_micros)s, %(platform_cut_bps)s, %(tax_rate_bps)s,
            '', '', '', %(payment_rail)s, 'queued', '',
            %(settlement_key)s, %(rail_idempotency_key)s,
            0, clock_timestamp(), clock_timestamp(), FALSE
        )
        ON CONFLICT (settlement_key) WHERE settlement_key IS NOT NULL DO NOTHING
        """,
        {
            "job_id": job_id,
            "provider_id": provider_id,
            "customer_id": customer_id,
            "currency": currency,
            "attempt_id": attempt["attempt_id"],
            "total_cad": micros_to_cad(values["total_micros"]),
            "provider_share_cad": micros_to_cad(values["provider_share_micros"]),
            "platform_share_cad": micros_to_cad(values["platform_share_micros"]),
            "gst_hst_cad": micros_to_cad(values["gst_hst_micros"]),
            **values,
            "payment_rail": rail,
            "settlement_key": settlement_key(job_id),
            "rail_idempotency_key": rail_idempotency_key(job_id),
            "created_at": now,
        },
    )
    created = get_settlement(
        conn,
        job_id=job_id,
        provider_id=provider_id,
        rail=rail,
        expected_customer_id=expected_customer_id,
    )
    if created is None:
        raise SettlementConflict(
            "settlement_create_race",
            "The provider settlement could not be read after creation",
        )
    return created


def claim_settlements(
    conn,
    *,
    rail: str,
    owner: str,
    limit: int = 100,
    lease_seconds: int = 300,
    job_id: str | None = None,
    allowed_statuses: Iterable[str] = ("pending", "queued", "failed"),
) -> list[dict]:
    """Atomically claim settlement rows with ``FOR UPDATE SKIP LOCKED``.

    Wise rows are never claimed one at a time: they are added up into one
    transfer per provider by ``wise_payouts.batch_queued_settlements``, which
    takes its own row locks. A per-job claim of a Wise row would let a lease
    expire under a transfer that is already on its way.
    """

    rail = str(rail).lower()
    if rail not in _CLAIMABLE_RAILS:
        raise ValueError("unsupported settlement rail")
    safe_limit = max(1, min(int(limit), 500))
    safe_lease = max(30, min(int(lease_seconds), 3600))
    statuses = [str(value) for value in allowed_statuses]
    if not statuses:
        return []
    token = str(uuid.uuid4())
    rows = conn.execute(
        """
        WITH candidates AS (
            SELECT id
              FROM payout_splits
             WHERE settlement_key IS NOT NULL
               AND payment_rail = %(rail)s
               AND (
                   settlement_status = ANY(%(statuses)s)
                   OR (
                       settlement_status = 'processing'
                       AND (
                           claim_expires_at IS NULL
                           OR claim_expires_at < clock_timestamp()
                       )
                   )
               )
               AND (%(job_id)s::text IS NULL OR job_id = %(job_id)s::text)
               AND (next_attempt_at IS NULL OR next_attempt_at <= clock_timestamp())
               AND (claim_expires_at IS NULL OR claim_expires_at < clock_timestamp())
               AND CASE
                       WHEN payment_rail = 'stripe'
                           THEN COALESCE(stripe_transfer_id, '') = ''
                       ELSE COALESCE(paypal_capture_id, '') = ''
                   END
             ORDER BY created_at ASC, id ASC
             FOR UPDATE SKIP LOCKED
             LIMIT %(limit)s
        )
        UPDATE payout_splits ps
           SET settlement_status = 'processing',
               claim_owner = %(owner)s,
               claim_token = %(token)s,
               claim_expires_at =
                   clock_timestamp() + make_interval(secs => %(lease_seconds)s),
               attempt_count = attempt_count + 1,
               updated_at = clock_timestamp()
          FROM candidates
         WHERE ps.id = candidates.id
        RETURNING ps.*
        """,
        {
            "rail": rail,
            "statuses": statuses,
            "job_id": job_id,
            "limit": safe_limit,
            "owner": str(owner),
            "token": token,
            "lease_seconds": safe_lease,
        },
    ).fetchall()
    return [_as_dict(row) for row in rows]


def mark_settlement_paid(
    conn,
    *,
    settlement_id: int,
    claim_token: str,
    stripe_transfer_id: str = "",
    paypal_capture_id: str = "",
) -> dict:
    """Fence completion on the durable claim token."""

    row = conn.execute(
        """
        UPDATE payout_splits
           SET settlement_status = 'paid',
               settlement_error = '',
               stripe_transfer_id = CASE
                   WHEN %(stripe_transfer_id)s <> '' THEN %(stripe_transfer_id)s
                   ELSE stripe_transfer_id
               END,
               paypal_capture_id = CASE
                   WHEN %(paypal_capture_id)s <> '' THEN %(paypal_capture_id)s
                   ELSE paypal_capture_id
               END,
               settled_at = clock_timestamp(),
               claim_owner = NULL,
               claim_token = NULL,
               claim_expires_at = NULL,
               next_attempt_at = NULL,
               updated_at = clock_timestamp()
         WHERE id = %(settlement_id)s
           AND claim_token = %(claim_token)s
           AND settlement_status = 'processing'
        RETURNING *
        """,
        {
            "settlement_id": int(settlement_id),
            "claim_token": claim_token,
            "stripe_transfer_id": stripe_transfer_id,
            "paypal_capture_id": paypal_capture_id,
        },
    ).fetchone()
    if row is None:
        raise SettlementConflict(
            "claim_lost",
            "Settlement claim expired or was replaced before completion",
        )
    return _as_dict(row)


def mark_awaiting_paypal_capture(
    conn,
    *,
    settlement_id: int,
    claim_token: str,
    paypal_order_id: str,
) -> dict:
    row = conn.execute(
        """
        UPDATE payout_splits
           SET settlement_status = 'awaiting_capture',
               settlement_error = '',
               paypal_order_id = %(paypal_order_id)s,
               claim_owner = NULL,
               claim_token = NULL,
               claim_expires_at = NULL,
               next_attempt_at = NULL,
               updated_at = clock_timestamp()
         WHERE id = %(settlement_id)s
           AND claim_token = %(claim_token)s
           AND settlement_status = 'processing'
        RETURNING *
        """,
        {
            "settlement_id": int(settlement_id),
            "claim_token": claim_token,
            "paypal_order_id": paypal_order_id,
        },
    ).fetchone()
    if row is None:
        raise SettlementConflict(
            "claim_lost",
            "Settlement claim expired or was replaced before PayPal order persistence",
        )
    return _as_dict(row)


def mark_settlement_retry(
    conn,
    *,
    settlement_id: int,
    claim_token: str,
    error: str,
    retry_status: str = "queued",
) -> bool:
    if retry_status not in {"queued", "failed", "awaiting_capture", "manual_review"}:
        raise ValueError("unsupported retry status")
    row = conn.execute(
        """
        UPDATE payout_splits
           SET settlement_status = %(retry_status)s,
               settlement_error = %(error)s,
               next_attempt_at =
                   clock_timestamp()
                   + make_interval(
                       secs => LEAST(3600, GREATEST(30, 30 * attempt_count))
                     ),
               claim_owner = NULL,
               claim_token = NULL,
               claim_expires_at = NULL,
               updated_at = clock_timestamp()
         WHERE id = %(settlement_id)s
           AND claim_token = %(claim_token)s
           AND settlement_status = 'processing'
        RETURNING id
        """,
        {
            "settlement_id": int(settlement_id),
            "claim_token": claim_token,
            "error": str(error)[:500],
            "retry_status": retry_status,
        },
    ).fetchone()
    return row is not None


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
