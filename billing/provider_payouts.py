"""Provider balance and withdrawals.

A provider's earnings collect in a balance and leave it by withdrawal, the way
a creator platform pays out (owner's decision, 2026-12-08). Before this, a
provider was paid one job at a time and only when something called the
per-job payout route; nothing did, so no provider was ever paid.

**Accrual.** :func:`accrue_earnings` writes each job's exact split to
``payout_splits`` on the rail ``balance`` once its usage is final and billed,
from the same evidence as the per-job settlement
(``provider_settlement.reconciled_charge``). A job that keeps billing after its
first accrual (an instance stopped, then started again) accrues the
difference, so a stopped instance pays for the time it ran. A failed job pays
the provider when the failure was the customer's (their image, their code).
When it was the host's, or it is unclear, the share is written as
``manual_review``: held, not withdrawable, until an admin pays or forfeits it.

Who paid decides what accrues (owner's decisions, 2026-12-08):

* Xcelsior's own jobs (a monitor's account, the admin key, an admin's or a
  verified xcelsior.ca account) on Xcelsior's own machines are not revenue:
  written ``superseded`` (``not_revenue:*``), never paid. On anyone else's
  machine Xcelsior pays that host like any renter.
* A renter's money counts, and so does credit Xcelsior grants on purpose (the
  $5 welcome bonus that needs a $5 card top-up first, an SLA credit, an
  admin's credit): Xcelsior covers it, because the host did the work. Credit
  given before that, with no payment behind it (the old $10 welcome bonus,
  "Account created", seeds), never pays a host: such a job is written
  ``not_revenue:free_credit`` (see :func:`_funded`).
* A provider renting their own machine is held for review: a stolen card
  spent on your own machine would otherwise come back out as a clean payout.

**Balance.** Queued balance rows, less any deduction a provider owes
(``provider_balance_adjustments``: a dispute, or a refund for a host's fault
after the money left).

**Withdrawal.** The provider presses Withdraw once the balance reaches the
minimum (``XCELSIOR_PAYOUT_MIN_CAD``, $20 by default, owner 2026-12-08; an admin may set one
provider's own, to test a real withdrawal end to end), or turns on automatic
withdrawals, made on the days the provider's ladder tier is paid (Mondays for
operator, Mondays and Thursdays for veteran, every day for elite and zenith;
``hosts/ladder.py``). One withdrawal takes the whole balance:

* The provider's first withdrawal waits seven days from when they first asked
  (``XCELSIOR_PAYOUT_FIRST_HOLD_DAYS``). Nothing else is held.
* One far above what the provider has withdrawn before (over the larger of
  ``XCELSIOR_PAYOUT_REVIEW_FLOOR_CAD`` and ``XCELSIOR_PAYOUT_REVIEW_MULTIPLE``
  times their largest paid withdrawal) waits for an admin.
* Stripe: one transfer to the connected account, under the withdrawal's own
  idempotency key, looked up by transfer group before any retry, so a lost
  answer cannot pay twice. Deductions are netted.
* Wise: the rows move to the rail ``wise`` and Wise's own batch, admin
  approval and transfer carry them (``billing/wise_payouts.py``). A Wise
  payout's amount is the sum of its rows, so a deduction cannot be netted
  there: a provider who owes one withdraws to Stripe, or support settles it.

No function here takes an amount from a caller except an admin's deduction.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import uuid
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from typing import Any, Callable

from money import MICROS_PER_CAD, micros_to_cad
from provider_settlement import (
    MICROS_PER_CENT,
    SettlementError,
    SettlementNotEligible,
    _half_up_div,
    rail_idempotency_key,
    reconciled_charge,
    settlement_key,
    split_charges,
    tax_rate_bps_for_province,
)

log = logging.getLogger("xcelsior.payouts")

METHODS = ("stripe", "wise")
OPEN_STATES = ("held", "review", "processing")
#: Job states that pay the provider for the time the job ran.
PAID_JOB_STATUSES = ("completed", "terminated", "stopped", "cancelled")
PAID_JOB_PHASES = ("succeeded",)
ADJUSTMENT_REASONS = ("dispute", "host_fault_refund", "correction")
#: Wallet deposits that are money actually received, by the idempotency key
#: each payment rail writes: Stripe's webhook (``billing/stripe_connect.py``),
#: PayPal (``api/routes/billing.py``), Bitcoin (``workers/scheduler.py``) and
#: Lightning (``workers/lightning.py``). Every other deposit was never paid
#: for: the old $10 welcome bonus, "Account created", demo and audit seeds.
PAID_DEPOSIT_KEY_PREFIXES = ("stripe:", "paypal-", "btc-deposit:", "ln-deposit:")
#: A credit (``BillingEngine.grant_credit``) is one Xcelsior chose to give,
#: and Xcelsior covers it, except a Stripe test-mode top-up: a monitor's test
#: money, written as a credit under the Stripe webhook's key.
TEST_MODE_CREDIT_KEY_PREFIX = "stripe:"
#: A verified address here is Xcelsior's own account (staff, demo, audit bots).
PLATFORM_EMAIL_DOMAIN = "xcelsior.ca"
#: Renters that are Xcelsior itself (see :func:`_customer_kind`).
OUR_KINDS = ("synthetic", "internal", "platform")
#: A Stripe transfer that fails is tried again after this long.
STRIPE_RETRY_SECONDS = 3600
#: How long one executor holds a withdrawal while it talks to Stripe.
STRIPE_LEASE_SECONDS = 600


class PayoutError(RuntimeError):
    """A refusal a provider or admin reads. ``reason`` is a stable code."""

    def __init__(self, reason: str, message: str, *, status_code: int = 400):
        super().__init__(message)
        self.reason = reason
        self.status_code = status_code


# ── Settings ─────────────────────────────────────────────────────────


def _env_cad_micros(name: str, default_cad: str) -> int:
    raw = os.environ.get(name, "").strip() or default_cad
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError(f"{name} must be an amount in CAD") from exc
    micros = int(value * MICROS_PER_CAD)
    if micros <= 0 or micros % MICROS_PER_CENT:
        raise ValueError(f"{name} must be a positive amount in whole cents")
    return micros


def default_minimum_micros() -> int:
    return _env_cad_micros("XCELSIOR_PAYOUT_MIN_CAD", "20")


def first_hold_seconds() -> int:
    days = Decimal(os.environ.get("XCELSIOR_PAYOUT_FIRST_HOLD_DAYS", "").strip() or "7")
    return max(0, int(days * 86_400))


def review_floor_micros() -> int:
    return _env_cad_micros("XCELSIOR_PAYOUT_REVIEW_FLOOR_CAD", "250")


def review_multiple() -> Decimal:
    value = Decimal(os.environ.get("XCELSIOR_PAYOUT_REVIEW_MULTIPLE", "").strip() or "3")
    return max(Decimal(1), value)


def cad(micros: int) -> str:
    return f"{Decimal(int(micros)) / MICROS_PER_CAD:.2f}"


# ── Database plumbing ────────────────────────────────────────────────


@contextmanager
def _conn():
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


# ── Accrual ──────────────────────────────────────────────────────────


def _failure_fault(conn, job: dict) -> str:
    """Whose fault a failed job was: ``customer``, ``host`` or ``unknown``.

    The job's last failed or lost attempt decides; a job that never reached
    an attempt is judged by the reason the scheduler recorded on it.
    """

    from failure_fault import classify_failure

    attempt = conn.execute(
        """
        SELECT failure_code, failure_details
          FROM job_attempts
         WHERE job_id = %s AND status IN ('failed', 'lost')
         ORDER BY attempt_number DESC
         LIMIT 1
        """,
        (job["job_id"],),
    ).fetchone()
    if attempt is not None:
        details = attempt.get("failure_details")
        return classify_failure(
            attempt.get("failure_code"), details if isinstance(details, dict) else {}
        )
    raw_payload = job.get("payload")
    payload: dict = raw_payload if isinstance(raw_payload, dict) else {}
    error = payload.get("error_message") or payload.get("failure_reason") or ""
    return classify_failure(payload.get("failure_code"), {"error": str(error)})


def _intro_window_end(host_ids: list[str]) -> float | None:
    """When the new-provider 0% fee window closes for these hosts; None when there is none.

    The earnings page promises it from the provider's first marketplace
    listing (``scheduler.PROVIDER_INTRO_FEE_DAYS``), so the split honours the
    same window, keyed by the provider's hosts. A charge made before this
    moment takes no cut.
    """

    try:
        from scheduler import PROVIDER_INTRO_FEE_DAYS, load_marketplace
    except Exception:  # pragma: no cover - the scheduler ships with the API
        return None
    if PROVIDER_INTRO_FEE_DAYS <= 0 or not host_ids:
        return None
    wanted = set(host_ids)
    try:
        listed = [
            float(listing.get("listed_at") or 0)
            for listing in load_marketplace()
            if str(listing.get("host_id") or "") in wanted and listing.get("listed_at")
        ]
    except Exception:
        return None
    if not listed:
        return None
    return min(listed) + PROVIDER_INTRO_FEE_DAYS * 86_400


def _owner_user_id(conn, provider_id: str) -> str | None:
    """The account on the ladder for a payout account: the owner of its hosts.

    A host is bound to the payout account by ``hosts.provider_id`` and to the
    account that owns it by ``hosts.owner_user_id``. None when no host bound to
    it has an owner, or when its hosts name more than one owner, which no
    registration path produces; the charge then takes the base cut.
    """

    owners = conn.execute(
        """SELECT DISTINCT owner_user_id FROM hosts
            WHERE provider_id = %s AND owner_user_id IS NOT NULL""",
        (provider_id,),
    ).fetchall()
    return str(owners[0]["owner_user_id"]) if len(owners) == 1 else None


def _tier_at(conn, provider_id: str, at: float) -> str:
    """The provider's ladder tier at ``at``; operator before any tier was recorded."""

    from ladder import tier_at

    user_id = _owner_user_id(conn, provider_id)
    return (tier_at(conn.cursor(), user_id, at) if user_id else None) or "operator"


def cut_schedule(conn, provider_id: str) -> Callable[[float], int]:
    """The platform cut on a charge on ``provider_id``'s hosts, as a function of when it was made.

    None inside the new provider's 0% window, otherwise the cut of the ladder
    tier the owner held at that moment (``ladder.cuts_at``). The hosts, the
    window and the owner are read once, so a job billed every few minutes for
    a week asks only for the tier at each charge.
    """

    from ladder import base_cut_bps, cuts_at

    window_end = _intro_window_end(provider_host_ids(conn, provider_id))
    user_id = _owner_user_id(conn, provider_id)

    def cut(at: float) -> int:
        if window_end is not None and at < window_end:
            return 0
        return cuts_at(conn.cursor(), [user_id], at)[user_id] if user_id else base_cut_bps()

    return cut


def settlement_cut_bps(conn, provider_id: str, at: float) -> int:
    """The platform cut on a charge made at ``at`` on ``provider_id``'s hosts.

    Every split takes its cuts from :func:`cut_schedule`, one per charge
    (:func:`charge_cuts`): the balance accrual, and the internal per-job
    settlement (``provider_settlement.prepare_settlement``).
    """

    return cut_schedule(conn, provider_id)(at)


def provider_host_ids(conn, provider_id: str) -> list[str]:
    """The hosts the new provider's window is keyed by: every host of the payout account's owner."""

    from ownership import host_ids_owned_by

    user_id = _owner_user_id(conn, provider_id)
    return host_ids_owned_by(conn.cursor(), {"user_id": user_id}) if user_id else []


def _flag(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _platform_account(user: dict | None) -> bool:
    """Whether an account is Xcelsior's own: an admin, or a verified xcelsior.ca address."""

    if not user:
        return False
    if _flag(user.get("is_admin")) or user.get("role") == "admin":
        return True
    email = str(user.get("email") or "").strip().lower()
    return email.endswith("@" + PLATFORM_EMAIL_DOMAIN) and _flag(user.get("email_verified"))


def _platform_provider(provider_id: str) -> bool:
    """Whether a provider account is Xcelsior's own (its machines are the platform's).

    A failed lookup raises, so the job is tried again next cycle.
    """

    from db import UserStore, auth_connection

    if _platform_account(UserStore.get_user_by_customer_id(provider_id)):
        return True
    with auth_connection() as conn:
        rows = conn.execute(
            "SELECT email, role, is_admin, email_verified FROM users WHERE provider_id = %s",
            (provider_id,),
        ).fetchall()
    return any(_platform_account(dict(row)) for row in rows)


def _customer_kind(customer_id: str, *, provider_id: str) -> str:
    """Who paid for a job, as far as the provider's share goes.

    Xcelsior itself (:data:`OUR_KINDS`): ``synthetic``, a monitor's account,
    paying in Stripe's test mode; ``internal``, no account at all (the
    platform's own admin key); ``platform``, an admin's or a verified
    xcelsior.ca account. ``own``: the provider's own account. ``customer``:
    anyone else. A failed lookup raises, so the job is tried again next cycle,
    never paid on a guess.
    """

    from db import UserStore
    from synthetic_accounts import is_synthetic_address, is_synthetic_user

    user = UserStore.get_user_by_customer_id(customer_id)
    if user is None:
        return "own" if customer_id == provider_id else "internal"
    if is_synthetic_user(user) and is_synthetic_address(user.get("email")):
        return "synthetic"
    if _platform_account(user):
        return "platform"
    if customer_id == provider_id or str(user.get("provider_id") or "") == provider_id:
        return "own"
    return "customer"


def _funded(conn, customer_id: str, at: float) -> bool:
    """Whether money or credit Xcelsior covers paid for everything spent by ``at``.

    Spent is the customer's charges less refunds up to ``at``. Funded is their
    deposits from a payment rail (:data:`PAID_DEPOSIT_KEY_PREFIXES`) and the
    credits Xcelsior granted them (all but a test-mode top-up) up to ``at``. A
    job charged at ``at`` pays its host only when funded is at least spent, so
    credit given away with no payment behind it never leaves as cash. It errs
    one way: such credit spent before the customer's first payment still
    counts as spent.
    """

    row = conn.execute(
        """
        SELECT
          COALESCE(SUM(amount_micros) FILTER (
              WHERE (tx_type = 'deposit' AND idempotency_key LIKE ANY(%(paid)s))
                 OR (tx_type = 'credit'
                     AND COALESCE(idempotency_key, '') NOT LIKE %(test_mode)s)), 0
          )::bigint AS funded,
          COALESCE(-SUM(amount_micros) FILTER (
              WHERE tx_type IN ('charge', 'refund')), 0)::bigint AS spent
          FROM wallet_transactions
         WHERE customer_id = %(customer_id)s AND created_at <= %(at)s
        """,
        {
            "customer_id": customer_id,
            "at": float(at),
            "paid": [prefix + "%" for prefix in PAID_DEPOSIT_KEY_PREFIXES],
            "test_mode": TEST_MODE_CREDIT_KEY_PREFIX + "%",
        },
    ).fetchone()
    return int(row["funded"]) >= int(row["spent"])


def charged_at(conn, job_id: str, *, by: float | None = None) -> float:
    """When the job was last charged (at or before ``by``), as epoch seconds.

    The moment :func:`payout_decision` asks whether the renter's spending was
    paid for. Each charge's cut is taken at its own moment (:func:`charge_cuts`).
    """

    row = conn.execute(
        """
        SELECT MAX(created_at) AS at FROM wallet_transactions
         WHERE job_id = %s AND tx_type = 'charge'
           AND (%s::double precision IS NULL OR created_at <= %s::double precision)
        """,
        (job_id, by, by),
    ).fetchone()
    at = row["at"]
    return float(at.timestamp() if hasattr(at, "timestamp") else at or 0)


def charge_cuts(
    conn, job_id: str, provider_id: str, *, settled_micros: int = 0, expected_micros: int
) -> list[tuple[int, int]]:
    """The job's charges not yet split, each as ``(micros, the cut in force when it was made)``.

    A job billed in several periods can cross the new provider's 0% window or
    a change of tier, so each charge takes its own cut (:func:`cut_schedule`),
    never one cut for the whole job. Charges are split oldest first: the
    ``settled_micros`` already in splits are the earliest charges, and a job
    that kept billing after its first split pays only the charges after them.
    Raises ``SettlementNotEligible`` (``billing_not_reconciled``) unless what
    is left is exactly ``expected_micros``, the reconciled charge not yet split.
    """

    rows = conn.execute(
        """
        SELECT -amount_micros::bigint AS micros, created_at
          FROM wallet_transactions
         WHERE job_id = %s AND tx_type = 'charge' AND amount_micros < 0
         ORDER BY created_at, tx_id
        """,
        (job_id,),
    ).fetchall()
    cut = cut_schedule(conn, provider_id)
    skip = int(settled_micros)
    charges: list[tuple[int, int]] = []
    for row in rows:
        micros = int(row["micros"])
        if skip >= micros:
            skip -= micros
            continue
        at = row["created_at"]
        moment = float(at.timestamp() if hasattr(at, "timestamp") else at or 0)
        charges.append((micros - skip, cut(moment)))
        skip = 0
    if skip or sum(micros for micros, _ in charges) != int(expected_micros):
        raise SettlementNotEligible(
            "billing_not_reconciled",
            "The job's charges do not add up to its reconciled charge",
        )
    return charges


#: What a refused or held split says when the per-job settlement meets one.
_DECISION_MESSAGES = {
    "hold:own_job": "A provider's own job is held for an admin's review; it is paid, "
    "if at all, from the provider's balance",
    "not_revenue:free_credit": "This job was paid with credit no payment stood behind, "
    "so it pays no provider",
    "fault:host": "The job failed on the host's side; its share is held for an admin's review",
    "fault:unknown": "The job's failure is unclear; its share is held for an admin's review",
}


def payout_decision(
    conn, *, customer_id: str, provider_id: str, at: float, fault: str = "none"
) -> tuple[str, str, str]:
    """Whether a job's split may be paid: ``(settlement_status, settlement_error, outcome)``.

    ``queued`` (payable) only when Xcelsior is not paying itself, the renter's
    spending by ``at`` was paid for (:func:`_funded`), the failure, if any,
    was not the host's or unclear, and the renter is not the provider. The one
    decision for every split: the balance accrual writes it on the row, and the
    internal per-job settlement refuses anything not ``queued``.
    """

    kind = _customer_kind(customer_id, provider_id=provider_id)
    ours = kind in OUR_KINDS
    if ours and _platform_provider(provider_id):
        label = "internal" if kind == "platform" else kind
        return "superseded", f"not_revenue:{label}", "not_revenue"
    if not ours and not _funded(conn, customer_id, at):
        return "superseded", "not_revenue:free_credit", "not_revenue"
    if fault in ("host", "unknown"):
        return "manual_review", f"fault:{fault}", "held"
    if kind == "own":
        return "manual_review", "hold:own_job", "held"
    return "queued", "", "accrued"


def refuse_unpayable(conn, *, customer_id: str, provider_id: str, at: float) -> None:
    """Raise ``SettlementNotEligible`` unless :func:`payout_decision` says the job is payable."""

    status, error, _ = payout_decision(
        conn, customer_id=customer_id, provider_id=provider_id, at=at
    )
    if status != "queued":
        message = _DECISION_MESSAGES.get(
            error, "This job was Xcelsior's own work on its own machines, so it pays no provider"
        )
        raise SettlementNotEligible(error, message)


def _accrue_job(conn, job_id: str) -> str:
    """Accrue one job's unpaid charge to its provider's balance.

    Returns what happened: ``accrued``, ``held`` (written as manual_review),
    ``not_revenue`` (written as superseded), ``nothing`` (already accrued), or
    a refusal reason. The job row is locked,
    so two sweeps cannot accrue the same charge twice.
    """

    job = conn.execute(
        """
        SELECT j.job_id, j.status AS job_status, j.phase AS job_phase, j.payload,
               j.host_id, j.spec->>'job_type' AS job_type,
               NULLIF(j.owner_id, '') AS job_owner,
               h.provider_id, pa.default_currency, pa.province
          FROM jobs j
          JOIN hosts h ON h.host_id = j.host_id
          JOIN provider_accounts pa ON pa.provider_id = h.provider_id
         WHERE j.job_id = %s
         FOR UPDATE OF j
        """,
        (job_id,),
    ).fetchone()
    if job is None:
        return "no_provider"
    job = dict(job)
    status = str(job.get("job_status") or "").lower()
    phase = str(job.get("job_phase") or "").lower()
    if status in PAID_JOB_STATUSES or phase in PAID_JOB_PHASES:
        fault = "none"
    elif status == "failed":
        fault = _failure_fault(conn, job)
    else:
        return "not_final"
    if str(job.get("default_currency") or "").upper() != "CAD":
        return "unsupported_currency"

    try:
        customer_id, charged = reconciled_charge(conn, job_id=job_id, auth=job)
    except SettlementError as exc:
        return exc.reason

    existing = conn.execute(
        """
        SELECT COUNT(*)::integer AS n, COALESCE(SUM(source_total_micros), 0)::bigint AS settled
          FROM payout_splits
         WHERE job_id = %s AND settlement_key IS NOT NULL
        """,
        (job_id,),
    ).fetchone()
    count, settled = int(existing["n"]), int(existing["settled"])
    delta = charged - settled
    if delta <= 0:
        return "nothing"
    if _half_up_div(delta, MICROS_PER_CENT) <= 0:
        return "below_minimum_unit"

    provider_id = str(job["provider_id"])
    try:
        charges = charge_cuts(
            conn, job_id, provider_id, settled_micros=settled, expected_micros=delta
        )
    except SettlementError as exc:
        return exc.reason
    tax_bps, _ = tax_rate_bps_for_province(str(job.get("province") or ""))
    values = split_charges(charges, tax_bps=tax_bps).to_dict()
    status, error, result = payout_decision(
        conn,
        customer_id=customer_id,
        provider_id=provider_id,
        at=charged_at(conn, job_id),
        fault=fault,
    )
    suffix = "" if count == 0 else f":{count + 1}"
    inserted = conn.execute(
        """
        INSERT INTO payout_splits (
            job_id, provider_id, customer_id, tenant_id, currency,
            source_total_micros, total_micros, provider_share_micros,
            platform_share_micros, gst_hst_micros, rounding_adjustment_micros,
            platform_cut_bps, tax_rate_bps,
            stripe_transfer_id, paypal_capture_id, paypal_order_id,
            payment_rail, settlement_status, settlement_error,
            settlement_key, rail_idempotency_key,
            attempt_count, created_at, updated_at, legacy_imported
        )
        VALUES (
            %(job_id)s, %(provider_id)s, %(customer_id)s, %(customer_id)s, 'CAD',
            %(source_total_micros)s, %(total_micros)s, %(provider_share_micros)s,
            %(platform_share_micros)s, %(gst_hst_micros)s, %(rounding_adjustment_micros)s,
            %(platform_cut_bps)s, %(tax_rate_bps)s,
            '', '', '', 'balance', %(status)s, %(error)s,
            %(settlement_key)s, %(rail_key)s,
            0, clock_timestamp(), clock_timestamp(), FALSE
        )
        ON CONFLICT (settlement_key) WHERE settlement_key IS NOT NULL DO NOTHING
        RETURNING id
        """,
        {
            **values,
            "job_id": job_id,
            "provider_id": provider_id,
            "customer_id": customer_id,
            "status": status,
            "error": error,
            "settlement_key": settlement_key(job_id) + suffix,
            "rail_key": rail_idempotency_key(job_id) + suffix,
        },
    ).fetchone()
    if inserted is None:
        return "nothing"
    return result


def accrue_earnings(*, limit: int = 200, job_id: str | None = None) -> dict:
    """Sweep billed jobs whose charge is not yet all in a provider balance."""

    with _conn() as conn:
        candidates = conn.execute(
            """
            SELECT j.job_id
              FROM jobs j
              JOIN hosts h ON h.host_id = j.host_id
              JOIN provider_accounts pa ON pa.provider_id = h.provider_id
              JOIN (
                    SELECT job_id, -SUM(amount_micros)::bigint AS charged
                      FROM wallet_transactions
                     WHERE tx_type = 'charge' AND amount_micros < 0
                       AND COALESCE(job_id, '') <> ''
                       AND (%(job_id)s::text IS NULL OR job_id = %(job_id)s::text)
                     GROUP BY job_id
                   ) w ON w.job_id = j.job_id
              LEFT JOIN (
                    SELECT job_id, SUM(source_total_micros)::bigint AS settled
                      FROM payout_splits
                     WHERE settlement_key IS NOT NULL
                     GROUP BY job_id
                   ) s ON s.job_id = j.job_id
             WHERE (j.status = ANY(%(statuses)s) OR j.phase = ANY(%(phases)s)
                    OR j.status = 'failed')
               AND w.charged - COALESCE(s.settled, 0) >= %(half_cent)s
             ORDER BY j.job_id
             LIMIT %(limit)s
            """,
            {
                "job_id": job_id,
                "statuses": list(PAID_JOB_STATUSES),
                "phases": list(PAID_JOB_PHASES),
                "half_cent": MICROS_PER_CENT // 2,
                "limit": max(1, min(int(limit), 1000)),
            },
        ).fetchall()
    outcome: dict[str, int] = {}
    for row in candidates:
        try:
            with _conn() as conn:
                result = _accrue_job(conn, str(row["job_id"]))
        except Exception as exc:  # one job's fault must not stop the rest
            log.error("accrual failed job=%s: %s", row["job_id"], type(exc).__name__)
            result = "error"
        outcome[result] = outcome.get(result, 0) + 1
    return outcome


# ── Balance ──────────────────────────────────────────────────────────


def _provider(conn, provider_id: str, *, lock: bool = False) -> dict:
    row = conn.execute(
        "SELECT * FROM provider_accounts WHERE provider_id = %s" + (" FOR UPDATE" if lock else ""),
        (provider_id,),
    ).fetchone()
    if row is None:
        raise PayoutError("provider_not_found", "No provider account was found", status_code=404)
    return dict(row)


def minimum_micros(provider: dict) -> int:
    own = provider.get("payout_minimum_micros")
    return int(own) if own else default_minimum_micros()


def _sums(conn, provider_id: str) -> dict:
    row = conn.execute(
        """
        SELECT
          COALESCE(SUM(provider_share_micros) FILTER (
              WHERE settlement_status = 'queued' AND withdrawal_id IS NULL), 0)::bigint AS earnings,
          COUNT(*) FILTER (
              WHERE settlement_status = 'queued' AND withdrawal_id IS NULL)::integer AS jobs,
          COALESCE(SUM(provider_share_micros) FILTER (
              WHERE settlement_status = 'manual_review'), 0)::bigint AS held,
          COUNT(*) FILTER (WHERE settlement_status = 'manual_review')::integer AS held_jobs,
          COALESCE(SUM(provider_share_micros) FILTER (
              WHERE settlement_status IN ('queued', 'pending', 'paid', 'manual_review')), 0
          )::bigint AS lifetime
          FROM payout_splits
         WHERE provider_id = %s AND payment_rail = 'balance'
        """,
        (provider_id,),
    ).fetchone()
    owed = conn.execute(
        """
        SELECT COALESCE(SUM(amount_micros), 0)::bigint AS owed
          FROM provider_balance_adjustments
         WHERE provider_id = %s AND withdrawal_id IS NULL
        """,
        (provider_id,),
    ).fetchone()
    return {**dict(row), "deductions": int(owed["owed"])}


def _method_status(conn, provider: dict) -> dict:
    """Which payout methods can receive money now, and why not."""

    stripe_ready = bool(provider.get("stripe_account_id")) and provider.get("status") == "active"
    if stripe_ready:
        stripe_note = ""
    elif not provider.get("stripe_account_id"):
        stripe_note = "Connect a Stripe account to be paid by Stripe."
    else:
        stripe_note = "Finish your Stripe account setup to be paid by Stripe."
    wise_row = conn.execute(
        """
        SELECT payouts_enabled_after <= clock_timestamp() AS payable, payouts_enabled_after
          FROM provider_wise_recipients
         WHERE provider_id = %s AND status = 'active'
        """,
        (provider["provider_id"],),
    ).fetchone()
    if wise_row is None:
        wise_note = "Set a Wise destination to be paid by Wise."
    elif not wise_row["payable"]:
        wise_note = (
            f"Your new Wise destination can be paid after {wise_row['payouts_enabled_after']}."
        )
    else:
        wise_note = ""
    return {
        "stripe": {"ready": stripe_ready, "note": stripe_note},
        "wise": {"ready": wise_row is not None, "note": wise_note},
    }


def _public_withdrawal(row: dict) -> dict:
    keys = (
        "id",
        "provider_id",
        "rail",
        "currency",
        "amount_micros",
        "earnings_micros",
        "adjustments_micros",
        "split_count",
        "status",
        "hold_until",
        "review_reason",
        "requested_by",
        "approved_by",
        "approved_at",
        "stripe_transfer_id",
        "error",
        "created_at",
        "updated_at",
        "paid_at",
    )
    result = {key: row.get(key) for key in keys}
    result["amount_cad"] = micros_to_cad(int(row["amount_micros"]))
    return result


def get_balance(provider_id: str) -> dict:
    """Everything the earnings page shows about a provider's balance."""

    with _conn() as conn:
        provider = _provider(conn, provider_id)
        sums = _sums(conn, provider_id)
        methods = _method_status(conn, provider)
        withdrawals = conn.execute(
            """
            SELECT * FROM provider_withdrawals
             WHERE provider_id = %s
             ORDER BY created_at DESC, id DESC
             LIMIT 20
            """,
            (provider_id,),
        ).fetchall()
        paid = conn.execute(
            """
            SELECT COALESCE(SUM(amount_micros), 0)::bigint AS paid
              FROM provider_withdrawals WHERE provider_id = %s AND status = 'paid'
            """,
            (provider_id,),
        ).fetchone()
    available = int(sums["earnings"]) + int(sums["deductions"])
    minimum = minimum_micros(provider)
    history = [_public_withdrawal(dict(row)) for row in withdrawals]
    open_withdrawal = next((w for w in history if w["status"] in OPEN_STATES), None)
    return {
        "currency": "CAD",
        "available_micros": available,
        "available_cad": micros_to_cad(available),
        "earnings_micros": int(sums["earnings"]),
        "deductions_micros": int(sums["deductions"]),
        "jobs": int(sums["jobs"]),
        "held_micros": int(sums["held"]),
        "held_cad": micros_to_cad(int(sums["held"])),
        "held_jobs": int(sums["held_jobs"]),
        "lifetime_micros": int(sums["lifetime"]),
        "paid_micros": int(paid["paid"]),
        "minimum_micros": minimum,
        "minimum_cad": micros_to_cad(minimum),
        "can_withdraw": available >= minimum and open_withdrawal is None,
        "auto_withdraw": bool(provider.get("auto_withdraw")),
        "auto_withdraw_days": auto_withdraw_days(provider_id),
        "payout_method": str(provider.get("payout_method") or ""),
        "methods": methods,
        "open_withdrawal": open_withdrawal,
        "withdrawals": history,
    }


def set_payout_settings(
    provider_id: str, *, auto_withdraw: bool | None = None, payout_method: str | None = None
) -> dict:
    """The provider's choice of method and of automatic withdrawals (on its tier's days)."""

    if payout_method is not None and payout_method not in ("", *METHODS):
        raise PayoutError("bad_method", "Choose Stripe or Wise")
    with _conn() as conn:
        provider = _provider(conn, provider_id, lock=True)
        method = provider.get("payout_method") or "" if payout_method is None else payout_method
        auto = bool(provider.get("auto_withdraw")) if auto_withdraw is None else auto_withdraw
        if auto and not method:
            raise PayoutError(
                "method_required", "Choose where automatic withdrawals are paid first"
            )
        conn.execute(
            """
            UPDATE provider_accounts SET auto_withdraw = %s, payout_method = %s
             WHERE provider_id = %s
            """,
            (auto, method, provider_id),
        )
    return get_balance(provider_id)


# ── Withdrawals ──────────────────────────────────────────────────────


def _hold_and_review(conn, provider_id: str, amount: int, now: dt.datetime) -> tuple:
    """(hold_until or None, review reason or '') for a new withdrawal."""

    history = conn.execute(
        """
        SELECT MIN(created_at) AS first_asked,
               COUNT(*) FILTER (WHERE status = 'paid')::integer AS paid_count,
               COALESCE(MAX(amount_micros) FILTER (WHERE status = 'paid'), 0)::bigint AS largest
          FROM provider_withdrawals
         WHERE provider_id = %s
        """,
        (provider_id,),
    ).fetchone()
    hold_until = None
    if int(history["paid_count"]) == 0:
        first = history["first_asked"] or now
        until = first + dt.timedelta(seconds=first_hold_seconds())
        if until > now:
            hold_until = until
    ceiling = max(review_floor_micros(), int(review_multiple() * int(history["largest"])))
    review = ""
    if amount > ceiling:
        review = (
            f"${cad(amount)} is over ${cad(ceiling)}, the most this account withdraws "
            "without a review"
        )
    return hold_until, review


def request_withdrawal(
    provider_id: str,
    *,
    method: str,
    requested_by: str,
    idempotency_key: str | None = None,
) -> dict:
    """Take the whole balance into one withdrawal to ``method``."""

    method = str(method or "").strip().lower()
    if method not in METHODS:
        raise PayoutError("bad_method", "Choose Stripe or Wise")
    key = idempotency_key or f"withdrawal:{uuid.uuid4()}"
    with _conn() as conn:
        provider = _provider(conn, provider_id, lock=True)
        if conn.execute(
            "SELECT 1 FROM provider_withdrawals WHERE idempotency_key = %s", (key,)
        ).fetchone():
            raise PayoutError("duplicate", "This withdrawal was already requested", status_code=409)
        if conn.execute(
            "SELECT 1 FROM provider_withdrawals WHERE provider_id = %s AND status = ANY(%s)",
            (provider_id, list(OPEN_STATES)),
        ).fetchone():
            raise PayoutError(
                "withdrawal_open",
                "A withdrawal is already on its way. You can withdraw again once it is paid.",
                status_code=409,
            )
        methods = _method_status(conn, provider)
        if not methods[method]["ready"]:
            raise PayoutError("method_not_ready", methods[method]["note"], status_code=409)

        rows = conn.execute(
            """
            SELECT id, provider_share_micros
              FROM payout_splits
             WHERE provider_id = %s AND payment_rail = 'balance'
               AND settlement_status = 'queued' AND withdrawal_id IS NULL
               AND currency = 'CAD' AND provider_share_micros > 0
             ORDER BY id
               FOR UPDATE
            """,
            (provider_id,),
        ).fetchall()
        deductions = conn.execute(
            """
            SELECT id, amount_micros
              FROM provider_balance_adjustments
             WHERE provider_id = %s AND withdrawal_id IS NULL
             ORDER BY id
               FOR UPDATE
            """,
            (provider_id,),
        ).fetchall()
        earnings = sum(int(row["provider_share_micros"]) for row in rows)
        owed = sum(int(row["amount_micros"]) for row in deductions)
        if owed and method == "wise":
            raise PayoutError(
                "deduction_outstanding",
                f"You owe ${cad(-owed)} from a dispute or refund. It can only be taken from "
                "a Stripe withdrawal; contact support@xcelsior.ca to settle it another way.",
                status_code=409,
            )
        amount = earnings + owed
        minimum = minimum_micros(provider)
        if not rows or amount < minimum:
            raise PayoutError(
                "below_minimum",
                f"Your balance is ${cad(max(amount, 0))}. Withdrawals start at ${cad(minimum)}.",
            )

        now = conn.execute("SELECT clock_timestamp() AS now").fetchone()["now"]
        hold_until, review = _hold_and_review(conn, provider_id, amount, now)
        status = "review" if review else "held" if hold_until else "processing"
        withdrawal = conn.execute(
            """
            INSERT INTO provider_withdrawals (
                tenant_id, provider_id, rail, currency, amount_micros, earnings_micros,
                adjustments_micros, split_count, status, hold_until, review_reason,
                requested_by, idempotency_key, created_at, updated_at
            )
            VALUES (%s, %s, %s, 'CAD', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING *
            """,
            (
                provider_id,
                provider_id,
                method,
                amount,
                earnings,
                owed,
                len(rows),
                status,
                hold_until,
                review,
                requested_by,
                key,
                now,
                now,
            ),
        ).fetchone()
        wid = int(withdrawal["id"])
        taken = conn.execute(
            """
            UPDATE payout_splits
               SET settlement_status = 'pending', withdrawal_id = %s, updated_at = clock_timestamp()
             WHERE id = ANY(%s) AND settlement_status = 'queued' AND withdrawal_id IS NULL
            RETURNING id
            """,
            (wid, [int(row["id"]) for row in rows]),
        ).fetchall()
        if len(taken) != len(rows):
            raise PayoutError("balance_changed", "Your balance changed; try again", status_code=409)
        if deductions:
            conn.execute(
                "UPDATE provider_balance_adjustments SET withdrawal_id = %s WHERE id = ANY(%s)",
                (wid, [int(row["id"]) for row in deductions]),
            )
        if status == "processing" and method == "wise":
            _hand_to_wise(conn, wid)
        result = dict(withdrawal)
    _after_release(result)
    return _public_withdrawal(_get_withdrawal(wid))


def _get_withdrawal(withdrawal_id: int, provider_id: str | None = None) -> dict:
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM provider_withdrawals WHERE id = %s", (int(withdrawal_id),)
        ).fetchone()
    if row is None or (provider_id is not None and row["provider_id"] != provider_id):
        raise PayoutError("not_found", "No such withdrawal", status_code=404)
    return dict(row)


def _hand_to_wise(conn, withdrawal_id: int) -> None:
    """Move a released Wise withdrawal's rows onto the Wise rail's queue."""

    conn.execute(
        """
        UPDATE payout_splits
           SET payment_rail = 'wise', settlement_status = 'queued', updated_at = clock_timestamp()
         WHERE withdrawal_id = %s AND payment_rail = 'balance' AND settlement_status = 'pending'
        """,
        (withdrawal_id,),
    )


def _after_release(withdrawal: dict) -> None:
    """Start moving money for a withdrawal that was just released."""

    if withdrawal.get("status") != "processing":
        return
    try:
        if withdrawal["rail"] == "wise":
            import wise_payouts

            if wise_payouts.wise_configured():
                wise_payouts.batch_queued_settlements(provider_id=withdrawal["provider_id"])
        else:
            execute_stripe_withdrawals(withdrawal_id=int(withdrawal["id"]))
    except Exception as exc:  # the background cycle tries again
        log.warning("withdrawal %s start deferred: %s", withdrawal.get("id"), type(exc).__name__)


def _return_to_balance(conn, withdrawal_id: int) -> None:
    conn.execute(
        """
        UPDATE payout_splits
           SET settlement_status = 'queued', withdrawal_id = NULL, updated_at = clock_timestamp()
         WHERE withdrawal_id = %s AND payment_rail = 'balance' AND settlement_status = 'pending'
        """,
        (withdrawal_id,),
    )
    conn.execute(
        "UPDATE provider_balance_adjustments SET withdrawal_id = NULL WHERE withdrawal_id = %s",
        (withdrawal_id,),
    )


def cancel_withdrawal(
    withdrawal_id: int, *, actor: str, provider_id: str | None = None, reason: str = ""
) -> dict:
    """Cancel a withdrawal before money moves; it returns to the balance.

    Held and reviewed withdrawals can always be cancelled. A Wise withdrawal
    can be until Wise's batch has put any of it into a payout (say its
    destination was removed and the provider would rather use Stripe).
    """

    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM provider_withdrawals WHERE id = %s FOR UPDATE", (int(withdrawal_id),)
        ).fetchone()
        if row is None or (provider_id is not None and row["provider_id"] != provider_id):
            raise PayoutError("not_found", "No such withdrawal", status_code=404)
        waiting_for_wise = False
        if row["status"] == "processing" and row["rail"] == "wise":
            in_payout = conn.execute(
                """
                SELECT 1 FROM payout_splits
                 WHERE withdrawal_id = %s
                   AND (wise_payout_id IS NOT NULL OR settlement_status NOT IN ('queued', 'failed'))
                 LIMIT 1
                   FOR UPDATE
                """,
                (int(withdrawal_id),),
            ).fetchone()
            waiting_for_wise = in_payout is None
        if row["status"] not in ("held", "review") and not waiting_for_wise:
            raise PayoutError(
                "not_cancellable",
                "This withdrawal is already being sent and can no longer be cancelled",
                status_code=409,
            )
        if waiting_for_wise:
            conn.execute(
                """
                UPDATE payout_splits
                   SET payment_rail = 'balance', settlement_status = 'pending',
                       settlement_error = '', next_attempt_at = NULL,
                       updated_at = clock_timestamp()
                 WHERE withdrawal_id = %s AND payment_rail = 'wise'
                """,
                (int(withdrawal_id),),
            )
        conn.execute(
            """
            UPDATE provider_withdrawals
               SET status = 'cancelled', error = %s, updated_at = clock_timestamp()
             WHERE id = %s
            """,
            ((reason or f"cancelled by {actor}")[:500], int(withdrawal_id)),
        )
        _return_to_balance(conn, int(withdrawal_id))
    return _public_withdrawal(_get_withdrawal(withdrawal_id))


def approve_withdrawal(withdrawal_id: int, *, approver: str) -> dict:
    """An admin clears a withdrawal held for review."""

    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM provider_withdrawals WHERE id = %s FOR UPDATE", (int(withdrawal_id),)
        ).fetchone()
        if row is None:
            raise PayoutError("not_found", "No such withdrawal", status_code=404)
        if row["status"] != "review":
            raise PayoutError(
                "not_in_review", "This withdrawal is not waiting for review", status_code=409
            )
        now = conn.execute("SELECT clock_timestamp() AS now").fetchone()["now"]
        held = row["hold_until"] is not None and row["hold_until"] > now
        status = "held" if held else "processing"
        updated = conn.execute(
            """
            UPDATE provider_withdrawals
               SET status = %s, approved_by = %s, approved_at = clock_timestamp(),
                   updated_at = clock_timestamp()
             WHERE id = %s
            RETURNING *
            """,
            (status, approver, int(withdrawal_id)),
        ).fetchone()
        if status == "processing" and row["rail"] == "wise":
            _hand_to_wise(conn, int(withdrawal_id))
        result = dict(updated)
    _after_release(result)
    return _public_withdrawal(_get_withdrawal(withdrawal_id))


def release_due_withdrawals() -> list[int]:
    """Held withdrawals whose hold has passed start moving money."""

    released: list[dict] = []
    with _conn() as conn:
        rows = conn.execute("""
            UPDATE provider_withdrawals
               SET status = 'processing', updated_at = clock_timestamp()
             WHERE id IN (
                   SELECT id FROM provider_withdrawals
                    WHERE status = 'held' AND hold_until <= clock_timestamp()
                    ORDER BY id
                      FOR UPDATE SKIP LOCKED
                    LIMIT 100)
            RETURNING *
            """).fetchall()
        for row in rows:
            if row["rail"] == "wise":
                _hand_to_wise(conn, int(row["id"]))
            released.append(dict(row))
    for row in released:
        _after_release(row)
    return [int(row["id"]) for row in released]


# ── Stripe ───────────────────────────────────────────────────────────


def _stripe_client(provider_id: str):
    from stripe_connect import STRIPE_ENABLED, stripe, stripe_for_customer

    if not (STRIPE_ENABLED and stripe):
        return None
    client, _test_mode = stripe_for_customer(provider_id)
    return client


def _existing_transfer(client, withdrawal: dict) -> str:
    """A transfer an earlier attempt made but did not record, if any."""

    listed = client.Transfer.list(transfer_group=f"withdrawal-{withdrawal['id']}", limit=10)
    data = getattr(listed, "data", None)
    if data is None and isinstance(listed, dict):
        data = listed.get("data")
    for transfer in data or []:
        get = (
            transfer.get
            if isinstance(transfer, dict)
            else lambda k, t=transfer: getattr(t, k, None)
        )
        if (get("metadata") or {}).get("withdrawal_id") == str(withdrawal["id"]):
            return str(get("id") or "")
    return ""


def _pay_one_stripe(withdrawal: dict) -> str:
    """One transfer for one withdrawal. Returns ``paid`` or why it waits."""

    from stripe_connect import evaluate_settlement, get_stripe_manager

    wid = int(withdrawal["id"])
    provider_id = str(withdrawal["provider_id"])
    client = _stripe_client(provider_id)
    if client is None:
        return _stripe_wait(wid, "stripe_disabled")
    provider = get_stripe_manager().get_provider(provider_id)
    decision = evaluate_settlement(
        provider=provider,
        provider_share_micros=int(withdrawal["amount_micros"]),
        stripe_mod=client,
    )
    if decision["status"] != "paid_eligible" or provider is None:
        return _stripe_wait(wid, str(decision.get("error") or "not_eligible"))
    try:
        transfer_id = _existing_transfer(client, withdrawal)
        if not transfer_id:
            transfer = client.Transfer.create(
                amount=int(decision["need_cents"]),
                currency="cad",
                destination=str(provider["stripe_account_id"]),
                transfer_group=f"withdrawal-{wid}",
                metadata={"withdrawal_id": str(wid), "provider_id": provider_id},
                idempotency_key=str(withdrawal["idempotency_key"]),
            )
            transfer_id = getattr(transfer, "id", None) or (
                transfer.get("id", "") if isinstance(transfer, dict) else ""
            )
        if not transfer_id:
            raise RuntimeError("Stripe transfer returned no identifier")
    except Exception as exc:
        log.error("withdrawal %s Stripe transfer failed: %s", wid, exc)
        return _stripe_wait(wid, f"stripe: {exc}"[:300])
    with _conn() as conn:
        conn.execute(
            """
            UPDATE provider_withdrawals
               SET status = 'paid', stripe_transfer_id = %s, paid_at = clock_timestamp(),
                   error = '', next_attempt_at = NULL, updated_at = clock_timestamp()
             WHERE id = %s AND status = 'processing'
            """,
            (str(transfer_id), wid),
        )
        conn.execute(
            """
            UPDATE payout_splits
               SET settlement_status = 'paid', settled_at = clock_timestamp(),
                   settlement_error = '', updated_at = clock_timestamp()
             WHERE withdrawal_id = %s AND payment_rail = 'balance' AND settlement_status = 'pending'
            """,
            (wid,),
        )
    return "paid"


def _stripe_wait(withdrawal_id: int, error: str) -> str:
    with _conn() as conn:
        conn.execute(
            """
            UPDATE provider_withdrawals
               SET error = %s, updated_at = clock_timestamp(),
                   next_attempt_at = clock_timestamp() + make_interval(secs => %s)
             WHERE id = %s AND status = 'processing'
            """,
            (error[:500], STRIPE_RETRY_SECONDS, int(withdrawal_id)),
        )
    return error


def execute_stripe_withdrawals(*, limit: int = 20, withdrawal_id: int | None = None) -> dict:
    """Pay released Stripe withdrawals. Safe to run from several places."""

    with _conn() as conn:
        claimed = conn.execute(
            """
            UPDATE provider_withdrawals
               SET attempt_count = attempt_count + 1,
                   next_attempt_at = clock_timestamp() + make_interval(secs => %(lease)s),
                   updated_at = clock_timestamp()
             WHERE id IN (
                   SELECT id FROM provider_withdrawals
                    WHERE rail = 'stripe' AND status = 'processing'
                      AND stripe_transfer_id IS NULL
                      AND (next_attempt_at IS NULL OR next_attempt_at <= clock_timestamp())
                      AND (%(wid)s::bigint IS NULL OR id = %(wid)s::bigint)
                    ORDER BY id
                      FOR UPDATE SKIP LOCKED
                    LIMIT %(limit)s)
            RETURNING *
            """,
            {"lease": STRIPE_LEASE_SECONDS, "wid": withdrawal_id, "limit": max(1, int(limit))},
        ).fetchall()
    results: dict[str, int] = {}
    for row in claimed:
        try:
            outcome = _pay_one_stripe(dict(row))
        except Exception as exc:  # its lease runs out and the next cycle tries again
            log.error("withdrawal %s payment failed: %s", row["id"], type(exc).__name__)
            outcome = "error"
        key = "paid" if outcome == "paid" else "waiting"
        results[key] = results.get(key, 0) + 1
    return results


# ── Wise ─────────────────────────────────────────────────────────────


def sync_wise_withdrawals() -> list[int]:
    """A Wise withdrawal is paid once Wise has paid every row it took."""

    with _conn() as conn:
        rows = conn.execute("""
            UPDATE provider_withdrawals w
               SET status = 'paid', paid_at = s.paid_at, error = '', updated_at = clock_timestamp()
              FROM (
                    SELECT withdrawal_id, MAX(settled_at) AS paid_at
                      FROM payout_splits
                     WHERE withdrawal_id IS NOT NULL
                     GROUP BY withdrawal_id
                    HAVING bool_and(settlement_status = 'paid')
                   ) s
             WHERE w.id = s.withdrawal_id AND w.rail = 'wise' AND w.status = 'processing'
            RETURNING w.id
            """).fetchall()
    return [int(row["id"]) for row in rows]


# ── Automatic withdrawals, on the days the provider's tier is paid ───


def auto_withdraw_days(provider_id: str, *, now: dt.datetime | None = None) -> list[int]:
    """Weekdays (Monday = 0) automatic withdrawals run for the provider's tier now."""

    from ladder import payout_weekdays

    now = now or dt.datetime.now(dt.timezone.utc)
    with _conn() as conn:
        return list(payout_weekdays(_tier_at(conn, provider_id, now.timestamp())))


def auto_withdraw_cycle(*, now: dt.datetime | None = None) -> dict:
    """Withdraw for providers who turned automatic on, on their tier's days (UTC).

    Operator is paid on Mondays, veteran on Mondays and Thursdays, elite and
    zenith every day (``ladder.PAYOUT_WEEKDAYS``). Only the schedule changes:
    a withdrawal takes the settled balance, with the same first-withdrawal hold
    and review as one the provider asks for. At most one a day per provider.
    """

    from ladder import payout_weekdays

    now = now or dt.datetime.now(dt.timezone.utc)
    with _conn() as conn:
        providers = conn.execute("""
            SELECT provider_id, payout_method FROM provider_accounts
             WHERE auto_withdraw AND payout_method IN ('stripe', 'wise')
             ORDER BY provider_id
            """).fetchall()
        due = {
            str(row["provider_id"]): now.weekday()
            in payout_weekdays(_tier_at(conn, str(row["provider_id"]), now.timestamp()))
            for row in providers
        }
    outcome: dict[str, int] = {}
    for row in providers:
        if not due[str(row["provider_id"])]:
            outcome["not_due"] = outcome.get("not_due", 0) + 1
            continue
        try:
            request_withdrawal(
                str(row["provider_id"]),
                method=str(row["payout_method"]),
                requested_by="auto",
                idempotency_key=f"auto:{row['provider_id']}:{now.date().isoformat()}",
            )
            result = "requested"
        except PayoutError as exc:
            result = exc.reason
        except Exception as exc:
            log.error(
                "auto withdrawal failed provider=%s: %s", row["provider_id"], type(exc).__name__
            )
            result = "error"
        outcome[result] = outcome.get(result, 0) + 1
    return outcome


def run_cycle() -> dict:
    """The background task: accrue, release holds, pay, follow Wise.

    Each step runs even when an earlier one failed: a job that cannot be
    accrued must not stop a released withdrawal from being paid.
    """

    result: dict[str, Any] = {}
    for name, step in (
        ("accrued", accrue_earnings),
        ("released", release_due_withdrawals),
        ("stripe", execute_stripe_withdrawals),
        ("wise_paid", sync_wise_withdrawals),
    ):
        try:
            result[name] = step()
        except Exception as exc:
            log.error("payout cycle step %s failed: %s", name, type(exc).__name__)
            result[name] = {"error": type(exc).__name__}
    return result


# ── Statements ───────────────────────────────────────────────────────


def withdrawal_statement(withdrawal_id: int, *, provider_id: str | None = None) -> dict:
    """What a withdrawal paid for: each job's charge, fee and share, and deductions."""

    withdrawal = _get_withdrawal(withdrawal_id, provider_id)
    with _conn() as conn:
        provider = _provider(conn, str(withdrawal["provider_id"]))
        lines = conn.execute(
            """
            SELECT ps.job_id, ps.created_at, ps.total_micros, ps.platform_share_micros,
                   ps.provider_share_micros, ps.platform_cut_bps, ps.settlement_status,
                   j.host_id, COALESCE(j.payload->>'name', j.spec->>'name', '') AS job_name
              FROM payout_splits ps
              LEFT JOIN jobs j ON j.job_id = ps.job_id
             WHERE ps.withdrawal_id = %s
             ORDER BY ps.created_at, ps.id
            """,
            (int(withdrawal_id),),
        ).fetchall()
        deductions = conn.execute(
            """
            SELECT amount_micros, reason, job_id, note, created_at
              FROM provider_balance_adjustments
             WHERE withdrawal_id = %s
             ORDER BY id
            """,
            (int(withdrawal_id),),
        ).fetchall()
        wise_refs = (
            conn.execute(
                """
            SELECT DISTINCT wp.id, wp.wise_transfer_id
              FROM payout_splits ps JOIN wise_payouts wp ON wp.id = ps.wise_payout_id
             WHERE ps.withdrawal_id = %s
            """,
                (int(withdrawal_id),),
            ).fetchall()
            if withdrawal["rail"] == "wise"
            else []
        )
    jobs = [
        {
            "job_id": row["job_id"],
            "job_name": row["job_name"],
            "host_id": row["host_id"],
            "earned_at": row["created_at"],
            "charged_micros": int(row["total_micros"]),
            "platform_fee_micros": int(row["platform_share_micros"]),
            "platform_fee_pct": int(row["platform_cut_bps"]) / 100,
            "earnings_micros": int(row["provider_share_micros"]),
        }
        for row in lines
    ]
    reference = withdrawal.get("stripe_transfer_id") or ", ".join(
        str(ref["wise_transfer_id"] or f"payout {ref['id']}") for ref in wise_refs
    )
    return {
        "withdrawal": _public_withdrawal(withdrawal),
        "provider": {
            "provider_id": provider["provider_id"],
            "legal_name": provider.get("legal_name") or provider.get("corporation_name") or "",
            "email": provider.get("email") or "",
            "province": provider.get("province") or "",
            "gst_hst_number": provider.get("gst_hst_number") or "",
        },
        "jobs": jobs,
        "deductions": [
            {
                "amount_micros": int(row["amount_micros"]),
                "reason": row["reason"],
                "job_id": row["job_id"],
                "note": row["note"],
                "created_at": row["created_at"],
            }
            for row in deductions
        ],
        "totals": {
            "charged_micros": sum(j["charged_micros"] for j in jobs),
            "platform_fee_micros": sum(j["platform_fee_micros"] for j in jobs),
            "earnings_micros": int(withdrawal["earnings_micros"]),
            "deductions_micros": int(withdrawal["adjustments_micros"]),
            "paid_micros": int(withdrawal["amount_micros"]),
        },
        "method": withdrawal["rail"],
        "reference": reference,
    }


def balance_earnings(provider_id: str, *, limit: int = 50) -> list[dict]:
    """The jobs in the balance and held for review, newest first."""

    with _conn() as conn:
        rows = conn.execute(
            """
            SELECT ps.job_id, ps.created_at, ps.total_micros, ps.platform_share_micros,
                   ps.provider_share_micros, ps.settlement_status, ps.settlement_error
              FROM payout_splits ps
             WHERE ps.provider_id = %s AND ps.payment_rail = 'balance'
               AND ps.settlement_status IN ('queued', 'manual_review')
               AND ps.withdrawal_id IS NULL
             ORDER BY ps.created_at DESC, ps.id DESC
             LIMIT %s
            """,
            (provider_id, max(1, min(int(limit), 200))),
        ).fetchall()
    return [
        {
            "job_id": row["job_id"],
            "earned_at": row["created_at"],
            "charged_micros": int(row["total_micros"]),
            "platform_fee_micros": int(row["platform_share_micros"]),
            "earnings_micros": int(row["provider_share_micros"]),
            "held": row["settlement_status"] == "manual_review",
            "held_reason": _held_reason(str(row["settlement_error"] or "")),
        }
        for row in rows
    ]


def _held_reason(error: str) -> str:
    if error == "fault:host":
        return "The job failed on the host's side. Support reviews it before it is paid."
    if error.startswith("fault:"):
        return "The job failed and it is not yet clear why. Support reviews it before it is paid."
    if error == "hold:own_job":
        return "You rented your own machine. Support checks how it was paid for before it is paid."
    return ""


# ── Admin ────────────────────────────────────────────────────────────


def list_withdrawals(*, status: str | None = None, limit: int = 100) -> list[dict]:
    with _conn() as conn:
        rows = conn.execute(
            """
            SELECT * FROM provider_withdrawals
             WHERE (%s::text IS NULL OR status = %s::text)
             ORDER BY created_at DESC, id DESC
             LIMIT %s
            """,
            (status, status, max(1, min(int(limit), 500))),
        ).fetchall()
    return [_public_withdrawal(dict(row)) for row in rows]


def list_held_earnings(*, limit: int = 100) -> list[dict]:
    """Held shares (failed jobs, own jobs) waiting for an admin."""

    with _conn() as conn:
        rows = conn.execute(
            """
            SELECT job_id, provider_id, customer_id, provider_share_micros, total_micros,
                   settlement_error, created_at
              FROM payout_splits
             WHERE payment_rail = 'balance' AND settlement_status = 'manual_review'
             ORDER BY created_at, id
             LIMIT %s
            """,
            (max(1, min(int(limit), 500)),),
        ).fetchall()
    return [
        {
            "job_id": row["job_id"],
            "provider_id": row["provider_id"],
            "customer_id": row["customer_id"],
            "earnings_micros": int(row["provider_share_micros"]),
            "charged_micros": int(row["total_micros"]),
            "fault": str(row["settlement_error"] or "").split(":", 1)[-1] or "unknown",
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def set_minimum(provider_id: str, minimum_cad: str | None) -> dict:
    """An admin sets one provider's own minimum (``None`` restores the default)."""

    micros = None
    if minimum_cad not in (None, ""):
        try:
            micros = int(Decimal(str(minimum_cad)) * MICROS_PER_CAD)
        except InvalidOperation as exc:
            raise PayoutError("bad_amount", "The minimum must be an amount in CAD") from exc
        if micros <= 0 or micros % MICROS_PER_CENT:
            raise PayoutError("bad_amount", "The minimum must be a positive amount in whole cents")
    with _conn() as conn:
        _provider(conn, provider_id, lock=True)
        conn.execute(
            "UPDATE provider_accounts SET payout_minimum_micros = %s WHERE provider_id = %s",
            (micros, provider_id),
        )
    return get_balance(provider_id)


def add_deduction(
    provider_id: str,
    *,
    amount_cad: str,
    reason: str,
    actor: str,
    job_id: str = "",
    note: str = "",
    idempotency_key: str | None = None,
) -> dict:
    """Record an amount a provider owes; the next Stripe withdrawal nets it."""

    if reason not in ADJUSTMENT_REASONS:
        raise PayoutError(
            "bad_reason", "The reason must be dispute, host_fault_refund or correction"
        )
    try:
        micros = int(Decimal(str(amount_cad)) * MICROS_PER_CAD)
    except InvalidOperation as exc:
        raise PayoutError("bad_amount", "The amount must be in CAD") from exc
    if micros <= 0 or micros % MICROS_PER_CENT:
        raise PayoutError("bad_amount", "The amount owed must be positive, in whole cents")
    key = idempotency_key or f"deduction:{uuid.uuid4()}"
    with _conn() as conn:
        _provider(conn, provider_id, lock=True)
        conn.execute(
            """
            INSERT INTO provider_balance_adjustments (
                tenant_id, provider_id, amount_micros, reason, job_id, note,
                created_by, idempotency_key)
            VALUES (%s, %s, %s, %s, NULLIF(%s, ''), %s, %s, %s)
            ON CONFLICT (idempotency_key) DO NOTHING
            """,
            (provider_id, provider_id, -micros, reason, job_id, note[:500], actor, key),
        )
    return get_balance(provider_id)


def resolve_held_earning(job_id: str, *, pay: bool, actor: str) -> int:
    """An admin pays (back to the balance) or forfeits a job's held share."""

    with _conn() as conn:
        rows = conn.execute(
            """
            UPDATE payout_splits
               SET settlement_status = %s,
                   settlement_error = %s,
                   updated_at = clock_timestamp()
             WHERE job_id = %s AND payment_rail = 'balance'
               AND settlement_status = 'manual_review'
            RETURNING id
            """,
            (
                "queued" if pay else "superseded",
                f"paid by {actor}"[:500] if pay else f"forfeited by {actor}"[:500],
                job_id,
            ),
        ).fetchall()
    if not rows:
        raise PayoutError("not_held", "No held earnings for this job", status_code=404)
    return len(rows)


def money(micros: Any) -> float:
    """Micro-CAD to CAD for a response."""

    return micros_to_cad(int(micros or 0))
