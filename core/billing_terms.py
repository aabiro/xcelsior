"""The billing settings beside the price engine and the take: each one a setting in the pricing config.

The definitive billing rules, "Data model and billing rules", and the owner's
rulings of December 19 (decision 6: the withdrawal minimum changes without
code, between $12 and $20). Each value below is a column of ``pricing_configs``
(migration 224) that changes as a new config row, never as code, and is read
through the config in force (``billing/price_book.py``):

* ``payout_minimum_micros``: the smallest withdrawal on every payout rail. The
  owner's floor is $12 (below about $11 one payout costs more in fees than the
  take behind it) and the ceiling $20; a value outside needs a new decision
  first. An admin's per-provider override (``provider_accounts.
  payout_minimum_micros``, for testing a real withdrawal end to end) is not
  bound by them.
* ``payout_first_hold_s``: how long a provider's first withdrawal waits from
  when they first asked: the fraud guard.
* ``payout_review_floor_micros`` and ``payout_review_multiple_bp``: a
  withdrawal above both the floor and this multiple of the provider's largest
  paid one waits for an admin.
* ``zero_balance_hold_s`` and ``zero_balance_second_email_s``: at zero balance
  a customer's disks are kept this long, with an email at zero and another
  this long after it. Whole days, because the emails count days.
* ``volume_storage_rate_micros``: what a volume costs per GB-month.
* ``min_credit_purchase_micros``: the smallest top-up, on every payment route.
* ``failure_credit_hours``: a renter's credit when the machine running their
  rental fails, in hours at the rental's rate.

The three "7 days" of the rules are three settings that move on their own:
the first withdrawal's wait (``payout_first_hold_s``), the rate lock after a
stop (``stopped_lock_s``, migration 216) and the zero-balance hold
(``zero_balance_hold_s``).

This module is the part with no database: the guards (the database refuses
the same, migration 224's CHECKs) and the written copy of the settings in
force (``core/billing_terms_in_force.json``) that copy which cannot read the
database renders from: the frontend build, the public docs, the Stripe
product text and ``core/release_facts.py``. ``api/scripts/
snapshot_take_in_force.py`` writes it with the take's copy. Money moves only on
values read from the database, never from this copy.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from config_rules import Rule, first_broken

MICROS_PER_CAD = 1_000_000
MICROS_PER_CENT = MICROS_PER_CAD // 100
DAY_S = 86_400
BP = 10_000

#: Decision 6 (2026-12-19): the withdrawal minimum stays between $12 and $20.
PAYOUT_MINIMUM_FLOOR_MICROS = 12 * MICROS_PER_CAD
PAYOUT_MINIMUM_CEILING_MICROS = 20 * MICROS_PER_CAD

#: The largest single top-up: an operational limit (fraud and chargeback
#: exposure), not a pricing setting (``billing/decisions.py``,
#: ``OPERATIONAL_LIMITS``). It lives here so the config's smallest top-up is
#: held under it: a minimum above it would refuse every payment.
MAX_TOPUP_MICROS = 10_000 * MICROS_PER_CAD

#: The written copy of the settings in force.
IN_FORCE_COPY = Path(__file__).resolve().with_name("billing_terms_in_force.json")

_INTEGER_MAX = 2**31 - 1


class BillingTermsError(ValueError):
    """Settings the rules refuse; the message says which guard."""


_SECOND_EMAIL = "zero_balance_second_email_s is whole days above 0 and before the hold ends"

#: The guards on these settings, in the order they are checked (``core/config_rules.py``).
#: Migration 224's CHECKs hold the database to the same.
RULES: tuple[Rule, ...] = (
    Rule(
        ("payout_minimum_micros",),
        "payout_minimum_micros is from $12 to $20 (owner decision 6); "
        "another value needs a new decision first",
        least=PAYOUT_MINIMUM_FLOOR_MICROS,
        most=PAYOUT_MINIMUM_CEILING_MICROS,
    ),
    Rule(("payout_minimum_micros",), "payout_minimum_micros is whole cents", step=MICROS_PER_CENT),
    Rule(("payout_first_hold_s",), "payout_first_hold_s is 0 or more", least=0, most=_INTEGER_MAX),
    Rule(
        ("payout_review_floor_micros",),
        "payout_review_floor_micros is above 0, in whole cents",
        least=1,
        step=MICROS_PER_CENT,
    ),
    Rule(
        ("payout_review_multiple_bp",),
        "payout_review_multiple_bp is at least 10000 (one times the largest paid)",
        least=BP,
        most=_INTEGER_MAX,
    ),
    Rule(
        ("zero_balance_hold_s",),
        "zero_balance_hold_s is whole days above 0",
        least=1,
        most=_INTEGER_MAX,
        step=DAY_S,
    ),
    Rule(("zero_balance_second_email_s",), _SECOND_EMAIL, least=1, step=DAY_S),
    Rule(
        ("zero_balance_second_email_s", "zero_balance_hold_s"),
        _SECOND_EMAIL,
        holds=lambda v: v["zero_balance_second_email_s"] < v["zero_balance_hold_s"],
    ),
    Rule(("volume_storage_rate_micros",), "volume_storage_rate_micros is above 0", least=1),
    Rule(
        ("min_credit_purchase_micros",),
        "min_credit_purchase_micros is above 0 and at most the largest top-up "
        f"(${MAX_TOPUP_MICROS // MICROS_PER_CAD}), in whole cents; above it every "
        "payment would be refused",
        least=1,
        most=MAX_TOPUP_MICROS,
        step=MICROS_PER_CENT,
    ),
    Rule(
        ("failure_credit_hours",), "failure_credit_hours is 0 or more", least=0, most=_INTEGER_MAX
    ),
)


def _whole(value: Any, what: str) -> int:
    if type(value) is not int:
        raise BillingTermsError(f"{what} is a whole number")
    return value


@dataclass(frozen=True)
class BillingTerms:
    """One config's billing settings beside the engine and the take."""

    payout_minimum_micros: int
    payout_first_hold_s: int
    payout_review_floor_micros: int
    payout_review_multiple_bp: int
    zero_balance_hold_s: int
    zero_balance_second_email_s: int
    volume_storage_rate_micros: int
    min_credit_purchase_micros: int
    failure_credit_hours: int

    def __post_init__(self) -> None:
        for spec in fields(self):
            _whole(getattr(self, spec.name), spec.name)
        broken = first_broken(RULES, asdict(self))
        if broken is not None:
            raise BillingTermsError(broken.says)

    def review_ceiling_micros(self, largest_paid_micros: int) -> int:
        """The most a provider withdraws without a review: the floor, or the multiple of their largest paid."""
        return max(
            self.payout_review_floor_micros,
            int(largest_paid_micros) * self.payout_review_multiple_bp // BP,
        )

    def failure_credit_micros(self, hourly_micros: int) -> int:
        """A failure credit before it is capped at what the rental cost: hours at its rate."""
        return int(hourly_micros) * self.failure_credit_hours

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BillingTerms:
        missing = [spec.name for spec in fields(cls) if spec.name not in data]
        if missing:
            raise BillingTermsError("the billing terms name no " + ", ".join(missing))
        return cls(**{spec.name: data[spec.name] for spec in fields(cls)})


#: Every setting, in the order the config names them.
FIELDS: tuple[str, ...] = tuple(spec.name for spec in fields(BillingTerms))


def days(seconds: int) -> int | float:
    """Seconds as days, as copy writes them: 604800 is 7, 302400 is 3.5."""
    whole, rest = divmod(int(seconds), DAY_S)
    return whole if rest == 0 else int(seconds) / DAY_S


def cad(micros: int) -> int | float:
    """Micros as a CAD figure for copy: 20000000 is 20, 1500000 is 1.5."""
    whole, rest = divmod(int(micros), MICROS_PER_CAD)
    return whole if rest == 0 else int(micros) / MICROS_PER_CAD


# ── The variables these settings came from ───────────────────────────


def _env_decimal(raw: str, name: str):
    from decimal import Decimal, InvalidOperation

    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise BillingTermsError(f"{name}={raw!r} is not a number") from exc
    if not value.is_finite():
        raise BillingTermsError(f"{name}={raw!r} is not a number")
    return value


def _env_cad(raw: str, name: str) -> int:
    micros = int(_env_decimal(raw, name) * MICROS_PER_CAD)
    if micros <= 0 or micros % MICROS_PER_CENT:
        raise BillingTermsError(f"{name} must be a positive amount in whole cents; got {raw!r}")
    return micros


def _env_days(raw: str, name: str) -> int:
    return max(0, int(_env_decimal(raw, name) * DAY_S))


def _env_multiple(raw: str, name: str) -> int:
    from decimal import Decimal

    return int(max(Decimal(1), _env_decimal(raw, name)) * BP)


#: The environment variables that set these before migration 224, by the
#: setting each became and how the code read it. Migration 224 seeded every
#: config from them; nothing reads them for money after that. The API's
#: startup check reports one that is set to a value other than the config in
#: force (``control_plane/startup_validation.py``).
BOOTSTRAP_VARIABLES: dict[str, tuple[str, Any]] = {
    "XCELSIOR_PAYOUT_MIN_CAD": ("payout_minimum_micros", _env_cad),
    "XCELSIOR_WISE_MIN_PAYOUT_CAD": ("payout_minimum_micros", _env_cad),
    "XCELSIOR_PAYOUT_FIRST_HOLD_DAYS": ("payout_first_hold_s", _env_days),
    "XCELSIOR_PAYOUT_REVIEW_FLOOR_CAD": ("payout_review_floor_micros", _env_cad),
    "XCELSIOR_PAYOUT_REVIEW_MULTIPLE": ("payout_review_multiple_bp", _env_multiple),
}


def bootstrap_values(environ: Mapping[str, str]) -> dict[str, tuple[str, int]]:
    """``{variable: (setting, value)}`` for each bootstrap variable set in ``environ``.

    Empty is unset. A value the code would have refused raises
    :class:`BillingTermsError`.
    """
    found: dict[str, tuple[str, int]] = {}
    for name, (setting, parse) in BOOTSTRAP_VARIABLES.items():
        raw = str(environ.get(name, "") or "").strip()
        if raw:
            found[name] = (setting, parse(raw, name))
    return found


@dataclass(frozen=True)
class BillingTermsCopy:
    """The written copy: the settings and the config version they were read from."""

    terms: BillingTerms
    config_version: int

    def to_json(self) -> str:
        return (
            json.dumps(
                {
                    "$comment": (
                        "The billing settings in force, written by "
                        "api/scripts/snapshot_take_in_force.py from the pricing config the live "
                        "price book was published with. Copy that cannot read the database "
                        "renders from it. Do not edit: write it again from the database."
                    ),
                    "config_version": self.config_version,
                    **self.terms.to_dict(),
                },
                indent=2,
            )
            + "\n"
        )


def load_in_force_copy(path: Path = IN_FORCE_COPY) -> BillingTermsCopy:
    data = json.loads(path.read_text(encoding="utf-8"))
    version = data.get("config_version")
    if type(version) is not int or version < 1:
        raise BillingTermsError(f"{path} names no config version")
    return BillingTermsCopy(terms=BillingTerms.from_dict(data), config_version=version)
