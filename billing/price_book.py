"""The daily price book: compute it, publish it, read its history.

The rules are the definitive billing rules, "How the engine computes a rate",
"How often prices change", "Launch overrides" and "Market data"; this module
applies them and does not restate them. It is the only code that writes the
price book tables (migration 212).

Two halves, kept apart on purpose:

* :func:`compute_book` is pure. It takes the settings and one
  :class:`GpuTypeInputs` per GPU type and returns the rows and the alerts, with
  no database and no clock, so the same inputs always give the same book.
* :func:`publish_slot` gathers those inputs and publishes the result in one
  transaction: the new book, its rows and the live pointer move together, or
  nothing does. A slot has one book (``uq_price_books_slot``), so a second
  publish for the same slot changes nothing. :func:`republish` is the rollback:
  it publishes a copy of an older book.

The engine's settings are a ``pricing_configs`` row. A change is a new row
(:func:`create_config`, previewed first by :func:`preview_config`), and the
publish computes the next book with the newest one ready by its publish time
(:func:`settings_to_publish`). Everything that charges, pays or locks
reads the config in force (:func:`in_force`): the one the live book was
published with, so a new config takes effect at the next publish for every
reader at once.

Nothing reads the book for a launch, a quote or a bill yet; launch and billing
switch to it together in a later release.

Every amount is integer micros (``money.MICROS_PER_CAD``) and every rate in the
book is whole cents. Every time is UTC; only the publish time is set in a local
time zone, and :func:`slot_on_or_before` turns it into the UTC instant.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta, timezone
from fractions import Fraction
from statistics import median
from typing import Any
from zoneinfo import ZoneInfo

from billing_terms import FIELDS as BILLING_TERMS_FIELDS
from billing_terms import RULES as BILLING_TERMS_RULES
from billing_terms import BillingTerms, BillingTermsError
from config_rules import Rule, first_broken
from money import MICROS_PER_CAD
from take_terms import RULES as TAKE_RULES
from take_terms import LEVELS, TakeTerms, TakeTermsError, load_in_force_copy

log = logging.getLogger("xcelsior.price_book")

#: The quality tiers, lowest first. Migration 212 spells the same names in its
#: CHECK constraints; ``tests/test_the_daily_price_book.py`` keeps them equal.
TIERS: tuple[str, ...] = ("community", "standard", "pro", "secure")

MICROS_PER_CENT = MICROS_PER_CAD // 100
BP = 10_000

#: How far back the fleet is read for the utilization nudge.
UTILIZATION_WINDOW = timedelta(hours=24)

#: Alert kinds this module raises (``ops_alerts``, source ``scheduler``).
ALERT_HELD = "price_book_gpu_type_held"
ALERT_FLOOR_OVER_CEILING = "price_book_floor_over_ceiling"
ALERT_STALE = "price_book_stale"
STALE_SUBJECT = "live"


class PriceBookError(ValueError):
    """A price book request the rules refuse; the message says which rule."""


# ── The pure engine ───────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Settings:
    """One ``pricing_configs`` version, as the engine uses it."""

    config_version: int
    publish_local_time: time
    publish_time_zone: str
    deadband_bp: int
    max_step_bp: int
    target_discount_bp: int
    nudge_bp: int
    busy_above_bp: int
    quiet_below_bp: int
    ceiling_ratio_bp: int
    reference_max_age_days: int
    multipliers_bp: Mapping[str, int]
    stale_after_s: int
    #: How long a run's rates stay locked after it ends (migration 216): a
    #: start within it changes nothing; a later one takes that day's rate.
    stopped_lock_s: int
    #: What a stopped instance's stored disk costs per GB-month (migration
    #: 217); a disk keeps the rate of the day it stopped for ``stopped_lock_s``.
    disk_storage_rate_micros: int
    #: The take (migration 221, ``core/take_terms.py``): the flat take, the
    #: ladder switch, and one take per ladder level. ``billing/take_rate.py``
    #: decides a run's take from them.
    take_rate_bp: int
    take_ladder_on: bool
    take_ladder_bp: Mapping[str, int]
    #: The billing settings beside the engine and the take (migration 224,
    #: ``core/billing_terms.py``): payouts, the zero-balance hold, volume
    #: storage, the smallest top-up and the failure credit.
    payout_minimum_micros: int
    payout_first_hold_s: int
    payout_review_floor_micros: int
    payout_review_multiple_bp: int
    zero_balance_hold_s: int
    zero_balance_second_email_s: int
    volume_storage_rate_micros: int
    min_credit_purchase_micros: int
    failure_credit_hours: int

    @property
    def billing_terms(self) -> BillingTerms:
        """This config's settings beside the engine and the take."""
        return BillingTerms(**{name: getattr(self, name) for name in BILLING_TERMS_FIELDS})


@dataclass(frozen=True, slots=True)
class Reference:
    price_micros: int
    observed_on: date


@dataclass(frozen=True, slots=True)
class Row:
    """One ``price_rows`` row."""

    gpu_type_id: int
    tier: str
    list_rate_micros: int
    base_rate_micros: int
    payout_topup_micros: int
    set_by_hand: bool
    carried_over: bool
    market_ref_micros: int | None
    floor_micros: int
    ceiling_micros: int | None
    busy_bp: int | None


@dataclass(frozen=True, slots=True)
class GpuTypeInputs:
    """Everything the engine reads for one GPU type on one publish."""

    gpu_type_id: int
    floor_micros: int | None
    references: Sequence[Reference] = ()
    busy_bp: int | None = None
    #: The live book's rows for this GPU type, one per tier, or empty.
    previous: Sequence[Row] = ()
    #: Pinned list rates and payout top-ups in force, by tier.
    pins: Mapping[str, int] = field(default_factory=dict)
    topups: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Alert:
    kind: str
    gpu_type_id: int
    summary: str


@dataclass(frozen=True, slots=True)
class Book:
    rows: tuple[Row, ...]
    alerts: tuple[Alert, ...]
    #: GPU types that kept their previous rows (or have none), with the reason.
    held: Mapping[int, str]


def round_to_cent(amount: Fraction | int) -> int:
    """Micros rounded half up to whole cents."""
    cents = Fraction(amount) / MICROS_PER_CENT
    return int((cents + Fraction(1, 2)) // 1) * MICROS_PER_CENT


def cents_down(amount: Fraction | int) -> int:
    """Micros rounded down to whole cents."""
    return int(Fraction(amount) // MICROS_PER_CENT) * MICROS_PER_CENT


def market_reference(references: Iterable[Reference], on: date, max_age_days: int) -> Fraction:
    """The median of the references seen within ``max_age_days`` of ``on``.

    Raises ``PriceBookError`` when none is left.
    """
    oldest = on - timedelta(days=max_age_days)
    prices = [Fraction(r.price_micros) for r in references if oldest <= r.observed_on <= on]
    if not prices:
        raise PriceBookError(f"no market reference seen in the last {max_age_days} days")
    return Fraction(median(prices))


def nudge_sign(busy_bp: int | None, settings: Settings) -> int:
    """+1 above the busy line, -1 below the quiet line, else 0 (and 0 with no reading)."""
    if busy_bp is None:
        return 0
    if busy_bp > settings.busy_above_bp:
        return 1
    if busy_bp < settings.quiet_below_bp:
        return -1
    return 0


def base_rate(
    settings: Settings,
    *,
    reference: Fraction,
    floor_micros: int,
    previous_base_micros: int | None,
    busy_bp: int | None,
) -> tuple[int, int, bool]:
    """``(base, ceiling, floor_over_ceiling)`` for one GPU type, in whole cents.

    A publish moves the base toward its target by at most ``max_step_bp``. Where
    that step is too small to change a whole cent, the base moves one cent, or
    a rate under about ten cents would stay where it is whatever the market does.
    """
    target = (
        reference
        * Fraction(BP - settings.target_discount_bp, BP)
        * Fraction(BP + nudge_sign(busy_bp, settings) * settings.nudge_bp, BP)
    )
    if previous_base_micros is None:
        moved = target
    else:
        previous = Fraction(previous_base_micros)
        change = target / previous - 1
        if abs(change) < Fraction(settings.deadband_bp, BP):
            change = Fraction(0)
        step = Fraction(settings.max_step_bp, BP)
        moved = previous * (1 + max(-step, min(step, change)))
        if change and round_to_cent(moved) == previous_base_micros:
            goal = round_to_cent(target)
            if goal != previous_base_micros:
                one_cent = MICROS_PER_CENT if goal > previous_base_micros else -MICROS_PER_CENT
                moved = previous + one_cent
    ceiling = cents_down(reference * Fraction(settings.ceiling_ratio_bp, BP))
    if floor_micros > ceiling:
        return ceiling, ceiling, True
    return round_to_cent(min(Fraction(ceiling), max(Fraction(floor_micros), moved))), ceiling, False


def _carried(previous: Sequence[Row]) -> list[Row]:
    return [
        Row(
            gpu_type_id=row.gpu_type_id,
            tier=row.tier,
            list_rate_micros=row.list_rate_micros,
            base_rate_micros=row.base_rate_micros,
            payout_topup_micros=row.payout_topup_micros,
            set_by_hand=row.set_by_hand,
            carried_over=True,
            market_ref_micros=row.market_ref_micros,
            floor_micros=row.floor_micros,
            ceiling_micros=row.ceiling_micros,
            busy_bp=row.busy_bp,
        )
        for row in previous
    ]


def _gpu_type_rows(settings: Settings, item: GpuTypeInputs, on: date) -> tuple[list[Row], bool]:
    """The fresh rows for one GPU type and whether its floor crossed its ceiling.

    Raises ``PriceBookError`` when the GPU type cannot be priced today.
    """
    if item.floor_micros is None:
        raise PriceBookError("no price floor is set")
    reference = market_reference(item.references, on, settings.reference_max_age_days)
    previous_base = item.previous[0].base_rate_micros if item.previous else None
    base, ceiling, crossed = base_rate(
        settings,
        reference=reference,
        floor_micros=item.floor_micros,
        previous_base_micros=previous_base,
        busy_bp=item.busy_bp,
    )
    # The every-tier floor follows the base clamp: where the floor is over the
    # ceiling, the ceiling wins for every tier too.
    tier_floor = min(item.floor_micros, ceiling)
    rows: list[Row] = []
    for tier in TIERS:
        computed = max(
            tier_floor, round_to_cent(base * Fraction(settings.multipliers_bp[tier], BP))
        )
        pinned = item.pins.get(tier)
        if pinned is not None and pinned < tier_floor:
            raise PriceBookError(f"the {tier} pin is under the floor")
        rows.append(
            Row(
                gpu_type_id=item.gpu_type_id,
                tier=tier,
                list_rate_micros=computed if pinned is None else pinned,
                base_rate_micros=base,
                payout_topup_micros=item.topups.get(tier, 0),
                set_by_hand=pinned is not None,
                carried_over=False,
                market_ref_micros=round_to_cent(reference),
                floor_micros=item.floor_micros,
                ceiling_micros=ceiling,
                busy_bp=item.busy_bp,
            )
        )
    rates = [row.list_rate_micros for row in rows]
    if any(lower > higher for lower, higher in zip(rates, rates[1:])):
        raise PriceBookError("the tiers' rates are out of order")
    return rows, crossed


def compute_book(settings: Settings, inputs: Iterable[GpuTypeInputs], on: date) -> Book:
    """The book for the publish slot on ``on``: one row per GPU type and tier.

    A GPU type that cannot be priced keeps its previous rows, marked carried
    over, or stays out of the book if it has none; every other GPU type is
    priced normally. Each held GPU type and each floor over its ceiling is an
    alert.
    """
    rows: list[Row] = []
    alerts: list[Alert] = []
    held: dict[int, str] = {}
    for item in sorted(inputs, key=lambda i: i.gpu_type_id):
        try:
            fresh, crossed = _gpu_type_rows(settings, item, on)
        except PriceBookError as exc:
            reason = str(exc)
            held[item.gpu_type_id] = reason
            kept = "keeps its previous rates" if item.previous else "has no rates yet"
            alerts.append(
                Alert(ALERT_HELD, item.gpu_type_id, f"GPU type {item.gpu_type_id} {kept}: {reason}")
            )
            rows.extend(_carried(item.previous))
            continue
        if crossed:
            alerts.append(
                Alert(
                    ALERT_FLOOR_OVER_CEILING,
                    item.gpu_type_id,
                    f"GPU type {item.gpu_type_id}: the floor is over the ceiling, "
                    "so it is priced at the ceiling",
                )
            )
        rows.extend(fresh)
    return Book(rows=tuple(rows), alerts=tuple(alerts), held=held)


def slot_on_or_before(now: datetime, settings: Settings) -> datetime:
    """The UTC instant of the latest daily publish time at or before ``now``."""
    zone = ZoneInfo(settings.publish_time_zone)
    local_day = now.astimezone(zone).date()
    for day in (local_day, local_day - timedelta(days=1)):
        slot = datetime.combine(day, settings.publish_local_time, zone).astimezone(timezone.utc)
        if slot <= now:
            return slot
    raise AssertionError("a publish time within the last two local days is always found")


def utc_instant(at: datetime) -> str:
    """``at`` as billing writes a time: UTC, ISO-8601, to the second, ending in Z.

    A time with no zone is refused: read as local time, it would be off by the
    server's offset without anything saying so.
    """
    if at.tzinfo is None or at.utcoffset() is None:
        raise ValueError(f"{at!r} has no time zone")
    return at.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def next_slot_after(now: datetime, settings: Settings) -> datetime:
    """The UTC instant of the first daily publish time after ``now``: the next rate update."""
    zone = ZoneInfo(settings.publish_time_zone)
    local_day = now.astimezone(zone).date()
    for day in (local_day, local_day + timedelta(days=1)):
        slot = datetime.combine(day, settings.publish_local_time, zone).astimezone(timezone.utc)
        if slot > now:
            return slot
    raise AssertionError("a publish time within the next two local days is always found")


def busy_bp_from_intervals(
    window_start: datetime,
    window_end: datetime,
    devices: Iterable[tuple[datetime, datetime | None, Sequence[tuple[datetime, datetime | None]]]],
) -> int | None:
    """Share of GPU time rented in the window, in basis points, or None with no GPUs.

    Each device is ``(existed_from, retired_at, allocations)``, each allocation
    ``(allocated_at, released_at)``; an open end is the window's end. A GPU's
    overlapping allocations count once.
    """

    def clip(start: datetime, end: datetime | None, lo: datetime, hi: datetime):
        return max(start, lo), min(end or hi, hi)

    capacity = Fraction(0)
    rented = Fraction(0)
    for existed_from, retired_at, allocations in devices:
        lo, hi = clip(existed_from, retired_at, window_start, window_end)
        if hi <= lo:
            continue
        capacity += Fraction((hi - lo).total_seconds())
        spans = sorted((s, e) for s, e in (clip(a, r, lo, hi) for a, r in allocations) if e > s)
        covered_until = lo
        for start, end in spans:
            start = max(start, covered_until)
            if end > start:
                rented += Fraction((end - start).total_seconds())
                covered_until = end
    if capacity == 0:
        return None
    return int(rented * BP // capacity)


# ── Reading the database ──────────────────────────────────────────────

_SETTINGS_COLUMNS = (
    "config_version, publish_local_time, publish_time_zone, deadband_bp, max_step_bp, "
    "target_discount_bp, nudge_bp, busy_above_bp, quiet_below_bp, ceiling_ratio_bp, "
    "reference_max_age_days, community_multiplier_bp, standard_multiplier_bp, "
    "pro_multiplier_bp, secure_multiplier_bp, stale_after_s, stopped_lock_s, "
    "disk_storage_rate_micros, take_rate_bp, take_ladder_on, take_ladder_json, "
    + ", ".join(BILLING_TERMS_FIELDS)
)

_ROW_COLUMNS = (
    "gpu_type_id, tier, list_rate_micros, base_rate_micros, payout_topup_micros, "
    "set_by_hand, carried_over, market_ref_micros, floor_micros, ceiling_micros, busy_bp"
)


def _settings(row: Sequence[Any]) -> Settings:
    return Settings(
        config_version=int(row[0]),
        publish_local_time=row[1],
        publish_time_zone=str(row[2]),
        deadband_bp=int(row[3]),
        max_step_bp=int(row[4]),
        target_discount_bp=int(row[5]),
        nudge_bp=int(row[6]),
        busy_above_bp=int(row[7]),
        quiet_below_bp=int(row[8]),
        ceiling_ratio_bp=int(row[9]),
        reference_max_age_days=int(row[10]),
        multipliers_bp=dict(zip(TIERS, (int(v) for v in row[11:15]))),
        stale_after_s=int(row[15]),
        stopped_lock_s=int(row[16]),
        disk_storage_rate_micros=int(row[17]),
        take_rate_bp=int(row[18]),
        take_ladder_on=bool(row[19]),
        take_ladder_bp={str(level): int(bp) for level, bp in dict(row[20]).items()},
        **{name: int(value) for name, value in zip(BILLING_TERMS_FIELDS, row[21:], strict=True)},
    )


def _one(conn, query: str, params: Sequence[Any] = ()) -> tuple | None:
    """One row as a tuple, whatever row factory ``conn`` was opened with."""
    from psycopg.rows import tuple_row

    with conn.cursor(row_factory=tuple_row) as cur:
        return cur.execute(query, params).fetchone()


def settings_for_next_publish(conn) -> Settings:
    """The newest config: the one a new config is saved over.

    A publish uses it once it is ready (:func:`settings_to_publish`), and the
    first one uses it whatever its age. Everything that charges, pays or locks
    reads :func:`settings_in_force` instead, so a new config changes nothing
    until a book is published with it.
    """
    row = _one(
        conn,
        f"SELECT {_SETTINGS_COLUMNS} FROM pricing_configs ORDER BY config_version DESC LIMIT 1",
    )
    if row is None:
        raise PriceBookError("no pricing config exists")
    return _settings(row)


def settings_of_version(conn, config_version: int) -> Settings:
    """One config by its version; an unknown version is refused, never guessed."""
    row = _one(
        conn,
        f"SELECT {_SETTINGS_COLUMNS} FROM pricing_configs WHERE config_version = %s",
        (int(config_version),),
    )
    if row is None:
        raise PriceBookError(f"pricing config {int(config_version)} does not exist")
    return _settings(row)


def in_force(conn) -> tuple[int | None, Settings]:
    """``(live book version, config in force)``: the one definition of "the config in force".

    The config in force is the config the live book was published with, so a
    new config takes effect at the next publish, the same moment for the
    rates, the rate lock, stored disks and the take. Before the first book is
    published nothing has been priced, and the config the first publish will
    use is the one in force; the book version is then None.
    """
    row = _one(
        conn,
        f"""SELECT l.book_version, {", ".join("c." + c.strip() for c in _SETTINGS_COLUMNS.split(","))}
              FROM live_price_book l
              JOIN price_books b ON b.book_version = l.book_version
              JOIN pricing_configs c ON c.config_version = b.config_version""",
    )
    if row is None:
        return None, settings_for_next_publish(conn)
    return int(row[0]), _settings(row[1:])


def settings_in_force(conn) -> Settings:
    """The config in force (:func:`in_force`)."""
    return in_force(conn)[1]


@dataclass(frozen=True)
class Stretch:
    """A stretch of time, in unix seconds, over which one config was in force."""

    start: float
    end: float
    book_version: int | None
    settings: Settings


def in_force_over(conn, start: float, end: float) -> list[Stretch]:
    """The configs in force over ``[start, end)``, in order: :func:`in_force` over time.

    A config is in force from the moment the book published with it goes live,
    and every book goes live in the transaction that writes it (:func:`publish`,
    :func:`copy_book`), so a book's ``published_at`` is that moment. A meter
    billing a span that waited through a publish (its owner suspended, say)
    prices each stretch at the config in force over it, never the newest config
    for time before it. A span that began before the first book takes the first
    book's config, the one that was waiting for it; with no book at all, the
    config the first publish will use, as :func:`in_force` does.
    """
    if not end > start:
        raise ValueError(f"no time between {start!r} and {end!r}")
    columns = ", ".join("c." + c.strip() for c in _SETTINGS_COLUMNS.split(","))
    books = f"""SELECT b.book_version, EXTRACT(EPOCH FROM b.published_at)::float8 AS at, {columns}
                  FROM price_books b
                  JOIN pricing_configs c ON c.config_version = b.config_version"""
    from psycopg.rows import tuple_row

    with conn.cursor(row_factory=tuple_row) as cur:  # whatever row factory conn has
        rows = cur.execute(
            f"""SELECT * FROM (
                (SELECT * FROM ({books}) s WHERE s.at <= %(start)s
                  ORDER BY s.at DESC, s.book_version DESC LIMIT 1)
                UNION ALL
                (SELECT * FROM ({books}) s WHERE s.at > %(start)s AND s.at < %(end)s)
            ) found ORDER BY found.at, found.book_version""",
            {"start": float(start), "end": float(end)},
        ).fetchall()
    if not rows:
        return [Stretch(float(start), float(end), None, settings_for_next_publish(conn))]
    stretches: list[Stretch] = []
    for book_version, at, *values in rows:
        begins = float(start) if not stretches else float(at)
        if stretches:
            stretches[-1] = replace(stretches[-1], end=begins)
        stretches.append(Stretch(begins, float(end), int(book_version), _settings(values)))
    return stretches


def rate_over(
    conn, start: float, end: float, rate: Callable[[Settings], int]
) -> tuple[int, int | None, float]:
    """``(rate, book version, until)``: what ``rate`` reads from the config in force
    at ``start``, the book that config was live in, and the first moment before
    ``end`` a publish changed that rate, else ``end``.

    A meter bills ``[start, until)`` at that rate and leaves the rest to a later
    slice, so no slice is at two rates (:func:`in_force_over`).
    """
    stretches = in_force_over(conn, start, end)
    first = stretches[0]
    value = int(rate(first.settings))
    until = next((s.start for s in stretches[1:] if int(rate(s.settings)) != value), float(end))
    return value, first.book_version, until


def billing_terms_in_force(conn=None) -> BillingTerms:
    """The billing settings of the config in force (``core/billing_terms.py``).

    Every reader of a payout term, the zero-balance hold, the volume rate, the
    smallest top-up or the failure credit calls this (or
    :func:`billing_terms_of_version` for a record that froze its config), so a
    new config changes them all at the next publish. With no ``conn`` it reads
    on a connection of its own.
    """
    if conn is not None:
        return settings_in_force(conn).billing_terms
    from db import pg_connection

    with pg_connection() as own:
        return settings_in_force(own).billing_terms


def billing_terms_of_version(conn, config_version: int) -> BillingTerms:
    """The billing settings of one config; an unknown version is refused, never guessed."""
    return settings_of_version(conn, config_version).billing_terms


def config_version_of_book(conn, book_version: int) -> int:
    """The config a price book was published with; an unknown book is refused."""
    row = _one(
        conn,
        "SELECT config_version FROM price_books WHERE book_version = %s",
        (int(book_version),),
    )
    if row is None:
        raise PriceBookError(f"price book {int(book_version)} does not exist")
    return int(row[0])


#: The definitive billing rules, "The take rate and the host ladder",
#: "Changing it": hosts get 30 days' notice of a change to the take, and it
#: applies to new rentals only. A config that changes what any ladder level is
#: taken is not published until this long after hosts were first told of that
#: take, which is when the first config naming it was saved.
TAKE_NOTICE = timedelta(days=30)


def _takes(settings: Settings) -> dict[str, int]:
    """What each ladder level is taken under ``settings``: what notice is owed on.

    Turning the switch with every level at the flat take, or editing a level
    while the switch is off, changes no host's take and owes no notice.
    """
    return _terms(settings).by_level()


@dataclass(frozen=True, slots=True)
class Waiting:
    """A config saved since the one in force."""

    settings: Settings
    saved_at: datetime
    #: When the notice its take owes ends; None when it changes no take.
    notice_ends: datetime | None

    @property
    def ready_at(self) -> datetime:
        """The first moment a publish time may use it: once it is saved and its notice is over."""
        return self.saved_at if self.notice_ends is None else max(self.saved_at, self.notice_ends)


def _waiting(conn, current: Settings) -> list[Waiting]:
    """Every config newer than ``current`` (in force), newest first, with when its notice ends.

    None when its take is the one in force. Otherwise the notice runs from the
    oldest config of the unbroken run of versions, ending at this one, that
    all name this take: a config saved over a waiting take change (to fix a
    disk rate, say) keeps that change's notice, and one that puts the take
    back ends it, so a later change starts a new one.
    """
    from psycopg.rows import tuple_row

    with conn.cursor(row_factory=tuple_row) as cur:
        rows = cur.execute(
            f"SELECT created_at, {_SETTINGS_COLUMNS} FROM pricing_configs "
            "WHERE config_version > %s ORDER BY config_version",
            (current.config_version,),
        ).fetchall()
    in_force_takes = _takes(current)
    previous, told_at = in_force_takes, None
    waiting: list[Waiting] = []
    for row in rows:
        settings = _settings(row[1:])
        takes = _takes(settings)
        if takes == in_force_takes:
            told_at = None
        elif told_at is None or takes != previous:
            told_at = row[0]
        previous = takes
        waiting.append(
            Waiting(settings, row[0], None if told_at is None else told_at + TAKE_NOTICE)
        )
    return waiting[::-1]


def _turns(conn) -> list[tuple[datetime | None, Settings]]:
    """Which config the publish times use, over time: ``(from, config)``, oldest first.

    The config in force to begin with (from None), then each newer one from
    the moment it is ready (:attr:`Waiting.ready_at`) until a newer one is. A
    config sets both what a book is computed with and the time of day it is
    published at, so this is the one place that says when each takes over.
    Before any book is live nothing is in force and nothing is owed notice, so
    the newest config has every turn.
    """
    live, current = in_force(conn)
    if live is None:
        return [(None, settings_for_next_publish(conn))]
    turns: list[tuple[datetime | None, Settings]] = [(None, current)]
    waiting = _waiting(conn, current)
    for ready_at in sorted({w.ready_at for w in waiting}):
        newest = next(w.settings for w in waiting if w.ready_at <= ready_at)
        if newest.config_version != turns[-1][1].config_version:
            turns.append((ready_at, newest))
    return turns


def settings_to_publish(conn, at: datetime) -> Settings:
    """The config the book of the publish time ``at`` is computed with.

    The newest config that was saved by ``at`` and whose take hosts had had
    :data:`TAKE_NOTICE` of by then, and at the latest the config in force. A
    config saved after a publish time waits for the next one, however late
    that book is written, so it takes effect when its preview said.
    """
    return [settings for since, settings in _turns(conn) if since is None or since <= at][-1]


def next_publish(conn, now: datetime) -> tuple[datetime, Settings]:
    """The first publish time after ``now``, and the config its book will use."""
    turns = _turns(conn)
    for n, (since, settings) in enumerate(turns):
        until = turns[n + 1][0] if n + 1 < len(turns) else None
        if until is not None and until <= now:
            continue
        slot = next_slot_after(now if since is None else max(now, since), settings)
        if until is None or slot < until:
            return slot, settings
    raise AssertionError("the last config's turn has no end")


def due_slot(conn, now: datetime) -> datetime:
    """The latest publish time that has come round by ``now``: the book that is due.

    A new config's publish times count only from when it is ready. Counted
    before that, a changed time of day would find yesterday's at the new time
    without a book, and publish it at once.
    """
    before = now
    for since, settings in reversed(_turns(conn)):
        if since is not None and since > now:
            continue
        slot = slot_on_or_before(before, settings)
        if since is None or slot >= since:
            return slot
        before = since
    raise AssertionError("the config in force has the first turn")


def _row(values: Sequence[Any]) -> Row:
    return Row(*values)


def _live_version(conn, *, lock: bool = False) -> int | None:
    row = conn.execute(
        "SELECT book_version FROM live_price_book" + (" FOR UPDATE" if lock else "")
    ).fetchone()
    return None if row is None else int(row[0])


def _rows_of(conn, book_version: int | None) -> list[Row]:
    if book_version is None:
        return []
    return [
        _row(values)
        for values in conn.execute(
            f"SELECT {_ROW_COLUMNS} FROM price_rows WHERE book_version = %s "
            "ORDER BY gpu_type_id, array_position(%s::text[], tier)",
            (book_version, list(TIERS)),
        ).fetchall()
    ]


def _fleet_busy(conn, slot_at: datetime) -> dict[tuple[str, int], int | None]:
    """Utilization per (GPU model, VRAM GB) over the window ending at ``slot_at``.

    Physical GPUs only, measured from each GPU's existence and its allocations;
    a GPU type shares the reading of every GPU of its model and VRAM.
    """
    from pricing_reference import parse_gpu_name

    start = slot_at - UTILIZATION_WINDOW
    devices = conn.execute(
        """SELECT d.gpu_device_id, d.model, d.total_vram_mb, d.created_at, d.retired_at
             FROM host_gpu_devices d
            WHERE d.parent_gpu_device_id IS NULL
              AND d.created_at < %s AND (d.retired_at IS NULL OR d.retired_at > %s)""",
        (slot_at, start),
    ).fetchall()
    allocations: dict[Any, list[tuple[datetime, datetime | None]]] = {}
    for device_id, allocated_at, released_at in conn.execute(
        """SELECT gpu_device_id, allocated_at, released_at
             FROM gpu_device_allocations
            WHERE allocated_at < %s AND (released_at IS NULL OR released_at > %s)""",
        (slot_at, start),
    ).fetchall():
        allocations.setdefault(device_id, []).append((allocated_at, released_at))
    grouped: dict[tuple[str, int], list] = {}
    for device_id, model, vram_mb, created_at, retired_at in devices:
        key = (parse_gpu_name(str(model or ""))[0], round(int(vram_mb or 0) / 1024))
        grouped.setdefault(key, []).append((created_at, retired_at, allocations.get(device_id, ())))
    return {key: busy_bp_from_intervals(start, slot_at, group) for key, group in grouped.items()}


def gather_inputs(
    conn, slot_at: datetime, on: date, live_version: int | None
) -> list[GpuTypeInputs]:
    """Every active GPU type's inputs for the publish at ``slot_at`` on local day ``on``."""
    from pricing_reference import parse_gpu_name

    types = conn.execute("""SELECT gpu_type_id, gpu_model, vram_gb, price_floor_micros
             FROM gpu_types WHERE active ORDER BY gpu_type_id""").fetchall()
    references: dict[int, list[Reference]] = {}
    for gpu_type_id, price, observed_on in conn.execute(
        """SELECT gpu_type_id, price_micros, observed_on FROM market_references
            WHERE observed_on <= %s""",
        (on,),
    ).fetchall():
        references.setdefault(int(gpu_type_id), []).append(Reference(int(price), observed_on))
    pins: dict[int, dict[str, int]] = {}
    topups: dict[int, dict[str, int]] = {}
    for gpu_type_id, tier, kind, amount in conn.execute(
        """SELECT gpu_type_id, tier, kind, amount_micros FROM price_overrides
            WHERE removed_at IS NULL AND starts_at <= %s AND expires_at > %s
            ORDER BY created_at""",
        (slot_at, slot_at),
    ).fetchall():
        target = pins if kind == "pin" else topups
        target.setdefault(int(gpu_type_id), {})[str(tier)] = int(amount)
    previous: dict[int, list[Row]] = {}
    for row in _rows_of(conn, live_version):
        previous.setdefault(row.gpu_type_id, []).append(row)
    busy = _fleet_busy(conn, slot_at)
    return [
        GpuTypeInputs(
            gpu_type_id=int(gpu_type_id),
            floor_micros=None if floor is None else int(floor),
            references=tuple(references.get(int(gpu_type_id), ())),
            busy_bp=busy.get((parse_gpu_name(str(model))[0], int(vram_gb))),
            previous=tuple(previous.get(int(gpu_type_id), ())),
            pins=pins.get(int(gpu_type_id), {}),
            topups=topups.get(int(gpu_type_id), {}),
        )
        for gpu_type_id, model, vram_gb, floor in types
    ]


# ── Publishing ────────────────────────────────────────────────────────


def _insert_rows(conn, book_version: int, rows: Iterable[Row]) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            f"INSERT INTO price_rows (book_version, {_ROW_COLUMNS}) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            [
                (
                    book_version,
                    row.gpu_type_id,
                    row.tier,
                    row.list_rate_micros,
                    row.base_rate_micros,
                    row.payout_topup_micros,
                    row.set_by_hand,
                    row.carried_over,
                    row.market_ref_micros,
                    row.floor_micros,
                    row.ceiling_micros,
                    row.busy_bp,
                )
                for row in rows
            ],
        )


def _move_live_pointer(conn, book_version: int) -> None:
    conn.execute(
        """INSERT INTO live_price_book (singleton, book_version) VALUES (TRUE, %s)
           ON CONFLICT (singleton) DO UPDATE
               SET book_version = EXCLUDED.book_version, moved_at = clock_timestamp()""",
        (book_version,),
    )


def _record_alerts(conn, book: Book, gpu_type_ids: Iterable[int], at: datetime) -> None:
    from control_plane.ops_alerts import end_scheduler_alert, record_scheduler_alert

    raised = {(alert.kind, alert.gpu_type_id) for alert in book.alerts}
    for alert in book.alerts:
        record_scheduler_alert(
            conn,
            kind=alert.kind,
            subject=f"gpu_type:{alert.gpu_type_id}",
            started_at=at,
            summary=alert.summary,
            severity="warning",
        )
    for gpu_type_id in gpu_type_ids:
        for kind in (ALERT_HELD, ALERT_FLOOR_OVER_CEILING):
            if (kind, gpu_type_id) not in raised:
                end_scheduler_alert(conn, kind=kind, subject=f"gpu_type:{gpu_type_id}", ended_at=at)


def publish_slot(slot_at: datetime, *, published_by: str = "price_book_publish") -> dict:
    """Publish the book for ``slot_at``; a slot that already has one is left as it is.

    One transaction: the live pointer is locked first, so two publishers run
    one after the other, and the book, its rows, the pointer and the alerts
    commit together or not at all. The book is computed with the config that
    was ready at ``slot_at`` (:func:`settings_to_publish`), however late it is
    written.
    """
    from db import pg_transaction

    with pg_transaction() as conn:
        live = _live_version(conn, lock=True)
        existing = conn.execute(
            "SELECT book_version FROM price_books WHERE slot_at = %s", (slot_at,)
        ).fetchone()
        if existing is not None:
            return {"published": False, "book_version": int(existing[0]), "slot_at": slot_at}
        settings = settings_to_publish(conn, slot_at)
        local_day = slot_at.astimezone(ZoneInfo(settings.publish_time_zone)).date()
        inputs = gather_inputs(conn, slot_at, local_day, live)
        book = compute_book(settings, inputs, local_day)
        book_version = int(
            conn.execute(
                """INSERT INTO price_books (config_version, slot_at, published_by)
                   VALUES (%s, %s, %s) RETURNING book_version""",
                (settings.config_version, slot_at, published_by),
            ).fetchone()[0]
        )
        _insert_rows(conn, book_version, book.rows)
        _move_live_pointer(conn, book_version)
        _record_alerts(conn, book, (item.gpu_type_id for item in inputs), slot_at)
    log.info(
        "price book %s published for %s: %d rows, %d GPU types held",
        book_version,
        utc_instant(slot_at),
        len(book.rows),
        len(book.held),
    )
    return {
        "published": True,
        "book_version": book_version,
        "slot_at": slot_at,
        "rows": len(book.rows),
        "held": dict(book.held),
        "config_version": settings.config_version,
    }


def republish(book_version: int, *, published_by: str, reason: str) -> dict:
    """Roll back the rates: publish a copy of ``book_version``'s rows and make it live.

    A rollback is of prices only. The copy keeps the config in force, so it
    never brings back an older take, rate lock or disk rate: those change only
    through a new config (:func:`create_config`), with the take's notice
    (:data:`TAKE_NOTICE`). Before any book is live the copy takes the source
    book's config, as there is none in force to keep.
    """
    from db import pg_transaction

    if not reason.strip() or not published_by.strip():
        raise PriceBookError("a republish names who did it and why")
    with pg_transaction() as conn:
        live = _live_version(conn, lock=True)
        source = conn.execute(
            "SELECT config_version FROM price_books WHERE book_version = %s", (book_version,)
        ).fetchone()
        if source is None:
            raise PriceBookError(f"book {book_version} does not exist")
        kept = (
            int(source[0])
            if live is None
            else int(
                conn.execute(
                    "SELECT config_version FROM price_books WHERE book_version = %s", (live,)
                ).fetchone()[0]
            )
        )
        copy = int(
            conn.execute(
                """INSERT INTO price_books (config_version, copied_from, published_by, reason)
                   VALUES (%s, %s, %s, %s) RETURNING book_version""",
                (kept, book_version, published_by, reason),
            ).fetchone()[0]
        )
        conn.execute(
            f"""INSERT INTO price_rows (book_version, {_ROW_COLUMNS})
                SELECT %s, {_ROW_COLUMNS} FROM price_rows WHERE book_version = %s""",
            (copy, book_version),
        )
        _move_live_pointer(conn, copy)
    return {
        "published": True,
        "book_version": copy,
        "copied_from": book_version,
        "config_version": kept,
    }


def publish_due(now: datetime | None = None) -> dict:
    """The scheduled task: publish the latest slot if it has no book, then check staleness."""
    from control_plane.ops_alerts import end_scheduler_alert, record_scheduler_alert
    from db import pg_transaction

    now = now or datetime.now(timezone.utc)
    with pg_transaction() as conn:
        settings = settings_to_publish(conn, now)
        slot_at = due_slot(conn, now)
    result = publish_slot(slot_at)
    with pg_transaction() as conn:
        live = conn.execute("""SELECT b.published_at FROM live_price_book l
                 JOIN price_books b ON b.book_version = l.book_version""").fetchone()
        age = None if live is None else (now - live[0]).total_seconds()
        if age is None or age > settings.stale_after_s:
            record_scheduler_alert(
                conn,
                kind=ALERT_STALE,
                subject=STALE_SUBJECT,
                started_at=now,
                summary="The live price book is older than the stale limit",
            )
        else:
            end_scheduler_alert(conn, kind=ALERT_STALE, subject=STALE_SUBJECT, ended_at=now)
    return result


# ── Admin changes ─────────────────────────────────────────────────────


def _whole_cents(amount_micros: int, what: str) -> int:
    amount = int(amount_micros)
    if amount <= 0 or amount % MICROS_PER_CENT:
        raise PriceBookError(f"{what} must be a positive whole number of cents")
    return amount


def set_price_floor(gpu_type_id: int, floor_micros: int, *, by: str) -> None:
    from db import pg_transaction

    floor = _whole_cents(floor_micros, "a price floor")
    with pg_transaction() as conn:
        updated = conn.execute(
            """UPDATE gpu_types SET price_floor_micros = %s, updated_by = %s,
                      updated_at = clock_timestamp()
                WHERE gpu_type_id = %s""",
            (floor, by, gpu_type_id),
        ).rowcount
    if not updated:
        raise PriceBookError(f"GPU type {gpu_type_id} does not exist")


def add_gpu_type(
    gpu_model: str, vram_gb: int, form_factor: str, *, high_frequency: bool = False, by: str
) -> int:
    from db import pg_transaction
    from host_metadata import normalize_gpu_model

    gpu_model = normalize_gpu_model(gpu_model)
    if not gpu_model:
        raise PriceBookError("a GPU type names its model")
    with pg_transaction() as conn:
        row = conn.execute(
            """INSERT INTO gpu_types (gpu_model, vram_gb, form_factor, high_frequency, updated_by)
               VALUES (%s, %s, %s, %s, %s)
               ON CONFLICT ON CONSTRAINT uq_gpu_types_variant
               DO UPDATE SET active = TRUE, updated_by = EXCLUDED.updated_by,
                             updated_at = clock_timestamp()
               RETURNING gpu_type_id""",
            (gpu_model, int(vram_gb), form_factor, bool(high_frequency), by),
        ).fetchone()
    return int(row[0])


def record_market_reference(
    gpu_type_id: int,
    *,
    provider: str,
    price_micros: int,
    observed_on: date,
    source_url: str,
    by: str,
) -> int:
    from db import pg_transaction

    if int(price_micros) <= 0:
        raise PriceBookError("a market reference is a positive price")
    with pg_transaction() as conn:
        row = conn.execute(
            """INSERT INTO market_references
                   (gpu_type_id, provider, price_micros, observed_on, source_url, recorded_by)
               VALUES (%s, %s, %s, %s, %s, %s) RETURNING reference_id""",
            (gpu_type_id, provider, int(price_micros), observed_on, source_url, by),
        ).fetchone()
    return int(row[0])


def add_override(
    gpu_type_id: int,
    tier: str,
    kind: str,
    amount_micros: int,
    *,
    starts_at: datetime,
    expires_at: datetime,
    reason: str,
    by: str,
) -> int:
    """A pin or a top-up for one GPU type and tier; refused if one of that kind overlaps."""
    from db import pg_transaction

    if tier not in TIERS:
        raise PriceBookError(f"unknown tier {tier!r}")
    if kind not in ("pin", "topup"):
        raise PriceBookError(f"unknown override kind {kind!r}")
    amount = _whole_cents(amount_micros, "an override amount")
    if not reason.strip():
        raise PriceBookError("an override names its reason")
    if expires_at <= starts_at:
        raise PriceBookError("an override expires after it starts")
    with pg_transaction() as conn:
        # Overrides of one GPU type are added one at a time under its row lock.
        if (
            conn.execute(
                "SELECT 1 FROM gpu_types WHERE gpu_type_id = %s FOR UPDATE", (gpu_type_id,)
            ).fetchone()
            is None
        ):
            raise PriceBookError(f"GPU type {gpu_type_id} does not exist")
        overlap = conn.execute(
            """SELECT override_id FROM price_overrides
                WHERE gpu_type_id = %s AND tier = %s AND kind = %s AND removed_at IS NULL
                  AND starts_at < %s AND expires_at > %s""",
            (gpu_type_id, tier, kind, expires_at, starts_at),
        ).fetchone()
        if overlap is not None:
            raise PriceBookError(f"override {overlap[0]} already covers that time")
        row = conn.execute(
            """INSERT INTO price_overrides (gpu_type_id, tier, kind, amount_micros, starts_at,
                                            expires_at, reason, created_by)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING override_id""",
            (gpu_type_id, tier, kind, amount, starts_at, expires_at, reason, by),
        ).fetchone()
    return int(row[0])


def remove_override(override_id: int, *, by: str) -> None:
    from db import pg_transaction

    with pg_transaction() as conn:
        removed = conn.execute(
            """UPDATE price_overrides SET removed_at = clock_timestamp(), removed_by = %s
                WHERE override_id = %s AND removed_at IS NULL""",
            (by, override_id),
        ).rowcount
    if not removed:
        raise PriceBookError(f"override {override_id} does not exist or was already removed")


# ── Changing the config ───────────────────────────────────────────────

#: The settings a new config may change, by the names the API uses. A change
#: names only what it changes; every other setting is filled from the config
#: before it (:func:`candidate_settings`).
CONFIG_FIELDS: tuple[str, ...] = (
    "publish_local_time",
    "publish_time_zone",
    "deadband_bp",
    "max_step_bp",
    "target_discount_bp",
    "nudge_bp",
    "busy_above_bp",
    "quiet_below_bp",
    "ceiling_ratio_bp",
    "reference_max_age_days",
    "multipliers_bp",
    "stale_after_s",
    "stopped_lock_s",
    "disk_storage_rate_micros",
    "take_rate_bp",
    "take_ladder_on",
    "take_ladder_bp",
    *BILLING_TERMS_FIELDS,
)

#: Event appended with every new config (``api/analytics/contracts.py``).
CONFIG_EVENT = "pricing.v1.config_created"


class ConfigConflict(PriceBookError):
    """A config was added after the one a change was previewed against."""


#: The largest value an ``INTEGER`` config column holds; the money columns are ``BIGINT``.
_INTEGER_MAX = 2**31 - 1
_BIGINT_MAX = 2**63 - 1
_BIGINT_SETTINGS = frozenset(
    {
        "disk_storage_rate_micros",
        "payout_minimum_micros",
        "payout_review_floor_micros",
        "volume_storage_rate_micros",
        "min_credit_purchase_micros",
    }
)


def _whole(value: Any, what: str, *, most: int = _INTEGER_MAX) -> int:
    """A whole number the column can hold; a value it cannot is refused here, not by the database."""
    if type(value) is not int:
        raise PriceBookError(f"{what} is a whole number")
    if not -most - 1 <= value <= most:
        raise PriceBookError(f"{what} is out of range")
    return value


def _coerce(name: str, value: Any) -> Any:
    """One changed setting as the engine holds it, from its API form."""
    if name == "publish_local_time":
        try:
            parsed = value if isinstance(value, time) else time.fromisoformat(str(value))
        except ValueError as exc:
            raise PriceBookError("publish_local_time is a time of day such as 09:00") from exc
        if parsed.tzinfo is not None:
            raise PriceBookError("publish_local_time names no time zone; publish_time_zone does")
        return parsed
    if name == "publish_time_zone":
        zone = str(value or "").strip()
        try:
            ZoneInfo(zone)
        except (ValueError, KeyError, OSError) as exc:
            # ZoneInfoNotFoundError is a KeyError; a directory of the zone
            # database ("America") raises IsADirectoryError, an OSError.
            raise PriceBookError(f"{zone!r} is not a time zone") from exc
        return zone
    if name == "multipliers_bp":
        if not isinstance(value, Mapping) or set(value) != set(TIERS):
            raise PriceBookError(
                "multipliers_bp names one multiplier for each of " + ", ".join(TIERS)
            )
        return {tier: _whole(value[tier], f"the {tier} multiplier") for tier in TIERS}
    if name == "take_ladder_on":
        if type(value) is not bool:
            raise PriceBookError("take_ladder_on is true or false")
        return value
    if name == "take_ladder_bp":
        if not isinstance(value, Mapping):
            raise PriceBookError("take_ladder_bp names one take for each ladder level")
        return {str(level): bp for level, bp in value.items()}
    if name in _BIGINT_SETTINGS:
        return _whole(value, name, most=_BIGINT_MAX)
    return _whole(value, name)


_QUIET_BELOW_BUSY = "quiet_below_bp is below busy_above_bp, which is at most 10000"

#: The engine's guards (migrations 212, 216, 217), in the order they are
#: checked (``core/config_rules.py``). The take's are ``take_terms.RULES`` and
#: the other billing settings' ``billing_terms.RULES``.
ENGINE_RULES: tuple[Rule, ...] = (
    Rule(
        ("publish_time_zone",),
        "publish_time_zone names a time zone",
        holds=lambda v: bool(v["publish_time_zone"]),
    ),
    Rule(("deadband_bp",), "deadband_bp is from 0 to 10000", least=0, most=BP),
    Rule(("max_step_bp",), "max_step_bp is from 1 to 10000", least=1, most=BP),
    Rule(("target_discount_bp",), "target_discount_bp is from 0 to 9999", least=0, most=9999),
    Rule(("nudge_bp",), "nudge_bp is from 0 to 9999", least=0, most=9999),
    Rule(("quiet_below_bp",), _QUIET_BELOW_BUSY, least=0),
    Rule(("busy_above_bp",), _QUIET_BELOW_BUSY, most=BP),
    Rule(
        ("quiet_below_bp", "busy_above_bp"),
        _QUIET_BELOW_BUSY,
        holds=lambda v: v["quiet_below_bp"] < v["busy_above_bp"],
    ),
    Rule(("ceiling_ratio_bp",), "ceiling_ratio_bp is at least 10000", least=BP),
    Rule(("reference_max_age_days",), "reference_max_age_days is at least 1", least=1),
    Rule(
        ("multipliers_bp",),
        "the tier multipliers are above 0 and rise with the tier",
        holds=lambda v: 0
        < v["multipliers_bp"]["community"]
        < v["multipliers_bp"]["standard"]
        < v["multipliers_bp"]["pro"]
        < v["multipliers_bp"]["secure"],
    ),
    Rule(("stale_after_s",), "stale_after_s is above 0", least=1),
    Rule(("stopped_lock_s",), "stopped_lock_s is above 0", least=1),
    Rule(("disk_storage_rate_micros",), "disk_storage_rate_micros is above 0", least=1),
)

#: Every guard on a config, by setting, as the admin page shows them.
RULES: tuple[Rule, ...] = (*ENGINE_RULES, *TAKE_RULES, *BILLING_TERMS_RULES)


def _check(settings: Settings) -> None:
    """The guards migrations 212, 216, 217, 221 and 224 put on a config row, in words."""
    broken = first_broken(ENGINE_RULES, {name: getattr(settings, name) for name in CONFIG_FIELDS})
    if broken is not None:
        raise PriceBookError(broken.says)
    try:
        _terms(settings)
        _ = settings.billing_terms  # BillingTerms guards its values when it is built
    except (TakeTermsError, BillingTermsError) as exc:
        raise PriceBookError(str(exc)) from exc


def candidate_settings(base: Settings, changes: Mapping[str, Any]) -> Settings:
    """``base`` with ``changes`` applied and checked: a config not yet saved (version 0)."""
    unknown = sorted(set(changes) - set(CONFIG_FIELDS))
    if unknown:
        raise PriceBookError("a pricing config has no setting " + ", ".join(unknown))
    candidate = replace(
        base,
        config_version=0,
        **{name: _coerce(name, value) for name, value in changes.items()},
    )
    _check(candidate)
    return candidate


def settings_view(settings: Settings) -> dict[str, Any]:
    """Every setting of a config by its API name, as JSON can carry it."""
    view: dict[str, Any] = {name: getattr(settings, name) for name in CONFIG_FIELDS}
    at = settings.publish_local_time
    view["publish_local_time"] = at.strftime("%H:%M") if not at.second else at.isoformat()
    # Tiers and levels lowest first. The ladder is read from a JSON column, whose
    # keys the database stores in its own order (shortest first), not the ladder's.
    view["multipliers_bp"] = _in_order(settings.multipliers_bp, TIERS)
    view["take_ladder_bp"] = _in_order(settings.take_ladder_bp, LEVELS)
    return view


def _in_order(table: Mapping[str, int], keys: Sequence[str]) -> dict[str, int]:
    """``table`` with ``keys`` first, in their order; any other key kept, after them."""
    return {
        **{key: table[key] for key in keys if key in table},
        **{key: value for key, value in table.items() if key not in keys},
    }


def _terms(settings: Settings) -> TakeTerms:
    return TakeTerms(settings.take_rate_bp, settings.take_ladder_on, settings.take_ladder_bp)


def _take_view(settings: Settings) -> dict[str, Any]:
    terms = _terms(settings)
    return {**terms.to_dict(), "by_level": terms.by_level(), "single_bp": terms.single_bp}


def _billing_copy_view(settings: Settings) -> dict[str, Any]:
    """Whether the published copy (``core/billing_terms_in_force.json``) quotes this config's settings.

    When it does not, the frontend, the docs and the Stripe product text quote
    other values until the copy is written again from the database
    (``api/scripts/snapshot_take_in_force.py``) and released.
    """
    from billing_terms import load_in_force_copy as load_billing_copy

    try:
        copy = load_billing_copy()
    except (OSError, ValueError, KeyError, TypeError) as exc:  # missing or unreadable: say so
        log.warning("core/billing_terms_in_force.json could not be read: %s", exc)
        return {"config_version": None, "quotes_new": False, "unreadable": str(exc)}
    return {
        "config_version": copy.config_version,
        "quotes_new": copy.terms == settings.billing_terms,
    }


def _copy_view(settings: Settings) -> dict[str, Any]:
    """Whether the published copy (``core/take_in_force.json``) quotes this config's take.

    When it does not, the frontend, the wizard and the docs quote another take
    until the copy is written again from the database
    (``api/scripts/snapshot_take_in_force.py``) and released.
    """
    try:
        copy = load_in_force_copy()
    except (OSError, ValueError, KeyError, TypeError) as exc:  # missing or unreadable: say so
        log.warning("core/take_in_force.json could not be read: %s", exc)
        return {"config_version": None, "quotes_new": False, "unreadable": str(exc)}
    return {"config_version": copy.config_version, "quotes_new": copy.terms == _terms(settings)}


_ROW_VIEW = (
    "list_rate_micros",
    "base_rate_micros",
    "payout_topup_micros",
    "set_by_hand",
    "carried_over",
    "floor_micros",
    "ceiling_micros",
)


def _changed_rows(before: Book, after: Book) -> list[dict[str, Any]]:
    """Every row that differs between two books of the same inputs, in book order."""

    def keyed(book: Book) -> dict[tuple[int, str], dict[str, Any]]:
        return {
            (row.gpu_type_id, row.tier): {name: getattr(row, name) for name in _ROW_VIEW}
            for row in book.rows
        }

    old, new = keyed(before), keyed(after)
    order = {tier: n for n, tier in enumerate(TIERS)}
    changed = []
    for gpu_type_id, tier in sorted(old.keys() | new.keys(), key=lambda k: (k[0], order[k[1]])):
        was, will = old.get((gpu_type_id, tier)), new.get((gpu_type_id, tier))
        if was != will:
            changed.append({"gpu_type_id": gpu_type_id, "tier": tier, "in_force": was, "new": will})
    return changed


def _candidate_notice_ends(
    conn, current: Settings, base: Settings, candidate: Settings, now: datetime
) -> datetime | None:
    """When a config not yet saved could first be in force for its take (:data:`TAKE_NOTICE`).

    None when its take is the one in force. A config over a waiting one that
    names the same take keeps the waiting one's notice; any other take change
    starts a new notice now.
    """
    takes = _takes(candidate)
    if takes == _takes(current):
        return None
    if base.config_version != current.config_version and takes == _takes(base):
        waiting = _waiting(conn, current)
        if waiting and waiting[0].notice_ends is not None:
            return waiting[0].notice_ends
    return now + TAKE_NOTICE


def preview_config(
    conn, changes: Mapping[str, Any], *, now: datetime | None = None
) -> dict[str, Any]:
    """What a new config would change, before anything is saved.

    The new config is ``changes`` over the newest config: the one in force, or
    a newer one still waiting for the next publish, so correcting a waiting
    config keeps its other changes. Both books are computed now, from the same
    inputs (today's references, overrides, fleet and live rows), once with the
    config in force and once with the new one, so every row that differs
    differs because of the config. Nothing is written. It takes effect at the
    next publish (``takes_effect_at``), or, when it changes what a ladder
    level is taken, at the first publish after hosts have had
    :data:`TAKE_NOTICE` of it (``take.notice_ends_at``).
    """
    now = now or datetime.now(timezone.utc)
    base = settings_for_next_publish(conn)
    live, current = in_force(conn)
    candidate = candidate_settings(base, changes)

    def day(settings: Settings) -> date:
        return now.astimezone(ZoneInfo(settings.publish_time_zone)).date()

    inputs = gather_inputs(conn, now, day(current), live)
    before = compute_book(current, inputs, day(current))
    after = compute_book(candidate, inputs, day(candidate))
    was, will = settings_view(current), settings_view(candidate)
    notice_ends = (
        None if live is None else _candidate_notice_ends(conn, current, base, candidate, now)
    )
    return {
        "based_on": base.config_version,
        "in_force": current.config_version,
        "live_book": live,
        "waiting": None if base.config_version == current.config_version else base.config_version,
        "changes_nothing": settings_view(base) == will,
        "settings": {
            name: {"in_force": was[name], "new": will[name]}
            for name in CONFIG_FIELDS
            if was[name] != will[name]
        },
        "price_rows": _changed_rows(before, after),
        "held": {str(gpu_type_id): reason for gpu_type_id, reason in after.held.items()},
        "take": {
            "in_force": _take_view(current),
            "new": _take_view(candidate),
            "copy": _copy_view(candidate),
            "notice_ends_at": None if notice_ends is None else utc_instant(notice_ends),
        },
        "billing_copy": _billing_copy_view(candidate),
        "takes_effect_at": utc_instant(
            next_slot_after(now if notice_ends is None else max(now, notice_ends), candidate)
        ),
    }


def _settings_values(settings: Settings) -> tuple[Any, ...]:
    """A config's columns after ``config_version``, in :data:`_SETTINGS_COLUMNS` order."""
    from psycopg.types.json import Jsonb

    m = settings.multipliers_bp
    return (
        settings.publish_local_time,
        settings.publish_time_zone,
        settings.deadband_bp,
        settings.max_step_bp,
        settings.target_discount_bp,
        settings.nudge_bp,
        settings.busy_above_bp,
        settings.quiet_below_bp,
        settings.ceiling_ratio_bp,
        settings.reference_max_age_days,
        m["community"],
        m["standard"],
        m["pro"],
        m["secure"],
        settings.stale_after_s,
        settings.stopped_lock_s,
        settings.disk_storage_rate_micros,
        settings.take_rate_bp,
        settings.take_ladder_on,
        Jsonb(dict(settings.take_ladder_bp)),
        *(getattr(settings, name) for name in BILLING_TERMS_FIELDS),
    )


#: The columns a new config row names: every setting, then who made it and why.
_INSERT_COLUMNS = _SETTINGS_COLUMNS.removeprefix("config_version, ") + ", reason, created_by"


def create_config(
    changes: Mapping[str, Any],
    *,
    based_on: int,
    reason: str,
    created_by: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Save a new config: ``changes`` over config ``based_on``, which must be the newest.

    A config change is a data operation: a new append-only row with a reason
    and an author (migration 212's checks), never an edit. ``based_on`` is the
    version the change was previewed against; a config added since refuses it
    (:class:`ConfigConflict`) so one change never silently undoes another, and
    an unknown version is refused. The row and its event
    (``pricing.v1.config_created``) commit together. Nothing is priced, paid or
    locked by it until a publish puts it in force: the next one, or for a take
    change the first after its notice (``take_notice_ends_at`` in the event,
    which hosts are told from).
    """
    from control_plane.outbox import append_event
    from db import pg_transaction

    reason, created_by = str(reason or "").strip(), str(created_by or "").strip()
    if not reason or not created_by:
        raise PriceBookError("a new pricing config names who made it and why")
    based_on = _whole(based_on, "based_on", most=_BIGINT_MAX)
    with pg_transaction() as conn:
        # One new config at a time, so the newest is still the newest at insert.
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('pricing_configs:new'))")
        newest = settings_for_next_publish(conn).config_version
        if int(based_on) != newest:
            settings_of_version(conn, int(based_on))  # an unknown version is refused here
            raise ConfigConflict(
                f"pricing config {newest} was added after config {int(based_on)}; "
                "preview the change again"
            )
        preview = preview_config(conn, changes, now=now)
        if preview["changes_nothing"]:
            raise PriceBookError(f"the new config is the same as config {newest}")
        candidate = candidate_settings(settings_for_next_publish(conn), changes)
        placeholders = ", ".join(["%s"] * (len(_settings_values(candidate)) + 2))
        inserted = _one(
            conn,
            f"INSERT INTO pricing_configs ({_INSERT_COLUMNS}) VALUES ({placeholders}) "
            "RETURNING config_version",
            (*_settings_values(candidate), reason, created_by),
        )
        assert inserted is not None
        version = int(inserted[0])
        append_event(
            conn,
            aggregate_type="pricing_config",
            aggregate_id=str(version),
            event_type=CONFIG_EVENT,
            payload={
                "config_version": version,
                "based_on": newest,
                "in_force": preview["in_force"],
                "changed": sorted(preview["settings"]),
                "take_notice_ends_at": preview["take"]["notice_ends_at"],
                "takes_effect_at": preview["takes_effect_at"],
                "reason": reason,
                "created_by": created_by,
            },
            idempotency_key=f"pricing_config:{version}",
        )
    log.info(
        "pricing config %s saved over %s by %s: %s",
        version,
        newest,
        created_by,
        ", ".join(sorted(preview["settings"])) or "no change from the config in force",
    )
    return {"config_version": version, **preview}


def config_view(conn) -> dict[str, Any]:
    """The config in force and, when one is newer, the config waiting for a publish.

    ``waiting.take_notice_ends_at`` is when its take may first be in force
    (:data:`TAKE_NOTICE`); None when it changes no take. ``next_publish``
    names the config the next publish would use.
    """
    live, current = in_force(conn)
    newest = settings_for_next_publish(conn)
    now = datetime.now(timezone.utc)
    waiting = None
    if newest.config_version != current.config_version:
        notice_ends = _waiting(conn, current)[0].notice_ends if live is not None else None
        waiting = {
            "config_version": newest.config_version,
            **settings_view(newest),
            "take_notice_ends_at": None if notice_ends is None else utc_instant(notice_ends),
        }
    next_at, upcoming = next_publish(conn, now)
    return {
        "live_book": live,
        "in_force": {"config_version": current.config_version, **settings_view(current)},
        "waiting": waiting,
        "next_publish_at": utc_instant(next_at),
        "next_publish_config_version": upcoming.config_version,
    }


#: The most configs one history read returns.
HISTORY_MOST = 100


def config_history(conn, *, limit: int = 20) -> list[dict[str, Any]]:
    """The newest ``limit`` configs, newest first: who saved each, when, why, and what it changed.

    ``changed`` is every setting that differs from the config before it, which
    is the one it was saved over (``create_config`` saves only over the newest),
    as ``settings_view`` shows them; None for the first config, which has
    nothing before it. ``in_force`` marks the config the live book was
    published with, ``newer_than_in_force`` one saved since, and ``published``
    whether any book was ever published with it: a config replaced before a
    publish never was.
    """
    if type(limit) is not int or not 1 <= limit <= HISTORY_MOST:
        raise PriceBookError(f"a config history read returns 1 to {HISTORY_MOST} configs")
    from psycopg.rows import tuple_row

    width = len(_SETTINGS_COLUMNS.split(","))
    with conn.cursor(row_factory=tuple_row) as cur:
        rows = cur.execute(
            f"SELECT {_SETTINGS_COLUMNS}, c.reason, c.created_by, c.created_at,"
            " EXISTS (SELECT 1 FROM price_books b WHERE b.config_version = c.config_version)"
            " FROM pricing_configs c ORDER BY c.config_version DESC LIMIT %s",
            (limit + 1,),
        ).fetchall()
    current = in_force(conn)[1].config_version
    views = [settings_view(_settings(row[:width])) for row in rows]
    history = []
    for at, row in enumerate(rows[:limit]):
        reason, created_by, created_at, published = row[width:]
        version, view = int(row[0]), views[at]
        before = views[at + 1] if at + 1 < len(views) else None
        history.append(
            {
                "config_version": version,
                "created_at": utc_instant(created_at),
                "created_by": created_by,
                "reason": reason,
                "in_force": version == current,
                "newer_than_in_force": version > current,
                "published": bool(published),
                "changed": (
                    None
                    if before is None
                    else {
                        name: {"before": before[name], "after": view[name]}
                        for name in CONFIG_FIELDS
                        if before[name] != view[name]
                    }
                ),
            }
        )
    return history


#: How the admin page edits a setting, by its unit (``billing/decisions.py``).
#: Money is micros, shown in dollars; basis points as a percentage, or as a
#: multiple where the unit says 10000 is 1x; seconds in the largest whole unit
#: (days, hours, minutes).
EDITED_AS: dict[str, str] = {
    "micros": "money",
    "micros per GB-month": "money",
    "basis points": "percent",
    "basis points (10000 is 1x)": "multiple",
    "basis points (10000 is 1x) per tier": "multiple_table",
    "basis points per level": "percent_table",
    "seconds": "duration",
    "seconds (whole days)": "duration",
    "days": "days",
    "hours": "hours",
    "time of day": "time",
    "IANA time zone": "time_zone",
    "on or off": "switch",
}


#: The units whose setting is not held as whole numbers in integer columns: a
#: time, a zone, a switch, and the ladder (one JSON column, which its rules bound).
_NOT_INTEGER_COLUMNS = frozenset(
    {"time of day", "IANA time zone", "on or off", "basis points per level"}
)


def _column(setting: str, unit: str) -> str | None:
    """The column type a setting's numbers are held in: ``integer``, ``bigint``, or None.

    A rule bound at the column's own limit (2147483647 for an integer) is not
    a business limit, and only the type says which bounds those are: the
    smallest top-up's cap, the largest top-up, is above an integer's limit
    because its column is a bigint.
    """
    if unit in _NOT_INTEGER_COLUMNS:
        return None
    return "bigint" if setting in _BIGINT_SETTINGS else "integer"


def settings_catalog() -> list[dict[str, Any]]:
    """Every setting as the admin page shows it, in the page's order (``decisions.SHOWN_AS``).

    Its label and group, what it decides, how it is edited
    (:data:`EDITED_AS`), the column type its numbers are held in, and every
    rule that guards it (:data:`RULES`): the same rules that refuse a config,
    so the page shows the limits that are enforced.
    """
    import decisions

    rules: dict[str, list[dict[str, Any]]] = {name: [] for name in CONFIG_FIELDS}
    for rule in RULES:
        for name in rule.settings:
            rules[name].append(rule.to_dict())
    by_setting = decisions.by_setting()
    catalog = []
    for setting, (label, group) in decisions.SHOWN_AS.items():
        decision = by_setting[setting]
        catalog.append(
            {
                "setting": decision.setting,
                "label": label,
                "group": group,
                "decides": decision.decides,
                "unit": decision.unit,
                "edited_as": EDITED_AS[decision.unit],
                "column": _column(decision.setting, decision.unit),
                "rules": rules[decision.setting],
            }
        )
    return catalog


# ── Reading the book ──────────────────────────────────────────────────


def live_book() -> dict | None:
    """The live book's version, publish time and rows."""
    from db import pg_transaction

    with pg_transaction() as conn:
        version = _live_version(conn)
        if version is None:
            return None
        published_at, slot_at, copied_from = conn.execute(
            "SELECT published_at, slot_at, copied_from FROM price_books WHERE book_version = %s",
            (version,),
        ).fetchone()
        rows = _rows_of(conn, version)
    return {
        "book_version": version,
        "published_at": published_at,
        "slot_at": slot_at,
        "copied_from": copied_from,
        "rows": rows,
    }


def price_history(gpu_type_id: int, *, limit: int = 365) -> list[dict]:
    """One entry per book, newest first: its rates by tier and how each was set."""
    from db import pg_transaction

    with pg_transaction() as conn:
        found = conn.execute(
            f"""SELECT b.book_version, b.published_at, b.copied_from, {_ROW_COLUMNS}
                  FROM price_books b
                  JOIN price_rows r ON r.book_version = b.book_version
                 WHERE r.gpu_type_id = %s
                   AND b.book_version IN (
                       SELECT DISTINCT book_version FROM price_rows WHERE gpu_type_id = %s
                        ORDER BY book_version DESC LIMIT %s)
                 ORDER BY b.book_version DESC, array_position(%s::text[], r.tier)""",
            (gpu_type_id, gpu_type_id, int(limit), list(TIERS)),
        ).fetchall()
    history: dict[int, dict] = {}
    for book_version, published_at, copied_from, *values in found:
        entry = history.setdefault(
            int(book_version),
            {
                "book_version": int(book_version),
                "published_at": published_at,
                "copied_from": copied_from,
                "tiers": {},
            },
        )
        row = _row(values)
        entry["tiers"][row.tier] = {
            "list_rate_micros": row.list_rate_micros,
            "set_by_hand": row.set_by_hand,
            "carried_over": row.carried_over,
        }
    return list(history.values())


def gpu_types() -> list[dict]:
    """Every GPU type the book can price, with its floor."""
    from db import pg_transaction

    with pg_transaction() as conn:
        found = conn.execute(
            """SELECT gpu_type_id, gpu_model, vram_gb, form_factor, high_frequency,
                      price_floor_micros, active
                 FROM gpu_types ORDER BY gpu_model, vram_gb, form_factor, high_frequency"""
        ).fetchall()
    keys = (
        "gpu_type_id",
        "gpu_model",
        "vram_gb",
        "form_factor",
        "high_frequency",
        "price_floor_micros",
        "active",
    )
    return [dict(zip(keys, row)) for row in found]
