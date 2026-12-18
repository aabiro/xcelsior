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

Nothing reads the book for a launch, a quote or a bill yet; launch and billing
switch to it together in a later release.

Every amount is integer micros (``money.MICROS_PER_CAD``) and every rate in the
book is whole cents. Every time is UTC; only the publish time is set in a local
time zone, and :func:`slot_on_or_before` turns it into the UTC instant.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from fractions import Fraction
from statistics import median
from typing import Any
from zoneinfo import ZoneInfo

from money import MICROS_PER_CAD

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
    """``(base, ceiling, floor_over_ceiling)`` for one GPU type, in whole cents."""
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
    "disk_storage_rate_micros"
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
    )


def current_settings(conn) -> Settings:
    row = conn.execute(
        f"SELECT {_SETTINGS_COLUMNS} FROM pricing_configs ORDER BY config_version DESC LIMIT 1"
    ).fetchone()
    if row is None:
        raise PriceBookError("no pricing config exists")
    return _settings(row)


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
    commit together or not at all.
    """
    from db import pg_transaction

    with pg_transaction() as conn:
        live = _live_version(conn, lock=True)
        existing = conn.execute(
            "SELECT book_version FROM price_books WHERE slot_at = %s", (slot_at,)
        ).fetchone()
        if existing is not None:
            return {"published": False, "book_version": int(existing[0]), "slot_at": slot_at}
        settings = current_settings(conn)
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
        slot_at.isoformat(),
        len(book.rows),
        len(book.held),
    )
    return {
        "published": True,
        "book_version": book_version,
        "slot_at": slot_at,
        "rows": len(book.rows),
        "held": dict(book.held),
    }


def republish(book_version: int, *, published_by: str, reason: str) -> dict:
    """Roll back: publish a copy of ``book_version`` and make it live."""
    from db import pg_transaction

    if not reason.strip() or not published_by.strip():
        raise PriceBookError("a republish names who did it and why")
    with pg_transaction() as conn:
        _live_version(conn, lock=True)
        source = conn.execute(
            "SELECT config_version FROM price_books WHERE book_version = %s", (book_version,)
        ).fetchone()
        if source is None:
            raise PriceBookError(f"book {book_version} does not exist")
        copy = int(
            conn.execute(
                """INSERT INTO price_books (config_version, copied_from, published_by, reason)
                   VALUES (%s, %s, %s, %s) RETURNING book_version""",
                (int(source[0]), book_version, published_by, reason),
            ).fetchone()[0]
        )
        conn.execute(
            f"""INSERT INTO price_rows (book_version, {_ROW_COLUMNS})
                SELECT %s, {_ROW_COLUMNS} FROM price_rows WHERE book_version = %s""",
            (copy, book_version),
        )
        _move_live_pointer(conn, copy)
    return {"published": True, "book_version": copy, "copied_from": book_version}


def publish_due(now: datetime | None = None) -> dict:
    """The scheduled task: publish the latest slot if it has no book, then check staleness."""
    from control_plane.ops_alerts import end_scheduler_alert, record_scheduler_alert
    from db import pg_transaction

    now = now or datetime.now(timezone.utc)
    with pg_transaction() as conn:
        settings = current_settings(conn)
    result = publish_slot(slot_on_or_before(now, settings))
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
