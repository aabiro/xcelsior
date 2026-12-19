"""A stopped instance keeps its rate for 7 days from the stop; then a start takes that day's rate.

The definitive billing rules ("Rate locks and quotes") and the owner's Phase 5
decisions (2026-12-18). An instance is one record (``jobs``) and each start is
a new run under it (``job_attempts``). The rates of a run are written once
when it is placed (migration 213); this module decides which rates a new run
of an instance that already ran is written with:

- **While the lock holds**, the new run is written with exactly the rates of
  the run before it: customer rate, list rate, host rate and top-up, take
  rate (with the ladder switch and level it was decided with) and the book it
  was priced from. A restart, a relaunch, or a start
  within ``pricing_configs.stopped_lock_s`` (7 days) of the end of the last
  run changes nothing.
- **After the lock**, a start takes that day's rate from the live book. The
  customer is shown it first (:func:`start_quote`) and accepts it with the
  start (:func:`accept_start`); the run is then written at the lower of the
  accepted rate and the book's rate when it is placed (rule 2: "the lower of
  the price shown and that day's rate").

The lock is decided when the customer starts, not when the run is placed, so
an instance that waits for a free GPU keeps the rate it was started at.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any


class RateNotAccepted(Exception):
    """A start after the lock that did not accept today's rate (or accepted less than it)."""

    def __init__(self, quote: "StartQuote"):
        super().__init__("starting this instance takes today's rate; accept it first")
        self.quote = quote


class RateUnavailable(Exception):
    """The live book has no rate for the instance's GPU type and tier."""


@dataclass(frozen=True)
class StartQuote:
    """What starting an instance that already ran costs, per GPU-hour."""

    job_id: str
    locked: bool
    lock_ends_at: datetime
    rate_micros: int
    gpu_count: int
    book_version: int | None
    after_attempt_number: int

    @property
    def hourly_micros(self) -> int:
        return self.rate_micros * self.gpu_count

    def view(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "locked": self.locked,
            "lock_ends_at": self.lock_ends_at.isoformat(),
            "rate_micros_per_gpu_hour": self.rate_micros,
            "gpu_count": self.gpu_count,
            "hourly_micros": self.hourly_micros,
            "book_version": self.book_version,
            "requires_acceptance": not self.locked,
        }


#: The write-once rate columns, in ``attempt_billing.RATE_SNAPSHOT_COLUMNS`` order.
def _rate_columns() -> tuple[str, ...]:
    from control_plane.attempt_billing import RATE_SNAPSHOT_COLUMNS

    return RATE_SNAPSHOT_COLUMNS


def _value(row: Any, key: str, index: int) -> Any:
    return row[key] if isinstance(row, dict) else row[index]


def last_run(conn, job_id: str) -> dict[str, Any] | None:
    """The latest billed run of ``job_id``: its number, end and rate columns; None if none."""
    from psycopg import sql

    columns = _rate_columns()
    row = conn.execute(
        sql.SQL("""SELECT attempt_number, ended_at, {columns}
                 FROM job_attempts
                WHERE job_id = %s AND customer_rate_micros IS NOT NULL
                ORDER BY attempt_number DESC
                LIMIT 1""").format(columns=sql.SQL(", ").join(sql.Identifier(c) for c in columns)),
        (job_id,),
    ).fetchone()
    if row is None:
        return None
    names = ("attempt_number", "ended_at", *columns)
    return {name: _value(row, name, index) for index, name in enumerate(names)}


def _stopped_lock_s(conn) -> int:
    """``stopped_lock_s`` of the config in force (``price_book.settings_in_force``)."""
    from price_book import PriceBookError, settings_in_force

    try:
        return settings_in_force(conn).stopped_lock_s
    except PriceBookError as exc:
        raise RateUnavailable(str(exc)) from exc


def _todays_row(conn, quote: dict[str, Any]) -> tuple[int, int, int]:
    """(list rate, payout top-up, book version) of the quote's GPU type and tier today."""
    row = conn.execute(
        """SELECT r.list_rate_micros, r.payout_topup_micros, l.book_version
             FROM live_price_book l
             JOIN price_rows r ON r.book_version = l.book_version
            WHERE r.gpu_type_id = %s AND r.tier = %s""",
        (quote.get("gpu_type_id"), quote.get("tier")),
    ).fetchone()
    if row is None:
        raise RateUnavailable("today's price book has no rate for this instance's GPU type")
    return (
        int(_value(row, "list_rate_micros", 0)),
        int(_value(row, "payout_topup_micros", 1)),
        int(_value(row, "book_version", 2)),
    )


def start_quote(
    conn, job_id: str, spec: dict[str, Any] | None, *, now: datetime | None = None
) -> StartQuote | None:
    """What starting ``job_id`` now costs; None for an instance with no billed run yet.

    Locked: the last run's customer rate, until ``stopped_lock_s`` after it
    ended. After that: the live book's rate for the instance's GPU type and
    tier (:class:`RateUnavailable` if it has none).
    """
    run = last_run(conn, job_id)
    quote = (spec or {}).get("service_tier_quote")
    if run is None or not isinstance(quote, dict):
        return None
    now = now or datetime.now(timezone.utc)
    ended = run["ended_at"] or now
    lock_ends_at = ended + timedelta(seconds=_stopped_lock_s(conn))
    count = int(run["billed_gpu_count"])
    if now <= lock_ends_at:
        book = run["price_book_version"]
        return StartQuote(
            job_id=job_id,
            locked=True,
            lock_ends_at=lock_ends_at,
            rate_micros=int(run["customer_rate_micros"]),
            gpu_count=count,
            book_version=None if book is None else int(book),
            after_attempt_number=int(run["attempt_number"]),
        )
    listed, _topup, book = _todays_row(conn, quote)
    return StartQuote(
        job_id=job_id,
        locked=False,
        lock_ends_at=lock_ends_at,
        rate_micros=listed,
        gpu_count=count,
        book_version=book,
        after_attempt_number=int(run["attempt_number"]),
    )


def accept_start(
    conn,
    job_id: str,
    spec: dict[str, Any] | None,
    accept_rate_micros: int | None,
    *,
    by: str,
    now: datetime | None = None,
) -> StartQuote | None:
    """Record what a start after the lock is written at; nothing for a locked start.

    Runs in the start's own transaction, with the job row locked. A start
    after the lock must accept a rate at or above today's
    (:class:`RateNotAccepted` otherwise, carrying today's quote).
    """
    quote = start_quote(conn, job_id, spec, now=now)
    if quote is None or quote.locked:
        return quote
    if (
        type(accept_rate_micros) is not int
        or accept_rate_micros <= 0
        or accept_rate_micros < quote.rate_micros
    ):
        raise RateNotAccepted(quote)
    conn.execute(
        """INSERT INTO restart_quotes
               (job_id, after_attempt_number, rate_micros, max_rate_micros, book_version,
                accepted_by)
           VALUES (%s, %s, %s, %s, %s, %s)
           ON CONFLICT (job_id, after_attempt_number) DO UPDATE
              SET rate_micros = EXCLUDED.rate_micros,
                  max_rate_micros = EXCLUDED.max_rate_micros,
                  book_version = EXCLUDED.book_version,
                  accepted_by = EXCLUDED.accepted_by,
                  accepted_at = clock_timestamp()""",
        (
            job_id,
            quote.after_attempt_number,
            quote.rate_micros,
            accept_rate_micros,
            quote.book_version,
            by or "customer",
        ),
    )
    return quote


def effective_quote(conn, job_id: str, quote: dict[str, Any]) -> dict[str, Any]:
    """The quote a restart of ``job_id`` is funded and reserved at.

    The launch spec's ``service_tier_quote`` is immutable, but a restart
    after the lock starts at the rate the customer accepted for it
    (``restart_quotes``, the rate :func:`run_rates` writes the new run
    with). Funding, claim eligibility and reservation must ask for that
    rate, not the original: an instance relaunched cheaper than it launched
    would otherwise sit at ``funding_required`` demanding a hold at the old
    price. Without an accepted restart rate the quote stands as written.
    """
    run = last_run(conn, job_id)
    if run is None:
        return quote
    accepted = conn.execute(
        """SELECT rate_micros, max_rate_micros, book_version FROM restart_quotes
            WHERE job_id = %s AND after_attempt_number = %s""",
        (job_id, run["attempt_number"]),
    ).fetchone()
    if accepted is None:
        return quote
    rate = int(_value(accepted, "rate_micros", 0))
    adjusted = dict(quote)
    adjusted["unit_amount_micros"] = rate
    adjusted["total_rate_micros"] = rate * int(quote["num_gpus"])
    adjusted["max_rate_micros"] = int(_value(accepted, "max_rate_micros", 1))
    book = _value(accepted, "book_version", 2)
    if book is not None:
        adjusted["price_book_version"] = int(book)
    return adjusted


def run_rates(
    conn, job_id: str, billing_snapshot: dict | None, payload: dict[str, Any]
) -> dict[str, Any]:
    """The ``RATE_SNAPSHOT_COLUMNS`` a new run of ``job_id`` is written with.

    A first run, a run with no billable owner and a run with no launch quote
    are priced as :func:`attempt_billing.snapshot_rates` prices them. A later
    run keeps the customer's rates of the run before it, unless the customer
    accepted today's rate to start it after the lock (``restart_quotes``).

    The lock is the renter's: what the customer pays and the list rate it is
    measured against. The take is not locked. Each start is a new run placed
    on a machine, and a run is taken the take of the account that owns that
    machine when it is placed (owner decision 9, December 19), so a start on
    another owner's machine, or after the owner moved up the ladder, is taken
    that owner's take now, and its host rate is the locked list rate less it.
    """
    from control_plane.attempt_billing import (
        host_rate_micros,
        pin_live_book,
        placement_take,
        snapshot_rates,
    )

    quote = payload.get("service_tier_quote")
    if billing_snapshot is None or not isinstance(quote, dict):
        return snapshot_rates(conn, billing_snapshot, payload)
    run = last_run(conn, job_id)
    if run is None:
        return snapshot_rates(conn, billing_snapshot, payload)
    pin_live_book(conn)
    accepted = conn.execute(
        """SELECT rate_micros, max_rate_micros FROM restart_quotes
            WHERE job_id = %s AND after_attempt_number = %s""",
        (job_id, run["attempt_number"]),
    ).fetchone()
    if accepted is None:
        kept = {column: run[column] for column in _rate_columns()}
        take = placement_take(conn, billing_snapshot)
        listed = kept["list_rate_micros"]
        kept.update(
            take_rate_bp=take.take_rate_bp,
            take_ladder_on=take.ladder_on,
            take_level=take.level,
        )
        if listed is not None:
            kept["host_rate_micros"] = host_rate_micros(int(listed), take.take_rate_bp)
        return kept

    rate = int(_value(accepted, "rate_micros", 0))
    most = int(_value(accepted, "max_rate_micros", 1))
    try:
        listed, topup, book = _todays_row(conn, quote)
    except RateUnavailable as exc:
        raise ValueError(str(exc)) from exc
    take = placement_take(conn, billing_snapshot)
    return {
        "billed_gpu_count": int(run["billed_gpu_count"]),
        "max_rate_micros": most,
        "customer_rate_micros": min(rate, listed),
        "list_rate_micros": listed,
        "host_rate_micros": host_rate_micros(listed, take.take_rate_bp),
        "payout_topup_micros": topup,
        "take_rate_bp": take.take_rate_bp,
        "price_book_version": book,
        "take_ladder_on": take.ladder_on,
        "take_level": take.level,
    }
