"""A stopped instance's stored disk is billed from the balance: the stop's rate for 7 days, then the book's.

The definitive billing rules ("A stopped instance gives its GPU back while its
disk stays ... billed at the locked storage rate"; "All usage, including
storage for stopped instances, draws from that balance") and the owner's Phase
5 decisions (2026-12-18):

- A stopped run's disk leaves the host as an image (``instance_disks``,
  migration 217) and is restored onto whichever host takes the next run.
- Its storage is charged at the live book's disk storage rate of the moment it
  was stored, until 7 days after the stop (``lock_until``, the same lock as the
  GPU rate), and from then on at the live book's rate.
- One disk is held per instance. A disk is billed from when it was stored until
  the next run of its instance starts, or until it stops being held (replaced
  by a later stop's disk, or the instance is terminated). A run that stops
  without a newer disk carries the held one forward as its own
  (:func:`carry_forward`), so a held disk is never left unbilled.
- Nothing is charged while the balance is at zero (``zero_balance_hold``): a
  slice of a wallet whose zero-balance clock runs, or with nothing in it, is
  recorded as waived and never charged later. A slice of a wallet suspended
  for another reason waits.

A slice is charged once per billing tick, at least a minute of storage, on the
same one-micro grid as volumes: rate x GB x seconds / (730 x 3600), rounded once.
A slice never spans the end of the lock, so each one is at a single rate.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

log = logging.getLogger(__name__)

#: A stored disk's size is billed in GB of 10^9 bytes.
BYTES_PER_GB = 10**9
#: A billing month, as the volume meter counts it (365.25 x 24 / 12, rounded).
HOURS_PER_MONTH = 730
SECONDS_PER_MONTH = HOURS_PER_MONTH * 3600
#: The shortest slice a tick charges while the disk is still billed.
MIN_SLICE_S = 60.0
#: A disk no longer held is looked at this long after, to charge what it still owes.
CLOSED_LOOKBACK = timedelta(days=30)
#: The billing cursor's statuses: a slice charged, or waived at zero balance.
CURSOR_STATUSES = ("charged", "waived")

#: Why a disk stopped being held: a later stop's disk replaced it, the instance
#: ended (terminated, cancelled or failed; ``jobs_end_their_stored_disk`` in
#: migration 217), or the balance stayed at zero past the hold.
DELETE_REASONS = frozenset({"replaced", "ended", "zero_balance"})


class StorageRateUnavailable(Exception):
    """No live price book, so no disk storage rate today."""


class DiskRefused(Exception):
    """A stored disk that does not belong to the instance's latest stopped run."""


@dataclass(frozen=True)
class StoredDisk:
    disk_id: str
    job_id: str
    owner_id: str
    after_attempt_number: int
    image_ref: str
    digest: str
    size_bytes: int
    stopped_at: datetime
    locked_rate_micros: int
    lock_until: datetime

    def view(self) -> dict[str, Any]:
        return {
            "disk_id": self.disk_id,
            "size_bytes": self.size_bytes,
            "stopped_at": self.stopped_at.isoformat(),
            "locked_rate_micros_per_gb_month": self.locked_rate_micros,
            "lock_until": self.lock_until.isoformat(),
        }


def storage_rate_today(conn) -> tuple[int, int]:
    """(disk storage rate in micros per GB-month, book version) of the config in force.

    Read through ``price_book.in_force``, the one definition of the config in
    force, so a new config changes the storage rate at the next publish, with
    every other rate. No live book means nothing has been priced yet.
    """
    from price_book import in_force

    book_version, settings = in_force(conn)
    if book_version is None:
        raise StorageRateUnavailable("no live price book")
    return settings.disk_storage_rate_micros, book_version


def storage_rate_over(conn, start: float, end: float) -> tuple[int, int, float]:
    """``(rate, book version, until)``: the disk storage rate in force at ``start``,
    the book it was live in, and the first moment before ``end`` a publish
    changed it, else ``end`` (``price_book.rate_over``): a slice that waited
    through a publish is never billed at a later rate for time before it.
    """
    from price_book import rate_over

    rate, book_version, until = rate_over(conn, start, end, lambda s: s.disk_storage_rate_micros)
    if book_version is None:
        raise StorageRateUnavailable("no live price book")
    return rate, book_version, until


def slice_micros(rate_micros: int, size_bytes: int, seconds: float) -> int:
    """What ``seconds`` of a ``size_bytes`` disk cost at ``rate_micros`` per GB-month."""
    if rate_micros <= 0 or size_bytes <= 0 or seconds <= 0:
        return 0
    return int(
        (
            Decimal(rate_micros)
            * Decimal(size_bytes)
            * Decimal(str(seconds))
            / (Decimal(BYTES_PER_GB) * SECONDS_PER_MONTH)
        ).quantize(Decimal(1), rounding=ROUND_HALF_UP)
    )


def _one(row: Any, key: str, index: int = 0) -> Any:
    return row[key] if isinstance(row, dict) else row[index]


def record_stored_disk(
    conn,
    *,
    job_id: str,
    attempt_number: int,
    image_ref: str,
    digest: str,
    size_bytes: int,
    require_stopped: bool = False,
) -> StoredDisk:
    """Hold the disk image of ``job_id``'s stopped run ``attempt_number``; idempotent.

    Runs in the caller's transaction. The run must be the instance's latest and
    must have ended. Its rate is the live book's now, locked until the run's end
    plus ``stopped_lock_s``. The disk it replaces stops being held. A second
    report of the same run with the same digest returns the disk already held;
    with another digest it is refused.
    """
    from control_plane.rate_lock import _stopped_lock_s

    run = conn.execute(
        """SELECT a.ended_at,
                  COALESCE(j.spec->>'owner', j.spec->>'owner_id', j.owner_id) AS owner,
                  (SELECT max(b.attempt_number) FROM job_attempts b
                    WHERE b.job_id = a.job_id) AS latest,
                  j.status
             FROM job_attempts a JOIN jobs j ON j.job_id = a.job_id
            WHERE a.job_id = %s AND a.attempt_number = %s
            FOR UPDATE OF j""",
        (job_id, attempt_number),
    ).fetchone()
    if run is None:
        raise DiskRefused(f"{job_id} has no run {attempt_number}")
    ended, owner, latest, job_status = (
        _one(run, k, i) for i, k in enumerate(("ended_at", "owner", "latest", "status"))
    )
    if require_stopped and job_status != "stopped":
        raise DiskRefused(f"run {attempt_number} of {job_id} is not a stopped instance's run")
    if ended is None:
        raise DiskRefused(f"run {attempt_number} of {job_id} has not ended")
    if latest != attempt_number:
        raise DiskRefused(f"run {attempt_number} of {job_id} is not its latest")
    if not owner:
        raise DiskRefused(f"{job_id} has no owner to bill")

    existing = conn.execute(
        """SELECT disk_id, digest, image_ref, size_bytes, stopped_at, locked_rate_micros,
                  lock_until
             FROM instance_disks WHERE job_id = %s AND after_attempt_number = %s""",
        (job_id, attempt_number),
    ).fetchone()
    if existing is not None:
        names = (
            "disk_id",
            "digest",
            "image_ref",
            "size_bytes",
            "stopped_at",
            "locked_rate_micros",
            "lock_until",
        )
        held = {k: _one(existing, k, i) for i, k in enumerate(names)}
        if held["digest"] != digest:
            raise DiskRefused(f"run {attempt_number} of {job_id} already stored another disk")
        return StoredDisk(
            disk_id=held["disk_id"],
            job_id=job_id,
            owner_id=str(owner),
            after_attempt_number=attempt_number,
            image_ref=held["image_ref"],
            digest=digest,
            size_bytes=int(held["size_bytes"]),
            stopped_at=held["stopped_at"],
            locked_rate_micros=int(held["locked_rate_micros"]),
            lock_until=held["lock_until"],
        )

    rate, _book = storage_rate_today(conn)
    lock_until = ended + timedelta(seconds=_stopped_lock_s(conn))
    conn.execute(
        """UPDATE instance_disks
              SET deleted_at = clock_timestamp(), deleted_reason = 'replaced'
            WHERE job_id = %s AND deleted_at IS NULL""",
        (job_id,),
    )
    disk = StoredDisk(
        disk_id=f"dsk-{uuid.uuid4().hex}",
        job_id=job_id,
        owner_id=str(owner),
        after_attempt_number=attempt_number,
        image_ref=image_ref,
        digest=digest,
        size_bytes=int(size_bytes),
        stopped_at=ended,
        locked_rate_micros=rate,
        lock_until=lock_until,
    )
    conn.execute(
        """INSERT INTO instance_disks
               (disk_id, job_id, owner_id, after_attempt_number, image_ref, digest,
                size_bytes, stopped_at, locked_rate_micros, lock_until)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
        (
            disk.disk_id,
            job_id,
            disk.owner_id,
            attempt_number,
            image_ref,
            digest,
            disk.size_bytes,
            ended,
            rate,
            lock_until,
        ),
    )
    return disk


def release_held_disk(conn, job_id: str, reason: str) -> int:
    """Stop holding (and billing) ``job_id``'s disk; the registry removes it later."""
    if reason not in DELETE_REASONS:
        raise ValueError(f"unknown reason {reason!r}")
    return conn.execute(
        """UPDATE instance_disks
              SET deleted_at = clock_timestamp(), deleted_reason = %s
            WHERE job_id = %s AND deleted_at IS NULL""",
        (reason, job_id),
    ).rowcount


def held_disk(conn, job_id: str) -> StoredDisk | None:
    """The disk ``job_id`` holds now, or None."""
    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(
            """SELECT disk_id, job_id, owner_id, after_attempt_number, image_ref, digest,
                      size_bytes, stopped_at, locked_rate_micros, lock_until
                 FROM instance_disks WHERE job_id = %s AND deleted_at IS NULL""",
            (job_id,),
        ).fetchone()
    return None if row is None else StoredDisk(**row)


def _run_started(conn, job_id: str, attempt_number: int) -> bool:
    row = conn.execute(
        "SELECT started_at FROM job_attempts WHERE job_id = %s AND attempt_number = %s",
        (job_id, attempt_number),
    ).fetchone()
    return row is not None and _one(row, "started_at") is not None


def carry_forward(conn, *, job_id: str, attempt_number: int) -> StoredDisk | None:
    """Run ``attempt_number`` stopped without storing a newer disk: the held disk is its disk now.

    In the caller's transaction. A run that started went on from the held disk
    (placement sends a run of an instance holding a disk only to a host that
    restores it), so when its own disk could not be stored (the push failed,
    the container was gone, the store never finished), the held disk is still
    the newest copy of the instance there is. It becomes that stop's disk:
    held, locked from that stop at today's storage rate, and billed from now,
    so the next run starts from it and no held disk goes unbilled. A run that
    never started leaves the held disk as it was.
    """
    held = held_disk(conn, job_id)
    if held is None or held.after_attempt_number >= attempt_number:
        return held
    if not _run_started(conn, job_id, attempt_number):
        return held
    return record_stored_disk(
        conn,
        job_id=job_id,
        attempt_number=attempt_number,
        image_ref=held.image_ref,
        digest=held.digest,
        size_bytes=held.size_bytes,
    )


def keeps_instance_stopped(conn, *, job_id: str, attempt_id: str) -> bool:
    """A failed run of ``job_id`` that never started, while the instance holds a disk.

    Such a run (refused on its host, or its disk could not be restored there)
    does not end the instance: it goes back to stopped with its disk, which
    ending it would delete (``jobs_end_their_stored_disk``).
    """
    row = conn.execute(
        """SELECT 1 FROM job_attempts a
            WHERE a.job_id = %s AND a.attempt_id = %s AND a.started_at IS NULL
              AND EXISTS (SELECT 1 FROM instance_disks d
                           WHERE d.job_id = a.job_id AND d.deleted_at IS NULL)""",
        (job_id, attempt_id),
    ).fetchone()
    return row is not None


def stored_disk(conn, disk_id: str) -> StoredDisk | None:
    """One stored disk, held or not."""
    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(
            """SELECT disk_id, job_id, owner_id, after_attempt_number, image_ref, digest,
                      size_bytes, stopped_at, locked_rate_micros, lock_until
                 FROM instance_disks WHERE disk_id = %s""",
            (disk_id,),
        ).fetchone()
    return None if row is None else StoredDisk(**row)


# ── The billing tick ──────────────────────────────────────────────────

_DISKS = """
    SELECT d.disk_id, d.job_id, d.owner_id, d.size_bytes, d.locked_rate_micros,
           extract(epoch FROM d.stored_at)::float8 AS stored_at,
           extract(epoch FROM d.lock_until)::float8 AS lock_until,
           extract(epoch FROM LEAST(d.deleted_at, nxt.started_at))::float8 AS ends_at,
           COALESCE(j.payload->>'name', d.job_id) AS name
      FROM instance_disks d
      JOIN jobs j ON j.job_id = d.job_id
      LEFT JOIN LATERAL (
            SELECT min(a.started_at) AS started_at FROM job_attempts a
             WHERE a.job_id = d.job_id AND a.attempt_number > d.after_attempt_number
      ) nxt ON TRUE
"""
#: Every disk held, and every disk let go recently enough to owe its last slice.
_CANDIDATES = (
    "SELECT disk_id FROM instance_disks "
    "WHERE deleted_at IS NULL OR deleted_at > clock_timestamp() - %s ORDER BY stored_at"
)

_CURSOR = """
    SELECT max(period_end) AS billed_to FROM billing_cycles
     WHERE job_id = %s AND resource_type = 'disk' AND status = ANY(%s)
"""


@dataclass(frozen=True)
class Slice:
    start: float
    end: float
    locked: bool

    @property
    def seconds(self) -> float:
        return self.end - self.start


def next_slice(
    *,
    billed_to: float | None,
    stored_at: float,
    lock_until: float,
    ends_at: float | None,
    now: float,
) -> Slice | None:
    """The slice a tick at ``now`` bills, or None if there is nothing to bill yet.

    From the cursor to now or the disk's end, cut at the end of the lock. A
    slice shorter than a minute waits for the next tick unless the disk has
    stopped being billed, when its last part is billed whatever its length.
    """
    start = stored_at if billed_to is None else max(billed_to, stored_at)
    closed = ends_at is not None and ends_at <= now
    end = min(now, ends_at) if ends_at is not None else now
    if start < lock_until < end:
        # The piece up to the lock's end is final at the locked rate: it can
        # never grow, so the minute minimum does not defer it (a short final
        # piece would otherwise wait forever and stall the cursor there).
        end, closed = lock_until, True
    if end <= start:
        return None
    if end - start < MIN_SLICE_S and not closed:
        return None
    return Slice(start=start, end=end, locked=end <= lock_until)


def _wallet_state(conn, owner: str) -> str:
    """``charge``, ``waive`` (at zero, ``zero_balance_hold.at_zero``) or ``wait`` (held otherwise)."""
    from zero_balance_hold import at_zero

    row = conn.execute(
        "SELECT status, zero_since, balance_micros FROM wallets WHERE customer_id = %s",
        (owner,),
    ).fetchone()
    if at_zero(row):
        return "waive"
    return "wait" if row["status"] == "suspended" else "charge"


def _record_cycle(conn, disk: dict, part: Slice, *, rate: int, status: str, amount: int, now, book):
    rate_per_hour = rate / 1_000_000 * disk["size_bytes"] / BYTES_PER_GB / HOURS_PER_MONTH
    conn.execute(
        """INSERT INTO billing_cycles
               (cycle_id, job_id, customer_id, host_id, resource_type, period_start, period_end,
                duration_seconds, rate_per_hour, gpu_model, tier, amount_micros, status,
                created_at, pricing_snapshot)
           VALUES (%s, %s, %s, '', 'disk', %s, %s, %s, %s, 'storage', 'disk', %s, %s, %s, %s)""",
        (
            f"DC-{int(now)}-{uuid.uuid4().hex[:16]}",
            disk["disk_id"],
            disk["owner_id"],
            part.start,
            part.end,
            part.seconds,
            round(rate_per_hour, 6),
            amount,
            status,
            now,
            Jsonb(
                {
                    "instance_id": disk["job_id"],
                    "size_bytes": int(disk["size_bytes"]),
                    "rate_micros_per_gb_month": rate,
                    "locked": part.locked,
                    "book_version": book,
                }
            ),
        ),
    )


def bill_stored_disks(engine, pool, *, now: float) -> tuple[int, int]:
    """Charge every held disk's storage up to ``now``; returns (slices charged, errors)."""
    from control_plane.billing_effects import lock_period
    from money import micros_to_cad
    from stripe_meters import enqueue_metered_usage

    with pool.connection() as conn:
        conn.row_factory = dict_row
        disk_ids = [row["disk_id"] for row in conn.execute(_CANDIDATES, (CLOSED_LOOKBACK,))]
    charged = errors = 0
    for disk_id in disk_ids:
        try:
            with pool.connection() as conn:
                conn.row_factory = dict_row
                if not lock_period(conn, "disk", disk_id):
                    continue
                # Read under the lock: a disk let go since the scan ends there.
                disk = conn.execute(_DISKS + " WHERE d.disk_id = %s", (disk_id,)).fetchone()
                if disk is None:
                    continue
                cursor = conn.execute(_CURSOR, (disk_id, list(CURSOR_STATUSES))).fetchone()
                part = next_slice(
                    billed_to=cursor["billed_to"],
                    stored_at=disk["stored_at"],
                    lock_until=disk["lock_until"],
                    ends_at=disk["ends_at"],
                    now=now,
                )
                if part is None:
                    continue
                state = _wallet_state(conn, disk["owner_id"])
                if state == "wait":
                    continue
                if part.locked:
                    rate, book = int(disk["locked_rate_micros"]), None
                else:
                    # After the lock, the rate in force when the slice began, up
                    # to the first publish that changed it; later slices bill
                    # the rest. Cut before the zero split, so the split reads
                    # only the time this slice bills.
                    rate, book, until = storage_rate_over(conn, part.start, part.end)
                    if until < part.end:
                        part = Slice(start=part.start, end=until, locked=False)
                # Split at the end of the wallet's zero-balance intervals:
                # a slice reaching into an interval is waived, and the time
                # after a top-up is charged by later ticks, even when the
                # top-up landed before this tick read the wallet. With no
                # recorded interval the wallet's current state decides, as
                # before.
                from zero_balance_hold import period_boundary, zero_periods

                periods = zero_periods(conn, disk["owner_id"], part.start, part.end)
                boundary = period_boundary(periods, part.start, part.end)
                if boundary < part.end:
                    part = Slice(
                        start=part.start,
                        end=boundary,
                        locked=boundary <= float(disk["lock_until"]),
                    )
                if periods:
                    state = "waive"
                amount = slice_micros(rate, int(disk["size_bytes"]), part.seconds)
                if state == "waive" or amount <= 0:
                    # At zero nothing is charged, then or later; a slice worth less
                    # than a micro is the end of a disk no longer billed.
                    _record_cycle(
                        conn, disk, part, rate=rate, status="waived", amount=0, now=now, book=book
                    )
                    conn.commit()
                    continue
                gb = int(disk["size_bytes"]) / BYTES_PER_GB
                result = engine.charge(
                    disk["owner_id"],
                    micros_to_cad(amount),
                    job_id=disk_id,
                    description=(
                        f"Stopped instance disk: {disk['name']} "
                        f"({gb:.1f} GB, {part.seconds / 60:.1f} min)"
                    ),
                    conn=conn,
                )
                ok = bool(result.get("charged"))
                _record_cycle(
                    conn,
                    disk,
                    part,
                    rate=rate,
                    status="charged" if ok else "failed",
                    amount=amount,
                    now=now,
                    book=book,
                )
                if ok:
                    enqueue_metered_usage(
                        conn=conn,
                        customer_id=disk["owner_id"],
                        job_id=disk_id,
                        tx_id=result["tx_id"],
                        amount_cad=result["amount_cad"],
                        resource_type="disk",
                        quantity=gb * part.seconds / SECONDS_PER_MONTH,
                    )
                conn.commit()
            engine._publish_committed_charge(result)
            charged += int(ok)
        except Exception as exc:
            errors += 1
            log.error("Stored disk billing error for %s: %s", disk_id, exc)
    return charged, errors
