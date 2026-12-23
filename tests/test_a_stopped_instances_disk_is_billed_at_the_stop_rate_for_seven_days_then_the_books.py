"""A stopped instance's stored disk is billed at the stop's rate for 7 days, then the book's.

The definitive billing rules ("A stopped instance gives its GPU back while its
disk stays ... billed at the locked storage rate"; storage for stopped
instances draws from the balance) and the owner's Phase 5 decisions
(2026-12-18): the disk image is held off the host, charged at the live book's
disk storage rate of the moment it was stored until 7 days after the stop, then
at the live book's rate, and never while the balance is at zero. One disk is
held per instance, billed until the next run starts from it.

``paid_fleet`` publishes the test GPU and funds the owner with 50. Real
PostgreSQL and the real billing engine; no Stripe calls and no real payments.
"""

from __future__ import annotations

import os
import secrets
import time
from contextlib import contextmanager
from datetime import timedelta

os.environ.setdefault("XCELSIOR_ENV", "test")

import pytest
from psycopg.rows import dict_row

from billing import get_billing_engine
from control_plane.attempts import report_attempt_status
from control_plane.db import run_transaction
from db import _get_pg_pool
from rate_quote import refresh_pending_funding
from stored_disks import (
    DiskRefused,
    bill_stored_disks,
    held_disk,
    record_stored_disk,
    slice_micros,
)
from tests._db_helpers import price_test_gpu
from tests._paid_fleet import claim, paid_fleet, reserve, start, submit  # noqa: F401  (fixture)

GB = 10**9
SIZE = 50 * GB
STOP_RATE = 30_000  # 0.03 per GB-month, migration 217's rate


def _digest() -> str:
    return "sha256:" + secrets.token_hex(32)


def _first_run(fleet) -> tuple[str, dict]:
    job = submit(fleet)
    _, args = start(fleet, reserve(fleet, claim(fleet)))
    return job["job_id"], args


def _stop(args: dict) -> None:
    run_transaction(lambda conn: report_attempt_status(conn, status="stopped", **args))


def _store(job_id: str, attempt: int, *, digest: str | None = None, size: int = SIZE):
    return run_transaction(
        lambda conn: record_stored_disk(
            conn,
            job_id=job_id,
            attempt_number=attempt,
            image_ref=f"disks/{job_id}:{attempt}",
            digest=digest or _digest(),
            size_bytes=size,
        )
    )


def _epoch(conn, disk_id: str, column: str) -> float:
    return float(
        conn.execute(
            f"SELECT extract(epoch FROM {column})::float8 FROM instance_disks WHERE disk_id = %s",
            (disk_id,),
        ).fetchone()[0]
    )


def _cycles(disk_id: str) -> list[dict]:
    with _get_pg_pool().connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                """SELECT period_start, period_end, duration_seconds, amount_micros, status,
                          customer_id, resource_type, pricing_snapshot
                     FROM billing_cycles WHERE job_id = %s ORDER BY period_start, created_at""",
                (disk_id,),
            ).fetchall()


def _balance(owner: str) -> int:
    return int(get_billing_engine().get_wallet(owner)["balance_micros"])


def _bill(now: float) -> int:
    charged, errors = bill_stored_disks(get_billing_engine(), _get_pg_pool(), now=now)
    assert errors == 0
    return charged


@pytest.fixture
def disk_registry(tmp_path, monkeypatch):
    """A configured disk registry: an instance holding a disk starts only with one.

    With none, the start is refused (``disk_store.start_refusal``) rather than
    starting from the image while the disk stays held and billed.
    """
    import importlib.util
    from pathlib import Path

    script = (
        Path(__file__).resolve().parent.parent / "api" / "scripts" / "disk_registry_token_keys.py"
    )
    spec = importlib.util.spec_from_file_location("disk_registry_token_keys", script)
    keys = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(keys)
    key_path, cert_path = keys.make(tmp_path / "keys")
    monkeypatch.setenv("XCELSIOR_DISK_REGISTRY", "disks.xcelsior.test")
    monkeypatch.setenv("XCELSIOR_DISK_REGISTRY_TOKEN_KEY_FILE", str(key_path))
    monkeypatch.setenv("XCELSIOR_DISK_REGISTRY_TOKEN_CERT_FILE", str(cert_path))


@pytest.fixture
def disk_cycles():
    """Disk ids whose billing cycles the test leaves behind (their jobs cascade)."""
    ids: list[str] = []
    yield ids
    with _get_pg_pool().connection() as conn:
        conn.execute("DELETE FROM billing_cycles WHERE job_id = ANY(%s)", (ids,))


@contextmanager
def disk_rate_in_the_book(fleet, rate_micros: int):
    """The live book on a config whose disk storage rate is ``rate_micros``.

    Configs are append-only, so this appends a copy of the current one with
    that rate and publishes a book on it, and afterwards appends a copy with
    the rate it had and publishes again.
    """

    def append(rate: int) -> None:
        with _get_pg_pool().connection() as conn:
            columns = [
                row[0] for row in conn.execute("""SELECT column_name FROM information_schema.columns
                        WHERE table_name = 'pricing_configs' AND is_identity = 'NO'
                          AND column_name NOT IN ('created_at', 'disk_storage_rate_micros',
                                                  'reason', 'created_by')
                        ORDER BY ordinal_position""")
            ]
            listed = ", ".join(columns)
            conn.execute(
                f"""INSERT INTO pricing_configs ({listed}, disk_storage_rate_micros, reason,
                                                 created_by)
                    SELECT {listed}, %s, 'stored disk billing test', 'test'
                      FROM pricing_configs ORDER BY config_version DESC LIMIT 1""",
                (rate,),
            )
        price_test_gpu(fleet["model"], vram_gb=24, rate_cad=0.49)

    with _get_pg_pool().connection() as conn:
        before = int(
            conn.execute(
                "SELECT disk_storage_rate_micros FROM pricing_configs "
                "ORDER BY config_version DESC LIMIT 1"
            ).fetchone()[0]
        )
    append(rate_micros)
    try:
        yield
    finally:
        append(before)


def _live_book() -> int:
    with _get_pg_pool().connection() as conn:
        return int(conn.execute("SELECT book_version FROM live_price_book").fetchone()[0])


def test_a_stored_disk_is_charged_at_the_rate_of_its_stop_for_seven_days_then_at_the_books(
    paid_fleet, disk_cycles  # noqa: F811
):
    job_id, first = _first_run(paid_fleet)
    _stop(first)
    disk = _store(job_id, 1)
    disk_cycles.append(disk.disk_id)
    with _get_pg_pool().connection() as conn:
        ended = conn.execute(
            "SELECT ended_at FROM job_attempts WHERE attempt_id = %s", (first["attempt_id"],)
        ).fetchone()[0]
        stored = _epoch(conn, disk.disk_id, "stored_at")
        lock_until = _epoch(conn, disk.disk_id, "lock_until")
    assert disk.locked_rate_micros == STOP_RATE
    assert disk.lock_until == ended + timedelta(days=7), "7 days from the stop"

    with disk_rate_in_the_book(paid_fleet, 45_000):  # the book's rate rose while it was stored
        book = _live_book()
        before = _balance(paid_fleet["owner"])
        assert _bill(stored + 3600) == 1
        (hour,) = _cycles(disk.disk_id)
        assert hour["status"] == "charged" and hour["resource_type"] == "disk"
        assert hour["customer_id"] == paid_fleet["owner"]
        assert hour["amount_micros"] == slice_micros(STOP_RATE, SIZE, 3600) == 2055
        assert hour["pricing_snapshot"]["locked"] is True
        assert hour["pricing_snapshot"]["rate_micros_per_gb_month"] == STOP_RATE
        assert _balance(paid_fleet["owner"]) == before - 2055, "drawn from the balance"

        # A tick past the end of the lock bills up to it at the stop's rate, then
        # the rest at the book's: no slice is at two rates.
        after = lock_until + 1800
        assert _bill(after) == 1
        assert _bill(after) == 1
        _, locked, opened = _cycles(disk.disk_id)
        assert (locked["period_start"], locked["period_end"]) == (stored + 3600, lock_until)
        assert locked["amount_micros"] == slice_micros(STOP_RATE, SIZE, lock_until - stored - 3600)
        assert (opened["period_start"], opened["period_end"]) == (lock_until, after)
        assert opened["amount_micros"] == slice_micros(45_000, SIZE, 1800)
        assert opened["pricing_snapshot"]["locked"] is False
        assert opened["pricing_snapshot"]["book_version"] == book
        charged = sum(c["amount_micros"] for c in _cycles(disk.disk_id))
        assert _balance(paid_fleet["owner"]) == before - charged
        assert _bill(after + 30) == 0, "less than a minute waits for the next tick"

    period = get_billing_engine().generate_invoice(
        paid_fleet["owner"], "Test", stored - 1, after + 1, persist=False
    )
    (line,) = [li for li in period.line_items if li["job_id"] == job_id]
    assert line["description"].startswith("Stopped instance disk")
    assert round(line["subtotal_cad"] * 1_000_000) == charged


def _published_at(book_version: int) -> float:
    with _get_pg_pool().connection() as conn:
        return float(
            conn.execute(
                "SELECT extract(epoch FROM published_at)::float8 FROM price_books "
                "WHERE book_version = %s",
                (book_version,),
            ).fetchone()[0]
        )


def test_after_its_lock_a_disk_is_charged_each_books_rate_for_the_time_that_book_was_live(
    paid_fleet, disk_cycles  # noqa: F811
):
    job_id, first = _first_run(paid_fleet)
    _stop(first)
    big = 1000 * GB  # so two seconds are worth whole micros
    with disk_rate_in_the_book(paid_fleet, 40_000):
        old_book = _live_book()
        disk = _store(job_id, 1, size=big)
        disk_cycles.append(disk.disk_id)
        with _get_pg_pool().connection() as conn:
            # The lock ends a second after the disk was stored, so its end is in
            # the old book's time, and the old book stays live for two more.
            conn.execute(
                "UPDATE instance_disks SET lock_until = stored_at + interval '1 second' "
                "WHERE disk_id = %s",
                (disk.disk_id,),
            )
            stored = _epoch(conn, disk.disk_id, "stored_at")
            lock_until = _epoch(conn, disk.disk_id, "lock_until")
        time.sleep(3)
        with disk_rate_in_the_book(paid_fleet, 50_000):
            new_book = _live_book()
            published = _published_at(new_book)
            after = published + 3600
            for _ in range(3):
                _bill(after)
            locked, old, new = _cycles(disk.disk_id)

    assert (locked["period_start"], locked["period_end"]) == (stored, lock_until)
    assert locked["pricing_snapshot"]["locked"] is True
    assert (old["period_start"], old["period_end"]) == (lock_until, published)
    assert old["amount_micros"] == slice_micros(40_000, big, published - lock_until) > 0
    assert old["pricing_snapshot"]["book_version"] == old_book
    assert (new["period_start"], new["period_end"]) == (published, after)
    assert new["amount_micros"] == slice_micros(50_000, big, 3600)
    assert new["pricing_snapshot"]["book_version"] == new_book


def test_nothing_is_charged_while_the_balance_is_at_zero_then_or_after_a_top_up(
    paid_fleet, disk_cycles  # noqa: F811
):
    job_id, first = _first_run(paid_fleet)
    _stop(first)
    disk = _store(job_id, 1)
    disk_cycles.append(disk.disk_id)
    with _get_pg_pool().connection() as conn:
        stored = _epoch(conn, disk.disk_id, "stored_at")
    engine = get_billing_engine()
    owner = paid_fleet["owner"]
    with _get_pg_pool().connection() as conn:
        conn.execute("DELETE FROM wallet_holds WHERE customer_id = %s", (owner,))
    drained = engine.charge(owner, _balance(owner) / 1_000_000, description="drain to zero")
    assert drained["charged"] is True and _balance(owner) == 0

    assert _bill(stored + 3600) == 0
    (zero,) = _cycles(disk.disk_id)
    assert zero["status"] == "waived" and zero["amount_micros"] == 0
    assert (zero["period_start"], zero["period_end"]) == (stored, stored + 3600)
    assert _balance(owner) == 0

    engine.deposit(owner, 10, description="top up")
    assert _bill(stored + 7200) == 1
    _, paid = _cycles(disk.disk_id)
    assert (paid["period_start"], paid["period_end"]) == (stored + 3600, stored + 7200)
    assert paid["status"] == "charged"
    assert paid["amount_micros"] == slice_micros(STOP_RATE, SIZE, 3600), "the zero hour is not"
    assert _balance(owner) == 10_000_000 - paid["amount_micros"]


def test_a_wallet_suspended_for_its_balance_is_at_zero_and_one_held_by_an_operator_waits(
    paid_fleet, disk_cycles  # noqa: F811
):
    job_id, first = _first_run(paid_fleet)
    _stop(first)
    disk = _store(job_id, 1)
    disk_cycles.append(disk.disk_id)
    with _get_pg_pool().connection() as conn:
        stored = _epoch(conn, disk.disk_id, "stored_at")
    engine = get_billing_engine()
    owner = paid_fleet["owner"]
    with _get_pg_pool().connection() as conn:
        conn.row_factory = dict_row
        refused = engine.charge(owner, 1000.0, description="more than it holds", conn=conn)
        conn.commit()
    assert refused["charged"] is False and refused["action"] == "account_suspended"
    left = _balance(owner)
    assert left > 0, "suspended for its balance with some still in it"

    assert _bill(stored + 3600) == 0
    (zero,) = _cycles(disk.disk_id)
    assert zero["status"] == "waived" and _balance(owner) == left

    # A suspension an operator set for another reason is not a zero balance:
    # its storage waits, and is charged once it is lifted.
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE wallets SET suspension_reason = 'admin' WHERE customer_id = %s", (owner,)
        )
    assert _bill(stored + 7200) == 0
    assert len(_cycles(disk.disk_id)) == 1
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE wallets SET status = 'active', suspension_reason = NULL "
            "WHERE customer_id = %s",
            (owner,),
        )
    assert _bill(stored + 7200) == 1
    _, held = _cycles(disk.disk_id)
    assert (held["period_start"], held["period_end"]) == (stored + 3600, stored + 7200)
    assert _balance(owner) == left - slice_micros(STOP_RATE, SIZE, 3600)


def test_a_disk_is_billed_until_the_next_run_starts_and_a_later_stop_replaces_it(
    paid_fleet, disk_cycles, disk_registry  # noqa: F811
):
    job_id, first = _first_run(paid_fleet)
    _stop(first)
    one = _store(job_id, 1)
    disk_cycles.append(one.disk_id)
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE instance_disks SET stored_at = stored_at - interval '2 hours' "
            "WHERE disk_id = %s",
            (one.disk_id,),
        )
        stored = _epoch(conn, one.disk_id, "stored_at")

    assert get_billing_engine().start_instance(job_id)["started"] is True
    refresh_pending_funding(scope_gpu_models=[paid_fleet["model"]])
    _, second = start(paid_fleet, reserve(paid_fleet, claim(paid_fleet)))
    with _get_pg_pool().connection() as conn:
        restarted = float(
            conn.execute(
                "SELECT extract(epoch FROM started_at)::float8 FROM job_attempts "
                "WHERE attempt_id = %s",
                (second["attempt_id"],),
            ).fetchone()[0]
        )
    far = restarted + 86400
    while _bill(far):
        pass
    cycles = _cycles(one.disk_id)
    assert cycles[0]["period_start"] == stored and cycles[-1]["period_end"] == restarted
    assert sum(c["duration_seconds"] for c in cycles) == pytest.approx(restarted - stored)

    _stop(second)
    two = _store(job_id, 2)
    disk_cycles.append(two.disk_id)
    with _get_pg_pool().connection() as conn:
        assert held_disk(conn, job_id) == two, "one disk is held per instance"
        replaced = conn.execute(
            "SELECT deleted_reason FROM instance_disks WHERE disk_id = %s", (one.disk_id,)
        ).fetchone()[0]
    assert replaced == "replaced"


def test_a_disk_is_stored_once_for_the_latest_run_that_ended(paid_fleet):  # noqa: F811
    job_id, first = _first_run(paid_fleet)
    with pytest.raises(DiskRefused, match="has not ended"):
        _store(job_id, 1)
    _stop(first)
    with pytest.raises(DiskRefused, match="no run 2"):
        _store(job_id, 2)
    digest = _digest()
    disk = _store(job_id, 1, digest=digest)
    assert _store(job_id, 1, digest=digest) == disk, "a repeated report is the same disk"
    with pytest.raises(DiskRefused, match="another disk"):
        _store(job_id, 1)


def test_a_terminated_instance_lets_go_of_its_disk_and_its_billing_ends_there(
    paid_fleet, disk_cycles  # noqa: F811
):
    job_id, first = _first_run(paid_fleet)
    _stop(first)
    disk = _store(job_id, 1)
    disk_cycles.append(disk.disk_id)
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE instance_disks SET stored_at = stored_at - interval '1 hour' "
            "WHERE disk_id = %s",
            (disk.disk_id,),
        )
    result = get_billing_engine().terminate_instance(job_id)
    assert result["terminated"] is True, result
    with _get_pg_pool().connection() as conn:
        reason, ended = conn.execute(
            "SELECT deleted_reason, extract(epoch FROM deleted_at)::float8 FROM instance_disks "
            "WHERE disk_id = %s",
            (disk.disk_id,),
        ).fetchone()
        held = held_disk(conn, job_id)
    assert reason == "ended" and held is None
    while _bill(ended + 86400):
        pass
    assert _cycles(disk.disk_id)[-1]["period_end"] == ended, "nothing after the end"


def test_however_an_instance_ends_its_disk_is_let_go_in_the_same_transaction(
    paid_fleet,  # noqa: F811
):
    job_id, first = _first_run(paid_fleet)
    _stop(first)
    disk = _store(job_id, 1)
    with _get_pg_pool().connection() as conn:
        conn.execute("UPDATE jobs SET status = 'failed' WHERE job_id = %s", (job_id,))
        reason = conn.execute(
            "SELECT deleted_reason FROM instance_disks WHERE disk_id = %s", (disk.disk_id,)
        ).fetchone()[0]
    assert reason == "ended"
