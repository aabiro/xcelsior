"""At zero balance a customer's disks are held for 7 days, with two emails, then deleted.

The definitive billing rules ("A stopped disk at zero balance", decided
December 13) and the owner's Phase 5 decisions (2026-12-18): when a balance
reaches zero, the customer's stopped instances' disks and volumes are kept for
7 days and nothing more is charged while it stays at zero; an email goes out
at zero and another on day 5; at the end of day 7 every disk is deleted unless
the customer topped up first.

Real PostgreSQL, the real billing and volume engines; emails go to a list,
volume storage on the NFS server is not touched (``_destroy_volume_storage``
and ``_provision_volume_storage`` are stubbed), no Stripe calls and no real
payments.
"""

from __future__ import annotations

import os
import secrets
import time
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")

import pytest
from psycopg.rows import dict_row

import zero_balance_hold as hold
from billing import get_billing_engine
from control_plane.attempts import report_attempt_status
from control_plane.db import run_transaction
from db import _get_pg_pool
from stored_disks import record_stored_disk
from tests._paid_fleet import claim, paid_fleet, reserve, start, submit  # noqa: F401  (fixture)
from volumes import VolumeEngine

DAY = 86400


def _wallet(owner: str) -> dict:
    with _get_pg_pool().connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            "SELECT status, suspension_reason, zero_since, balance_micros FROM wallets "
            "WHERE customer_id = %s",
            (owner,),
        ).fetchone()


def _to_zero(owner: str) -> float:
    """Spend the whole balance, as a last charge does; returns when it reached zero."""
    engine = get_billing_engine()
    with _get_pg_pool().connection() as conn:
        conn.execute("DELETE FROM wallet_holds WHERE customer_id = %s", (owner,))
    balance = int(engine.get_wallet(owner)["balance_micros"])
    assert engine.charge(owner, balance / 1_000_000, description="the last charge")["charged"]
    wallet = _wallet(owner)
    assert wallet["status"] == "suspended" and wallet["balance_micros"] == 0
    assert wallet["zero_since"] is not None
    return float(wallet["zero_since"])


@pytest.fixture
def volumes(monkeypatch):
    engine = VolumeEngine()
    monkeypatch.setattr(engine, "_provision_volume_storage", lambda *a, **k: True)
    monkeypatch.setattr(engine, "_destroy_volume_storage", lambda *a, **k: True)
    monkeypatch.setattr(engine, "_emit_event", lambda *a, **k: None)
    made: list[str] = []
    yield engine, made
    with _get_pg_pool().connection() as conn:
        conn.execute("DELETE FROM billing_cycles WHERE job_id = ANY(%s)", (made,))
        conn.execute("DELETE FROM volume_attachments WHERE volume_id = ANY(%s)", (made,))
        conn.execute("DELETE FROM volumes WHERE volume_id = ANY(%s)", (made,))


def _volume(volumes, owner: str, size_gb: int = 10) -> str:
    engine, made = volumes
    volume = engine.create_volume(owner, f"g6-{uuid.uuid4().hex[:8]}", size_gb, encrypted=False)
    made.append(volume["volume_id"])
    return volume["volume_id"]


@pytest.fixture
def account(paid_fleet):  # noqa: F811
    """An account with an address for the fleet's owner."""
    email = f"g6-{uuid.uuid4().hex[:10]}@xcelsior-test.dev"
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "INSERT INTO users (email, user_id, name, customer_id, created_at) "
            "VALUES (%s, %s, 'Robin Tester', %s, %s)",
            (email, f"user-{uuid.uuid4().hex[:10]}", paid_fleet["owner"], time.time()),
        )
    yield email
    with _get_pg_pool().connection() as conn:
        conn.execute("DELETE FROM users WHERE email = %s", (email,))
        conn.execute(
            "DELETE FROM zero_balance_hold_steps WHERE customer_id = %s", (paid_fleet["owner"],)
        )


def _stopped_instance_with_a_disk(fleet) -> tuple[str, str]:
    job = submit(fleet)
    _, args = start(fleet, reserve(fleet, claim(fleet)))
    run_transaction(lambda conn: report_attempt_status(conn, status="stopped", **args))
    disk = run_transaction(
        lambda conn: record_stored_disk(
            conn,
            job_id=job["job_id"],
            attempt_number=1,
            image_ref=f"disks/{job['job_id']}:1",
            digest="sha256:" + secrets.token_hex(32),
            size_bytes=20 * 10**9,
        )
    )
    return job["job_id"], disk.disk_id


def _sweep(volumes, now: float, outbox: list, *, deliver=True) -> dict:
    def send(subject, text, html, to):
        outbox.append((to, subject, text))
        return deliver

    return hold.sweep(
        now=now,
        send=send,
        root="https://xcelsior.test",
        billing=get_billing_engine(),
        volumes=volumes[0],
    )


def _held(job_id: str, disk_id: str, volume_id: str) -> tuple:
    with _get_pg_pool().connection() as conn:
        return (
            conn.execute("SELECT status FROM jobs WHERE job_id = %s", (job_id,)).fetchone()[0],
            conn.execute(
                "SELECT deleted_reason FROM instance_disks WHERE disk_id = %s", (disk_id,)
            ).fetchone()[0],
            conn.execute(
                "SELECT status FROM volumes WHERE volume_id = %s", (volume_id,)
            ).fetchone()[0],
        )


def test_the_clock_starts_at_zero_and_stops_at_a_top_up_or_an_operators_hold(
    paid_fleet,  # noqa: F811
):
    owner = paid_fleet["owner"]
    assert _wallet(owner)["zero_since"] is None
    since = _to_zero(owner)
    assert abs(since - time.time()) < 60
    get_billing_engine().deposit(owner, 5, description="top up")
    assert _wallet(owner)["status"] == "active" and _wallet(owner)["zero_since"] is None

    again = _to_zero(owner)
    assert again > since, "a later return to zero is a new hold"
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE wallets SET suspension_reason = 'admin' WHERE customer_id = %s", (owner,)
        )
    assert _wallet(owner)["zero_since"] is None, "an operator's hold is not a zero balance"


def test_a_volume_costs_nothing_at_zero_then_or_after_a_top_up(paid_fleet, volumes):  # noqa: F811
    owner = paid_fleet["owner"]
    volume_id = _volume(volumes, owner)
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE volumes SET created_at = created_at - 3600 WHERE volume_id = %s", (volume_id,)
        )
    engine = get_billing_engine()
    _to_zero(owner)
    engine.auto_billing_cycle()
    with _get_pg_pool().connection() as conn:
        rows = conn.execute(
            "SELECT status, amount_micros, period_end - period_start FROM billing_cycles "
            "WHERE job_id = %s",
            (volume_id,),
        ).fetchall()
    assert len(rows) == 1 and rows[0][:2] == ("waived", 0)
    assert rows[0][2] == pytest.approx(3600, abs=30)
    assert _wallet(owner)["balance_micros"] == 0

    engine.deposit(owner, 5, description="top up")
    engine.auto_billing_cycle()
    with _get_pg_pool().connection() as conn:
        charged = conn.execute(
            "SELECT count(*) FROM billing_cycles WHERE job_id = %s AND status = 'charged'",
            (volume_id,),
        ).fetchone()[0]
    assert charged == 0, "the hour at zero is never charged"
    assert _wallet(owner)["balance_micros"] == 5_000_000


def test_the_hold_emails_at_zero_and_on_day_5_then_deletes_every_disk_after_day_7(
    paid_fleet, account, volumes  # noqa: F811
):
    owner = paid_fleet["owner"]
    job_id, disk_id = _stopped_instance_with_a_disk(paid_fleet)
    volume_id = _volume(volumes, owner)
    zero = _to_zero(owner)
    outbox: list = []

    _sweep(volumes, zero + 60, outbox)
    _sweep(volumes, zero + 120, outbox)
    ((to, subject, text),) = outbox
    assert to == account
    assert subject == "Your balance is at zero: your disks are kept for 7 days"
    assert "Stopped instance disks" in text and "1 (20.0 GB)" in text
    assert "Volumes" in text and "1 (10 GB)" in text
    assert hold.human_date(zero + 7 * DAY) in text  # the config's zero_balance_hold_s, as seeded

    _sweep(volumes, zero + 4 * DAY - 60, outbox)
    assert len(outbox) == 1, "the second email waits for day 5"
    _sweep(volumes, zero + 4 * DAY + 1, outbox)
    assert len(outbox) == 2 and outbox[1][1] == "Your disks will be deleted in 3 days"

    _sweep(volumes, zero + 7 * DAY - 60, outbox)
    assert _held(job_id, disk_id, volume_id) == ("stopped", None, "available")

    counts = _sweep(volumes, zero + 7 * DAY + 1, outbox)
    assert counts["deleted"] == 1
    assert _held(job_id, disk_id, volume_id) == ("terminated", "zero_balance", "deleted")
    assert len(outbox) == 2, "no other email"
    assert _sweep(volumes, zero + 8 * DAY, outbox)["deleted"] == 0


def test_a_top_up_before_the_end_of_day_7_keeps_everything(
    paid_fleet, account, volumes  # noqa: F811
):
    owner = paid_fleet["owner"]
    job_id, disk_id = _stopped_instance_with_a_disk(paid_fleet)
    volume_id = _volume(volumes, owner)
    zero = _to_zero(owner)
    outbox: list = []
    _sweep(volumes, zero + 60, outbox)
    get_billing_engine().deposit(owner, 1, description="top up on day 6")
    _sweep(volumes, zero + 8 * DAY, outbox)
    assert _held(job_id, disk_id, volume_id) == ("stopped", None, "available")
    assert len(outbox) == 1


def test_nothing_is_deleted_while_an_email_has_not_gone_out(
    paid_fleet, account, volumes  # noqa: F811
):
    owner = paid_fleet["owner"]
    job_id, disk_id = _stopped_instance_with_a_disk(paid_fleet)
    volume_id = _volume(volumes, owner)
    zero = _to_zero(owner)
    outbox: list = []
    for n in range(20):  # an hour more than the longest wait between two tries
        counts = _sweep(volumes, zero + 8 * DAY + n * (DAY + 3600), outbox, deliver=False)
        assert counts["deleted"] == 0 and counts["waiting"] == 1
    assert len(outbox) == 2 * 20, "each email is tried again every day"
    assert _held(job_id, disk_id, volume_id) == ("stopped", None, "available")


def test_an_account_with_no_address_is_still_deleted_after_day_7(paid_fleet, volumes):  # noqa: F811
    owner = paid_fleet["owner"]
    job_id, disk_id = _stopped_instance_with_a_disk(paid_fleet)
    volume_id = _volume(volumes, owner)
    zero = _to_zero(owner)
    outbox: list = []
    try:
        assert _sweep(volumes, zero + 7 * DAY + 1, outbox)["deleted"] == 1
        assert outbox == []
        assert _held(job_id, disk_id, volume_id) == ("terminated", "zero_balance", "deleted")
    finally:
        with _get_pg_pool().connection() as conn:
            conn.execute("DELETE FROM zero_balance_hold_steps WHERE customer_id = %s", (owner,))


def test_the_wallet_shows_when_the_hold_deletes_the_disks(paid_fleet):  # noqa: F811
    owner = paid_fleet["owner"]
    assert get_billing_engine().get_wallet(owner)["disk_hold"] is None
    zero = _to_zero(owner)
    shown = get_billing_engine().get_wallet(owner)["disk_hold"]
    assert shown == {"zero_since": zero, "deletes_at": zero + 7 * DAY}


def test_a_sweep_deletes_on_the_date_the_holds_emails_gave_even_after_a_racing_publish(
    paid_fleet, account, volumes, monkeypatch  # noqa: F811
):
    """Two sweeps race on a hold's first steps while a shorter hold is published.

    The sweep that read the newer config before the other recorded the hold's
    emails under the older one still keeps the disks to the older date, the one
    the emails gave.
    """
    from tests._db_helpers import config_in_force

    owner = paid_fleet["owner"]
    job_id, disk_id = _stopped_instance_with_a_disk(paid_fleet)
    volume_id = _volume(volumes, owner)
    zero = _to_zero(owner)
    with _get_pg_pool().connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        first_version, first_terms = hold.hold_terms(cur, owner, zero)
    assert first_terms.zero_balance_hold_s >= 3 * DAY
    shorter_hold = first_terms.zero_balance_hold_s - DAY
    shorter = {
        "zero_balance_hold_s": shorter_hold,
        "zero_balance_second_email_s": min(
            first_terms.zero_balance_second_email_s, shorter_hold - DAY
        ),
    }
    real, raced = hold.hold_terms, []

    def racing(cur, who, since):
        terms = real(cur, who, since)
        if who == owner and not raced:
            raced.append(terms)
            # The other sweep read the config before the publish, and takes and
            # sends both emails under it.
            with _get_pg_pool().connection() as other:
                for step in ("zero_email", "day5_email"):
                    other.execute(
                        "INSERT INTO zero_balance_hold_steps "
                        "(customer_id, zero_since, step, status, config_version) "
                        "VALUES (%s, %s, %s, 'done', %s)",
                        (owner, zero, step, first_version),
                    )
        return terms

    outbox: list = []
    with config_in_force(shorter, reason="a shorter hold, published while two sweeps ran"):
        monkeypatch.setattr(hold, "hold_terms", racing)
        counts = _sweep(volumes, zero + shorter_hold + DAY // 2, outbox)
        assert raced and raced[0][1].zero_balance_hold_s == shorter_hold, "it read the newer config"
        assert counts["deleted"] == 0
        assert _held(job_id, disk_id, volume_id) == ("stopped", None, "available")
        monkeypatch.setattr(hold, "hold_terms", real)
        assert _sweep(volumes, zero + first_terms.zero_balance_hold_s + 1, outbox)["deleted"] == 1
    assert _held(job_id, disk_id, volume_id) == ("terminated", "zero_balance", "deleted")
    assert outbox == [], "the other sweep sent both emails"
