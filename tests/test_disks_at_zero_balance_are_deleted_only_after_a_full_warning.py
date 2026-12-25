"""Disks at zero balance are deleted only after a full warning, however late the warning went out.

The second email of a zero-balance hold says when the disks are deleted, days
ahead. When the emails went out late (mail was down, the sweep was down, or too
many accounts were in front), one sweep sent "deleted in 3 days" and deleted
everything seconds later. Three failed sends, ten minutes apart, also ended the
emails for good, and a sweep looked at only the 100 oldest holds, so stuck ones
kept newer customers from being told at all.

Real PostgreSQL and the real billing engine; emails go to a list, volume storage
is stubbed, no Stripe calls and no real payments.
"""

from __future__ import annotations

import uuid

import pytest

import zero_balance_hold as hold
from billing import get_billing_engine
from db import _get_pg_pool
from tests._paid_fleet import paid_fleet  # noqa: F401  (fixture)
from tests.test_at_zero_balance_disks_are_held_seven_days_with_two_emails_then_deleted import (
    DAY,
    _sweep,
    _to_zero,
    _volume,
    account,  # noqa: F401  (fixture)
    volumes,  # noqa: F401  (fixture)
)

MINUTE, HOUR = 60, 3600


def _volume_status(volume_id: str) -> str:
    with _get_pg_pool().connection() as conn:
        return conn.execute(
            "SELECT status FROM volumes WHERE volume_id = %s", (volume_id,)
        ).fetchone()[0]


def _shown_deletion(owner: str, now: float) -> float:
    with _get_pg_pool().connection() as conn:
        zero_since = conn.execute(
            "SELECT zero_since FROM wallets WHERE customer_id = %s", (owner,)
        ).fetchone()[0]
        view = hold.hold_view({"customer_id": owner, "zero_since": zero_since}, conn, now=now)
    assert view is not None
    return view["deletes_at"]


def test_a_warning_that_goes_out_late_still_gives_its_three_days(
    paid_fleet, account, volumes  # noqa: F811
):
    owner = paid_fleet["owner"]
    volume_id = _volume(volumes, owner)
    zero = _to_zero(owner)
    outbox: list = []

    late = zero + 8 * DAY  # no sweep ran until a day after the disks were due to go
    assert _sweep(volumes, late, outbox)["deleted"] == 0
    assert [subject for _, subject, _ in outbox] == [
        "Your balance is at zero: your disks are kept for 3 days",
        "Your disks will be deleted in 3 days",
    ]
    assert all(hold.human_date(late + 3 * DAY) in text for _, _, text in outbox)
    assert _shown_deletion(owner, late + HOUR) == pytest.approx(late + 3 * DAY, abs=60)

    _sweep(volumes, late + 3 * DAY - HOUR, outbox)
    assert _volume_status(volume_id) == "available"
    assert _sweep(volumes, late + 3 * DAY + HOUR, outbox)["deleted"] == 1
    assert _volume_status(volume_id) == "deleted"
    assert len(outbox) == 2


def test_the_first_email_counts_the_days_that_are_left_when_it_is_sent(
    paid_fleet, account, volumes  # noqa: F811
):
    owner = paid_fleet["owner"]
    _volume(volumes, owner)
    zero = _to_zero(owner)
    outbox: list = []
    _sweep(volumes, zero + 2 * DAY, outbox)
    ((_, subject, text),) = outbox
    assert subject == "Your balance is at zero: your disks are kept for 5 days"
    assert hold.human_date(zero + 7 * DAY) in text


def test_an_email_is_sent_once_mail_works_again_however_long_it_was_down(
    paid_fleet, account, volumes  # noqa: F811
):
    owner = paid_fleet["owner"]
    volume_id = _volume(volumes, owner)
    zero = _to_zero(owner)
    refused: list = []
    for n in range(1, 2 * 24 * 6):  # two days of sweeps, one every ten minutes
        _sweep(volumes, zero + n * 10 * MINUTE, refused, deliver=False)
    assert 4 <= len(refused) <= 8, "tried again, further and further apart"

    outbox: list = []
    for n in range(1, 6 * 25):
        _sweep(volumes, zero + 2 * DAY + n * 10 * MINUTE, outbox)
    assert [subject for _, subject, _ in outbox] == [
        "Your balance is at zero: your disks are kept for 5 days"
    ]
    assert _volume_status(volume_id) == "available"


def test_stuck_holds_never_keep_a_newer_customer_from_being_told(
    paid_fleet, account, volumes  # noqa: F811
):
    owner = paid_fleet["owner"]
    _volume(volumes, owner)
    zero = _to_zero(owner)
    tag = f"stuck-{uuid.uuid4().hex[:8]}"
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "INSERT INTO wallets (customer_id, status, suspension_reason, created_at, updated_at) "
            "SELECT %s || n, 'suspended', 'low_balance', %s, %s FROM generate_series(1, 100) n",
            (tag, zero, zero),
        )
        conn.execute(
            "UPDATE wallets SET zero_since = %s WHERE customer_id LIKE %s", (zero - DAY, tag + "%")
        )
        conn.execute(
            "INSERT INTO volumes (volume_id, owner_id, name, size_gb, status, created_at) "
            "SELECT %s || n, %s || n, %s || n, 1, 'available', %s FROM generate_series(1, 100) n",
            (tag, tag, tag, zero - DAY),
        )
    outbox: list = []
    try:
        _sweep(volumes, zero + 10 * MINUTE, outbox)
    finally:
        with _get_pg_pool().connection() as conn:
            for table, column in (
                ("zero_balance_hold_steps", "customer_id"),
                ("volumes", "owner_id"),
                ("wallet_zero_periods", "customer_id"),
                ("wallets", "customer_id"),
            ):
                conn.execute(f"DELETE FROM {table} WHERE {column} LIKE %s", (tag + "%",))
    assert [to for to, _, _ in outbox] == [account]


def test_a_customer_who_paid_while_the_sweep_ran_is_not_told_their_disks_will_go(
    paid_fleet, account, volumes, monkeypatch  # noqa: F811
):
    owner = paid_fleet["owner"]
    volume_id = _volume(volumes, owner)
    zero = _to_zero(owner)
    outbox: list = []
    real = hold.held

    def paid_meanwhile(cur, who):
        stored = real(cur, who)
        if who == owner:
            get_billing_engine().deposit(owner, 5, description="top up during the sweep")
        return stored

    monkeypatch.setattr(hold, "held", paid_meanwhile)
    _sweep(volumes, zero + 4 * DAY + HOUR, outbox)
    assert outbox == []
    assert _volume_status(volume_id) == "available"


def test_a_deletion_that_keeps_failing_is_tried_again_until_it_works(
    paid_fleet, account, volumes, monkeypatch  # noqa: F811
):
    owner = paid_fleet["owner"]
    volume_id = _volume(volumes, owner)
    zero = _to_zero(owner)
    outbox: list = []
    _sweep(volumes, zero + 10 * MINUTE, outbox)
    _sweep(volumes, zero + 4 * DAY + MINUTE, outbox)

    monkeypatch.setattr(volumes[0], "_destroy_volume_storage", lambda *a, **k: False)
    for n in range(12):
        assert _sweep(volumes, zero + 7 * DAY + n * HOUR + MINUTE, outbox)["deleted"] == 0
    monkeypatch.setattr(volumes[0], "_destroy_volume_storage", lambda *a, **k: True)
    deleted = sum(
        _sweep(volumes, zero + 8 * DAY + n * HOUR, outbox)["deleted"] for n in range(1, 26)
    )
    assert deleted == 1
    assert _volume_status(volume_id) == "deleted"
    assert len(outbox) == 2, "no other email"


def test_the_first_email_is_not_sent_once_the_second_has_said_more(
    paid_fleet, account, volumes  # noqa: F811
):
    owner = paid_fleet["owner"]
    volume_id = _volume(volumes, owner)
    zero = _to_zero(owner)
    sent: list = []

    def sweep_where(goes_out, now):
        def send(subject, text, html, to):
            if goes_out(subject):
                sent.append(subject)
                return True
            return False

        return hold.sweep(
            now=now,
            send=send,
            root="https://xcelsior.test",
            billing=get_billing_engine(),
            volumes=volumes[0],
        )

    second = "Your disks will be deleted in 3 days"
    sweep_where(lambda subject: subject == second, zero + 4 * DAY + MINUTE)
    assert sent == [second]
    assert sweep_where(lambda subject: True, zero + 7 * DAY + HOUR)["deleted"] == 1
    assert sent == [second], "nothing says the disks are kept on the day they are deleted"
    assert _volume_status(volume_id) == "deleted"


def test_a_sweep_stops_sending_when_the_mail_server_is_down(monkeypatch):
    """Every background job waits for the sweep, so it does not wait on a dead server for each account."""
    tag = f"down-{uuid.uuid4().hex[:8]}"
    zero = 1_800_000_000.0
    tried: list = []
    monkeypatch.setattr(hold, "_account", lambda cur, owner: {"email": owner, "name": "Pat"})
    try:
        with _get_pg_pool().connection() as conn:
            conn.execute(
                "INSERT INTO wallets"
                " (customer_id, status, suspension_reason, created_at, updated_at)"
                " SELECT %s || n, 'suspended', 'low_balance', %s, %s FROM generate_series(1, 20) n",
                (tag, zero, zero),
            )
            conn.execute(
                "UPDATE wallets SET zero_since = %s WHERE customer_id LIKE %s", (zero, tag + "%")
            )
            conn.execute(
                "INSERT INTO volumes (volume_id, owner_id, name, size_gb, status, created_at)"
                " SELECT %s || n, %s || n, %s || n, 1, 'available', %s"
                " FROM generate_series(1, 20) n",
                (tag, tag, tag, zero),
            )

        def dead(subject, text, html, to):
            tried.append(to)
            return False

        def sweep(now):
            hold.sweep(now=now, send=dead, root="https://xcelsior.test")
            return len(tried)

        assert sweep(zero + MINUTE) == hold.MAIL_DOWN_AFTER
        assert sweep(zero + 11 * MINUTE) == 2 * hold.MAIL_DOWN_AFTER
    finally:
        with _get_pg_pool().connection() as conn:
            for table, column in (
                ("zero_balance_hold_steps", "customer_id"),
                ("volumes", "owner_id"),
                ("wallet_zero_periods", "customer_id"),
                ("wallets", "customer_id"),
            ):
                conn.execute(f"DELETE FROM {table} WHERE {column} LIKE %s", (tag + "%",))
