"""When automatic top-up turns itself off, the customer is told once, in the app and by email.

Found on 25 December 2026: the third decline in a row turned a wallet's
top-up off and wrote one log line. The customer went on thinking their card
would be charged, until their balance ran out and their instances stopped.

The notice is queued in the transaction that turns it off, so there is never
one without the other. The email is an effect of its own, created with the
notice and tried again until the mail server takes it.
"""

from __future__ import annotations

import os
import secrets

os.environ.setdefault("XCELSIOR_API_TOKEN", "")
os.environ.setdefault("XCELSIOR_ENV", "test")

import pytest

from billing import cad_to_micros
from control_plane.billing_effects import handle_wallet_notice, publish_committed_effects
from control_plane.outbox import OutboxEvent
from tests.test_automatic_top_up_survives_declines_outages_and_repeats import (  # noqa: F401
    START_CAD,
    THRESHOLD_CAD,
    TOPUP_CAD,
    _decline,
    _sql,
    _turn_on,
    _wallet,
    bank,
    clock,
    customer,
    engine,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("XCELSIOR_POSTGRES_DSN"), reason="needs the test database"
)

KIND = "billing_auto_topup_off"
RETRY_WAITS = (0, 61, 301)


@pytest.fixture
def account(customer):  # noqa: F811
    """The person behind the wallet."""
    email = f"{customer}@example.test"
    _sql(
        "INSERT INTO users (email, user_id, customer_id, name, password_hash, salt, created_at) "
        "VALUES (%s, %s, %s, 'Ada Lovelace', '', '', 0)",
        email,
        f"user-{customer}",
        customer,
    )
    return email


@pytest.fixture
def mail(monkeypatch):
    """The mail server: what it was given, and whether it takes it."""
    import scheduler

    class _Mail:
        up = True
        sent: list[tuple[str, str, str]] = []

    server = _Mail()
    server.sent = []

    def send(subject, body, to_email=None, *, html_body=None):
        if server.up:
            server.sent.append((to_email, subject, body))
        return server.up

    monkeypatch.setitem(scheduler.ALERT_CONFIG, "email_enabled", True)
    monkeypatch.setattr(scheduler, "send_email", send)
    return server


def _decline_three_times(engine, bank, clock):  # noqa: F811
    bank.answers += [_decline(), _decline(), _decline()]
    for wait in RETRY_WAITS:
        clock(wait)
        engine.check_low_balance_and_topup()


def _events(customer_id: str) -> list[OutboxEvent]:
    """The wallet's queued effects, oldest first."""
    rows = _sql(
        "SELECT event_id, event_type, payload, headers, idempotency_key FROM outbox_events "
        "WHERE aggregate_id = %s AND destination_class = 'billing_notice' "
        "AND (payload->>'kind') = %s ORDER BY created_at, event_type DESC",
        customer_id,
        KIND,
    )
    return [
        OutboxEvent(
            event_id=str(row[0]),
            aggregate_type="wallet",
            aggregate_id=customer_id,
            event_type=row[1],
            payload=row[2],
            headers=row[3],
            destination_class="billing_notice",
            idempotency_key=row[4],
            attempt_count=1,
        )
        for row in rows
    ]


def _notices(customer_id: str) -> list[tuple]:
    return _sql(
        "SELECT n.title, n.body FROM notifications n JOIN users u ON u.user_id = n.user_id "
        "WHERE u.customer_id = %s AND n.type = %s",
        customer_id,
        KIND,
    )


def test_the_third_decline_tells_the_customer_in_the_app_and_by_email(
    engine, customer, account, bank, clock, mail  # noqa: F811
):
    _decline_three_times(engine, bank, clock)
    assert _wallet(customer, "auto_topup_enabled") is False

    (notice,) = _events(customer)
    handle_wallet_notice(notice)

    ((title, body),) = _notices(customer)
    assert title == "Automatic top-up is off"
    assert "3 times in a row" in body and "$5.00" in body

    notice, email = _events(customer)
    assert not mail.sent, "the email is an effect of its own"
    assert account not in str(email.payload), "the queue holds no address"
    handle_wallet_notice(email)

    ((to, subject, text),) = mail.sent
    assert to == account
    assert subject == "Automatic top-up is off"
    assert text.count("Hi Ada,") == 1
    assert "3 times in a row" in text and "$5.00" in text and "$25.00" in text
    assert "/dashboard/billing" in text


def test_one_or_two_declines_tell_nobody(engine, customer, account, bank, clock):  # noqa: F811
    bank.answers += [_decline(), _decline()]
    for wait in RETRY_WAITS[:2]:
        clock(wait)
        engine.check_low_balance_and_topup()
    assert _wallet(customer, "auto_topup_failures") == 2
    assert _events(customer) == []


def test_two_sweeps_that_both_get_the_third_decline_tell_the_customer_once(
    engine, customer, account, bank, clock  # noqa: F811
):
    _decline_three_times(engine, bank, clock)
    wallet = engine.get_wallet(customer)
    engine._record_topup_attempt(wallet, at=wallet["last_topup_attempt_at"], declines=3)
    assert len(_events(customer)) == 1


def test_a_customer_who_turned_it_off_themselves_is_not_told_that_it_turned_off(
    engine, customer, account, bank, clock  # noqa: F811
):
    wallet = engine.get_wallet(customer)
    engine.configure_auto_topup(customer, False, TOPUP_CAD, THRESHOLD_CAD)
    engine._record_topup_attempt(wallet, at=1.0, declines=3)
    assert _events(customer) == []


def test_a_customer_who_changed_the_card_during_the_last_charge_keeps_top_up_and_gets_no_notice(
    engine, customer, account, bank  # noqa: F811
):
    wallet = engine.get_wallet(customer)
    _turn_on(engine, customer, "pm_test_another_card")
    engine._record_topup_attempt(wallet, at=1.0, declines=3)
    assert _wallet(customer, "auto_topup_enabled") is True
    assert _events(customer) == []


def test_each_time_it_turns_itself_off_is_told(
    engine, customer, account, bank, clock  # noqa: F811
):
    _decline_three_times(engine, bank, clock)
    _turn_on(engine, customer)
    clock(3600)
    _decline_three_times(engine, bank, clock)
    assert len(_events(customer)) == 2


def test_the_notice_and_the_switch_are_saved_together_or_not_at_all(
    engine, customer, account, bank, clock, monkeypatch  # noqa: F811
):
    """A failure to queue it leaves top-up on, so the next sweep does both."""
    import control_plane.billing_effects as effects

    bank.answers += [_decline(), _decline(), _decline()]
    for wait in RETRY_WAITS[:2]:
        clock(wait)
        engine.check_low_balance_and_topup()

    def broken(*args, **kwargs):
        raise RuntimeError("the outbox cannot be written")

    with monkeypatch.context() as patch:
        patch.setattr(effects, "append_event", broken)
        clock(301)
        engine.check_low_balance_and_topup()
    assert _wallet(customer, "auto_topup_enabled") is True
    assert _wallet(customer, "auto_topup_failures") == 2

    engine.check_low_balance_and_topup()
    assert _wallet(customer, "auto_topup_enabled") is False
    assert len(_events(customer)) == 1
    assert bank.reached_the_bank == 3, "the repeat was answered with the saved decline"


def test_an_email_the_mail_server_did_not_take_is_tried_again(
    engine, customer, account, bank, clock, mail  # noqa: F811
):
    _decline_three_times(engine, bank, clock)
    handle_wallet_notice(_events(customer)[0])
    _notice, email = _events(customer)

    mail.up = False
    with pytest.raises(RuntimeError, match="email"):
        handle_wallet_notice(email)
    mail.up = True
    handle_wallet_notice(email)
    assert len(mail.sent) == 1


def test_a_notice_delivered_twice_makes_one_notice_and_one_email(
    engine, customer, account, bank, clock, mail  # noqa: F811
):
    """The API may deliver a committed notice at once, and the outbox delivers it again."""
    _decline_three_times(engine, bank, clock)
    (notice,) = _events(customer)
    publish_committed_effects(notice_ids=["notif-billing-" + notice.event_id])
    handle_wallet_notice(notice)
    assert len(_notices(customer)) == 1
    assert len(_events(customer)) == 2


def test_a_low_balance_notice_is_still_shown_in_the_app_only(
    engine, customer, account, bank, mail  # noqa: F811
):
    from control_plane.billing_effects import queue_wallet_notice

    with engine._conn() as conn:
        queue_wallet_notice(conn, customer, "billing_low_balance", "Low", "Top up", {})
    row = _sql(
        "SELECT event_id, payload FROM outbox_events WHERE aggregate_id = %s "
        "AND payload->>'kind' = 'billing_low_balance'",
        customer,
    )[0]
    handle_wallet_notice(
        OutboxEvent(
            event_id=str(row[0]),
            aggregate_type="wallet",
            aggregate_id=customer,
            event_type="billing.v1.wallet_notice_requested",
            payload=row[1],
            headers={},
            destination_class="billing_notice",
            idempotency_key="wallet_notice:" + secrets.token_hex(8),
            attempt_count=1,
        )
    )
    assert not _sql(
        "SELECT 1 FROM outbox_events WHERE aggregate_id = %s "
        "AND event_type = 'billing.v1.wallet_email_requested'",
        customer,
    )


@pytest.mark.parametrize("who", ["the synthetic monitor", "a deleted account", "no mail server"])
def test_there_is_nobody_or_nothing_to_email(
    engine, customer, account, bank, clock, mail, monkeypatch, who  # noqa: F811
):
    _decline_three_times(engine, bank, clock)
    handle_wallet_notice(_events(customer)[0])
    _notice, email = _events(customer)
    if who == "the synthetic monitor":
        from synthetic_accounts import MONITOR_EMAILS_ENV

        monkeypatch.setenv(MONITOR_EMAILS_ENV, account)
    elif who == "a deleted account":
        _sql("DELETE FROM notifications WHERE user_id = %s", f"user-{customer}")
        _sql("DELETE FROM users WHERE user_id = %s", f"user-{customer}")
    else:
        import scheduler

        monkeypatch.setitem(scheduler.ALERT_CONFIG, "email_enabled", False)
    handle_wallet_notice(email)
    assert mail.sent == []


def test_the_email_at_zero_says_nothing_can_run():
    from topup_emails import auto_topup_off

    empty = auto_topup_off(
        "Ada", declines=3, balance_micros=0, amount_micros=cad_to_micros(25), root="https://x.test"
    )
    funded = auto_topup_off(
        "Ada",
        declines=3,
        balance_micros=cad_to_micros(START_CAD),
        amount_micros=cad_to_micros(25),
        root="https://x.test",
    )
    assert "nothing can run until you add funds" in empty.text
    assert "your instances stop" in funded.text and "nothing can run" not in funded.text
