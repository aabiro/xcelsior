"""A test-mode Stripe event never moves money in a live deployment.

The webhook endpoint verifies a delivery against every configured signing
secret, the sandbox one included, and ``_handle_payment_succeeded`` credits a
wallet from the event's own metadata when no local ``payment_intents`` row
matches. Together that let anyone holding a test-mode key mint wallet credit on
production: create a test PaymentIntent whose metadata names a customer, pay
it with a test card, and let the sandbox webhook deliver it. Seven test-mode
``payment_intent.succeeded`` events reached production in April 2026; none
matched a deposit, by luck rather than design (found 2026-12-07).
"""

from __future__ import annotations

import json
import os
import secrets
import time

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

import stripe_connect  # noqa: E402
from billing import BillingEngine  # noqa: E402

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _conn:
        _conn.execute("SELECT livemode FROM stripe_event_inbox LIMIT 0")
    _PG = True
except Exception:  # pragma: no cover - no database
    _PG = False

pytestmark = pytest.mark.skipif(not _PG, reason="PostgreSQL not available")


@pytest.fixture
def customer():
    customer_id = f"testmode-{secrets.token_hex(4)}"
    BillingEngine().get_wallet(customer_id)
    yield customer_id
    # The wallet and its ledger rows stay: the ledger is append-only, and the
    # customer id is new each run.
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "DELETE FROM stripe_event_inbox WHERE payload->'data'->'object'->'metadata'->>'customer_id' = %s",
            (customer_id,),
        )
        conn.commit()


def _deliver(customer_id: str, *, livemode: bool) -> str:
    """Put a wallet-deposit success in the inbox, as a verified delivery would."""
    event_id = f"evt_{secrets.token_hex(8)}"
    event = {
        "id": event_id,
        "type": "payment_intent.succeeded",
        "livemode": livemode,
        "data": {
            "object": {
                "id": f"pi_{secrets.token_hex(8)}",
                "amount": 50_000,
                "amount_received": 50_000,
                "metadata": {"customer_id": customer_id, "product_type": "wallet_deposit"},
            }
        },
    }
    with _get_pg_pool().connection() as conn:
        conn.execute(
            """INSERT INTO stripe_event_inbox
                 (event_id, event_type, stripe_account, livemode, api_version,
                  created_unix, received_at, payload, status, attempts, next_retry_at)
               VALUES (%s, 'payment_intent.succeeded', '', %s, '', 0, %s, %s::jsonb,
                       'pending', 0, %s)""",
            (event_id, livemode, time.time(), json.dumps(event), time.time()),
        )
        conn.commit()
    assert stripe_connect.StripeConnectManager()._process_single_event(event_id)
    return event_id


def _status(event_id: str) -> str:
    with _get_pg_pool().connection() as conn:
        return conn.execute(
            "SELECT status FROM stripe_event_inbox WHERE event_id = %s", (event_id,)
        ).fetchone()[0]


def test_a_test_mode_deposit_credits_nothing_in_a_live_deployment(monkeypatch, customer):
    monkeypatch.setattr(stripe_connect, "_STRIPE_MODE", "live")
    event_id = _deliver(customer, livemode=False)
    assert (
        BillingEngine().get_wallet(customer)["balance_cad"] == 0
    ), "a test card's $500 became real wallet credit"
    assert _status(event_id) == "ignored"


def _kinds(customer_id: str) -> dict[str, int]:
    with _get_pg_pool().connection() as conn:
        row = conn.execute(
            "SELECT paid_credit_micros, platform_credit_micros, unfunded_credit_micros"
            " FROM wallets WHERE customer_id = %s",
            (customer_id,),
        ).fetchone()
    return {"paid": int(row[0]), "platform": int(row[1]), "unfunded": int(row[2])}


def test_the_same_event_in_live_mode_still_credits(monkeypatch, customer):
    """The control: the guard is about the mode, not about deposits."""
    monkeypatch.setattr(stripe_connect, "_STRIPE_MODE", "live")
    event_id = _deliver(customer, livemode=True)
    assert BillingEngine().get_wallet(customer)["balance_cad"] == pytest.approx(500.0)
    assert _kinds(customer) == {"paid": 500_000_000, "platform": 0, "unfunded": 0}
    assert _status(event_id) == "processed"


def test_a_sandbox_deployment_applies_test_mode_events(monkeypatch, customer):
    monkeypatch.setattr(stripe_connect, "_STRIPE_MODE", "sandbox")
    _deliver(customer, livemode=False)
    assert BillingEngine().get_wallet(customer)["balance_cad"] == pytest.approx(500.0)


# ── The top-up canary: a synthetic account pays in test mode ───────────
#
# The one test-mode payment a live deployment applies is an intent this server
# created in test mode for an account marked synthetic with a canary address
# (core/synthetic_accounts.py). Everything else above still holds for everyone
# else, including a marked account with a real address.


def _account(*, synthetic: bool, canary_address: bool = True) -> str:
    from db import UserStore

    suffix = secrets.token_hex(6)
    email = (
        f"synthetic-canary+{suffix}@example.com" if canary_address else f"real-{suffix}@example.com"
    )
    customer_id = f"testmode-{suffix}"
    UserStore.create_user(
        {
            "user_id": f"user-{suffix}",
            "email": email,
            "customer_id": customer_id,
            "name": "Top-up probe",
            "role": "submitter",
            "email_verified": 1,
        }
    )
    if synthetic:
        # As registration marks the monitor's sign-up.
        UserStore.update_user(email, {"preferences": {"synthetic": True}})
    BillingEngine().get_wallet(customer_id)
    return customer_id


@pytest.fixture
def accounts():
    made: list[str] = []

    def make(**kwargs) -> str:
        made.append(_account(**kwargs))
        return made[-1]

    yield make
    from db import auth_connection

    with _get_pg_pool().connection() as conn:
        for customer_id in made:
            conn.execute("DELETE FROM payment_intents WHERE customer_id = %s", (customer_id,))
        conn.commit()
    with auth_connection() as conn:
        for customer_id in made:
            conn.execute("DELETE FROM users WHERE customer_id = %s", (customer_id,))


def _register_intent(customer_id: str, credit_cents: int = 500) -> str:
    """The row create_credit_deposit writes for the intent it created."""
    si_id = f"pi_{secrets.token_hex(8)}"
    with _get_pg_pool().connection() as conn:
        conn.execute(
            """INSERT INTO payment_intents
                 (intent_id, customer_id, amount_cents, currency, status,
                  stripe_intent_id, description, created_at)
               VALUES (%s, %s, %s, 'cad', 'created', %s, 'probe', %s)""",
            (f"pi_{secrets.token_hex(12)}", customer_id, credit_cents, si_id, time.time()),
        )
        conn.commit()
    return si_id


def _deliver_intent(si_id: str, customer_id: str, *, livemode: bool, cents: int = 500) -> str:
    event_id = f"evt_{secrets.token_hex(8)}"
    event = {
        "id": event_id,
        "type": "payment_intent.succeeded",
        "livemode": livemode,
        "data": {
            "object": {
                "id": si_id,
                "livemode": livemode,
                "amount": cents,
                "amount_received": cents,
                "metadata": {"customer_id": customer_id, "product_type": "wallet_deposit"},
            }
        },
    }
    with _get_pg_pool().connection() as conn:
        conn.execute(
            """INSERT INTO stripe_event_inbox
                 (event_id, event_type, stripe_account, livemode, api_version,
                  created_unix, received_at, payload, status, attempts, next_retry_at)
               VALUES (%s, 'payment_intent.succeeded', '', %s, '', 0, %s, %s::jsonb,
                       'pending', 0, %s)""",
            (event_id, livemode, time.time(), json.dumps(event), time.time()),
        )
        conn.commit()
    assert stripe_connect.StripeConnectManager()._process_single_event(event_id)
    return event_id


def _ledger(customer_id: str) -> list[tuple[str, int]]:
    with _get_pg_pool().connection() as conn:
        return [
            (r[0], int(r[1]))
            for r in conn.execute(
                "SELECT tx_type, amount_micros FROM ledger_transactions WHERE customer_id = %s",
                (customer_id,),
            ).fetchall()
        ]


def test_a_synthetic_accounts_test_mode_top_up_is_credited_as_a_credit(monkeypatch, accounts):
    monkeypatch.setattr(stripe_connect, "_STRIPE_MODE", "live")
    customer = accounts(synthetic=True)
    si_id = _register_intent(customer, credit_cents=500)
    event_id = _deliver_intent(si_id, customer, livemode=False)

    assert _status(event_id) == "processed"
    wallet = BillingEngine().get_wallet(customer)
    assert wallet["balance_cad"] == pytest.approx(5.0)
    assert _ledger(customer) == [("credit", 5_000_000)], "test money was recorded as a deposit"
    assert int(wallet.get("total_deposited_micros") or 0) == 0
    # Test money has nothing behind it, so a host earns nothing on what it buys.
    assert _kinds(customer) == {"paid": 0, "platform": 0, "unfunded": 5_000_000}


def test_the_amount_is_the_registered_one_not_the_events(monkeypatch, accounts):
    monkeypatch.setattr(stripe_connect, "_STRIPE_MODE", "live")
    customer = accounts(synthetic=True)
    si_id = _register_intent(customer, credit_cents=500)
    _deliver_intent(si_id, customer, livemode=False, cents=900_000)
    assert BillingEngine().get_wallet(customer)["balance_cad"] == pytest.approx(5.0)


@pytest.mark.parametrize(
    "who",
    [
        "a real account's intent",
        "a synthetic account without a registered intent",
        "a marked account with a real address",
    ],
)
def test_no_other_test_mode_payment_is_applied(monkeypatch, accounts, who):
    monkeypatch.setattr(stripe_connect, "_STRIPE_MODE", "live")
    if who == "a real account's intent":
        customer = accounts(synthetic=False)
        si_id = _register_intent(customer)
    elif who == "a synthetic account without a registered intent":
        customer = accounts(synthetic=True)
        si_id = f"pi_{secrets.token_hex(8)}"
    else:
        customer = accounts(synthetic=True, canary_address=False)
        si_id = _register_intent(customer)
    event_id = _deliver_intent(si_id, customer, livemode=False)
    assert _status(event_id) == "ignored"
    assert BillingEngine().get_wallet(customer)["balance_cad"] == 0
    assert _ledger(customer) == []


def test_the_handler_refuses_test_money_the_inbox_did_not_screen(monkeypatch, accounts):
    """Defence in depth: the money path checks again, whoever calls it."""
    monkeypatch.setattr(stripe_connect, "_STRIPE_MODE", "live")
    customer = accounts(synthetic=False)
    si_id = _register_intent(customer)
    stripe_connect.StripeConnectManager()._handle_payment_succeeded(
        {"id": si_id, "livemode": False, "amount": 500, "metadata": {}},
        f"evt_{secrets.token_hex(8)}",
    )
    assert _ledger(customer) == []


# ── Which Stripe a customer's payment goes through ────────────────────


class _Resource:
    OBJECT_NAME = "probe"
    calls: list[dict] = []

    @classmethod
    def create(cls, **params):
        cls.calls.append(params)
        return params


def test_the_keyed_client_puts_its_key_on_every_call_and_leaves_the_rest():
    import types

    fake = types.ModuleType("fake_stripe")
    fake.PaymentIntent = _Resource
    fake.tax = types.ModuleType("fake_stripe.tax")
    fake.tax.Calculation = _Resource
    fake.error = types.SimpleNamespace(CardError=KeyError)
    client = stripe_connect._KeyedStripe(fake, "sk_test_probe")

    _Resource.calls.clear()
    client.PaymentIntent.create(amount=1)
    client.tax.Calculation.create(currency="cad")
    assert [c.get("api_key") for c in _Resource.calls] == ["sk_test_probe", "sk_test_probe"]
    assert client.error.CardError is KeyError, "error classes must stay catchable"


def test_only_a_synthetic_account_on_a_live_deployment_goes_to_test_mode(monkeypatch, accounts):
    monkeypatch.setattr(stripe_connect, "_STRIPE_MODE", "live")
    monkeypatch.setattr(stripe_connect, "stripe", object())
    monkeypatch.setattr(stripe_connect, "_SANDBOX_SECRET_KEY", "sk_test_probe")

    real = accounts(synthetic=False)
    client, test_mode = stripe_connect.stripe_for_customer(real)
    assert client is stripe_connect.stripe and test_mode is False

    synthetic = accounts(synthetic=True)
    client, test_mode = stripe_connect.stripe_for_customer(synthetic)
    assert isinstance(client, stripe_connect._KeyedStripe) and test_mode is True
    assert client._api_key == "sk_test_probe"

    marked_but_real = accounts(synthetic=True, canary_address=False)
    assert stripe_connect.stripe_for_customer(marked_but_real)[1] is False

    monkeypatch.setattr(stripe_connect, "_STRIPE_MODE", "sandbox")
    assert stripe_connect.stripe_for_customer(synthetic) == (stripe_connect.stripe, False)


@pytest.mark.parametrize("key", ["", "sk_live_probe", "rk_test_probe"])
def test_a_synthetic_account_never_pays_live_when_no_test_key_is_set(monkeypatch, accounts, key):
    monkeypatch.setattr(stripe_connect, "_STRIPE_MODE", "live")
    monkeypatch.setattr(stripe_connect, "stripe", object())
    monkeypatch.setattr(stripe_connect, "_SANDBOX_SECRET_KEY", key)
    with pytest.raises(stripe_connect.TestModeUnavailable):
        stripe_connect.stripe_for_customer(accounts(synthetic=True))
