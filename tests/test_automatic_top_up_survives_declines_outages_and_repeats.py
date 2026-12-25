"""An automatic top-up tries the card again when it should, and never charges twice.

Found on 24 December 2026, reading the sweep against Stripe's own rules
(https://docs.stripe.com/error-low-level, https://docs.stripe.com/webhooks):

* Three declines turn a wallet's top-up off. Turning it on again left the
  failure count at three, and the sweep skips such a wallet: the page said
  "on" and the card was never charged again.
* Every try within fifteen minutes sent the same idempotency key, and Stripe
  answers a repeated key with the saved result, a decline included. The two
  retries never reached the bank, so one decline spent all three.
* Any error counted as the card's failure, so an outage at Stripe turned off
  top-up for every wallet that was low during it.
* A card was charged again every fifteen minutes until Stripe's confirmation
  of the first charge was credited, however late it was.
* One payment can arrive as two events, and each credited the wallet.
* Stripe attaches the payment to every decline, and each was recorded as
  waiting for the cardholder's bank; then the ``payment_failed`` event marked
  the real ones failed, and the link to finish them was refused.
* A charge whose answer was lost was found again only by repeating the request.
  Once the customer changed the card or the amount, or Stripe dropped the key
  after a day, the next request was a second charge. Stripe is now asked for the
  payments it took before any card is charged.
"""

from __future__ import annotations

import os
import secrets
import types

os.environ.setdefault("XCELSIOR_API_TOKEN", "")
os.environ.setdefault("XCELSIOR_ENV", "test")

import pytest
import stripe

import billing as billing_module
from billing import BillingEngine, cad_to_micros
from tests._stripe_payments import no_payments, payment_list

pytestmark = pytest.mark.skipif(
    not os.environ.get("XCELSIOR_POSTGRES_DSN"), reason="needs the test database"
)

START_CAD, TOPUP_CAD, THRESHOLD_CAD = 5.0, 25.0, 10.0
CARD = "pm_test_saved_card"


def _sql(query: str, *args):
    from db import _get_pg_pool

    with _get_pg_pool().connection() as conn:
        cur = conn.execute(query, args)
        rows = cur.fetchall() if cur.description else []
        conn.commit()
    return rows


def _wallet(customer: str, column: str):
    return _sql(f"SELECT {column} FROM wallets WHERE customer_id = %s", customer)[0][0]


def _decline(decline_code: str = "insufficient_funds", *, intent: str | None = None) -> Exception:
    """A decline as Stripe sends it: the payment is attached whatever the reason."""
    message = "Your card was declined."
    return stripe.CardError(
        message=message,
        param="payment_method",
        code="card_declined",
        http_status=402,
        json_body={
            "error": {
                "type": "card_error",
                "code": "card_declined",
                "decline_code": decline_code,
                "message": message,
                "payment_intent": {
                    "id": intent or f"pi_{secrets.token_hex(8)}",
                    "status": "requires_payment_method",
                },
            }
        },
    )


class _Stripe:
    """Stripe as documented: a repeated key gets the first saved result back."""

    def __init__(self):
        self.answers: list = []  # what the bank says to each new request, in order
        self.requests: list[dict] = []
        self.saved: dict[str, object] = {}
        self.sent: dict[str, tuple] = {}
        self.taken: list[dict] = []  # the payments it holds, newest first
        self.reached_the_bank = 0
        self.PaymentIntent = types.SimpleNamespace(create=self._create, list=self._list)

    def _list(self, *, customer: str, created: dict, limit: int):
        return payment_list(
            [
                payment
                for payment in self.taken
                if payment["customer"] == customer and payment["created"] >= created["gte"]
            ][:limit]
        )

    def forget_keys(self) -> None:
        """Stripe drops a key after a day; the payment made under it stays."""
        self.saved.clear()
        self.sent.clear()

    def _create(self, **request):
        self.requests.append(request)
        key = request["idempotency_key"]
        parameters = (request["payment_method"], request["amount"])
        if self.sent.setdefault(key, parameters) != parameters:
            raise stripe.IdempotencyError("Keys can only be used with the same parameters")
        if key not in self.saved:
            answer = self.answers.pop(0) if self.answers else None
            if isinstance(answer, stripe.APIConnectionError):
                raise answer  # nothing was saved: it never got there
            self.reached_the_bank += 1
            if answer is None:
                self.taken.insert(
                    0,
                    {
                        "id": f"pi_{secrets.token_hex(8)}",
                        "status": "succeeded",
                        "customer": request["customer"],
                        "amount": request["amount"],
                        "created": int(billing_module.time.time()),
                        "metadata": request["metadata"],
                    },
                )
                answer = stripe.PaymentIntent.construct_from(self.taken[0], "sk_test_none")
            self.saved[key] = answer
        result = self.saved[key]
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def bank(monkeypatch):
    import stripe_connect

    # The sweep reads every armed wallet; only this test's may be due.
    _sql("UPDATE wallets SET auto_topup_enabled = false WHERE auto_topup_enabled")
    fake = _Stripe()
    monkeypatch.setattr(stripe_connect, "stripe", fake, raising=False)
    monkeypatch.setattr(stripe_connect, "STRIPE_ENABLED", True, raising=False)
    yield fake
    _sql("UPDATE wallets SET auto_topup_enabled = false WHERE auto_topup_enabled")


@pytest.fixture
def clock(monkeypatch):
    """The billing engine's clock, moved by hand."""
    import time as real

    now = {"t": real.time()}
    fake = types.SimpleNamespace(**{n: getattr(real, n) for n in dir(real) if n[0] != "_"})
    fake.time = lambda: now["t"]
    monkeypatch.setattr(billing_module, "time", fake)

    def forward(seconds: float) -> None:
        now["t"] += seconds

    return forward


@pytest.fixture
def engine():
    return BillingEngine()


@pytest.fixture
def customer(engine, bank):
    """A low wallet with top-up on, made after ``bank`` turned every other wallet's off."""
    customer_id = f"topup-test-{secrets.token_hex(6)}"
    engine.get_wallet(customer_id)
    engine.deposit(
        customer_id, START_CAD, description="seed", idempotency_key=f"seed-{customer_id}"
    )
    _sql("UPDATE wallets SET stripe_customer_id = 'cus_test' WHERE customer_id = %s", customer_id)
    _turn_on(engine, customer_id)
    return customer_id


def _turn_on(engine, customer_id: str, card: str = CARD) -> None:
    engine.configure_auto_topup(customer_id, True, TOPUP_CAD, THRESHOLD_CAD, card)


def _confirm(intent_id: str, event_id: str | None = None) -> None:
    from stripe_connect import StripeConnectManager

    StripeConnectManager()._handle_payment_succeeded(
        {"id": intent_id}, event_id or f"evt_{secrets.token_hex(8)}"
    )


def _failed_event(intent_id: str, error: dict | None) -> None:
    from stripe_connect import StripeConnectManager

    StripeConnectManager()._handle_payment_failed({"id": intent_id, "last_payment_error": error})


def test_each_retry_after_a_decline_reaches_the_bank_and_three_turn_it_off(
    engine, customer, bank, clock
):
    bank.answers = [_decline(), _decline(), _decline()]
    for tried in (1, 2, 3):
        assert engine.check_low_balance_and_topup()["errors"] == 1
        assert bank.reached_the_bank == tried, "a retry was answered from Stripe's saved result"
        assert _wallet(customer, "auto_topup_failures") == tried
        clock(301)
    assert _wallet(customer, "auto_topup_enabled") is False
    engine.check_low_balance_and_topup()
    assert bank.reached_the_bank == 3


def test_a_retry_that_the_bank_accepts_tops_up_the_wallet(engine, customer, bank, clock):
    bank.answers = [_decline()]
    engine.check_low_balance_and_topup()
    clock(301)
    assert engine.check_low_balance_and_topup()["topped_up"] == 1
    assert _wallet(customer, "auto_topup_failures") == 0


def test_turning_it_on_again_after_three_declines_charges_again(engine, customer, bank, clock):
    bank.answers = [_decline(), _decline(), _decline()]
    for _ in range(3):
        engine.check_low_balance_and_topup()
        clock(301)
    _turn_on(engine, customer, card="pm_a_replacement_card")
    assert engine.check_low_balance_and_topup()["topped_up"] == 1
    assert bank.requests[-1]["payment_method"] == "pm_a_replacement_card"


def test_a_wallet_left_on_with_three_failures_is_tried_again(engine, customer, bank, clock):
    """What turning it on again left behind before it reset the count."""
    _sql(
        "UPDATE wallets SET auto_topup_failures = 3, last_topup_attempt_at = 0"
        " WHERE customer_id = %s",
        customer,
    )
    assert engine.check_low_balance_and_topup()["topped_up"] == 1


def test_an_outage_is_not_the_cards_failure_and_the_retry_repeats_the_request(
    engine, customer, bank, clock
):
    """Whether a request that got no answer was charged is not known, so its key is kept."""
    bank.answers = [stripe.APIConnectionError("no answer") for _ in range(5)]
    for _ in range(5):
        result = engine.check_low_balance_and_topup()
        assert (result["errors"], result["topped_up"]) == (1, 0)
        clock(301)
    assert _wallet(customer, "auto_topup_failures") == 0
    assert _wallet(customer, "auto_topup_enabled") is True

    assert engine.check_low_balance_and_topup()["topped_up"] == 1
    assert len({request["idempotency_key"] for request in bank.requests}) == 1


def test_a_charge_whose_record_was_lost_is_found_again_and_not_repeated(
    engine, customer, bank, clock, monkeypatch
):
    """Stripe took the money and the row was not written: a crash, or a database error."""

    def lost(**_row):
        raise RuntimeError("the database went away")

    with monkeypatch.context() as broken:
        broken.setattr(engine, "_register_payment_intent", lost)
        assert engine.check_low_balance_and_topup()["errors"] == 1
    clock(1_000)  # past the fifteen minutes the old key lasted
    engine.check_low_balance_and_topup()
    assert bank.reached_the_bank == 1, "the card was charged a second time"
    [(intent_id,)] = _sql(
        "SELECT stripe_intent_id FROM payment_intents WHERE customer_id = %s", customer
    )
    _confirm(intent_id)
    assert engine.get_wallet(customer)["balance_cad"] == START_CAD + TOPUP_CAD


def _lose_the_record_of_a_charge(engine, monkeypatch) -> None:
    """Stripe takes the money, and nothing here says so."""

    def lost(**_row):
        raise RuntimeError("the database went away")

    with monkeypatch.context() as broken:
        broken.setattr(engine, "_register_payment_intent", lost)
        assert engine.check_low_balance_and_topup()["errors"] == 1


@pytest.mark.parametrize("changed", ["card", "amount", "nothing, a day later"])
def test_a_lost_charge_is_found_after_the_request_can_no_longer_be_repeated(
    engine, customer, bank, clock, monkeypatch, changed
):
    """Its confirmation is late too, so only Stripe can say that the money was taken."""
    _lose_the_record_of_a_charge(engine, monkeypatch)
    if changed == "card":
        _turn_on(engine, customer, card="pm_a_replacement_card")
    elif changed == "amount":
        engine.configure_auto_topup(customer, True, TOPUP_CAD * 2, THRESHOLD_CAD, CARD)
    else:
        clock(90_000)
        bank.forget_keys()
    for _ in range(4):
        clock(301)
        engine.check_low_balance_and_topup()
    assert bank.reached_the_bank == 1, "the customer was charged a second time"

    [(intent_id, cents, status)] = _sql(
        "SELECT stripe_intent_id, amount_cents, status FROM payment_intents"
        " WHERE customer_id = %s",
        customer,
    )
    assert (intent_id, cents, status) == (bank.taken[0]["id"], int(TOPUP_CAD * 100), "charged")
    _confirm(intent_id)
    assert engine.get_wallet(customer)["balance_cad"] == START_CAD + TOPUP_CAD


@pytest.mark.parametrize("keyed_by", ["payment", "event"])
def test_a_lost_charge_that_was_credited_does_not_hold_the_next_one_back(
    engine, customer, bank, clock, monkeypatch, keyed_by
):
    """Stripe's confirmation carries the customer, so it can credit a charge with no row here."""
    from stripe_connect import StripeConnectManager

    _lose_the_record_of_a_charge(engine, monkeypatch)
    if keyed_by == "payment":
        StripeConnectManager()._handle_payment_succeeded(dict(bank.taken[0]), "evt_credited")
    else:  # as deposits were keyed before 24 December 2026
        engine.deposit(
            customer,
            TOPUP_CAD,
            description=f"Stripe deposit {bank.taken[0]['id']}",
            idempotency_key=f"stripe:evt_{customer}",
        )
    assert engine.get_wallet(customer)["balance_cad"] == START_CAD + TOPUP_CAD
    _sql("UPDATE wallets SET paid_credit_micros = 1000000 WHERE customer_id = %s", customer)
    _turn_on(engine, customer, card="pm_a_replacement_card")
    for _ in range(2):
        clock(301)
        engine.check_low_balance_and_topup()
    assert bank.reached_the_bank == 2


def test_a_lost_charge_still_being_processed_holds_the_wallet_back(
    engine, customer, bank, clock, monkeypatch
):
    _lose_the_record_of_a_charge(engine, monkeypatch)
    bank.taken[0]["status"] = "processing"
    _turn_on(engine, customer, card="pm_a_replacement_card")
    for _ in range(2):
        clock(301)
        engine.check_low_balance_and_topup()
    assert bank.reached_the_bank == 1
    assert _sql("SELECT status FROM payment_intents WHERE customer_id = %s", customer) == [
        ("created",)
    ]


def test_only_this_wallets_own_automatic_payments_are_taken_for_a_lost_top_up(
    engine, customer, bank
):
    """Another payment, or one the bank refused, does not stop the card being charged."""
    ours = {"customer_id": customer, "xcelsior_auto_topup": "true"}
    for n, (status, metadata) in enumerate(
        [
            ("requires_payment_method", ours),
            ("canceled", ours),
            ("succeeded", {"customer_id": customer}),
            ("succeeded", {**ours, "customer_id": "another-customer"}),
        ]
    ):
        bank.taken.append(
            {
                "id": f"pi_not_a_lost_top_up_{n}_{customer}",
                "status": status,
                "customer": "cus_test",
                "amount": 2_500,
                "created": int(billing_module.time.time()),
                "metadata": metadata,
            }
        )
    assert engine.check_low_balance_and_topup()["topped_up"] == 1
    assert bank.reached_the_bank == 1


def test_no_card_is_charged_when_stripe_cannot_say_what_it_already_took(
    engine, customer, bank, clock
):
    def unreachable(**_question):
        raise stripe.APIConnectionError("no answer")

    listed, bank.PaymentIntent.list = bank.PaymentIntent.list, unreachable
    assert engine.check_low_balance_and_topup()["errors"] == 1
    assert bank.requests == [] and _wallet(customer, "auto_topup_failures") == 0
    bank.PaymentIntent.list = listed
    assert engine.check_low_balance_and_topup()["topped_up"] == 1


@pytest.mark.parametrize("listed", [True, False])
def test_two_sweeps_at_once_charge_the_card_once(engine, customer, bank, monkeypatch, listed):
    """The second starts after the first charged the card and before it wrote that down.

    It finds the payment at Stripe. If Stripe does not list it yet, the key they
    share stops the second charge.
    """
    if not listed:
        bank.PaymentIntent.list = no_payments
    record = BillingEngine._register_payment_intent
    second: list[dict] = []

    def with_another_sweep(self, **row):
        if not second:
            second.append({})
            second[0] = BillingEngine().check_low_balance_and_topup()
        return record(self, **row)

    monkeypatch.setattr(BillingEngine, "_register_payment_intent", with_another_sweep)
    first = engine.check_low_balance_and_topup()
    assert len(bank.requests) == (1 if listed else 2) and bank.reached_the_bank == 1
    assert (first["topped_up"], second[0]["topped_up"]) == (0, 1), "one charge was counted twice"


def test_a_card_is_not_charged_again_while_its_last_charge_is_not_credited(
    engine, customer, bank, clock
):
    """Stripe's confirmation can be hours late; each fifteen minutes used to charge again."""
    engine.check_low_balance_and_topup()
    for _ in range(4):
        clock(3_600)
        engine.check_low_balance_and_topup()
    assert bank.reached_the_bank == 1


def test_a_confirmation_that_beat_the_record_does_not_hold_the_wallet_back(
    engine, customer, bank, clock, monkeypatch
):
    """The credit is in the ledger already, so the row written after it is not on its way."""
    record = engine._register_payment_intent

    def confirmed_first(**row):
        from stripe_connect import StripeConnectManager

        StripeConnectManager()._handle_payment_succeeded(
            {
                "id": row["stripe_intent_id"],
                "amount": row["amount_cents"],
                "metadata": {"customer_id": customer, "product_type": "wallet_deposit"},
            },
            f"evt_{secrets.token_hex(8)}",
        )
        return record(**row)

    monkeypatch.setattr(engine, "_register_payment_intent", confirmed_first)
    engine.check_low_balance_and_topup()
    assert engine.get_wallet(customer)["balance_cad"] == START_CAD + TOPUP_CAD
    engine.charge(customer, 25.0, description="a fast burn")
    clock(301)
    engine.check_low_balance_and_topup()
    assert bank.reached_the_bank == 2


def test_a_card_replaced_after_an_attempt_with_no_answer_is_charged_a_sweep_later(
    engine, customer, bank, clock, monkeypatch
):
    """Stripe refuses a repeated key with another card, and that is not the card's decline."""

    def lost(*_wallet, **_attempt):
        raise RuntimeError("the database went away")

    with monkeypatch.context() as broken:
        broken.setattr(engine, "_record_topup_attempt", lost)
        bank.answers = [_decline()]  # saved under the key, and never recorded here
        assert engine.check_low_balance_and_topup()["errors"] == 1
    _turn_on(engine, customer, card="pm_a_replacement_card")
    clock(301)
    engine.check_low_balance_and_topup()
    assert _wallet(customer, "auto_topup_failures") == 0
    clock(301)
    assert engine.check_low_balance_and_topup()["topped_up"] == 1


def test_a_sweep_stops_when_stripe_cannot_be_reached(engine, customer, bank):
    """Each wallet waits out its own timeouts, and running instances are billed after the sweep."""
    others = [f"topup-test-{secrets.token_hex(6)}" for _ in range(4)]
    for other in others:
        engine.get_wallet(other)
        _sql("UPDATE wallets SET stripe_customer_id = 'cus_test' WHERE customer_id = %s", other)
        _turn_on(engine, other)
    bank.answers = [stripe.APIConnectionError("no answer") for _ in range(5)]
    assert engine.check_low_balance_and_topup()["errors"] == 2
    assert len(bank.requests) == 2


def test_a_wallet_that_runs_low_again_soon_after_a_top_up_is_charged_again(
    engine, customer, bank, clock
):
    engine.check_low_balance_and_topup()
    _confirm(
        _sql("SELECT stripe_intent_id FROM payment_intents WHERE customer_id = %s", customer)[0][0]
    )
    engine.charge(customer, 25.0, description="a fast burn")
    clock(301)
    assert engine.check_low_balance_and_topup()["topped_up"] == 1
    assert bank.reached_the_bank == 2


def test_a_wallet_changed_since_the_sweep_began_is_read_again_before_its_card_is_charged(
    engine, customer, bank, monkeypatch
):
    """A sweep over many wallets takes minutes; a customer can turn it off, or pay, meanwhile."""
    listed = engine._wallets_due_for_topup

    def then_turned_off(*, customer_id: str | None = None):
        due = listed(customer_id=customer_id)
        if customer_id is None:
            engine.configure_auto_topup(customer, False, TOPUP_CAD, THRESHOLD_CAD)
        return due

    monkeypatch.setattr(engine, "_wallets_due_for_topup", then_turned_off)
    engine.check_low_balance_and_topup()
    assert bank.requests == []


def test_one_payment_told_twice_under_two_event_ids_credits_once(engine, customer, bank):
    engine.check_low_balance_and_topup()
    [(intent_id,)] = _sql(
        "SELECT stripe_intent_id FROM payment_intents WHERE customer_id = %s", customer
    )
    _confirm(intent_id, "evt_first")
    _confirm(intent_id, "evt_second")
    assert engine.get_wallet(customer)["balance_cad"] == START_CAD + TOPUP_CAD


def test_a_payment_credited_under_its_event_id_is_not_credited_again(engine, customer, bank):
    """Deposits made before the key was the payment's keep their key."""
    intent_id = f"pi_{secrets.token_hex(8)}"
    event_id = f"evt_{secrets.token_hex(8)}"
    engine._register_payment_intent(
        intent_id=f"pi_topup_{secrets.token_hex(8)}",
        customer_id=customer,
        amount_cents=2_500,
        stripe_intent_id=intent_id,
        description="a top-up",
        created_at=0.0,
    )
    engine.deposit(
        customer,
        TOPUP_CAD,
        description=f"Stripe deposit {intent_id}",
        idempotency_key=f"stripe:{event_id}",
    )
    _confirm(intent_id, event_id)
    _confirm(intent_id)
    assert engine.get_wallet(customer)["balance_cad"] == START_CAD + TOPUP_CAD


def test_only_a_decline_the_bank_wants_verified_waits_for_the_cardholder(
    engine, customer, bank, clock
):
    refused, verify = f"pi_{secrets.token_hex(8)}", f"pi_{secrets.token_hex(8)}"
    bank.answers = [
        _decline("insufficient_funds", intent=refused),
        _decline("authentication_required", intent=verify),
    ]
    engine.check_low_balance_and_topup()
    clock(301)
    engine.check_low_balance_and_topup()

    def recorded():
        return dict(
            _sql(
                "SELECT stripe_intent_id, status FROM payment_intents WHERE customer_id = %s",
                customer,
            )
        )

    assert recorded() == {verify: "requires_action"}
    # Stripe reports the same decline as an event; the customer can still finish it.
    _failed_event(verify, {"code": "card_declined", "decline_code": "authentication_required"})
    assert recorded() == {verify: "requires_action"}
    # Verified, then declined for another reason.
    _failed_event(verify, {"code": "card_declined", "decline_code": "insufficient_funds"})
    assert recorded() == {verify: "failed"}


def test_a_late_failure_event_does_not_undo_a_payment_that_succeeded(engine, customer, bank):
    """Stripe does not promise the order of events."""
    engine.check_low_balance_and_topup()
    [(intent_id,)] = _sql(
        "SELECT stripe_intent_id FROM payment_intents WHERE customer_id = %s", customer
    )
    _confirm(intent_id)
    _failed_event(intent_id, None)
    assert _sql("SELECT status FROM payment_intents WHERE stripe_intent_id = %s", intent_id) == [
        ("succeeded",)
    ]


def test_a_top_up_stays_in_flight_until_its_credit_is_in_the_wallet(
    engine, customer, bank, monkeypatch
):
    """Marked succeeded first, a credit that then failed left the wallet low and free to charge."""
    engine.check_low_balance_and_topup()
    [(intent_id,)] = _sql(
        "SELECT stripe_intent_id FROM payment_intents WHERE customer_id = %s", customer
    )

    def no_deposit(*_args, **_kwargs):
        raise RuntimeError("the deposit failed")

    with monkeypatch.context() as broken:
        broken.setattr(BillingEngine, "deposit", no_deposit)
        with pytest.raises(RuntimeError):
            _confirm(intent_id)
    engine.check_low_balance_and_topup()
    assert bank.reached_the_bank == 1, "charged again while the first charge's credit was pending"
    assert cad_to_micros(START_CAD) == _wallet(customer, "balance_micros")
