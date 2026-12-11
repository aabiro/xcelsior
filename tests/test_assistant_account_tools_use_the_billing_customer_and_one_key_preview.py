"""Account tools answer from the wallet the dashboard uses, and name a key once.

The balance used to read a cents field the wallet does not have, so it was
always zero. Transaction, invoice, crypto and billing-cycle lookups filtered
on the user id, so a team workspace's rows came back empty. The assistant
masked a key with a different width than revocation compared, so a shown
preview never matched.
"""

from contextlib import contextmanager

import ai_assistant
from db import api_key_preview


def _capture_query(monkeypatch):
    captured: dict = {}

    class _Conn:
        def execute(self, _sql, params):
            captured["params"] = params

            class _Result:
                def fetchall(self):
                    return []

            return _Result()

    @contextmanager
    def _fake_db():
        yield _Conn()

    monkeypatch.setattr(ai_assistant, "_ai_db", _fake_db)
    monkeypatch.setattr(
        "routes._deps._effective_billing_customer_id",
        lambda _user: "cust-team",
    )
    return captured


def test_the_billing_summary_formats_the_micros_balance(monkeypatch):
    class _Engine:
        def get_wallet(self, _customer_id):
            return {"balance_micros": 12_500_000}

    monkeypatch.setattr("billing.get_billing_engine", lambda: _Engine())

    @contextmanager
    def _empty_db():
        class _Conn:
            def execute(self, *_args):
                class _Result:
                    def fetchall(self):
                        return []

                return _Result()

        yield _Conn()

    monkeypatch.setattr(ai_assistant, "_ai_db", _empty_db)
    monkeypatch.setattr(
        "routes._deps._effective_billing_customer_id",
        lambda _user: "cust-1",
    )
    result = ai_assistant._tool_get_billing_summary(
        {}, {"user_id": "user-1", "email": "a@example.com"}
    )
    assert result["balance_cad"] == 12.5


def test_wallet_transactions_are_read_for_the_billing_customer(monkeypatch):
    captured = _capture_query(monkeypatch)
    ai_assistant._tool_get_wallet_transactions({}, {"user_id": "user-1", "email": "a@example.com"})
    assert captured["params"][0] == "cust-team"


def test_invoices_are_read_for_the_billing_customer(monkeypatch):
    captured = _capture_query(monkeypatch)
    ai_assistant._tool_get_invoices({}, {"user_id": "user-1", "email": "a@example.com"})
    assert captured["params"][0] == "cust-team"


def test_crypto_deposits_are_read_for_the_billing_customer(monkeypatch):
    captured = _capture_query(monkeypatch)
    ai_assistant._tool_get_crypto_deposits({}, {"user_id": "user-1", "email": "a@example.com"})
    assert captured["params"][0] == "cust-team"


def test_billing_cycles_are_read_for_the_billing_customer(monkeypatch):
    captured = _capture_query(monkeypatch)
    ai_assistant._tool_get_billing_cycles({}, {"user_id": "user-1", "email": "a@example.com"})
    assert captured["params"][0] == "cust-team"


def test_the_preview_the_assistant_shows_is_the_one_revocation_matches(monkeypatch):
    key = "xcel_" + ("a" * 40)
    shown = {}

    class _Store:
        @staticmethod
        def list_api_keys(_email):
            return [{"key": key, "name": "laptop", "scope": "full-access"}]

    monkeypatch.setattr("db.UserStore", _Store)
    result = ai_assistant._tool_list_api_keys({}, {"email": "a@example.com"})
    shown["preview"] = result["api_keys"][0]["preview"]
    assert shown["preview"] == api_key_preview(key)
    assert shown["preview"] == key[:12] + "..." + key[-4:]
