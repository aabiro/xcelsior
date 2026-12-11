"""CHECKOUT.ORDER.APPROVED captures an order only after it is one of ours.

The PayPal app is shared. An order whose custom id is not an Xcelsior
customer is left alone, and one that is ours is captured with that id checked
against the order PayPal returns.
"""

import routes.billing as billing


def test_an_order_for_another_product_is_not_captured(monkeypatch):
    monkeypatch.setattr(billing, "_paypal_is_our_customer", lambda _cid: False)
    captured = []
    monkeypatch.setattr(billing, "_paypal_capture_order", lambda *_a, **_k: captured.append(1))
    billing._paypal_handle_order_approved(
        {
            "id": "ORDER-OTHER",
            "status": "APPROVED",
            "purchase_units": [{"custom_id": "user|10|payg"}],
        }
    )
    assert captured == []


def test_an_xcelsior_order_is_captured_with_its_customer_id_checked(monkeypatch):
    seen = {}

    monkeypatch.setattr(billing, "_paypal_is_our_customer", lambda cid: cid == "cust-1")

    def _capture(order_id, token=None, expected_custom_id=None):
        seen["order_id"] = order_id
        seen["expected_custom_id"] = expected_custom_id
        return {
            "purchase_units": [
                {
                    "payments": {
                        "captures": [
                            {
                                "id": "CAP1",
                                "status": "COMPLETED",
                                "amount": {"currency_code": "CAD", "value": "1.00"},
                            }
                        ]
                    }
                }
            ]
        }

    monkeypatch.setattr(billing, "_paypal_capture_order", _capture)
    monkeypatch.setattr(billing, "_paypal_settled_cad", lambda _capture: 1.0)
    monkeypatch.setattr(billing, "_paypal_credit_capture", lambda *_a, **_k: {"balance_cad": 1.0})
    billing._paypal_handle_order_approved(
        {
            "id": "ORDER-OURS",
            "status": "APPROVED",
            "purchase_units": [{"custom_id": "cust-1"}],
        }
    )
    assert seen == {"order_id": "ORDER-OURS", "expected_custom_id": "cust-1"}
