"""A customer PayPal route does not run a provider settlement."""

import pytest
from fastapi import HTTPException

import routes.billing as billing


def _allow(monkeypatch):
    monkeypatch.setattr(billing, "_require_customer_access", lambda *_a, **_k: {})
    monkeypatch.setattr(billing, "_require_scope", lambda *_a, **_k: None)
    monkeypatch.setattr(billing, "_check_billing_payment_rate_limit", lambda *_a, **_k: None)


def test_creating_a_marketplace_order_from_a_customer_wallet_is_refused(monkeypatch):
    _allow(monkeypatch)
    called = []
    monkeypatch.setattr(
        billing,
        "get_paypal_manager",
        lambda: called.append("manager") or None,
        raising=False,
    )
    req = billing.PayPalMarketplaceCreateRequest(
        customer_id="cust-1", provider_id="prov-1", job_id="job-1"
    )
    with pytest.raises(HTTPException) as exc:
        billing.api_paypal_marketplace_create_order(req, object())
    assert exc.value.status_code == 403
    assert called == []


def test_capturing_a_marketplace_order_from_a_customer_wallet_is_refused(monkeypatch):
    _allow(monkeypatch)
    req = billing.PayPalMarketplaceCaptureRequest(
        customer_id="cust-1", provider_id="prov-1", order_id="ORDER1"
    )
    with pytest.raises(HTTPException) as exc:
        billing.api_paypal_marketplace_capture_order(req, object())
    assert exc.value.status_code == 403
