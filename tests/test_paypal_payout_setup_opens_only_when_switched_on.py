"""PayPal payout setup is offered only once the owner switches it on.

Setup creates a seller referral at PayPal, which PayPal refuses until it has
approved the platform app as a partner. On 2026-12-10 the live app had no
partner-referrals scope, so every Connect PayPal click would have ended in
PayPal's refusal on the earnings page. The switch keeps the button away until
that approval, and the route refuses in plain words before calling PayPal.
"""

from __future__ import annotations

import pytest

import paypal_connect as pc

FLAG = "XCELSIOR_PAYPAL_PAYOUTS_ENABLED"


@pytest.mark.parametrize("value", ["", "0", "false", "off"])
def test_setup_stays_closed_unless_switched_on(monkeypatch, value):
    monkeypatch.setattr(pc, "PAYPAL_ENABLED", True)
    monkeypatch.setenv(FLAG, value)
    assert pc.payouts_open() is False


def test_the_switch_opens_setup_only_with_paypal_configured(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setattr(pc, "PAYPAL_ENABLED", False)
    assert pc.payouts_open() is False
    monkeypatch.setattr(pc, "PAYPAL_ENABLED", True)
    assert pc.payouts_open() is True


def test_the_status_page_reads_the_same_switch(monkeypatch):
    import labs

    monkeypatch.setattr(pc, "PAYPAL_ENABLED", True)
    monkeypatch.delenv(FLAG, raising=False)
    states = {f["key"]: f["state"] for f in labs.preview_features()}
    assert states["paypal_payouts"] == "off"
    monkeypatch.setenv(FLAG, "1")
    states = {f["key"]: f["state"] for f in labs.preview_features()}
    assert states["paypal_payouts"] == "live"


def test_the_switch_reaches_the_api_container():
    from pathlib import Path

    compose = (Path(__file__).resolve().parents[1] / "docker-compose.yml").read_text()
    assert f"{FLAG}: ${{{FLAG}:-}}" in compose
