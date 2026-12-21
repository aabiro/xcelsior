"""Auto top-up amounts stay inside the limits already used for a manual top-up.

The minimum is the pricing config in force's (``routes.billing.min_topup_micros``).
"""

import pytest
from pydantic import ValidationError

from routes.billing import AutoTopupConfig, _MAX_TOPUP_CAD, min_topup_micros


def _minimum_cad() -> float:
    return min_topup_micros() / 1_000_000


def test_an_amount_below_the_minimum_or_below_zero_is_refused():
    with pytest.raises(ValidationError):
        AutoTopupConfig(amount_cad=_minimum_cad() - 0.01)
    with pytest.raises(ValidationError):
        AutoTopupConfig(amount_cad=-1)
    with pytest.raises(ValidationError):
        AutoTopupConfig(threshold_cad=-0.01)
    with pytest.raises(ValidationError):
        AutoTopupConfig(amount_cad=_MAX_TOPUP_CAD + 1)


def test_the_minimum_amount_and_a_zero_threshold_are_accepted():
    cfg = AutoTopupConfig(amount_cad=_minimum_cad(), threshold_cad=0)
    assert cfg.amount_cad == _minimum_cad()
    assert cfg.threshold_cad == 0


#: A minimum top-up above the model's default amount ($25), as a config may set (up to $10,000).
_ABOVE_THE_DEFAULT = 30_000_000


def test_a_plan_left_at_the_default_amount_meets_the_minimum_in_force():
    """The default amount is held to the minimum like any other; turning a plan off never is."""
    from tests._db_helpers import config_in_force

    assert AutoTopupConfig.model_fields["amount_cad"].default * 1_000_000 < _ABOVE_THE_DEFAULT
    with config_in_force({"min_credit_purchase_micros": _ABOVE_THE_DEFAULT}, reason="above $25"):
        with pytest.raises(ValidationError, match=r"The minimum top-up is \$30\.00"):
            AutoTopupConfig.model_validate({"enabled": True})
        assert AutoTopupConfig(amount_cad=30).amount_cad == 30
        # Nothing is charged while a plan is off, so it can always be turned off.
        assert AutoTopupConfig.model_validate({"enabled": False}).enabled is False
        assert AutoTopupConfig(enabled=False, amount_cad=1).amount_cad == 1
        with pytest.raises(ValidationError):
            AutoTopupConfig(enabled=False, amount_cad=0)


def test_the_route_turns_no_plan_on_below_the_minimum_and_always_lets_one_off():
    """Through the route: a plan at the default amount under a higher minimum is refused, and applies nothing."""
    import uuid

    from fastapi.testclient import TestClient

    from api import app
    from db import _get_pg_pool
    from tests._db_helpers import config_in_force

    client = TestClient(app)
    email = f"auto-topup-default-{uuid.uuid4().hex[:8]}@example.com"
    r = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Auto Topup Default"},
    )
    token = r.json().get("access_token")
    assert token, r.text[:200]
    headers = {"Authorization": f"Bearer {token}"}
    with _get_pg_pool().connection() as conn:
        customer_id, user_id = conn.execute(
            "SELECT customer_id, user_id FROM users WHERE email = %s", (email,)
        ).fetchone()
    owner = (customer_id or "").strip() or user_id

    def enabled() -> bool:
        with _get_pg_pool().connection() as conn:
            row = conn.execute(
                "SELECT auto_topup_enabled FROM wallets WHERE customer_id = %s", (owner,)
            ).fetchone()
        return bool(row and row[0])

    with config_in_force({"min_credit_purchase_micros": _ABOVE_THE_DEFAULT}, reason="above $25"):
        r = client.post("/api/v2/billing/auto-topup", json={"enabled": True}, headers=headers)
        assert r.status_code == 422, r.text[:300]
        assert "The minimum top-up is $30.00" in r.text, r.text[:300]
        assert not enabled(), "nothing was applied"
        r = client.post("/api/v2/billing/auto-topup", json={"enabled": False}, headers=headers)
        assert r.status_code == 200, r.text[:300]
        assert not enabled()
