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
