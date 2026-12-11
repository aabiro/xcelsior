"""A serverless slice bills the tokens it carries, up to the endpoint's spend limit.

Admission counts unbilled tokens as already spent, so new work stops at the
limit. The billing slice is what charges those tokens. It used to subtract
them from its own room as well, so near the limit it charged less than it
carried, and at the limit it charged nothing: tokens already served were
never billed.
"""

from __future__ import annotations

from serverless import metering
from serverless.billing_authority import (
    remaining_endpoint_budget_micros,
    slice_debit_room_micros,
)


class _Row:
    def __init__(self, row):
        self._row = row

    def fetchone(self):
        return self._row


class _Conn:
    def execute(self, sql, params=None):
        if "max(period_end)" in sql:
            return _Row({"paid_end": None})
        return _Row(None)


class _Engine:
    def __init__(self):
        self.charged_cad = None

    def charge(self, owner_id, amount_cad, **_kw):
        self.charged_cad = amount_cad
        return {"charged": True, "tx_id": "TX-test", "balance_cad": 10.0}


class _Repo:
    def __init__(self):
        self.consumed = False

    def consume_endpoint_token_cost(self, endpoint_id, conn=None):
        self.consumed = True
        return 0.3

    def increment_endpoint_totals(self, *_a, **_kw):
        return None


ENDPOINT = {
    "endpoint_id": "ep-slice",
    "owner_id": "cust-slice",
    "name": "slice",
    "spend_limit_micros": 1_000_000,
    "total_cost_micros": 700_000,
    "unbilled_token_cost_micros": 300_000,
}


def test_admission_counts_the_tokens_and_the_slice_may_still_bill_them():
    assert remaining_endpoint_budget_micros(ENDPOINT) == 0
    assert slice_debit_room_micros(ENDPOINT) == 300_000
    assert slice_debit_room_micros({"spend_limit_micros": None}) is None


def test_a_blended_slice_at_the_limit_charges_the_tokens_it_carries(monkeypatch):
    monkeypatch.setenv("XCELSIOR_SERVERLESS_BLENDED_BILLING", "1")
    engine, repo = _Engine(), _Repo()
    quote = {
        "execution_start": 1_000.0,
        "execution_end_cap": 10_000.0,
        "rate_per_gpu_micros": 360_000,
        "gpu_count": 1,
    }
    result = metering._charge_serverless_execution(
        engine,
        repo,
        {"worker_id": "w-slice", "host_id": "h-slice"},
        ENDPOINT,
        period_end=1_010.0,
        final=True,
        token_cost_cad=0.3,
        _conn=_Conn(),
        _quote=quote,
    )
    assert result["charged"] is True
    assert engine.charged_cad == 0.3
    assert repo.consumed is True
