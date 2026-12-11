"""An endpoint spend limit counts settled cost, unbilled tokens, and a reservation."""

from serverless.billing_authority import remaining_endpoint_budget_micros


def test_in_flight_and_reserved_cost_reduce_what_is_left():
    endpoint = {
        "spend_limit_micros": 1_000_000,
        "total_cost_micros": 400_000,
        "unbilled_token_cost_micros": 500_000,
        "reserved_cost_micros": 200_000,
    }
    assert remaining_endpoint_budget_micros(endpoint) == 0


def test_settled_cost_alone_would_have_left_the_budget_open():
    endpoint = {
        "spend_limit_micros": 1_000_000,
        "total_cost_micros": 400_000,
        "unbilled_token_cost_micros": 0,
        "reserved_cost_micros": 0,
    }
    assert remaining_endpoint_budget_micros(endpoint) == 600_000
