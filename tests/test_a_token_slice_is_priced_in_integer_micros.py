"""A token slice is an integer number of micro-CAD, for one token and for a million."""

from serverless.metering import token_cost_metadata, tokens_to_micros


def test_one_token_and_one_million_tokens_at_half_a_dollar_per_million():
    # $0.50 per million tokens is 500_000 micros per million.
    # One token is half a micro, which rounds half up to 1.
    assert tokens_to_micros(1, 0.50) == 1
    assert tokens_to_micros(1_000_000, 0.50) == 500_000
    one = token_cost_metadata(1, 0)
    million = token_cost_metadata(1_000_000, 0)
    assert one["total_token_cost_micros"] == 1
    assert million["total_token_cost_micros"] == 500_000


def test_one_output_token_and_one_million_at_a_dollar_fifty():
    assert tokens_to_micros(1, 1.50) == 2
    assert tokens_to_micros(1_000_000, 1.50) == 1_500_000
    one = token_cost_metadata(0, 1)
    million = token_cost_metadata(0, 1_000_000)
    assert one["total_token_cost_micros"] == 2
    assert million["total_token_cost_micros"] == 1_500_000
