"""Reserved rentals are not on sale: no route lists a Reserved term or takes an order for one.

A Reserved term needs upfront payment, a machine held for the whole term and a
host paid by the day from that payment. None of that exists yet, so the API
offers on-demand rentals only and has no Reserved route at all.
"""

from api import app


def test_no_route_lists_or_sells_a_reserved_term():
    paths = {getattr(route, "path", "") for route in app.routes}
    assert "/api/pricing/reserve" not in paths
    assert "/api/pricing/reserved-plans" not in paths
    assert "/api/pricing/reservations" not in paths
    assert "/api/v2/marketplace/reservations" not in paths
    assert "/api/v2/marketplace/reservations/{reservation_id}" not in paths


def test_the_pricing_reference_quotes_no_reserved_or_tier_rate():
    from pricing_reference import build_reference_list

    rows = build_reference_list()
    assert rows, "the synthetic catalog prices every GPU"
    for row in rows:
        assert row["on_demand_cad"] > 0
        assert not [key for key in row if key.startswith(("reserved", "premium", "dedicated"))]
