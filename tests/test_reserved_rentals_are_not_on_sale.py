"""Reserved rentals are not on sale: the API refuses to sell one and records nothing.

A Reserved term needs upfront payment, a machine held for the whole term and a
host paid by the day from that payment. None of that exists yet, so the
endpoints say so in a plain sentence instead of taking an order nobody can
fill.
"""

from fastapi.testclient import TestClient

from api import app
from routes.billing import RESERVED_NOT_ON_SALE


def test_buying_a_reserved_term_is_refused_with_a_plain_sentence():
    response = TestClient(app).post(
        "/api/pricing/reserve", json={"commitment_type": "1_month", "gpu_model": "RTX 4090"}
    )
    assert response.status_code == 409, response.text
    assert RESERVED_NOT_ON_SALE in response.text
    assert RESERVED_NOT_ON_SALE == (
        "Reserved rentals are not on sale yet. "
        "Rent on demand instead: you pay the GPU's published rate, by the second."
    )


def test_the_reserved_plans_list_offers_nothing_to_buy():
    response = TestClient(app).get("/api/pricing/reserved-plans")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "ok": True,
        "on_sale": False,
        "terms": [],
        "message": RESERVED_NOT_ON_SALE,
    }


def test_no_route_lists_or_sells_the_old_reserved_terms():
    paths = {getattr(route, "path", "") for route in app.routes}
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
