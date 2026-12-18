"""Invoice lines name their platform Product; a GPU compute line names none.

Stripe holds no compute rate and no GPU Product (decision D3 of the definitive
billing rules), so a compute line is described inline on the invoice.
"""

from __future__ import annotations

import json

import pytest

from stripe_catalog import (
    build_invoice_line_items,
    catalog_path,
    enrich_invoice_lines_with_catalog,
    resolve_platform_product_id,
)


@pytest.fixture
def manifest() -> dict:
    path = catalog_path()
    if not path.exists():
        pytest.skip("stripe_catalog.json manifest not present")
    return json.loads(path.read_text())


def test_resolve_platform_product_ids(manifest: dict):
    assert resolve_platform_product_id("serverless", manifest)
    assert resolve_platform_product_id("storage", manifest)


def test_enrich_invoice_lines_gpu_serverless_storage(manifest: dict):
    lines = [
        {
            "line_type": "compute",
            "gpu_model": "RTX 4090",
            "trust_tier": "standard",
            "subtotal_cad": 12.5,
        },
        {
            "line_type": "serverless",
            "gpu_model": "RTX 4090",
            "subtotal_cad": 3.25,
        },
        {
            "line_type": "storage",
            "gpu_model": "storage",
            "subtotal_cad": 1.50,
        },
    ]
    enrich_invoice_lines_with_catalog(lines, manifest=manifest)
    assert "stripe_product_id" not in lines[0]
    assert lines[1]["stripe_product_id"] == resolve_platform_product_id("serverless", manifest)
    assert lines[2]["stripe_product_id"] == resolve_platform_product_id("storage", manifest)


def test_build_invoice_line_items_maps_all_types(manifest: dict):
    lines = [
        {
            "description": "RTX 4090 — On-Demand",
            "line_type": "compute",
            "gpu_model": "RTX 4090",
            "subtotal_cad": 10.0,
        },
        {
            "description": "Serverless — RTX 4090",
            "line_type": "serverless",
            "gpu_model": "RTX 4090",
            "subtotal_cad": 2.0,
        },
        {
            "description": "Storage — vol-1 (100 GB)",
            "line_type": "storage",
            "subtotal_cad": 0.75,
        },
    ]
    enrich_invoice_lines_with_catalog(lines, manifest=manifest)
    items = build_invoice_line_items(lines, manifest=manifest)
    assert len(items) == 3
    for item in items:
        assert item["quantity"] == 1
        pd = item["price_data"]
        assert pd["currency"] == "cad"
        assert pd["unit_amount"] >= 1
    compute, serverless, storage = (item["price_data"] for item in items)
    assert "product" not in compute
    assert compute["product_data"]["name"] == "RTX 4090 — On-Demand"
    assert serverless["product"] == resolve_platform_product_id("serverless", manifest)
    assert storage["product"] == resolve_platform_product_id("storage", manifest)
