"""Stripe catalog helpers — the platform Products that invoice lines name.

Stripe holds the wallet credits Product, the platform service Products
(serverless, storage) and the usage meters, for reconciliation and future
Stripe Invoice sync. It holds no compute rate and no GPU Product: every rate is
the daily price book's (decision D3 of the definitive billing rules), and a GPU
line is described by the invoice itself. Customers never pick from a product
list. Usage is wallet-debited continuously; itemized lines appear on generated
invoices (on request or monthly). Top-up is the only customer-facing checkout
(Payment Element / wallet deposit).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any
from money import CURRENCY_LOWER

log = logging.getLogger("xcelsior.stripe_catalog")

_ROOT = Path(__file__).resolve().parent
_MANIFEST_PATH = _ROOT / "stripe_catalog.json"

#: Names a catalog file to read instead of billing/stripe_catalog.json, the
#: gitignored export of live Stripe configuration. Hosted CI has no export, so
#: it sets this to tests/fixtures/stripe_catalog.synthetic.json (written by
#: api/scripts/make_synthetic_stripe_catalog.py).
CATALOG_PATH_ENV = "XCELSIOR_STRIPE_CATALOG"

_PLATFORM_SKUS = {
    "serverless": "xcelsior-serverless-inference",
    "storage": "xcelsior-persistent-storage",
}


def catalog_path() -> Path:
    """The catalog file to read: ``$XCELSIOR_STRIPE_CATALOG``, else the export.

    A relative override is taken from the repository root, as CI writes it.
    """
    override = os.environ.get(CATALOG_PATH_ENV, "").strip()
    if not override:
        return _MANIFEST_PATH
    path = Path(override)
    return path if path.is_absolute() else _ROOT.parent / path


def load_manifest() -> dict[str, Any]:
    path = catalog_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        log.warning("Could not load stripe catalog manifest: %s", exc)
        return {}


def resolve_platform_product_id(line_type: str, manifest: dict | None = None) -> str | None:
    data = manifest if manifest is not None else load_manifest()
    sku = _PLATFORM_SKUS.get(line_type)
    if not sku:
        return None
    for svc in data.get("platform_services", []):
        if svc.get("sku") == sku:
            return svc.get("product_id")
    wp = data.get("wallet_product", {})
    if line_type == "wallet_deposit" and wp.get("sku") == "xcelsior-compute-credits":
        return wp.get("product_id")
    return None


def enrich_invoice_lines_with_catalog(
    line_items: list[dict[str, Any]],
    *,
    manifest: dict | None = None,
) -> None:
    """Attach its platform Product's stripe_product_id to each storage and serverless line.

    A GPU compute line has no Stripe Product and is left as it is.
    """
    data = manifest if manifest is not None else load_manifest()
    for li in line_items:
        pid = resolve_platform_product_id(li.get("line_type") or "compute", data)
        if pid:
            li["stripe_product_id"] = pid


def build_invoice_line_items(
    invoice_lines: list[dict[str, Any]],
    *,
    manifest: dict | None = None,
) -> list[dict[str, Any]]:
    """Map invoice line items to Stripe Invoice/Checkout price_data (for sync jobs)."""
    out: list[dict[str, Any]] = []
    data = manifest if manifest is not None else load_manifest()
    for li in invoice_lines:
        subtotal = float(li.get("subtotal_cad") or 0)
        if subtotal <= 0:
            continue
        line_type = li.get("line_type") or "compute"
        product_id = li.get("stripe_product_id")
        if not product_id:
            product_id = resolve_platform_product_id(line_type, data)
        if product_id:
            out.append(
                {
                    "price_data": {
                        "currency": CURRENCY_LOWER,
                        "unit_amount": max(1, int(round(subtotal * 100))),
                        "product": product_id,
                    },
                    "quantity": 1,
                }
            )
        else:
            out.append(
                {
                    "price_data": {
                        "currency": CURRENCY_LOWER,
                        "unit_amount": max(1, int(round(subtotal * 100))),
                        "product_data": {
                            "name": li.get("description") or "Xcelsior usage",
                            "metadata": {
                                "line_type": line_type,
                                "gpu_model": li.get("gpu_model") or "",
                            },
                        },
                    },
                    "quantity": 1,
                }
            )
    return out


# Back-compat alias for any callers still using the old name.
build_usage_line_items = build_invoice_line_items
