#!/usr/bin/env python3
"""Write the synthetic Stripe compute catalog that hosted CI tests against.

``billing/stripe_catalog.json`` is an export of live Stripe configuration. Git
does not track it (it was scrubbed from history on 2026-11-11), so a checkout,
and hosted CI with it, has none. The test suite and the from-empty bootstrap
need one: they import its Prices into ``gpu_pricing`` and read expected rates
from it. This script writes a stand-in with the same shape and nothing taken
from Stripe, to ``tests/fixtures/stripe_catalog.synthetic.json``.

It never reads the live export and never contacts Stripe:

* GPU models and their smallest VRAM come from ``hosts/gpu_catalog.json``, the
  public hardware list. ``EXTRA_VARIANTS`` adds the larger, SXM and
  high-frequency variants that variant choice is tested against.
* Standard on-demand amounts are a formula of VRAM (``standard_on_demand_cents``),
  not Stripe's prices. The other modes and tiers follow the tracked ratios:
  reserved discounts from ``reserved_pricing``, tier factors from
  ``service_tier_pricing.APPROVED_PRICE_FACTORS``. The spot ratio is invented.
* The meters, wallet, platform and reserved Products are what
  ``seed_stripe_products.py`` plans in a dry run; the per-variant entries are
  built by ``sync_stripe_service_tiers.publish_catalog``, as the real export's are.
* Every id reads ``price_synthetic_…``, ``prod_synthetic_…`` or
  ``mtr_synthetic_…``, every Price is test mode (``livemode: false``), and the
  catalog says ``"stripe_mode": "synthetic"``.

Hosted CI sets ``XCELSIOR_STRIPE_CATALOG`` to the output (see
``stripe_catalog.catalog_path``); local runs keep reading the real export.
``REQUIRED_KEY_PATHS`` lists every key the code reads from a catalog, and
``tests/test_the_synthetic_stripe_catalog_carries_every_key_the_code_reads.py``
fails when the synthetic catalog, the real export or the readers drift apart.

Usage:
  python api/scripts/make_synthetic_stripe_catalog.py          # write the fixture
  python api/scripts/make_synthetic_stripe_catalog.py --check  # fail if it is stale
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import sys
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any
from money import CURRENCY_LOWER

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent.parent if _HERE.parent.name == "api" else _HERE.parent
for _pkg in ("api", "workers", "core", "billing", "hosts", ""):
    _p = str(ROOT / _pkg) if _pkg else str(ROOT)
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUTPUT = ROOT / "tests/fixtures/stripe_catalog.synthetic.json"
HARDWARE = ROOT / "hosts/gpu_catalog.json"

STRIPE_MODE = "synthetic"
ID_PREFIXES = ("price_synthetic_", "prod_synthetic_", "mtr_synthetic_")
# Fixed, so the output is the same on every run: no clock, no randomness.
GENERATED_AT = "2000-01-01T00:00:00Z"
CREATED = 946684800  # 2000-01-01, as a Stripe `created` timestamp

#: Form factor of a model's smallest variant when it is not PCIe.
FORM_FACTORS = {"B200": "OAM", "H200": "SXM", "MI250X": "OAM", "MI300X": "OAM"}

#: Variants beyond each model's smallest: a second VRAM size, a second form
#: factor, a high-frequency CPU pairing. Quotes pick among them.
EXTRA_VARIANTS = (
    ("A100", 40, "SXM", False),
    ("A100", 80, "PCIe", False),
    ("A100", 80, "SXM", False),
    ("H100", 80, "SXM", False),
    ("RTX 3080", 12, "PCIe", False),
    ("RTX 4060 Ti", 16, "PCIe", False),
    ("RTX 4090", 24, "PCIe", True),
    ("V100", 32, "PCIe", False),
)

#: Invented: spot at 40% of on-demand.
SPOT_FACTOR = Decimal("0.4")
#: CAD 0.01 per GPU-hour, the queue-bid unit.
QUEUE_BID_CENTS = Decimal(1)

#: Every key the code reads from a Stripe catalog, as dotted paths; ``[]``
#: steps into each element of a list. The synthetic catalog must carry each one
#: on every element, and so must the real export (or the list is wrong).
#: Readers: ``sync_stripe_service_tiers`` (import_catalog, publish_catalog,
#: price_plan), ``export_gpu_hardware_catalog``, ``seed_stripe_products``,
#: ``stripe_catalog``, ``stripe_connect`` (wallet Product on deposits), the
#: session fixture in ``tests/conftest.py`` and the tests that read expected
#: rates from the catalog.
REQUIRED_KEY_PATHS = (
    "stripe_mode",
    "gpu_meter.event_name",
    "gpu_meter.id",
    "wallet_product.sku",
    "wallet_product.product_id",
    "platform_services[].sku",
    "platform_services[].product_id",
    "gpu_variants[].sku",
    "gpu_variants[].product_id",
    "gpu_variants[].gpu_model",
    "gpu_variants[].vram_gb",
    "gpu_variants[].form_factor",
    "gpu_variants[].high_frequency",
    "gpu_variants[].prices[].tier",
    "gpu_variants[].prices[].mode",
    "gpu_variants[].prices[].lookup_key",
    "gpu_variants[].queue_bid_unit_prices",
    "service_tier_catalog.catalog_version",
    "service_tier_catalog.prices[].tier",
    "service_tier_catalog.prices[].mode",
    "service_tier_catalog.prices[].variant.gpu_model",
    "service_tier_catalog.prices[].variant.vram_gb",
    "service_tier_catalog.prices[].variant.form_factor",
    "service_tier_catalog.prices[].variant.high_frequency",
    "service_tier_catalog.prices[].price.id",
    "service_tier_catalog.prices[].price.product",
    "service_tier_catalog.prices[].price.lookup_key",
    "service_tier_catalog.prices[].price.nickname",
    "service_tier_catalog.prices[].price.livemode",
    "service_tier_catalog.prices[].price.currency",
    "service_tier_catalog.prices[].price.billing_scheme",
    "service_tier_catalog.prices[].price.unit_amount_decimal",
    "service_tier_catalog.prices[].price.unit_amount",
)


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"{name}_for_synthetic", _HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _digest(*parts: object) -> str:
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


def synthetic_id(kind: str, *parts: object) -> str:
    """``price_synthetic_<hash>`` and the like: stable, and plainly not Stripe's."""
    return f"{kind}_synthetic_{_digest(*parts)[:16]}"


def variants() -> list[dict[str, Any]]:
    hardware: dict[str, int] = json.loads(HARDWARE.read_text())
    specs = [
        (model, vram, FORM_FACTORS.get(model, "PCIe"), False) for model, vram in hardware.items()
    ]
    for extra in EXTRA_VARIANTS:
        model, vram = extra[0], extra[1]
        if model not in hardware or vram < hardware[model]:
            raise ValueError(f"extra variant {extra} is not a larger size of a catalog model")
        specs.append(extra)
    if len(set(specs)) != len(specs):
        raise ValueError("duplicate GPU variant")
    keys = ("gpu_model", "vram_gb", "form_factor", "high_frequency")
    return [dict(zip(keys, spec)) for spec in sorted(specs)]


def standard_on_demand_cents(variant: dict[str, Any]) -> Decimal:
    """Invented: 4 cents per GB of VRAM, a per-model offset of 0-9 cents, and
    20 cents for SXM or OAM and 10 for a high-frequency CPU pairing."""
    cents = 4 * variant["vram_gb"] + int(_digest(variant["gpu_model"]), 16) % 10
    if variant["form_factor"] != "PCIe":
        cents += 20
    if variant["high_frequency"]:
        cents += 10
    return Decimal(cents)


def _mode_factors() -> dict[str, Decimal]:
    from pricing_reference import PRICING_MODES, commitment_pricing_mode
    from reserved_pricing import RESERVED_TIERS_BY_KEY

    factors = {"on_demand": Decimal(1), "spot": SPOT_FACTOR}
    for key, tier in RESERVED_TIERS_BY_KEY.items():
        mode = commitment_pricing_mode(key)
        if mode is not None:
            factors[mode] = 1 - Decimal(tier["discount_pct"]) / 100
    if set(factors) != set(PRICING_MODES):
        raise ValueError(f"no synthetic ratio for {set(PRICING_MODES) ^ set(factors)}")
    return {mode: factors[mode] for mode in PRICING_MODES}


def _decimal_text(cents: Decimal) -> str:
    return format(cents.normalize(), "f")


def _price(
    variant: dict[str, Any], tier: str, mode: str, cents: Decimal, product: str, meter: str
) -> dict[str, Any]:
    from service_tier_pricing import POLICY_VERSION
    from stripe_catalog import price_lookup_key

    lookup_key = price_lookup_key(
        variant["gpu_model"],
        variant["vram_gb"],
        variant["form_factor"],
        variant["high_frequency"],
        tier,
        mode,
    )
    if cents * 10_000 != (cents * 10_000).to_integral_value():
        raise ValueError(f"{lookup_key} is not exact in micro-CAD")
    amount = _decimal_text(cents)
    return {
        "id": synthetic_id("price", lookup_key, amount),
        "object": "price",
        "active": True,
        "billing_scheme": "per_unit",
        "created": CREATED,
        "currency": CURRENCY_LOWER,
        "custom_unit_amount": None,
        "livemode": False,
        "lookup_key": lookup_key,
        "metadata": {
            "xcelsior_service_tier": tier,
            "pricing_policy": POLICY_VERSION,
            "synthetic": "true",
        },
        "nickname": f"{tier} · {mode} · {POLICY_VERSION}",
        "product": product,
        "recurring": {
            "interval": "month",
            "interval_count": 1,
            "meter": meter,
            "trial_period_days": None,
            "usage_type": "metered",
        },
        "tax_behavior": "exclusive",
        "tiers_mode": None,
        "transform_quantity": None,
        "type": "recurring",
        "unit_amount": int(cents) if cents == cents.to_integral_value() else None,
        "unit_amount_decimal": amount,
    }


def tier_catalog(gpu_variants: list[dict[str, Any]], meter: str) -> dict[str, Any]:
    from service_tier_pricing import APPROVED_PRICE_FACTORS, POLICY_VERSION, SERVICE_TIERS
    from stripe_catalog import variant_sku

    tier_factors = {tier: Decimal(1) for tier in SERVICE_TIERS}
    tier_factors.update(APPROVED_PRICE_FACTORS)
    mode_factors = _mode_factors()
    rows = []
    for variant in gpu_variants:
        product = synthetic_id("prod", variant_sku(**variant))
        base = standard_on_demand_cents(variant)
        for tier, tier_factor in tier_factors.items():
            for mode, mode_factor in mode_factors.items():
                cents = base * mode_factor * tier_factor
                price = _price(variant, tier, mode, cents, product, meter)
                rows.append({"variant": dict(variant), "mode": mode, "tier": tier, "price": price})
        price = _price(variant, "queue-bid", "all", QUEUE_BID_CENTS, product, meter)
        rows.append({"variant": dict(variant), "mode": "all", "tier": "queue-bid", "price": price})
    rows.sort(key=lambda row: row["price"]["lookup_key"])
    digest = _digest(json.dumps(rows, sort_keys=True, separators=(",", ":")))
    return {"catalog_version": f"{POLICY_VERSION}:{STRIPE_MODE}:{digest[:16]}", "prices": rows}


def _synthetic_ids(value: Any) -> Any:
    """The seed script's dry-run placeholder ids (``prod_DRY_…``) made synthetic."""
    if isinstance(value, dict):
        return {key: _synthetic_ids(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_synthetic_ids(item) for item in value]
    if isinstance(value, str):
        for kind in ("price", "prod", "mtr"):
            if value.startswith(f"{kind}_DRY_"):
                return synthetic_id(kind, value)
    return value


def build_catalog() -> dict[str, Any]:
    """The whole synthetic catalog, in the real export's key order."""
    from stripe_catalog import variant_sku

    seed = _load_script("seed_stripe_products")
    sync = _load_script("sync_stripe_service_tiers")
    gpu_variants = variants()
    planned: dict[str, Any] = {}
    with contextlib.redirect_stdout(io.StringIO()):
        seed._ensure_gpu_meter(None, True, planned)
        seed._ensure_wallet_product(None, True, planned)
        seed._seed_platform_services(None, True, planned)
        seed._seed_reserved_commitments(None, True, planned)
    planned = _synthetic_ids(planned)
    manifest: dict[str, Any] = {
        "generated_at": GENERATED_AT,
        "stripe_mode": STRIPE_MODE,
        "base_variants": len(gpu_variants),
        "products": len(gpu_variants) + 1,  # + wallet, as the seed script counts
        "price_rows": 0,
        **{
            key: planned[key]
            for key in (
                "gpu_meter",
                "wallet_product",
                "platform_services",
                "meter_serverless",
                "meter_volume_storage",
                "reserved_commitments",
            )
        },
        "gpu_variants": [
            {
                "sku": variant_sku(**variant),
                "product_id": synthetic_id("prod", variant_sku(**variant)),
                **variant,
            }
            for variant in gpu_variants
        ],
    }
    sync.publish_catalog(manifest, tier_catalog(gpu_variants, planned["gpu_meter"]["id"]))
    manifest["price_rows"] = sum(len(variant["prices"]) for variant in manifest["gpu_variants"])
    missing = missing_key_paths(manifest)
    if missing:
        raise ValueError(f"synthetic catalog lacks {missing}")
    return manifest


def build_catalog_from_code_defaults() -> dict[str, Any]:
    """``build_catalog`` with every ``XCELSIOR_`` setting of this shell set aside.

    Some rates the seed script plans honour environment overrides: the
    serverless token rates, which it takes from ``serverless.metering``, the
    one module that reads them. The fixture records the code's own defaults,
    so it is the same on every machine and ``--check`` does not depend on the
    shell it runs in.
    """
    saved = {
        name: os.environ.pop(name) for name in list(os.environ) if name.startswith("XCELSIOR_")
    }
    try:
        return build_catalog()
    finally:
        os.environ.update(saved)


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _render(value: Any, depth: int) -> str:
    pad = " " * depth
    if isinstance(value, dict) and value:
        body = ",\n".join(
            f"{pad} {_compact(key)}:{_render(item, depth + 1)}" for key, item in value.items()
        )
        return "{\n" + body + "\n" + pad + "}"
    if isinstance(value, list) and value:
        return "[\n" + ",\n".join(f"{pad} {_compact(item)}" for item in value) + "\n" + pad + "]"
    return _compact(value)


def render(manifest: dict[str, Any]) -> str:
    """Valid JSON with each list element on one line: a rate change is a one-line diff."""
    return _render(manifest, 0) + "\n"


def _steps(path: str) -> list[tuple[str, bool]]:
    return [(step.removesuffix("[]"), step.endswith("[]")) for step in path.split(".")]


def missing_key_paths(
    catalog: dict[str, Any], paths: tuple[str, ...] = REQUIRED_KEY_PATHS
) -> list[str]:
    """Each path not on every element it reaches, or reaching only empty lists."""
    missing = []
    for path in paths:
        nodes: list[Any] = [catalog]
        for key, is_list in _steps(path):
            if not all(isinstance(node, dict) and key in node for node in nodes):
                missing.append(path)
                break
            values = [node[key] for node in nodes]
            if is_list:
                if not all(isinstance(value, list) for value in values):
                    missing.append(path)
                    break
                values = [item for value in values for item in value]
                if not values:
                    missing.append(f"{path} (empty)")
                    break
            nodes = values
    return missing


def key_paths(value: Any, prefix: str = "") -> set[str]:
    """Every key path in a catalog, list elements merged, in REQUIRED_KEY_PATHS form."""
    paths: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else key
            paths.add(path)
            paths |= key_paths(item, path)
    elif isinstance(value, list):
        for item in value:
            paths |= key_paths(item, f"{prefix}[]")
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail if the fixture is stale")
    args = parser.parse_args(argv)
    text = render(build_catalog_from_code_defaults())
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text() != text:
            print(
                f"{OUTPUT.relative_to(ROOT)} is stale; run "
                "python api/scripts/make_synthetic_stripe_catalog.py and commit it",
                file=sys.stderr,
            )
            return 1
        return 0
    OUTPUT.write_text(text)
    print(f"Wrote {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
