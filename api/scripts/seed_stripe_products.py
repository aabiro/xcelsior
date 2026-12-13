#!/usr/bin/env python3
"""Seed the Stripe Products, standard-tier Prices and meters for Xcelsior.

Stripe owns compute prices. The published rate card is the verified snapshot in
``billing/stripe_catalog.json`` (its ``service_tier_catalog``), the same rows
deploy imports into ``gpu_pricing``. This script reads each GPU variant's
standard-tier Prices from that snapshot and makes sure the variant's Product,
those Prices and the three billing meters exist in a Stripe account: to recreate
a meter, or to rebuild a sandbox account. It never invents a rate. Premium,
Dedicated and GPU-exclusive Prices are made from the standard ones by
``api/scripts/sync_stripe_service_tiers.py``; run that afterwards.

Idempotent: Prices are found by ``lookup_key`` and Products by
``metadata.xcelsior_sku``. Re-run safe.

``--dry-run`` reads only the snapshot: it needs no Stripe key, never imports the
Stripe SDK and writes nothing unless ``--manifest-out`` names a file.
``--apply`` merges what it seeded into the snapshot and keeps every key it does
not own (the tier catalog and the other tiers', add-on and bid Prices).

Usage:
  python3 api/scripts/seed_stripe_products.py --dry-run
  python3 api/scripts/seed_stripe_products.py --dry-run --manifest-out plan.json
  python3 api/scripts/seed_stripe_products.py --apply
  python3 api/scripts/seed_stripe_products.py --apply --mode sandbox --manifest-out PATH
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

# Repo root on path for the modules whose rates and names this script reads.
_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent.parent if _HERE.parent.name == "api" else _HERE.parent
for _pkg in ("api", "workers", "core", "billing", ""):
    _p = str(ROOT / _pkg) if _pkg else str(ROOT)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from money import (
    cad_to_micros,
    CURRENCY,
    CURRENCY_LOWER,
    MICROS_PER_CAD,
    micros_to_cad,
)  # noqa: E402
from reserved_pricing import RESERVED_TIERS_BY_KEY  # noqa: E402
from service_tier_pricing import stripe_amount_micros  # noqa: E402
from stripe_catalog import variant_sku  # noqa: E402
from stripe_meters import (  # noqa: E402
    CUSTOMER_KEY,
    EVENT_GPU_HOUR,
    EVENT_SERVERLESS_SECOND,
    EVENT_STORAGE_GB_MONTH,
    METER_VALUE_KEYS,
)
from volumes import VOLUME_PRICE_PER_GB_MONTH_CAD  # noqa: E402

# The one tier this script writes; sync_stripe_service_tiers.py derives the rest.
SEEDED_TIER = "standard"

WALLET_PRODUCT_SKU = "xcelsior-compute-credits"
METER_EVENT_NAME = EVENT_GPU_HOUR
SERVERLESS_METER_EVENT = EVENT_SERVERLESS_SECOND
STORAGE_METER_EVENT = EVENT_STORAGE_GB_MONTH
CATALOG_PATH = ROOT / "billing" / "stripe_catalog.json"

# Preset wallet top-up amounts (CAD) — applied dynamically at checkout, not a product picker.
WALLET_TOPUP_PRESETS_CAD = [5, 10, 25, 50, 100, 250, 500]


def _platform_services() -> list[dict]:
    """Non-GPU platform billables (wallet-debited today; Stripe SKUs for line items).

    The storage rate is the one volumes charge (``volumes``). The token rates are
    the serverless meter's flat fallback (``serverless.metering``), which the
    environment can override, so they are read here, after ``--apply`` has
    loaded ``.env``, not when this script is imported.
    """
    from serverless.metering import INPUT_TOKEN_PRICE_CAD_PER_M, OUTPUT_TOKEN_PRICE_CAD_PER_M

    storage_micros = cad_to_micros(VOLUME_PRICE_PER_GB_MONTH_CAD)
    return [
        {
            "sku": "xcelsior-serverless-inference",
            "name": "Xcelsior Serverless Inference",
            "description": (
                "Serverless GPU endpoints — billed per worker running second at the "
                "selected GPU tier rate (Novita-aligned metering)."
            ),
            "product_type": "serverless",
            "meter_event": SERVERLESS_METER_EVENT,
            "meter_display": "Xcelsior Serverless Worker Seconds",
            "meter_value_key": METER_VALUE_KEYS[SERVERLESS_METER_EVENT],
        },
        {
            "sku": "xcelsior-persistent-storage",
            "name": "Xcelsior Persistent Storage",
            "description": (
                f"Persistent block volumes — ${_cad_text(storage_micros)} CAD per GB per month."
            ),
            "product_type": "volume_storage",
            "meter_event": STORAGE_METER_EVENT,
            "meter_display": "Xcelsior Storage GB-Months",
            "meter_value_key": METER_VALUE_KEYS[STORAGE_METER_EVENT],
            "rate_cad_per_gb_month": VOLUME_PRICE_PER_GB_MONTH_CAD,
        },
        {
            "sku": "xcelsior-serverless-input-tokens",
            "name": "Xcelsior Serverless Input Tokens",
            "description": (
                "Observability / future billing — input tokens per million (reference rate)."
            ),
            "product_type": "serverless_tokens_input",
            "rate_cad_per_million": INPUT_TOKEN_PRICE_CAD_PER_M,
        },
        {
            "sku": "xcelsior-serverless-output-tokens",
            "name": "Xcelsior Serverless Output Tokens",
            "description": (
                "Observability / future billing — output tokens per million (reference rate)."
            ),
            "product_type": "serverless_tokens_output",
            "rate_cad_per_million": OUTPUT_TOKEN_PRICE_CAD_PER_M,
        },
    ]


# Reserved commitment plan Products (GPU hourly rates use the reserved_* modes).
# The discount and daily minimum come from reserved_pricing, the one schedule
# both reservation endpoints charge; only the Product names live here.
_RESERVED_PRODUCT_NAMES = {
    "1_month": ("xcelsior-reserved-1-month", "Xcelsior Reserved — 1 Month", "1-month"),
    "3_month": ("xcelsior-reserved-3-month", "Xcelsior Reserved — 3 Months", "3-month"),
    "1_year": ("xcelsior-reserved-1-year", "Xcelsior Reserved — 1 Year", "1-year"),
}


def _reserved_commitment_products() -> list[dict]:
    plans: list[dict] = []
    for key, (sku, name, term) in _RESERVED_PRODUCT_NAMES.items():
        tier = RESERVED_TIERS_BY_KEY[key]
        bits = [f"{tier['discount_pct']}% off on-demand GPU rates", f"{term} commitment"]
        if tier["min_hours_per_day"]:
            bits.append(f"min {tier['min_hours_per_day']} hrs/day")
        plans.append(
            {
                "sku": sku,
                "name": name,
                "description": " · ".join(bits) + ".",
                "commitment_type": key,
                "discount_pct": tier["discount_pct"],
            }
        )
    return plans


RESERVED_COMMITMENT_PRODUCTS: list[dict] = _reserved_commitment_products()


class RateCardMissing(RuntimeError):
    """The published rate card is not there to seed from."""


def load_rate_card(path: Path) -> dict:
    """The published catalog snapshot; refuse one without its tier catalog."""
    if not path.exists():
        raise RateCardMissing(
            f"{path} is missing. GPU prices come from Stripe through this snapshot, "
            "which git does not track; restore your copy before seeding."
        )
    catalog = json.loads(path.read_text())
    if not (catalog.get("service_tier_catalog") or {}).get("prices"):
        raise RateCardMissing(f"{path} has no service_tier_catalog Prices to seed from")
    return catalog


def _decimal_cents(micros: int) -> str:
    """Stripe's ``unit_amount_decimal`` (cents) for an exact micro-CAD amount."""
    return format((Decimal(micros) / 10_000).normalize(), "f")


def _cad_text(micros: int) -> str:
    """An exact micro-CAD amount as a dollars string, for Stripe metadata."""
    return format((Decimal(micros) / MICROS_PER_CAD).normalize(), "f")


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


def _resolve_secret_key(mode: str) -> str:
    if mode == "sandbox":
        return os.environ.get("XCELSIOR_STRIPE_SANDBOX_SECRET_KEY", "") or os.environ.get(
            "XCELSIOR_STRIPE_SECRET_KEY", ""
        )
    return os.environ.get("XCELSIOR_STRIPE_SECRET_KEY", "")


def _product_name(model: str, vram: int, form_factor: str, high_freq: bool) -> str:
    """Customer-facing product title — canonical short GPU name."""
    name = model
    if high_freq:
        name = f"{name} (High-Frequency CPU)"
    return name


def _product_description(model: str, vram: int, form_factor: str, high_freq: bool) -> str:
    bits = [f"{vram}GB {form_factor}"]
    if high_freq:
        bits.append("high-frequency CPU pairing")
    bits.append("Xcelsior GPU compute — billed per GPU-hour from wallet balance")
    return " · ".join(bits)


def _group_variants(catalog: dict) -> dict[str, dict]:
    """Each GPU variant and its published standard-tier Prices, keyed by SKU.

    The amount, lookup key and nickname are the published Price's own, so a
    re-seed recreates exactly what the rate card already charges.
    """
    groups: dict[str, dict] = {}
    for row in catalog["service_tier_catalog"]["prices"]:
        if row["tier"] != SEEDED_TIER:
            continue
        variant = row["variant"]
        price = row["price"]
        model = variant["gpu_model"]
        vram = int(variant["vram_gb"])
        form_factor = variant["form_factor"]
        high_freq = bool(variant["high_frequency"])
        group = groups.setdefault(
            variant_sku(model, vram, form_factor, high_freq),
            {
                "model": model,
                "vram_gb": vram,
                "form_factor": form_factor,
                "high_frequency": high_freq,
                "prices": [],
            },
        )
        group["prices"].append(
            {
                "tier": SEEDED_TIER,
                "mode": row["mode"],
                # Refuses a Price that is not CAD per-unit or not exact in micros.
                "unit_amount_micros": stripe_amount_micros(price),
                "lookup_key": price["lookup_key"],
                "nickname": price["nickname"],
            }
        )
    for group in groups.values():
        group["prices"].sort(key=lambda entry: entry["lookup_key"])
    return groups


def merge_into_catalog(catalog: dict, seeded: dict) -> dict:
    """The published catalog with what this run seeded; every other key kept.

    The run owns the meters, the wallet, platform and reserved Products, each
    GPU variant's Product and its standard-tier Prices. The tier catalog, the
    other tiers' Prices and the add-on and bid Prices belong to
    ``sync_stripe_service_tiers.py`` and stay as they were.
    """
    merged = copy.deepcopy(catalog)
    for key, value in seeded.items():
        if key != "gpu_variants":
            merged[key] = value
    variants = merged.setdefault("gpu_variants", [])
    by_sku = {variant.get("sku"): variant for variant in variants}
    for variant in seeded.get("gpu_variants", []):
        current = by_sku.get(variant["sku"])
        if current is None:
            variants.append(variant)
            continue
        kept = [entry for entry in current.get("prices", []) if entry.get("tier") != SEEDED_TIER]
        current.update({key: value for key, value in variant.items() if key != "prices"})
        current["prices"] = variant["prices"] + kept
    merged["price_rows"] = sum(len(variant.get("prices", [])) for variant in variants)
    return merged


def _stripe_metadata(obj) -> dict[str, str]:
    """Normalize Stripe metadata StripeObject → plain dict."""
    raw = getattr(obj, "metadata", None)
    if not raw:
        return {}
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    try:
        return {str(k): str(raw[k]) for k in raw.keys()}
    except Exception:
        return {}


def _find_product_by_sku(stripe, sku: str):
    # Paginate active products with our metadata
    starting_after = None
    while True:
        params: dict = {"limit": 100, "active": True}
        if starting_after:
            params["starting_after"] = starting_after
        page = stripe.Product.list(**params)
        for prod in page.data:
            if _stripe_metadata(prod).get("xcelsior_sku") == sku:
                return prod
        if not page.has_more:
            break
        starting_after = page.data[-1].id
    return None


def _find_price_by_lookup(stripe, lookup_key: str):
    try:
        prices = stripe.Price.list(lookup_keys=[lookup_key], limit=1)
        if prices.data:
            return prices.data[0]
    except Exception:
        pass
    return None


def _ensure_gpu_meter(stripe, dry_run: bool, manifest: dict) -> str:
    """Platform meter for GPU-hour usage (required for metered prices since 2025-03-31)."""
    if dry_run:
        meter_id = "mtr_DRY_GPU_HOUR"
        manifest["gpu_meter"] = {"id": meter_id, "event_name": METER_EVENT_NAME}
        print(f"  [meter] would create: {METER_EVENT_NAME}")
        return meter_id

    try:
        page = stripe.billing.Meter.list(limit=100)
        for m in page.data:
            if getattr(m, "event_name", None) == METER_EVENT_NAME:
                print(f"  [meter] exists: {m.id}")
                manifest["gpu_meter"] = {"id": m.id, "event_name": METER_EVENT_NAME}
                return m.id
    except Exception as exc:
        print(f"  [meter] list failed: {exc}", file=sys.stderr)

    meter = stripe.billing.Meter.create(
        display_name="Xcelsior GPU Hours",
        event_name=METER_EVENT_NAME,
        default_aggregation={"formula": "sum"},
        customer_mapping={"type": "by_id", "event_payload_key": CUSTOMER_KEY},
        value_settings={"event_payload_key": METER_VALUE_KEYS[METER_EVENT_NAME]},
    )
    print(f"  [meter] created: {meter.id}")
    manifest["gpu_meter"] = {"id": meter.id, "event_name": METER_EVENT_NAME}
    return meter.id


def _ensure_wallet_product(stripe, dry_run: bool, manifest: dict) -> None:
    sku = WALLET_PRODUCT_SKU
    existing = None if dry_run else _find_product_by_sku(stripe, sku)
    product_data = {
        "name": "Xcelsior Compute Credits",
        "description": (
            "Prepaid CAD wallet balance for GPU compute on Xcelsior. "
            "Deposits credit your account; usage is metered per GPU-hour."
        ),
        "metadata": {
            "xcelsior_sku": sku,
            "xcelsior_catalog": "platform",
            "product_type": "wallet_deposit",
        },
        "statement_descriptor": "XCELSIOR CREDITS",
        "tax_code": "txcd_10000000",  # General - Electronically Supplied Services
    }
    if existing:
        product_id = existing.id
        print(f"  [wallet] product exists: {product_id}")
    elif dry_run:
        product_id = "prod_DRY_WALLET"
        print("  [wallet] would create: Xcelsior Compute Credits")
    else:
        prod = stripe.Product.create(**product_data)
        product_id = prod.id
        print(f"  [wallet] created product: {product_id}")

    manifest["wallet_product"] = {"sku": sku, "product_id": product_id, **product_data}
    presets = _seed_wallet_topup_presets(stripe, dry_run, product_id)
    manifest["wallet_product"]["preset_prices"] = presets


def _ensure_meter(
    stripe,
    dry_run: bool,
    *,
    event_name: str,
    display_name: str,
    value_key: str,
    manifest_key: str,
    manifest: dict,
) -> str:
    if dry_run:
        mid = f"mtr_DRY_{event_name[:20]}"
        manifest[manifest_key] = {"id": mid, "event_name": event_name}
        print(f"  [meter] would create: {event_name}")
        return mid
    try:
        page = stripe.billing.Meter.list(limit=100)
        for m in page.data:
            if getattr(m, "event_name", None) == event_name:
                manifest[manifest_key] = {"id": m.id, "event_name": event_name}
                print(f"  [meter] exists: {m.id} ({event_name})")
                return m.id
    except Exception as exc:
        print(f"  [meter] list failed for {event_name}: {exc}", file=sys.stderr)
    meter = stripe.billing.Meter.create(
        display_name=display_name,
        event_name=event_name,
        default_aggregation={"formula": "sum"},
        customer_mapping={"type": "by_id", "event_payload_key": CUSTOMER_KEY},
        value_settings={"event_payload_key": value_key},
    )
    manifest[manifest_key] = {"id": meter.id, "event_name": event_name}
    print(f"  [meter] created: {meter.id} ({event_name})")
    return meter.id


def _seed_wallet_topup_presets(stripe, dry_run: bool, product_id: str) -> list[dict]:
    out: list[dict] = []
    for amount in WALLET_TOPUP_PRESETS_CAD:
        lk = f"xc-wallet-topup-{amount}-cad"
        existing = None if dry_run else _find_price_by_lookup(stripe, lk)
        if existing:
            out.append({"amount_cad": amount, "price_id": existing.id, "lookup_key": lk})
            continue
        if dry_run:
            out.append({"amount_cad": amount, "price_id": f"price_DRY_{amount}", "lookup_key": lk})
            continue
        pr = stripe.Price.create(
            product=product_id,
            currency=CURRENCY_LOWER,
            unit_amount=int(amount * 100),
            lookup_key=lk,
            nickname=f"Wallet top-up ${amount} {CURRENCY}",
            metadata={"product_type": "wallet_deposit", "amount_cad": str(amount)},
        )
        out.append({"amount_cad": amount, "price_id": pr.id, "lookup_key": lk})
        time.sleep(0.03)
    print(f"  [wallet] {len(out)} preset top-up prices")
    return out


def _seed_platform_services(stripe, dry_run: bool, manifest: dict) -> int:
    created = 0
    manifest["platform_services"] = []
    for svc in _platform_services():
        sku = svc["sku"]
        existing = None if dry_run else _find_product_by_sku(stripe, sku)
        payload = {
            "name": svc["name"],
            "description": svc["description"],
            "metadata": {
                "xcelsior_sku": sku,
                "xcelsior_catalog": "platform",
                "product_type": svc["product_type"],
            },
            "statement_descriptor": "XCELSIOR",
            "tax_code": "txcd_10000000",
        }
        if existing:
            product_id = existing.id
        elif dry_run:
            product_id = f"prod_DRY_{sku[:30]}"
            created += 1
        else:
            prod = stripe.Product.create(**payload)
            product_id = prod.id
            created += 1
            time.sleep(0.05)

        entry: dict = {"sku": sku, "product_id": product_id, **svc, "prices": []}
        meter_id = None
        if svc.get("meter_event"):
            meter_id = _ensure_meter(
                stripe,
                dry_run,
                event_name=svc["meter_event"],
                display_name=svc["meter_display"],
                value_key=svc["meter_value_key"],
                manifest_key=f"meter_{svc['product_type']}",
                manifest=manifest,
            )
        # (lookup key, exact amount in micros, the Price's other fields)
        price_plan: tuple[str, int, dict] | None = None
        if meter_id and svc.get("rate_cad_per_gb_month"):
            micros = cad_to_micros(svc["rate_cad_per_gb_month"])
            price_plan = (
                f"xc-{sku}-gb-month",
                micros,
                {
                    "nickname": "Per GB-month",
                    "recurring": {"interval": "month", "usage_type": "metered", "meter": meter_id},
                    "metadata": {"rate_cad_per_gb_month": _cad_text(micros)},
                },
            )
        elif svc.get("rate_cad_per_million"):
            micros = cad_to_micros(svc["rate_cad_per_million"])
            price_plan = (
                f"xc-{sku}-per-million",
                micros,
                {
                    "nickname": "Per 1M tokens (reference)",
                    "metadata": {"rate_cad_per_million": _cad_text(micros)},
                },
            )
        if price_plan is not None:
            lk, micros, price_fields = price_plan
            existing_price = None if dry_run else _find_price_by_lookup(stripe, lk)
            if existing_price:
                entry["prices"].append({"price_id": existing_price.id, "lookup_key": lk})
            elif dry_run:
                entry["prices"].append({"price_id": f"price_DRY_{lk}", "lookup_key": lk})
            else:
                pr = stripe.Price.create(
                    product=product_id,
                    currency=CURRENCY_LOWER,
                    unit_amount_decimal=_decimal_cents(micros),
                    lookup_key=lk,
                    **price_fields,
                )
                entry["prices"].append({"price_id": pr.id, "lookup_key": lk})

        manifest["platform_services"].append(entry)
        print(
            f"  [{'exists' if existing else 'created' if not dry_run else 'dry-run'}] {svc['name']}"
        )
    return created


def _seed_reserved_commitments(stripe, dry_run: bool, manifest: dict) -> int:
    created = 0
    manifest["reserved_commitments"] = []
    for plan in RESERVED_COMMITMENT_PRODUCTS:
        sku = plan["sku"]
        existing = None if dry_run else _find_product_by_sku(stripe, sku)
        payload = {
            "name": plan["name"],
            "description": plan["description"],
            "metadata": {
                "xcelsior_sku": sku,
                "xcelsior_catalog": "reserved_commitment",
                "commitment_type": plan["commitment_type"],
                "discount_pct": str(plan["discount_pct"]),
            },
            "statement_descriptor": "XCELSIOR RSVD",
            "tax_code": "txcd_10000000",
        }
        if existing:
            product_id = existing.id
        elif dry_run:
            product_id = f"prod_DRY_{sku[:30]}"
            created += 1
        else:
            prod = stripe.Product.create(**payload)
            product_id = prod.id
            created += 1
            time.sleep(0.05)
        manifest["reserved_commitments"].append({**plan, "product_id": product_id})
        print(
            f"  [{'exists' if existing else 'created' if not dry_run else 'dry-run'}] {plan['name']}"
        )
    return created


def _seed_gpu_catalog(
    stripe, dry_run: bool, manifest: dict, meter_id: str, groups: dict[str, dict]
) -> tuple[int, int]:
    created_products = 0
    created_prices = 0
    manifest["gpu_variants"] = []

    for key, variant in sorted(groups.items(), key=lambda x: (x[1]["model"], x[1]["vram_gb"])):
        model = variant["model"]
        vram = variant["vram_gb"]
        ff = variant["form_factor"]
        hf = variant["high_frequency"]
        sku = key

        product_payload = {
            "name": _product_name(model, vram, ff, hf),
            "description": _product_description(model, vram, ff, hf),
            "metadata": {
                "xcelsior_sku": sku,
                "xcelsior_catalog": "gpu_compute",
                "gpu_model": model,
                "vram_gb": str(vram),
                "form_factor": ff,
                "high_frequency": "true" if hf else "false",
            },
            "statement_descriptor": "XCELSIOR GPU",
            "tax_code": "txcd_10000000",
        }

        existing = None if dry_run else _find_product_by_sku(stripe, sku)
        if existing:
            product_id = existing.id
            # Keep product copy + tax code in sync with seed (every GPU stored).
            if not dry_run:
                try:
                    stripe.Product.modify(
                        product_id,
                        name=product_payload["name"],
                        description=product_payload["description"],
                        metadata=product_payload["metadata"],
                        tax_code=product_payload["tax_code"],
                    )
                except Exception as exc:
                    print(f"  [warn] product modify {sku}: {exc}", file=sys.stderr)
        elif dry_run:
            product_id = f"prod_DRY_{sku[:40]}"
            created_products += 1
        else:
            prod = stripe.Product.create(**product_payload)
            product_id = prod.id
            created_products += 1
            time.sleep(0.05)  # gentle rate limit

        variant_entry = {
            "sku": sku,
            "product_id": product_id,
            "gpu_model": model,
            "vram_gb": vram,
            "form_factor": ff,
            "high_frequency": hf,
            "prices": [],
        }

        for price_row in variant["prices"]:
            lk = price_row["lookup_key"]
            micros = price_row["unit_amount_micros"]
            existing_price = None if dry_run else _find_price_by_lookup(stripe, lk)
            want_decimal = _decimal_cents(micros)

            price_payload = {
                "product": product_id,
                "currency": CURRENCY_LOWER,
                "nickname": price_row["nickname"],
                "lookup_key": lk,
                "unit_amount_decimal": want_decimal,
                # Catalog price: CAD per GPU-hour (metered). Interval "month" is Stripe's
                # usage aggregation window for metered prices — not a subscription SKU.
                "recurring": {
                    "interval": "month",
                    "usage_type": "metered",
                    "meter": meter_id,
                },
                "billing_scheme": "per_unit",
                "metadata": {
                    "xcelsior_sku": sku,
                    "gpu_model": model,
                    "tier": price_row["tier"],
                    "pricing_mode": price_row["mode"],
                    "rate_cad_per_hr": _cad_text(micros),
                    "vram_gb": str(vram),
                    "form_factor": ff,
                    "high_frequency": "true" if hf else "false",
                },
                "tax_behavior": "exclusive",
            }

            if existing_price:
                # Stripe Prices are immutable for unit amount — reprice by creating a
                # new Price and transferring the stable lookup_key.
                old_amount = getattr(existing_price, "unit_amount_decimal", None)
                if old_amount is None:
                    old_amount = getattr(existing_price, "unit_amount", None)
                if old_amount is not None and Decimal(str(old_amount)) != Decimal(want_decimal):
                    try:
                        stripe.Price.modify(existing_price.id, active=False)
                    except Exception:
                        pass
                    pr = stripe.Price.create(
                        **price_payload,
                        transfer_lookup_key=True,
                    )
                    price_id = pr.id
                    created_prices += 1
                    time.sleep(0.05)
                    print(f"    [reprice] {lk}: {old_amount} → {want_decimal} ({price_id})")
                else:
                    price_id = existing_price.id
                    try:
                        stripe.Price.modify(
                            price_id,
                            nickname=price_row["nickname"],
                            metadata=price_payload["metadata"],
                            active=True,
                        )
                    except Exception:
                        pass
            elif dry_run:
                price_id = f"price_DRY_{lk[:40]}"
                created_prices += 1
            else:
                pr = stripe.Price.create(**price_payload)
                price_id = pr.id
                created_prices += 1
                time.sleep(0.05)

            variant_entry["prices"].append(
                {
                    "price_id": price_id,
                    "lookup_key": lk,
                    "tier": price_row["tier"],
                    "mode": price_row["mode"],
                    # Same float field sync_stripe_service_tiers.py writes; the
                    # amount itself is the Price's.
                    "rate_cad_per_hr": micros_to_cad(micros),
                    "nickname": price_row["nickname"],
                }
            )

        manifest["gpu_variants"].append(variant_entry)
        status = "exists" if existing else ("dry-run" if dry_run else "created")
        print(
            f"  [{status}] {model} {vram}GB {ff}"
            f"{' HF' if hf else ''} — {len(variant['prices'])} prices"
        )

    return created_products, created_prices


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Seed the Stripe catalog for Xcelsior from the published rate card"
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan; needs no Stripe key and makes no Stripe call",
    )
    action.add_argument(
        "--apply", action="store_true", help="Create or update Products, Prices and meters"
    )
    parser.add_argument(
        "--mode",
        choices=["live", "sandbox"],
        default=None,
        help="Override XCELSIOR_STRIPE_MODE from .env",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=CATALOG_PATH,
        help="Published rate card to seed from (default: billing/stripe_catalog.json)",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=None,
        help=(
            "Where to write the resulting catalog. A dry run writes nothing without it; "
            "--apply defaults to --catalog when that catalog is for the same Stripe mode"
        ),
    )
    args = parser.parse_args(argv)

    try:
        catalog = load_rate_card(args.catalog)
        groups = _group_variants(catalog)
    except (RateCardMissing, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if not groups:
        print(f"ERROR: {args.catalog} publishes no {SEEDED_TIER}-tier Prices", file=sys.stderr)
        return 1

    if args.apply:
        _load_dotenv()
    mode = (args.mode or os.environ.get("XCELSIOR_STRIPE_MODE", "live")).lower()

    out: Path | None = args.manifest_out
    if args.dry_run and out is not None and out.resolve() == args.catalog.resolve():
        print(
            "ERROR: a dry run would overwrite the rate card with placeholder IDs; "
            "choose another --manifest-out",
            file=sys.stderr,
        )
        return 2
    if args.apply and out is None:
        catalog_mode = str(catalog.get("stripe_mode") or "live").lower()
        if catalog_mode != mode:
            print(
                f"ERROR: {args.catalog} is the {catalog_mode} catalog and this is a {mode} run; "
                "pass --manifest-out so the run does not overwrite it",
                file=sys.stderr,
            )
            return 2
        out = args.catalog

    stripe_mod: Any = None
    if args.apply:
        secret = _resolve_secret_key(mode)
        if not secret.startswith("sk_"):
            print(f"ERROR: No valid Stripe secret key for mode={mode}", file=sys.stderr)
            return 1
        try:
            import stripe
        except ImportError:
            print("ERROR: pip install stripe", file=sys.stderr)
            return 1
        stripe.api_key = secret
        stripe_mod = stripe

    variant_count = len(groups)
    price_count = sum(len(group["prices"]) for group in groups.values())
    print(f"Stripe mode: {mode}" + (" (dry run: no Stripe calls)" if args.dry_run else ""))
    print(
        f"Rate card: {args.catalog} — {variant_count} GPU variants, "
        f"{price_count} {SEEDED_TIER}-tier Prices"
    )
    print("  Premium, Dedicated and GPU-exclusive Prices come from sync_stripe_service_tiers.py.")
    print()

    seeded: dict = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stripe_mode": mode,
        "base_variants": variant_count,
        "products": variant_count + 1,  # + wallet
    }

    print("Platform meter + wallet:")
    meter_id = _ensure_gpu_meter(stripe_mod, args.dry_run, seeded)
    _ensure_wallet_product(stripe_mod, args.dry_run, seeded)
    print()
    print("Platform services (serverless, storage, tokens):")
    plat_created = _seed_platform_services(stripe_mod, args.dry_run, seeded)
    print()
    print("Reserved commitment plans:")
    rsv_created = _seed_reserved_commitments(stripe_mod, args.dry_run, seeded)
    print()
    print("GPU compute catalog (dynamic line-item SKUs — no checkout product picker):")
    created_p, created_pr = _seed_gpu_catalog(stripe_mod, args.dry_run, seeded, meter_id, groups)

    print()
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(merge_into_catalog(catalog, seeded), indent=2) + "\n")
        print(f"Catalog written: {out}")
    else:
        print("Nothing written (pass --manifest-out to save the plan).")

    if args.dry_run:
        print(
            f"DRY RUN — GPU ~{created_p} products / ~{created_pr} prices; "
            f"platform +{plat_created}; reserved +{rsv_created}"
        )
        return 0

    print(
        f"Done — GPU {created_p} products, {created_pr} prices; "
        f"platform {plat_created}; reserved {rsv_created}"
    )
    print()
    print("── Next ──")
    print("  sync_stripe_service_tiers.py makes the other tiers' Prices from these, and")
    print("  --update-manifest-from publishes them in the catalog deploy imports.")
    print()
    print("── Stripe Dashboard polish ──")
    print("  Run the internal polish_stripe_dashboard.py --apply")
    print("  (kept outside the repo; see ~/xcelsior-internal-docs/README.md)")
    print(
        "  Then paste brand file IDs in Dashboard → Settings → Branding (platform Account.modify is N/A)"
    )
    print("  Webhooks: /api/providers/webhook + /api/connect/webhooks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
