#!/usr/bin/env python3
"""Seed the Stripe Products, prices and meters Xcelsior uses.

Stripe takes payments and quantity-only meters and holds no compute rate:
every GPU rate is the daily price book's (decision D3 of the definitive
billing rules), so this script seeds no GPU Product or Price. It makes sure the
three usage meters, the wallet credits Product with its top-up presets, and the
platform service Products (serverless, storage, token reference rates) exist
in a Stripe account: to recreate a meter, or to rebuild a sandbox account. It
never invents a rate.

Idempotent: Prices are found by ``lookup_key`` and Products by
``metadata.xcelsior_sku``. Re-run safe.

``--dry-run`` needs no Stripe key, never imports the Stripe SDK and writes
nothing unless ``--manifest-out`` names a file. ``--apply`` merges what it
seeded into the catalog (``billing/stripe_catalog.json``) and keeps every key
it does not own; it drops the GPU compute sections an older catalog carried.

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
)  # noqa: E402
from stripe_meters import (  # noqa: E402
    CUSTOMER_KEY,
    EVENT_GPU_HOUR,
    EVENT_SERVERLESS_SECOND,
    EVENT_STORAGE_GB_MONTH,
    METER_VALUE_KEYS,
)

WALLET_PRODUCT_SKU = "xcelsior-compute-credits"
METER_EVENT_NAME = EVENT_GPU_HOUR
SERVERLESS_METER_EVENT = EVENT_SERVERLESS_SECOND
STORAGE_METER_EVENT = EVENT_STORAGE_GB_MONTH
CATALOG_PATH = ROOT / "billing" / "stripe_catalog.json"

# Preset wallet top-up amounts (CAD) — applied dynamically at checkout, not a product picker.
WALLET_TOPUP_PRESETS_CAD = [5, 10, 25, 50, 100, 250, 500]


def _platform_services() -> list[dict]:
    """Non-GPU platform billables (wallet-debited today; Stripe SKUs for line items).

    The storage rate is the one volumes are charged: the pricing config's
    ``volume_storage_rate_micros``, through its written copy
    (``core/billing_terms_in_force.json``), since this is product text and a
    dry run reads no database. The token rates are
    the serverless meter's flat fallback (``serverless.metering``), which the
    environment can override, so they are read here, after ``--apply`` has
    loaded ``.env``, not when this script is imported.
    """
    from serverless.metering import INPUT_TOKEN_PRICE_CAD_PER_M, OUTPUT_TOKEN_PRICE_CAD_PER_M

    from billing_terms import cad, load_in_force_copy

    storage_micros = load_in_force_copy().terms.volume_storage_rate_micros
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
            "rate_cad_per_gb_month": cad(storage_micros),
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


#: What an older catalog carried for GPU compute: the per-variant Products and
#: Prices, and the imported rate snapshot. Stripe holds no compute rate now, so
#: a run that writes the catalog drops them.
COMPUTE_KEYS = ("gpu_variants", "service_tier_catalog", "price_rows", "base_variants", "products")


def load_catalog(path: Path) -> dict:
    """The catalog this run merges into; empty when there is none yet."""
    return json.loads(path.read_text()) if path.exists() else {}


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
    """The secret key for ``mode``; never a live one in the test environment or in sandbox mode."""
    from stripe_key_policy import usable_stripe_secret_key

    source = "XCELSIOR_STRIPE_SECRET_KEY"
    if mode == "sandbox" and os.environ.get("XCELSIOR_STRIPE_SANDBOX_SECRET_KEY"):
        source = "XCELSIOR_STRIPE_SANDBOX_SECRET_KEY"
    return usable_stripe_secret_key(os.environ.get(source, ""), source=source, mode=mode or "live")


def merge_into_catalog(catalog: dict, seeded: dict) -> dict:
    """The catalog with what this run seeded; every other key kept but the compute ones.

    The run owns the meters, the wallet and the platform Products.
    """
    merged = {
        key: value for key, value in copy.deepcopy(catalog).items() if key not in COMPUTE_KEYS
    }
    merged.update(seeded)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Seed the Stripe meters, wallet and platform Products for Xcelsior"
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
        help="Catalog to merge into (default: billing/stripe_catalog.json)",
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
        catalog = load_catalog(args.catalog)
    except ValueError as exc:
        print(f"ERROR: {args.catalog} is not a readable catalog: {exc}", file=sys.stderr)
        return 1

    if args.apply:
        _load_dotenv()
    mode = (args.mode or os.environ.get("XCELSIOR_STRIPE_MODE", "live")).lower()

    out: Path | None = args.manifest_out
    if args.dry_run and out is not None and out.resolve() == args.catalog.resolve():
        print(
            "ERROR: a dry run would overwrite the catalog with placeholder IDs; "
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

    print(f"Stripe mode: {mode}" + (" (dry run: no Stripe calls)" if args.dry_run else ""))
    print(f"Catalog: {args.catalog} (GPU rates are the price book's; none are seeded)")
    print()

    seeded: dict = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stripe_mode": mode,
    }

    print("Platform meter + wallet:")
    _ensure_gpu_meter(stripe_mod, args.dry_run, seeded)
    _ensure_wallet_product(stripe_mod, args.dry_run, seeded)
    print()
    print("Platform services (serverless, storage, tokens):")
    plat_created = _seed_platform_services(stripe_mod, args.dry_run, seeded)

    print()
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(merge_into_catalog(catalog, seeded), indent=2) + "\n")
        print(f"Catalog written: {out}")
    else:
        print("Nothing written (pass --manifest-out to save the plan).")

    if args.dry_run:
        print(f"DRY RUN — platform +{plat_created}")
        return 0

    print(f"Done — platform {plat_created}")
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
