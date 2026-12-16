#!/usr/bin/env python3
"""Import the published GPU rates from a verified Stripe Price snapshot.

Each GPU model has one published on-demand rate. This script installs
those exact Stripe amounts into ``stripe_compute_prices`` and ``gpu_pricing``
of a migrated database (``--import-dsn-env``), or publishes a verified
snapshot into the versioned deployment manifest (``--update-manifest-from``).
It makes no network calls and changes no customer, wallet or payment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from decimal import Decimal
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent.parent if _HERE.parent.name == "api" else _HERE.parent
sys.path[:0] = [str(ROOT / "billing"), str(ROOT / "core"), str(ROOT)]
from pricing_reference import PRICING_MODES  # noqa: E402
from rate_quote import RATE_TIER, stripe_amount_micros  # noqa: E402

_VARIANT_KEYS = ("gpu_model", "vram_gb", "form_factor", "high_frequency")


def published_rows(catalog: dict) -> list[dict]:
    """The snapshot rows that are a GPU's published rate: one tier, a mode Xcelsior sells."""
    return [
        row
        for row in catalog["prices"]
        if row["tier"] == RATE_TIER and row["mode"] in PRICING_MODES
    ]


def import_catalog(conn, catalog):
    """Import exact verified Stripe amounts; never derive runtime prices here."""
    from psycopg.rows import dict_row

    version = catalog["catalog_version"]
    with conn.cursor(row_factory=dict_row) as cur:
        # Serialize imports without locking job/host/attempt runtime rows.
        cur.execute("SELECT pg_advisory_xact_lock(hashtext('stripe-compute-catalog'))")
        for row in published_rows(catalog):
            price = row["price"]
            micros = stripe_amount_micros(price)
            previous = cur.execute(
                "SELECT unit_amount_micros, stripe_product_id FROM stripe_compute_prices WHERE stripe_price_id=%s",
                (price["id"],),
            ).fetchone()
            if previous and (
                previous["unit_amount_micros"] != micros
                or previous["stripe_product_id"] != price["product"]
            ):
                raise ValueError("An immutable Stripe Price changed amount or product")
            cur.execute(
                "UPDATE stripe_compute_prices SET active=FALSE WHERE lookup_key=%s AND stripe_price_id<>%s",
                (price["lookup_key"], price["id"]),
            )
            cur.execute(
                """INSERT INTO stripe_compute_prices(stripe_price_id,stripe_product_id,lookup_key,unit_amount_micros,livemode,catalog_version)
                   VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT(stripe_price_id) DO UPDATE SET active=TRUE""",
                (
                    price["id"],
                    price["product"],
                    price["lookup_key"],
                    micros,
                    price["livemode"],
                    version,
                ),
            )
            variant = row["variant"]
            cur.execute(
                """INSERT INTO gpu_pricing(gpu_model,vram_gb,form_factor,high_frequency,tier,pricing_mode,base_rate_micros,stripe_price_id,active)
                   VALUES(%s,%s,%s,%s,%s,%s,%s,%s,TRUE)
                   ON CONFLICT(gpu_model,vram_gb,form_factor,high_frequency,tier,pricing_mode)
                   DO UPDATE SET base_rate_micros=EXCLUDED.base_rate_micros,stripe_price_id=EXCLUDED.stripe_price_id,active=TRUE""",
                (
                    variant["gpu_model"],
                    variant["vram_gb"],
                    variant["form_factor"],
                    variant["high_frequency"],
                    row["tier"],
                    row["mode"],
                    micros,
                    price["id"],
                ),
            )


def update_manifest(manifest_path: Path, catalog_path: Path):
    manifest = json.loads(manifest_path.read_text())
    publish_catalog(manifest, json.loads(catalog_path.read_text()))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def publish_catalog(manifest: dict, catalog: dict) -> None:
    """Put a verified rate snapshot in a manifest, with each variant's published Prices.

    In place. The synthetic CI catalog (make_synthetic_stripe_catalog.py) is
    assembled through this too, so its per-variant entries are built the way
    the real export's are.
    """
    rows = published_rows(catalog)
    manifest["service_tier_catalog"] = {**catalog, "prices": rows}
    for variant in manifest["gpu_variants"]:
        variant["prices"] = [
            {
                "price_id": row["price"]["id"],
                "lookup_key": row["price"]["lookup_key"],
                "tier": row["tier"],
                "mode": row["mode"],
                "rate_cad_per_hr": float(Decimal(row["price"]["unit_amount_decimal"]) / 100),
                "nickname": row["price"]["nickname"],
            }
            for row in rows
            if all(row["variant"][key] == variant[key] for key in _VARIANT_KEYS)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "billing/stripe_catalog.json")
    parser.add_argument(
        "--catalog",
        type=Path,
        default=ROOT / "billing/stripe_catalog.json",
        help="The verified snapshot to import: a manifest, or a bare catalog",
    )
    parser.add_argument(
        "--import-dsn-env",
        help="Import the catalog using this environment variable; never put a DSN on the command line",
    )
    parser.add_argument(
        "--update-manifest-from",
        type=Path,
        help="Publish a verified snapshot in the versioned deployment manifest, without network access",
    )
    args = parser.parse_args()
    if args.update_manifest_from:
        update_manifest(args.manifest, args.update_manifest_from)
        from export_gpu_hardware_catalog import write_hardware_catalog

        write_hardware_catalog(
            json.loads(args.manifest.read_text()), ROOT / "hosts/gpu_catalog.json"
        )
        print("Updated versioned Stripe deployment manifest")
        return
    if not args.import_dsn_env:
        parser.error("Pass --import-dsn-env or --update-manifest-from")
    import psycopg

    with psycopg.connect(os.environ[args.import_dsn_env]) as conn:
        data = json.loads(args.catalog.read_text())
        import_catalog(conn, data.get("service_tier_catalog", data))
    print("Imported verified Stripe Price snapshot")


if __name__ == "__main__":
    main()
