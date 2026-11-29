"""The Stripe seed script imports, and seeds from the published rate card.

`api/scripts/seed_stripe_products.py` imported `_GPU_PRICING_BASE` from `db`
long after that table was deleted, so it failed on import and nobody could
re-seed a Stripe account or recreate a meter. Stripe owns compute prices now:
the script reads each GPU variant's standard-tier Prices from the published
snapshot (`service_tier_catalog`, the rows deploy imports into `gpu_pricing`)
and leaves the other tiers to `sync_stripe_service_tiers.py`.

These tests import the script itself, so a stale import fails the suite. A dry
run must need no Stripe key, make no Stripe call and write nothing it was not
asked to. An apply, here against an in-memory stand-in for the Stripe SDK,
creates each meter with the keys `stripe_meters` names and keeps the tier
catalog the run does not own. The storage and token Prices follow the rates
volumes and the serverless meter charge: change those and the seed follows.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

import stripe_meters
import volumes
from serverless import metering
from stripe_catalog import price_lookup_key, variant_sku

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "api/scripts/seed_stripe_products.py"

FOUR_090 = {"gpu_model": "RTX 4090", "vram_gb": 24, "form_factor": "PCIe", "high_frequency": False}
A100 = {"gpu_model": "A100", "vram_gb": 80, "form_factor": "SXM", "high_frequency": False}


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("seed_stripe_products_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def seed() -> ModuleType:
    return _load_script()


def _key(variant: dict, tier: str, mode: str) -> str:
    return price_lookup_key(
        variant["gpu_model"],
        variant["vram_gb"],
        variant["form_factor"],
        variant["high_frequency"],
        tier,
        mode,
    )


def _row(variant: dict, tier: str, mode: str, price_id: str, product: str, cents: str) -> dict:
    return {
        "variant": variant,
        "tier": tier,
        "mode": mode,
        "price": {
            "id": price_id,
            "object": "price",
            "product": product,
            "currency": "cad",
            "billing_scheme": "per_unit",
            "unit_amount_decimal": cents,
            "lookup_key": _key(variant, tier, mode),
            "nickname": f"{tier} · {mode}",
            "livemode": True,
            "active": True,
        },
    }


# Amounts no multiplier would produce, so a pass proves they come from the card.
STANDARD = {
    _key(FOUR_090, "standard", "on_demand"): "49.5",
    _key(FOUR_090, "standard", "spot"): "19.8",
    _key(A100, "standard", "on_demand"): "185",
}


def _catalog() -> dict:
    rows = [
        _row(FOUR_090, "standard", "on_demand", "price_pub_1", "prod_pub_4090", "49.5"),
        _row(FOUR_090, "standard", "spot", "price_pub_2", "prod_pub_4090", "19.8"),
        _row(FOUR_090, "premium", "on_demand", "price_pub_3", "prod_pub_4090", "79.2"),
        _row(FOUR_090, "gpu-exclusive", "on_demand", "price_pub_4", "prod_pub_4090", "19.8"),
        _row(A100, "standard", "on_demand", "price_pub_5", "prod_pub_a100", "185"),
    ]

    def entry(row: dict) -> dict:
        return {
            "price_id": row["price"]["id"],
            "lookup_key": row["price"]["lookup_key"],
            "tier": row["tier"],
            "mode": row["mode"],
            "nickname": row["price"]["nickname"],
        }

    def variant(spec: dict, product: str) -> dict:
        mine = [row for row in rows if row["variant"] is spec]
        return {
            "sku": variant_sku(
                spec["gpu_model"], spec["vram_gb"], spec["form_factor"], spec["high_frequency"]
            ),
            "product_id": product,
            **spec,
            "prices": [entry(row) for row in mine if row["tier"] != "gpu-exclusive"],
            "gpu_exclusive_addon_prices": [
                entry(row) for row in mine if row["tier"] == "gpu-exclusive"
            ],
            "queue_bid_unit_prices": [],
        }

    return {
        "stripe_mode": "live",
        "gpu_variants": [variant(FOUR_090, "prod_pub_4090"), variant(A100, "prod_pub_a100")],
        "service_tier_catalog": {"catalog_version": "service-tiers-v1:test", "prices": rows},
        "gpu_exclusive_price_rows": 1,
    }


def _write_catalog(tmp_path: Path) -> Path:
    path = tmp_path / "stripe_catalog.json"
    path.write_text(json.dumps(_catalog(), indent=2) + "\n")
    return path


def _variant(manifest: dict, spec: dict) -> dict:
    return next(v for v in manifest["gpu_variants"] if v["gpu_model"] == spec["gpu_model"])


class _NoStripe(ModuleType):
    """Stands where the Stripe SDK would be; any use of it fails the test."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"a dry run touched stripe.{name}")


class _FakeStripe(ModuleType):
    """An in-memory Stripe SDK: enough of Products, Prices and meters to seed."""

    def __init__(self) -> None:
        super().__init__("stripe")
        self.api_key: str | None = None
        self.products: list[SimpleNamespace] = []
        self.prices: list[SimpleNamespace] = []
        self.meters: list[SimpleNamespace] = []
        self.Product = SimpleNamespace(
            list=self._product_list, create=self._product_create, modify=self._ignore
        )
        self.Price = SimpleNamespace(
            list=self._price_list, create=self._price_create, modify=self._ignore
        )
        self.billing = SimpleNamespace(
            Meter=SimpleNamespace(list=self._meter_list, create=self._meter_create)
        )

    @staticmethod
    def _ignore(*_args: Any, **_kwargs: Any) -> None:
        return None

    def _product_list(self, **_params: Any) -> SimpleNamespace:
        return SimpleNamespace(data=list(self.products), has_more=False)

    def _product_create(self, **fields: Any) -> SimpleNamespace:
        product = SimpleNamespace(id=f"prod_fake_{len(self.products)}", **fields)
        self.products.append(product)
        return product

    def _price_list(self, lookup_keys: list[str], limit: int = 1) -> SimpleNamespace:
        return SimpleNamespace(data=[p for p in self.prices if p.lookup_key in lookup_keys][:limit])

    def _price_create(self, **fields: Any) -> SimpleNamespace:
        fields.pop("transfer_lookup_key", None)
        price = SimpleNamespace(id=f"price_fake_{len(self.prices)}", **fields)
        self.prices.append(price)
        return price

    def _meter_list(self, **_params: Any) -> SimpleNamespace:
        return SimpleNamespace(data=list(self.meters))

    def _meter_create(self, **fields: Any) -> SimpleNamespace:
        meter = SimpleNamespace(id=f"mtr_fake_{len(self.meters)}", **fields)
        self.meters.append(meter)
        return meter


def test_the_seed_script_imports():
    module = _load_script()
    assert callable(module.main)


def test_a_dry_run_plans_the_published_standard_prices_without_stripe(
    seed, tmp_path, monkeypatch, capsys
):
    catalog_path = _write_catalog(tmp_path)
    published = catalog_path.read_bytes()
    for name in ("XCELSIOR_STRIPE_SECRET_KEY", "XCELSIOR_STRIPE_SANDBOX_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(sys.modules, "stripe", _NoStripe("stripe"))

    assert seed.main(["--dry-run", "--catalog", str(catalog_path)]) == 0
    assert "2 GPU variants, 3 standard-tier Prices" in capsys.readouterr().out
    assert catalog_path.read_bytes() == published
    assert sorted(p.name for p in tmp_path.iterdir()) == ["stripe_catalog.json"]

    plan_path = tmp_path / "plan.json"
    assert (
        seed.main(["--dry-run", "--catalog", str(catalog_path), "--manifest-out", str(plan_path)])
        == 0
    )
    assert catalog_path.read_bytes() == published
    plan = json.loads(plan_path.read_text())
    standard = {
        entry["lookup_key"]: entry["rate_cad_per_hr"]
        for variant in plan["gpu_variants"]
        for entry in variant["prices"]
        if entry["tier"] == "standard"
    }
    assert standard == {key: float(cents) / 100 for key, cents in STANDARD.items()}
    four_090 = _variant(plan, FOUR_090)
    assert [e["price_id"] for e in four_090["prices"] if e["tier"] == "premium"] == ["price_pub_3"]
    assert [e["price_id"] for e in four_090["gpu_exclusive_addon_prices"]] == ["price_pub_4"]
    assert plan["service_tier_catalog"] == _catalog()["service_tier_catalog"]
    meters = {plan[key]["event_name"] for key in ("gpu_meter", "meter_serverless")}
    meters.add(plan["meter_volume_storage"]["event_name"])
    assert meters == set(stripe_meters.METER_VALUE_KEYS)

    assert (
        seed.main(
            ["--dry-run", "--catalog", str(catalog_path), "--manifest-out", str(catalog_path)]
        )
        == 2
    ), "a dry run must not overwrite the rate card with placeholder IDs"
    assert catalog_path.read_bytes() == published


def test_an_apply_seeds_meters_and_standard_prices_and_keeps_the_tier_catalog(
    seed, tmp_path, monkeypatch
):
    catalog_path = _write_catalog(tmp_path)
    published = catalog_path.read_bytes()
    fake = _FakeStripe()
    monkeypatch.setitem(sys.modules, "stripe", fake)
    # Never read the checkout's .env: its keys are real.
    monkeypatch.setattr(seed, "_load_dotenv", lambda: None)
    monkeypatch.setattr(seed.time, "sleep", lambda _seconds: None)
    monkeypatch.delenv("XCELSIOR_STRIPE_SECRET_KEY", raising=False)
    monkeypatch.setenv("XCELSIOR_STRIPE_SANDBOX_SECRET_KEY", "sk_test_in_memory_only")

    base = ["--apply", "--mode", "sandbox", "--catalog", str(catalog_path)]
    assert seed.main(base) == 2, "a sandbox run must not overwrite the live catalog"
    assert catalog_path.read_bytes() == published
    assert not (fake.products or fake.prices or fake.meters)

    out = tmp_path / "sandbox_catalog.json"
    assert seed.main([*base, "--manifest-out", str(out)]) == 0
    assert catalog_path.read_bytes() == published

    meters = {meter.event_name: meter for meter in fake.meters}
    assert set(meters) == set(stripe_meters.METER_VALUE_KEYS)
    for event_name, meter in meters.items():
        assert meter.customer_mapping["event_payload_key"] == stripe_meters.CUSTOMER_KEY
        assert (
            meter.value_settings["event_payload_key"] == stripe_meters.METER_VALUE_KEYS[event_name]
        )

    gpu_prices = [p for p in fake.prices if "gpu_model" in p.metadata]
    assert {p.lookup_key: p.unit_amount_decimal for p in gpu_prices} == STANDARD
    assert {p.metadata["tier"] for p in gpu_prices} == {"standard"}
    gpu_meter = meters[stripe_meters.EVENT_GPU_HOUR].id
    assert {p.recurring["meter"] for p in gpu_prices} == {gpu_meter}

    written = json.loads(out.read_text())
    assert written["stripe_mode"] == "sandbox"
    assert written["service_tier_catalog"] == _catalog()["service_tier_catalog"]
    four_090 = _variant(written, FOUR_090)
    assert four_090["product_id"].startswith("prod_fake_")
    by_tier: dict[str, set[str]] = {}
    for entry in four_090["prices"]:
        by_tier.setdefault(entry["tier"], set()).add(entry["price_id"])
    assert by_tier["premium"] == {"price_pub_3"}
    assert all(pid.startswith("price_fake_") for pid in by_tier["standard"])
    assert len(by_tier["standard"]) == 2

    counts = (len(fake.products), len(fake.prices), len(fake.meters))
    assert seed.main([*base, "--manifest-out", str(out)]) == 0
    assert (len(fake.products), len(fake.prices), len(fake.meters)) == counts, "re-run safe"


def test_the_storage_and_token_prices_follow_the_rates_volumes_and_serverless_charge(
    tmp_path, monkeypatch
):
    # Rates no copy in the script would hold, set where they are decided. The
    # script is loaded afresh so it reads them the way a real run does.
    monkeypatch.setattr(volumes, "VOLUME_PRICE_PER_GB_MONTH_CAD", 0.0417)
    monkeypatch.setattr(metering, "INPUT_TOKEN_PRICE_CAD_PER_M", 0.37)
    monkeypatch.setattr(metering, "OUTPUT_TOKEN_PRICE_CAD_PER_M", 1.11)
    seed = _load_script()
    catalog_path = _write_catalog(tmp_path)
    fake = _FakeStripe()
    monkeypatch.setitem(sys.modules, "stripe", fake)
    monkeypatch.setattr(seed, "_load_dotenv", lambda: None)
    monkeypatch.setattr(seed.time, "sleep", lambda _seconds: None)
    monkeypatch.setenv("XCELSIOR_STRIPE_SANDBOX_SECRET_KEY", "sk_test_in_memory_only")
    out = tmp_path / "sandbox_catalog.json"
    run = ["--apply", "--mode", "sandbox", "--catalog", str(catalog_path)]
    run += ["--manifest-out", str(out)]

    assert seed.main(run) == 0
    sent = {p.lookup_key: p for p in fake.prices if p.lookup_key.startswith("xc-xcelsior-")}
    storage = sent["xc-xcelsior-persistent-storage-gb-month"]
    assert (storage.unit_amount_decimal, storage.metadata) == (
        "4.17",
        {"rate_cad_per_gb_month": "0.0417"},
    )
    assert sent["xc-xcelsior-serverless-input-tokens-per-million"].unit_amount_decimal == "37"
    assert sent["xc-xcelsior-serverless-output-tokens-per-million"].unit_amount_decimal == "111"
    services = {s["sku"]: s for s in json.loads(out.read_text())["platform_services"]}
    assert "$0.0417 CAD per GB" in services["xcelsior-persistent-storage"]["description"]

    # A re-run finds the Prices and still records them in the catalog.
    assert seed.main(run) == 0
    services = {s["sku"]: s for s in json.loads(out.read_text())["platform_services"]}
    assert services["xcelsior-persistent-storage"]["prices"] == [
        {"price_id": storage.id, "lookup_key": storage.lookup_key}
    ]
