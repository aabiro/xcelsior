"""The Stripe seed script imports, and seeds no compute rate.

`api/scripts/seed_stripe_products.py` imported `_GPU_PRICING_BASE` from `db`
long after that table was deleted, so it failed on import and nobody could
re-seed a Stripe account or recreate a meter. It then seeded a Product and
Prices for every GPU variant from the imported rate snapshot. Decision D3 of
the definitive billing rules makes the daily price book the only rate source:
Stripe takes payments and quantity-only meters, so the script seeds the meters,
the wallet credits Product and the platform service Products, and no GPU
Product or Price.

These tests import the script itself, so a stale import fails the suite. A dry
run must need no Stripe key, make no Stripe call and write nothing it was not
asked to. An apply, here against an in-memory stand-in for the Stripe SDK,
creates each meter with the keys `stripe_meters` names, creates nothing for a
GPU, drops the compute sections an older catalog carried and keeps every key
the run does not own. The storage and token Prices follow the rates volumes and
the serverless meter charge: change those and the seed follows.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

import billing_terms
import stripe_meters
from serverless import metering

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "api/scripts/seed_stripe_products.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("seed_stripe_products_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def seed() -> ModuleType:
    return _load_script()


#: A key the run does not own, which it must keep.
UNOWNED = {"dashboard_branding": {"icon_file_id": "file_test_only"}}


def _catalog() -> dict:
    """An older live catalog: the compute sections the import and seed used to write."""
    return {
        "stripe_mode": "live",
        **UNOWNED,
        "base_variants": 1,
        "products": 2,
        "price_rows": 1,
        "gpu_variants": [{"sku": "xcelsior:rtx-4090:24:pcie:hf0", "product_id": "prod_old"}],
        "service_tier_catalog": {"catalog_version": "rate-quote-v1:test", "prices": []},
    }


def _write_catalog(tmp_path: Path) -> Path:
    path = tmp_path / "stripe_catalog.json"
    path.write_text(json.dumps(_catalog(), indent=2) + "\n")
    return path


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


def test_a_dry_run_plans_meters_and_platform_products_and_no_gpu_rate_without_stripe(
    seed, tmp_path, monkeypatch, capsys
):
    catalog_path = _write_catalog(tmp_path)
    published = catalog_path.read_bytes()
    for name in ("XCELSIOR_STRIPE_SECRET_KEY", "XCELSIOR_STRIPE_SANDBOX_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(sys.modules, "stripe", _NoStripe("stripe"))

    assert seed.main(["--dry-run", "--catalog", str(catalog_path)]) == 0
    assert "none are seeded" in capsys.readouterr().out
    assert catalog_path.read_bytes() == published
    assert sorted(p.name for p in tmp_path.iterdir()) == ["stripe_catalog.json"]

    plan_path = tmp_path / "plan.json"
    assert (
        seed.main(["--dry-run", "--catalog", str(catalog_path), "--manifest-out", str(plan_path)])
        == 0
    )
    assert catalog_path.read_bytes() == published
    plan = json.loads(plan_path.read_text())
    assert not set(seed.COMPUTE_KEYS) & set(plan)
    assert plan["dashboard_branding"] == UNOWNED["dashboard_branding"]
    meters = {plan[key]["event_name"] for key in ("gpu_meter", "meter_serverless")}
    meters.add(plan["meter_volume_storage"]["event_name"])
    assert meters == set(stripe_meters.METER_VALUE_KEYS)

    # A first catalog needs nothing to merge into.
    fresh = tmp_path / "fresh.json"
    assert (
        seed.main(
            ["--dry-run", "--catalog", str(tmp_path / "none.json"), "--manifest-out", str(fresh)]
        )
        == 0
    )
    assert json.loads(fresh.read_text())["wallet_product"]["sku"] == "xcelsior-compute-credits"

    assert (
        seed.main(
            ["--dry-run", "--catalog", str(catalog_path), "--manifest-out", str(catalog_path)]
        )
        == 2
    ), "a dry run must not overwrite the catalog with placeholder IDs"
    assert catalog_path.read_bytes() == published


def test_an_apply_seeds_meters_and_platform_products_and_nothing_for_a_gpu(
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

    # Stripe holds no compute rate: no GPU Product, and no Price on the GPU meter.
    assert not [p for p in fake.products if "gpu_model" in (p.metadata or {})]
    gpu_meter = meters[stripe_meters.EVENT_GPU_HOUR].id
    assert not [
        p for p in fake.prices if (getattr(p, "recurring", None) or {}).get("meter") == gpu_meter
    ]
    assert not [p for p in fake.prices if "gpu_model" in (p.metadata or {})]

    written = json.loads(out.read_text())
    assert written["stripe_mode"] == "sandbox"
    assert not set(seed.COMPUTE_KEYS) & set(written)
    assert written["dashboard_branding"] == UNOWNED["dashboard_branding"]

    counts = (len(fake.products), len(fake.prices), len(fake.meters))
    assert seed.main([*base, "--manifest-out", str(out)]) == 0
    assert (len(fake.products), len(fake.prices), len(fake.meters)) == counts, "re-run safe"


def test_the_storage_and_token_prices_follow_the_rates_volumes_and_serverless_charge(
    tmp_path, monkeypatch
):
    # Rates no copy in the script would hold, set where they are decided: the
    # volume rate in the written copy of the pricing config in force, the token
    # prices in metering. The script is loaded afresh so it reads them the way a
    # real run does.
    in_force = billing_terms.load_in_force_copy()
    written = replace(in_force, terms=replace(in_force.terms, volume_storage_rate_micros=41_700))
    monkeypatch.setattr(billing_terms, "load_in_force_copy", lambda *args, **kwargs: written)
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
