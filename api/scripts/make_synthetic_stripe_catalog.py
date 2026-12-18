#!/usr/bin/env python3
"""Write the synthetic Stripe catalog that hosted CI tests against.

``billing/stripe_catalog.json`` is an export of live Stripe configuration. Git
does not track it (it was scrubbed from history on 2026-11-11), so a checkout,
and hosted CI with it, has none. The suite still reads one: the meters, the
wallet credits Product and the platform service Products. This script writes a
stand-in with the same shape and nothing taken from Stripe, to
``tests/fixtures/stripe_catalog.synthetic.json``.

It never reads the live export and never contacts Stripe:

* The meters, wallet and platform Products are what ``seed_stripe_products.py``
  plans in a dry run.
* It holds no GPU Product and no compute rate: every rate is the daily price
  book's (decision D3), and the test session publishes its own book
  (``tests/_rate_card.py``).
* Every id reads ``price_synthetic_…``, ``prod_synthetic_…`` or
  ``mtr_synthetic_…``, every Price is test mode, and the catalog says
  ``"stripe_mode": "synthetic"``.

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
from pathlib import Path
from types import ModuleType
from typing import Any

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent.parent if _HERE.parent.name == "api" else _HERE.parent
for _pkg in ("api", "workers", "core", "billing", "hosts", ""):
    _p = str(ROOT / _pkg) if _pkg else str(ROOT)
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUTPUT = ROOT / "tests/fixtures/stripe_catalog.synthetic.json"

STRIPE_MODE = "synthetic"
ID_PREFIXES = ("price_synthetic_", "prod_synthetic_", "mtr_synthetic_")
# Fixed, so the output is the same on every run: no clock, no randomness.
GENERATED_AT = "2000-01-01T00:00:00Z"


#: Every key the code reads from a Stripe catalog, as dotted paths; ``[]``
#: steps into each element of a list. The synthetic catalog must carry each one
#: on every element, and so must the real export (or the list is wrong).
#: Readers: ``seed_stripe_products``, ``stripe_catalog`` (platform Products on
#: invoice lines) and ``stripe_connect`` (wallet Product on deposits).
REQUIRED_KEY_PATHS = (
    "stripe_mode",
    "gpu_meter.event_name",
    "gpu_meter.id",
    "wallet_product.sku",
    "wallet_product.product_id",
    "platform_services[].sku",
    "platform_services[].product_id",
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
    seed = _load_script("seed_stripe_products")
    planned: dict[str, Any] = {}
    with contextlib.redirect_stdout(io.StringIO()):
        seed._ensure_gpu_meter(None, True, planned)
        seed._ensure_wallet_product(None, True, planned)
        seed._seed_platform_services(None, True, planned)
    planned = _synthetic_ids(planned)
    manifest: dict[str, Any] = {
        "generated_at": GENERATED_AT,
        "stripe_mode": STRIPE_MODE,
        **{
            key: planned[key]
            for key in (
                "gpu_meter",
                "wallet_product",
                "platform_services",
                "meter_serverless",
                "meter_volume_storage",
            )
        },
    }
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
