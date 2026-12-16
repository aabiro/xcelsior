"""The synthetic Stripe catalog carries every key the code reads from the real one.

Hosted CI has no ``billing/stripe_catalog.json`` (a gitignored export of live
Stripe configuration), so it tests against
``tests/fixtures/stripe_catalog.synthetic.json``, written by
``api/scripts/make_synthetic_stripe_catalog.py``. A stand-in that lacks a key
the code reads would let CI pass on code that fails on the real catalog, or
fail where the real catalog works. Three things keep them together:

* ``REQUIRED_KEY_PATHS`` in the generator names every key the code reads. The
  readers are run here over a catalog that records each key they touch, and a
  key they read that the list does not name fails. The synthetic catalog must
  carry every listed key, always.
* Where the real export is present (local runs), it must carry every listed key
  too, so the list cannot name a key the real catalog lacks, and the synthetic
  catalog must carry every key path the export has that the code could read.
  A key no tracked code names (one a deletion removed, still in an export taken
  before it) cannot be read; it is reported as a stale export, not as a key the
  synthetic catalog lacks.
* The committed fixture must be exactly what the generator writes, and must
  hold nothing that looks like a live Stripe identity.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from stripe_catalog import (
    build_invoice_line_items,
    enrich_invoice_lines_with_catalog,
    resolve_platform_product_id,
    resolve_product_id,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "api/scripts"
LIVE_EXPORT = ROOT / "billing/stripe_catalog.json"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generator = _load("make_synthetic_stripe_catalog")
SYNTHETIC: dict[str, Any] = json.loads(generator.OUTPUT.read_text())


def _live_export() -> dict[str, Any]:
    if not LIVE_EXPORT.exists():
        pytest.skip("the live Stripe export is deployment configuration; this checkout has none")
    return json.loads(LIVE_EXPORT.read_text())


# ── Recording what the readers read ───────────────────────────────────────────


class _Reads:
    def __init__(self) -> None:
        self.paths: set[str] = set()

    def wrap(self, value: Any, path: str) -> Any:
        if isinstance(value, dict):
            return _RecordingDict(value, path, self)
        if isinstance(value, list):
            return _RecordingList(value, path, self)
        return value


class _RecordingDict(dict):
    """A catalog object that notes the path of each key read from it."""

    def __init__(self, data: dict, path: str, reads: _Reads) -> None:
        super().__init__(data)
        self._path = path
        self._reads = reads

    def _read(self, key: Any) -> str:
        path = f"{self._path}.{key}" if self._path else str(key)
        self._reads.paths.add(path)
        return path

    def __getitem__(self, key: Any) -> Any:
        return self._reads.wrap(super().__getitem__(key), self._read(key))

    def get(self, key: Any, default: Any = None) -> Any:
        return self._reads.wrap(super().get(key, default), self._read(key))

    def __contains__(self, key: object) -> bool:
        self._read(key)
        return super().__contains__(key)

    def items(self):  # type: ignore[override]
        return [(key, self[key]) for key in super().keys()]

    def values(self):  # type: ignore[override]
        return [self[key] for key in super().keys()]


class _RecordingList(list):
    def __init__(self, data: list, path: str, reads: _Reads) -> None:
        super().__init__(data)
        self._path = f"{path}[]"
        self._reads = reads

    def __iter__(self):
        for item in super().__iter__():
            yield self._reads.wrap(item, self._path)

    def __getitem__(self, index: Any) -> Any:
        item = super().__getitem__(index)
        if isinstance(index, slice):
            return [self._reads.wrap(value, self._path) for value in item]
        return self._reads.wrap(item, self._path)


class _Cursor:
    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def execute(self, *_args: object, **_kwargs: object) -> _Cursor:
        return self

    def fetchone(self) -> None:
        return None


class _Connection:
    """Enough of psycopg for ``import_catalog`` to run without a database."""

    def cursor(self, **_kwargs: object) -> _Cursor:
        return _Cursor()


def _keys_the_readers_read(catalog: dict[str, Any]) -> set[str]:
    sync = _load("import_compute_catalog")
    export = _load("export_gpu_hardware_catalog")
    seed = _load("seed_stripe_products")
    reads = _Reads()

    def recorded() -> Any:
        return reads.wrap(copy.deepcopy(catalog), "")

    # The deploy importer, which the bootstrap and the session fixture run.
    sync.import_catalog(_Connection(), recorded()["service_tier_catalog"])
    sync.publish_catalog(recorded(), recorded()["service_tier_catalog"])
    export.hardware_catalog(recorded())
    seed._group_variants(recorded())
    manifest = recorded()
    for variant in catalog["gpu_variants"]:
        resolve_product_id(
            variant["gpu_model"],
            vram_gb=variant["vram_gb"],
            form_factor=variant["form_factor"],
            high_frequency=variant["high_frequency"],
            manifest=manifest,
        )
    for line_type in ("serverless", "storage", "wallet_deposit"):
        resolve_platform_product_id(line_type, manifest)
    lines = [
        {"line_type": "compute", "gpu_model": "RTX 4090", "subtotal_cad": 1.0},
        {"line_type": "serverless", "gpu_model": "RTX 4090", "subtotal_cad": 1.0},
        {"line_type": "storage", "subtotal_cad": 1.0},
    ]
    enrich_invoice_lines_with_catalog(lines, manifest=manifest)
    build_invoice_line_items(lines, manifest=manifest)
    return reads.paths


def _declared() -> set[str]:
    """Each required path and every path on the way to it."""
    declared: set[str] = set()
    for path in generator.REQUIRED_KEY_PATHS:
        steps = path.split(".")
        for end in range(1, len(steps) + 1):
            prefix = ".".join(steps[:end])
            declared |= {prefix, prefix.removesuffix("[]")}
    return declared


def _catalogs() -> list[Any]:
    return [
        pytest.param(lambda: SYNTHETIC, id="synthetic"),
        pytest.param(_live_export, id="live-export"),
    ]


@pytest.mark.parametrize("load", _catalogs())
def test_the_readers_read_only_keys_the_list_declares(load):
    undeclared = _keys_the_readers_read(load()) - _declared()
    assert not undeclared, (
        "The catalog readers read keys REQUIRED_KEY_PATHS does not name: "
        f"{sorted(undeclared)}. Add them to REQUIRED_KEY_PATHS in "
        "api/scripts/make_synthetic_stripe_catalog.py, make the generator write "
        "them if it does not, and regenerate the fixture."
    )


# ── The lists and the catalogs ────────────────────────────────────────────────


def test_the_synthetic_catalog_carries_every_key_the_code_reads():
    assert generator.missing_key_paths(SYNTHETIC) == []


def test_the_live_export_carries_every_key_the_list_requires():
    assert generator.missing_key_paths(_live_export()) == [], (
        "REQUIRED_KEY_PATHS names keys the live export does not have; the list "
        "describes the real catalog, so correct it (or the export)."
    )


#: Where code that could read a catalog lives: source files, less the migrations
#: (history) and the test that keeps deleted names deleted.
_CODE = ("*.py", "*.ts", "*.tsx", "*.js", "*.mjs", "*.cjs", "*.sh")
_NOT_READERS = (
    ":!api/migrations/versions/**",
    ":!tests/test_names_the_cutover_deleted_stay_deleted.py",
)


def _named_in_code(key: str) -> bool:
    found = subprocess.run(
        ["git", "grep", "-qIwF", "-e", key, "--", *_CODE, *_NOT_READERS],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    return found.returncode == 0


def _unread(paths: set[str]) -> set[str]:
    """The paths with a key that no tracked code names, so no code can read them."""
    keys = {step.removesuffix("[]") for path in paths for step in path.split(".")}
    unnamed = {key for key in keys if not _named_in_code(key)}
    return {
        path
        for path in paths
        if any(step.removesuffix("[]") in unnamed for step in path.split("."))
    }


def test_the_synthetic_catalog_has_every_key_path_the_live_export_has():
    absent = generator.key_paths(_live_export()) - generator.key_paths(SYNTHETIC)
    stale = _unread(absent)
    if stale:
        warnings.warn(
            "The live Stripe export is stale: it has keys no code reads any more, "
            f"{sorted(stale)}. Export the catalog again.",
            stacklevel=1,
        )
    absent -= stale
    assert not absent, (
        f"The live export has keys the synthetic catalog lacks: {sorted(absent)}. "
        "Make api/scripts/make_synthetic_stripe_catalog.py write them and regenerate."
    )


def test_the_committed_fixture_is_what_the_generator_writes():
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "make_synthetic_stripe_catalog.py"), "--check"],
        cwd=ROOT,
        env={k: v for k, v in os.environ.items() if k != "XCELSIOR_STRIPE_CATALOG"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_the_synthetic_catalog_has_the_public_hardware_list():
    export = _load("export_gpu_hardware_catalog")
    assert export.hardware_catalog(SYNTHETIC) == json.loads(
        (ROOT / "hosts/gpu_catalog.json").read_text()
    )


# ── Nothing live ──────────────────────────────────────────────────────────────

_ID_KEYS = {"id", "product", "product_id", "price_id", "meter"}
_SYNTHETIC_ID = re.compile(r"^(price|prod|mtr)_synthetic_[0-9a-f]{16}$")


def _ids(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in _ID_KEYS and isinstance(item, str):
                found.add(item)
            found |= _ids(item)
    elif isinstance(value, list):
        for item in value:
            found |= _ids(item)
    return found


def test_every_synthetic_id_says_it_is_synthetic():
    ids = _ids(SYNTHETIC)
    assert len(ids) > 100
    assert sorted(i for i in ids if not _SYNTHETIC_ID.match(i)) == []


def test_every_synthetic_price_is_test_mode():
    assert SYNTHETIC["stripe_mode"] == "synthetic"
    rows = SYNTHETIC["service_tier_catalog"]["prices"]
    assert {row["price"]["livemode"] for row in rows} == {False}


def test_the_synthetic_catalog_shares_no_id_with_the_live_export():
    assert _ids(SYNTHETIC).isdisjoint(_ids(_live_export()))
