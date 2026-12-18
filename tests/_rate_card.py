"""The rates the test session's price book is published at: invented, and plainly so.

Every customer launch is quoted its GPU type's rate in the live book, so the
suite publishes one before any test runs (``live_price_book`` in
``tests/conftest.py``). Its GPU types are the public hardware list
(``hosts/gpu_catalog.json``, each model at its smallest VRAM) and a few larger,
SXM and high-frequency variants that variant choice is tested against. The
rates are a formula of VRAM, not anyone's prices: 4 cents per GB, a per-model
offset of 0 to 9 cents, 20 cents more for SXM or OAM and 10 more for a
high-frequency CPU pairing. Tests take expected rates from here or from the
live book, never restate them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARDWARE = ROOT / "hosts/gpu_catalog.json"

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


def _rate_micros(model: str, vram_gb: int, form_factor: str, high_frequency: bool) -> int:
    cents = 4 * vram_gb + int(hashlib.sha256(model.encode()).hexdigest(), 16) % 10
    if form_factor != "PCIe":
        cents += 20
    if high_frequency:
        cents += 10
    return cents * 10_000


def _variants() -> tuple[tuple[str, int, str, bool, int], ...]:
    hardware: dict[str, int] = json.loads(HARDWARE.read_text())
    specs = [
        (model, vram, FORM_FACTORS.get(model, "PCIe"), False) for model, vram in hardware.items()
    ]
    for extra in EXTRA_VARIANTS:
        model, vram = extra[0], extra[1]
        if model not in hardware or vram < hardware[model]:
            raise ValueError(f"extra variant {extra} is not a larger size of a listed model")
        specs.append(extra)
    if len(set(specs)) != len(specs):
        raise ValueError("duplicate GPU variant")
    return tuple((*spec, _rate_micros(*spec)) for spec in sorted(specs))


#: ``(gpu_model, vram_gb, form_factor, high_frequency, rate_micros)`` per GPU
#: type, the shape ``tests._db_helpers.publish_test_rates`` publishes.
RATE_CARD = _variants()

#: Every GPU model the session book prices.
MODELS = tuple(sorted({row[0] for row in RATE_CARD}))


def standard_rate(
    gpu_model: str,
    *,
    vram_gb: int | None = None,
    min_vram_gb: float | None = None,
    form_factor: str | None = None,
) -> tuple[int, dict]:
    """``(rate_micros, variant)`` of the variant a quote picks for these filters.

    The smallest VRAM, then standard frequency, then form factor, as
    ``rate_quote.gpu_rate`` orders them.
    """
    rows = [
        row
        for row in RATE_CARD
        if row[0] == gpu_model
        and (vram_gb is None or row[1] == vram_gb)
        and (min_vram_gb is None or row[1] >= min_vram_gb)
        and (form_factor is None or row[2] == form_factor)
    ]
    if not rows:
        raise KeyError(f"the test rate card has no {gpu_model} variant for these filters")
    model, vram, ff, hf, micros = min(rows, key=lambda row: (row[1], row[3], row[2]))
    return micros, {"gpu_model": model, "vram_gb": vram, "form_factor": ff, "high_frequency": hf}
