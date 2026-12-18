"""GPU rates read from the live price book.

Every amount here is a GPU type's Standard rate in the live book
(``billing/price_book.py``), read through ``rate_quote.gpu_rate`` and
``rate_quote.live_rates``, the readers a launch quote uses. Nothing in this
module derives a price from a multiplier or a static table: a GPU or variant
the live book does not price has no rate.

Free-text names resolve to one variant the same way a launch quote does
(``rate_quote.gpu_rate``): the requested VRAM and form factor when given,
otherwise the smallest VRAM, then the standard-frequency pairing, then form
factor.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from control_plane.contracts import LAUNCH_PRICING_MODES
from money import CURRENCY, micros_to_cad

log = logging.getLogger("xcelsior.pricing_reference")

#: The modes the reference prices are the modes a launch may name.
PRICING_MODES = LAUNCH_PRICING_MODES

_VRAM_RE = re.compile(r"\b(\d{1,3})\s*GB\b", re.IGNORECASE)
_FORM_FACTOR_RE = re.compile(r"\b(SXM\d?|PCIe|OAM)\b", re.IGNORECASE)


def parse_gpu_name(raw: str) -> tuple[str, int | None, str | None]:
    """Split a free-text GPU name into (canonical model, VRAM GB, form factor).

    ``"NVIDIA A100 80GB SXM"`` -> ``("A100", 80, "SXM")``;
    ``"rtx 4090"`` -> ``("RTX 4090", None, None)``. The model is canonical only
    when the catalogue knows it; otherwise it is returned as given and has no
    Price.
    """
    from host_metadata import normalize_gpu_model

    text = str(raw or "")
    vram = _VRAM_RE.search(text)
    form = _FORM_FACTOR_RE.search(text)
    model = normalize_gpu_model(" ".join(_FORM_FACTOR_RE.sub(" ", _VRAM_RE.sub(" ", text)).split()))
    form_factor = None
    if form:
        token = form.group(1).upper()
        form_factor = "PCIe" if token == "PCIE" else ("OAM" if token == "OAM" else "SXM")
    return model, (int(vram.group(1)) if vram else None), form_factor


def get_rate(
    gpu_model: str,
    pricing_mode: str = "on_demand",
    *,
    vram_gb: int | None = None,
) -> float:
    """Today's rate per GPU-hour in CAD, or 0.0 when the live book has none."""
    from rate_quote import RateUnavailable, gpu_rate

    model, parsed_vram, form_factor = parse_gpu_name(gpu_model)
    if not model:
        return 0.0
    try:
        rate = gpu_rate(
            model,
            pricing_mode,
            vram_gb=vram_gb if vram_gb is not None else parsed_vram,
            form_factor=form_factor,
        )
    except RateUnavailable:
        return 0.0
    except Exception as exc:
        log.warning("price book lookup failed for %s/%s: %s", model, pricing_mode, exc)
        return 0.0
    return micros_to_cad(rate["unit_amount_micros"])


def quote_gpu(
    gpu_name: str,
    pricing_mode: str = "on_demand",
    *,
    num_gpus: int = 1,
) -> dict[str, Any]:
    """The launch quote (``rate_quote.quote_rate``) for a free-text GPU name.

    Raises ``RateUnavailable`` when the live book does not price the GPU, the
    requested VRAM or form factor, or the mode.
    """
    from rate_quote import quote_rate

    model, vram_gb, form_factor = parse_gpu_name(gpu_name)
    return quote_rate(
        model, pricing_mode, num_gpus=num_gpus, vram_gb=vram_gb, form_factor=form_factor
    )


def estimate_job_cost(
    gpu_model: str,
    duration_hours: float,
    *,
    pricing_mode: str = "on_demand",
    num_gpus: int = 1,
) -> dict[str, Any]:
    """What ``duration_hours`` of a GPU costs at today's rate.

    The rate is the quote a launch is charged (``quote_gpu``) and the total uses
    the metering rounding (``usage_charge_micros``), so an estimate and the
    eventual usage charge agree. Raises ``RateUnavailable`` for a GPU or mode
    the live book does not price; there is no stand-in rate.
    """
    from rate_quote import usage_charge_micros

    quote = quote_gpu(gpu_model, pricing_mode, num_gpus=num_gpus)
    cost_micros = usage_charge_micros(quote["total_rate_micros"], float(duration_hours) * 3600)
    return {
        "gpu_model": quote["gpu_model"],
        "vram_gb": quote["vram_gb"],
        "form_factor": quote["form_factor"],
        "pricing_mode": pricing_mode,
        "num_gpus": num_gpus,
        "duration_hours": duration_hours,
        "price_book_version": quote["price_book_version"],
        "rate_per_gpu_cad": micros_to_cad(quote["unit_amount_micros"]),
        "rate_cad_per_hour": micros_to_cad(quote["total_rate_micros"]),
        "gross_cost_cad": micros_to_cad(cost_micros),
        "currency": CURRENCY,
    }


def _cad(micros: int | None) -> float | None:
    return None if micros is None else micros_to_cad(micros)


def build_gpu_pricing_reference() -> dict[str, dict[str, Any]]:
    """Per-GPU rates for each model's default variant in the live book, cheapest first.

    Empty when no book is live or it is unreadable.
    """
    from rate_quote import live_rates

    try:
        rates = live_rates()
    except Exception as exc:
        log.warning("price book reference query failed: %s", exc)
        return {}
    # The default variant of a model is the one a launch naming only the model
    # gets (rate_quote.gpu_rate's order), not the cheapest.
    chosen: dict[str, dict[str, Any]] = {}
    for rate in sorted(
        rates,
        key=lambda r: (r["gpu_model"], r["vram_gb"], r["high_frequency"], r["form_factor"]),
    ):
        chosen.setdefault(str(rate["gpu_model"]), rate)
    pricing = {
        model: {
            "vram_gb": rate["vram_gb"],
            "form_factor": rate["form_factor"],
            "high_frequency": rate["high_frequency"],
            "base_rate_cad": _cad(rate["unit_amount_micros"]),
        }
        for model, rate in chosen.items()
    }
    return dict(sorted(pricing.items(), key=lambda kv: (kv[1]["base_rate_cad"], kv[0])))


def build_reference_list(pricing: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Flat list shape consumed by ``frontend/src/lib/api.ts``."""
    data = pricing if pricing is not None else build_gpu_pricing_reference()
    out: list[dict[str, Any]] = []
    for model, rates in data.items():
        out.append(
            {
                "gpu_model": model,
                "vram_gb": rates.get("vram_gb"),
                "on_demand_cad": rates.get("base_rate_cad"),
            }
        )
    return out
