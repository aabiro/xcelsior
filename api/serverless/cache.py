# Xcelsior — model weight caches for serverless endpoints

from __future__ import annotations

import hashlib
import logging
import os
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from serverless.repo import ServerlessRepo

log = logging.getLogger("xcelsior.serverless.cache")

_CACHE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
MODEL_CACHE_SIZE_GB = 50


def cache_volume_name(model_ref: str, revision: str, region: str) -> str:
    safe_model = _CACHE_NAME_RE.sub("--", model_ref.replace("/", "--"))[:80]
    safe_rev = _CACHE_NAME_RE.sub("-", revision)[:32]
    suffix = f"-{region}" if region else ""
    return f"slvr-cache-{safe_model}-{safe_rev}{suffix}"[:120]


def host_model_cache_key(owner_id: str, model_ref: str, revision: str) -> str:
    """The agent's name for one owner's host-local copy of one model.

    Agents from 2.5.1 keep a managed engine's model cache on the host, in a
    Docker volume named after this key (workers/worker_nvme_cache.py, whose
    pattern this matches). The owner part is a hash, never a cleaned-up id: two
    ids that clean up alike would share one copy across tenants.
    """
    owner = "o" + hashlib.sha256(str(owner_id).encode()).hexdigest()[:20]
    model = _CACHE_NAME_RE.sub("-", str(model_ref).replace("/", "--")).strip("-._")[:120]
    rev = _CACHE_NAME_RE.sub("-", str(revision or "main")).strip("-._")[:32]
    key = f"{owner}/{model or 'model'}-{rev or 'main'}"
    return re.sub(r"\.{2,}", ".", key)


def keeps_model_cache_on_host(mode: object, managed_engine: object) -> bool:
    """Whether an endpoint's model cache lives on the host that runs it.

    A managed vLLM endpoint's does: every host runs agent 2.5.1 or later
    (2026-12-08), which keeps that cache in a Docker volume per owner and model
    (``host_model_cache_key``). Such an endpoint gets no NFS cache volume and is
    quoted no cache storage. Every other endpoint with a model (a custom image,
    the TGI and SGLang presets) still keeps ``HF_HOME`` on its NFS cache volume
    at ``/xcelsior-cache``: the agent makes a host copy only for the managed
    engine, whose image it runs the ownership change in.
    """
    engine = str(managed_engine or "vllm").strip().lower() or "vllm"
    return str(mode or "").strip().lower() == "preset" and engine == "vllm"


def needs_nfs_model_cache(*, mode: object, managed_engine: object, model_ref: object) -> bool:
    """Whether creating this endpoint makes (and bills) an NFS cache volume."""
    return bool(str(model_ref or "").strip()) and not keeps_model_cache_on_host(
        mode, managed_engine
    )


def resolve_cache_volume(
    repo: ServerlessRepo,
    owner_id: str,
    model_ref: str,
    revision: str,
    region: str,
    *,
    size_gb: int = MODEL_CACHE_SIZE_GB,
) -> str | None:
    """
    Find or provision an NFS weight-cache volume for (model_ref, revision, region).
    Returns volume_id or None if volumes subsystem unavailable.
    """
    if not model_ref:
        return None
    name = cache_volume_name(model_ref, revision, region)
    try:
        from volumes import get_volume_engine

        ve = get_volume_engine()
        existing = ve.list_volumes(owner_id)
        for vol in existing:
            if vol.get("name") == name and vol.get("status") not in ("deleted", "deleting"):
                return str(vol["volume_id"])
        created = ve.create_volume(
            owner_id=owner_id,
            name=name,
            size_gb=size_gb,
            region=region,
            storage_type="nfs",
            platform_cache=True,
        )
        return str(created.get("volume_id") or "")
    except Exception as e:
        log.warning("Cache volume resolve failed for %s: %s", name, e)
        return None


def attach_cache_to_endpoint_spec(spec, volume_id: str | None) -> None:
    if volume_id:
        spec.cache_volume_id = volume_id


def cache_replicate_regions() -> list[str]:
    raw = os.environ.get("XCELSIOR_SERVERLESS_CACHE_REPLICATE_REGIONS", "")
    return [r.strip() for r in raw.split(",") if r.strip()]


def _cache_regions(primary_region: str) -> list[str]:
    return list(dict.fromkeys([primary_region, *cache_replicate_regions()]))


def estimate_model_cache_storage(primary_region: str) -> dict[str, int | bool]:
    """Quote the size and recurring storage rate of any new model caches."""
    from money import cad_to_micros
    from volumes import VOLUME_PRICE_PER_GB_MONTH_CAD

    return {
        "volume_size_gb": MODEL_CACHE_SIZE_GB,
        "max_new_volumes": len(_cache_regions(primary_region)),
        "monthly_micros_per_volume": cad_to_micros(VOLUME_PRICE_PER_GB_MONTH_CAD)
        * MODEL_CACHE_SIZE_GB,
        "prorated": True,
        "billed_until_deleted": True,
    }


def replicate_cache_volumes(
    repo: ServerlessRepo,
    owner_id: str,
    model_ref: str,
    revision: str,
    primary_region: str,
    *,
    size_gb: int = MODEL_CACHE_SIZE_GB,
) -> dict[str, str | None]:
    """
    Provision NFS weight-cache volumes in the primary region plus configured peers.

    Returns {region: volume_id} for all regions touched (primary included).
    """
    out: dict[str, str | None] = {}
    for region in _cache_regions(primary_region):
        out[region] = resolve_cache_volume(
            repo,
            owner_id,
            model_ref,
            revision,
            region,
            size_gb=size_gb,
        )
    return out
