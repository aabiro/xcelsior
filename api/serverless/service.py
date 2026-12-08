# Xcelsior — Serverless inference service layer

from __future__ import annotations

import contextvars
import logging
import math
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

from serverless.autoscaler import (
    DRAIN_GRACE_SEC,
    SCALE_DOWN_COOLDOWN_SEC,
    AutoscalerInput,
    compute_desired_workers,
    scale_down_cooldown_active,
    workers_to_mark_draining,
    workers_to_reap,
)
from serverless.billing_authority import remaining_endpoint_budget_micros
from serverless.cache import (
    attach_cache_to_endpoint_spec,
    host_model_cache_key,
    needs_nfs_model_cache,
    replicate_cache_volumes,
)
from serverless.github_deploy import GitHubSourceError, apply_github_source
from serverless.dispatcher import ServerlessDispatcher
from serverless.metering import (
    pricing_for_endpoint,
    token_cost_metadata,
)
from serverless.repo import (
    ENDPOINT_STATUS_ACTIVE,
    ENDPOINT_STATUS_ERROR,
    ENDPOINT_STATUS_PROVISIONING,
    ENDPOINT_STATUS_SCALED_DOWN,
    EndpointCreate,
    JOB_STATUS_CANCELLED,
    JOB_STATUS_COMPLETED,
    JOB_STATUS_FAILED,
    JOB_STATUS_IN_PROGRESS,
    JOB_STATUS_QUEUED,
    ServerlessRepo,
    WORKER_STATE_BOOTING,
    WORKER_STATE_DRAINING,
    WORKER_STATE_ERROR,
    WORKER_STATE_IDLE,
    WORKER_STATE_READY,
    WORKER_STATE_TERMINATED,
)

log = logging.getLogger("xcelsior.serverless.service")

_QUEUE_DEPTH_HISTORY: dict[str, list[tuple[float, int]]] = {}
_QUEUE_HISTORY_MAX = 20


def record_queue_depth_sample(endpoint_id: str, depth: int) -> list[tuple[float, int]]:
    """Public accessor for queue-depth history (capacity planner / APIs)."""
    return _record_queue_depth_sample(endpoint_id, depth)


def _record_queue_depth_sample(endpoint_id: str, depth: int) -> list[tuple[float, int]]:
    hist = _QUEUE_DEPTH_HISTORY.setdefault(endpoint_id, [])
    hist.append((time.time(), depth))
    if len(hist) > _QUEUE_HISTORY_MAX:
        del hist[: len(hist) - _QUEUE_HISTORY_MAX]
    return list(hist)


# Use the published upstream image. The former xcelsior/serverless-vllm
# reference was never published and every managed launch failed on pull.
DEFAULT_VLLM_IMAGE = "vllm/vllm-openai:v0.8.5"

# A host asked to pull an image is not asked again for this long: it has the
# image, or its pull is under way (the command itself lives 15 minutes).
PREPULL_REPEAT_AFTER_SEC = int(
    os.environ.get("XCELSIOR_SERVERLESS_PREPULL_REPEAT_AFTER_SEC", "600")
)

MANAGED_ENGINE_IMAGES: dict[str, str] = {
    "vllm": DEFAULT_VLLM_IMAGE,
    "tgi": "ghcr.io/huggingface/text-generation-inference:latest",
    "sglang": "lmsysorg/sglang:latest",
}
ALLOWED_MANAGED_ENGINES = frozenset(MANAGED_ENGINE_IMAGES.keys())


def _preset_image_for_engine(managed_engine: str) -> str:
    return MANAGED_ENGINE_IMAGES.get(managed_engine, DEFAULT_VLLM_IMAGE)


CACHE_MOUNT = "/xcelsior-cache"


def managed_runtime_env(*, has_cache_volume: bool) -> dict[str, str]:
    """Where a managed engine may write, for a container with no passwd entry.

    Job containers run as 1000:1000 on a read-only root, and the image has no
    user 1000, so ``getpass.getuser()`` raises and torch's compile cache cannot
    be named (vLLM then reports the model's architecture as "failed to be
    inspected"). ``/tmp`` is a noexec tmpfs, so Triton and Inductor, which load
    the kernels they compile, need their caches on the cache volume.

    ``has_cache_volume``: a cache is mounted at ``CACHE_MOUNT``, the host's copy
    (agent 2.5.1) or the NFS volume. Every managed vLLM worker has one.
    """
    root = f"{CACHE_MOUNT}/.runtime" if has_cache_volume else "/tmp/xcelsior-runtime"
    env = {
        "USER": "xcelsior",
        "LOGNAME": "xcelsior",
        "HOME": f"{root}/home",
        "XDG_CACHE_HOME": f"{root}/cache",
        "VLLM_CACHE_ROOT": f"{root}/vllm",
        "TORCHINDUCTOR_CACHE_DIR": f"{root}/torchinductor",
        "TRITON_CACHE_DIR": f"{root}/triton",
    }
    if has_cache_volume:
        env["HF_HOME"] = f"{CACHE_MOUNT}/huggingface"
        env["HF_HUB_CACHE"] = f"{CACHE_MOUNT}/huggingface/hub"
    # huggingface_hub's Xet downloads keep every chunk in a second cache (10 GB
    # by default) beside the files they make: the weights were written twice.
    env["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
    return env


def _preset_lmcache_env() -> dict[str, str]:
    """LMCache env for prefix reuse across requests (small-scale mesh)."""
    if os.environ.get("XCELSIOR_LMCACHE_ENABLED", "1").lower() not in ("1", "true", "yes"):
        return {}
    from serverless.prefix_routing import lmcache_remote_env

    env = {
        "LMCACHE_USE_EXPERIMENTAL": os.environ.get("XCELSIOR_LMCACHE_EXPERIMENTAL", "True"),
        "LMCACHE_LOCAL_CPU": os.environ.get("XCELSIOR_LMCACHE_LOCAL_CPU", "True"),
        "LMCACHE_MAX_LOCAL_CPU_SIZE": os.environ.get("XCELSIOR_LMCACHE_MAX_LOCAL_CPU_SIZE", "8"),
    }
    env.update(lmcache_remote_env())
    from serverless.mesh_pool import lmcache_mesh_env

    env.update(lmcache_mesh_env())
    return env


_FORCED_CONTENT_FORMAT = "--chat-template-content-format openai"


def _preset_startup_command(
    managed_engine: str,
    model_ref: str,
    lora_adapters: list[dict[str, str]] | None = None,
    *,
    launch_ref: str | None = None,
    http_port: int = 8080,
    model_revision: str = "main",
) -> str:
    launch = (launch_ref or model_ref).strip()
    if managed_engine == "tgi":
        return f"--model-id {launch}"
    if managed_engine == "sglang":
        return f"--model-path {launch} --port 8080"
    # vLLM: embedding/reranker presets need an explicit --task (and no chat
    # template); chat models keep the chat-tuned flags.
    from serverless.openai_proxy import model_task

    task = model_task(model_ref)
    bind = f"--host 0.0.0.0 --port {int(http_port)}"
    model_arg = f"--model {launch}"
    if model_revision != "main":
        model_arg += f" --revision {model_revision}"
    if task == "embed":
        return f"{model_arg} --task embed {bind}"
    if task == "rerank":
        return f"{model_arg} --task score {bind}"
    # No --chat-template-content-format: vLLM's default ("auto") reads what the
    # model's template expects. Forcing "openai" hands a template that takes
    # string content (Qwen3's) a list it renders as an empty message.
    cmd = f"{model_arg} --max-model-len 4096 --enable-prefix-caching {bind}"
    if lora_adapters:
        # vLLM multiplexes several LoRA adapters on one running engine;
        # requests select an adapter via the OpenAI "model" field, matching
        # one of these registered names.
        modules = " ".join(f"{a['name']}={a['source']}" for a in lora_adapters)
        cmd += f" --enable-lora --max-loras {len(lora_adapters)} --lora-modules {modules}"
    from serverless.speculative_gate import speculative_startup_flags

    spec_flags = speculative_startup_flags(model_ref) if model_revision == "main" else []
    if spec_flags:
        cmd += " " + " ".join(spec_flags)
    return cmd


# "8b", "1.5b", "70b" in a model name; not the "4b" of "4bit".
_PARAMS_RE = re.compile(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)b(?![a-z0-9])")
# Mixture of experts: "8x7b" holds 8 x 7B of weights.
_MOE_PARAMS_RE = re.compile(r"(?<![a-z0-9.])(\d+)x(\d+(?:\.\d+)?)b(?![a-z0-9])")
_FOUR_BIT_TAGS = ("awq", "gptq", "int4", "4bit", "4-bit", "nf4", "bnb")
_EIGHT_BIT_TAGS = ("fp8", "int8", "8bit", "8-bit", "w8a8")
# Qwen's published Qwen3-8B-AWQ shards at 4da05a8 total about 5.68 GiB.
# Reserve headroom for the managed engine's KV cache and CUDA.
#
# The two BAAI presets name no size, so they fell to the 8 GB a model of unknown
# size gets, and every 6 GB GPU was refused for them. Measured 2026-12-07 on an
# RTX 2060 with the managed command (vllm/vllm-openai:v0.8.5, --task embed /
# score, default 8192 tokens): idle 1.25 GB; peak 2.26 GB for each under 8
# concurrent requests of 8 inputs of ~8,000 tokens. 3 GB is that peak with
# headroom, and is the share of the card the engine is given.
_PRESET_VRAM_FLOORS_GB = {
    "qwen/qwen3-8b-awq": 8.0,
    "baai/bge-m3": 3.0,
    "baai/bge-reranker-v2-m3": 3.0,
}


def _catalog_vram_gb(gpu_model: str) -> float | None:
    """The largest VRAM the pricing catalog lists for *gpu_model*, or None."""
    try:
        from db import _get_pg_pool

        with _get_pg_pool().connection() as conn:
            row = conn.execute(
                "SELECT MAX(vram_gb) FROM gpu_pricing WHERE gpu_model = %s",
                (gpu_model.strip(),),
            ).fetchone()
    except Exception:
        log.warning("gpu catalog lookup failed for %s", gpu_model, exc_info=True)
        return None
    value = (list(row.values())[0] if isinstance(row, dict) else row[0]) if row else None
    return float(value) if value else None


@dataclass
class WalletPreflightError(Exception):
    message: str
    status_code: int = 402


class ServerlessService:
    def __init__(self, repo: ServerlessRepo | None = None):
        self.repo = repo or ServerlessRepo()
        self.dispatcher = ServerlessDispatcher(self.repo)
        self._managed_run_slots = threading.BoundedSemaphore(8)

    # ── Wallet / validation ───────────────────────────────────────────

    @staticmethod
    def wallet_preflight(customer_id: str) -> None:
        from billing import get_billing_engine

        if not customer_id:
            raise WalletPreflightError("Missing billing customer", 400)
        wallet = get_billing_engine().get_wallet(customer_id)
        if wallet.get("status") == "suspended":
            raise WalletPreflightError(
                "Wallet suspended — please add funds to resume service",
                402,
            )
        if wallet["balance_cad"] <= 0 and float(wallet.get("grace_until") or 0) < time.time():
            raise WalletPreflightError(
                "Insufficient wallet balance — please deposit credits",
                402,
            )

    @staticmethod
    def validate_endpoint_spec(spec: EndpointCreate) -> None:
        if spec.mode not in ("preset", "custom"):
            raise ValueError("mode must be 'preset' or 'custom'")
        if spec.mode == "preset" and not spec.model_ref:
            raise ValueError("model_ref is required for preset endpoints")
        if spec.mode == "preset" and spec.managed_engine not in ALLOWED_MANAGED_ENGINES:
            raise ValueError(
                f"managed_engine must be one of: {', '.join(sorted(ALLOWED_MANAGED_ENGINES))}"
            )
        if spec.model_revision != "main" and (
            spec.mode != "preset"
            or spec.managed_engine != "vllm"
            or spec.startup_command
            or spec.lora_adapters
            or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", spec.model_ref)
            or not re.fullmatch(r"[0-9a-f]{40}", spec.model_revision)
            or not re.fullmatch(r"vllm/vllm-openai@sha256:[0-9a-f]{64}", spec.image_ref)
        ):
            raise ValueError(
                "A pinned model requires a Hugging Face commit and a vLLM image digest "
                "with the managed startup command and no adapters"
            )
        if spec.mode == "custom" and not spec.image_ref:
            if (spec.source_type or "").strip().lower() != "github" or not (
                spec.source_ref or ""
            ).strip():
                raise ValueError("image_ref is required for custom endpoints")
        if spec.min_workers < 0 or spec.max_workers < spec.min_workers:
            raise ValueError("invalid min_workers / max_workers")
        if spec.scaling_policy_type not in ("queue_request_count", "queue_delay"):
            raise ValueError("scaling_policy_type must be queue_request_count or queue_delay")
        if spec.lora_adapters:
            if spec.mode != "preset" or spec.managed_engine != "vllm":
                raise ValueError("lora_adapters are only supported on preset vLLM endpoints")
            seen_names: set[str] = set()
            for adapter in spec.lora_adapters:
                name = str(adapter.get("name") or "").strip()
                source = str(adapter.get("source") or "").strip()
                if not name or not source:
                    raise ValueError(
                        "each lora adapter needs a 'name' and a 'source' (HF repo or path)"
                    )
                if not name.replace("-", "").replace("_", "").replace(".", "").isalnum():
                    raise ValueError(f"invalid lora adapter name: {name!r}")
                if name in seen_names:
                    raise ValueError(f"duplicate lora adapter name: {name!r}")
                seen_names.add(name)

    @staticmethod
    def estimate_vram_gb(model_ref: str) -> float:
        """GPU memory a preset needs: its weights at their precision, plus 20 %.

        Presets are served unquantized (bf16, 2 bytes a parameter) unless the
        model name says otherwise. This used to return 6 GB for any "8b" model,
        the 4-bit size, so Qwen3-8B (about 16 GB of bf16 weights) was placed on
        12 GB RTX 3060s where it could never load (2026-11-25).
        """
        m = model_ref.lower()
        if m in _PRESET_VRAM_FLOORS_GB:
            return _PRESET_VRAM_FLOORS_GB[m]
        moe = _MOE_PARAMS_RE.search(m)
        size = _PARAMS_RE.search(m)
        if moe:
            params_b = float(moe.group(1)) * float(moe.group(2))
        elif size:
            params_b = float(size.group(1))
        else:
            return 8.0
        if any(tag in m for tag in _FOUR_BIT_TAGS):
            bytes_per_param = 0.5
        elif any(tag in m for tag in _EIGHT_BIT_TAGS):
            bytes_per_param = 1.0
        else:
            bytes_per_param = 2.0
        return max(1.0, round(params_b * bytes_per_param * 1.2, 1))

    @staticmethod
    def _required_preset_vram_gb(model_ref: str, configured_vram_gb: float) -> float:
        if configured_vram_gb <= 0:
            return ServerlessService.estimate_vram_gb(model_ref)
        return max(configured_vram_gb, _PRESET_VRAM_FLOORS_GB.get(model_ref.lower(), 0.0))

    @staticmethod
    def check_gpu_fits(spec: EndpointCreate) -> None:
        """Refuse a preset whose GPU cannot hold the model.

        A worker on too small a GPU fails every boot, the reaper marks the
        endpoint `error`, and the user is told nothing about why. The GPU's
        memory comes from the pricing catalog; an unknown GPU is not refused
        here (placement still filters by VRAM).
        """
        if spec.mode != "preset" or not (spec.gpu_tier or "").strip():
            return
        need = ServerlessService._required_preset_vram_gb(spec.model_ref, spec.vram_required_gb)
        have_one = _catalog_vram_gb(spec.gpu_tier)
        if have_one is None:
            return
        have = have_one * max(1, int(spec.gpu_count or 1))
        if have < need:
            raise ValueError(
                f"{spec.model_ref} needs about {need:g} GB of GPU memory; "
                f"{max(1, int(spec.gpu_count or 1))}x {spec.gpu_tier} has {have:g} GB. "
                "Choose a GPU with more memory, more GPUs, or a quantized model."
            )

    # ── Endpoint lifecycle ────────────────────────────────────────────

    def create_endpoint(self, spec: EndpointCreate, *, emit_sse: bool = True) -> dict:
        from serverless.vanity import clean_endpoint_display_name

        spec.name = clean_endpoint_display_name(spec.name)
        self.validate_endpoint_spec(spec)
        self.wallet_preflight(spec.owner_id)

        if spec.mode == "preset" and not spec.image_ref:
            spec.image_ref = _preset_image_for_engine(spec.managed_engine)
        if spec.mode == "preset":
            spec.vram_required_gb = self._required_preset_vram_gb(
                spec.model_ref, spec.vram_required_gb
            )
        self.check_gpu_fits(spec)
        if spec.mode == "preset" and not spec.startup_command:
            from serverless.registry_models import ensure_preset_model_local

            launch_ref = spec.model_ref
            if spec.model_revision == "main":
                resolved = ensure_preset_model_local(spec.model_ref)
                launch_ref = resolved.launch_ref
                if resolved.local_path:
                    spec.env.setdefault("XCELSIOR_MODEL_HF_REF", spec.model_ref)
                    spec.env["XCELSIOR_MODEL_LOCAL_PATH"] = resolved.local_path
                    if resolved.registry_id:
                        spec.env["XCELSIOR_REGISTRY_MODEL_ID"] = resolved.registry_id
            spec.startup_command = _preset_startup_command(
                spec.managed_engine,
                spec.model_ref,
                spec.lora_adapters,
                launch_ref=launch_ref,
                http_port=spec.http_port,
                model_revision=spec.model_revision,
            )
        if spec.mode == "preset" and spec.managed_engine == "vllm":
            spec.env.setdefault("HF_HOME", "/xcelsior-cache/huggingface")
            spec.env.setdefault("HF_HUB_CACHE", "/xcelsior-cache/huggingface/hub")
            spec.env.update(_preset_lmcache_env())

        if spec.mode == "custom" and (spec.source_type or "").strip().lower() == "github":
            try:
                image, gh_env = apply_github_source(
                    mode=spec.mode,
                    image_ref=spec.image_ref,
                    source_type=spec.source_type,
                    source_ref=spec.source_ref,
                    source_ref_branch=spec.source_ref_branch,
                )
            except GitHubSourceError as exc:
                raise ValueError(str(exc)) from exc
            spec.image_ref = image
            spec.env.update(gh_env)

        # A managed vLLM engine's cache is made on the host that runs it (see
        # provision_worker); only other endpoints with a model get, and pay
        # for, an NFS cache volume.
        if needs_nfs_model_cache(
            mode=spec.mode, managed_engine=spec.managed_engine, model_ref=spec.model_ref
        ):
            cache_by_region = replicate_cache_volumes(
                self.repo,
                spec.owner_id,
                spec.model_ref,
                spec.model_revision,
                spec.region,
            )
            attach_cache_to_endpoint_spec(spec, cache_by_region.get(spec.region))
            peer_regions = [r for r, vid in cache_by_region.items() if r != spec.region and vid]
            if peer_regions:
                spec.env["XCELSIOR_CACHE_REPLICA_REGIONS"] = ",".join(peer_regions)

        ep = self.repo.create_endpoint(spec)
        if int(spec.min_workers) >= 1 and not ep.get("_idempotent_replay"):
            self.provision_worker(str(ep["endpoint_id"]))
            ep = self.repo.get_endpoint(str(ep["endpoint_id"])) or ep

        if emit_sse:
            self._broadcast("serverless_endpoint.created", ep)
        return ep

    def list_endpoints(self, owner_id: str) -> list[dict]:
        return self.repo.list_endpoints(owner_id)

    def get_endpoint(self, endpoint_id: str, *, owner_id: str | None = None) -> dict | None:
        return self.repo.get_endpoint(endpoint_id, owner_id=owner_id)

    def patch_endpoint(
        self,
        endpoint_id: str,
        owner_id: str,
        fields: dict[str, Any],
        *,
        emit_sse: bool = True,
    ) -> dict | None:
        before = self.repo.get_endpoint(endpoint_id, owner_id=owner_id)
        ep = self.repo.patch_endpoint(endpoint_id, owner_id, fields)
        worker_affecting = {
            "min_workers",
            "max_workers",
            "max_concurrency",
            "idle_timeout_sec",
            "scaling_policy_type",
            "scaling_policy_value",
            "queue_timeout_sec",
            "execution_mode",
        }
        if ep and before and worker_affecting.intersection(fields):
            try:
                self.reconcile_endpoint(endpoint_id)
                ep = self.repo.get_endpoint(endpoint_id, owner_id=owner_id) or ep
            except Exception as exc:
                log.warning("serverless patch reconcile failed endpoint=%s: %s", endpoint_id, exc)
        if ep and emit_sse:
            self._broadcast("serverless_endpoint.updated", {"endpoint_id": endpoint_id})
        return ep

    def delete_endpoint(self, endpoint_id: str, owner_id: str, *, emit_sse: bool = True) -> bool:
        ep = self.repo.get_endpoint(endpoint_id, owner_id=owner_id)
        if not ep:
            return False
        for w in self.repo.list_workers(endpoint_id):
            if w.get("state") != WORKER_STATE_TERMINATED:
                self.deprovision_worker(str(w["worker_id"]), charge=True)
        ok = self.repo.soft_delete_endpoint(endpoint_id, owner_id)
        if ok and emit_sse:
            self._broadcast("serverless_endpoint.deleted", {"endpoint_id": endpoint_id})
        return ok

    # ── Workers ───────────────────────────────────────────────────────

    def provision_worker(
        self,
        endpoint_id: str,
        *,
        billable: bool = True,
        warm_expires_at: float = 0,
    ) -> dict | None:
        ep = self.repo.get_endpoint(endpoint_id)
        if not ep:
            return None
        if billable:
            if remaining_endpoint_budget_micros(ep) == 0:
                return None
            self.wallet_preflight(str(ep["owner_id"]))

        image = str(ep.get("image_ref") or DEFAULT_VLLM_IMAGE)
        command = str(ep.get("startup_command") or "")
        preset = ep.get("mode") == "preset"
        managed_vllm = preset and ep.get("managed_engine") == "vllm"
        if managed_vllm:
            # Endpoints created before the flag was dropped still store it.
            command = " ".join(command.replace(_FORCED_CONTENT_FORMAT, " ").split())
        vram = float(ep.get("vram_required_gb") or 8.0)
        if preset:
            # Existing endpoints and their capped clones can still store an older estimate.
            vram = self._required_preset_vram_gb(str(ep.get("model_ref") or ""), vram)
        gpu_count = int(ep.get("gpu_count") or 1)
        gpu_model = str(ep.get("gpu_tier") or "").strip() or None
        http_port = int(ep.get("http_port") or 8080)
        health_check_path = str(ep.get("health_check_path") or "/health")
        from serverless.billing_authority import capture_quote

        billing_quote = capture_quote(ep)
        # Keep ciphertext in admission, the job and durable commands. Only the
        # successfully claiming worker receives plaintext from the API.
        endpoint_env = dict(ep.get("env") or {})

        volume_ids: list[str] = []
        volume_mounts: dict[str, str] = {}
        cache_vol = str(ep.get("cache_volume_id") or "").strip()
        model_cache: dict | None = None
        if managed_vllm:
            # The cache is kept on the host, one per owner and model, by every
            # agent since 2.5.1 (all hosts since 2026-12-08); new endpoints get
            # no NFS volume. One made before then is mounted only when the host
            # copy cannot be made, and only while it still exists.
            model_cache = {
                "key": host_model_cache_key(
                    str(ep["owner_id"]),
                    str(ep.get("model_ref") or ""),
                    str(ep.get("model_revision") or "main"),
                ),
                "mount": CACHE_MOUNT,
            }
            if cache_vol and self.repo.cache_volume_is_live(cache_vol):
                volume_ids.append(cache_vol)
                volume_mounts[cache_vol] = CACHE_MOUNT
                model_cache["replaces_volume_id"] = cache_vol
            # Applied at launch, so endpoints created before this also get it.
            for key, value in managed_runtime_env(has_cache_volume=True).items():
                endpoint_env.setdefault(key, value)
        elif cache_vol:
            volume_ids.append(cache_vol)
            volume_mounts[cache_vol] = CACHE_MOUNT

        scheduler_job_id = str(uuid.uuid4())
        try:
            from scheduler import submit_job

            with self.repo._conn() as conn:
                worker = self.repo.create_worker(
                    endpoint_id,
                    scheduler_job_id=scheduler_job_id,
                    gpu_count=gpu_count,
                    allocated_at=0,
                    billing_exempt=not billable,
                    warm_expires_at=warm_expires_at if not billable else 0,
                    conn=conn,
                )

                submit_job(
                    conn=conn,
                    name=f"serverless-{endpoint_id}",
                    job_id=scheduler_job_id,
                    serverless_config={
                        "serverless_worker_id": str(worker["worker_id"]),
                        "serverless_endpoint_id": endpoint_id,
                        "environment": endpoint_env,
                        "volume_mounts": volume_mounts,
                        "http_port": http_port,
                        "health_check_path": health_check_path,
                        "serverless_billing_quote": billing_quote,
                        # A managed vLLM engine stays inside the VRAM it needs,
                        # so it can share a GPU with its host's own work.
                        **(
                            {"gpu_share": {"engine": "vllm", "vram_mb": int(vram * 1024)}}
                            if managed_vllm
                            else {}
                        ),
                        **({"model_cache": model_cache} if model_cache else {}),
                    },
                    vram_needed_gb=vram,
                    priority=5,
                    tier="standard",
                    num_gpus=gpu_count,
                    gpu_model=gpu_model,
                    image=image,
                    command=command,
                    owner=str(ep["owner_id"]),
                    volume_ids=volume_ids or None,
                    exposed_ports=[http_port],
                    job_type="serverless_worker",
                    region=str(ep.get("region") or ""),
                )
        except Exception as e:
            log.error(
                "provision_worker submit_job failed endpoint=%s gpu_tier=%s region=%s image=%s: %s",
                endpoint_id,
                gpu_model or "",
                ep.get("region") or "",
                image,
                e,
            )
            self.repo.patch_endpoint(
                endpoint_id,
                str(ep["owner_id"]),
                {"status": ENDPOINT_STATUS_ERROR},
            )
            return None

        self.repo.patch_endpoint(
            endpoint_id,
            str(ep["owner_id"]),
            {"status": ENDPOINT_STATUS_PROVISIONING},
        )
        self._broadcast(
            "serverless_worker.booting",
            {"endpoint_id": endpoint_id, "worker_id": worker["worker_id"]},
        )
        return worker

    def warm_endpoint(self, endpoint_id: str, *, billable: bool = True) -> dict:
        """Ensure at least one worker is starting or ready without changing min_workers."""
        ep = self.repo.get_endpoint(endpoint_id)
        if not ep:
            return {"endpoint_id": endpoint_id, "state": "not_found", "workers": []}
        if billable and remaining_endpoint_budget_micros(ep) == 0:
            return {"endpoint_id": endpoint_id, "state": "budget_exhausted", "workers": []}

        max_workers = max(1, int(ep.get("max_workers") or 1))
        max_conc = max(1, int(ep.get("max_concurrency") or 1))
        workers = self.repo.list_workers(endpoint_id)
        ready = [
            w
            for w in workers
            if str(w.get("state") or "") in (WORKER_STATE_READY, WORKER_STATE_IDLE)
            and int(w.get("current_concurrency") or 0) < max_conc
        ]
        booting = [w for w in workers if str(w.get("state") or "") == WORKER_STATE_BOOTING]
        active = [
            w
            for w in workers
            if str(w.get("state") or "")
            in (WORKER_STATE_BOOTING, WORKER_STATE_READY, WORKER_STATE_IDLE, WORKER_STATE_DRAINING)
        ]
        provisioned: dict | None = None

        if not billable:
            lease_end = time.time() + int(ep.get("idle_timeout_sec") or 60)
            for worker in active:
                if bool(worker.get("billing_exempt")):
                    self.repo.update_worker(
                        str(worker["worker_id"]),
                        warm_expires_at=lease_end,
                    )

        if not ready and not booting and len(active) < max_workers:
            warm_expires_at = 0.0
            if not billable:
                warm_expires_at = time.time() + int(ep.get("idle_timeout_sec") or 60)
            provisioned = self.provision_worker(
                endpoint_id,
                billable=billable,
                warm_expires_at=warm_expires_at,
            )

        workers = self.repo.list_workers(endpoint_id)
        ready_count = sum(
            1
            for w in workers
            if str(w.get("state") or "") in (WORKER_STATE_READY, WORKER_STATE_IDLE)
            and int(w.get("current_concurrency") or 0) < max_conc
        )
        booting_count = sum(1 for w in workers if str(w.get("state") or "") == WORKER_STATE_BOOTING)
        error_count = sum(1 for w in workers if str(w.get("state") or "") == WORKER_STATE_ERROR)
        active_count = sum(
            1
            for w in workers
            if str(w.get("state") or "")
            in (WORKER_STATE_BOOTING, WORKER_STATE_READY, WORKER_STATE_IDLE, WORKER_STATE_DRAINING)
        )
        if ready_count:
            state = "ready"
        elif provisioned:
            state = "starting"
        elif booting_count:
            state = "booting"
        elif error_count and active_count == 0:
            state = "failed"
        else:
            state = "scaled_down"
        return {
            "endpoint_id": endpoint_id,
            "state": state,
            "ready_count": ready_count,
            "booting_count": booting_count,
            "active_count": active_count,
            "max_workers": max_workers,
            "worker": provisioned,
            "workers": workers,
        }

    def worker_heartbeat(self, worker_id: str) -> dict | None:
        # A late heartbeat cannot revive released capacity or bypass the
        # native running/health transition, including a concurrent exit.
        with self.repo._conn() as conn:
            row = conn.execute(
                "UPDATE serverless_workers SET last_heartbeat_at=%s,updated_at=%s,"
                "state=CASE WHEN state='ready' AND current_concurrency=0 THEN 'idle' ELSE state END "
                "WHERE worker_id=%s AND released_at IS NULL "
                "AND state IN ('booting','ready','idle','draining') RETURNING *",
                (time.time(), time.time(), worker_id),
            ).fetchone()
        return dict(row) if row else None

    def worker_claim_job(self, worker_id: str) -> dict | None:
        w = self.repo.get_worker(worker_id)
        if not w or w.get("released_at") is not None:
            return None
        state = str(w.get("state") or "")
        if state in (
            WORKER_STATE_DRAINING,
            WORKER_STATE_TERMINATED,
            WORKER_STATE_ERROR,
            WORKER_STATE_BOOTING,
        ):
            return None
        ep = self.repo.get_endpoint(str(w["endpoint_id"]))
        if not ep:
            return None
        max_conc = int(ep.get("max_concurrency") or 1)
        if int(w.get("current_concurrency") or 0) >= max_conc:
            return None
        from routes._deps import otel_span
        from serverless.observability import (
            log_job_event,
            record_cold_start,
            refresh_endpoint_gauges,
        )

        with otel_span(
            "serverless.job.claim",
            {"endpoint_id": str(ep["endpoint_id"]), "worker_id": worker_id},
        ):
            claimed = self.repo.claim_next_job(str(ep["endpoint_id"]), worker_id)
        if claimed:
            job_id = str(claimed["job_id"])
            first_job_on_worker = int(w.get("current_concurrency") or 0) == 0
            if first_job_on_worker:
                alloc = float(w.get("allocated_at") or 0)
                if alloc:
                    cold = max(0, int(time.time() - alloc))
                    if cold:
                        self.repo.set_job_cold_start_seconds(job_id, cold)
                        record_cold_start(str(ep["endpoint_id"]))
            log_job_event(
                "dispatched",
                correlation_id=job_id,
                job_id=job_id,
                endpoint_id=str(ep["endpoint_id"]),
                worker_id=worker_id,
            )
            refresh_endpoint_gauges(self.repo, str(ep["endpoint_id"]))
        return claimed

    def worker_complete_job(
        self,
        worker_id: str,
        job_id: str,
        *,
        output: dict | None = None,
        error: str | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
        ttft_ms: int = 0,
    ) -> dict | None:
        with self.repo.worker_request(worker_id, job_id) as (conn, w, job):
            if not w or not job:
                return None
            status = str(job.get("status") or "")
            if status in (JOB_STATUS_CANCELLED, JOB_STATUS_COMPLETED, JOB_STATUS_FAILED):
                return dict(job)
            if status != JOB_STATUS_IN_PROGRESS:
                return None
            ep = self.repo.get_endpoint(str(w["endpoint_id"]))
            now = time.time()
            started = float(job.get("started_at") or now)
            execution_seconds = max(0, int(math.ceil(now - started)))
            cold_start_seconds = int(job.get("cold_start_seconds") or 0)
            from serverless.openai_proxy import endpoint_accrues_tokens

            if ep and not endpoint_accrues_tokens(ep):
                input_tokens = 0
                output_tokens = 0
                cached_tokens = 0
                ttft_ms = 0

            idem_key = f"job:{job_id}:attempt:{int(job.get('attempt') or 1)}"
            token_meta: dict[str, Any] = {}
            if ep and endpoint_accrues_tokens(ep) and not bool(job.get("billing_exempt")):
                token_meta = token_cost_metadata(
                    input_tokens,
                    output_tokens,
                    model_ref=str(ep.get("model_ref") or ""),
                    cached_tokens=cached_tokens,
                )
                # Accrue this request's token cost so the blended meter can later charge the
                # higher of GPU-seconds vs. token cost. Idempotent by job+attempt.
                if not self.repo.token_usage_already_recorded(
                    str(w["endpoint_id"]), idem_key, conn=conn
                ):
                    self.repo.accrue_endpoint_token_cost(
                        str(w["endpoint_id"]),
                        float(token_meta.get("total_token_cost_cad") or 0.0),
                        conn=conn,
                    )
                    self.repo.record_token_usage_idempotency(
                        str(w["endpoint_id"]), idem_key, token_meta, conn=conn
                    )

            completed = self.repo.complete_job(
                job_id,
                output=output,
                error=error,
                gpu_seconds=execution_seconds,
                cold_start_seconds=cold_start_seconds,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_tokens=cached_tokens,
                ttft_ms=ttft_ms,
                cost_cad=0.0,
                conn=conn,
            )
            self.repo.decrement_worker_concurrency(worker_id, conn=conn)
            if ep:
                self.repo.increment_endpoint_totals(
                    str(ep["endpoint_id"]),
                    requests=1,
                    gpu_seconds=execution_seconds,
                    conn=conn,
                )
                if token_meta.get("total_token_cost_cad"):
                    log.debug(
                        "Job %s token metadata (not billed): %s",
                        job_id,
                        token_meta,
                    )
            if error:
                self.repo.append_stream_event(job_id, "error", {"message": error}, conn=conn)
            else:
                self.repo.append_stream_event(job_id, "result", output or {}, conn=conn)
        if completed and ep:
            from serverless.observability import (
                log_job_event,
                record_job_terminal,
                refresh_endpoint_gauges,
            )

            eid = str(ep["endpoint_id"])
            self._broadcast(
                "serverless_job.completed" if not error else "serverless_job.failed",
                {"endpoint_id": eid, "job_id": job_id},
            )
            record_job_terminal(eid, failed=bool(error))
            log_job_event(
                "failed" if error else "completed",
                correlation_id=job_id,
                job_id=job_id,
                endpoint_id=eid,
                worker_id=worker_id,
                gpu_seconds=execution_seconds,
                error=error or "",
            )
            refresh_endpoint_gauges(self.repo, eid)
            self.on_job_terminal(completed)
        return completed

    def on_job_terminal(self, job: dict | None) -> None:
        """Deliver webhook when a job reaches a terminal state."""
        if not job:
            return
        from serverless.webhooks import enqueue_job_webhook

        enqueue_job_webhook(self.repo, job)

    def fail_job_without_worker(self, job_id: str, *, error: str) -> dict | None:
        """Fail an unassigned queued request and notify its webhook after commit."""
        completed, changed = self.repo.fail_unassigned_job(job_id, error)
        if completed and changed:
            from serverless.observability import (
                log_job_event,
                record_job_terminal,
                refresh_endpoint_gauges,
            )

            eid = str(completed.get("endpoint_id") or "")
            if eid:
                record_job_terminal(eid, failed=True)
                log_job_event(
                    "failed",
                    correlation_id=job_id,
                    job_id=job_id,
                    endpoint_id=eid,
                    error=error,
                )
                self._broadcast(
                    "serverless_job.failed",
                    {"endpoint_id": eid, "job_id": job_id},
                )
                refresh_endpoint_gauges(self.repo, eid)
            self.on_job_terminal(completed)
        return completed

    def cancel_inflight_job(
        self,
        job_id: str,
        endpoint_id: str,
        *,
        reason: str = "cancelled",
    ) -> dict | None:
        """Cancel a queued or in-flight job and release worker concurrency."""
        cancelled, changed = self.repo.cancel_request(job_id, endpoint_id, reason=reason)
        if not changed:
            return cancelled

        from serverless.observability import log_job_event, refresh_endpoint_gauges

        log_job_event(
            "cancelled",
            correlation_id=job_id,
            job_id=job_id,
            endpoint_id=endpoint_id,
            reason=reason,
        )
        refresh_endpoint_gauges(self.repo, endpoint_id)
        self.on_job_terminal(cancelled)
        return cancelled

    def worker_get_job(self, worker_id: str, job_id: str) -> dict | None:
        with self.repo.worker_request(worker_id, job_id) as (_, worker, job):
            return dict(job) if worker and job else None

    @staticmethod
    def normalize_runsync_output(job: dict) -> dict:
        """Defensive output shaping for /runsync — never raises on empty output."""
        output = job.get("output")
        if output is None:
            return {}
        if isinstance(output, dict):
            return output
        return {"output": output}

    def worker_append_event(
        self,
        worker_id: str,
        job_id: str,
        event_type: str,
        payload: dict,
    ) -> dict | None:
        with self.repo.worker_request(worker_id, job_id) as (conn, worker, job):
            if not worker or not job or job["status"] != JOB_STATUS_IN_PROGRESS:
                return None
            return self.repo.append_stream_event(job_id, event_type, payload, conn=conn)

    def deprovision_worker(self, worker_id: str, *, charge: bool = True) -> dict:
        """Persist stop intent; native terminal evidence releases and bills work.

        ``charge`` no longer causes a synchronous speculative final charge.
        Normal metering owns real running consumption and its confirmed end.
        A worker that never reached native running is never finally charged.
        """
        from control_plane.lifecycle import request_fenced_stop_remove
        from control_plane.serverless_workers import cancel_unstarted_worker

        worker = self.repo.get_worker(worker_id)
        if not worker or worker.get("released_at") is not None:
            return {"requested": False, "reason": "already_released_or_missing"}
        job_id = str(worker.get("scheduler_job_id") or "")
        if cancel_unstarted_worker(worker_id, job_id):
            return {"requested": True, "pending": False}
        with self.repo._conn() as conn:
            current = conn.execute(
                """SELECT j.job_id,j.active_attempt_id FROM jobs j
                     JOIN serverless_workers w ON w.scheduler_job_id=j.job_id
                      AND w.attempt_id=j.active_attempt_id AND w.host_id=j.host_id
                    WHERE j.job_id=%s AND w.worker_id=%s
                      AND w.released_at IS NULL
                      AND j.spec->>'job_type'='serverless_worker'
                      AND j.spec->>'serverless_worker_id'=w.worker_id
                      AND j.spec->>'serverless_endpoint_id'=w.endpoint_id
                    FOR UPDATE OF j,w""",
                (job_id, worker_id),
            ).fetchone()
            if current is None:
                exists = conn.execute("SELECT 1 FROM jobs WHERE job_id=%s", (job_id,)).fetchone()
                return {
                    "requested": False,
                    "reason": "attempt_changed" if exists else "scheduler_job_missing",
                }
            attempt_id = str(current["active_attempt_id"])
            conn.execute(
                "UPDATE serverless_workers SET state='draining',updated_at=%s "
                "WHERE worker_id=%s AND attempt_id=%s AND released_at IS NULL",
                (time.time(), worker_id, attempt_id),
            )
            conn.execute(
                "UPDATE jobs SET payload=COALESCE(payload,'{}'::jsonb)||"
                "jsonb_build_object('serverless_stop_requested',true) WHERE job_id=%s",
                (job_id,),
            )
        result = request_fenced_stop_remove(
            job_id=job_id,
            intent="terminate",
            created_by="serverless_deprovision",
            reason_tag="serverless_deprovision",
        )
        return {
            "requested": result.ok,
            "pending": True,
            "reason": result.reason,
            "command_id": result.command_id,
            "attempt_id": result.attempt_id,
        }

    # ── Reconcile (autoscaler + dispatch) ─────────────────────────────

    def reconcile_all(self) -> dict:
        """Single-writer reconcile tick — acquire advisory lock first.

        The lock is held on one pinned connection for the whole pass (see
        SLVRRepo.reconcile_lock); acquire/release on separate pooled
        connections previously leaked the session lock.
        """
        if os.environ.get("XCELSIOR_SERVERLESS_RECONCILE", "true").lower() == "false":
            return {"skipped": True, "reason": "disabled"}
        with self.repo.reconcile_lock() as acquired:
            if not acquired:
                return {"skipped": True, "reason": "lock_held"}
            from serverless.reaper import reap_all

            from serverless.observability import refresh_all_gauges

            reaper_stats = reap_all(self)
            results = []
            for ep in self.repo.list_endpoints_for_reconcile():
                results.append(self.reconcile_endpoint(str(ep["endpoint_id"])))
            refresh_all_gauges(self.repo)
            return {
                "reconciled": len(results),
                "endpoints": results,
                "reaper": reaper_stats,
            }

    def reconcile_endpoint(self, endpoint_id: str) -> dict:
        ep = self.repo.get_endpoint(endpoint_id)
        if not ep:
            return {"endpoint_id": endpoint_id, "error": "not_found"}

        workers = self.repo.list_workers(endpoint_id)
        budget_exhausted = remaining_endpoint_budget_micros(ep) == 0
        run_job = None
        if ep.get("single_run"):
            jobs = self.repo.list_jobs(endpoint_id, limit=1)
            if jobs and jobs[0]["status"] in (JOB_STATUS_QUEUED, JOB_STATUS_IN_PROGRESS):
                run_job = jobs[0]
            if budget_exhausted and run_job:
                self.cancel_inflight_job(
                    run_job["job_id"], endpoint_id, reason="approved inference budget exhausted"
                )
        if budget_exhausted or (ep.get("single_run") and not run_job):
            stopped = sum(
                bool(self.deprovision_worker(str(worker["worker_id"]))["requested"])
                for worker in workers
                if worker.get("released_at") is None and not worker.get("billing_exempt")
            )
            state = "budget_exhausted" if budget_exhausted else "run_finished"
            return {"endpoint_id": endpoint_id, "state": state, "drained": stopped}
        now = time.time()
        expired_test_workers = 0
        for worker in workers:
            state = str(worker.get("state") or "")
            if (
                bool(worker.get("billing_exempt"))
                and float(worker.get("warm_expires_at") or 0) > 0
                and float(worker.get("warm_expires_at") or 0) <= now
                and int(worker.get("current_concurrency") or 0) == 0
                and state in (WORKER_STATE_READY, WORKER_STATE_IDLE, WORKER_STATE_DRAINING)
            ):
                self.deprovision_worker(str(worker["worker_id"]), charge=False)
                expired_test_workers += 1
        if expired_test_workers:
            workers = self.repo.list_workers(endpoint_id)
        queue_depth = self.repo.queue_depth(endpoint_id)
        samples = _record_queue_depth_sample(endpoint_id, queue_depth)
        inp = AutoscalerInput(
            min_workers=int(ep.get("min_workers") or 0),
            max_workers=int(ep.get("max_workers") or 4),
            max_concurrency=int(ep.get("max_concurrency") or 4),
            scaling_policy_type=str(ep.get("scaling_policy_type") or "queue_request_count"),
            scaling_policy_value=int(ep.get("scaling_policy_value") or 1),
            queue_depth=queue_depth,
            max_queue_wait_sec=self.repo.max_queue_wait_sec(endpoint_id),
            workers=workers,
            queue_depth_samples=samples,
        )
        desired = compute_desired_workers(inp)
        active = self.repo.count_active_workers(endpoint_id)
        scaled_up = 0
        while active < desired:
            try:
                provisioned = self.provision_worker(endpoint_id)
            except WalletPreflightError as exc:
                if not run_job:
                    raise
                self.fail_job_without_worker(run_job["job_id"], error=exc.message)
                break
            if not provisioned:
                break
            scaled_up += 1
            next_active = self.repo.count_active_workers(endpoint_id)
            if next_active <= active:
                break
            active = next_active

        idle_timeout = int(ep.get("idle_timeout_sec") or 300)
        cooldown_active = scale_down_cooldown_active(
            workers, now=now, cooldown_sec=SCALE_DOWN_COOLDOWN_SEC
        )
        warm_lease_workers = sum(
            1
            for w in workers
            if bool(w.get("billing_exempt"))
            and float(w.get("warm_expires_at") or 0) > now
            and str(w.get("state") or "")
            in (WORKER_STATE_BOOTING, WORKER_STATE_READY, WORKER_STATE_IDLE, WORKER_STATE_DRAINING)
        )
        scale_down_desired = desired
        if queue_depth == 0 and not cooldown_active:
            scale_down_desired = max(int(ep.get("min_workers") or 0), warm_lease_workers)
        drained = 0
        reaped = 0
        if not cooldown_active:
            for wid in workers_to_mark_draining(
                workers,
                desired=scale_down_desired,
                idle_timeout_sec=idle_timeout,
                now=now,
            ):
                self.repo.update_worker(wid, state=WORKER_STATE_DRAINING)
                drained += 1
            workers = self.repo.list_workers(endpoint_id)
            for wid in workers_to_reap(
                workers,
                desired=scale_down_desired,
                drain_grace_sec=DRAIN_GRACE_SEC,
                now=now,
            ):
                self.deprovision_worker(wid, charge=True)
                reaped += 1

        for w in self.repo.list_workers(endpoint_id):
            if w.get("state") == WORKER_STATE_BOOTING:
                self._maybe_prepull_worker(w, ep)

        if ep.get("single_run"):
            dispatch = self._dispatch_managed_run(ep) if ep.get("mode") == "preset" else None
        else:
            dispatch = self.dispatcher.dispatch_for_endpoint(ep)
        if scaled_up > 0 or reaped > 0 or drained > 0:
            self._broadcast(
                "serverless_worker.scaled",
                {
                    "endpoint_id": endpoint_id,
                    "desired_workers": desired,
                    "active_workers": self.repo.count_active_workers(endpoint_id),
                    "scaled_up": scaled_up,
                    "drained": drained,
                    "reaped": reaped,
                },
            )
        if self.repo.count_active_workers(endpoint_id) == 0 and inp.queue_depth == 0:
            if int(ep.get("min_workers") or 0) == 0 and ep.get("status") == ENDPOINT_STATUS_ACTIVE:
                self.repo.patch_endpoint(
                    endpoint_id,
                    str(ep["owner_id"]),
                    {"status": ENDPOINT_STATUS_SCALED_DOWN},
                )

        return {
            "endpoint_id": endpoint_id,
            "desired_workers": desired,
            "active_workers": active,
            "scaled_up": scaled_up,
            "drained": drained,
            "reaped": reaped,
            "expired_test_workers": expired_test_workers,
            "scale_down_desired_workers": scale_down_desired,
            "scale_down_cooldown": cooldown_active,
            "dispatched_job": dispatch.get("job_id") if dispatch else None,
        }

    def _dispatch_managed_run(self, endpoint: dict) -> dict | None:
        # Claim only once a local slot is available. Terminal callbacks and
        # timeout/release recovery still use the ordinary queue state machine.
        if not self._managed_run_slots.acquire(blocking=False):
            return None
        try:
            job = self.dispatcher.dispatch_for_endpoint(endpoint)
            if not job:
                self._managed_run_slots.release()
                return None
            # A new thread starts with an empty context, so it would lose the
            # database service the reconcile task runs under and complete the
            # job as the process's own role, which may not write serverless rows.
            worker = threading.Thread(
                target=contextvars.copy_context().run,
                args=(self._execute_managed_run, endpoint, job),
                daemon=True,
            )
            worker.start()
            return job
        except Exception:
            self._managed_run_slots.release()
            raise

    def _execute_managed_run(self, endpoint: dict, job: dict) -> None:
        from serverless.job_plans import managed_request
        from serverless.openai_proxy import (
            OpenAIProxyError,
            extract_usage_from_response,
            proxy_request,
        )

        worker_id, job_id = str(job["worker_id"]), str(job["job_id"])
        try:
            try:
                row = self.repo.get_worker_job_row(worker_id)
                if (
                    not row
                    or row.get("released_at") is not None
                    or row.get("state") not in (WORKER_STATE_READY, WORKER_STATE_IDLE)
                    or not row.get("host_id")
                    or not row.get("attempt_id")
                    or not row.get("lease_active")
                    or row.get("host_id") != row.get("scheduler_host_id")
                    or row.get("attempt_id") != row.get("scheduler_attempt_id")
                ):
                    raise OpenAIProxyError(503, "worker_unreachable", "worker lost its placement")
                route, payload = managed_request(endpoint, job["payload"])
                response = proxy_request(
                    row,
                    endpoint,
                    route,
                    json_body=payload,
                    timeout_sec=float(endpoint["request_timeout_sec"]),
                )
                if response.status_code >= 400:
                    raise OpenAIProxyError(
                        response.status_code, "inference_failed", "worker rejected the request"
                    )
                output = response.json()
                if not isinstance(output, dict):
                    raise ValueError("invalid model response")
                usage = extract_usage_from_response(output)
            except Exception as exc:
                log.warning("Managed inference failed for %s (%s)", job_id, type(exc).__name__)
                from serverless.metering import INPUT_REJECTION_STATUSES, MODEL_REJECTED_INPUT

                # Only the model refusing the approved input is the customer's; anything
                # else is a platform failure, which settlement refunds.
                status = (
                    exc.status_code
                    if isinstance(exc, OpenAIProxyError) and exc.code == "inference_failed"
                    else None
                )
                error = (
                    f"{MODEL_REJECTED_INPUT} (HTTP {status})"
                    if status in INPUT_REJECTION_STATUSES
                    else "managed inference failed"
                )
                self.worker_complete_job(worker_id, job_id, error=error)
                return
            self.worker_complete_job(
                worker_id,
                job_id,
                output=output,
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                cached_tokens=usage.get("cached_tokens", 0),
            )
        finally:
            self._managed_run_slots.release()

    def _endpoint_needs_workers(self, ep: dict) -> bool:
        endpoint_id = str(ep["endpoint_id"])
        inp = AutoscalerInput(
            min_workers=int(ep.get("min_workers") or 0),
            max_workers=int(ep.get("max_workers") or 4),
            max_concurrency=int(ep.get("max_concurrency") or 4),
            scaling_policy_type=str(ep.get("scaling_policy_type") or "queue_request_count"),
            scaling_policy_value=int(ep.get("scaling_policy_value") or 1),
            queue_depth=self.repo.queue_depth(endpoint_id),
            max_queue_wait_sec=self.repo.max_queue_wait_sec(endpoint_id),
            workers=self.repo.list_workers(endpoint_id),
        )
        desired = compute_desired_workers(inp)
        return self.repo.count_active_workers(endpoint_id) < desired

    def _maybe_prepull_worker(self, worker: dict, ep: dict) -> None:
        sched_id = str(worker.get("scheduler_job_id") or "")
        if not sched_id:
            return
        try:
            from scheduler import get_job

            sched_job = get_job(sched_id)
        except Exception:
            return
        host_id = str((sched_job or {}).get("host_id") or "")
        if not host_id:
            return
        image = str(ep.get("image_ref") or DEFAULT_VLLM_IMAGE)
        # Reconcile runs every half second while a client waits for a worker
        # (and on every background tick), and each run asked again: one cold
        # start on the RTX 2060 sent the host 346 prepull commands in an hour
        # (2026-12-08). One request per host and image while it is fresh.
        if self._prepull_recently_asked(host_id, image):
            return
        try:
            from routes.agent import enqueue_agent_command

            enqueue_agent_command(
                host_id,
                "prepull_image",
                {"image": image},
                created_by="serverless_reconcile",
            )
        except Exception as e:
            log.debug("prepull_image enqueue failed host=%s: %s", host_id, e)

    def _prepull_recently_asked(self, host_id: str, image: str) -> bool:
        try:
            from db import _get_pg_pool

            with _get_pg_pool().connection() as conn:
                row = conn.execute(
                    """SELECT 1 FROM agent_commands
                       WHERE host_id=%s AND command='prepull_image' AND args->>'image'=%s
                         AND created_at > EXTRACT(EPOCH FROM NOW()) - %s
                       LIMIT 1""",
                    (host_id, image, PREPULL_REPEAT_AFTER_SEC),
                ).fetchone()
            return row is not None
        except Exception as e:
            log.debug("prepull dedupe lookup failed host=%s: %s", host_id, e)
            return False

    # ── Health / metrics ──────────────────────────────────────────────

    def get_endpoint_health(self, endpoint_id: str) -> dict:
        ep = self.repo.get_endpoint(endpoint_id)
        if not ep:
            return {"status": "not_found"}
        workers = self.repo.list_workers(endpoint_id)
        ready = sum(1 for w in workers if w.get("state") in (WORKER_STATE_READY, WORKER_STATE_IDLE))
        booting = sum(1 for w in workers if w.get("state") == WORKER_STATE_BOOTING)
        pricing = pricing_for_endpoint(ep)
        return {
            "endpoint_id": endpoint_id,
            "status": ep.get("status"),
            "mode": ep.get("mode"),
            "workers_ready": ready,
            "workers_booting": booting,
            "workers_total": len(workers),
            "queue_depth": self.repo.queue_depth(endpoint_id),
            "max_queue_wait_sec": round(self.repo.max_queue_wait_sec(endpoint_id), 2),
            "pricing": pricing,
            "rate_per_hour_cad": pricing["rate_per_hour_cad"],
            "rate_cents_per_second_per_worker": pricing["rate_cents_per_second_per_worker"],
        }

    def log_job_enqueued(
        self,
        job: dict,
        *,
        correlation_id: str | None = None,
    ) -> None:
        from serverless.observability import log_job_event, refresh_endpoint_gauges

        job_id = str(job.get("job_id") or "")
        endpoint_id = str(job.get("endpoint_id") or "")
        cid = correlation_id or job_id
        log_job_event(
            "enqueued",
            correlation_id=cid,
            job_id=job_id,
            endpoint_id=endpoint_id,
            status=str(job.get("status") or ""),
        )
        if endpoint_id:
            refresh_endpoint_gauges(self.repo, endpoint_id)

    def get_endpoint_metrics(self, endpoint_id: str, *, since: float | None = None) -> dict:
        from serverless.observability import compute_endpoint_metrics, refresh_endpoint_gauges

        ep = self.repo.get_endpoint(endpoint_id)
        if not ep:
            return {}
        now = time.time()
        since_ts = since or (now - 86400)
        jobs = self.repo.list_jobs(endpoint_id, since_finished_at=since_ts, limit=500)
        ledger_rows = self.repo.list_token_ledger(endpoint_id, since=since_ts, limit=500)
        workers = self.repo.list_workers(endpoint_id)
        queue_depth = self.repo.queue_depth(endpoint_id)
        refresh_endpoint_gauges(self.repo, endpoint_id, workers=workers)
        return compute_endpoint_metrics(
            ep,
            jobs,
            workers,
            queue_depth=queue_depth,
            window_sec=now - since_ts,
            ledger_rows=ledger_rows,
        )

    # ── Helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _broadcast(event_type: str, data: dict) -> None:
        try:
            from routes._deps import broadcast_sse

            broadcast_sse(event_type, data)
        except Exception as e:
            log.debug("SSE broadcast skipped: %s", e)


_service: ServerlessService | None = None


def get_serverless_service() -> ServerlessService:
    global _service
    if _service is None:
        _service = ServerlessService()
    return _service
