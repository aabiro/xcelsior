# Xcelsior Worker Agent — NVMe local model cache (cold-start optimization).
#
# Extracted from worker_agent.py. Per Phase 3.4: pre-pull model weights to
# local NVMe cache on first deploy. Tiered cache hierarchy:
# VRAM → NVMe SSD → Network Storage (NFS). Fully self-contained: only
# touches the standard library, docker and the shared "xcelsior-worker" logger.

import hashlib
import json
import logging
import os
import re
import subprocess
import threading
import time

log = logging.getLogger("xcelsior-worker")

NVME_CACHE_DIR = os.environ.get("XCELSIOR_NVME_CACHE_DIR", "/mnt/nvme/model-cache")
NVME_CACHE_MAX_GB = int(os.environ.get("XCELSIOR_NVME_CACHE_MAX_GB", "200"))

_nvme_cache_lock = threading.Lock()


def nvme_cache_init():
    """Initialize local NVMe model cache directory."""
    os.makedirs(NVME_CACHE_DIR, exist_ok=True)
    log.info("NVMe model cache initialized at %s (max %d GB)", NVME_CACHE_DIR, NVME_CACHE_MAX_GB)


def nvme_cache_path(model_id: str, revision: str = "main") -> str:
    """Return the local NVMe cache path for a model."""
    safe_name = model_id.replace("/", "--")
    return os.path.join(NVME_CACHE_DIR, f"{safe_name}_{revision}")


def nvme_cache_has(model_id: str, revision: str = "main") -> bool:
    """Check if a model is already cached on local NVMe."""
    path = nvme_cache_path(model_id, revision)
    return os.path.isdir(path) and any(os.scandir(path))


def nvme_cache_size_gb() -> float:
    """Total size of the NVMe model cache in GB."""
    total = 0
    if not os.path.isdir(NVME_CACHE_DIR):
        return 0.0
    for entry in os.scandir(NVME_CACHE_DIR):
        if entry.is_dir():
            for f in os.scandir(entry.path):
                if f.is_file():
                    total += f.stat().st_size
    return total / (1024**3)


def nvme_cache_evict_lru():
    """Evict least-recently-used models from NVMe cache if over limit."""
    import shutil

    if not os.path.isdir(NVME_CACHE_DIR):
        return

    entries = []
    for entry in os.scandir(NVME_CACHE_DIR):
        if entry.is_dir():
            entries.append((entry.path, entry.stat().st_mtime))

    # Sort oldest first
    entries.sort(key=lambda e: e[1])

    while nvme_cache_size_gb() > NVME_CACHE_MAX_GB and entries:
        oldest_path, _ = entries.pop(0)
        log.info("NVMe cache evicting: %s", os.path.basename(oldest_path))
        shutil.rmtree(oldest_path, ignore_errors=True)


def nvme_prepull_model(model_id: str, revision: str = "main", source_nfs: str = "") -> bool:
    """Pre-pull model weights to local NVMe cache for fast cold starts.

    Per Phase 3.4: tiered cache — VRAM → NVMe → Network Storage.
    Downloads model from NFS shared storage or HuggingFace Hub to local NVMe.

    Args:
        model_id: Model identifier (e.g. "meta-llama/Llama-3-70B")
        revision: Model revision/branch
        source_nfs: Optional NFS path to copy from (faster than download)

    Returns:
        True if model is now available on local NVMe.
    """
    if nvme_cache_has(model_id, revision):
        log.debug("Model %s@%s already in NVMe cache", model_id, revision)
        return True

    with _nvme_cache_lock:
        # Double-check under lock
        if nvme_cache_has(model_id, revision):
            return True

        # Evict if cache is full
        nvme_cache_evict_lru()

        dest = nvme_cache_path(model_id, revision)
        os.makedirs(dest, exist_ok=True)

        # Strategy 1: Copy from NFS shared storage (fastest)
        if source_nfs and os.path.isdir(source_nfs):
            try:
                import shutil

                log.info("NVMe pre-pull: copying %s from NFS %s", model_id, source_nfs)
                for item in os.listdir(source_nfs):
                    src = os.path.join(source_nfs, item)
                    dst = os.path.join(dest, item)
                    if os.path.isfile(src):
                        shutil.copy2(src, dst)
                log.info("NVMe pre-pull complete: %s (from NFS)", model_id)
                return True
            except Exception as e:
                log.warning("NFS copy failed for %s: %s, trying HuggingFace", model_id, e)

        # Strategy 2: Download from HuggingFace Hub
        try:
            dl_cmd = [
                "huggingface-cli",
                "download",
                model_id,
                "--revision",
                revision,
                "--local-dir",
                dest,
                "--quiet",
            ]
            result = subprocess.run(
                dl_cmd,
                capture_output=True,
                text=True,
                timeout=3600,  # 1 hour max for large models
            )
            if result.returncode == 0:
                log.info("NVMe pre-pull complete: %s (from HuggingFace)", model_id)
                return True
            else:
                log.warning("HuggingFace download failed for %s: %s", model_id, result.stderr[:200])
                return False
        except FileNotFoundError:
            log.warning("huggingface-cli not found — cannot pre-pull %s", model_id)
            return False
        except subprocess.TimeoutExpired:
            log.warning("NVMe pre-pull timed out for %s", model_id)
            return False


# ── Serverless model cache: one Docker volume per (owner, model, revision) ──
#
# A managed engine's weights used to live only on an NFS cache volume on the
# control plane's box. From a host 110 ms away that read back at 12 MiB/s,
# slower than downloading from Hugging Face, so every cold start spent minutes
# on I/O (bge-m3 on the RTX 2060, 2026-12-08: 8 min 20 s). The server now names
# a cache per owner and model (job field ``model_cache``); this keeps it on the
# host, as a Docker volume on Docker's own disk, which the agent's disk floor
# already guards.
#
# A Docker volume rather than a host directory: the container writes as
# 1000:1000 and the agent runs as another user, so a host directory would fill
# with files the agent cannot delete. ``docker volume rm`` evicts whatever the
# container wrote, and Docker refuses to remove a volume a container still
# uses. Keyed per owner, so one customer's cache is never mounted into
# another's container.

MODEL_CACHE_MOUNT = "/xcelsior-cache"
MODEL_CACHE_LABEL = "ai.xcelsior.model_cache"
MODEL_CACHE_MIN_FREE_GB = float(os.environ.get("XCELSIOR_MODEL_CACHE_MIN_FREE_GB") or "100")
MODEL_CACHE_IDLE_DAYS = float(os.environ.get("XCELSIOR_MODEL_CACHE_IDLE_DAYS") or "14")
# A cache used this recently may belong to a worker that is starting: never evicted.
MODEL_CACHE_RECENT_SEC = 3600
_MODEL_CACHE_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}/[A-Za-z0-9][A-Za-z0-9._-]{0,159}")
MODEL_CACHE_VOLUME = re.compile(r"xcl-model-cache-[0-9a-f]{24}")
_CONTAINER_USER = "1000:1000"


def model_cache_volume_name(key: str) -> str:
    return "xcl-model-cache-" + hashlib.sha256(key.encode()).hexdigest()[:24]


def _docker(*args: str, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)


def _free_bytes(path: str) -> int | None:
    try:
        st = os.statvfs(path)
    except OSError:
        return None
    return st.f_bavail * st.f_frsize


def _load_uses(state_path: str) -> dict[str, float]:
    try:
        with open(state_path) as f:
            data = json.load(f)
        return {str(k): float(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _save_uses(state_path: str, uses: dict[str, float]) -> None:
    tmp = state_path + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(uses, f)
        os.replace(tmp, state_path)
    except OSError as exc:
        log.warning("Model cache: last-use times not saved: %s", exc)


def evict_model_caches(
    *, docker_root: str, state_path: str, keep: str = "", now: float | None = None
) -> list[str]:
    """Remove idle cache volumes: any unused for MODEL_CACHE_IDLE_DAYS, and the
    least recently used ones while Docker's disk is under its floor."""
    now = time.time() if now is None else now
    listed = _docker("volume", "ls", "-q", "--filter", f"label={MODEL_CACHE_LABEL}=1")
    if listed.returncode != 0:
        return []
    names = [n for n in listed.stdout.split() if MODEL_CACHE_VOLUME.fullmatch(n)]
    with _nvme_cache_lock:
        uses = _load_uses(state_path)
        removed: list[str] = []
        for name in sorted(names, key=lambda n: uses.get(n, 0.0)):
            if name == keep:
                continue
            idle = now - uses.get(name, 0.0)
            if idle < MODEL_CACHE_RECENT_SEC:
                continue
            free = _free_bytes(docker_root)
            low = free is not None and free < MODEL_CACHE_MIN_FREE_GB * 1024**3
            if not low and idle < MODEL_CACHE_IDLE_DAYS * 86400:
                continue
            # Docker refuses while any container (even a stopped one) uses it.
            if _docker("volume", "rm", name).returncode == 0:
                uses.pop(name, None)
                removed.append(name)
                log.info(
                    "Model cache %s removed (%s)",
                    name,
                    "disk under its floor" if low else f"unused for {idle / 86400:.0f} days",
                )
        for gone in set(uses) - set(names) - {keep}:
            uses.pop(gone, None)
        _save_uses(state_path, uses)
    return removed


def prepare_model_cache(key: str, image: str, *, docker_root: str, state_path: str) -> str | None:
    """The Docker volume holding this owner's copy of this model, or None.

    None means "use what the job would have used without it" (the NFS cache
    volume): a malformed key, no room for a new copy, or Docker refusing.
    """
    if not isinstance(key, str) or not _MODEL_CACHE_KEY.fullmatch(key) or ".." in key:
        log.warning("Model cache key refused: %r", key)
        return None
    name = model_cache_volume_name(key)
    try:
        evict_model_caches(docker_root=docker_root, state_path=state_path, keep=name)
        if _docker("volume", "inspect", name).returncode != 0:
            free = _free_bytes(docker_root)
            if free is not None and free < MODEL_CACHE_MIN_FREE_GB * 1024**3:
                log.warning(
                    "Model cache for %s not made: Docker's disk has %.0f GB free (floor %.0f GB)",
                    key,
                    free / 1024**3,
                    MODEL_CACHE_MIN_FREE_GB,
                )
                return None
            made = _docker(
                "volume", "create",
                "--label", f"{MODEL_CACHE_LABEL}=1",
                "--label", f"{MODEL_CACHE_LABEL}.key={key}",
                name,
            )  # fmt: skip
            if made.returncode != 0:
                log.warning("Model cache %s not made: %s", name, made.stderr.strip()[:200])
                return None
            # A new volume belongs to root; the engine writes as 1000:1000. The
            # job's own image does the chown, with nothing but CAP_CHOWN, no
            # network, a read-only root and only this empty volume mounted.
            owned = _docker(
                "run", "--rm", "--pull", "never", "--network", "none",
                "--user", "0:0", "--cap-drop", "ALL", "--cap-add", "CHOWN",
                "--security-opt", "no-new-privileges", "--read-only",
                "--entrypoint", "chown",
                "--mount", f"type=volume,src={name},dst=/c",
                image, _CONTAINER_USER, "/c",
                timeout=120,
            )  # fmt: skip
            if owned.returncode != 0:
                log.warning("Model cache %s not usable: %s", name, owned.stderr.strip()[:200])
                _docker("volume", "rm", name)
                return None
            log.info("Model cache %s made for %s", name, key)
        with _nvme_cache_lock:
            uses = _load_uses(state_path)
            uses[name] = time.time()
            _save_uses(state_path, uses)
        return name
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("Model cache for %s unavailable: %s", key, exc)
        return None
