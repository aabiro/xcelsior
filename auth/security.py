# Xcelsior Security Module
# Defense-in-depth for untrusted consumer GPU hosts.
#
# Implements REPORT_EXCELSIOR_TECHNICAL_FINAL.md security layers:
#   Layer 1: Version gating / node admission control
#   Layer 2: Least privilege container configs
#   Layer 3: Network controls + mining resistance
#   Layer 4: (Optional) Sandboxed runtimes (gVisor/Kata)

import base64
import json
import logging
import os
import re
import secrets as _secrets_mod
import subprocess
import time
from cryptography.fernet import Fernet, InvalidToken

log = logging.getLogger("xcelsior")

# ── Encryption key for user secrets ───────────────────────────────────
# In production, source from a KMS or a restricted env var.
_SECRETS_KEY = os.environ.get("XCELSIOR_SECRETS_KEY", "")
_fernet = None


def _get_fernet():
    # Imported here, not at module level: worker hosts import this module, and
    # installs from before env_config.py was shipped to them must still start.
    import env_config

    global _fernet
    if _fernet is None:
        key = _SECRETS_KEY
        if not key:
            # `env in ("production", "prod")` on a value defaulting to "dev"
            # meant an *unset* variable, a typo, or staging all fell through to
            # the deterministic key below — which is a constant in this source
            # tree, so anything it encrypted was recoverable by anyone with the
            # repository. Only an explicitly named development environment may
            # take that path now.
            if not env_config.is_relaxed_env():
                raise RuntimeError(
                    "XCELSIOR_SECRETS_KEY must be set outside development "
                    f"(XCELSIOR_ENV resolved to {env_config.resolve_env()!r}). "
                    'Generate one with: python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"'
                )
            # Deterministic fallback for dev — NOT for production use
            key = base64.urlsafe_b64encode(b"xcelsior-dev-key-32bytes!padding!"[:32]).decode()
            log.warning("XCELSIOR_SECRETS_KEY not set — using insecure dev key")
        try:
            _fernet = Fernet(key.encode() if isinstance(key, str) else key)
        except (ValueError, TypeError) as exc:
            # A malformed key must not silently become the dev constant either.
            if not env_config.is_relaxed_env():
                raise RuntimeError(
                    "XCELSIOR_SECRETS_KEY is invalid — must be 32 url-safe "
                    "base64-encoded bytes (XCELSIOR_ENV resolved to "
                    f"{env_config.resolve_env()!r})."
                ) from exc
            log.warning(
                "XCELSIOR_SECRETS_KEY is invalid — falling back to insecure dev key (%s)",
                exc,
            )
            key = base64.urlsafe_b64encode(b"xcelsior-dev-key-32bytes!padding!"[:32]).decode()
            _fernet = Fernet(key.encode())
    return _fernet


# ── Layer 1: Version Gating / Node Admission Control ─────────────────
# Refuse to run workloads on nodes with known-vulnerable components.
#
# CVE-2024-21626: runc container escape — patched in runc 1.1.12
# CVE-2025-23266: NVIDIA Container Toolkit escape — patched in 1.17.8

# Minimum safe versions (update as new CVEs are published)
MINIMUM_VERSIONS = {
    "runc": "1.1.12",  # CVE-2024-21626 fix
    "nvidia_toolkit": "1.17.8",  # CVE-2025-23266 fix
    "nvidia_driver": "550.0",  # Minimum recommended driver
    "docker": "24.0.0",  # Modern Docker with security defaults
}


def parse_version(version_str):
    """Parse a version string into a comparable tuple of integers."""
    if not version_str:
        return (0,)
    # Strip leading 'v' and any suffixes like '-rc1'
    clean = re.sub(r"^v", "", str(version_str))
    clean = re.split(r"[-+~]", clean)[0]
    try:
        return tuple(int(x) for x in clean.split("."))
    except (ValueError, AttributeError):
        return (0,)


def version_gte(current, minimum):
    """Check if current version >= minimum version."""
    return parse_version(current) >= parse_version(minimum)


def check_node_versions(versions):
    """Validate node component versions against minimum requirements.

    Args:
        versions: dict with keys like 'runc', 'nvidia_toolkit', 'nvidia_driver', 'docker'

    Returns:
        (admitted: bool, reasons: list[str])
    """
    reasons = []

    # runc version check (CVE-2024-21626)
    runc_ver = versions.get("runc")
    if runc_ver and not version_gte(runc_ver, MINIMUM_VERSIONS["runc"]):
        reasons.append(
            f"runc {runc_ver} is vulnerable to CVE-2024-21626. "
            f"Minimum: {MINIMUM_VERSIONS['runc']}"
        )

    # NVIDIA Container Toolkit (CVE-2025-23266)
    toolkit_ver = versions.get("nvidia_toolkit")
    if toolkit_ver and not version_gte(toolkit_ver, MINIMUM_VERSIONS["nvidia_toolkit"]):
        reasons.append(
            f"NVIDIA Container Toolkit {toolkit_ver} is vulnerable to CVE-2025-23266. "
            f"Minimum: {MINIMUM_VERSIONS['nvidia_toolkit']}"
        )

    # NVIDIA driver
    driver_ver = versions.get("nvidia_driver")
    if driver_ver and not version_gte(driver_ver, MINIMUM_VERSIONS["nvidia_driver"]):
        reasons.append(
            f"NVIDIA driver {driver_ver} is below minimum {MINIMUM_VERSIONS['nvidia_driver']}"
        )

    # Docker version
    docker_ver = versions.get("docker")
    if docker_ver and not version_gte(docker_ver, MINIMUM_VERSIONS["docker"]):
        reasons.append(f"Docker {docker_ver} is below minimum {MINIMUM_VERSIONS['docker']}")

    admitted = len(reasons) == 0
    return admitted, reasons


def get_local_versions():
    """Detect component versions on the local host.

    Returns dict of version strings.
    """
    versions = {}

    # runc version
    try:
        r = subprocess.run(["runc", "--version"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            match = re.search(r"runc version (\S+)", r.stdout)
            if match:
                versions["runc"] = match.group(1)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Docker version
    try:
        r = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            versions["docker"] = r.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # NVIDIA driver version
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip():
            versions["nvidia_driver"] = r.stdout.strip().split("\n")[0]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # NVIDIA Container Toolkit version
    try:
        r = subprocess.run(
            ["nvidia-container-toolkit", "--version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0:
            match = re.search(r"(\d+\.\d+\.\d+)", r.stdout + r.stderr)
            if match:
                versions["nvidia_toolkit"] = match.group(1)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        # Fallback: check nvidia-container-runtime
        try:
            r = subprocess.run(
                ["nvidia-container-runtime", "--version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if r.returncode == 0:
                match = re.search(r"(\d+\.\d+\.\d+)", r.stdout)
                if match:
                    versions["nvidia_toolkit"] = match.group(1)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    return versions


# ── Image Allowlist & Validation ──────────────────────────────────────
# Single source of truth for approved container images + validation.

# Approved registries — images MUST come from one of these prefixes.
# IMPORTANT: Each entry should be as narrow as possible to prevent
# untrusted images from bypassing the allowlist.
ALLOWED_IMAGE_REGISTRIES: list[str] = [
    # NVIDIA NGC
    "nvcr.io/nvidia/",
    # Docker Hub — specific trusted namespaces only
    "vllm/",
    "nvidia/cuda:",
    "pytorch/",
    "tensorflow/",
    "huggingface/",
    "runpod/",
    "ollama/",
    "xcelsior/",
    # GitHub Container Registry — specific orgs only
    "ghcr.io/huggingface/",
    "ghcr.io/vllm-project/",
    # Quay.io — specific namespaces only
    "quay.io/jupyter/",
]

# Authoritative image template catalogue.
# Frontend + wizard + API all read from this.
IMAGE_TEMPLATES: list[dict] = [
    {
        "id": "pytorch",
        "label": "PyTorch",
        "image": "nvcr.io/nvidia/pytorch:24.12-py3",
        "default_vram_gb": 24,
        "icon": "🔥",
        "category": "ml",
        "description": "NVIDIA NGC PyTorch with CUDA, cuDNN, and NCCL.",
    },
    {
        "id": "tensorflow",
        "label": "TensorFlow",
        "image": "nvcr.io/nvidia/tensorflow:24.12-tf2-py3",
        "default_vram_gb": 24,
        "icon": "🧠",
        "category": "ml",
        "description": "NVIDIA NGC TensorFlow 2 with CUDA and TensorRT.",
    },
    {
        "id": "vllm",
        "label": "vLLM",
        "image": "vllm/vllm-openai:v0.6.6.post1",
        "default_vram_gb": 24,
        "icon": "⚡",
        "category": "inference",
        "description": "High-throughput LLM serving engine with OpenAI-compatible API.",
    },
    {
        "id": "comfyui",
        "label": "ComfyUI",
        "image": "runpod/comfyui:1.3.0-cuda12.8",
        "default_vram_gb": 12,
        "icon": "🎨",
        "category": "creative",
        "description": "Node-based Stable Diffusion GUI for image generation workflows.",
    },
    {
        "id": "jupyter",
        "label": "Jupyter Lab",
        "image": "quay.io/jupyter/pytorch-notebook:cuda12-latest",
        "default_vram_gb": 8,
        "icon": "📓",
        "category": "dev",
        "description": "Interactive notebook environment with PyTorch and CUDA.",
    },
    {
        "id": "ubuntu",
        "label": "Ubuntu + CUDA",
        "image": "nvidia/cuda:12.4.1-devel-ubuntu22.04",
        "default_vram_gb": 8,
        "icon": "🐧",
        "category": "base",
        "description": "Bare Ubuntu 22.04 with CUDA 12.4 toolkit for custom builds.",
    },
]

_IMAGE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/@-]{1,510}$")
_TAG_RE = re.compile(r":([a-zA-Z0-9._-]+)$")
_DIGEST_RE = re.compile(r"@(sha256:[a-fA-F0-9]{64})$")


def validate_docker_image(
    image: str, *, allow_custom: bool = True, trusted_prefixes: tuple[str, ...] = ()
) -> str:
    """Validate and normalize a Docker image string.

    - Strips whitespace, rejects empty / obviously malicious strings.
    - Checks against ALLOWED_IMAGE_REGISTRIES.
    - Rejects untagged images (implicit :latest) on custom images.
    - Returns the normalized image string on success.
    - Raises ValueError on rejection.
    """
    if not image or not isinstance(image, str):
        raise ValueError("Docker image must be a non-empty string")

    image = image.strip()

    # Reject non-ASCII (prevents homoglyph attacks like Cyrillic і vs Latin i)
    if not image.isascii():
        raise ValueError(f"Docker image contains non-ASCII characters: {image!r}")

    # Reject null bytes, newlines, carriage returns (CLI injection vectors)
    if any(c in image for c in "\x00\n\r"):
        raise ValueError("Docker image contains illegal control characters")

    # Length sanity
    if len(image) > 512:
        raise ValueError("Docker image string too long (max 512 chars)")

    # Normalize to lowercase for consistent registry matching
    image = image.lower()

    # Character safety (same as _SAFE_NAME_RE in scheduler.py)
    if not _IMAGE_NAME_RE.match(image):
        raise ValueError(
            f"Invalid Docker image: {image!r} — only alphanumeric, hyphens, underscores, "
            "dots, colons, slashes, and @ allowed"
        )

    # Reject structural anomalies
    if "//" in image:
        raise ValueError(f"Invalid Docker image: double slash in {image!r}")
    if image.count(":") > 1 and "@" not in image:
        raise ValueError(f"Invalid Docker image: multiple colons in {image!r}")

    # Validate digest format if present
    if "@" in image:
        if not _DIGEST_RE.search(image):
            raise ValueError(
                f"Invalid digest format in {image!r} — expected @sha256:<64 hex chars>"
            )

    # Reject path traversal attempts
    if ".." in image or image.startswith("/") or image.startswith("~"):
        raise ValueError(f"Invalid Docker image path: {image!r}")

    # Check if it's one of our templates — always allowed
    # Templates are compared lowercase since we normalized above
    template_images = {t["image"].lower() for t in IMAGE_TEMPLATES}
    if image in template_images:
        return image

    if not allow_custom:
        raise ValueError(
            f"Custom images not allowed. Use one of: "
            + ", ".join(t["image"] for t in IMAGE_TEMPLATES)
        )

    # Registry allowlist check — strict prefix match, no fallbacks.
    # Docker Hub short-form images (e.g. "pytorch/pytorch:2.1") are matched
    # against ALLOWED_IMAGE_REGISTRIES which includes their namespace prefix.
    # Images without a namespace or from unapproved registries are REJECTED.
    # `trusted_prefixes` is for references the caller has already authorised by
    # other means: a snapshot the platform itself pushed to its own registry,
    # launched by its owner (core/snapshot_image_access.py). Never user input.
    registry_ok = any(
        image.startswith(prefix.lower())
        for prefix in (*ALLOWED_IMAGE_REGISTRIES, *(p for p in trusted_prefixes if p))
    )
    if not registry_ok:
        raise ValueError(
            f"Docker image {image!r} is not from an approved registry. "
            f"Approved prefixes: {', '.join(ALLOWED_IMAGE_REGISTRIES)}"
        )

    # Warn against :latest on custom images (not blocked, but logged)
    tag_match = _TAG_RE.search(image)
    if not tag_match or tag_match.group(1) == "latest":
        log.warning(
            "Image %s uses :latest or no tag — consider pinning to a specific version",
            image,
        )

    return image


def get_image_templates() -> list[dict]:
    """Return the authoritative image template list."""
    return [dict(t) for t in IMAGE_TEMPLATES]


def probe_image_exists(image: str, *, timeout: float = 5.0) -> str | None:
    """Probe a container registry to verify the image tag actually exists.

    Returns a human-readable error string if we can PROVE the image does not
    exist (e.g. 404 on the manifest endpoint). Returns None if the image
    exists OR if we cannot determine (network error, auth failure, rate
    limit, non-Docker-Hub registry we don't know how to probe, etc.).

    This is a best-effort pre-validation. Fail-open on every ambiguous case
    so we never block a legitimate submission due to a registry hiccup.
    Catches common user typos (wrong Ubuntu version, CUDA minor, etc.)
    before the job hits the queue and wastes ~30s of pull time.
    """
    try:
        import urllib.parse
        import requests  # type: ignore
    except Exception:
        return None

    if not image or "@" in image:
        # Digest-pinned references are too expensive to probe and almost
        # always correct. Fail-open.
        return None

    # Parse repo and tag (image was already normalized to lowercase upstream).
    ref = image.strip()
    if ":" in ref.rsplit("/", 1)[-1]:
        repo_part, tag = ref.rsplit(":", 1)
    else:
        repo_part, tag = ref, "latest"

    # We only know how to probe Docker Hub (registry-1.docker.io) and ghcr.io
    # via the v2 token-auth flow. For other registries we fail-open.
    if repo_part.startswith("ghcr.io/"):
        registry = "ghcr.io"
        repo = repo_part[len("ghcr.io/") :]
        token_url = (
            f"https://ghcr.io/token?service=ghcr.io&scope="
            f"repository:{urllib.parse.quote(repo, safe='/')}:pull"
        )
        manifest_host = "ghcr.io"
    elif "/" in repo_part and "." in repo_part.split("/", 1)[0]:
        # Third-party registry (e.g. nvcr.io, gcr.io) — not supported here.
        return None
    else:
        registry = "docker.io"
        # Docker Hub official images live under library/<name>
        repo = repo_part if "/" in repo_part else f"library/{repo_part}"
        token_url = (
            f"https://auth.docker.io/token?service=registry.docker.io&scope="
            f"repository:{urllib.parse.quote(repo, safe='/')}:pull"
        )
        manifest_host = "registry-1.docker.io"

    try:
        tok_r = requests.get(token_url, timeout=timeout)
        if tok_r.status_code != 200:
            return None
        token = tok_r.json().get("token") or tok_r.json().get("access_token")
        if not token:
            return None

        url = f"https://{manifest_host}/v2/{repo}/manifests/{urllib.parse.quote(tag, safe='')}"
        r = requests.head(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": (
                    "application/vnd.docker.distribution.manifest.v2+json, "
                    "application/vnd.docker.distribution.manifest.list.v2+json, "
                    "application/vnd.oci.image.manifest.v1+json, "
                    "application/vnd.oci.image.index.v1+json"
                ),
            },
            timeout=timeout,
            allow_redirects=True,
        )
        if r.status_code == 404:
            return (
                f"Docker image '{image}' not found on {registry}. "
                f"Check the tag — this repo/tag combination does not exist."
            )
        if r.status_code == 401:
            # Private repo or bad token — we can't verify, fail-open.
            return None
        # 200, 307, 429, 5xx, etc. → fail-open.
        return None
    except Exception:
        return None


# ── Layer 2: Least Privilege Container Configuration ──────────────────
# Enforce rootless, no-privileged, no-new-privileges, cap-drop ALL

# Default egress allowlist for containers (Layer 3)
DEFAULT_EGRESS_ALLOWLIST = [
    # Package registries
    "pypi.org",
    "files.pythonhosted.org",
    "registry.npmjs.org",
    # Model/data registries
    "huggingface.co",
    "*.huggingface.co",
    "github.com",
    "*.githubusercontent.com",
    # Container registries
    "registry-1.docker.io",
    "auth.docker.io",
    "production.cloudflare.docker.com",
    "ghcr.io",
    # Cloud storage
    "*.s3.amazonaws.com",
    "s3.amazonaws.com",
    "storage.googleapis.com",
    # DNS
    "dns.google",
]


def container_cpu_limit(host_cpus: int | None = None) -> str:
    """Docker --cpus value: what the host has, less what it keeps for itself.

    The ceiling is min(16, os.cpu_count()) so towers with 12 logical CPUs do
    not fail container create with "range of CPUs is from 0.01 to 12.00". A
    host with four or more CPUs then holds one back (CVP-01 T-20): with none
    held back a single tenant could peg every core, and the worker, its
    heartbeat and the provider's own desktop compete with it for time.
    `XCELSIOR_HOST_CPU_RESERVE` overrides the reserve.
    """
    ceiling = int(os.environ.get("XCELSIOR_CONTAINER_CPUS_MAX", "16"))
    available = host_cpus if host_cpus and host_cpus > 0 else (os.cpu_count() or ceiling)
    available = int(available)
    try:
        reserve = int(os.environ["XCELSIOR_HOST_CPU_RESERVE"])
    except (KeyError, ValueError):
        reserve = 1 if available >= 4 else 0
    return str(max(1, min(ceiling, available - max(0, reserve))))


#: Relative CPU weight of a tenant container. Docker's default is 1024, the
#: same as every other service on the host; half of that means the worker and
#: the provider's own processes win when cores are contended, and tenants
#: still share fairly among themselves.
CONTAINER_CPU_SHARES = 512

_GIB = 1024**3


def _host_memory_bytes() -> int | None:
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def container_memory_limit(host_bytes: int | None = None, share: float = 1.0) -> str:
    """Docker --memory value sized from the host's RAM (CVP-01 T-18).

    The limit used to be a constant 32 GiB. On a 16 GiB provider machine that
    is no limit: the kernel OOM killer, not Docker, chose what died, and it
    could choose the worker or the provider's session. The host now keeps
    max(2 GiB, 1/8 of RAM) and a container gets its `share` of the rest
    (GPUs leased / GPUs on the host), never more than
    `XCELSIOR_CONTAINER_MEMORY_MAX_GB` (32). Unknown RAM keeps the ceiling.
    """
    try:
        ceiling = max(1, int(os.environ.get("XCELSIOR_CONTAINER_MEMORY_MAX_GB", "32"))) * _GIB
    except ValueError:
        ceiling = 32 * _GIB
    total = host_bytes if host_bytes and host_bytes > 0 else _host_memory_bytes()
    if not total:
        return f"{ceiling // (1024**2)}m"
    usable = total - max(2 * _GIB, total // 8)
    share = min(1.0, max(0.0, float(share))) or 1.0
    limit = min(ceiling, int(usable * share))
    return f"{max(512, limit // (1024**2))}m"


#: The user a batch container runs as. Its root is read-only.
BATCH_UID = 1000
BATCH_GID = 1000

#: What a home path may be to become a tmpfs mount: absolute, no ``..``, and
#: nothing Docker's ``--tmpfs PATH:OPTIONS`` syntax would read as a separator.
_HOME_PATH_RE = re.compile(r"/[A-Za-z0-9._@+-]+(?:/[A-Za-z0-9._@+-]+)*")


def batch_home_tmpfs(home: str) -> str:
    """The ``--tmpfs`` value that gives a batch container a home it can write.

    A batch container runs as BATCH_UID on a read-only root, so a home that is
    part of the image cannot be written: Jupyter's images exit at start
    ("Read-only file system: '/home/jovyan/.local'", 2026-12-07). A tmpfs on
    /home is not enough, because the working directory under it is recreated
    by root and stays unwritable; the tmpfs goes on the home itself, owned by
    the batch user. It is bounded like the interactive /home, exec is allowed
    (Python's user site loads compiled modules from it), and suid is not.
    """
    if not _HOME_PATH_RE.fullmatch(home) or ".." in home.split("/"):
        raise ValueError(f"not a home directory a tmpfs can go on: {home!r}")
    return f"{home}:rw,nosuid,nodev,size=1g,uid={BATCH_UID},gid={BATCH_GID},mode=0700"


def build_secure_docker_args(
    image,
    container_name,
    gpu=True,
    num_gpus=0,
    runtime="runsc",
    egress_allowlist=None,
    extra_args=None,
    environment=None,
    volumes=None,
    labels=None,
    command=None,
    interactive=False,
    gpu_device_uuids=None,
    memory_share=1.0,
    disk_quota_gb=None,
    writable_home=None,
    model_cache_volume=None,
):
    """Build Docker run arguments with defense-in-depth security.

    Implements:
    - Non-root execution (USER 1000:1000)
    - No privileged mode
    - No new privileges (prevent setuid/setgid escalation)
    - Drop all capabilities, add back only what's needed
    - Read-only root filesystem (batch mode only)
    - Tmpfs for /tmp
    - Memory limits
    - Optional gVisor runtime (runsc)
    - Optional GPU access (--gpus, not --privileged)
    - Fenced physical GPU UUID selection
    - Interactive mode: writable filesystem for SSH/dev use
    - Batch mode: ``writable_home``, when given, is the image's home and gets an
      empty, bounded tmpfs owned by the batch user (see batch_home_tmpfs)
    """
    args = ["docker", "run", "-d"]

    # Container identity
    args.extend(["--name", container_name])
    if labels:
        _LABEL_KEY_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")
        for key, value in labels.items():
            if not _LABEL_KEY_RE.match(str(key)):
                raise ValueError(f"Invalid label name: {key!r}")
            args.extend(["--label", f"{key}={value}"])

    # Security: no privileged, no new privileges
    args.append("--security-opt=no-new-privileges")

    # Docker applies the default seccomp profile automatically (CIS 5.21)

    # Security: drop all capabilities, add back minimums
    # Interactive GPU containers need capabilities for CUDA and root for setup
    args.extend(["--cap-drop", "ALL"])
    if interactive:
        for capability in (
            "CHOWN",
            "DAC_OVERRIDE",
            "FOWNER",
            "FSETID",
            "KILL",
            "SETGID",
            "SETUID",
            "NET_BIND_SERVICE",
            "SYS_CHROOT",
            "AUDIT_WRITE",
            "SETFCAP",
        ):
            args.extend(["--cap-add", capability])

    # Security: read-only root filesystem + tmpfs for writable dirs (batch only)
    # Interactive containers need writable FS for user workflows (SSH, package installs)
    if not interactive:
        args.append("--read-only")
    args.extend(["--tmpfs", "/tmp:rw,noexec,nosuid,size=1g"])
    args.extend(["--tmpfs", "/var/tmp:rw,noexec,nosuid,size=512m"])

    # Security: non-root user (batch only — interactive containers need root for CUDA)
    if not interactive:
        args.extend(["--user", f"{BATCH_UID}:{BATCH_GID}"])
        if writable_home:
            args.extend(["--tmpfs", batch_home_tmpfs(writable_home)])

    # Security: disable Dockerfile HEALTHCHECK override (CIS 5.14)
    args.append("--no-healthcheck")

    # GPU access (via --gpus, NOT --privileged)
    if gpu:
        if (
            not isinstance(gpu_device_uuids, (list, tuple))
            or not 1 <= len(gpu_device_uuids) <= 64
            or any(
                not isinstance(u, str) or not re.fullmatch(r"GPU-[A-Za-z0-9-]{1,100}", u)
                for u in gpu_device_uuids
            )
            or len(set(gpu_device_uuids)) != len(gpu_device_uuids)
            or type(num_gpus) is not int
            or num_gpus not in (0, len(gpu_device_uuids))
        ):
            raise ValueError("GPU access requires the exact reserved physical GPU UUIDs")
        devices = ",".join(gpu_device_uuids)
        # Docker parses this value as CSV even when invoked without a shell.
        args.extend(["--gpus", f'"device={devices}"'])
        environment = dict(environment or {})
        environment["NVIDIA_VISIBLE_DEVICES"] = devices

    # Sandboxed runtime (gVisor)
    if runtime and runtime != "runc":
        args.extend(["--runtime", runtime])

    # Resource limits
    memory = container_memory_limit(share=memory_share)
    args.extend(["--memory", memory])
    args.extend(["--memory-swap", memory])
    args.extend(["--pids-limit", "4096"])
    args.extend(["--cpus", container_cpu_limit()])
    args.extend(["--cpu-shares", str(CONTAINER_CPU_SHARES)])
    # Only where the host's storage driver enforces it (overlay2 on xfs with
    # project quotas); anywhere else Docker refuses to create the container.
    # The caller decides: see worker_agent.container_disk_quota_gb.
    if disk_quota_gb:
        args.extend(["--storage-opt", f"size={int(disk_quota_gb)}g"])
    args.extend(["--ulimit", "nofile=65535:65535"])
    # No nproc ulimit: RLIMIT_NPROC counts every process of the UID on the
    # whole host, and batch containers run as 1000:1000, the desktop user on a
    # host its owner also uses. With 7,000 of that user's threads running, a
    # 4096 cap made every exec fail with EAGAIN before vLLM started
    # (2026-12-02). --pids-limit above bounds the container's own processes.

    # Shared memory for ML workloads (PyTorch DataLoader, NCCL)
    args.extend(["--shm-size", "1g"])

    # Restart policy (prevent crash-loop resource exhaustion, CIS 5.14)
    args.extend(["--restart", "on-failure:3"])

    # Environment variables
    if gpu and runtime == "runsc":
        # NGC images advertise video, which nvproxy disallows by default.
        # Default to compute: utility also injects nvidia-persistenced's host
        # socket, which currently prevents gVisor's gofer from starting.
        # Explicit requests outside nvproxy's boundary fail before Docker runs.
        environment = dict(environment or {})
        requested = environment.get("NVIDIA_DRIVER_CAPABILITIES", "compute")
        if not set(str(requested).split(",")) <= {"compute", "utility"}:
            raise ValueError("gVisor GPU jobs support compute and utility driver capabilities only")
        environment["NVIDIA_DRIVER_CAPABILITIES"] = requested
    _ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    if environment:
        for key, val in environment.items():
            if not _ENV_KEY_RE.match(str(key)):
                raise ValueError(f"Invalid environment variable name: {key!r}")
            args.extend(["-e", f"{key}={val}"])

    # Volume mounts (read-only by default)
    # Security: validate volume paths to prevent arbitrary host path mounts
    _ALLOWED_VOLUME_PREFIXES = (
        "/mnt/xcelsior-volumes/",
        "/mnt/xcelsior-nfs/",
        os.environ.get("XCELSIOR_VOLUME_DIR", "/mnt/xcelsior/volumes").rstrip("/") + "/",
    )
    if volumes:
        for vol in volumes:
            # Parse host path from "host_path:container_path[:mode]"
            host_path = vol.split(":")[0] if ":" in vol else vol
            # Reject null bytes (can cause path truncation)
            if "\x00" in host_path:
                raise ValueError(f"Volume path contains null byte: {host_path!r}")
            # Reject path traversal
            if ".." in host_path:
                raise ValueError(f"Volume path contains '..': {host_path!r}")
            # Prefix check on normalized path first (realpath can hang on stale NFS/autofs).
            normalized = os.path.normpath(os.path.abspath(host_path))
            if not normalized.startswith(_ALLOWED_VOLUME_PREFIXES):
                raise ValueError(f"Volume host path {host_path!r} is outside allowed prefixes")
            if normalized.startswith("/mnt/xcelsior-nfs/"):
                resolved = normalized
            elif os.path.lexists(normalized):
                try:
                    resolved = os.path.realpath(normalized)
                except OSError:
                    resolved = normalized
            else:
                resolved = normalized
            if not resolved.startswith(_ALLOWED_VOLUME_PREFIXES):
                raise ValueError(f"Volume host path {host_path!r} is outside allowed prefixes")
            if ":" in vol and not vol.endswith(":ro") and not vol.endswith(":rw"):
                vol += ":ro"
            args.extend(["-v", vol])

    # The one named volume a job may get: its owner's host-local copy of a
    # model (worker_nvme_cache.prepare_model_cache), only ever at the cache
    # mount. Every other volume is a host path under the prefixes above.
    if model_cache_volume is not None:
        if not re.fullmatch(r"xcl-model-cache-[0-9a-f]{24}", str(model_cache_volume)):
            raise ValueError(f"Model cache volume {model_cache_volume!r} is not one")
        args.extend(["--mount", f"type=volume,src={model_cache_volume},dst=/xcelsior-cache"])

    # Extra args (e.g., network settings)
    if extra_args:
        args.extend(extra_args)

    # Image
    args.append(image)

    # Command
    if command:
        if isinstance(command, list):
            args.extend(command)
        else:
            args.append(command)

    return args


#: TCP ports that mining pools conventionally listen on. The restricted
#: egress rules drop them, and the worker's resource-abuse response
#: (mining_response.py, CVP-01 §3 signal S3) reads them to recognise a
#: long-lived connection from a funded container to a pool.
MINING_POOL_PORTS = (3333, 4444, 5555, 7777, 8888, 9999, 14444, 14433)


def build_egress_iptables_rules(container_id, allowlist=None, strict=True):
    """Generate iptables rules for default-deny egress with allowlist.

    Per REPORT_XCELSIOR_TECHNICAL_FINAL.md Step 8:
    "Default-deny outbound networking with allowlists for common
    package/model registries as needed."

    This creates network isolation to prevent:
    - Cryptomining pool connections (Stratum protocol)
    - Data exfiltration
    - C2 communication

    Args:
        container_id: Docker container name or ID.
        allowlist: List of allowed domains (uses DEFAULT_EGRESS_ALLOWLIST if None).
        strict: If True (default), set OUTPUT policy to DROP (default-deny).
                Set to False for mining-port-block-only mode.

    Returns list of iptables command strings.
    """
    # Validate container_id to prevent command injection
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.\-]*", container_id):
        raise ValueError(f"Invalid container_id: {container_id!r}")

    allowlist = allowlist or DEFAULT_EGRESS_ALLOWLIST
    rules = []

    # Allow DNS (needed for domain resolution)
    rules.append(f"docker exec {container_id} " "iptables -A OUTPUT -p udp --dport 53 -j ACCEPT")
    rules.append(f"docker exec {container_id} " "iptables -A OUTPUT -p tcp --dport 53 -j ACCEPT")

    # Allow established connections
    rules.append(
        f"docker exec {container_id} "
        "iptables -A OUTPUT -m state --state ESTABLISHED,RELATED -j ACCEPT"
    )

    # Allow loopback
    rules.append(f"docker exec {container_id} " "iptables -A OUTPUT -o lo -j ACCEPT")

    # Allow HTTPS/HTTP to allowlisted domains
    # Note: iptables works on IPs; in practice use Docker network policy
    # or DNS-based proxy. These rules permit ports 80/443 broadly —
    # combine with mining pool port blocks for defense-in-depth.
    rules.append(f"docker exec {container_id} " "iptables -A OUTPUT -p tcp --dport 443 -j ACCEPT")
    rules.append(f"docker exec {container_id} " "iptables -A OUTPUT -p tcp --dport 80 -j ACCEPT")

    # Block common mining pool ports (Stratum protocol)
    for port in MINING_POOL_PORTS:
        rules.append(
            f"docker exec {container_id} " f"iptables -A OUTPUT -p tcp --dport {port} -j DROP"
        )

    # Default-deny: drop all other outbound traffic
    # This is the core of "default-deny egress with allowlists"
    if strict:
        rules.append(f"docker exec {container_id} " "iptables -P OUTPUT DROP")

    return rules


# ── Layer 3: Cryptomining Detection ──────────────────────────────────
# Mining heuristic: GPU_UTIL > 95% AND PCIE_TX < threshold for > 5 min

MINING_GPU_UTIL_THRESHOLD = float(os.environ.get("XCELSIOR_MINING_GPU_UTIL", "95"))
MINING_PCIE_TX_THRESHOLD = float(os.environ.get("XCELSIOR_MINING_PCIE_TX_MB", "5"))
MINING_DURATION_THRESHOLD = int(os.environ.get("XCELSIOR_MINING_DURATION_SEC", "300"))


def check_mining_heuristic(gpu_stats):
    """Check if GPU utilization pattern matches cryptomining signature.

    Mining signature: High compute (>95%), high memory, low PCIe TX (<5MB/s).
    Legitimate training: Bursty compute, high PCIe bus usage for data shuffling.

    Args:
        gpu_stats: dict with 'utilization', 'memory_util', 'pcie_tx_mb_s'

    Returns:
        (is_mining: bool, confidence: float, reason: str)
    """
    util = gpu_stats.get("utilization", 0)
    mem_util = gpu_stats.get("memory_util", 0)
    pcie_tx = gpu_stats.get("pcie_tx_mb_s", 999)

    if util > MINING_GPU_UTIL_THRESHOLD and pcie_tx < MINING_PCIE_TX_THRESHOLD:
        confidence = min(1.0, (util - 90) / 10 * (1 - pcie_tx / MINING_PCIE_TX_THRESHOLD))
        return (
            True,
            confidence,
            (
                f"GPU util={util}% mem={mem_util}% pcie_tx={pcie_tx}MB/s — "
                f"matches mining signature (high compute, low PCIe)"
            ),
        )

    return False, 0.0, "Normal GPU usage pattern"


def get_gpu_telemetry():
    """Query GPU telemetry used in mining detection.

    Uses NVML (pynvml) when available per REPORT_FEATURE_1.md:
    "avoid calling the nvidia-smi binary... use Python bindings to
    interact with libnvidia-ml.so directly."

    Falls back to nvidia-smi subprocess if NVML is not initialized.
    Returns list of dicts with utilization stats per GPU.
    """
    try:
        from nvml_telemetry import collect_all_gpus, is_nvml_available

        if is_nvml_available():
            return collect_all_gpus()
    except ImportError:
        pass
    try:
        from nvml_telemetry import is_offered
    except ImportError:  # an older nvml_telemetry: every GPU, as it offered then

        def is_offered(gpu_uuid) -> bool:
            return True

    # Legacy fallback: nvidia-smi subprocess
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,utilization.memory,"
                "pcie.link.gen.current,pcie.link.width.current,"
                "power.draw,temperature.gpu,uuid",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return []

        gpus = []
        for line in result.stdout.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 8 and is_offered(parts[7]):
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "utilization": float(parts[1]),
                        "memory_util": float(parts[2]),
                        "pcie_gen": parts[3],
                        "pcie_width": parts[4],
                        "power_draw_w": float(parts[5]) if parts[5] != "[N/A]" else 0,
                        "temperature_c": float(parts[6]),
                        "pcie_tx_mb_s": 0,
                    }
                )
        return gpus

    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        return []


# ── Layer 4: Runtime Selection ────────────────────────────────────────

# gVisor (runsc) with nvproxy for GPU passthrough
# Supported GPU families: T4, A100, A10G, L4, H100 (official)
# Consumer GPUs (RTX 3090/4090) on same microarchitectures "likely work"

GVISOR_SUPPORTED_GPUS = {
    "T4",
    "A100",
    "A10G",
    "L4",
    "H100",
    # Consumer cards on supported microarchitectures (unofficial but likely to work)
    "RTX 3060",
    "RTX 3070",
    "RTX 3080",
    "RTX 3090",
    "RTX 4060",
    "RTX 4070",
    "RTX 4080",
    "RTX 4090",
    "RTX 2060",
    "RTX 2070",
    "RTX 2080",
}

GVISOR_RELEASE_URL = "https://storage.googleapis.com/gvisor/releases/release/latest/x86_64"


def _run_privileged(cmd: list[str], **kwargs):
    """Run a command as root, using passwordless sudo when needed."""
    if os.geteuid() == 0:
        return subprocess.run(cmd, **kwargs)
    return subprocess.run(["sudo", "-n", *cmd], **kwargs)


def _chmod_privileged(path: str, mode: int) -> None:
    if os.geteuid() == 0:
        os.chmod(path, mode)
        return
    octal_mode = oct(mode)[-3:]
    subprocess.run(["sudo", "-n", "chmod", octal_mode, path], check=False, timeout=10)


def install_gvisor(enable_nvproxy=True):
    """Auto-install gVisor (runsc) runtime with optional nvproxy for GPU passthrough.

    Steps:
    1. Download runsc + containerd-shim-runsc-v1 binaries
    2. Install to /usr/local/bin
    3. Configure Docker daemon to register runsc runtime
    4. Restart Docker to pick up new runtime

    Returns (success: bool, message: str).
    """
    if is_gvisor_available():
        return True, "gVisor already installed"

    log.info("Installing gVisor (runsc) runtime...")

    if os.geteuid() != 0:
        try:
            probe = subprocess.run(["sudo", "-n", "true"], capture_output=True, timeout=5)
            if probe.returncode != 0:
                return False, "gVisor install requires root or passwordless sudo (NOPASSWD)"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False, "gVisor install requires root or passwordless sudo"

    try:
        # 1. Download runsc binary
        log.info("Downloading runsc binary...")
        dl_runsc = _run_privileged(
            ["wget", "-q", f"{GVISOR_RELEASE_URL}/runsc", "-O", "/usr/local/bin/runsc"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if dl_runsc.returncode != 0:
            return False, f"Failed to download runsc: {dl_runsc.stderr.strip()}"

        # 2. Download containerd-shim-runsc-v1
        log.info("Downloading containerd-shim-runsc-v1...")
        dl_shim = _run_privileged(
            [
                "wget",
                "-q",
                f"{GVISOR_RELEASE_URL}/containerd-shim-runsc-v1",
                "-O",
                "/usr/local/bin/containerd-shim-runsc-v1",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if dl_shim.returncode != 0:
            return False, f"Failed to download containerd-shim: {dl_shim.stderr.strip()}"

        # 3. Make executable
        _chmod_privileged("/usr/local/bin/runsc", 0o755)
        _chmod_privileged("/usr/local/bin/containerd-shim-runsc-v1", 0o755)

        # 4. Configure Docker daemon with runsc runtime
        daemon_config_path = "/etc/docker/daemon.json"
        daemon_config = {}
        if os.path.exists(daemon_config_path):
            with open(daemon_config_path) as f:
                daemon_config = json.load(f)

        runtimes = daemon_config.get("runtimes", {})
        runsc_opts = ["--network=sandbox", "--debug-log=/var/log/runsc/"]

        if enable_nvproxy:
            runsc_opts.append("--nvproxy")
            log.info("Enabling nvproxy for GPU passthrough")

        runtimes["runsc"] = {
            "path": "/usr/local/bin/runsc",
            "runtimeArgs": runsc_opts,
        }
        daemon_config["runtimes"] = runtimes

        if os.geteuid() == 0:
            os.makedirs(os.path.dirname(daemon_config_path), exist_ok=True)
            with open(daemon_config_path, "w") as f:
                json.dump(daemon_config, f, indent=2)
        else:
            import tempfile

            with tempfile.NamedTemporaryFile("w", delete=False, suffix=".json") as tmp:
                json.dump(daemon_config, tmp, indent=2)
                tmp_path = tmp.name
            _run_privileged(["mkdir", "-p", os.path.dirname(daemon_config_path)], timeout=10)
            _run_privileged(["cp", tmp_path, daemon_config_path], timeout=10)
            os.unlink(tmp_path)

        # 5. Create log directory for runsc
        if os.geteuid() == 0:
            os.makedirs("/var/log/runsc", exist_ok=True)
        else:
            _run_privileged(["mkdir", "-p", "/var/log/runsc"], timeout=10)

        # 6. Restart Docker to pick up new runtime
        log.info("Restarting Docker to register runsc runtime...")
        restart = _run_privileged(
            ["systemctl", "restart", "docker"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if restart.returncode != 0:
            log.warning(
                "Docker restart failed: %s — runtime may not be active", restart.stderr.strip()
            )

        # 7. Verify installation
        time.sleep(2)
        if is_gvisor_available():
            log.info("gVisor (runsc) installed and verified successfully")
            return True, (
                "gVisor installed successfully with nvproxy"
                if enable_nvproxy
                else "gVisor installed successfully"
            )
        else:
            return False, "gVisor binaries installed but runsc not responding"

    except subprocess.TimeoutExpired:
        return False, "gVisor installation timed out"
    except Exception as e:
        return False, f"gVisor installation failed: {e}"


def is_gvisor_available():
    """Check if gVisor (runsc) runtime is installed and available."""
    try:
        r = subprocess.run(["runsc", "--version"], capture_output=True, text=True, timeout=5)
        return r.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def recommend_runtime(gpu_model):
    """Recommend the best available container runtime for a GPU.

    Priority:
    1. gVisor (runsc) with nvproxy if available and GPU supported
    2. Standard runc with hardening

    Returns (runtime_name, reason).
    """
    if is_gvisor_available():
        # Check if GPU is in supported list
        for supported in GVISOR_SUPPORTED_GPUS:
            if supported.lower() in gpu_model.lower():
                return "runsc", f"gVisor with nvproxy (GPU {gpu_model} supported)"

        return "runsc", f"gVisor (GPU {gpu_model} not officially supported, may work)"

    return "runc", "Standard runc (gVisor not available — apply hardening)"


# ── Admission Controller ─────────────────────────────────────────────


def admit_node(host_id, versions, gpu_model=None, *, attestation=None):
    """Full admission control check for a node.

    Combines version gating, runtime recommendation, and security posture.

    Returns:
        (admitted: bool, details: dict)
    """
    admitted, reasons = check_node_versions(versions)

    runtime, runtime_reason = recommend_runtime(gpu_model or "unknown")

    details = {
        "host_id": host_id,
        "admitted": admitted,
        "versions": versions,
        "rejection_reasons": reasons,
        "recommended_runtime": runtime,
        "runtime_reason": runtime_reason,
        "checked_at": time.time(),
    }

    if attestation:
        from host_attestation import merge_attestation_into_admission, validate_attestation

        merge_attestation_into_admission(details, attestation)
        att_ok, att_reasons = validate_attestation(details.get("attestation") or {})
        if not att_ok:
            admitted = False
            reasons.extend(att_reasons)
            details["rejection_reasons"] = reasons
            details["admitted"] = False

    if admitted:
        log.info(
            "NODE ADMITTED host=%s runtime=%s versions=%s",
            host_id,
            runtime,
            json.dumps(versions),
        )
    else:
        log.warning(
            "NODE REJECTED host=%s reasons=%s",
            host_id,
            "; ".join(reasons),
        )

    return admitted, details


# ── Layer 5: MIG-Aware Scheduling ─────────────────────────────────────
# A100/H100 Multi-Instance GPU support. gVisor nvproxy does NOT expose
# /dev/nvidia-caps/*, so MIG hosts must use runc + strict seccomp.

MIG_CAPABLE_MODELS = {"A100", "H100", "A30"}


def detect_mig_capability():
    """Detect MIG capability on the local host via nvidia-smi.

    Returns:
        dict with 'mig_capable', 'mig_enabled', 'mig_partitions'
    """
    result = {"mig_capable": False, "mig_enabled": False, "mig_partitions": []}
    try:
        r = subprocess.run(
            ["nvidia-smi", "mig", "-lgi"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0 and "GPU instance ID" in r.stdout:
            result["mig_capable"] = True
            result["mig_enabled"] = True
            for line in r.stdout.strip().split("\n"):
                if "MIG" in line or "GI" in line:
                    result["mig_partitions"].append(line.strip())
        elif "not supported" not in (r.stdout + r.stderr).lower():
            # MIG capable but not enabled
            result["mig_capable"] = True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return result


def select_runtime_for_host(gpu_model, mig_info=None):
    """Choose container runtime based on GPU type and MIG state.

    Key insight: gVisor's nvproxy does NOT support MIG partitions.
    - MIG-enabled hosts → runc + strict seccomp + apparmor
    - Consumer GPUs → gVisor (runsc)
    """
    if mig_info and mig_info.get("mig_enabled"):
        return "runc", "MIG enabled — gVisor nvproxy incompatible with /dev/nvidia-caps/*"

    model_upper = (gpu_model or "").upper()
    for mig_model in MIG_CAPABLE_MODELS:
        if mig_model in model_upper:
            if mig_info and mig_info.get("mig_capable") and not mig_info.get("mig_enabled"):
                return (
                    "runc",
                    f"{mig_model} detected but MIG not enabled — using runc for MIG readiness",
                )
            return "runsc", f"{mig_model} without MIG — gVisor compatible"

    return "runsc", "Consumer GPU — gVisor (runsc) recommended"


def build_mig_docker_args(mig_partition_id, base_args=None):
    """Add MIG-specific device selection to Docker args.

    Uses NVIDIA_VISIBLE_DEVICES=MIG-<uuid> to pin container to a
    specific MIG partition instead of using --gpus all.
    """
    args = list(base_args or [])
    # Remove any existing --gpus flags (MIG uses env var instead)
    cleaned = []
    skip_next = False
    for a in args:
        if skip_next:
            skip_next = False
            continue
        if a == "--gpus":
            skip_next = True
            continue
        cleaned.append(a)
    cleaned.extend(["-e", f"NVIDIA_VISIBLE_DEVICES={mig_partition_id}"])
    cleaned.extend(["-e", "NVIDIA_MIG_CONFIG_DEVICES=all"])
    return cleaned


# ── Layer 6: Secrets Injection ────────────────────────────────────────
# Encrypt user secrets at rest; inject via tmpfs at container start.


def encrypt_secret(plaintext):
    """Encrypt a secret value for storage in the database.

    Args:
        plaintext: str or bytes to encrypt

    Returns:
        base64-encoded ciphertext string
    """
    if isinstance(plaintext, str):
        plaintext = plaintext.encode("utf-8")
    return _get_fernet().encrypt(plaintext).decode("ascii")


def decrypt_secret(ciphertext):
    """Decrypt a previously encrypted secret.

    Args:
        ciphertext: base64-encoded string from encrypt_secret()

    Returns:
        decrypted plaintext string
    """
    if isinstance(ciphertext, str):
        ciphertext = ciphertext.encode("ascii")
    try:
        return _get_fernet().decrypt(ciphertext).decode("utf-8")
    except InvalidToken as exc:
        raise ValueError(
            "Stored secret could not be decrypted — encryption key may have changed"
        ) from exc


def build_secrets_mount_args(user_secrets, container_name):
    """Build Docker args to inject secrets via tmpfs mount.

    Secrets are written to a tmpfs (never persisted to disk) at
    /run/secrets inside the container. Destroyed on container stop.

    Args:
        user_secrets: dict of {name: encrypted_value}
        container_name: Docker container name

    Returns:
        (extra_docker_args, post_start_commands)
        - extra_docker_args: list of args to add to docker run
        - post_start_commands: list of shell commands to run after start
    """
    extra_args = [
        "--mount",
        "type=tmpfs,destination=/run/secrets,tmpfs-size=10m,tmpfs-mode=0500",
    ]
    # Environment variables for simple secrets (HF_TOKEN, WANDB_API_KEY)
    env_args = []
    post_cmds = []

    for name, encrypted_val in user_secrets.items():
        try:
            plaintext = decrypt_secret(encrypted_val)
        except Exception:
            log.warning("Failed to decrypt secret %s for container %s", name, container_name)
            continue

        # Common secrets go as env vars for compatibility
        safe_name = re.sub(r"[^A-Za-z0-9_]", "_", name).upper()
        env_args.extend(["-e", f"{safe_name}={plaintext}"])

        # Also write to /run/secrets/<name> file
        # Must be done after container start since tmpfs is empty at create
        escaped = plaintext.replace("'", "'\\''")
        post_cmds.append(
            f"docker exec {container_name} sh -c 'echo -n '\"'\"'{escaped}'\"'\"' > /run/secrets/{safe_name} && chmod 400 /run/secrets/{safe_name}'"
        )

    return extra_args + env_args, post_cmds


# ── Layer 7: Per-Container Bandwidth Limiting ─────────────────────────
# tc qdisc rate limiting per container network namespace.

DEFAULT_BANDWIDTH_MBPS = int(os.environ.get("XCELSIOR_CONTAINER_BW_MBPS", "100"))


def build_bandwidth_limit_commands(container_id, mbps=None):
    """Generate tc commands to rate-limit a container's network.

    Uses Token Bucket Filter (tbf) on the container's veth interface.

    Args:
        container_id: Docker container name or ID
        mbps: Bandwidth limit in Mbps (default: 100)

    Returns:
        list of shell command strings
    """
    mbps = mbps or DEFAULT_BANDWIDTH_MBPS
    rate = f"{mbps}mbit"
    burst = f"{max(mbps // 10, 1)}mbit"
    latency = "50ms"

    return [
        # Get container PID and veth interface
        f"PID=$(docker inspect -f '{{{{.State.Pid}}}}' {container_id})",
        f"VETH=$(ip link | grep -oP 'veth[a-f0-9]+(?=@)' | while read v; do "
        f"  ip link show $v 2>/dev/null | grep -q 'link-netns' && echo $v; done | head -1)",
        f"tc qdisc add dev $VETH root tbf rate {rate} burst {burst} latency {latency} 2>/dev/null || "
        f"tc qdisc change dev $VETH root tbf rate {rate} burst {burst} latency {latency}",
    ]


# ── Security Audit Helpers ────────────────────────────────────────────


def audit_container_security(container_id):
    """Run a quick security audit on a running container.

    Checks: privileged mode, capabilities, user, read-only FS, etc.
    Returns dict of audit findings.
    """
    findings = {}
    try:
        r = subprocess.run(
            ["docker", "inspect", container_id],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode != 0:
            return {"error": f"Cannot inspect container: {r.stderr.strip()}"}

        info = json.loads(r.stdout)[0]
        hc = info.get("HostConfig", {})

        findings["privileged"] = hc.get("Privileged", False)
        findings["user"] = info.get("Config", {}).get("User", "root")
        findings["read_only_rootfs"] = hc.get("ReadonlyRootfs", False)
        findings["no_new_privileges"] = any(
            "no-new-privileges" in s for s in (hc.get("SecurityOpt") or [])
        )
        findings["cap_drop_all"] = "ALL" in (hc.get("CapDrop") or [])
        findings["pids_limit"] = hc.get("PidsLimit", 0)
        findings["memory_limit_bytes"] = hc.get("Memory", 0)

        # Flag issues
        issues = []
        if findings["privileged"]:
            issues.append("CRITICAL: Container running in privileged mode")
        if findings["user"] in ("", "root", "0"):
            issues.append("WARNING: Container running as root")
        if not findings["read_only_rootfs"]:
            issues.append("INFO: Root filesystem is writable")
        if not findings["no_new_privileges"]:
            issues.append("WARNING: no-new-privileges not set")
        if not findings["cap_drop_all"]:
            issues.append("WARNING: Capabilities not fully dropped")

        findings["issues"] = issues
        findings["secure"] = len([i for i in issues if "CRITICAL" in i]) == 0

    except Exception as e:
        findings["error"] = str(e)

    return findings
