"""GPU/Docker checkpoint capability probing and resumable-job helpers.

Competitors (Modal GPU Memory Snapshots, RunPod, cedana) expose checkpoint/restore
for spot preemption and faster cold starts. xcelsior uses:

- ``docker-criu``: Docker ``checkpoint create`` (CPU + process state; GPU via driver ≥570)
- ``gpu-criu``: same stack + NVIDIA driver gate for CUDA context restore (CRIUgpu path)

Hosts report ``checkpoint_class`` on heartbeat; preempted jobs carry ``resume_from``
metadata so the scheduler can resume instead of cold-restart.

The second half of this file is Automatic Resume, Phase 1: a running GPU job is
saved to this host's disk when the host shuts down, and restored into a fresh
container on the same GPU when the agent starts again. See "Automatic Resume"
below for what it needs and why.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import io
import json
import logging
import os
import re
import secrets
import shlex
import shutil
import socket
import subprocess
import tarfile
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("xcelsior.criu_hosts")

CHECKPOINT_CLASS_NONE = ""
CHECKPOINT_CLASS_DOCKER_CRIU = "docker-criu"
CHECKPOINT_CLASS_GPU_CRIU = "gpu-criu"

MIN_NVIDIA_DRIVER_MAJOR = 570
# Validated reference host: ASUS RTX 2060 + driver 580.x (CRIUgpu gate passes; criu binary host ops).
REFERENCE_CHECKPOINT_GPU = "RTX 2060"
REFERENCE_CHECKPOINT_DRIVER = "580"
_CHECKPOINT_DIR = Path(os.environ.get("XCELSIOR_CHECKPOINT_DIR", "checkpoints"))
# One path segment. A slash or ".." in a job id becomes a directory escape
# once the name is joined under /tmp/xcelsior-checkpoints.
_CHECKPOINT_PART = re.compile(r"^[A-Za-z0-9._-]{1,200}$")


def checkpoint_part_is_safe(value: str) -> bool:
    """True when `value` cannot escape a checkpoint directory."""
    text = str(value or "")
    if not text or ".." in text or "/" in text or "\\" in text or text.startswith("-"):
        return False
    return _CHECKPOINT_PART.fullmatch(text) is not None


def cuda_driver_requirements() -> dict[str, Any]:
    """Pinned CUDA/driver requirements for CRIUgpu rollout (§10 row 31)."""
    return {
        "min_nvidia_driver_major": MIN_NVIDIA_DRIVER_MAJOR,
        "reference_gpu": REFERENCE_CHECKPOINT_GPU,
        "reference_driver_prefix": REFERENCE_CHECKPOINT_DRIVER,
        "docker_experimental_required": True,
        "criu_required": True,
        "checkpoint_classes": [CHECKPOINT_CLASS_DOCKER_CRIU, CHECKPOINT_CLASS_GPU_CRIU],
        "notes": (
            f"NVIDIA driver >={MIN_NVIDIA_DRIVER_MAJOR} enables gpu-criu CUDA context restore; "
            "Docker experimental=true required for checkpoint create."
        ),
    }


def _run(cmd: list[str] | str, *, timeout: float = 15.0) -> tuple[int, str, str]:
    try:
        if isinstance(cmd, str):
            proc = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        else:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as exc:
        return 127, "", str(exc)


def _parse_nvidia_driver_version(raw: str) -> float | None:
    m = re.search(r"(\d{3})\.(\d+)", raw or "")
    if not m:
        return None
    try:
        return float(f"{m.group(1)}.{m.group(2)}")
    except ValueError:
        return None


def probe_checkpoint_stack(*, force_class: str | None = None) -> dict[str, Any]:
    """Probe local Docker/CRIU/NVIDIA stack for checkpoint capability."""
    if force_class:
        fc = force_class.strip().lower()
        if fc in (CHECKPOINT_CLASS_DOCKER_CRIU, CHECKPOINT_CLASS_GPU_CRIU):
            return {
                "criu_available": True,
                "criu_version": "forced",
                "docker_experimental": True,
                "nvidia_driver": "forced",
                "nvidia_driver_version": 999.0,
                "checkpoint_class": fc,
                "probe_source": "env_force",
                "cuda_checkpoint_available": cuda_checkpoint_available(),
            }

    forced = os.environ.get("XCELSIOR_CHECKPOINT_CLASS", "").strip().lower()
    if forced in (CHECKPOINT_CLASS_DOCKER_CRIU, CHECKPOINT_CLASS_GPU_CRIU):
        return probe_checkpoint_stack(force_class=forced)

    criu_rc, criu_out, _ = _run(["criu", "--version"])
    criu_available = criu_rc == 0
    criu_version = criu_out.splitlines()[0] if criu_out else ""

    docker_rc, docker_out, docker_err = _run(["docker", "info", "--format", "{{.Experimental}}"])
    docker_experimental = docker_rc == 0 and docker_out.lower() == "true"
    if not docker_experimental:
        # Docker 29+ removed {{.Experimental}} template field; parse human output.
        text_rc, text_out, _ = _run(["docker", "info"])
        if text_rc == 0 and "experimental: true" in text_out.lower():
            docker_experimental = True

    nvidia_rc, nvidia_out, _ = _run(
        [
            "nvidia-smi",
            "--query-gpu=driver_version",
            "--format=csv,noheader",
        ]
    )
    driver_raw = nvidia_out.splitlines()[0].strip() if nvidia_rc == 0 and nvidia_out else ""
    driver_ver = _parse_nvidia_driver_version(driver_raw)

    checkpoint_class = CHECKPOINT_CLASS_NONE
    if criu_available and docker_experimental:
        checkpoint_class = CHECKPOINT_CLASS_DOCKER_CRIU
        if driver_ver is not None and driver_ver >= MIN_NVIDIA_DRIVER_MAJOR:
            checkpoint_class = CHECKPOINT_CLASS_GPU_CRIU

    return {
        "criu_available": criu_available,
        "criu_version": criu_version,
        "docker_experimental": docker_experimental,
        "nvidia_driver": driver_raw,
        "nvidia_driver_version": driver_ver,
        "checkpoint_class": checkpoint_class,
        "probe_source": "local",
        "min_nvidia_driver": MIN_NVIDIA_DRIVER_MAJOR,
        # GPU memory needs NVIDIA's utility as well (Automatic Resume only).
        "cuda_checkpoint_available": cuda_checkpoint_available(),
    }


def host_supports_checkpoint(host: dict[str, Any] | None) -> bool:
    """True when a host row advertises docker-criu or gpu-criu."""
    if not host:
        return False
    cls = str(host.get("checkpoint_class") or "").strip().lower()
    return cls in (CHECKPOINT_CLASS_DOCKER_CRIU, CHECKPOINT_CLASS_GPU_CRIU)


def host_checkpoint_class(host: dict[str, Any] | None) -> str:
    return str((host or {}).get("checkpoint_class") or "").strip().lower()


def job_has_checkpoint(job: dict[str, Any] | None) -> bool:
    """True only for a successful checkpoint that names its image.

    A name with no success flag, or success with no name, is not a checkpoint.
    Callers were treating the name alone as proof, including records that never
    finished and records with no creation time.
    """
    if not job:
        return False
    meta = job.get("resume_from")
    if not isinstance(meta, dict) or meta.get("success") is not True:
        return False
    return checkpoint_part_is_safe(str(meta.get("checkpoint_name") or ""))


def job_is_resumable(job: dict[str, Any] | None) -> bool:
    """A job can resume when its checkpoint succeeded, is named, and is inside the TTL.

    A missing, zero, or non-numeric ``created_at`` is not resumable. The old
    check skipped the TTL in those cases, so an undated name stayed resumable
    forever.
    """
    if job is None or not job_has_checkpoint(job):
        return False
    meta = job.get("resume_from") or {}
    raw_created = meta.get("created_at")
    if raw_created is None:
        return False
    try:
        created = float(raw_created)
    except (TypeError, ValueError):
        return False
    # NaN compares false against every bound, which would skip the TTL.
    if created != created or created <= 0:
        return False
    ttl = float(os.environ.get("XCELSIOR_CHECKPOINT_TTL_SEC", "86400"))
    if (time.time() - created) > ttl:
        return False
    return True


def enrich_job_resumable(job: dict[str, Any]) -> dict[str, Any]:
    """Add ``resumable`` and ``checkpoint_class`` fields for API consumers."""
    job["resumable"] = job_is_resumable(job)
    raw_meta = job.get("resume_from")
    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    job["checkpoint_class"] = str(meta.get("checkpoint_class") or job.get("checkpoint_class") or "")
    return job


def docker_checkpoint_local(
    container_name: str,
    job_id: str,
    *,
    checkpoint_class: str = CHECKPOINT_CLASS_DOCKER_CRIU,
    leave_running: bool = False,
) -> dict[str, Any] | None:
    """Create a local Docker CRIU checkpoint (worker-agent path)."""
    container_name = (container_name or "").strip()
    job_id = (job_id or "").strip()
    if not checkpoint_part_is_safe(container_name) or not checkpoint_part_is_safe(job_id):
        log.error("checkpoint name rejected container=%s job=%s", container_name, job_id)
        return None

    checkpoint_name = f"ckpt-{job_id}-{int(time.time())}"
    if not checkpoint_part_is_safe(checkpoint_name):
        return None
    remote_dir = Path(f"/tmp/xcelsior-checkpoints/{checkpoint_name}")
    local_dir = _CHECKPOINT_DIR / checkpoint_name
    local_dir.mkdir(parents=True, exist_ok=True)

    leave = "false" if not leave_running else "true"
    cmd = (
        f"docker checkpoint create "
        f"--checkpoint-dir={shlex.quote(str(remote_dir))} "
        f"--leave-running={leave} "
        f"{shlex.quote(container_name)} {shlex.quote(checkpoint_name)}"
    )
    rc, stdout, stderr = _run(cmd, timeout=120.0)
    meta = {
        "checkpoint_name": checkpoint_name,
        "checkpoint_path": str(remote_dir),
        "local_path": str(local_dir),
        "job_id": job_id,
        "container": container_name,
        "created_at": time.time(),
        "success": rc == 0,
        "checkpoint_class": checkpoint_class,
        "stderr": (stderr or stdout or "")[:500],
    }
    try:
        (local_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except OSError as exc:
        log.warning("checkpoint meta write failed job=%s: %s", job_id, exc)
    if rc != 0:
        log.error(
            "docker checkpoint failed job=%s container=%s: %s", job_id, container_name, stderr
        )
        return None
    log.info(
        "CHECKPOINT OK job=%s container=%s name=%s class=%s",
        job_id,
        container_name,
        checkpoint_name,
        checkpoint_class,
    )
    return meta


def merge_checkpoint_capabilities(
    host_entry: dict[str, Any],
    probe: dict[str, Any] | None,
) -> dict[str, Any]:
    """Merge probe results into a host heartbeat/register payload."""
    probe = probe or {}
    cls = str(probe.get("checkpoint_class") or "").strip()
    if cls:
        host_entry["checkpoint_class"] = cls
    caps = dict(host_entry.get("capabilities") or {})
    caps["checkpoint"] = {
        "class": cls,
        "criu_available": bool(probe.get("criu_available")),
        "docker_experimental": bool(probe.get("docker_experimental")),
        "nvidia_driver": probe.get("nvidia_driver"),
        "nvidia_driver_version": probe.get("nvidia_driver_version"),
        "criu_version": probe.get("criu_version"),
        "probed_at": time.time(),
    }
    host_entry["capabilities"] = caps
    if probe.get("nvidia_driver"):
        host_entry["cuda_driver_version"] = probe.get("nvidia_driver")
    return host_entry


# ── Automatic Resume, Phase 1: same-host pause and restore ────────────
#
# Measured on an RTX 2060 host (driver 580, Docker 29, runc 1.4, CRIU 4.2) on
# 2026-12-13. A GPU job came back in a fresh container on the same GPU with its
# memory, its GPU memory and its open rootfs file intact, in about 24 s for a
# 400 MB image. Each of these was needed, and each was found by a failure:
#
# - The GPU comes from CDI (``--device nvidia.com/gpu=<uuid>``). With the legacy
#   ``--gpus`` hook Docker's checkpoint dies on the hook's /proc/driver/nvidia
#   mount ("has unreachable sharing").
# - CUDA is locked and checkpointed from the host first, with NVIDIA's
#   cuda-checkpoint on the container's CUDA process (root: worker_privileged).
# - The job's network belongs to a holder container that the job joins with
#   ``--network container:<holder>``. On Docker's own bridge the restore never
#   reaches CRIU: containerd restores at task start, so the task pid is 0 when
#   Docker sets up the network ("bind-mount /proc/0/ns/net ... no such file").
# - The fresh container is made from ``docker commit`` of the stopped source.
#   From the original image CRIU cannot find the paths the source made in its
#   rootfs (the CDI hook's /run/nvidia-ctk-hook/<uuid>, files the job has open).
# - The image goes in the fresh container's own checkpoints folder. Docker 29
#   refuses ``docker start --checkpoint-dir`` ("custom checkpointdir is not
#   supported").
#
# The image is the job's whole memory, so at rest it is encrypted and MACed
# with a key the control plane issues for this attempt (never kept beside the
# image), it is verified before anything is restored from it, and it is deleted
# once the job is back or can no longer come back.

RESUME_FORMAT = 1
RESUME_CHECKPOINT_NAME = "resume"
RESUME_SNAPSHOT_REPO = "xcelsior-resume"
HOLDER_PREFIX = "xrh-"
HOLDER_LABEL = "ai.xcelsior.resume_holder_for"
#: The stopped source container's name while its fresh copy is restored, so a
#: failed restore can give the name back and start it cold.
PARKED_PREFIX = "xrs-"
#: On each snapshot image, naming its job container. A second pause re-tags the
#: snapshot and leaves the previous one untagged; this finds those to prune.
SNAPSHOT_LABEL = "ai.xcelsior.resume_snapshot_of"
CUDA_CHECKPOINT_PATH = "/usr/local/libexec/xcelsior/cuda-checkpoint"

#: Why a job is or is not protected. The control plane turns these into the
#: renter's words; the agent only ever reports the code.
RESUME_REASONS = frozenset(
    {
        "protected",
        "off",  # the host has not turned Automatic Resume on
        "no_checkpoint_stack",  # CRIU, Docker experimental, driver or cuda-checkpoint missing
        "interactive",  # Phase 1 protects batch jobs only
        "gpu_count",  # not exactly one GPU
        "gpu_not_cdi",  # the GPU is not given by CDI
        "runtime",  # not runc (gVisor keeps its own GPU path)
        "launch_shape",  # the run command is not one this code knows how to split
        "no_holder",  # the network holder could not be made
        "cuda_processes",  # more than one process uses the GPU
        "unsupported_memory",  # cuda-checkpoint refused, e.g. unified memory
        "checkpoint_failed",
        "restore_failed",
        "no_key",
    }
)

DEFAULT_RESUME_ROOT = "/var/lib/xcelsior/resume"


class ResumeRefused(Exception):
    """A pause or restore that must not go ahead. ``reason`` is a RESUME_REASONS code."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(detail or reason)
        self.reason = reason if reason in RESUME_REASONS else "restore_failed"
        self.detail = detail


def automatic_resume_enabled() -> bool:
    """True when the host owner has turned Automatic Resume on (off by default)."""
    flag = os.environ.get("XCELSIOR_AUTOMATIC_RESUME", "")
    return flag.strip().lower() in ("1", "true", "yes", "on")


def resume_root() -> Path:
    """Where paused jobs wait: the agent's own state directory, on local disk."""
    explicit = os.environ.get("XCELSIOR_RESUME_DIR", "").strip()
    if explicit:
        return Path(explicit)
    state = os.environ.get("STATE_DIRECTORY", "").split(":")[0].strip()
    return Path(state) / "resume" if state else Path(DEFAULT_RESUME_ROOT)


def cuda_checkpoint_available(path: str = CUDA_CHECKPOINT_PATH) -> bool:
    """cuda-checkpoint is installed where the root helper runs it from."""
    return os.path.isfile(path) and os.access(path, os.X_OK)


def holder_name(container_name: str) -> str:
    """The holder's name. Never contains "xcl-": the agent finds its job containers
    with Docker's substring filter ``name=xcl-``, and a holder is not one."""
    return HOLDER_PREFIX + container_name.removeprefix("xcl-").replace("xcl-", "")


def snapshot_image(container_name: str) -> str:
    return f"{RESUME_SNAPSHOT_REPO}:{container_name}"


def prune_snapshots_command(container_name: str) -> list[str]:
    """Remove this job's untagged (superseded) snapshot images; tagged ones stay."""
    return [
        "docker",
        "image",
        "prune",
        "-f",
        "--filter",
        f"label={SNAPSHOT_LABEL}={container_name}",
    ]


def parked_name(container_name: str) -> str:
    """Never contains "xcl-", for the same reason as :func:`holder_name`."""
    return PARKED_PREFIX + container_name.removeprefix("xcl-").replace("xcl-", "")


# Network flags of `docker run` that belong to the holder. Each takes a value,
# either as the next argument or after "=".
_NETWORK_FLAGS = frozenset(
    {
        "--network",
        "--net",
        "--dns",
        "--dns-search",
        "--dns-option",
        "--dns-opt",
        "-p",
        "--publish",
        "--hostname",
        "-h",
        "--add-host",
        "--mac-address",
        "--ip",
        "--ip6",
        "--network-alias",
        "--net-alias",
        "--expose",
        "--link",
    }
)


def resume_launch_reason(
    *,
    enabled: bool,
    probe: dict[str, Any] | None,
    interactive: bool,
    num_gpus: int,
    docker_args: list[str],
) -> str:
    """``"protected"`` when this launch can be set up for Automatic Resume, else why not."""
    if not enabled:
        return "off"
    probe = probe or {}
    if probe.get("checkpoint_class") != CHECKPOINT_CLASS_GPU_CRIU or not probe.get(
        "cuda_checkpoint_available"
    ):
        return "no_checkpoint_stack"
    if interactive:
        return "interactive"
    if num_gpus != 1:
        return "gpu_count"
    if "--runtime" in docker_args:
        return "runtime"
    gpus = [
        docker_args[i + 1]
        for i, arg in enumerate(docker_args[:-1])
        if arg == "--device" and docker_args[i + 1].startswith("nvidia.com/gpu=")
    ]
    if len(gpus) != 1 or "--gpus" in docker_args:
        return "gpu_not_cdi"
    return "protected"


def split_launch_for_holder(
    docker_args: list[str],
    *,
    image: str,
    command: list[str] | str | None,
    container_name: str,
) -> tuple[list[str], list[str]] | None:
    """Split ``docker run -d ... IMAGE CMD`` into a holder run and a job run.

    The holder gets every network flag (network, DNS, published ports) and runs
    ``sleep infinity`` in the job's own image; the job joins it with
    ``--network container:<holder>``. Only the options before the image are
    read, so a ``-p`` in the job's own command is never moved. None when the
    argv is not the shape ``security.build_secure_docker_args`` makes.
    """
    if isinstance(command, list):
        tail = len(command)
    else:
        tail = 1 if command else 0
    image_at = len(docker_args) - tail - 1
    if (
        image_at < 3
        or docker_args[:3] != ["docker", "run", "-d"]
        or docker_args[image_at] != image
        or not checkpoint_part_is_safe(container_name)
    ):
        return None
    options = docker_args[3:image_at]
    job_options: list[str] = []
    network: list[str] = []
    i = 0
    while i < len(options):
        arg = options[i]
        flag = arg.split("=", 1)[0]
        if flag in _NETWORK_FLAGS:
            if "=" in arg:
                network.append(arg)
                i += 1
            elif i + 1 < len(options):
                network.extend(options[i : i + 2])
                i += 2
            else:
                return None
            continue
        if arg in ("-P", "--publish-all"):
            network.append(arg)
        else:
            job_options.append(arg)
        i += 1
    holder = holder_name(container_name)
    holder_args = [
        "docker",
        "run",
        "-d",
        "--name",
        holder,
        "--label",
        f"{HOLDER_LABEL}={container_name}",
        "--restart",
        "no",
        "--cap-drop",
        "ALL",
        "--security-opt=no-new-privileges",
        "--read-only",
        "--pids-limit",
        "8",
        "--memory",
        "32m",
        "--user",
        "65534:65534",
        *network,
        "--entrypoint",
        "sleep",
        image,
        "infinity",
    ]
    job_args = [
        "docker",
        "run",
        "-d",
        *job_options,
        "--network",
        f"container:{holder}",
        *docker_args[image_at:],
    ]
    return job_args, holder_args


# ── Docker Engine API over the local socket ───────────────────────────
# Only for what the CLI cannot do: creating the fresh container from the exact
# configuration Docker recorded for the source.


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self._socket_path = path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


def docker_api(
    method: str, path: str, body: Any = None, *, timeout: float = 60.0
) -> tuple[int, Any]:
    """One Docker Engine API call. Returns (HTTP status, decoded body)."""
    sock_path = os.environ.get("XCELSIOR_DOCKER_SOCKET", "/var/run/docker.sock")
    conn = _UnixHTTPConnection(sock_path, timeout)
    try:
        payload = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        status = resp.status
    except OSError as exc:
        return 0, str(exc)
    finally:
        conn.close()
    try:
        return status, (json.loads(raw) if raw else None)
    except ValueError:
        return status, raw.decode(errors="replace")


def _inspect(
    api: Callable[..., tuple[int, Any]], name: str, reason: str = "restore_failed"
) -> dict[str, Any] | None:
    status, data = api("GET", f"/containers/{urllib.parse.quote(name, safe='')}/json")
    if status == 404:
        return None
    if status != 200 or not isinstance(data, dict):
        raise ResumeRefused(reason, f"docker inspect {name}: HTTP {status}")
    return data


def fresh_container_body(inspected: dict[str, Any], *, image: str, holder_id: str) -> dict:
    """Create-request body for a fresh copy of ``inspected``, joined to the holder.

    Everything Docker recorded for the source is kept (environment, mounts, the
    CDI GPU, limits, labels, user, entrypoint), except what belongs to the
    holder's network and the restart policy, which stays "no" until the restore
    has verified.
    """
    config = dict(inspected.get("Config") or {})
    host = dict(inspected.get("HostConfig") or {})
    config["Image"] = image
    for key in ("Hostname", "Domainname", "MacAddress", "ExposedPorts"):
        config.pop(key, None)
    for key in ("Dns", "DnsOptions", "DnsSearch", "ExtraHosts", "Links", "PublishAllPorts"):
        host.pop(key, None)
    host["NetworkMode"] = f"container:{holder_id}"
    host["PortBindings"] = {}
    host["RestartPolicy"] = {"Name": "no", "MaximumRetryCount": 0}
    # An image VOLUME gives the source an anonymous volume that no option names;
    # the copy would get a new, empty one. Mount the source's own volume instead.
    covered = {str(m.get("Target") or "") for m in host.get("Mounts") or []}
    covered |= {str(b).split(":")[1] for b in host.get("Binds") or [] if ":" in str(b)}
    covered |= set(host.get("Tmpfs") or {})
    anonymous = [
        {"Type": "volume", "Source": str(m["Name"]), "Target": str(m["Destination"])}
        for m in inspected.get("Mounts") or []
        if m.get("Type") == "volume"
        and m.get("Name")
        and m.get("Destination")
        and str(m["Destination"]) not in covered
    ]
    if anonymous:
        host["Mounts"] = [*(host.get("Mounts") or []), *anonymous]
    return {**config, "HostConfig": host}


def fresh_holder_body(inspected: dict[str, Any]) -> dict:
    """Create-request body for a holder that no longer exists, from its old record."""
    config = dict(inspected.get("Config") or {})
    host = dict(inspected.get("HostConfig") or {})
    networks = ((inspected.get("NetworkSettings") or {}).get("Networks")) or {}
    mode = str(host.get("NetworkMode") or "")
    endpoints = {mode: {}} if mode and mode in networks else {}
    return {**config, "HostConfig": host, "NetworkingConfig": {"EndpointsConfig": endpoints}}


# ── Sealing: AES-256-CTR, then HMAC-SHA256 over the manifest ──────────


def _resume_keys(key: bytes, ident: str) -> tuple[bytes, bytes]:
    """Encryption and MAC keys for one attempt, from the control plane's key."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    okm = HKDF(
        algorithm=hashes.SHA256(),
        length=64,
        salt=None,
        info=b"xcelsior automatic resume v1|" + ident.encode(),
    ).derive(key)
    return okm[:32], okm[32:]


def _ident(job_id: str, attempt_id: str, fencing_token: int) -> str:
    return f"{job_id}|{attempt_id}|{int(fencing_token)}"


def _canonical(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def _manifest_mac(mac_key: bytes, manifest: dict) -> str:
    body = {k: v for k, v in manifest.items() if k != "mac"}
    return hmac.new(mac_key, _canonical(body), hashlib.sha256).hexdigest()


class _EncryptingSink:
    """Write-only file object: encrypts, writes ciphertext and hashes it."""

    def __init__(self, out, encryptor):
        self._out = out
        self._enc = encryptor
        self.sha = hashlib.sha256()
        self.size = 0

    def write(self, data) -> int:
        ct = self._enc.update(bytes(data))
        self._out.write(ct)
        self.sha.update(ct)
        self.size += len(ct)
        return len(data)

    def flush(self) -> None:
        self._out.flush()


class _DecryptingSource:
    """Read-only file object over ciphertext; hashes what it reads."""

    def __init__(self, src, decryptor):
        self._src = src
        self._dec = decryptor
        self.sha = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        ct = self._src.read(size)
        self.sha.update(ct)
        return self._dec.update(ct)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seal_resume_image(
    src_dir: Path, documents: dict[str, dict], key: bytes, ident: str, out_path: Path
) -> dict[str, Any]:
    """Tar ``src_dir`` (as ``image/``) and the JSON ``documents``, encrypted to ``out_path``."""
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    enc_key, _ = _resume_keys(key, ident)
    nonce = secrets.token_bytes(16)
    encryptor = Cipher(algorithms.AES(enc_key), modes.CTR(nonce)).encryptor()
    tmp = out_path.with_name(out_path.name + ".tmp")
    with open(tmp, "wb") as raw:
        sink = _EncryptingSink(raw, encryptor)
        with tarfile.open(fileobj=sink, mode="w|") as tar:  # type: ignore[call-overload]
            tar.add(str(src_dir), arcname="image", recursive=True)
            for name, doc in documents.items():
                data = json.dumps(doc).encode()
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mtime = int(time.time())
                tar.addfile(info, io.BytesIO(data))
        raw.write(encryptor.finalize())
        raw.flush()
        os.fsync(raw.fileno())
    os.replace(tmp, out_path)
    return {"nonce": nonce.hex(), "blob_sha256": sink.sha.hexdigest(), "blob_bytes": sink.size}


def open_resume_image(blob: Path, manifest: dict, key: bytes, ident: str, dst_dir: Path) -> None:
    """Verify, then decrypt and unpack into ``dst_dir``. Fails closed.

    The ciphertext's hash must match the MACed manifest before a byte is
    decrypted, and again after, so a blob swapped in between is not restored.
    """
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    expected = str(manifest.get("blob_sha256") or "")
    if not hmac.compare_digest(_sha256_file(blob), expected):
        raise ResumeRefused("restore_failed", "saved image does not match its manifest")
    enc_key, _ = _resume_keys(key, ident)
    decryptor = Cipher(
        algorithms.AES(enc_key), modes.CTR(bytes.fromhex(manifest["nonce"]))
    ).decryptor()
    dst_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
    with open(blob, "rb") as raw:
        source = _DecryptingSource(raw, decryptor)
        with tarfile.open(fileobj=source, mode="r|") as tar:  # type: ignore[call-overload]
            tar.extractall(str(dst_dir), filter="data")
        source.sha.update(raw.read())
    if not hmac.compare_digest(source.sha.hexdigest(), expected):
        shutil.rmtree(dst_dir, ignore_errors=True)
        raise ResumeRefused("restore_failed", "saved image changed while it was read")


# ── Manifest ───────────────────────────────────────────────────────────


def _attempt_dir(root: Path, job_id: str, attempt_id: str) -> Path:
    if not checkpoint_part_is_safe(job_id) or not checkpoint_part_is_safe(attempt_id):
        raise ResumeRefused("restore_failed", "unsafe job or attempt id")
    return root / job_id / attempt_id


def pending_resume(job_id: str, attempt_id: str, *, root: Path | None = None) -> dict | None:
    """The unverified manifest of a paused attempt, or None. Verification needs the key."""
    try:
        path = _attempt_dir(root or resume_root(), job_id, attempt_id) / "manifest.json"
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ResumeRefused, OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("format") != RESUME_FORMAT:
        return None
    if data.get("job_id") != job_id or data.get("attempt_id") != attempt_id:
        return None
    return data


def _verified_manifest(
    root: Path, job_id: str, attempt_id: str, fencing_token: int, key: bytes
) -> dict:
    manifest = pending_resume(job_id, attempt_id, root=root)
    if manifest is None:
        raise ResumeRefused("restore_failed", "no saved image for this attempt")
    _, mac_key = _resume_keys(key, _ident(job_id, attempt_id, fencing_token))
    if not hmac.compare_digest(_manifest_mac(mac_key, manifest), str(manifest.get("mac") or "")):
        raise ResumeRefused("restore_failed", "saved image manifest failed verification")
    if int(manifest.get("fencing_token", -1)) != int(fencing_token):
        raise ResumeRefused("restore_failed", "saved image belongs to another fence")
    return manifest


# ── Pause and restore ──────────────────────────────────────────────────

Privd = Callable[..., dict]
Runner = Callable[..., tuple[int, str, str]]


def _cuda_state(privd: Privd, container_name: str) -> list[dict]:
    reply = privd("cuda_checkpoint", container=container_name, action="state")
    if not reply.get("ok"):
        raise ResumeRefused("no_checkpoint_stack", str(reply.get("error") or "cuda state failed"))
    pids = reply.get("pids")
    return pids if isinstance(pids, list) else []


def _cuda(privd: Privd, container_name: str, action: str) -> dict:
    return privd("cuda_checkpoint", container=container_name, action=action)


def release_cuda(privd: Privd, container_name: str) -> bool:
    """Undo a CUDA lock or checkpoint left on a running job (a pause that never ended)."""
    return _release_cuda(privd, container_name)


def _release_cuda(privd: Privd, container_name: str) -> bool:
    """Undo a lock or checkpoint so the job runs on. True when it is running again."""
    try:
        states = {str(p.get("state")) for p in _cuda_state(privd, container_name)}
    except ResumeRefused:
        return False
    ok = True
    if "checkpointed" in states:
        ok = bool(_cuda(privd, container_name, "restore").get("ok")) and ok
    if states & {"checkpointed", "locked"}:
        ok = bool(_cuda(privd, container_name, "unlock").get("ok")) and ok
    return ok


def pause_job(
    *,
    job_id: str,
    attempt_id: str,
    fencing_token: int,
    container_name: str,
    key: bytes,
    privd: Privd,
    run: Runner = _run,
    api: Callable[..., tuple[int, Any]] = docker_api,
    clock: Callable[[], float] = time.time,
    root: Path | None = None,
) -> dict[str, Any]:
    """Save a running job to this host's disk and stop its container.

    Non-destructive until the dump: a refusal before it leaves the job running
    exactly as it was (CUDA released, restart policy put back). ``docker
    checkpoint create`` stops the container only when it has written the image.
    """
    root = root or resume_root()
    started = clock()
    timings: dict[str, float] = {}
    result: dict[str, Any] = {"ok": False, "reason": "checkpoint_failed", "error": ""}
    cuda_held = False  # CUDA locked or checkpointed by this call
    policy_cleared = False  # restart policy set to "no" by this call
    dumped = False  # the container has stopped; its state is on disk
    restart_policy: dict | None = None
    try:
        if not key or len(key) < 32:
            raise ResumeRefused("no_key", "no checkpoint key for this attempt")
        if not checkpoint_part_is_safe(container_name):
            raise ResumeRefused("checkpoint_failed", "unsafe container name")
        directory = _attempt_dir(root, job_id, attempt_id)
        info = _inspect(api, container_name, "checkpoint_failed")
        if info is None or not (info.get("State") or {}).get("Running"):
            raise ResumeRefused("checkpoint_failed", "the job's container is not running")
        holder = _inspect(api, holder_name(container_name), "no_holder")
        mode = str((info.get("HostConfig") or {}).get("NetworkMode") or "")
        if holder is None or mode != f"container:{holder.get('Id')}":
            raise ResumeRefused("no_holder", "the job does not use a network holder")
        restart_policy = dict((info.get("HostConfig") or {}).get("RestartPolicy") or {})

        pids = _cuda_state(privd, container_name)
        if len(pids) > 1:
            raise ResumeRefused("cuda_processes", f"{len(pids)} processes use the GPU")
        cuda = len(pids) == 1
        if cuda:
            t = clock()
            lock = _cuda(privd, container_name, "lock")
            cuda_held = True
            if not lock.get("ok"):
                raise ResumeRefused("checkpoint_failed", str(lock.get("error") or "lock"))
            timings["cuda_lock"] = clock() - t
            t = clock()
            ckpt = _cuda(privd, container_name, "checkpoint")
            if not ckpt.get("ok"):
                text = str(ckpt.get("error") or "")
                reason = "unsupported_memory" if "not supported" in text else "checkpoint_failed"
                raise ResumeRefused(reason, text or "cuda checkpoint")
            timings["cuda_checkpoint"] = clock() - t

        rc, _, err = run(["docker", "update", "--restart", "no", container_name], timeout=30.0)
        if rc != 0:
            raise ResumeRefused("checkpoint_failed", f"docker update: {err[:200]}")
        policy_cleared = True
        # A pause that failed earlier may have left Docker's root-owned files.
        discard_resume(job_id, attempt_id, privd=privd, run=run, root=root, keep_snapshot=True)
        directory.mkdir(parents=True, mode=0o700)
        dump_dir = directory / "dump"
        t = clock()
        rc, out, err = run(
            [
                "docker",
                "checkpoint",
                "create",
                f"--checkpoint-dir={dump_dir}",
                container_name,
                RESUME_CHECKPOINT_NAME,
            ],
            timeout=900.0,
        )
        if rc != 0:
            raise ResumeRefused("checkpoint_failed", f"docker checkpoint: {(err or out)[:300]}")
        dumped = True
        timings["docker_checkpoint"] = clock() - t
        paused_at = started

        t = clock()
        rc, _, err = run(
            [
                "docker",
                "commit",
                "--pause=false",
                "--change",
                f"LABEL {SNAPSHOT_LABEL}={container_name}",
                container_name,
                snapshot_image(container_name),
            ],
            timeout=600.0,
        )
        if rc != 0:
            raise ResumeRefused("checkpoint_failed", f"docker commit: {err[:200]}")
        timings["docker_commit"] = clock() - t
        stopped = _inspect(api, container_name, "checkpoint_failed") or info
        own = privd("resume_own", job_id=job_id, attempt_id=attempt_id)
        if not own.get("ok"):
            raise ResumeRefused("checkpoint_failed", str(own.get("error") or "resume_own"))

        t = clock()
        ident = _ident(job_id, attempt_id, fencing_token)
        sealed = seal_resume_image(
            dump_dir / RESUME_CHECKPOINT_NAME,
            {"container.json": stopped, "holder.json": holder},
            key,
            ident,
            directory / "image.enc",
        )
        shutil.rmtree(dump_dir, ignore_errors=True)
        timings["seal"] = clock() - t
        manifest = {
            "format": RESUME_FORMAT,
            "job_id": job_id,
            "attempt_id": attempt_id,
            "fencing_token": int(fencing_token),
            "container_name": container_name,
            "holder_name": holder_name(container_name),
            "snapshot_image": snapshot_image(container_name),
            "checkpoint_name": RESUME_CHECKPOINT_NAME,
            "restart_policy": restart_policy,
            "cuda_processes": len(pids),
            "paused_at": paused_at,
            "sealed_at": clock(),
            **sealed,
        }
        _, mac_key = _resume_keys(key, ident)
        manifest["mac"] = _manifest_mac(mac_key, manifest)
        tmp = directory / "manifest.json.tmp"
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp, directory / "manifest.json")
        result.update(
            ok=True,
            reason="protected",
            paused_at=paused_at,
            image_bytes=sealed["blob_bytes"],
            cuda_processes=len(pids),
        )
    except ResumeRefused as exc:
        result.update(reason=exc.reason, error=exc.detail)
        log.warning(
            "automatic resume: pause of %s refused (%s): %s", container_name, exc.reason, exc.detail
        )
    except Exception as exc:  # never let a pause crash shutdown
        result.update(reason="checkpoint_failed", error=f"{type(exc).__name__}: {exc}")
        log.exception("automatic resume: pause of %s failed", container_name)
    if not result["ok"]:
        if cuda_held and not dumped:
            # The dump did not happen: the job is still alive. Give it back.
            result["job_running"] = _release_cuda(privd, container_name)
        if policy_cleared:
            # Alive: it keeps its policy. Stopped by the dump: Docker starts it
            # again from the beginning on boot, as it would have without a pause.
            flag = _restart_flag({"restart_policy": restart_policy})
            run(["docker", "update", "--restart", flag, container_name], timeout=30.0)
        discard_resume(job_id, attempt_id, privd=privd, run=run, root=root, keep_snapshot=False)
    result["stopped"] = dumped
    result["timings"] = timings
    result["seconds"] = clock() - started
    return result


def restore_job(
    *,
    job_id: str,
    attempt_id: str,
    fencing_token: int,
    container_name: str,
    key: bytes,
    privd: Privd,
    run: Runner = _run,
    api: Callable[..., tuple[int, Any]] = docker_api,
    clock: Callable[[], float] = time.time,
    root: Path | None = None,
) -> dict[str, Any]:
    """Restore a paused job into a fresh container with the same name, on the same GPU.

    On any failure the fresh container is removed, the stopped source gets its
    name back and the saved image is left in place; the caller then falls
    through to :func:`cold_restart` and :func:`discard_resume`.
    """
    root = root or resume_root()
    started = clock()
    timings: dict[str, float] = {}
    result: dict[str, Any] = {"ok": False, "reason": "restore_failed", "error": ""}
    created = False
    renamed = False
    parked = parked_name(container_name)
    try:
        if not key or len(key) < 32:
            raise ResumeRefused("no_key", "no checkpoint key for this attempt")
        directory = _attempt_dir(root, job_id, attempt_id)
        manifest = _verified_manifest(root, job_id, attempt_id, fencing_token, key)
        if manifest.get("container_name") != container_name:
            raise ResumeRefused("restore_failed", "saved image is for another container")
        ident = _ident(job_id, attempt_id, fencing_token)
        staging = directory / "staging"
        shutil.rmtree(staging, ignore_errors=True)
        t = clock()
        open_resume_image(directory / "image.enc", manifest, key, ident, staging)
        timings["open"] = clock() - t
        inspected = json.loads((staging / "container.json").read_text(encoding="utf-8"))
        holder_record = json.loads((staging / "holder.json").read_text(encoding="utf-8"))

        # The holder: started again after a reboot, or made again if it is gone.
        holder = str(manifest["holder_name"])
        current = _inspect(api, holder)
        if current is None:
            name = urllib.parse.quote(holder, safe="")
            status, data = api(
                "POST", f"/containers/create?name={name}", fresh_holder_body(holder_record)
            )
            if status != 201:
                raise ResumeRefused("no_holder", f"holder create: HTTP {status} {data}")
            current = _inspect(api, holder)
        if current is None:
            raise ResumeRefused("no_holder", "holder missing after create")
        if not (current.get("State") or {}).get("Running"):
            rc, _, err = run(["docker", "start", holder], timeout=60.0)
            if rc != 0:
                raise ResumeRefused("no_holder", f"holder start: {err[:200]}")
            current = _inspect(api, holder) or current

        # The old container, stopped by the dump, lends its name to the copy and
        # is kept, so a failed restore can still start it cold. Only ours.
        old = _inspect(api, container_name)
        if old is not None:
            if not _is_attempts(old, attempt_id):
                raise ResumeRefused("restore_failed", "a container of another attempt has the name")
            if (old.get("State") or {}).get("Running"):
                raise ResumeRefused("restore_failed", "the job's container is already running")
            stale = _inspect(api, parked)
            if stale is not None:
                if not _is_attempts(stale, attempt_id) or (stale.get("State") or {}).get("Running"):
                    raise ResumeRefused("restore_failed", f"{parked} is not this attempt's")
                run(["docker", "rm", "-f", parked], timeout=60.0)
            rc, _, err = run(["docker", "rename", container_name, parked], timeout=60.0)
            if rc != 0:
                raise ResumeRefused("restore_failed", f"docker rename: {err[:200]}")
            renamed = True

        body = fresh_container_body(
            inspected, image=str(manifest["snapshot_image"]), holder_id=str(current["Id"])
        )
        name = urllib.parse.quote(container_name, safe="")
        status, data = api("POST", f"/containers/create?name={name}", body)
        if status != 201:
            raise ResumeRefused("restore_failed", f"container create: HTTP {status} {data}")
        created = True
        installed = privd(
            "resume_install",
            container=container_name,
            job_id=job_id,
            attempt_id=attempt_id,
            name=str(manifest["checkpoint_name"]),
        )
        if not installed.get("ok"):
            raise ResumeRefused("restore_failed", str(installed.get("error") or "resume_install"))
        t = clock()
        rc, out, err = run(
            ["docker", "start", "--checkpoint", str(manifest["checkpoint_name"]), container_name],
            timeout=900.0,
        )
        if rc != 0:
            raise ResumeRefused(
                "restore_failed", f"docker start --checkpoint: {(err or out)[:300]}"
            )
        timings["docker_restore"] = clock() - t
        if int(manifest.get("cuda_processes") or 0):
            t = clock()
            for action in ("restore", "unlock"):
                reply = _cuda(privd, container_name, action)
                if not reply.get("ok"):
                    raise ResumeRefused("restore_failed", f"cuda {action}: {reply.get('error')}")
            timings["cuda_restore"] = clock() - t
        after = _inspect(api, container_name)
        if after is None or not (after.get("State") or {}).get("Running"):
            raise ResumeRefused("restore_failed", "the restored container is not running")
        run(
            ["docker", "update", "--restart", _restart_flag(manifest), container_name],
            timeout=30.0,
        )
        run(
            ["docker", "checkpoint", "rm", container_name, str(manifest["checkpoint_name"])],
            timeout=120.0,
        )
        if renamed:
            # Without -v, as the agent removes job containers: the copy mounts the
            # source's anonymous volumes (fresh_container_body).
            rc, _, err = run(["docker", "rm", "-f", parked], timeout=60.0)
            if rc != 0:
                log.warning("automatic resume: %s was not removed: %s", parked, err[:200])
            else:
                run(prune_snapshots_command(container_name), timeout=120.0)
        resumed_at = clock()
        result.update(
            ok=True,
            reason="protected",
            paused_at=float(manifest.get("paused_at") or started),
            resumed_at=resumed_at,
            container_id=str(after.get("Id") or "")[:12],
        )
        discard_resume(job_id, attempt_id, privd=privd, run=run, root=root, keep_snapshot=True)
    except ResumeRefused as exc:
        result.update(reason=exc.reason, error=exc.detail)
        log.warning(
            "automatic resume: restore of %s refused (%s): %s",
            container_name,
            exc.reason,
            exc.detail,
        )
    except Exception as exc:
        result.update(reason="restore_failed", error=f"{type(exc).__name__}: {exc}")
        log.exception("automatic resume: restore of %s failed", container_name)
    if not result["ok"]:
        if created:
            run(["docker", "rm", "-f", container_name], timeout=60.0)
        if renamed:
            rc, _, err = run(["docker", "rename", parked, container_name], timeout=60.0)
            if rc != 0:
                log.error("automatic resume: %s could not get its name back: %s", parked, err[:200])
        shutil.rmtree(_safe_dir(root, job_id, attempt_id) / "staging", ignore_errors=True)
    result["timings"] = timings
    result["seconds"] = clock() - started
    return result


def _is_attempts(inspected: dict[str, Any], attempt_id: str) -> bool:
    labels = (inspected.get("Config") or {}).get("Labels") or {}
    return labels.get("ai.xcelsior.attempt_id") == attempt_id


_RESTART_NAMES = frozenset({"no", "on-failure", "always", "unless-stopped"})


def _restart_flag(manifest: dict[str, Any]) -> str:
    """The job's own restart policy, from the manifest, as ``docker update`` takes it."""
    policy = manifest.get("restart_policy")
    policy = policy if isinstance(policy, dict) else {}
    name = str(policy.get("Name") or "no")
    if name not in _RESTART_NAMES:
        name = "no"
    retries = policy.get("MaximumRetryCount")
    retries = retries if type(retries) is int and 0 < retries <= 100 else 0
    return f"{name}:{retries}" if name == "on-failure" and retries else name


def cold_restart(
    *,
    job_id: str,
    attempt_id: str,
    container_name: str,
    run: Runner = _run,
    api: Callable[..., tuple[int, Any]] = docker_api,
    root: Path | None = None,
) -> dict[str, Any]:
    """Start a paused job's stopped container from the beginning, as a reboot would.

    The fall-through when a restore fails: Docker would have restarted the
    container on boot by its restart policy, had the pause not set it to "no".
    Call it before :func:`discard_resume`, which deletes the manifest that
    records the policy. A container of another attempt is never started.
    """
    root = root or resume_root()
    result: dict[str, Any] = {"ok": False, "error": ""}
    try:
        manifest = pending_resume(job_id, attempt_id, root=root) or {}
        old = _inspect(api, container_name)
        if old is None or not _is_attempts(old, attempt_id):
            raise ResumeRefused("restore_failed", "the job's own container is not there")
        if not (old.get("State") or {}).get("Running"):
            holder = _inspect(api, holder_name(container_name))
            if holder is None:
                raise ResumeRefused("no_holder", "the job's network holder is gone")
            if not (holder.get("State") or {}).get("Running"):
                rc, _, err = run(["docker", "start", holder_name(container_name)], timeout=60.0)
                if rc != 0:
                    raise ResumeRefused("no_holder", f"holder start: {err[:200]}")
            # A pause that never wrote its manifest has no record of the policy:
            # the container keeps whatever it has rather than being set to "no".
            if isinstance(manifest.get("restart_policy"), dict):
                run(
                    ["docker", "update", "--restart", _restart_flag(manifest), container_name],
                    timeout=30.0,
                )
            rc, _, err = run(["docker", "start", container_name], timeout=120.0)
            if rc != 0:
                raise ResumeRefused("restore_failed", f"docker start: {err[:200]}")
        after = _inspect(api, container_name)
        if after is None or not (after.get("State") or {}).get("Running"):
            raise ResumeRefused("restore_failed", "the container did not stay up")
        result.update(ok=True, container_id=str(after.get("Id") or "")[:12])
    except ResumeRefused as exc:
        result["error"] = exc.detail
        log.warning("automatic resume: cold restart of %s refused: %s", container_name, exc.detail)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        log.exception("automatic resume: cold restart of %s failed", container_name)
    return result


def _safe_dir(root: Path, job_id: str, attempt_id: str) -> Path:
    try:
        return _attempt_dir(root, job_id, attempt_id)
    except ResumeRefused:
        return root / "_refused"


def discard_resume(
    job_id: str,
    attempt_id: str,
    *,
    privd: Privd,
    run: Runner = _run,
    root: Path | None = None,
    keep_snapshot: bool = False,
    container_name: str | None = None,
) -> dict[str, Any]:
    """Delete a paused attempt's saved image, its manifest and (unless kept) its snapshot.

    ``keep_snapshot`` is for a restored job: the snapshot is now the image its
    container runs from, and goes when that container is removed.
    """
    root = root or resume_root()
    try:
        directory = _attempt_dir(root, job_id, attempt_id)
    except ResumeRefused:
        return {"discarded": False, "error": "unsafe id"}
    manifest = pending_resume(job_id, attempt_id, root=root) or {}
    if directory.exists():
        # Docker wrote the dump as root; hand it to the agent before deleting.
        privd("resume_own", job_id=job_id, attempt_id=attempt_id)
        shutil.rmtree(directory, ignore_errors=True)
    if not keep_snapshot:
        name = container_name or str(manifest.get("container_name") or "")
        if name and checkpoint_part_is_safe(name):
            run(["docker", "rmi", snapshot_image(name)], timeout=120.0)
    return {
        "discarded": not directory.exists(),
        "blob_sha256": manifest.get("blob_sha256"),
    }
