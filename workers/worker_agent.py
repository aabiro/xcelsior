#!/usr/bin/env python3
# Xcelsior Worker Agent v2.2.0
# Pull-based GPU worker agent for distributed GPU scheduling.
#
# Architecture change from v1.0.0 (push-based):
#   - Agents POLL the scheduler for work instead of scheduler SSHing in
#   - Works behind CGNAT / firewalls (no inbound ports needed)
#   - Integrates Tailscale/Headscale for optional mesh networking
#   - Container lifecycle management with defense-in-depth security
#   - Mining detection heuristics
#   - Compute score benchmarking (XCU)
#   - Graceful stop for an operator's host eviction

import os


def drop_empty_settings(environ) -> list[str]:
    """Remove every ``XCELSIOR_*`` setting whose value is empty, so its default applies.

    The worker env template lists every setting with an empty value, and a
    systemd ``EnvironmentFile`` line ``KEY=`` sets ``KEY`` to "". Read as "",
    ``int("")`` stops the agent at import, and a socket path or a checkpoint
    directory of "" resolves to the working directory. Empty means "not set".
    """
    empty = [k for k, v in environ.items() if k.startswith("XCELSIOR_") and not v.strip()]
    for key in empty:
        del environ[key]
    return empty


# Auto-load .env file (must be before any os.environ reads) — except under the
# test suite. `.env` is the developer's own config, and it holds real
# credentials; loaded here, it silently filled every variable `.env.test` did
# not set, so tests passed or failed by whose machine ran them, and could reach
# live services with live keys. conftest sets XCELSIOR_SKIP_DOTENV before
# anything imports this module.
from dotenv import load_dotenv

if not os.environ.get("XCELSIOR_SKIP_DOTENV"):
    load_dotenv()
    drop_empty_settings(os.environ)

import base64
import json
import logging
import os
import posixpath
import re
import hashlib
import secrets
import signal
import shutil
import subprocess
import shlex
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from contextlib import ExitStack, suppress
from datetime import datetime
from pathlib import Path

# When launched as `python worker_agent.py`, this module is loaded as
# `__main__`. Some extracted helper modules lazily `import worker_agent`
# to access shared state; without this alias Python would import the file a
# second time under the `worker_agent` name, re-running top-level metric
# registration and crashing with duplicate Prometheus timeseries.
if __name__ == "__main__":
    sys.modules.setdefault("worker_agent", sys.modules[__name__])

try:
    import requests
except ImportError:
    print("Error: 'requests' module not found. Install with: pip install requests")
    sys.exit(1)

try:  # P2.4 — bandwidth / disk IO metrics. Optional: if psutil is missing, we
    # silently omit the fields rather than failing the agent.
    import psutil  # type: ignore
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore

from security import (
    admit_node,
    build_secure_docker_args,
    build_egress_iptables_rules,
    check_mining_heuristic,
    get_gpu_telemetry,
    get_local_versions,
    install_gvisor,
    is_gvisor_available,
    recommend_runtime,
)
import worker_privileged  # root helper client: mounts, LUKS, other users' processes

# ── NVML Telemetry (REPORT_FEATURE_1.md §Lightweight Monitoring) ─────
# Use pynvml bindings when available; security.py's get_gpu_telemetry()
# already delegates to nvml_telemetry when NVML is initialized.

try:
    from nvml_telemetry import (
        nvml_init,
        nvml_shutdown,
        is_nvml_available,
        collect_all_gpus,
        get_gpu_info_nvml,
        build_verification_report,
        get_gpu_compute_pids,
    )

    _nvml_imported = True
except ImportError:
    _nvml_imported = False

    def nvml_init():
        return False

    def nvml_shutdown():
        pass

    def is_nvml_available():
        return False

    def collect_all_gpus():
        return []

    def get_gpu_info_nvml():
        return None

    def build_verification_report(gpu_index=0):
        return None

    def get_gpu_compute_pids(gpu_index):
        return None


try:
    from nvml_telemetry import offered_gpu_uuids
except ImportError:  # an nvml_telemetry.py older than 2.5.5 beside this agent

    def offered_gpu_uuids():
        if (os.environ.get("XCELSIOR_GPU_UUIDS") or "").strip():
            # The host asked to keep GPUs back, and this copy cannot tell which
            # ones those are. Offer none rather than all.
            return frozenset()
        return None


def gpu_is_offered(gpu_uuid) -> bool:
    """Whether this host offers the GPU with this UUID (XCELSIOR_GPU_UUIDS; unset is all)."""
    offered = offered_gpu_uuids()
    return offered is None or str(gpu_uuid or "") in offered


# ── Configuration ─────────────────────────────────────────────────────

# Required
HOST_ID = os.environ.get("XCELSIOR_HOST_ID")
SCHEDULER_URL = os.environ.get("XCELSIOR_SCHEDULER_URL")

# Auth
API_TOKEN = os.environ.get("XCELSIOR_API_TOKEN", "")
OAUTH_CLIENT_ID = os.environ.get("XCELSIOR_OAUTH_CLIENT_ID", "")
OAUTH_CLIENT_SECRET = os.environ.get("XCELSIOR_OAUTH_CLIENT_SECRET", "")
OAUTH_SCOPE = os.environ.get("XCELSIOR_OAUTH_SCOPE", "api").strip()
OAUTH_TOKEN_URL = os.environ.get("XCELSIOR_OAUTH_TOKEN_URL", "")
OAUTH_TOKEN_TIMEOUT_SEC = int(os.environ.get("XCELSIOR_OAUTH_TOKEN_TIMEOUT_SEC", "10"))
OAUTH_TOKEN_REFRESH_SKEW_SEC = int(os.environ.get("XCELSIOR_OAUTH_TOKEN_REFRESH_SKEW_SEC", "60"))

# Optional tuning
HOST_COUNTRY = os.environ.get("XCELSIOR_COUNTRY", "").strip().upper()
HOST_REGION = os.environ.get("XCELSIOR_REGION", "").strip()
HOST_SSH_USER = os.environ.get("XCELSIOR_HOST_SSH_USER", "").strip()
HEARTBEAT_INTERVAL = int(os.environ.get("XCELSIOR_HEARTBEAT_INTERVAL", "10"))
POLL_INTERVAL = int(os.environ.get("XCELSIOR_POLL_INTERVAL", "5"))
MINING_CHECK_INTERVAL = int(os.environ.get("XCELSIOR_MINING_CHECK_INTERVAL", "60"))
MAX_CONSECUTIVE_FAILURES = int(os.environ.get("XCELSIOR_MAX_FAILURES", "30"))
CONTAINER_START_TIMEOUT = int(os.environ.get("XCELSIOR_CONTAINER_START_TIMEOUT", "180"))
IMAGE_PREPULL_ENABLED = os.environ.get("XCELSIOR_IMAGE_PREPULL_ENABLED", "true").lower() in (
    "1",
    "true",
    "yes",
    "on",
)
IMAGE_PREPULL_INTERVAL = int(os.environ.get("XCELSIOR_IMAGE_PREPULL_INTERVAL", "60"))
IMAGE_WARMER_ENABLED = os.environ.get("XCELSIOR_IMAGE_WARMER_ENABLED", "true").lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# Tailscale / Headscale
TAILSCALE_ENABLED = os.environ.get("XCELSIOR_TAILSCALE_ENABLED", "").lower() in ("1", "true", "yes")
TAILSCALE_AUTHKEY = os.environ.get("XCELSIOR_TAILSCALE_AUTHKEY", "")
HEADSCALE_URL = os.environ.get("XCELSIOR_HEADSCALE_URL", "")
TAILSCALE_SOCKET = os.environ.get("XCELSIOR_TAILSCALE_SOCKET", "").strip()

# gVisor preference
PREFER_GVISOR = os.environ.get("XCELSIOR_PREFER_GVISOR", "true").lower() in ("1", "true", "yes")

#: 2.3.0: GPU identity and allocatable VRAM in the verification report, deferred
#: reverification, host-fault failure codes.
#: 2.4.0: each observed GPU carries its outside use (compute processes the agent
#: did not start); the benchmark waits while there is any.
#: 2.4.1: an instance's welcome banner fits a phone-width terminal, and the GPU
#: device groups a container is given get names (no more "groups: cannot find
#: name for group ID 992" in every shell).
#: 2.4.2: a job container counts as the agent's own only while it holds that
#: attempt's authority (anything else on a GPU is outside use), and
#: stop_container with remove=false stops a container and keeps it.
#: 2.4.3: a container the agent stops and keeps, or fences, gets restart policy
#: "no", so Docker does not start it again when its daemon restarts or the host
#: reboots.
#: 2.4.4: while Docker cannot say which containers are the agent's, a container
#: process on a GPU makes the outside-use listing unavailable instead of
#: counting the renter's own job as outside use.
#: 2.4.5: security.py is refreshed with the agent, carrying job containers
#: without an nproc ulimit (it counted the host user's processes as theirs).
#: 2.4.6: carries xcelsior-bench 1.2.0, which judges thermal throttling by the
#: speed it costs, so a GPU holding its own temperature target at speed passes.
#: 2.4.7: with XCELSIOR_GPU_SHARING, runs the GPU broker (gpu_broker.py): the
#: host's leased and declared work is a host workload, not outside use, and
#: Xcelsior's jobs lease the shared GPU before they start.
#: 2.4.8: carries worker_image_cache.py, whose pre-pull checks the cache cap
#: and free disk before every pull. A change to a sibling module alone needs a
#: new version: at the same version and agent sha the upgrade is skipped.
#: 2.4.9: the image warmer's closing line counts the images that landed, so a
#: batch the pre-pull skipped for disk no longer reports every image cached.
#: 2.5.0: a batch job gets a writable home (a bounded tmpfs owned by its user)
#: when the image's home holds only dotfiles, so Jupyter images and jobs that
#: cache to ~ start on the read-only root (security.py changes with it).
#: 2.5.1: a managed engine's model cache stays on the host that runs it.
#: 2.5.2: benchmarks every GPU on the host at once, one process per card given
#: only that card (xcelsior-bench 1.3.0 samples it by UUID and takes a host-wide
#: lock for its PCIe copies), skips a card its host is using, reports a card
#: that fails under full load with the reason, and reports the machine's CPU,
#: memory and Docker disk.
#: 2.5.3: says why a mount of platform storage failed (worker_nfs.py): the
#: server refused the export, the server could not be reached, or this host could
#: not mount at all, so the control plane counts only the host's own failures.
#: 2.5.4: self-update refreshes every signed file the host runs, not only the
#: ones split out of this file. A host on 2.5.3 ignores a sibling name it does
#: not already list, so this version has to land before those files can move.
#: 2.5.5: offers only the GPUs in XCELSIOR_GPU_UUIDS when it is set, so a host
#: keeps another GPU for its own work; an empty setting in worker.env takes its
#: default; an instance with an SSH key accepts key sign-in only.
#: 2.5.6: a checkpoint record counts only when it succeeded, names one safe
#: path segment, and has a creation time. A name alone, a slash, or ".." is
#: not a checkpoint (criu_hosts.py).
#: 2.5.7: Automatic Resume, Phase 1, off unless the host owner sets
#: XCELSIOR_AUTOMATIC_RESUME=1 and the control plane issues checkpoint keys. A
#: protected job is saved to local disk when the host reboots or powers off and
#: continues in a fresh container on the same GPU when the agent starts again
#: (criu_hosts.py, worker_privileged.py, mining_response.py).
#: 2.6.0: an upgrade installs only what a signed release manifest names. The
#: agent carries the release key, fetches the manifest from its own configured
#: source, and refuses an unsigned manifest, a release older than itself, and
#: any file that is not the released one. Before it, the agent installed
#: whatever URL and sha256 an upgrade command carried.
#: 2.6.1: a job is stopped early only by an operator's host eviction, which the
#: stop command names as an eviction. The GPU broker has no spot class: a rental
#: is committed, and the host's own work never takes the card from it
#: (gpu_broker.py, criu_hosts.py). A whole-machine rental holds every GPU on the
#: host through hardware_isolation; nothing else asks the agent for an
#: exclusive GPU, so the root helper no longer pauses other users' GPU
#: processes (worker_privileged.py).
#: 2.6.2: a host advertises gpu-criu only after a GPU job was saved and restored
#: on it under the driver it runs now, and XCELSIOR_CHECKPOINT_CLASS can lower
#: the class but never claim more (criu_hosts.py). A protected job it cannot
#: continue after a restart is never started again from the beginning: the run
#: ends as a host failure.
#: 2.6.3: a stop that keeps its container stores it in the control plane's disk
#: registry when the stop asks (store_disk): the container is committed, pushed
#: with a token for that instance's repository alone and removed once the
#: control plane holds it; a store carries on across an agent restart. A run
#: that comes with a stored disk (restore_disk) starts from it, and one that
#: cannot restore it never starts, so the instance stays stopped with its disk.
#: The host says it restores disks (capability disk_restore); placement sends
#: an instance that holds a disk only to such a host.
#: 2.6.4: no benchmark outlives the agent run that started it. Each benchmark
#: container is labelled with its run; the agent removes its own before it
#: exits (a stop, an upgrade or a rollback), and at startup and before every
#: benchmark it removes any an earlier run left, whose load is outside use
#: until then. A verification cut short by a shutdown is not reported. The
#: benchmark exits on SIGTERM, which as a container's PID 1 it ignored
#: (xcelsior_bench.py).
#: 2.6.5: the host sees what its machine is doing. The agent sends the lines
#: its owner's host panel shows (POST /agent/events): each check it runs and
#: what the server made of it, each network re-test, and each upgrade and
#: rollback. When only the network test fell short, the server can ask for it
#: again in the same check (network_retry), so one busy minute on a home
#: connection no longer costs a host its verification; a re-test the server
#: asks for later (reverify scope "network") measures the network alone and
#: reuses the day's GPU benchmark. After every check the journal says, in
#: plain words, what failed, what to do, and where the host panel is.
#: 2.6.6: each step of a check sends its line when it happens (2.6.5 sent
#: some only on the main loop's next pass). A worker that cannot see its GPU
#: says so (once per half hour, not on every restart), a check deferred for a
#: rental says it is waiting, and the GPU stage says what it measured. A
#: network reading that is missing says why (ping_error, throughput_error),
#: and missing ping evidence is reported as 100% loss, never as a perfect
#: line. A second network measurement waits a full minute, because the
#: download endpoint refuses a sooner one. The panel also hears when the
#: machine slept, when Docker stops answering, when Docker's disk is nearly
#: full, when the clock is off and when the NVIDIA driver was updated but not
#: loaded (check_machine_health), and the driver's Xid events that NVIDIA's
#: catalog puts on the machine (xid_listener). Its lines are dated by
#: Xcelsior's clock.
VERSION = "2.6.6"
_HOST_SSH_USER_RE = re.compile(r"\A[A-Za-z0-9_.-]{1,64}\Z")


def _reported_host_ssh_user() -> str:
    """Unix account the API should use for Docker-over-SSH host control.

    The provider wizard writes XCELSIOR_HOST_SSH_USER after it authorizes the
    platform public key in that account's authorized_keys. Do not infer root
    from a systemd process; that would break older installs that still rely on
    the deployment default XCELSIOR_SSH_USER.
    """
    if not HOST_SSH_USER:
        return ""
    if _HOST_SSH_USER_RE.fullmatch(HOST_SSH_USER):
        return HOST_SSH_USER
    log.warning("Ignoring invalid XCELSIOR_HOST_SSH_USER=%r", HOST_SSH_USER)
    return ""


def _self_sha256() -> str:
    """Return the sha256 of this worker_agent.py file (best-effort).

    Used for:
      - Reporting agent_sha256 in /host heartbeats so the control plane
        knows which bytes are actually running on this host.
      - Deciding whether an ``upgrade_agent`` directive is a no-op.
    Returns empty string on any error (the file must exist; this is
    almost always successful).
    """
    try:
        import hashlib

        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except Exception:
        return ""


# Reserved env-var keys the platform always injects into every container.
# User-supplied `environment` values for these keys are always overridden.
PLATFORM_ENV_KEYS = (
    "XCELSIOR_JOB_ID",
    "XCELSIOR_HOST_ID",
    "XCELSIOR_OWNER",
    "XCELSIOR_API_URL",
    "XCELSIOR_GPU_MODEL",
    "XCELSIOR_GPU_VRAM_GB",
    "XCELSIOR_INSTANCE_NAME",
    "XCELSIOR_PUBLIC_SSH_HOST",
    "XCELSIOR_PUBLIC_SSH_PORT",
    "XCELSIOR_TOOLS_PATH",
    "XCELSIOR_EXPOSED_PORTS",
    "XCELSIOR_AUTO_LAUNCH",
)

SERVERLESS_PLATFORM_ENV_KEYS = (
    "XCELSIOR_JOB_TYPE",
    "XCELSIOR_WORKER_ID",
    "XCELSIOR_ENDPOINT_ID",
    "XCELSIOR_HTTP_PORT",
    "XCELSIOR_HEALTH_CHECK_PATH",
    "XCELSIOR_API_TOKEN",
    "XCELSIOR_WORKER_CALLBACK_TOKEN",
)


def _compute_public_ssh_port(job_id: str) -> int:
    """Deterministic public SSH port for a job (mirrors SSH gateway mapping)."""
    try:
        return 10000 + (int(str(job_id)[:4], 16) % 55000)
    except (ValueError, TypeError):
        return 0


def build_platform_env(job: dict, gpu_info: dict | None = None) -> dict:
    """Return the reserved platform env-var dict for ``job``.

    These keys are injected *after* user-supplied env so users cannot override
    them. Always returns strings (docker env requires string values).
    """
    job = job or {}
    job_id = str(job.get("job_id", "") or "")
    gi = gpu_info or {}
    api_url = os.environ.get("XCELSIOR_API_URL", "https://xcelsior.ca")
    # P2.1: surface tools path and user-requested exposed ports / auto-launch
    # services so containers can discover them without a second API round-trip.
    exposed_ports = job.get("exposed_ports") or []
    if isinstance(exposed_ports, (list, tuple)):
        exposed_ports_s = ",".join(str(int(p)) for p in exposed_ports if str(p).strip())
    else:
        exposed_ports_s = ""
    auto_launch = job.get("auto_launch") or []
    if isinstance(auto_launch, (list, tuple)):
        auto_launch_s = ",".join(str(s).strip().lower() for s in auto_launch if str(s).strip())
    else:
        auto_launch_s = ""
    env = {
        "XCELSIOR_JOB_ID": job_id,
        "XCELSIOR_HOST_ID": str(HOST_ID or ""),
        "XCELSIOR_OWNER": str(job.get("owner", "") or ""),
        "XCELSIOR_API_URL": str(api_url),
        "XCELSIOR_GPU_MODEL": str(gi.get("gpu_model", "") or ""),
        "XCELSIOR_GPU_VRAM_GB": str(gi.get("total_vram_gb", "") or ""),
        "XCELSIOR_INSTANCE_NAME": str(job.get("name", "") or job_id),
        "XCELSIOR_PUBLIC_SSH_HOST": "connect.xcelsior.ca",
        "XCELSIOR_PUBLIC_SSH_PORT": str(_compute_public_ssh_port(job_id)),
        "XCELSIOR_TOOLS_PATH": "/opt/xcelsior/bin",
        "XCELSIOR_EXPOSED_PORTS": exposed_ports_s,
        "XCELSIOR_AUTO_LAUNCH": auto_launch_s,
    }
    if str(job.get("job_type") or "").strip() == "serverless_worker":
        env.update(
            {
                "XCELSIOR_JOB_TYPE": "serverless_worker",
                "XCELSIOR_WORKER_ID": str(job.get("serverless_worker_id") or ""),
                "XCELSIOR_ENDPOINT_ID": str(job.get("serverless_endpoint_id") or ""),
                "XCELSIOR_HTTP_PORT": str(job.get("http_port") or 8080),
                "XCELSIOR_HEALTH_CHECK_PATH": str(job.get("health_check_path") or "/health"),
            }
        )
        env["XCELSIOR_API_TOKEN"] = ""
        env["XCELSIOR_WORKER_CALLBACK_TOKEN"] = str(job.get("_serverless_callback_token") or "")
    return env


# ── Logging ───────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("xcelsior-worker")

# ── Metrics ──────────────────────────────────────────────────────────
from prometheus_client import Counter as _PromCounter
from prometheus_client import REGISTRY as _PROM_REGISTRY


def _register_counter_once(name: str, doc: str, labels: list[str]):
    """Register a prometheus Counter, reusing an existing collector if present.

    Worker processes can import this module through multiple paths
    (`__main__` + `worker_agent`) during warm reload / lazy helper imports.
    Prometheus raises `ValueError: Duplicated timeseries ...` on duplicate
    registration; in that case reuse the already-registered collector.
    """
    try:
        return _PromCounter(name, doc, labels)
    except ValueError:
        # prometheus_client does not expose a public "get collector by name"
        # API; `_names_to_collectors` is the canonical internal map used for
        # duplicate detection.
        existing = getattr(_PROM_REGISTRY, "_names_to_collectors", {}).get(name)
        if existing is None:
            raise
        return existing


_motd_reinjection_total = _register_counter_once(
    "xcelsior_worker_motd_reinjection_total",
    "Shell/MOTD re-injection attempts by outcome",
    ["result"],
)

# P3/C7 — unknown/rejected commands at the drain-side allowlist gate.
_agent_commands_rejected_total = _register_counter_once(
    "xcelsior_worker_agent_commands_rejected_total",
    "Agent commands rejected by worker-side allowlist (defence-in-depth)",
    ["command"],
)

# ── Shutdown Coordination ────────────────────────────────────────────

_shutdown = threading.Event()
_active_containers = {}  # job_id -> container_name
_missing_stop_container_log_at = {}  # container_name -> last absent-stop log time
_adopted_containers = set()  # recovered fenced attempts preserved across agent restarts
_active_lock = threading.Lock()
_image_pull_lock = threading.Lock()  # serialize job pulls vs idle/startup warmers
_oauth_lock = threading.Lock()
_oauth_access_token = ""
_oauth_access_token_expires_at = 0.0


def _signal_handler(signum, frame):
    """Handle SIGTERM/SIGINT — graceful shutdown."""
    sig_name = signal.Signals(signum).name
    log.info("Received %s — initiating graceful shutdown", sig_name)
    _shutdown.set()


def _install_signal_handlers():
    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)


# ── GPU Queries ──────────────────────────────────────────────────────


# Explicit 1:1 map from raw ``nvidia-smi --query-gpu=name`` output to the
# canonical short title used everywhere else in the platform (the GPU models
# of the public hardware list, hosts/gpu_catalog.json). This map
# is the ONLY place raw vendor names are translated — no fuzzy matching,
# no regex normalizer. Unknown names cause the host to quarantine.
_NVIDIA_SMI_NAME_MAP: dict[str, str] = {
    # ── NVIDIA Data Center ──
    "NVIDIA B200": "B200",
    "NVIDIA H200": "H200",
    "NVIDIA H100 80GB HBM3": "H100",
    "NVIDIA H100 PCIe": "H100",
    "NVIDIA H100": "H100",
    "NVIDIA H100 NVL": "H100 NVL",
    "NVIDIA A100-SXM4-80GB": "A100",
    "NVIDIA A100-SXM4-40GB": "A100",
    "NVIDIA A100-PCIE-40GB": "A100",
    "NVIDIA A100 80GB PCIe": "A100",
    "NVIDIA A40": "A40",
    "NVIDIA A30": "A30",
    "NVIDIA A10": "A10",
    "NVIDIA A16": "A16",
    "NVIDIA L40S": "L40S",
    "NVIDIA L40": "L40",
    "NVIDIA L4": "L4",
    "Tesla T4": "T4",
    "Tesla V100-SXM2-32GB": "V100",
    "Tesla V100-PCIE-32GB": "V100",
    "Tesla V100-SXM2-16GB": "V100",
    "Tesla V100-PCIE-16GB": "V100",
    # ── NVIDIA RTX 50 Series ──
    "NVIDIA GeForce RTX 5090": "RTX 5090",
    "NVIDIA GeForce RTX 5080": "RTX 5080",
    "NVIDIA GeForce RTX 5070 Ti": "RTX 5070 Ti",
    "NVIDIA GeForce RTX 5070": "RTX 5070",
    "NVIDIA GeForce RTX 5060 Ti": "RTX 5060 Ti",
    "NVIDIA GeForce RTX 5060": "RTX 5060",
    # ── NVIDIA RTX 40 Series ──
    "NVIDIA GeForce RTX 4090": "RTX 4090",
    "NVIDIA GeForce RTX 4080 SUPER": "RTX 4080 Super",
    "NVIDIA GeForce RTX 4080": "RTX 4080",
    "NVIDIA GeForce RTX 4070 Ti SUPER": "RTX 4070 Ti Super",
    "NVIDIA GeForce RTX 4070 Ti": "RTX 4070 Ti",
    "NVIDIA GeForce RTX 4070 SUPER": "RTX 4070 Super",
    "NVIDIA GeForce RTX 4070": "RTX 4070",
    "NVIDIA GeForce RTX 4060 Ti": "RTX 4060 Ti",
    "NVIDIA GeForce RTX 4060": "RTX 4060",
    # ── NVIDIA RTX 30 Series ──
    "NVIDIA GeForce RTX 3090 Ti": "RTX 3090 Ti",
    "NVIDIA GeForce RTX 3090": "RTX 3090",
    "NVIDIA GeForce RTX 3080 Ti": "RTX 3080 Ti",
    "NVIDIA GeForce RTX 3080": "RTX 3080",
    "NVIDIA GeForce RTX 3070 Ti": "RTX 3070 Ti",
    "NVIDIA GeForce RTX 3070": "RTX 3070",
    "NVIDIA GeForce RTX 3060 Ti": "RTX 3060 Ti",
    "NVIDIA GeForce RTX 3060": "RTX 3060",
    # ── NVIDIA RTX 20 Series ──
    "NVIDIA GeForce RTX 2080 Ti": "RTX 2080 Ti",
    "NVIDIA GeForce RTX 2080 SUPER": "RTX 2080 Super",
    "NVIDIA GeForce RTX 2080": "RTX 2080",
    "NVIDIA GeForce RTX 2070 SUPER": "RTX 2070 Super",
    "NVIDIA GeForce RTX 2070": "RTX 2070",
    "NVIDIA GeForce RTX 2060 SUPER": "RTX 2060 Super",
    "NVIDIA GeForce RTX 2060": "RTX 2060",
    # ── NVIDIA Workstation ──
    "NVIDIA RTX 6000 Ada Generation": "RTX 6000 Ada",
    "NVIDIA RTX 5000 Ada Generation": "RTX 5000 Ada",
    "NVIDIA RTX 4000 Ada Generation": "RTX 4000 Ada",
    "NVIDIA RTX A6000": "RTX A6000",
    "NVIDIA RTX A5000": "RTX A5000",
    "NVIDIA RTX A4000": "RTX A4000",
    # ── AMD Data Center ──
    "AMD Instinct MI300X": "MI300X",
    "AMD Instinct MI250X": "MI250X",
    "AMD Instinct MI210": "MI210",
    # ── AMD Consumer ──
    "AMD Radeon RX 7900 XTX": "RX 7900 XTX",
    "AMD Radeon RX 7900 XT": "RX 7900 XT",
}


def _canonicalize_gpu_model(raw_name: str) -> str:
    """Translate a raw nvidia-smi GPU name to its canonical short title.

    Returns the canonical short title (e.g. ``RTX 4090``) if known, or
    the raw name as a last-resort fallback so the scheduler can still
    see the host. Unknown names should be added to
    ``_NVIDIA_SMI_NAME_MAP`` and the hardware list (``hosts/gpu_catalog.json``),
    and the GPU type priced in the daily price book.
    """
    name = (raw_name or "").strip()
    if not name:
        return ""
    mapped = _NVIDIA_SMI_NAME_MAP.get(name)
    if mapped:
        return mapped
    log.warning(
        "Unknown nvidia-smi GPU name %r — add to _NVIDIA_SMI_NAME_MAP",
        name,
    )
    return name


def _gpu_info_from_env() -> dict | None:
    """Optional overrides when auto-detection fails or returns an unmapped name."""
    model_raw = os.environ.get("XCELSIOR_GPU_MODEL", "").strip()
    if not model_raw:
        return None
    model = _canonicalize_gpu_model(model_raw)
    if not model:
        return None
    vram_raw = os.environ.get("XCELSIOR_GPU_VRAM_GB", "").strip()
    try:
        total_vram = round(float(vram_raw), 2) if vram_raw else 0.0
    except ValueError:
        total_vram = 0.0
    if total_vram <= 0:
        return None
    return {
        "gpu_model": model,
        "total_vram_gb": total_vram,
        "free_vram_gb": total_vram,
    }


def get_gpu_info():
    """Query GPU name, total VRAM, free VRAM.

    Prefers NVML (pynvml) when available per REPORT_FEATURE_1.md:
    "avoid calling the nvidia-smi binary... use Python bindings to
    interact with libnvidia-ml.so directly."

    Falls back to nvidia-smi subprocess if NVML is not initialized.
    Returns dict with gpu_model, total_vram_gb, free_vram_gb.
    Raises RuntimeError on failure.
    """

    def _finish(info: dict | None) -> dict:
        if info and info.get("gpu_model"):
            return info
        env_info = _gpu_info_from_env()
        if env_info:
            log.warning("GPU auto-detection incomplete; using XCELSIOR_GPU_* env overrides")
            return env_info
        if info:
            return info
        raise RuntimeError("No GPU detected")

    # Try NVML first
    if is_nvml_available():
        info = get_gpu_info_nvml()
        if info:
            info["gpu_model"] = _canonicalize_gpu_model(info.get("gpu_model", ""))
            return _finish(info)

    # Fallback: nvidia-smi subprocess
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        lines = [line for line in result.stdout.strip().split("\n") if line.strip()]
        if not lines:
            raise RuntimeError("No GPU found in nvidia-smi output")
        rows = [[p.strip() for p in line.split(",")] for line in lines]
        for row in rows:
            if len(row) != 4:
                raise RuntimeError(f"Unexpected nvidia-smi format: {lines[0]}")
        offered = [row for row in rows if gpu_is_offered(row[0])]
        if not offered:
            raise RuntimeError(
                "XCELSIOR_GPU_UUIDS names no GPU on this machine (nvidia-smi -L lists them)"
            )
        parts = offered[0][1:]

        return _finish(
            {
                "gpu_model": _canonicalize_gpu_model(parts[0]),
                "total_vram_gb": round(float(parts[1]) / 1024, 2),
                "free_vram_gb": round(float(parts[2]) / 1024, 2),
            }
        )
    except subprocess.TimeoutExpired as e:
        env_info = _gpu_info_from_env()
        if env_info:
            log.warning("nvidia-smi timed out; using XCELSIOR_GPU_* env overrides")
            return env_info
        raise RuntimeError("nvidia-smi timed out") from e
    except subprocess.CalledProcessError as e:
        env_info = _gpu_info_from_env()
        if env_info:
            log.warning("nvidia-smi failed; using XCELSIOR_GPU_* env overrides")
            return env_info
        raise RuntimeError(f"nvidia-smi failed: {e.stderr}") from e
    except (ValueError, IndexError) as e:
        env_info = _gpu_info_from_env()
        if env_info:
            log.warning("nvidia-smi parse failed (%s); using XCELSIOR_GPU_* env overrides", e)
            return env_info
        raise RuntimeError(f"Failed to parse nvidia-smi output: {e}") from e


def get_host_ip():
    """Best-effort detection of the primary host IP.

    Priority:
      1. Explicit XCELSIOR_HOST_IP env override.
      2. Tailscale mesh IP — but *only* when tailscaled is actually running and
         the IP is bound to a local interface.  A stale IP from a previous
         session (tailscaled stopped, interface gone) is silently skipped so
         the API never tries to SSH into an unreachable 100.64.x.x address.
      3. hostname -I (first non-loopback IPv4).
      4. ip-route src fallback.
    """
    # Allow explicit override via env var (useful when Tailscale and Headscale
    # assign different IPs and the scheduler sees a different one)
    override = os.environ.get("XCELSIOR_HOST_IP")
    if override:
        return override

    # Prefer mesh IP when tailscale is installed and joined — reachable from the
    # API gateway for SSH/terminal even if XCELSIOR_TAILSCALE_ENABLED is off.
    try:
        r = subprocess.run(
            ["tailscale", "ip", "-4"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            ts_ip = r.stdout.strip().split("\n")[0]
            # Verify the IP is actually bound to a local interface. When
            # tailscaled has stopped the IP lingers in its state file but
            # isn't routable — reporting it would make the web terminal fail
            # with "tcp/22 timeout".
            if _ip_is_local(ts_ip):
                return ts_ip
            else:
                log.info(
                    "Tailscale reports IP %s but it is not bound to any "
                    "local interface — skipping (tailscaled may be stopped)",
                    ts_ip,
                )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # hostname -I
    try:
        r = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            ips = r.stdout.strip().split()
            if ips:
                return ips[0]
    except Exception as e:
        log.debug("hostname -I failed: %s", e)

    # ip route fallback
    try:
        r = subprocess.run(["ip", "route", "get", "1"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            match = re.search(r"src (\S+)", r.stdout)
            if match:
                return match.group(1)
    except Exception as e:
        log.debug("ip route fallback failed: %s", e)

    return "unknown"


def _ip_is_local(ip: str) -> bool:
    """Return True when *ip* is bound to a local network interface.

    Uses ``ip -o addr show`` which is available on every Linux distro that
    ships iproute2.  Falls back to True (optimistic) if the check fails —
    better to report a possibly-stale IP than silently hide it.
    """
    try:
        r = subprocess.run(
            ["ip", "-o", "addr", "show"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0:
            return ip in r.stdout
    except Exception:
        pass
    # Optimistic fallback — can't tell, assume reachable.
    return True


# ── Compute Score Benchmark ──────────────────────────────────────────


#: The verification benchmark, run by the agent's own Python or in BENCHMARK_IMAGE.
#: The benchmark is ``xcelsior_bench.py``: one versioned file, shared with
#: renters (``python3 xcelsior_bench.py`` inside an instance gives numbers
#: comparable to a host's published ones). The agent runs its source with
#: ``python -c``, in this venv or in BENCHMARK_IMAGE, so nothing is installed in
#: the image. It is a sibling module: ``upgrade_agent`` fetches and verifies it.
BENCH_FILE = "xcelsior_bench.py"
#: Length of the sustained-load phase. The benchmark runs at admission and at
#: re-verification, and only while the host is idle (see _start_reverification).
BENCH_SUSTAINED_SEC = int(os.environ.get("XCELSIOR_BENCH_SUSTAINED_SEC", "300"))


#: sha256 of the xcelsior_bench.py this agent was built with. An agent that was
#: upgraded from a version that did not know the file never received it
#: (upgrade_agent skips sibling modules it does not know), so it fetches the
#: file from the scheduler and accepts it only if it matches this.
#: tests/test_xcelsior_bench.py keeps it equal to the file.
BENCH_SHA256 = "6ea373be29064b7ebb597b6a0691c267a9cdd847a528a758d585cfb0a0e9dc21"


def _bench_source() -> str | None:
    path = _sibling_module_dir(BENCH_FILE) / BENCH_FILE
    try:
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == BENCH_SHA256:
            return data.decode("utf-8")
        log.warning("%s differs from the one this agent was built with; fetching it", BENCH_FILE)
    except OSError:
        log.info("%s not installed yet; fetching it", BENCH_FILE)
    if not SCHEDULER_URL:
        return None
    fetched = _download_and_verify(
        f"{SCHEDULER_URL.rstrip('/')}/static/{BENCH_FILE}", BENCH_SHA256, max_bytes=1024 * 1024
    )
    if fetched is None:
        log.warning("Benchmark file %s unavailable", BENCH_FILE)
        return None
    try:
        path.write_bytes(fetched)
    except OSError as exc:
        log.warning("Could not install %s (running it anyway): %s", BENCH_FILE, exc)
    return fetched.decode("utf-8")


def _verification_fields(bench: dict) -> dict:
    """The flat fields the server's checks read, plus the full benchmark report.

    The peak temperature now comes from the sustained-load phase, which
    replaced the old 15-second thermal loop.
    """
    sustained = bench.get("sustained") or {}
    errors = bench.get("errors") or {}
    fields = {
        key: bench.get(key)
        for key in (
            "gpu_model",
            "total_vram_gb",
            "board_vram_gb",
            "compute_capability",
            "cuda_version",
            "driver_version",
            "allocatable_vram_gb",
            "free_vram_gb_at_probe",
            "pcie_bandwidth_gbps",
            "pcie_h2d_gbps",
            "pcie_d2h_gbps",
        )
        if bench.get(key) is not None
    }
    fields["tflops"] = bench.get("fp16_tflops") or 0
    fields["gpu_temp_celsius"] = sustained.get("temp_peak_c")
    fields["gpu_temp_avg_celsius"] = sustained.get("temp_p50_c")
    fields["gpu_temp_samples"] = sustained.get("samples", 0) if sustained.get("temp_peak_c") else 0
    for name, key in (
        ("allocatable_vram", "allocatable_vram_error"),
        ("pcie", "pcie_error"),
        ("sustained", "thermal_error"),
    ):
        if errors.get(name):
            fields[key] = errors[name]
    if "pcie_bandwidth_gbps" not in fields:
        fields["pcie_bandwidth_gbps"] = 0
    fields["bench"] = bench
    return fields


#: Where the benchmark runs when the agent's venv has no PyTorch, which is how
#: install.sh sets it up (the wheels are ~2.5 GB that only this benchmark needs).
#: Without a benchmark the host never sends a verification report and stays
#: pending. CUDA 12.4 runtime: needs driver 550+, the documented minimum.
BENCHMARK_IMAGE = os.environ.get(
    "XCELSIOR_BENCHMARK_IMAGE", "pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime"
)


def _run_benchmark(cmd: list[str], timeout: int, env: dict | None = None) -> dict | None:
    """The benchmark's JSON report, or ``{"error": "failed", "reason": ...}`` when it gave none."""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        if result.stdout.strip():
            # The benchmark prints its report, an error report included, as the
            # last line; its exit code only says whether that was an error.
            return json.loads(result.stdout.strip().splitlines()[-1])
        tail = (result.stderr or "").strip().splitlines()[-1:] or [""]
        log.warning("Benchmark exited %s: %s", result.returncode, result.stderr.strip()[-300:])
        reason = f"the benchmark exited with code {result.returncode}"
        return {"error": "failed", "reason": f"{reason}: {tail[0]}"[:300] if tail[0] else reason}
    except subprocess.TimeoutExpired:
        log.warning("Benchmark timed out after %ss", timeout)
        return {"error": "failed", "reason": f"the benchmark did not finish in {timeout}s"}
    except Exception as e:
        log.warning("Benchmark failed: %s", e)
        return {"error": "failed", "reason": f"the benchmark failed: {type(e).__name__}"}


# ── Registry credentials for pulls and pushes ────────────────────────
# The docker CLI reads ~/.docker/config.json of whoever runs it. On a provider
# host that file belongs to the operator: it can name a desktop credential
# helper (which has no session bus under systemd, so every pull dies with
# "error getting credentials"), and it can hold the operator's own logins,
# which a tenant-named image must never be pulled with. The worker therefore
# runs registry operations against its own config directory, holding only the
# credentials the worker was itself provisioned with in its environment.
_REGISTRY_PLACEHOLDER_HOST = "registry.xcelsior.invalid"
_registry_config_lock = threading.Lock()
_registry_config_dir_cached: str | None = None


def _registry_host(url: str) -> str:
    host = url.strip()
    for scheme in ("https://", "http://"):
        if host.startswith(scheme):
            host = host[len(scheme) :]
    return host.split("/", 1)[0]


def _registry_auths_from_env() -> dict:
    """Registry logins the worker was provisioned with, keyed by registry host."""
    # Never empty. A docker config with no auths, credsStore or credHelpers makes
    # the CLI pick a default credential store by itself (`pass`, else the desktop
    # keyring helper), which is the helper that fails under systemd. One entry
    # for a name that cannot resolve (RFC 6761 `.invalid`) turns that off.
    auths: dict = {_REGISTRY_PLACEHOLDER_HOST: {}}

    def _add(host: str, username: str, password: str) -> None:
        if host and username and password:
            token = base64.b64encode(f"{username}:{password}".encode()).decode()
            auths[host] = {"auth": token}

    _add(
        _registry_host(os.environ.get("XCELSIOR_REGISTRY_URL", "")),
        os.environ.get("XCELSIOR_REGISTRY_USERNAME", "").strip(),
        os.environ.get("XCELSIOR_REGISTRY_PASSWORD", ""),
    )
    # NGC's documented login: the literal user "$oauthtoken" and the API key.
    _add("nvcr.io", "$oauthtoken", os.environ.get("NGC_API_KEY", "").strip())
    return auths


def _registry_config_dir() -> str:
    """The worker's own docker config directory, written once per process.

    Holds ``auths`` only: no credsStore, no credHelpers, nothing inherited from
    the host account. If the state directory cannot be written a private
    temporary directory is used instead, so a pull is never run against the
    operator's config as a fallback.
    """
    global _registry_config_dir_cached
    with _registry_config_lock:
        if _registry_config_dir_cached:
            return _registry_config_dir_cached
        body = json.dumps({"auths": _registry_auths_from_env()})
        target = os.path.join(_WORKER_STATE_DIR, "docker-config")
        try:
            os.makedirs(target, mode=0o700, exist_ok=True)
            os.chmod(target, 0o700)
        except OSError as e:
            log.warning("Registry config dir %s unusable (%s); using a temporary one", target, e)
            target = tempfile.mkdtemp(prefix="xcelsior-docker-config-")
        tmp_path = os.path.join(target, "config.json.tmp")
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(body)
        os.replace(tmp_path, os.path.join(target, "config.json"))
        _registry_config_dir_cached = target
        return target


def registry_docker_cmd(*args: str) -> list[str]:
    """``docker <args>`` bound to the worker's own registry credentials."""
    return ["docker", "--config", _registry_config_dir(), *args]


def _use_worker_docker_config() -> None:
    """Every docker call this process makes reads the worker's own config.

    Pulls already passed ``--config``; ``docker run``, ``exec`` and the rest did
    not, so they read ~/.docker/config.json. The unit runs with
    ProtectHome=true, so that read failed and each call printed "WARNING: Error
    loading config file: /home/xcelsior/.docker/config.json: permission denied"
    into the renter's instance log (prod, 2026-11-22). An operator who set
    DOCKER_CONFIG for the service keeps it.
    """
    if os.environ.get("DOCKER_CONFIG", "").strip():
        return
    try:
        os.environ["DOCKER_CONFIG"] = _registry_config_dir()
    except OSError as e:
        log.warning("Could not set DOCKER_CONFIG for the worker: %s", e)


_PULL_FAILURE_REASONS = (
    # (substrings of docker's last output line, what to tell the tenant)
    (
        ("error getting credentials", "credential helper"),
        "this host could not read its own registry credentials; the image itself was not at fault",
    ),
    (
        ("manifest unknown", "not found", "repository does not exist"),
        "the image or tag was not found in the registry",
    ),
    (
        ("unauthorized", "denied", "authentication required", "no basic auth credentials"),
        "the registry refused access; the image is private or does not exist",
    ),
    (("no space left",), "the host is out of disk space"),
    (
        (
            "i/o timeout",
            "connection refused",
            "tls handshake",
            "no such host",
            "timeout exceeded",
            "network is unreachable",
        ),
        "the registry could not be reached from this host",
    ),
    (("toomanyrequests", "rate limit"), "the registry rate-limited this host"),
)


#: Failure codes for the pull failures that are the host's own (its registry
#: credentials, its disk), and for the ones that are the image's. Anything else
#: — a registry that cannot be reached, a rate limit — is left uncoded: those
#: hit every host at once and are not evidence about this one.
_PULL_FAILURE_CODES = (
    (("error getting credentials", "credential helper"), "host_registry_credentials"),
    (("no space left",), "host_disk_full"),
    (("manifest unknown", "not found", "repository does not exist"), "image_not_found"),
    (
        ("unauthorized", "denied", "authentication required", "no basic auth credentials"),
        "image_access_denied",
    ),
)


def _pull_failure_code(last_line: str) -> str | None:
    """The failure code for a pull failure, so the server can tell whose fault it was."""
    lowered = (last_line or "").lower()
    for needles, code in _PULL_FAILURE_CODES:
        if any(n in lowered for n in needles):
            return code
    return None


def _pull_failure_message(exit_code: int, last_line: str) -> str:
    """One line a tenant can act on, without repeating the host's raw docker output."""
    lowered = (last_line or "").lower()
    for needles, reason in _PULL_FAILURE_REASONS:
        if any(n in lowered for n in needles):
            return f"Image pull failed: {reason} (exit {exit_code})"
    return f"Image pull failed (exit {exit_code})"


def _ensure_image(image: str) -> bool:
    try:
        if (
            subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode
            == 0
        ):
            return True
        log.info("Pulling benchmark image %s (first run only)...", image)
        pulled = subprocess.run(
            registry_docker_cmd("pull", image), capture_output=True, text=True, timeout=1800
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        log.warning("Benchmark image %s unavailable: %s", image, e)
        return False
    if pulled.returncode != 0:
        log.warning("Could not pull %s: %s", image, pulled.stderr.strip()[-300:])
    return pulled.returncode == 0


#: Only one thread pulls the benchmark image when every card falls back to it at once.
_bench_image_lock = threading.Lock()


def _bench_pcie_lock_path() -> str | None:
    """The host-wide lock file each card's benchmark holds for its PCIe copies.

    See ``xcelsior_bench.PCIE_LOCK_ENV``. Created here, before any benchmark
    starts, because the benchmark image gets it as a bind mount, and Docker
    makes a directory of a mount source that does not exist yet.
    """
    path = os.path.join(_WORKER_STATE_DIR, "bench-pcie.lock")
    try:
        os.makedirs(_WORKER_STATE_DIR, exist_ok=True)
        with open(path, "a"):
            pass
        return path
    except OSError as exc:
        log.warning("Benchmark PCIe lock unavailable (%s); PCIe copies may overlap", exc)
        return None


#: Where the lock file is mounted inside the benchmark image.
_BENCH_PCIE_LOCK_IN_IMAGE = "/run/xcelsior-bench-pcie.lock"


def _bench_card(gpu_uuid: str | None, pcie_lock: str | None = None) -> tuple[dict | None, str]:
    """One xcelsior-bench process on one card: ``(report, "")`` or ``(None, why it failed)``.

    ``gpu_uuid`` names the card: CUDA is given only that card (in the agent's
    Python through ``CUDA_VISIBLE_DEVICES``; in the benchmark image the card is
    injected by CDI where Docker offers it, else by ``--gpus device=``), and the
    benchmark samples NVML by the same UUID. With None the benchmark runs on
    CUDA's first device, as agents before 2.5.2 did. ``pcie_lock`` is the
    host-wide PCIe lock file, mounted read-only into the image.

    No benchmark starts once the agent is shutting down, and none in the image
    outlives the call: ``--rm`` removes a container only when its ``docker
    run`` client sees it exit, and a client the timeout kills leaves it
    running on the card as this run's own, which gpu_outside_use never counts.
    """
    if _shutdown.is_set():
        return None, "the agent is shutting down"
    source = _bench_source()
    if source is None:
        return None, "the benchmark file is unavailable"
    env = {**os.environ, "XCELSIOR_BENCH_SUSTAINED_SEC": str(BENCH_SUSTAINED_SEC)}
    if gpu_uuid:
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    if pcie_lock:
        env["XCELSIOR_BENCH_PCIE_LOCK"] = pcie_lock
    timeout = BENCH_SUSTAINED_SEC + 300
    data = _run_benchmark([sys.executable, "-c", source], timeout=timeout, env=env)
    if data and data.get("error") == "no_torch":
        with _bench_image_lock:
            have_image = _ensure_image(BENCHMARK_IMAGE)
        if have_image:
            log.info("No PyTorch in the agent's venv; benchmarking in %s", BENCHMARK_IMAGE)
            if gpu_uuid and _cdi_offers_gpus([gpu_uuid]):
                gpus = ["--device", f"nvidia.com/gpu={gpu_uuid}"]
            else:
                gpus = ["--gpus", f"device={gpu_uuid}" if gpu_uuid else "all"]
            card = ["-e", f"CUDA_VISIBLE_DEVICES={gpu_uuid}"] if gpu_uuid else []
            lock = (
                [
                    "-v",
                    f"{pcie_lock}:{_BENCH_PCIE_LOCK_IN_IMAGE}:ro",
                    "-e",
                    f"XCELSIOR_BENCH_PCIE_LOCK={_BENCH_PCIE_LOCK_IN_IMAGE}",
                ]
                if pcie_lock
                else []
            )
            name = f"xcelsior-bench-{uuid.uuid4().hex[:12]}"
            with _running_benchmarks_lock:
                # stop_own_benchmarks sets _shutdown before it takes this lock,
                # so no benchmark starts after it has read the names.
                if _shutdown.is_set():
                    return None, "the agent is shutting down"
                _running_benchmarks.add(name)
            try:
                data = _run_benchmark(
                    [
                        "docker",
                        "run",
                        "--rm",
                        "--name",
                        name,
                        *gpus,
                        "--network",
                        "none",
                        "--label",
                        f"{_BENCH_CONTAINER_LABEL}=true",
                        "--label",
                        f"{_BENCH_RUN_LABEL}={AGENT_RUN_ID}",
                        "-e",
                        f"XCELSIOR_BENCH_SUSTAINED_SEC={BENCH_SUSTAINED_SEC}",
                        *card,
                        *lock,
                        "--entrypoint",
                        "python",
                        BENCHMARK_IMAGE,
                        "-c",
                        source,
                    ],
                    timeout=timeout + 120,
                )
            finally:
                _remove_benchmark_containers([name])
                with _running_benchmarks_lock:
                    _running_benchmarks.discard(name)
    if not data:
        return None, "the benchmark ended without a report"
    if "error" in data:
        return None, str(data.get("reason") or f"the benchmark could not run: {data['error']}")
    return data, ""


def run_compute_benchmark(gpu_uuid: str | None = None):
    """Run xcelsior-bench on one GPU and return the report the server's verification reads.

    Collects matmul TFLOPS (fp16, bf16), device memory bandwidth, allocatable
    VRAM, PCIe both ways, CUDA/driver versions, and a sustained-load phase
    (BENCH_SUSTAINED_SEC) sampling clocks, temperature, power and throttle
    reasons every second. GPU identity and component versions are added by
    `run_verification_cycle`. Returns None when it could not run. See
    :func:`_bench_card` for ``gpu_uuid``.
    """
    global _last_bench_skip
    data, why = _bench_card(gpu_uuid)
    if data is None:
        log.warning("Benchmark skipped: %s", why)
        _last_bench_skip = why or "the benchmark could not run"
        return None
    return _verification_fields(data)


#: Why the last benchmark did not run, for the host panel's line about it.
_last_bench_skip = ""


def bench_each_gpu(
    identities: list[dict] | None,
) -> tuple[list[dict], list[str], list[dict]]:
    """Benchmark every GPU on the host at the same time. Returns ``(benches, waiting, failed)``.

    One benchmark process per card, all started together and each given only
    its own card, so an 8-GPU host takes one card's run (about six minutes)
    rather than eight. Each holds the host-wide PCIe lock for its PCIe copies
    only (see ``xcelsior_bench.PCIE_LOCK_ENV``); everything else overlaps. Each
    card's report records ``concurrent_gpus``, the number of cards under load
    with it, so its throttle and temperature figures read as the whole box
    under full load, which is what a renter of several cards gets.

    A card that shows compute processes outside Xcelsior when the run starts
    is skipped and named in ``waiting``; the others still run. A card whose
    benchmark fails, or that stops in its sustained phase (a GPU lost under
    load, a power supply that cannot feed every card at once), is named in
    ``failed`` with the reason. It is not retried and never re-run on its own:
    that would hide exactly what the run found. ``benches`` is in card order;
    its first entry is the card the verification's flat fields describe.
    Without identities (neither NVML nor nvidia-smi answered) the one run is on
    CUDA's first device, as before, unless the host offers only some of its
    GPUs (XCELSIOR_GPU_UUIDS): then nothing runs, because that device may be
    one the host kept.
    """
    global _last_bench_skip
    # A benchmark an earlier agent run left would load a card while this one
    # measures it.
    remove_orphaned_benchmarks()
    cards = sorted(
        (i for i in identities or [] if isinstance(i, dict)),
        key=lambda i: i["index"] if type(i.get("index")) is int else 1 << 16,
    )
    uuids = [str(i.get("gpu_uuid") or "") for i in cards]
    uuids = [u for u in uuids if u.startswith("GPU-") and gpu_is_offered(u)]
    if not uuids:
        if offered_gpu_uuids() is not None:
            # CUDA's first device may be a GPU the host kept for itself.
            log.warning("Benchmark skipped: the GPUs in XCELSIOR_GPU_UUIDS could not be read")
            _last_bench_skip = "the GPUs this machine offers (XCELSIOR_GPU_UUIDS) could not be read from the driver"
            return [], [], []
        bench = run_compute_benchmark()
        return ([bench] if bench else []), [], []
    try:
        outside = gpu_outside_use()
    except Exception as exc:
        log.warning("GPU process listing failed (%s)", type(exc).__name__)
        outside = None
    waiting = [u for u in uuids if outside and u in outside]
    for gpu_uuid in waiting:
        log.info(
            "Benchmark of %s waits until it is free: %s",
            gpu_uuid,
            describe_outside_use({gpu_uuid: (outside or {})[gpu_uuid]}),
        )
    run_on = [u for u in uuids if u not in waiting]
    if not run_on:
        return [], waiting, []
    lock = _bench_pcie_lock_path() if len(run_on) > 1 else None
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=len(run_on), thread_name_prefix="bench") as pool:
        results = list(pool.map(lambda u: _bench_card(u, lock), run_on))
    benches: list[dict] = []
    failed: list[dict] = []
    for gpu_uuid, (data, why) in zip(run_on, results):
        stopped = (data or {}).get("errors", {}).get("sustained") if data else None
        if data is None or stopped:
            reason = why or f"the sustained phase stopped: {stopped}"
            log.warning(
                "Benchmark of %s failed with %d cards loaded: %s", gpu_uuid, len(run_on), reason
            )
            failed.append({"gpu_uuid": gpu_uuid, "reason": reason[:300]})
            continue
        # The card it was given, when its report could not read the UUID itself.
        if not str(data.get("gpu_uuid") or "").startswith("GPU-"):
            data["gpu_uuid"] = gpu_uuid
        data["concurrent_gpus"] = len(run_on)
        benches.append(_verification_fields(data))
    return benches, waiting, failed


#: Trademark marks in a CPU's model string, dropped so it reads as sold.
_CPU_MARKS = re.compile(r"\((?:R|TM|tm)\)")


def parse_cpuinfo(text: str) -> dict:
    """The CPU model and physical core count in ``/proc/cpuinfo``; None where it does not say.

    Cores are distinct ``(physical id, core id)`` pairs, so a two-socket
    machine counts both sockets and hyper-threads count once.
    """
    model: str | None = None
    physical = ""
    cores: set[tuple[str, str]] = set()
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if not sep:
            continue
        key, value = key.strip().lower(), value.strip()
        if key == "processor":
            physical = ""
        elif key == "model name" and model is None and value:
            model = " ".join(_CPU_MARKS.sub("", value).split()) or None
        elif key == "physical id":
            physical = value
        elif key == "core id":
            cores.add((physical, value))
    return {"cpu_model": model, "cpu_cores": len(cores) or None}


def parse_meminfo_gb(text: str) -> float | None:
    """``MemTotal`` from ``/proc/meminfo`` in GiB, one decimal; None when it is not there."""
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "MemTotal:" and parts[1].isdigit():
            if parts[2].lower() == "kb":
                return round(int(parts[1]) / 1024**2, 1)
    return None


def _disk_usage_gb(path: str) -> dict | None:
    try:
        usage = shutil.disk_usage(path)
    except OSError:
        return None
    return {
        "path": path,
        "total_gb": round(usage.total / 1024**3, 1),
        "free_gb": round(usage.free / 1024**3, 1),
    }


def collect_system_specs() -> dict:
    """The machine the GPUs are in, read on this host, for the verification report.

    CPU model and physical cores from ``/proc/cpuinfo``, logical CPUs from
    ``os.cpu_count``, total memory from ``/proc/meminfo``, and the size and free
    space of the filesystem Docker keeps images on (``docker info``
    DockerRootDir, else ``/``). Anything the host does not say is None, never a
    guess.
    """

    def read(path: str) -> str:
        try:
            return Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    root = str(_docker_storage_info().get("root") or "")
    if not root or not os.path.isdir(root):
        root = "/"
    disk = _disk_usage_gb(root)
    if disk is None and root != "/":
        disk = _disk_usage_gb("/")
    return {
        **parse_cpuinfo(read("/proc/cpuinfo")),
        "cpu_threads": os.cpu_count() or None,
        "ram_gb": parse_meminfo_gb(read("/proc/meminfo")),
        "disk": disk,
    }


#: The download test's endpoint gives each host four pulls a minute, and one
#: measurement takes all four. A second measurement sooner than this after the
#: first (the network re-test, an owner's "test again") was refused, read
#: 0 Mbps, and failed a machine whose connection was fine.
_NETWORK_PULL_SPACING_SEC = 62.0
_last_network_pull_at = 0.0


def _network_error_word(exc: BaseException) -> str:
    """Why the download test got no reading, in one word the server and the panel know."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 429:
        return "rate_limited"
    if status in (401, 403):
        return "refused"
    if isinstance(status, int):
        return f"http_{status}"
    if "timeout" in type(exc).__name__.lower():
        return "timeout"
    if isinstance(exc, ValueError):
        return "incomplete"
    return "unreachable"


def run_network_benchmark(scheduler_url: str | None = None):
    """Benchmark network quality to the scheduler (throughput, jitter, loss).

    Returns dict with throughput_mbps, jitter_ms, packet_loss_pct, and, when a
    part got no reading, why: ``ping_error`` (``missing``: no ping command;
    ``timeout``; ``no_reply``: nothing came back; ``failed``) and
    ``throughput_error`` (:func:`_network_error_word`). A missing reading still
    reads as a failed one (100% loss, 0 Mbps); the reason lets the panel say
    what to fix instead of blaming the connection.
    """
    global _last_network_pull_at
    target = scheduler_url or SCHEDULER_URL
    if not target:
        return {}

    from urllib.parse import urlparse

    parsed = urlparse(target)
    host = parsed.hostname or "127.0.0.1"

    # Missing ICMP evidence must not report a perfect connection. Figures are
    # numbers; ``ping_error`` / ``throughput_error`` are words.
    report: dict[str, float | str] = {
        "packet_loss_pct": 100.0,
        "jitter_ms": 0.0,
        "throughput_mbps": 0.0,
    }

    # ── Latency + Jitter + Loss via ping ──
    try:
        r = subprocess.run(
            ["ping", "-c", "20", "-i", "0.2", "-W", "2", host],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r.returncode != 0:
            # 1: no reply at all; 2 and above: ping itself failed (a name
            # that does not resolve, no permission to send ICMP).
            report["ping_error"] = "no_reply" if r.returncode == 1 else "failed"
        if r.returncode == 0:
            # Parse packet loss
            loss_match = re.search(r"(\d+(?:\.\d+)?)% packet loss", r.stdout)
            if loss_match:
                report["packet_loss_pct"] = float(loss_match.group(1))

            # Parse rtt min/avg/max/mdev
            rtt_match = re.search(
                r"rtt min/avg/max/mdev = ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+)",
                r.stdout,
            )
            if rtt_match:
                report["latency_min_ms"] = float(rtt_match.group(1))
                report["latency_avg_ms"] = float(rtt_match.group(2))
                report["latency_max_ms"] = float(rtt_match.group(3))
                report["jitter_ms"] = float(rtt_match.group(4))  # mdev ≈ jitter
    except FileNotFoundError:
        report["ping_error"] = "missing"
    except subprocess.TimeoutExpired:
        report["ping_error"] = "timeout"

    # Use the same fixed, incompressible payload as provider onboarding.
    # /metrics is too small to measure throughput, and an HTTP error page
    # must never count as a successful measurement. Use the worker surface
    # so per-host credentials remain valid after fleet-token retirement.
    #
    # Four parallel pulls (the endpoint allows four per minute per host), timed
    # from each response's first byte. Two sequential single-stream pulls timed
    # from the request mostly measured TLS setup and TCP slow start: on a 110 ms
    # link a host with 115 Mbps of real bandwidth read as 35 Mbps.
    try:
        from concurrent.futures import ThreadPoolExecutor
        from urllib.parse import quote

        url = f"{target.rstrip('/')}/agent/network-download/{quote(str(HOST_ID), safe='')}"
        headers = {**_api_headers(), "Accept-Encoding": "identity"}

        def _pull():
            resp = _api_request("get", url, timeout=30, headers=headers, stream=True)
            resp.raise_for_status()
            first_byte = None
            size = 0
            for chunk in resp.iter_content(chunk_size=256 * 1024):
                if first_byte is None:
                    first_byte = time.perf_counter()
                size += len(chunk)
            finished = time.perf_counter()
            if first_byte is None or size != 8 * 1024 * 1024:
                raise ValueError("Incomplete network diagnostic payload")
            return first_byte, finished, size

        wait = _NETWORK_PULL_SPACING_SEC - (time.monotonic() - _last_network_pull_at)
        if _last_network_pull_at and wait > 0:
            log.info("Waiting %.0f s so the download test is not refused (four a minute)", wait)
            if _shutdown.wait(wait):
                return report
        _last_network_pull_at = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as pool:
            pulls = list(pool.map(lambda _: _pull(), range(4)))
        total_time = max(p[1] for p in pulls) - min(p[0] for p in pulls)
        if total_time > 0:
            total_bytes = sum(p[2] for p in pulls)
            report["throughput_mbps"] = round(total_bytes * 8 / total_time / 1_000_000, 2)
    except Exception as e:
        report["throughput_error"] = _network_error_word(e)
        log.warning("Download test got no reading (%s): %s", report["throughput_error"], e)

    return report


# ── Tailscale / Headscale Integration ────────────────────────────────


def _tailscale_cmd(*args):
    cmd = ["tailscale"]
    if TAILSCALE_SOCKET:
        cmd.append(f"--socket={TAILSCALE_SOCKET}")
    cmd.extend(args)
    return cmd


def setup_tailscale():
    """Join the Tailscale/Headscale mesh network if configured."""
    if not TAILSCALE_ENABLED:
        return False

    try:
        # Check if already running
        r = subprocess.run(
            _tailscale_cmd("status", "--json"),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0:
            status = json.loads(r.stdout)
            if status.get("BackendState") == "Running":
                log.info(
                    "Headscale mesh already connected (IP: %s)",
                    status.get("TailscaleIPs", ["?"])[0],
                )
                return True

        # Bring up tailscale
        up_cmd = _tailscale_cmd("up", "--hostname", HOST_ID or "xcelsior-worker")
        if TAILSCALE_AUTHKEY:
            up_cmd.extend(["--authkey", TAILSCALE_AUTHKEY])
        if HEADSCALE_URL:
            up_cmd.extend(["--login-server", HEADSCALE_URL])

        r = subprocess.run(up_cmd, capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            log.info("Headscale mesh connected successfully")
            return True
        else:
            log.warning("Headscale mesh up failed: %s", r.stderr.strip())
            return False

    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        log.warning("Headscale mesh setup failed: %s", e)
        return False


# ── Scheduler Communication (Pull-Based) ────────────────────────────


def _oauth_client_credentials_enabled():
    """Return True when the worker is configured for OAuth client_credentials."""
    return bool(OAUTH_CLIENT_ID and OAUTH_CLIENT_SECRET)


def _clear_oauth_access_token_cache():
    """Reset the cached OAuth access token."""
    global _oauth_access_token, _oauth_access_token_expires_at
    with _oauth_lock:
        _oauth_access_token = ""
        _oauth_access_token_expires_at = 0.0


def _oauth_token_endpoint():
    """Resolve the OAuth token endpoint for client_credentials exchange."""
    if OAUTH_TOKEN_URL.strip():
        return OAUTH_TOKEN_URL.strip()
    return _api_url("/oauth/token")


def _oauth_access_token_is_fresh(now=None):
    """Return True when the cached OAuth access token is still usable."""
    now = time.time() if now is None else now
    refresh_skew = max(5, OAUTH_TOKEN_REFRESH_SKEW_SEC)
    return bool(_oauth_access_token) and (_oauth_access_token_expires_at - now) > refresh_skew


def _request_oauth_access_token():
    """Exchange OAuth client credentials for a short-lived bearer token."""
    data = {
        "grant_type": "client_credentials",
        "client_id": OAUTH_CLIENT_ID,
        "client_secret": OAUTH_CLIENT_SECRET,
    }
    if OAUTH_SCOPE:
        data["scope"] = OAUTH_SCOPE

    resp = _api_request(
        "post",
        _oauth_token_endpoint(),
        data=data,
        timeout=OAUTH_TOKEN_TIMEOUT_SEC,
    )
    resp.raise_for_status()
    payload = resp.json()
    access_token = str(payload.get("access_token", "")).strip()
    token_type = str(payload.get("token_type", "Bearer")).strip().lower()
    try:
        expires_in = int(payload.get("expires_in", 0) or 0)
    except (TypeError, ValueError):
        expires_in = 0
    if token_type != "bearer":
        raise RuntimeError("OAuth token endpoint returned a non-bearer token")
    if not access_token or expires_in <= 0:
        raise RuntimeError("OAuth token response missing access_token or expires_in")
    return access_token, time.time() + expires_in


def _get_oauth_access_token(force_refresh=False):
    """Fetch and cache an OAuth access token for worker API calls."""
    global _oauth_access_token, _oauth_access_token_expires_at
    if not _oauth_client_credentials_enabled():
        return ""

    now = time.time()
    if not force_refresh and _oauth_access_token_is_fresh(now):
        return _oauth_access_token

    with _oauth_lock:
        now = time.time()
        if not force_refresh and _oauth_access_token_is_fresh(now):
            return _oauth_access_token
        try:
            access_token, expires_at = _request_oauth_access_token()
        except Exception as exc:
            _oauth_access_token = ""
            _oauth_access_token_expires_at = 0.0
            log.warning("OAuth client_credentials token request failed: %s", exc)
            return ""
        _oauth_access_token = access_token
        _oauth_access_token_expires_at = expires_at
        return access_token


# ── Per-host agent token (blueprint §19.2 — field-wide bearer rotation) ──
#
# The shared platform token authenticates the whole fleet: lifting it off
# one GPU host yields authority over every host. A per-host token is
# scoped to this host_id and rotated on a schedule. The credential lives
# in one 0600 file that is written atomically, so a crash mid-rotation
# leaves either the old token or the new one — never a truncated file.

AGENT_TOKEN_FILE = os.environ.get(
    "XCELSIOR_AGENT_TOKEN_FILE",
    os.path.join(os.path.expanduser("~"), ".xcelsior", "agent-token.json"),
)

#: Rotate once this fraction of the token's lifetime remains. A wide
#: margin matters: a host that is offline for a few days must still come
#: back with a usable credential.
_TOKEN_ROTATE_AT_REMAINING = 0.25
_TOKEN_ROTATE_MIN_INTERVAL_SEC = 3600.0

_host_token_lock = threading.Lock()
# Re-read the credential file only when its mtime changes; rotation
# rewrites it in place and the poll loop reads it on every request.
_host_token_mtime: float | None = None
_host_token_data: dict = {}
_last_token_rotation_attempt = 0.0


def _clear_host_token_cache() -> None:
    global _host_token_mtime, _host_token_data
    _host_token_mtime = None
    _host_token_data = {}


def _read_host_token() -> dict:
    """Load the persisted per-host credential (``{}`` when absent)."""
    global _host_token_mtime, _host_token_data
    with _host_token_lock:
        try:
            mtime = os.path.getmtime(AGENT_TOKEN_FILE)
        except OSError:
            _clear_host_token_cache()
            return {}
        if _host_token_mtime == mtime:
            return dict(_host_token_data)
        try:
            with open(AGENT_TOKEN_FILE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as exc:
            log.warning("agent token file unreadable (%s): %s", AGENT_TOKEN_FILE, exc)
            return {}
        if not isinstance(data, dict) or not data.get("token"):
            return {}
        _host_token_mtime = mtime
        _host_token_data = data
        return dict(data)


def _write_host_token(data: dict) -> bool:
    """Persist the credential atomically with 0600 permissions."""
    directory = os.path.dirname(AGENT_TOKEN_FILE) or "."
    tmp_path = f"{AGENT_TOKEN_FILE}.tmp"
    try:
        os.makedirs(directory, exist_ok=True)
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            pass
        os.replace(tmp_path, AGENT_TOKEN_FILE)
        os.chmod(AGENT_TOKEN_FILE, 0o600)
    except Exception as exc:
        log.error("failed to persist agent token: %s", exc)
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        return False
    with _host_token_lock:
        _clear_host_token_cache()
    return True


def _host_token_value() -> str:
    """This host's agent token, or '' when none has been issued."""
    data = _read_host_token()
    token = str(data.get("token") or "")
    # A credential issued for a different host must never be presented —
    # it would be rejected server-side anyway, but presenting it would
    # also suppress the shared-bearer fallback and strand this host.
    if token and data.get("host_id") and str(data["host_id"]) != HOST_ID:
        log.warning(
            "agent token file belongs to host %s, not %s — ignoring",
            data.get("host_id"),
            HOST_ID,
        )
        return ""
    return token


def _host_token_expiry() -> float:
    data = _read_host_token()
    try:
        return float(data.get("expires_at_epoch") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def maybe_rotate_host_token() -> bool:
    """Rotate the per-host credential when it is nearing expiry.

    Authenticated by the token being replaced, so no operator step is
    needed. The server keeps the old token valid through a grace window,
    which is what makes this safe to run unattended on every host.
    """
    global _last_token_rotation_attempt

    token = _host_token_value()
    if not token:
        return False
    now = time.time()
    if now - _last_token_rotation_attempt < _TOKEN_ROTATE_MIN_INTERVAL_SEC:
        return False

    data = _read_host_token()
    expires_at = _host_token_expiry()
    issued_at = float(data.get("issued_at_epoch") or 0.0)
    if expires_at <= 0:
        return False
    lifetime = max(expires_at - issued_at, 1.0) if issued_at else (expires_at - now)
    remaining = expires_at - now
    if remaining > lifetime * _TOKEN_ROTATE_AT_REMAINING:
        return False

    _last_token_rotation_attempt = now
    try:
        resp = _api_request(
            "post",
            _api_url("/agent/v2/tokens/rotate"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            timeout=15,
        )
    except Exception as exc:
        log.warning("agent token rotation request failed: %s", exc)
        return False
    if resp.status_code != 200:
        log.warning("agent token rotation rejected (%s): %s", resp.status_code, resp.text[:200])
        return False
    try:
        body = resp.json()
        new_token = str(body["token"])
        expires_iso = str(body.get("expires_at") or "")
    except Exception as exc:
        log.warning("agent token rotation response unusable: %s", exc)
        return False

    expires_epoch = 0.0
    if expires_iso:
        try:
            from datetime import datetime as _dt

            expires_epoch = _dt.fromisoformat(expires_iso).timestamp()
        except Exception:
            expires_epoch = 0.0

    ok = _write_host_token(
        {
            "token": new_token,
            "host_id": HOST_ID,
            "token_id": body.get("token_id"),
            "expires_at": expires_iso,
            "expires_at_epoch": expires_epoch,
            "issued_at_epoch": now,
        }
    )
    if ok:
        log.info("rotated per-host agent token (expires %s)", expires_iso or "unknown")
    return ok


def _api_headers():
    """Build standard API headers.

    Credential precedence is strongest-first: a per-host agent token
    (§19.2) beats an OAuth access token, which beats the shared fleet
    bearer that rotation is retiring.
    """
    headers = {"Content-Type": "application/json"}
    # Private-gateway shared secret, when this host has been given one.
    #
    # `AgentIngressMiddleware` refuses every worker path with 410 when
    # `XCELSIOR_AGENT_PUBLIC_INGRESS=deny`, *unless* the request proves it came
    # through the private gateway — `gateway_headers_authenticated` compares
    # this header against `XCELSIOR_AGENT_GATEWAY_SECRET` with
    # `hmac.compare_digest`. A bare `X-Xcelsior-Agent-Gateway: 1` is forgeable
    # on public ingress; the secret is the proof.
    #
    # The check is hostname-independent, so a worker carrying this keeps using
    # the existing origin — real certificate, working DNS, no nginx change and
    # no client CA. That is what makes it usable before the mTLS cutover exists
    # rather than after it.
    #
    # **Same variable name the server reads.** A translation layer here would be
    # one more place for the two to disagree silently.
    #
    # Env only: never a literal, never a default, never logged. Absent means the
    # header is simply not sent, which is the correct behaviour for a host that
    # has not been enrolled — it then fails the same way it does today.
    gateway_secret = (os.environ.get("XCELSIOR_AGENT_GATEWAY_SECRET") or "").strip()
    if gateway_secret:
        headers["X-Xcelsior-Gateway-Auth"] = gateway_secret
    host_token = _host_token_value()
    if host_token:
        headers["Authorization"] = f"Bearer {host_token}"
        return headers
    access_token = _get_oauth_access_token() if _oauth_client_credentials_enabled() else ""
    if access_token:
        headers["Authorization"] = f"Bearer {access_token}"
    elif API_TOKEN:
        headers["Authorization"] = f"Bearer {API_TOKEN}"
    return headers


#: Client certificate for the private agent gateway (mTLS).
#:
#: `agent.xcelsior.ca` verifies a client certificate and derives this worker's
#: `host_id` from its CN — see `nginx/agent-xcelsior.conf`. Without one the
#: gateway answers 400 before the request reaches the API at all, which reads
#: as a network fault rather than a missing credential.
#:
#: Both halves are required together. One alone is a misconfiguration, not a
#: partial credential, and quietly sending none would produce exactly that
#: unexplained 400.
_AGENT_CLIENT_CERT = os.environ.get("XCELSIOR_AGENT_CLIENT_CERT", "").strip()
_AGENT_CLIENT_KEY = os.environ.get("XCELSIOR_AGENT_CLIENT_KEY", "").strip()


def _api_client_cert():
    """`(cert, key)` for mTLS, or `None` when this host has no certificate."""
    if _AGENT_CLIENT_CERT and _AGENT_CLIENT_KEY:
        return (_AGENT_CLIENT_CERT, _AGENT_CLIENT_KEY)
    return None


def _api_request(method, url, **kwargs):
    """The single seam every worker→API call goes through.

    Transport concerns belong in one place. Adding `cert=` to each call site
    instead was the first attempt: 31 edits, nothing to stop the 32nd forgetting
    it, and it broke 52 tests at once because their fakes are declared
    `(url, json=None, headers=None, timeout=None)` — an unexpected keyword
    raises `TypeError`, which the worker's `except` swallows into a silent
    no-op. A credential that fails by doing nothing is the worst shape available.

    **`cert` is passed only when one is configured**, so a worker still on the
    public ingress calls `requests` with exactly the arguments it always did.
    `getattr(requests, method)` rather than a `Session` keeps
    `mock.patch.object(worker_agent.requests, "post", ...)` working — a session
    hides the call from anything patching `requests`, which is how the second
    attempt broke the same tests a different way.
    """
    cert = _api_client_cert()
    if cert is not None:
        kwargs["cert"] = cert
    return getattr(requests, method)(url, **kwargs)


#: v1 path -> `/agent/v2` path, for every call this worker makes.
#:
#: Blueprint §22.3 requires the agent gateway to serve `/agent/v2/*` and nothing
#: else, and `infra/envoy/agent-gateway.yaml` answers 404 to the rest. So after
#: the Envoy cutover a worker still calling `/host` has no heartbeat and the
#: fleet goes dark.
#:
#: The server mounts these as **aliases onto the same handler**
#: (`routes/agent_v2_aliases.ALIASES`), so a v2 path is not a different
#: endpoint — it is the same one, reachable through the private gateway.
#:
#: This table is a second copy of that mapping, and it exists only because the
#: worker ships as a single file to GPU hosts and cannot import the server's.
#: `tests/test_worker_v2_paths_match_the_server.py` pins the two together; a
#: copy without that guard is how the two come to disagree in the direction of
#: the worker silently calling something that no longer exists.
#:
#: Ordered as `ALIASES` is. Keys are the literal prefixes `_api_url` receives —
#: matched longest-first so `/host/{id}` cannot be shadowed by `/host`.
_AGENT_V2_PATH_MAP: dict[str, str] = {
    "/host": "/agent/v2/hosts/heartbeat",
    "/agent/work/": "/agent/v2/work/",
    "/agent/telemetry": "/agent/v2/telemetry",
    "/agent/logs/": "/agent/v2/logs/",
    "/agent/benchmark": "/agent/v2/benchmark",
    "/agent/degraded": "/agent/v2/degraded",
    "/agent/mining-alert": "/agent/v2/mining-alert",
    "/agent/ssh-keys/": "/agent/v2/ssh-keys/",
    "/agent/ssh-status/": "/agent/v2/ssh-status/",
    "/agent/verify": "/agent/v2/verify",
    "/agent/events": "/agent/v2/events",
    "/agent/versions": "/agent/v2/versions",
    "/host/": "/agent/v2/hosts/",
    "/instance/": "/agent/v2/instances/",
    "/instances/": "/agent/v2/instances/",
    "/user-images/": "/agent/v2/user-images/",
    "/api/v1/promotions/": "/agent/v2/promotions/",
    "/api/v1/image-sweeps/": "/agent/v2/image-sweeps/",
    "/api/v2/serverless/workers/": "/agent/v2/serverless/workers/",
}

#: Longest prefix first: `/host/` must win over `/host`, and `/instances/` over
#: `/instance/`. Sorting once here keeps the lookup honest without the caller
#: having to know the ordering matters.
_AGENT_V2_PREFIXES: tuple[tuple[str, str], ...] = tuple(
    sorted(_AGENT_V2_PATH_MAP.items(), key=lambda kv: -len(kv[0]))
)

#: Off by default. The v2 aliases must be live on the API before a worker may
#: rely on them, and a worker that switches early loses its heartbeat with no
#: way back other than an operator editing this host. `1` opts in; the interim
#: Nginx gateway proxies both spellings, so this can be verified against the
#: running fleet *before* Envoy makes v2 the only option.
_AGENT_V2_PATHS = (os.environ.get("XCELSIOR_AGENT_V2_PATHS", "") or "").strip() in (
    "1",
    "true",
    "yes",
    "on",
)

#: Opt-in decommission. Default OFF — see the shutdown path for why: this used
#: to fire on every restart and cascade-deleted the host's admission decision
#: and evidence. Set it only when the host is genuinely being retired.
_DEREGISTER_ON_EXIT = (
    os.environ.get("XCELSIOR_WORKER_DEREGISTER_ON_EXIT", "") or ""
).strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)


def _to_agent_v2_path(path):
    """Translate one v1 path to its `/agent/v2` equivalent.

    Returns `path` unchanged when nothing matches. That is deliberate: an
    unmapped path is a call this migration has not covered, and rewriting it by
    guesswork would produce a 404 that looks like a server fault. It keeps
    working on v1, and `tests/test_worker_surface_is_reachable_under_agent_v2.py`
    is what makes the omission visible.
    """
    for v1, v2 in _AGENT_V2_PREFIXES:
        if path == v1:
            return v2
        if v1.endswith("/") and path.startswith(v1):
            return v2 + path[len(v1) :]
    return path


def _api_url(path):
    """Build absolute API URL, in the spelling this deployment speaks."""
    if not SCHEDULER_URL:
        raise RuntimeError("XCELSIOR_SCHEDULER_URL is not set")
    if _AGENT_V2_PATHS:
        path = _to_agent_v2_path(path)
    return f"{SCHEDULER_URL.rstrip('/')}{path}"


#: Why the last heartbeat failed: "refused" when the API answered with a 4xx,
#: "unanswered" for no answer or a 5xx, "" after a success. The post-upgrade
#: watchdog rolls back only on "refused" (see _maybe_rollback_after_upgrade).
_last_heartbeat_failure = ""


def heartbeat(gpu_info, host_ip, compute_score=None):
    """Send heartbeat / register with scheduler.

    PUT /host — same as v1 but with optional compute_score.
    Returns True on success.
    """
    global _last_heartbeat_failure
    cpu_count = os.cpu_count() or 0
    data = {
        "host_id": HOST_ID,
        "ip": host_ip,
        "gpu_model": gpu_info["gpu_model"],
        "total_vram_gb": gpu_info["total_vram_gb"],
        "free_vram_gb": gpu_info["free_vram_gb"],
        "cpu_count": cpu_count,
        # P1.2: report our own version + sha so the control plane knows
        # which bytes are running and can schedule rolling self-updates.
        "agent_version": VERSION,
        "agent_sha256": _self_sha256(),
    }
    if HOST_COUNTRY:
        data["country"] = HOST_COUNTRY
    if HOST_REGION:
        data["region"] = HOST_REGION
    host_ssh_user = _reported_host_ssh_user()
    if host_ssh_user:
        data["ssh_user"] = host_ssh_user

    try:
        from criu_hosts import merge_checkpoint_capabilities, probe_checkpoint_stack

        probe = probe_checkpoint_stack()
        merge_checkpoint_capabilities(data, probe)
    except Exception as exc:
        log.debug("checkpoint probe skipped on heartbeat: %s", exc)

    # The scheduler sends restricted-egress work only to hosts reporting this.
    caps = dict(data.get("capabilities") or {})
    try:
        from egress_isolation import isolation_ready

        caps["egress_isolation"] = isolation_ready()
    except ImportError:
        caps["egress_isolation"] = False
    # 2.6.3: starts a run from the disk a stopped run stored (restore_disk).
    caps["disk_restore"] = True
    data["capabilities"] = caps

    try:
        sent_at = time.time()
        resp = _api_request(
            "put",
            _api_url("/host"),
            json=data,
            headers=_api_headers(),
            timeout=10,
        )
        resp.raise_for_status()
        _last_heartbeat_failure = ""
        note_clock(sent_at, time.time(), resp)
        return True
    except requests.RequestException as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        refused = isinstance(status, int) and 400 <= status < 500
        _last_heartbeat_failure = "refused" if refused else "unanswered"
        log.error("Heartbeat failed: %s", e)
        return False


def report_versions(versions):
    """Report node component versions for admission control.

    POST /agent/versions
    """
    data = {"host_id": HOST_ID, "versions": versions}
    try:
        resp = _api_request(
            "post",
            _api_url("/agent/versions"),
            json=data,
            headers=_api_headers(),
            timeout=10,
        )
        if resp.status_code == 200:
            result = resp.json()
            return result.get("admitted", False), result.get("details", {})
        return False, {"error": f"HTTP {resp.status_code}"}
    except requests.RequestException as e:
        log.warning("Version report failed: %s", e)
        return False, {"error": str(e)}


def _report_agent_degraded(reason: str, *, context: str = "", level: str = "warning") -> None:
    """Surface hot-loop failures to logs + control plane (B11)."""
    msg = f"agent_degraded reason={reason}"
    if context:
        msg = f"{msg} context={context}"
    if level == "error":
        log.error(msg)
    else:
        log.warning(msg)
    try:
        _api_request(
            "post",
            _api_url("/agent/degraded"),
            json={"host_id": HOST_ID, "reason": reason, "context": context},
            headers=_api_headers(),
            timeout=5,
        )
    except requests.RequestException:
        pass  # best-effort — heartbeat will also reflect degraded state


#: The signed files a host runs besides worker_agent.py. An upgrade installs
#: every file the signed release manifest names; this list says which package
#: each lives in on a host and is what an agent older than 2.6.0 would fetch.
#: Must stay in sync with scripts/sign-static-agent.py::SIGNABLE and
#: routes/static.py::_SIGNABLE.
_SIBLING_MODULES = (
    # Same names as sign-static-agent.py SIGNABLE, except worker_agent.py,
    # which is the upgrade itself. A test fails when the lists diverge.
    "security.py",
    "nvml_telemetry.py",
    "worker_image_cache.py",
    "worker_nfs.py",
    "worker_nvme_cache.py",
    "worker_luks_volumes.py",
    "env_config.py",
    "criu_hosts.py",
    "egress_isolation.py",
    "worker_privileged.py",
    "hardware_isolation.py",
    "mining_response.py",
    # Not imported: the benchmark runs its source (run_compute_benchmark).
    "xcelsior_bench.py",
    # The shared-GPU scheduler (XCELSIOR_GPU_SHARING), from 2.4.7.
    "gpu_broker.py",
    # Not imported by the agent. A host's own services vendor this copy.
    "gpu_lease_client.py",
    # The agent venv is built from this file. It is not a Python module.
    "worker-requirements.txt",
)


def _sibling_module_dir(name: str) -> Path:
    """Directory a sibling module should be (re)written to.

    Uses the module's own ``__file__`` if it's already importable (i.e. this
    is where it was actually loaded from — repo root in dev, ``lib/`` under
    ``PYTHONPATH`` in prod installs). Falls back to the directory containing
    this agent file for hosts that don't have the module yet.
    """
    mod_name = name[: -len(".py")] if name.endswith(".py") else name
    try:
        import importlib

        mod = importlib.import_module(mod_name)
        mod_file = getattr(mod, "__file__", None)
        if mod_file:
            return Path(mod_file).resolve().parent
        return Path(__file__).resolve().parent
    except Exception:
        return Path(__file__).resolve().parent


def _download_and_verify(
    url: str, expected_sha: str, max_bytes: int = 10 * 1024 * 1024
) -> bytes | None:
    """Download ``url``, verify its sha256, and return the bytes (or None on failure)."""
    import hashlib

    try:
        resp = requests.get(url, timeout=30, stream=True)
    except requests.RequestException as e:
        log.warning("upgrade_agent download error for %s: %s", url, e)
        return None
    if resp.status_code != 200:
        log.warning("upgrade_agent download failed for %s: status=%s", url, resp.status_code)
        return None
    hasher = hashlib.sha256()
    buf = bytearray()
    for chunk in resp.iter_content(chunk_size=64 * 1024):
        if not chunk:
            continue
        buf.extend(chunk)
        hasher.update(chunk)
        if len(buf) > max_bytes:
            log.error("upgrade_agent refusing oversized body for %s (> %d bytes)", url, max_bytes)
            return None
    data = bytes(buf)
    actual_sha = hasher.hexdigest()
    if actual_sha != expected_sha:
        log.error(
            "upgrade_agent sha mismatch for %s: expected=%s got=%s — aborting",
            url,
            expected_sha,
            actual_sha,
        )
        return None
    return data


# ── Signed releases ───────────────────────────────────────────────────
#
# A host replaces its own code only from a release it can verify itself. The
# control plane can say "upgrade"; it cannot say what to install. The release
# manifest (``agent-release.json``: the version and the sha256 of every signed
# file) is signed with the release key, whose private half never leaves the
# signing machine, and this agent carries the public half. So someone who can
# enqueue a command, or who controls the server the files come from, still
# cannot make a host run code that was not released.

#: The release key: base64 of the raw Ed25519 public key. The installer embeds
#: the same key, and api/scripts/agent-signing.pub is its PEM form;
#: tests/test_agent_upgrade.py keeps the three equal.
RELEASE_PUBLIC_KEY_B64 = "a8ybnMNSvU/2/QRbDJ5Y1F6LzusKKu1ACYMeMhyyRXs="
RELEASE_MANIFEST = "agent-release.json"
_RELEASE_SCHEMA = 1
_RELEASE_VERSION = re.compile(r"^\d+(\.\d+){1,3}$")
_RELEASE_FILE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}\.(py|txt)$")
_RELEASE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RELEASE_MAX_MANIFEST_BYTES = 64 * 1024
_RELEASE_MAX_FILE_BYTES = 10 * 1024 * 1024
_RELEASE_MAX_FILES = 128


def _version_tuple(value) -> tuple[int, ...] | None:
    """``"2.6.0"`` as ``(2, 6, 0, 0)``; None for anything that is not a version."""
    text = str(value or "").strip()
    if not _RELEASE_VERSION.match(text):
        return None
    parts = [int(part) for part in text.split(".")]
    return tuple(parts + [0] * (4 - len(parts)))


def _release_bases() -> list[str]:
    """Where this host fetches a release from: its own configuration only.

    ``XCELSIOR_RELEASE_URL`` when the installer recorded one; otherwise the
    scheduler URL, then ``XCELSIOR_API_URL`` (the private agent gateway serves
    the worker protocol and nothing else). A command never names the place.
    """
    explicit = (os.environ.get("XCELSIOR_RELEASE_URL") or "").strip().rstrip("/")
    if explicit:
        return [explicit]
    bases: list[str] = []
    for value in (SCHEDULER_URL, os.environ.get("XCELSIOR_API_URL")):
        base = (value or "").strip().rstrip("/")
        if base and base not in bases:
            bases.append(base)
    return bases


def _release_get(url: str, max_bytes: int) -> tuple[bytes, dict] | None:
    """One bounded GET that follows no redirect. ``(body, headers)`` or None."""
    try:
        resp = requests.get(url, timeout=30, stream=True, allow_redirects=False)
    except requests.RequestException as e:
        log.warning("release download error for %s: %s", url, e)
        return None
    if resp.status_code != 200:
        log.warning("release download failed for %s: status=%s", url, resp.status_code)
        return None
    buf = bytearray()
    for chunk in resp.iter_content(chunk_size=64 * 1024):
        if not chunk:
            continue
        buf.extend(chunk)
        if len(buf) > max_bytes:
            log.error("release download refused for %s: larger than %d bytes", url, max_bytes)
            return None
    return bytes(buf), dict(getattr(resp, "headers", None) or {})


def _verify_release_signature(data: bytes, signature_b64: str) -> bool:
    """True only when ``signature_b64`` is the release key's signature of ``data``."""
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError as e:
        log.error("release signature cannot be checked (cryptography is missing): %s", e)
        return False
    try:
        key = Ed25519PublicKey.from_public_bytes(base64.b64decode(RELEASE_PUBLIC_KEY_B64))
        signature = base64.b64decode("".join(str(signature_b64 or "").split()), validate=True)
        key.verify(signature, data)
    except Exception:
        return False
    return True


def _parse_release_manifest(data: bytes) -> dict | None:
    """The manifest as ``{"version": str, "files": {name: sha256}}``, or None."""
    try:
        document = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(document, dict) or document.get("schema") != _RELEASE_SCHEMA:
        return None
    version = document.get("version")
    files = document.get("files")
    if _version_tuple(version) is None or not isinstance(files, dict):
        return None
    if not files or len(files) > _RELEASE_MAX_FILES or "worker_agent.py" not in files:
        return None
    for name, sha in files.items():
        if not isinstance(name, str) or not _RELEASE_FILE_NAME.match(name):
            return None
        if not isinstance(sha, str) or not _RELEASE_SHA256.match(sha):
            return None
    return {"version": str(version), "files": dict(files)}


def _signature_header(headers: dict) -> str:
    for key, value in headers.items():
        if str(key).lower() == "x-xcelsior-agent-signature":
            return str(value)
    return ""


def _fetch_release_manifest() -> tuple[dict, str] | None:
    """The signed manifest and the base URL it came from, or None.

    The first configured place that serves a manifest carrying a valid
    signature wins. A manifest that does not verify is never parsed.
    """
    insecure_ok = os.environ.get("XCELSIOR_ALLOW_INSECURE_UPGRADE") == "1"
    for base in _release_bases():
        if not base.startswith("https://") and not insecure_ok:
            log.error("release: refusing non-https source %s", base)
            continue
        got = _release_get(f"{base}/static/{RELEASE_MANIFEST}", _RELEASE_MAX_MANIFEST_BYTES)
        if got is None:
            continue
        body, headers = got
        if not _verify_release_signature(body, _signature_header(headers)):
            log.error("release: the manifest from %s is not signed by the release key", base)
            continue
        manifest = _parse_release_manifest(body)
        if manifest is None:
            log.error("release: the signed manifest from %s is not one this agent reads", base)
            continue
        return manifest, base
    return None


def _release_destination(name: str) -> Path:
    if name == "worker_agent.py":
        return Path(__file__).resolve()
    return _sibling_module_dir(name) / name


def _file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


#: What the last upgrade replaced, so a rollback restores that release as one
#: set (the agent and every file that changed with it) and nothing older.
_UPGRADE_RECORD = ".upgrade_previous.json"


def _write_upgrade_record(
    agent_dir: Path, *, from_version: str, to_version: str, agent_sha256: str, files: list[str]
) -> None:
    record = {
        "from_version": from_version,
        "to_version": to_version,
        "agent_sha256": agent_sha256,
        "files": files,
    }
    (agent_dir / _UPGRADE_RECORD).write_text(json.dumps(record, indent=2), encoding="utf-8")


def _read_upgrade_record(agent_dir: Path) -> dict | None:
    try:
        record = json.loads((agent_dir / _UPGRADE_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or not isinstance(record.get("files"), list):
        return None
    return record


def _restore_previous_release() -> bool:
    """Put back every file the last upgrade replaced. True when the agent was restored.

    The record names the files; each has a ``.bak`` beside it written by that
    upgrade. A host upgraded by an agent older than 2.6.0 has no record, only
    the agent's own ``.bak``, so that alone is restored. The agent goes last.
    """
    self_path = Path(__file__).resolve()
    record = _read_upgrade_record(self_path.parent)
    files = [Path(name) for name in record["files"]] if record else [self_path]
    if self_path not in files or not self_path.with_name(self_path.name + ".bak").is_file():
        return False
    # Kept one level deeper so the release being undone can still be examined.
    with suppress(OSError):
        self_path.with_name(self_path.name + ".bak.old").write_bytes(self_path.read_bytes())
    for dest in sorted(files, key=lambda path: path == self_path):
        backup = dest.with_name(dest.name + ".bak")
        if backup.is_file():
            os.replace(backup, dest)
    with suppress(OSError):
        (self_path.parent / _UPGRADE_RECORD).unlink()
    with suppress(OSError):
        (self_path.parent / ".upgrade_boot").unlink()
    return True


def _staged_release_starts(staged: dict[Path, bytes]) -> bool:
    """Whether the release imports cleanly, checked before anything is replaced.

    The new files are written to a scratch directory and ``import worker_agent``
    runs there in a fresh interpreter, with the files that did not change found
    where they are installed. An agent that cannot be imported (a syntax error,
    a missing module, a dependency this host's venv lacks) would be restarted
    by systemd for ever, and nothing running could undo it. Here the agent that
    still works is the one that refuses it.
    """
    self_path = Path(__file__).resolve()
    with tempfile.TemporaryDirectory(prefix="xcelsior-release-") as scratch:
        for dest, data in staged.items():
            Path(scratch, dest.name).write_bytes(data)
        if not Path(scratch, self_path.name).exists():
            shutil.copyfile(self_path, Path(scratch, self_path.name))
        search = [scratch, *sorted({str(dest.parent) for dest in staged}), str(self_path.parent)]
        if os.environ.get("PYTHONPATH"):
            search.append(os.environ["PYTHONPATH"])
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(search),
            "XCELSIOR_AGENT_IMPORT_CHECK": "1",
        }
        try:
            result = subprocess.run(
                [sys.executable, "-c", "import worker_agent"],
                cwd=scratch,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            log.error("release: could not check that the new agent starts: %s", e)
            return False
    if result.returncode != 0:
        log.error(
            "release: the new agent does not start on this host: %s",
            (result.stderr or "").strip().splitlines()[-1:] or "no error output",
        )
        return False
    return True


def _handle_rollback_agent(args: dict, cmd_id: str = "", before_restart=None) -> bool:
    """Undo the last upgrade, when this host is running the release named.

    args: ``{"target_sha": "<sha256 of the worker_agent.py to undo>"}``. The
    control plane sends this when a host did not report a release in time. A
    host that never installed that release (it was offline, the command
    expired) has nothing to undo: its ``.bak`` is from some earlier upgrade,
    and restoring it would move the host back past the release before. So the
    rollback applies only while the agent on disk is the one named.
    """
    target_sha = str((args or {}).get("target_sha") or "").strip().lower()
    if not _RELEASE_SHA256.match(target_sha):
        log.warning("rollback_agent cmd=%s refused: it names no release to undo", cmd_id)
        return False
    if _self_sha256() != target_sha:
        log.warning(
            "rollback_agent cmd=%s refused: this host is not running %s, nothing to undo",
            cmd_id,
            target_sha[:12],
        )
        return False
    try:
        restored = _restore_previous_release()
    except OSError as e:
        log.error("rollback_agent cmd=%s failed: %s", cmd_id, e)
        return False
    if not restored:
        log.warning("rollback_agent cmd=%s refused: no previous release is kept here", cmd_id)
        return False
    log.warning("rollback_agent cmd=%s restored the previous release — exiting for restart", cmd_id)
    host_event(
        "agent.rollback",
        f"The worker update to {VERSION} did not report back in time, so Xcelsior put the "
        "previous release back. Nothing is needed from you; the update is offered again later.",
        level="warn",
        issue_code="upgrade_failed",
        data={"reason": "not_reported", "undone": VERSION},
    )
    _send_host_events_before_exit()
    if before_restart:
        before_restart()
    _stop_benchmarks_for_restart()
    logging.shutdown()
    os._exit(0)
    return True


def _stop_benchmarks_for_restart() -> None:
    """Before exiting to run other code: no benchmark of this run may outlive it.

    ``os._exit`` leaves a benchmark's ``docker run`` client to systemd, which
    kills it, and the container runs on (remove_orphaned_benchmarks).
    """
    _shutdown.set()
    try:
        stop_own_benchmarks()
    except Exception:
        log.exception("Stopping this run's benchmarks failed")


def _upgrade_failed(reason: str, *, to: str | None = None) -> None:
    """Tell the host panel an update did not happen, and why, in plain words."""
    data = {"error": reason, "from": VERSION}
    if to:
        data["to"] = to
    host_event(
        "agent.upgrade.failed",
        f"The worker update did not happen: {reason}. The worker keeps running {VERSION}.",
        level="warn",
        issue_code="upgrade_failed",
        data=data,
    )
    flush_host_events_soon()


def _note_upgrade_applied(agent_dir: Path) -> None:
    """The first heartbeat after an update got through: the new release works here."""
    record = _read_upgrade_record(agent_dir) or {}
    previous = str(record.get("from_version") or "")
    host_event(
        "agent.upgrade.applied",
        f"The worker is updated to {VERSION}" + (f" (from {previous})." if previous else "."),
        data={"from": previous or None, "to": VERSION},
    )
    flush_host_events_soon()


def _handle_upgrade_agent(args: dict, cmd_id: str = "", by: str = "?", before_restart=None) -> bool:
    """Handle an ``upgrade_agent`` directive from the control plane.

    args: ``{"version": "2.6.0"}``. That is all this agent reads. Commands also
    carry ``url``, ``sha256``, ``modules`` and ``min_version`` for agents older
    than 2.6.0, which installed whatever those named; this one ignores them.

    Flow:
      1. Fetch ``agent-release.json`` from this host's own configured source
         and verify its signature with the release key this agent carries.
      2. Refuse when the command asked for a different version than the one
         released, and refuse a release older than the running agent: a signed
         old release replayed is still a downgrade.
      3. Download every file whose bytes differ from the manifest and check
         each against the manifest's sha256. Any failure leaves the host as it
         was; nothing is replaced until all of them are in hand.
      4. Import the new agent in a scratch directory. A release that cannot
         start on this host is refused while the old agent is still running.
      5. Back up, record what was replaced, replace, and exit so systemd
         starts the new bytes.

    Returns True when the host is already at the release or the install
    succeeded (in which case the process exits and does not return).
    """
    wanted = str((args or {}).get("version") or "").strip()
    if wanted and _version_tuple(wanted) is None:
        log.warning("upgrade_agent cmd=%s refused: %r is not a version", cmd_id, wanted)
        _upgrade_failed("the update did not name a version this worker can read")
        return False

    fetched = _fetch_release_manifest()
    if fetched is None:
        log.error(
            "upgrade_agent cmd=%s refused: no signed release manifest from %s",
            cmd_id,
            ", ".join(_release_bases()) or "any configured source",
        )
        _upgrade_failed("the signed release list could not be fetched from Xcelsior")
        return False
    manifest, base = fetched
    released = manifest["version"]
    released_t = _version_tuple(released)
    running_t = _version_tuple(VERSION)

    if wanted and _version_tuple(wanted) != released_t:
        log.error(
            "upgrade_agent cmd=%s refused: asked for %s, the signed release is %s",
            cmd_id,
            wanted,
            released,
        )
        _upgrade_failed(f"the update asked for {wanted}, but the signed release is {released}")
        return False
    if released_t is None or running_t is None or released_t < running_t:
        log.error(
            "upgrade_agent cmd=%s refused: release %s is older than this agent (%s)",
            cmd_id,
            released,
            VERSION,
        )
        _upgrade_failed(f"the signed release {released} is older than this worker ({VERSION})")
        return False

    changed = {
        name: sha
        for name, sha in manifest["files"].items()
        if _file_sha256(_release_destination(name)) != sha
    }
    if not changed:
        log.info("upgrade_agent cmd=%s already at release %s — skipped", cmd_id, released)
        return True

    log.info(
        "upgrade_agent cmd=%s by=%s installing release %s from %s (%d file(s))",
        cmd_id,
        by,
        released,
        base,
        len(changed),
    )
    host_event(
        "agent.upgrade.started",
        f"Updating the worker from {VERSION} to {released}.",
        data={"from": VERSION, "to": released},
    )
    staged: dict[Path, bytes] = {}
    for name, expected_sha in sorted(changed.items()):
        got = _release_get(f"{base}/static/{name}", _RELEASE_MAX_FILE_BYTES)
        if got is None:
            log.error("upgrade_agent cmd=%s aborting: %s could not be downloaded", cmd_id, name)
            _upgrade_failed(f"{name} could not be downloaded; nothing was changed", to=released)
            return False
        actual_sha = hashlib.sha256(got[0]).hexdigest()
        if actual_sha != expected_sha:
            log.error(
                "upgrade_agent cmd=%s aborting: %s is not the released file (sha %s, release %s)",
                cmd_id,
                name,
                actual_sha[:12],
                expected_sha[:12],
            )
            _upgrade_failed(
                f"{name} did not match the signed release; nothing was changed", to=released
            )
            return False
        staged[_release_destination(name)] = got[0]

    if not _staged_release_starts(staged):
        log.error("upgrade_agent cmd=%s refused: release %s does not start here", cmd_id, released)
        _upgrade_failed(
            f"release {released} would not start on this machine, so the worker kept {VERSION}",
            to=released,
        )
        return False

    self_path = Path(__file__).resolve()
    written: list[Path] = []
    replaced: list[Path] = []
    try:
        # Everything is on disk beside its destination before anything moves.
        for dest, data in staged.items():
            new_path = dest.with_name(dest.name + ".new")
            new_path.write_bytes(data)
            written.append(new_path)
            if dest == self_path:
                with suppress(OSError):
                    os.chmod(new_path, 0o755)
        replaced_files: list[str] = []
        for dest in staged:
            if dest.exists():
                dest.with_name(dest.name + ".bak").write_bytes(dest.read_bytes())
                replaced_files.append(str(dest))
        _write_upgrade_record(
            self_path.parent,
            from_version=VERSION,
            to_version=released,
            agent_sha256=manifest["files"]["worker_agent.py"],
            files=replaced_files,
        )
        # The agent itself goes last: until then a restart runs the old agent.
        for dest in sorted(staged, key=lambda path: path == self_path):
            os.replace(dest.with_name(dest.name + ".new"), dest)
            replaced.append(dest)
    except OSError as e:
        log.error("upgrade_agent cmd=%s failed while installing: %s", cmd_id, e)
        for dest in replaced:
            with suppress(OSError):
                os.replace(dest.with_name(dest.name + ".bak"), dest)
        for new_path in written:
            with suppress(OSError):
                new_path.unlink()
        with suppress(OSError):
            (self_path.parent / _UPGRADE_RECORD).unlink()
        _upgrade_failed(
            f"installing failed ({type(e).__name__}); the worker put its old files back",
            to=released,
        )
        return False

    # B12 — mark post-upgrade boot so heartbeat_loop can auto-rollback on failure.
    with suppress(OSError):
        (self_path.parent / ".upgrade_boot").write_text(released, encoding="utf-8")
    log.warning(
        "upgrade_agent cmd=%s installed release %s — exiting for systemd restart",
        cmd_id,
        released,
    )
    host_event(
        "agent.upgrade.started",
        f"Worker {released} is installed; restarting into it.",
        data={"from": VERSION, "to": released, "installed": True},
    )
    _send_host_events_before_exit()
    if before_restart:
        before_restart()
    _stop_benchmarks_for_restart()
    logging.shutdown()
    os._exit(0)
    return True


#: P3/C7 — drain-side allowlist. Defence-in-depth against an API-side
#: bypass: the worker only executes commands on this list. Must stay in
#: sync with routes/agent.py::_AGENT_COMMAND_ALLOWED.
_AGENT_COMMAND_ALLOWED = frozenset(
    {
        "health_probe",
        "reinject_shell",
        "upgrade_agent",
        "rollback_agent",  # P1.2 — auto-rollback driver restores .bak
        "stop_container",
        "snapshot_container",
        "mount_volume",  # hot-attach: NFS mount + nsenter bind into running container
        "unmount_volume",
        "prepull_image",  # serverless cold-start: pull image on idle host
        "promote_artifacts",  # P3 A1: artifact -> attached volume, sha256 verified
        # P5 C2: re-run the benchmark and resubmit the verification report. The
        # server cannot produce this report — only the host can — so before this
        # existed the agent submitted one at startup and never again, and a
        # verified stamp aged indefinitely against a one-day reverification
        # interval.
        "reverify",
        # P7: fingerprint this container's own environment. The collector runs
        # *inside* the container because the control plane comparing the image
        # ref it just sent to all N members compares the request against
        # itself.
        "fingerprint_environment",
    }
)


def _dispatch_agent_commands(commands: list) -> int:
    """Execute already-delivered host directives; delivery owns ACK/NACK."""
    dispatched = 0
    for cmd in commands:
        name = cmd.get("command")
        args = cmd.get("args") or {}
        cmd_id = cmd.get("id")
        by = cmd.get("created_by") or "?"
        # P3/C7 — enforce allowlist before entering any branch.
        if name not in _AGENT_COMMAND_ALLOWED:
            log.warning(
                "host directive refused unknown cmd=%s name=%r by=%s",
                cmd_id,
                name,
                by,
            )
            _agent_commands_rejected_total.labels(command=str(name)[:32]).inc()
            continue
        try:
            if name == "health_probe":
                dispatched += 1
            elif name == "reinject_shell":
                job_id = args.get("job_id") or ""
                container_name = args.get("container_name") or ""
                if not job_id or not container_name:
                    log.warning("reinject_shell cmd=%s missing args: %r", cmd_id, args)
                    _motd_reinjection_total.labels(result="bad_args").inc()
                    continue
                # Verify container still belongs to us and is running
                inspect = subprocess.run(
                    ["docker", "inspect", "-f", "{{.State.Running}}", container_name],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if inspect.returncode != 0 or inspect.stdout.strip() != "true":
                    log.info(
                        "reinject_shell cmd=%s container=%s not running — skipped",
                        cmd_id,
                        container_name,
                    )
                    _motd_reinjection_total.labels(result="skipped").inc()
                    continue
                log.info(
                    "Executing admin reinject_shell cmd=%s job=%s by=%s", cmd_id, job_id[:8], by
                )
                _inject_ssh_keys(job_id, container_name)
                _motd_reinjection_total.labels(result="success").inc()
                dispatched += 1
            elif name == "upgrade_agent":
                log.info("Executing admin upgrade_agent cmd=%s by=%s", cmd_id, by)
                before_restart = None
                if cmd.get("_durable"):
                    before_restart = lambda: _complete_host_restart_command(str(cmd_id), name)
                if _handle_upgrade_agent(
                    args,
                    cmd_id=str(cmd_id or ""),
                    by=str(by),
                    before_restart=before_restart,
                ):
                    dispatched += 1
            elif name == "rollback_agent":
                # The control plane's rollout watchdog: undo the last upgrade.
                before_restart = None
                if cmd.get("_durable"):
                    before_restart = lambda: _complete_host_restart_command(str(cmd_id), name)
                if _handle_rollback_agent(
                    args, cmd_id=str(cmd_id or ""), before_restart=before_restart
                ):
                    dispatched += 1
            elif name == "stop_container":
                # P3.2 — billing/admin initiated graceful stop + remove.
                # Replaces the legacy VPS→host `ssh_exec docker kill` path;
                # works over CGNAT because the agent pulls the directive.
                _job_id = str(args.get("job_id") or "")
                cname = str(args.get("container_name") or "")
                if not cname:
                    log.warning("stop_container cmd=%s missing container_name", cmd_id)
                    continue
                try:
                    inspect = subprocess.run(
                        ["docker", "inspect", "-f", "{{.Id}}", cname],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    if inspect.returncode != 0:
                        error = ((inspect.stderr or "") + (inspect.stdout or "")).lower()
                        if "no such container" not in error and "no such object" not in error:
                            log.warning(
                                "stop_container cmd=%s cannot inspect container; preserving ownership",
                                cmd_id,
                            )
                            continue
                        _active_containers.pop(_job_id, None)
                        now = time.time()
                        last_log = _missing_stop_container_log_at.get(cname, 0.0)
                        if now - last_log >= 300:
                            log.info(
                                "stop_container cmd=%s container=%s already absent; acknowledged",
                                cmd_id,
                                cname,
                            )
                            _missing_stop_container_log_at[cname] = now
                        else:
                            log.debug(
                                "stop_container cmd=%s container=%s already absent; acknowledged",
                                cmd_id,
                                cname,
                            )
                        dispatched += 1
                        continue
                    log.info(
                        "Executing stop_container cmd=%s container=%s by=%s", cmd_id, cname, by
                    )
                    stopped = subprocess.run(
                        ["docker", "stop", "-t", "30", cname],
                        capture_output=True,
                        text=True,
                        timeout=45,
                    )
                    if stopped.returncode != 0:
                        log.warning(
                            "stop_container cmd=%s stop failed; retaining container", cmd_id
                        )
                        continue
                    if args.get("remove") is False:
                        # The owner stopped this instance: keep the container.
                        _keep_stopped(cname)
                        log.info("stop_container cmd=%s container=%s stopped, kept", cmd_id, cname)
                        _active_containers.pop(_job_id, None)
                        dispatched += 1
                        continue
                    removed = subprocess.run(
                        ["docker", "rm", "-f", cname],
                        capture_output=True,
                        text=True,
                        timeout=15,
                    )
                    if removed.returncode != 0:
                        error = ((removed.stderr or "") + (removed.stdout or "")).lower()
                        if "no such container" not in error and "no such object" not in error:
                            log.warning(
                                "stop_container cmd=%s remove failed; retaining ownership", cmd_id
                            )
                            continue
                    _active_containers.pop(_job_id, None)
                    dispatched += 1
                except subprocess.TimeoutExpired:
                    log.warning("stop_container cmd=%s container=%s timed out", cmd_id, cname)
            elif name == "snapshot_container":
                # P3.1 — `docker commit` the running container to a user
                # image tag. Pushed to a registry when XCELSIOR_REGISTRY_URL
                # is set; otherwise the tag remains local to this host.
                image_id = str(args.get("image_id") or "")
                cname = str(args.get("container_name") or "")
                image_ref = str(args.get("image_ref") or "")
                if not (image_id and cname and image_ref):
                    log.warning("snapshot_container cmd=%s missing required args", cmd_id)
                    continue
                log.info(
                    "Executing snapshot_container cmd=%s container=%s ref=%s by=%s",
                    cmd_id,
                    cname,
                    image_ref,
                    by,
                )
                status = "failed"
                size_bytes = 0
                err_msg = ""
                # Empty on every path that does not reach a successful push.
                # "Unknown" is the honest value for a snapshot that never
                # produced a manifest, and the column is nullable so it can say
                # so rather than claim a digest it does not have.
                image_digest = ""
                committed_locally = False  # P3/B6 — track so we can rmi on push fail
                try:
                    # Step 1: docker commit (local tag created).
                    commit = subprocess.run(
                        ["docker", "commit", cname, image_ref],
                        capture_output=True,
                        text=True,
                        timeout=900,
                    )
                    if commit.returncode != 0:
                        # P3/B7 — distinguish commit vs push failures so the
                        # UI can surface actionable errors.
                        err_msg = f"commit failed: {(commit.stderr or '').strip()[:480]}"
                    else:
                        committed_locally = True
                        # Best-effort size inspection.
                        try:
                            insp = subprocess.run(
                                ["docker", "image", "inspect", "-f", "{{.Size}}", image_ref],
                                capture_output=True,
                                text=True,
                                timeout=10,
                            )
                            if insp.returncode == 0:
                                size_bytes = int((insp.stdout or "0").strip() or 0)
                        except (subprocess.TimeoutExpired, ValueError):
                            pass
                        registry_url = os.environ.get("XCELSIOR_REGISTRY_URL", "").strip()
                        if not registry_url:
                            # No host-local fallback. API refuses new
                            # snapshots when registry is unset, but a
                            # stale queued command could still arrive here.
                            # Clean up the local commit + report failure.
                            err_msg = "registry_not_configured"
                            try:
                                subprocess.run(
                                    ["docker", "rmi", image_ref],
                                    capture_output=True,
                                    text=True,
                                    timeout=30,
                                )
                                committed_locally = False
                            except subprocess.TimeoutExpired:
                                pass
                        elif image_ref.startswith(registry_url.rstrip("/")):
                            # Step 2: docker push.
                            push = subprocess.run(
                                registry_docker_cmd("push", image_ref),
                                capture_output=True,
                                text=True,
                                timeout=900,
                            )
                            if push.returncode != 0:
                                err_msg = f"push failed: {(push.stderr or '').strip()[:480]}"
                                # P3/B6 — clean up local tag so this host's
                                # disk doesn't fill with orphaned layers from
                                # retried-and-failed pushes.
                                try:
                                    subprocess.run(
                                        ["docker", "rmi", image_ref],
                                        capture_output=True,
                                        text=True,
                                        timeout=30,
                                    )
                                    committed_locally = False
                                except subprocess.TimeoutExpired:
                                    log.warning(
                                        "snapshot_container rmi-after-push-fail "
                                        "cmd=%s ref=%s timed out",
                                        cmd_id,
                                        image_ref,
                                    )
                            else:
                                status = "ready"
                                # The manifest digest, read straight after the
                                # push that produced it. Gate P7 asks a sweep of
                                # N nodes to be byte-identical, and N containers
                                # launched from a *tag* are not evidence of
                                # that — a tag is mutable, so "same tag" and
                                # "same bytes" are different claims.
                                #
                                # Captured here rather than resolved later from
                                # the registry because this is the only moment
                                # anything knows the digest belongs to the bytes
                                # just pushed; a later lookup answers "what does
                                # the tag point at now".
                                image_digest = _read_repo_digest(image_ref)
                        else:
                            # image_ref doesn't match registry prefix.
                            # Shouldn't happen (API builds the ref from the
                            # same env), but fail loudly rather than silently
                            # keeping an unpushable tag.
                            err_msg = (
                                f"image_ref {image_ref!r} does not match registry {registry_url!r}"
                            )
                            try:
                                subprocess.run(
                                    ["docker", "rmi", image_ref],
                                    capture_output=True,
                                    text=True,
                                    timeout=30,
                                )
                                committed_locally = False
                            except subprocess.TimeoutExpired:
                                pass
                        dispatched += 1
                except subprocess.TimeoutExpired:
                    err_msg = "commit/push timeout"
                    log.warning("snapshot_container cmd=%s container=%s timed out", cmd_id, cname)
                # Report back to API so the user_images row flips out of
                # 'pending'. Best-effort — a lost callback is recoverable
                # by a reconcile sweep that inspects docker images directly.
                try:
                    resp = _api_request(
                        "post",
                        _api_url(f"/user-images/{image_id}/complete"),
                        headers=_api_headers(),
                        json={
                            "status": status,
                            "size_bytes": size_bytes,
                            "error": err_msg,
                            "image_digest": image_digest,
                        },
                        timeout=10,
                    )
                    if resp.status_code >= 400:
                        log.warning(
                            "snapshot_container callback cmd=%s got HTTP %s: %s",
                            cmd_id,
                            resp.status_code,
                            (getattr(resp, "text", "") or "")[:200],
                        )
                except requests.RequestException as e:
                    log.warning("snapshot_container callback failed cmd=%s: %s", cmd_id, e)
            elif name == "mount_volume":
                log.info(
                    "Executing mount_volume cmd=%s job=%s vol=%s by=%s",
                    cmd_id,
                    (args.get("job_id") or "")[:8],
                    args.get("volume_id"),
                    by,
                )
                if _hot_mount_volume(args):
                    dispatched += 1
            elif name == "unmount_volume":
                log.info(
                    "Executing unmount_volume cmd=%s job=%s vol=%s by=%s",
                    cmd_id,
                    (args.get("job_id") or "")[:8],
                    args.get("volume_id"),
                    by,
                )
                if _hot_unmount_volume(args):
                    dispatched += 1
            elif name == "promote_artifacts":
                log.info(
                    "Executing promote_artifacts cmd=%s promotion=%s by=%s",
                    cmd_id,
                    args.get("promotion_id"),
                    by,
                )
                if _promote_artifacts(args):
                    dispatched += 1
            elif name == "reverify":
                scope = "network" if args.get("scope") == "network" else "full"
                log.info(
                    "Executing reverify cmd=%s reason=%s scope=%s by=%s",
                    cmd_id,
                    args.get("reason", "?"),
                    scope,
                    by,
                )
                # Started, already running, or remembered until the host is
                # idle: each one accepts the request. Nacking a deferral made
                # the control plane redeliver it four times and dead-letter
                # it, which read as a broken host while it was doing exactly
                # what it should (not benchmarking under a paying job).
                _start_reverification(scope, asked=True)
                dispatched += 1
            elif name == "fingerprint_environment":
                sweep_id = str(args.get("sweep_id") or "")
                member_index = args.get("member_index")
                container = str(args.get("container_name") or "")
                if not (sweep_id and container) or member_index is None:
                    log.warning(
                        "fingerprint_environment cmd=%s missing sweep_id/"
                        "member_index/container_name",
                        cmd_id,
                    )
                    continue
                log.info(
                    "Executing fingerprint_environment cmd=%s sweep=%s member=%s by=%s",
                    cmd_id,
                    sweep_id,
                    member_index,
                    by,
                )
                if _report_environment_fingerprint(
                    sweep_id,
                    int(member_index),
                    container,
                    str(args.get("image_digest") or ""),
                ):
                    dispatched += 1
            elif name == "prepull_image":
                image_tag = str(args.get("image") or "").strip()
                if not image_tag:
                    log.warning("prepull_image cmd=%s missing image arg", cmd_id)
                    continue
                log.info("Executing prepull_image cmd=%s image=%s by=%s", cmd_id, image_tag, by)
                cache_prepull_popular([image_tag], max_concurrent=1)
                dispatched += 1
            # P3/C7 — no `else` branch: unknown commands are rejected at
            # the top of the loop via _AGENT_COMMAND_ALLOWED before we
            # reach any if/elif block.
        except Exception as e:
            log.warning("agent command cmd=%s name=%s failed: %s", cmd_id, name, e)
            if name == "reinject_shell":
                _motd_reinjection_total.labels(result="failure").inc()
    return dispatched


def report_job_status(
    job_id,
    status,
    host_id=None,
    container_id=None,
    container_name=None,
    ssh_port=None,
    interactive=None,
    error_message=None,
    policy_reason=None,
    *,
    expected_v2_auth=None,
    observed_exit_code=None,
):
    """Report lifecycle and runtime metadata through the exact fenced attempt."""
    with _v2_attempts_lock:
        v2_auth = dict(_v2_attempts.get(job_id) or {})
    if not v2_auth:
        return False
    if expected_v2_auth is not None and not _v2_same_authority(v2_auth, expected_v2_auth):
        return False

    runtime_metadata = {}
    for name, value in (
        ("container_id", container_id),
        ("container_name", container_name),
        ("public_ssh_port", ssh_port),
        ("interactive", interactive),
    ):
        if value is not None:
            runtime_metadata[name] = value
    if error_message:
        runtime_metadata["error_message"] = error_message[:500]
    if status == "running":
        automatic_resume = _resume_metadata(v2_auth)
        if automatic_resume:
            runtime_metadata["automatic_resume"] = automatic_resume

    try:
        outcome = _v2_on_job_status(
            job_id,
            status,
            error_message=error_message,
            policy_reason=policy_reason,
            expected_auth=v2_auth,
            **({"runtime_metadata": runtime_metadata} if runtime_metadata else {}),
            **(
                {"observed_exit_code": observed_exit_code} if observed_exit_code is not None else {}
            ),
        )
        return outcome == "ok"
    except Exception as exc:
        log.warning("Fenced status report failed for job %s: %s", job_id, exc)
        return False


def _push_log_lines(job_id, lines):
    """Push log lines directly to the API (used during pull phase before LogForwarder starts)."""
    body = json.dumps({"lines": lines}).encode()
    try:
        _api_request(
            "post",
            _api_url(f"/agent/logs/{job_id}"),
            data=body,
            headers=_api_headers(),
            timeout=5,
        )
    except requests.RequestException:
        pass  # best-effort — don't block job execution


def _report_http_ports(job_id, port_map, *, expected_auth=None):
    """Report the final {container_port: host_port} mapping to the API.

    Used by the P2.2 subdomain router to resolve
    ``{slug}-{cport}.xcelsior.ca`` without having to re-derive the
    deterministic-with-linear-probe allocation. Best-effort — a failed
    call leaves the public URL unresolved; users can simply retry
    ``POST /instances/{id}/expose`` once the next report lands.
    """
    if not port_map or expected_auth is None:
        return False
    return _v2_runtime_report(
        expected_auth, "http-ports", {"ports": {str(k): int(v) for k, v in port_map.items()}}
    )


# ── /agent/v2 fenced protocol ──────────────────────────────────────
# Claim + ACK delivery, exact lease authority before container start,
# and fenced status reporting. Work waits for the complete native contract.

WORKER_SESSION_ID = uuid.uuid4().hex

_v2_enabled = False
_protocol_negotiated = False
#: Every feature the control plane offered at the last negotiation; optional
#: ones (Automatic Resume's checkpoint keys) are used only when listed.
_v2_features: frozenset[str] = frozenset()
# job_id -> v2 authority dict while an attempt runs on this host:
# {lease_id, job_id, attempt_id, host_id, fencing_token,
#  worker_session_id, renewal_ttl_sec, stop: threading.Event}
_v2_attempts: dict = {}
_v2_attempts_lock = threading.RLock()
_v2_delivery_context = threading.local()


def negotiate_protocol_v2() -> bool:
    """Require the complete native execution contract; never downgrade."""
    global _v2_enabled, _protocol_negotiated, _v2_features
    _v2_enabled = False
    _protocol_negotiated = False
    _v2_features = frozenset()
    try:
        resp = _api_request(
            "get",
            _api_url(f"/agent/v2/negotiate/{HOST_ID}"),
            headers=_api_headers(),
            timeout=10,
        )
        body = resp.json() if resp.status_code == 200 else {}
        required = {
            "commands.host_claim_ack",
            "commands.session_fencing",
            "attempts.runtime_metadata",
            "leases.gpu_device_binding",
            "leases.start_authority",
        }
        if (
            isinstance(body, dict)
            and body.get("v2") is True
            and type(body.get("protocol")) is int
            and body["protocol"] == 2
            and isinstance(body.get("features"), list)
            and all(isinstance(feature, str) for feature in body["features"])
            and required.issubset(body["features"])
        ):
            _v2_enabled = True
            _protocol_negotiated = True
            _v2_features = frozenset(body["features"])
            log.info("Native execution protocol confirmed")
        else:
            log.warning(
                "Native execution contract unconfirmed (HTTP %s); execution waits",
                resp.status_code,
            )
    except (requests.RequestException, ValueError) as exc:
        log.warning("Native protocol negotiation unavailable (%s); execution waits", exc)
    return _v2_enabled


def _ensure_work_protocol() -> None:
    """Retry uncertain startup without silently switching to legacy execution."""
    if _protocol_negotiated:
        return
    negotiate_protocol_v2()
    if _protocol_negotiated:
        v2_adopt_attempts()


def _v2_post(path: str, payload: dict, timeout: int = 10):
    """POST helper: returns (status_code, parsed_json_or_empty_dict)."""
    try:
        resp = _api_request(
            "post", _api_url(path), json=payload, headers=_api_headers(), timeout=timeout
        )
        try:
            body = resp.json()
        except ValueError:
            body = {}
        return resp.status_code, body
    except requests.RequestException as e:
        log.warning("v2 POST %s transport error: %s", path, e)
        return 0, {}


def v2_claim_commands(limit: int = 5) -> list:
    code, body = _v2_post(
        "/agent/v2/commands/claim",
        {
            "host_id": HOST_ID,
            "worker_session_id": WORKER_SESSION_ID,
            "limit": limit,
            "host_commands": True,
        },
    )
    if code != 200:
        return []
    return body.get("commands", []) or []


def v2_ack_command(command_id: str, result: dict | None = None) -> bool:
    code, _ = _v2_post(
        f"/agent/v2/commands/{command_id}/ack",
        {"host_id": HOST_ID, "result": result or {}, **_v2_command_claim_identity(command_id)},
    )
    return code == 200


def v2_nack_command(
    command_id: str, error_code: str, details: dict | None = None, retryable: bool = True
) -> bool:
    code, _ = _v2_post(
        f"/agent/v2/commands/{command_id}/nack",
        {
            "host_id": HOST_ID,
            "error_code": error_code,
            "error_details": details or {},
            "retryable": retryable,
            **_v2_command_claim_identity(command_id),
        },
    )
    return code == 200


def _v2_command_claim_identity(command_id: str) -> dict:
    """A handler retains its own delivery, even if another thread reclaims it."""
    delivery = getattr(_v2_delivery_context, "claim", None)
    if delivery and delivery[0] == command_id:
        return {"worker_session_id": WORKER_SESSION_ID, "claim_attempt": delivery[1]}
    return {"worker_session_id": WORKER_SESSION_ID}


def _v2_run_claimed_command(handler, command: dict):
    previous = getattr(_v2_delivery_context, "claim", None)
    _v2_delivery_context.claim = (
        str(command.get("command_id") or ""),
        int(command.get("attempt_count") or 1),
    )
    try:
        return handler(command)
    finally:
        _v2_delivery_context.claim = previous


def _v2_auth_payload(auth: dict) -> dict:
    return {
        "lease_id": auth["lease_id"],
        "job_id": auth["job_id"],
        "attempt_id": auth["attempt_id"],
        "host_id": HOST_ID,
        "fencing_token": auth["fencing_token"],
        "worker_session_id": WORKER_SESSION_ID,
    }


def _v2_runtime_report(auth: dict, kind: str, value: dict) -> bool:
    """Persist metadata delivery before HTTP; a stale thread cannot borrow a fence."""
    if kind not in ("http-ports", "auto-launch"):
        raise ValueError("unknown runtime report")
    with _v2_attempts_lock:
        if _v2_attempts.get(auth["job_id"]) is not auth:
            return False
        record = {**value, **_v2_auth_payload(auth)}
        pending = auth.setdefault("pending_runtime_reports", {})
        pending[kind] = record
        if not _v2_journal_save():
            return False
    try:
        paths = {
            "http-ports": _api_url(f"/instances/{auth['job_id']}/http-ports/report"),
            "auto-launch": _api_url(f"/instances/{auth['job_id']}/auto-launch/report"),
        }
        response = _api_request(
            "post",
            paths[kind],
            json=record,
            headers=_api_headers(),
            timeout=3,
        )
    except Exception as exc:
        log.warning("native runtime callback retained (%s)", type(exc).__name__)
        return False
    if response.status_code in (200, 404, 409, 410):
        with _v2_attempts_lock:
            if _v2_attempts.get(auth["job_id"]) is auth and pending.get(kind) == record:
                pending.pop(kind, None)
                if not _v2_journal_save():
                    pending[kind] = record
    return response.status_code == 200


def _v2_retry_runtime_reports(auth: dict) -> None:
    with _v2_attempts_lock:
        reports = dict(auth.get("pending_runtime_reports") or {})
    for kind, value in reports.items():
        try:
            _v2_runtime_report(auth, kind, value)
        except (KeyError, TypeError, ValueError) as exc:
            log.warning("invalid journaled runtime report retained (%s)", type(exc).__name__)


#: Backoff between retries of a claim whose outcome is unknown.
_V2_CLAIM_RETRY_DELAYS_SEC = (1, 2, 4)


def v2_claim_lease_fenced(auth: dict) -> dict | None:
    """§11.2 HARD GATE: no grant → no container start, ever.

    Only an unknown outcome (transport error, 429, 5xx) is retried. The API
    replays a committed claim to this same session while the attempt has
    done nothing since, so a lost response does not hold the reserved GPUs
    until the lease expires. A definitive rejection is never retried.
    """
    payload = _v2_auth_payload(auth)
    sent_at = time.time()
    code, body = _v2_post("/agent/v2/leases/claim", payload)
    for delay in _V2_CLAIM_RETRY_DELAYS_SEC:
        if code not in (0, 429) and code < 500:
            break
        log.warning(
            "v2 lease claim outcome unknown job=%s attempt=%s (HTTP %s); retrying",
            auth["job_id"],
            auth["attempt_id"][:8],
            code,
        )
        if _shutdown.wait(delay):
            break
        sent_at = time.time()
        code, body = _v2_post("/agent/v2/leases/claim", payload)
    if code == 200:
        response_matches = (
            str(body.get("lease_id") or "") == str(auth["lease_id"])
            and str(body.get("job_id") or "") == str(auth["job_id"])
            and str(body.get("attempt_id") or "") == str(auth["attempt_id"])
            and int(body.get("fencing_token") or 0) == int(auth["fencing_token"])
        )
        if response_matches:
            # A claim starts the lease window exactly as a renewal does.
            auth["last_renewed_at"] = sent_at
            return body
        log.error(
            "v2 lease claim response authority mismatch job=%s attempt=%s",
            auth["job_id"],
            auth["attempt_id"][:8],
        )
        return None
    log.error(
        "v2 lease claim REJECTED job=%s attempt=%s fence=%s: HTTP %s %s",
        auth["job_id"],
        auth["attempt_id"][:8],
        auth["fencing_token"],
        code,
        (body.get("detail") or body) if body else "",
    )
    return None


def v2_report_attempt_status(
    auth: dict,
    status: str,
    failure_code: str | None = None,
    detail: dict | None = None,
    runtime_metadata: dict | None = None,
) -> str:
    """Fenced status report. Returns 'ok', 'fenced', or 'error'."""
    payload = {
        "job_id": auth["job_id"],
        "attempt_id": auth["attempt_id"],
        "host_id": HOST_ID,
        "fencing_token": auth["fencing_token"],
        "status": status,
    }
    if failure_code:
        payload["failure_code"] = failure_code
    if detail:
        payload["detail"] = detail
    if runtime_metadata:
        payload["runtime_metadata"] = runtime_metadata
    code, _body = _v2_post("/agent/v2/attempts/status", payload)
    if code == 200:
        return "ok"
    if code == 409:
        return "fenced"
    return "error"


def _v2_container_name(job_id: str, attempt_id: str) -> str:
    """Stable attempt-specific identity; a newer fence never shares a name."""
    return f"xcl-{job_id}-{attempt_id[:8]}"


def _keep_stopped(container_name: str) -> None:
    """Give a container the agent stopped and kept restart policy "no".

    Job containers run with ``--restart on-failure:3`` (auth/security.py), and
    ``docker stop`` or ``docker kill`` leaves a non-zero exit code (137), so
    Docker starts the container again the next time its daemon starts, a
    reboot included: outside any attempt, unbilled, holding its GPU and SSH
    port. Shown on Docker 29.1.3 (2026-11-27). Best effort: the stop stands
    either way, and a failure is logged.
    """
    try:
        updated = subprocess.run(
            ["docker", "update", "--restart=no", container_name],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("could not clear the restart policy of %s: %s", container_name, e)
        return
    if updated.returncode != 0:
        log.warning(
            "could not clear the restart policy of %s: %s",
            container_name,
            ((updated.stderr or "") + (updated.stdout or "")).strip()[:300],
        )


def _v2_stop_container(
    job_id: str,
    why: str,
    container_name: str | None = None,
    expected_attempt_id: str | None = None,
) -> None:
    """Definitive fence-loss behavior (§11.5): authority gone → stop now.

    Callers have already forgotten the attempt, so nothing else would ever
    stop this container. An inspect or kill whose outcome is unknown is
    journaled and retried (also after a restart) until the container is
    gone or exited.
    """
    container_name = container_name or f"xcl-{job_id}"
    if _v2_fence_kill(job_id, why, container_name, expected_attempt_id):
        with _v2_attempts_lock:
            if _v2_pending_fence_kills.pop(container_name, None) is not None:
                _v2_journal_save()
        return
    with _v2_attempts_lock:
        _v2_pending_fence_kills[container_name] = {
            "job_id": job_id,
            "container_name": container_name,
            "expected_attempt_id": expected_attempt_id or "",
            "why": why,
            "queued_at": time.time(),
        }
        saved = _v2_journal_save()
    log.critical(
        "FENCE STOP PENDING job=%s container=%s: kill unconfirmed, retrying (journal %s)",
        job_id,
        container_name,
        "saved" if saved else "unavailable",
    )


def _v2_fence_kill(
    job_id: str, why: str, container_name: str, expected_attempt_id: str | None
) -> bool:
    """Kill an unauthorized container. True once settled, False if unknown."""
    state, _exit_code, observed_attempt_id = _v2_container_state(job_id, container_name)
    if state == "missing":
        return True
    if state == "exited":
        if not expected_attempt_id or observed_attempt_id == expected_attempt_id:
            _keep_stopped(container_name)
        return True
    if state == "unknown" and expected_attempt_id:
        # The label cannot be proven; retry the inspect rather than kill blind.
        return False
    if expected_attempt_id and observed_attempt_id != expected_attempt_id:
        log.critical(
            "FENCE STOP REFUSED job=%s container=%s expected_attempt=%s observed_attempt=%s",
            job_id,
            container_name,
            expected_attempt_id,
            observed_attempt_id or "(unlabeled)",
        )
        return True
    log.error("FENCE LOST job=%s (%s) — stopping container %s", job_id, why, container_name)
    try:
        killed = subprocess.run(
            ["docker", "kill", container_name],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception as e:
        log.error("fence-loss docker kill failed for %s: %s", container_name, e)
        return False
    if killed.returncode == 0:
        _keep_stopped(container_name)
        return True
    error = (killed.stderr or "").lower()
    if "no such container" in error:
        return True
    if "is not running" in error:
        _keep_stopped(container_name)
        return True
    log.error(
        "fence-loss docker kill refused for %s: %s", container_name, (killed.stderr or "")[:300]
    )
    return False


def _v2_retry_fence_kills(*, background: bool = False) -> None:
    """Retry journaled fence-loss kills until each container is gone or exited."""
    with _v2_attempts_lock:
        pending = list(_v2_pending_fence_kills.values())
    if not pending:
        return
    if background:
        if not _v2_fence_kill_sweep_lock.acquire(blocking=False):
            return

        def sweep():
            try:
                _v2_retry_fence_kills()
            finally:
                _v2_fence_kill_sweep_lock.release()

        try:
            threading.Thread(target=sweep, name="v2-fence-kill-retry", daemon=True).start()
        except RuntimeError:
            _v2_fence_kill_sweep_lock.release()
        return
    for entry in pending:
        name = str(entry.get("container_name") or "")
        expected = str(entry.get("expected_attempt_id") or "") or None
        with _v2_attempts_lock:
            current = _v2_attempts.get(str(entry.get("job_id") or ""))
            regained = bool(
                current
                and expected
                and current.get("attempt_id") == expected
                and current.get("container_name") == name
            )
        settled = regained or _v2_fence_kill(
            str(entry.get("job_id") or ""),
            str(entry.get("why") or "pending fence stop"),
            name,
            expected,
        )
        if settled:
            with _v2_attempts_lock:
                if _v2_pending_fence_kills.get(name) is entry:
                    _v2_pending_fence_kills.pop(name, None)
                    _v2_journal_save()


# §11.3 local idempotency journal: authority records persisted across
# agent restarts so running containers can be re-adopted instead of
# orphaned (renewals stop → lease expires → attempt fenced → killed).
#
# NODE-LOCAL RECOVERY STATE — NOT CONTROL-PLANE AUTHORITY.
# Companion §10.2 permits exactly one kind of local durable state on a
# worker: "a host worker's local command/execution journal ... scoped to
# one host and can be rebuilt or reconciled with PostgreSQL". This file is
# that, and nothing more. It records the last command, fencing token,
# local container identity, ACK state, and cleanup status so the agent can
# recover after a restart.
#
# It holds no allocation authority. It cannot grant a lease, extend a
# fence, or make an attempt current — every one of those decisions is a
# PostgreSQL row, and adoption still requires the API to confirm the exact
# attempt/fence is current (§11.6). If this file is lost, corrupt, or
# stale, the correct outcome is that running work is re-adopted or fenced
# and killed by the control plane — never that the worker acts on it
# unilaterally.
#
# Implementation is an atomically-replaced JSON document rather than
# SQLite. §10.2 allows SQLite here; it does not require it, and a
# single-writer snapshot rewritten via os.replace() has the durability
# this needs without adding a database to the agent bundle.
def _worker_state_dir() -> str:
    """Directory for durable worker state (the attempt journal, staged host tools).

    Under systemd this is StateDirectory=xcelsior, passed as $STATE_DIRECTORY and
    created with the right owner for whichever User= the unit runs as. Outside
    systemd, /var/lib/xcelsior when this process can write there; otherwise
    ~/.xcelsior/state, so an unprivileged run can still save its journal.
    """
    from_systemd = os.environ.get("STATE_DIRECTORY", "").split(":")[0]
    if from_systemd:
        return from_systemd
    default = "/var/lib/xcelsior"
    if os.access(default if os.path.isdir(default) else os.path.dirname(default), os.W_OK):
        return default
    return os.path.join(os.path.expanduser("~"), ".xcelsior", "state")


_WORKER_STATE_DIR = _worker_state_dir()
_V2_JOURNAL_PATH = os.environ.get(
    "XCELSIOR_V2_JOURNAL_PATH", os.path.join(_WORKER_STATE_DIR, "v2_attempts.json")
)
_V2_COMPLETED_COMMANDS_KEY = "__completed_commands__"
_V2_COMMAND_RESULT_RETENTION_SEC = 24 * 3600
_v2_completed_commands: dict[str, dict] = {}
_V2_CLEANUP_KEY = "__pending_cleanup__"
_v2_cleanup_pending: dict[str, dict] = {}
_V2_FENCE_KILLS_KEY = "__pending_fence_kills__"
_v2_pending_fence_kills: dict[str, dict] = {}
_v2_fence_kill_sweep_lock = threading.Lock()
_v2_starts_in_progress: set[str] = set()
_v2_resources_lock = threading.RLock()
_v2_cleanup_sweep_lock = threading.Lock()
# Nothing may rewrite the journal before this process has read it: an early
# save would replace every surviving record with this process's empty state.
_v2_journal_loaded = False
_v2_journal_mtime = 0.0
#: A survivor nobody could renew is killed this long before its lease can
#: expire. Renewal times are taken before the request is sent, so they never
#: post-date the server's stamp; the server then waits a further 30 s
#: (DEFAULT_EXPIRY_GRACE_SEC) before it requeues the work elsewhere.
_V2_LOCAL_DEADLINE_MARGIN_SEC = 15
_v2_local_recovery_lock = threading.Lock()


def _v2_renewal_ttl(auth: dict) -> int:
    return max(30, int(auth.get("renewal_ttl_sec") or 300))


def _v2_local_deadline(auth: dict) -> float:
    """Wall-clock time by which this host must stop the attempt's container
    unless a renewal has succeeded since ``last_renewed_at``."""
    last = auth.get("last_renewed_at")
    if not isinstance(last, (int, float)) or isinstance(last, bool):
        last = time.time()
        auth["last_renewed_at"] = last
    return float(last) + _v2_renewal_ttl(auth) - _V2_LOCAL_DEADLINE_MARGIN_SEC


def _v2_renew(auth: dict, **extra):
    """Renew the exact lease and durably remember when the server vouched."""
    sent_at = time.time()
    code, body = _v2_post("/agent/v2/leases/renew", {**_v2_auth_payload(auth), **extra})
    if code == 200:
        with _v2_attempts_lock:
            auth["last_renewed_at"] = sent_at
            if _v2_attempts.get(auth["job_id"]) is auth:
                _v2_journal_save()
    return code, body


def _v2_resource_intent(auth: dict, kind: str, value) -> None:
    """Persist local cleanup ownership before a privileged resource operation."""
    with _v2_resources_lock, _v2_attempts_lock:
        if _v2_attempts.get(auth["job_id"]) is not auth:
            raise RuntimeError("Resource setup lost its local fenced authority")
        resources = auth.setdefault("resources", {})
        resources["host_id"] = HOST_ID
        if kind == "exclusive":
            resources[kind] = value
        else:
            values = resources.setdefault(kind, [])
            if value not in values:
                values.append(value)
        if not _v2_journal_save():
            raise OSError("Cannot persist fenced resource ownership")


def _v2_restore_resource_lock(auth: dict) -> bool:
    """Reacquire a whole-machine rental's GPU hold before adopting its survivor."""
    resources = auth.get("resources") or {}
    if resources and resources.get("host_id") != HOST_ID:
        log.error("Resource adoption refused a journal from another host")
        return False
    exclusive = resources.get("exclusive")
    if not exclusive or auth.get("_exclusive_state", {}).get("hardware_scope") is not None:
        return True
    try:
        from hardware_isolation import restore_scope

        auth["_exclusive_state"] = {
            "ok": True,
            "hardware_scope": restore_scope(exclusive["gpu_uuids"]),
        }
        return True
    except (KeyError, OSError, ValueError):
        return False


def _v2_cancel_mount_intent(auth: dict, mount_point: str) -> None:
    """A refused mount acquired no resource; retain only completed mounts."""
    with _v2_resources_lock, _v2_attempts_lock:
        mounts = (auth.get("resources") or {}).get("nfs_mounts") or []
        if mount_point in mounts:
            mounts.remove(mount_point)
            if not _v2_journal_save():
                raise OSError("Cannot persist refused mount cleanup")


def _v2_cleanup_resources(auth: dict) -> bool:
    """Release only quiescent, owned resources; retain failed cleanup for retry."""
    resources = auth.get("resources") or {}
    if not resources:
        return True
    if resources.get("host_id") != HOST_ID:
        log.error("Resource cleanup refused a journal from another host")
        return False
    state, _, label = _v2_container_state(auth["job_id"], auth["container_name"])
    if state != "missing" and not (state == "exited" and label == auth["attempt_id"]):
        return False
    if not _v2_restore_resource_lock(auth):
        return False
    with _v2_resources_lock:
        with _v2_attempts_lock:
            others = [
                a.get("resources") or {}
                for a in [*_v2_attempts.values(), *_v2_cleanup_pending.values()]
                if not _v2_same_authority(a, auth)
            ]
        try:
            for kind, operation in [
                ("nfs_mounts", _unmount_nfs),
                ("encrypted_volumes", detach_encrypted_volume),
                ("workspaces", destroy_encrypted_volume),
            ]:
                for value in list(resources.get(kind) or []):
                    shared = any(value in other.get(kind, []) for other in others)
                    if shared or operation(value) is not False:
                        with _v2_attempts_lock:
                            resources[kind].remove(value)
                            if not _v2_journal_save():
                                return False
            if any(resources.get(k) for k in ["nfs_mounts", "encrypted_volumes", "workspaces"]):
                return False
            if resources.get("exclusive"):
                scope = (auth.get("_exclusive_state") or {}).get("hardware_scope")
                if scope is not None:
                    from hardware_isolation import release_scope

                    release_scope(scope)
                with _v2_attempts_lock:
                    resources.pop("exclusive", None)
            with _v2_attempts_lock:
                auth["resources"] = {}
                _v2_cleanup_pending.pop(auth["attempt_id"], None)
                return _v2_journal_save()
        except Exception as exc:
            log.warning("Resource cleanup retained for attempt %s: %s", auth["attempt_id"], exc)
            return False


def _v2_retry_resource_cleanup(*, background: bool = False) -> None:
    with _v2_attempts_lock:
        pending = list(_v2_cleanup_pending.values())
    if background:
        if not pending or not _v2_cleanup_sweep_lock.acquire(blocking=False):
            return

        def sweep():
            try:
                for auth in pending:
                    _v2_cleanup_resources(auth)
            finally:
                _v2_cleanup_sweep_lock.release()

        try:
            threading.Thread(target=sweep, name="v2-resource-cleanup", daemon=True).start()
        except RuntimeError:
            _v2_cleanup_sweep_lock.release()
        return
    for auth in pending:
        _v2_cleanup_resources(auth)


def _v2_journal_save() -> bool:
    """Persist attempt authority and replayable command results atomically."""
    with _v2_attempts_lock:
        if not _v2_journal_loaded and not _v2_restore_journal():
            log.error("v2 journal unreadable; refusing to overwrite its recovery records")
            return False
        cutoff = time.time() - _V2_COMMAND_RESULT_RETENTION_SEC
        expired = [
            command_id
            for command_id, record in _v2_completed_commands.items()
            if float(record.get("completed_at") or 0) < cutoff
        ]
        for command_id in expired:
            _v2_completed_commands.pop(command_id, None)
        snapshot = {
            job_id: {
                "lease_id": a["lease_id"],
                "job_id": a["job_id"],
                "attempt_id": a["attempt_id"],
                "fencing_token": a["fencing_token"],
                "renewal_ttl_sec": a.get("renewal_ttl_sec", 300),
                **(
                    {"last_renewed_at": a["last_renewed_at"]}
                    if type(a.get("last_renewed_at")) in (int, float)
                    else {}
                ),
                "container_name": a.get("container_name")
                or _v2_container_name(a["job_id"], a["attempt_id"]),
                "spec_hash": a.get("spec_hash"),
                "gpu_device_uuids": a.get("gpu_device_uuids"),
                "interactive": bool(a.get("interactive", False)),
                # Absent on records from older agents: unknown, not False.
                **(
                    {"container_started": bool(a["container_started"])}
                    if "container_started" in a
                    else {}
                ),
                "running_report_pending": bool(a.get("running_report_pending", False)),
                **(
                    {
                        "running_report_metadata": {
                            k: v
                            for k, v in a["running_report_metadata"].items()
                            if k in _V2_RUNNING_METADATA
                        }
                    }
                    if isinstance(a.get("running_report_metadata"), dict)
                    else {}
                ),
                "pending_runtime_reports": dict(a.get("pending_runtime_reports") or {}),
                **(
                    {"automatic_resume": _resume_record(a["automatic_resume"])}
                    if _resume_record(a.get("automatic_resume"))
                    else {}
                ),
                # The shared-GPU lease it holds, so a restart adopts it as it was.
                **(
                    {"gpu_share": dict(a["gpu_share"])}
                    if isinstance(a.get("gpu_share"), dict)
                    else {}
                ),
                **(
                    {"serverless_health": dict(a["serverless_health"])}
                    if isinstance(a.get("serverless_health"), dict)
                    else {}
                ),
                **(
                    {"auto_launch_token": a["auto_launch_token"]}
                    if a.get("auto_launch_token")
                    else {}
                ),
                **({"resources": a["resources"]} if a.get("resources") else {}),
                **(
                    {"pending_terminal_report": a["pending_terminal_report"]}
                    if a.get("pending_terminal_report")
                    else {}
                ),
                **(
                    {"pending_start_failure": a["pending_start_failure"]}
                    if a.get("pending_start_failure")
                    else {}
                ),
                **(
                    {"pending_command": dict(a["pending_command"])}
                    if isinstance(a.get("pending_command"), dict)
                    else {}
                ),
            }
            for job_id, a in _v2_attempts.items()
        }
        snapshot[_V2_COMPLETED_COMMANDS_KEY] = {
            command_id: dict(record) for command_id, record in _v2_completed_commands.items()
        }
        if _v2_cleanup_pending:
            snapshot[_V2_CLEANUP_KEY] = {
                attempt_id: {
                    key: auth.get(key)
                    for key in (
                        "job_id",
                        "attempt_id",
                        "lease_id",
                        "fencing_token",
                        "container_name",
                        "resources",
                    )
                }
                for attempt_id, auth in _v2_cleanup_pending.items()
            }
        if _v2_pending_fence_kills:
            snapshot[_V2_FENCE_KILLS_KEY] = {
                name: dict(entry) for name, entry in _v2_pending_fence_kills.items()
            }
        temporary = None
        try:
            import tempfile

            directory = os.path.dirname(os.path.abspath(_V2_JOURNAL_PATH))
            os.makedirs(directory, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=".v2-journal-", dir=directory)
            with os.fdopen(fd, "w") as output:
                json.dump(snapshot, output)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, _V2_JOURNAL_PATH)
            temporary = None
            directory_fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
            return True
        except OSError as exc:
            log.warning("v2 journal save failed (%s) — durable acknowledgement unavailable", exc)
            return False
        finally:
            if temporary is not None:
                with suppress(OSError):
                    os.unlink(temporary)


def _v2_journal_load() -> dict:
    """Read the journal; return its attempt records and merge its side tables.

    Entries already in memory win: they were journaled after this file was
    read, or their save failed and memory is the only remaining copy.
    """
    global _v2_journal_loaded, _v2_journal_mtime
    with _v2_attempts_lock:
        try:
            with open(_V2_JOURNAL_PATH) as fh:
                mtime = os.fstat(fh.fileno()).st_mtime
                data = json.load(fh)
        except FileNotFoundError:
            _v2_journal_loaded = True
            return {}
        except ValueError:
            log.error("v2 journal is not valid JSON; its records cannot be recovered")
            _v2_journal_loaded = True
            return {}
        except OSError as exc:
            log.error("v2 journal unreadable (%s); recovery records retained on disk", exc)
            return {}
        _v2_journal_loaded = True
        _v2_journal_mtime = mtime
        if not isinstance(data, dict):
            return {}
        raw_completed = data.pop(_V2_COMPLETED_COMMANDS_KEY, {})
        raw_cleanup = data.pop(_V2_CLEANUP_KEY, {})
        raw_kills = data.pop(_V2_FENCE_KILLS_KEY, {})
        if isinstance(raw_kills, dict):
            for name, entry in raw_kills.items():
                if isinstance(entry, dict) and entry.get("container_name") == name:
                    _v2_pending_fence_kills.setdefault(str(name), dict(entry))
        if isinstance(raw_cleanup, dict):
            for attempt_id, record in raw_cleanup.items():
                if isinstance(record, dict):
                    _v2_cleanup_pending.setdefault(str(attempt_id), dict(record))
        if isinstance(raw_completed, dict):
            for command_id, record in raw_completed.items():
                if isinstance(record, dict):
                    _v2_completed_commands.setdefault(str(command_id), dict(record))
        return data


def _v2_wall_time(value, fallback: float) -> float:
    """A journaled wall-clock time, never later than now (clocks move)."""
    if type(value) in (int, float) and value == value and abs(value) != float("inf"):
        return min(float(value), time.time())
    return fallback


def _v2_auth_from_record(rec: dict, journal_mtime: float) -> dict:
    """Rebuild one journaled authority; raises KeyError/TypeError/ValueError."""
    ttl = int(rec.get("renewal_ttl_sec", 300))
    # A journal written before renewals were recorded: the previous agent
    # renewed every max(10, ttl // 3) s (each request up to 10 s) until it
    # stopped, and it saved this file at or before that moment.
    fallback = min(journal_mtime or time.time(), time.time()) - (max(10, ttl // 3) + 10)
    auth = {
        "lease_id": str(rec["lease_id"]),
        "job_id": str(rec["job_id"]),
        "attempt_id": str(rec["attempt_id"]),
        "fencing_token": int(rec["fencing_token"]),
        "renewal_ttl_sec": ttl,
        "last_renewed_at": _v2_wall_time(rec.get("last_renewed_at"), fallback),
        "container_name": str(
            rec.get("container_name")
            or _v2_container_name(str(rec["job_id"]), str(rec["attempt_id"]))
        ),
        "spec_hash": rec.get("spec_hash"),
        "gpu_device_uuids": rec.get("gpu_device_uuids"),
        "interactive": bool(rec.get("interactive", False)),
        "running_report_pending": bool(rec.get("running_report_pending", False)),
        "pending_runtime_reports": dict(rec.get("pending_runtime_reports") or {}),
        **({"gpu_share": dict(rec["gpu_share"])} if isinstance(rec.get("gpu_share"), dict) else {}),
        **({"auto_launch_token": rec["auto_launch_token"]} if rec.get("auto_launch_token") else {}),
        "resources": dict(rec.get("resources") or {}),
        "stop": threading.Event(),
    }
    if isinstance(rec.get("pending_command"), dict):
        auth["pending_command"] = dict(rec["pending_command"])
    if isinstance(rec.get("pending_terminal_report"), dict):
        auth["pending_terminal_report"] = dict(rec["pending_terminal_report"])
    if isinstance(rec.get("pending_start_failure"), str) and rec["pending_start_failure"]:
        auth["pending_start_failure"] = rec["pending_start_failure"]
    if type(rec.get("container_started")) is bool:
        auth["container_started"] = rec["container_started"]
    resume = _resume_record(rec.get("automatic_resume"))
    if resume:
        auth["automatic_resume"] = resume
    metadata = rec.get("running_report_metadata")
    if isinstance(metadata, dict):
        auth["running_report_metadata"] = {
            k: v
            for k, v in metadata.items()
            if k in _V2_RUNNING_METADATA and type(v) in (str, int, bool)
        }
    health = rec.get("serverless_health")
    if isinstance(health, dict):
        auth["serverless_health"] = {
            "port": int(health["port"]),
            "path": str(health["path"]),
            "deadline": float(health["deadline"]),
        }
    return auth


def _v2_restore_journal() -> bool:
    """Install the on-disk journal in memory once, before anything rewrites it.

    Restored attempts await adoption (which needs the negotiated protocol and
    an exact renewal); until then they are preserved by every save and held
    to their local lease deadline by ``_v2_local_recovery_loop``.
    """
    with _v2_attempts_lock:
        if _v2_journal_loaded:
            return True
        records = _v2_journal_load()
        if not _v2_journal_loaded:
            return False
        for job_id, rec in records.items():
            try:
                auth = _v2_auth_from_record(rec, _v2_journal_mtime)
            except (KeyError, TypeError, ValueError):
                continue
            if job_id not in _v2_attempts:
                auth["_awaiting_adoption"] = True
                _v2_attempts[job_id] = auth
        return True


def _v2_may_hold_container(auth: dict) -> bool:
    """False only where the journal proves no container was ever launched."""
    return not auth.get("pending_start_failure") and auth.get("container_started") is not False


def _v2_local_recovery_loop() -> None:
    """Hold restored survivors to their lease deadline while unadopted.

    Before protocol negotiation (an API outage at startup) nothing renews a
    restored attempt, yet the server expires its lease ``ttl + 30 s`` after
    the last renewal and requeues the job elsewhere. A container this host
    could not renew in time is fence-stopped through the durable kill path,
    exactly as the renewal loop would have done, so the work never runs twice.
    """
    try:
        while not _shutdown.is_set():
            now = time.time()
            expired = []
            with _v2_attempts_lock:
                waiting = [
                    a
                    for a in _v2_attempts.values()
                    if a.get("_awaiting_adoption") and _v2_may_hold_container(a)
                ]
                for auth in waiting:
                    if now >= _v2_local_deadline(auth):
                        auth.pop("_awaiting_adoption", None)  # adoption may no longer take it
                        expired.append(auth)
                kills_pending = bool(_v2_pending_fence_kills)
            for auth in expired:
                container_name = auth.get("container_name")
                _v2_forget_attempt(auth["job_id"], auth)
                _v2_stop_container(
                    auth["job_id"],
                    "lease renewal deadline passed before adoption",
                    container_name,
                    auth["attempt_id"],
                )
            if kills_pending:
                _v2_retry_fence_kills()
            remaining = [a for a in waiting if a not in expired]
            if not remaining and not _v2_pending_fence_kills:
                return
            next_deadline = min((_v2_local_deadline(a) for a in remaining), default=now + 5)
            _shutdown.wait(min(5.0, max(0.1, next_deadline - time.time())))
    finally:
        _v2_local_recovery_lock.release()


def _v2_start_local_recovery() -> None:
    """Load the journal at startup, independent of API reachability."""
    if not _v2_restore_journal():
        log.error("v2 journal unreadable at startup; journaled work cannot be fenced locally")
        return
    if not _v2_local_recovery_lock.acquire(blocking=False):
        return
    try:
        threading.Thread(
            target=_v2_local_recovery_loop, name="v2-local-recovery", daemon=True
        ).start()
    except RuntimeError:
        _v2_local_recovery_lock.release()


def _v2_mark_command_complete(command_id: str, result: dict, *, strict: bool = False) -> bool:
    """Publish a replayable result only after its serialized save is durable."""
    with _v2_attempts_lock:
        previous = _v2_completed_commands.get(command_id)
        _v2_completed_commands[command_id] = {
            "result": dict(result),
            "completed_at": time.time(),
        }
        if _v2_journal_save():
            return True
        if previous is None:
            _v2_completed_commands.pop(command_id, None)
        else:
            _v2_completed_commands[command_id] = previous
        if strict:
            raise OSError("Worker command result journal is unavailable")
        return False


def _v2_record_and_ack(
    command_id: str, result: dict, *, retryable_on_journal_error: bool = True
) -> bool:
    try:
        _v2_mark_command_complete(command_id, result, strict=True)
    except OSError:
        v2_nack_command(command_id, "journal_unavailable", retryable=retryable_on_journal_error)
        return False
    v2_ack_command(command_id, result)
    return True


def _v2_completed_command_result(command_id: str) -> dict | None:
    with _v2_attempts_lock:
        record = _v2_completed_commands.get(command_id)
        if not record:
            return None
        result = record.get("result")
        return dict(result) if isinstance(result, dict) else {}


def _v2_same_authority(left: dict, right: dict) -> bool:
    return all(
        left.get(k) == right.get(k) for k in ("job_id", "attempt_id", "fencing_token", "lease_id")
    )


def _v2_forget_attempt(
    job_id: str, expected_auth: dict | None = None, *, replacement: dict | None = None
) -> bool:
    """Drop a job's local authority (optionally installing ``replacement`` in
    the same step); owned resources move to cleanup-pending. True if done."""
    with _v2_attempts_lock:
        if expected_auth is not None and not _v2_same_authority(
            _v2_attempts.get(job_id) or {}, expected_auth
        ):
            return False
        auth = _v2_attempts.pop(job_id, None)
        if replacement is not None:
            _v2_attempts[job_id] = replacement
        if auth is not None and auth.get("resources"):
            _v2_cleanup_pending[auth["attempt_id"]] = auth
    if auth is not None:
        auth["stop"].set()
        if replacement is None and _gpu_broker is not None:
            _gpu_broker.release_job(job_id)
        forwarder = auth.pop("_log_forwarder", None)
        if forwarder is not None:
            with suppress(Exception):
                forwarder.stop()
        with _active_lock:
            if job_id in _adopted_containers and _active_containers.get(job_id) == auth.get(
                "container_name"
            ):
                _active_containers.pop(job_id, None)
                _adopted_containers.discard(job_id)
        _v2_journal_save()
    return True


def _v2_register_attempt(auth: dict) -> bool:
    """Make a freshly claimed attempt its job's local authority.

    A successful claim proves this attempt is the job's current one, so any
    other local record of the job is older. Overwriting it lost that record's
    resources (mounts, LUKS volumes, the exclusive lock, paused GPU tenants)
    from the journal, and its renewal loop then exited on the next wake
    without stopping its container. It is retired into cleanup-pending
    instead and its container fence-stopped. A record holding a higher fence
    means this claim was itself overtaken; False then.
    """
    job_id = auth["job_id"]
    while True:
        with _v2_attempts_lock:
            previous = _v2_attempts.get(job_id)
            if previous is None or previous is auth or _v2_same_authority(previous, auth):
                _v2_attempts[job_id] = auth
                return True
            if int(previous.get("fencing_token") or 0) >= int(auth["fencing_token"]):
                return False
        container_name = previous.get("container_name")
        if _v2_forget_attempt(job_id, previous, replacement=auth):
            log.warning(
                "attempt %s for job %s superseded by attempt %s",
                str(previous.get("attempt_id"))[:8],
                job_id,
                auth["attempt_id"][:8],
            )
            _v2_stop_container(
                job_id, "superseded by a newer attempt", container_name, previous["attempt_id"]
            )
            _v2_retry_resource_cleanup(background=True)
            return True


def _v2_container_state(job_id: str, container_name: str | None = None) -> tuple[str, int, str]:
    """Return state, exit code, and attempt label for one owned container.

    state is 'running', 'exited', 'missing', or 'unknown' on inspect failure.
    """
    container_name = container_name or f"xcl-{job_id}"
    try:
        inspect = subprocess.run(
            [
                "docker",
                "inspect",
                "-f",
                "{{.State.Status}} {{.State.ExitCode}} "
                '{{index .Config.Labels "ai.xcelsior.attempt_id"}}',
                container_name,
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return ("unknown", -1, "")
    if inspect.returncode != 0:
        missing = "no such object" in (inspect.stderr or "").lower()
        return ("missing" if missing else "unknown", -1, "")
    parts = (inspect.stdout or "").strip().split()
    if len(parts) < 2 or parts[0] not in ("running", "exited", "created", "restarting", "paused"):
        return ("unknown", -1, "")
    running = parts[0] != "exited"
    try:
        exit_code = int(parts[1]) if len(parts) > 1 else -1
    except ValueError:
        return ("unknown", -1, "")
    label = parts[2] if len(parts) > 2 else ""
    return ("running" if running else "exited", exit_code, label)


def _v2_track_adopted(auth: dict, *, confirmed: bool = True) -> None:
    """Keep restart survivors visible to heartbeat, warmers and benchmarks."""
    with _active_lock:
        _active_containers[auth["job_id"]] = auth["container_name"]
        _adopted_containers.add(auth["job_id"])
    if confirmed and auth.get("_log_forwarder") is None:
        try:
            forwarder = LogForwarder(auth["job_id"], auth["container_name"])
            forwarder.start()
            auth["_log_forwarder"] = forwarder
        except Exception as exc:
            log.warning("Log forwarding could not resume for job %s: %s", auth["job_id"], exc)


def _v2_pending_adoption_loop(auth: dict) -> None:
    """Bound restart uncertainty; adopt only after an exact renew succeeds.

    The bound is the earlier of one lease window from now and the journaled
    lease itself: the server counts from the last renewal, not from this
    restart, so a fresh full TTL here could outlive the lease and overlap a
    requeued run elsewhere.
    """
    job_id = str(auth["job_id"])
    grace_deadline = time.time() + _v2_renewal_ttl(auth)
    stop: threading.Event = auth["stop"]
    while not stop.is_set() and not _shutdown.is_set():
        code, _body = _v2_renew(auth)
        deadline = min(grace_deadline, _v2_local_deadline(auth))
        if stop.is_set():
            return
        if code == 200 and _v2_restore_resource_lock(auth):
            state, _exit_code, label = _v2_container_state(job_id, auth["container_name"])
            if state == "running" and label == auth["attempt_id"]:
                _v2_track_adopted(auth)
            threading.Thread(
                target=_v2_renewal_loop,
                args=(auth,),
                name=f"v2-renew-{job_id[:8]}",
                daemon=True,
            ).start()
            _v2_start_exit_monitor(auth)
            log.info(
                "adoption confirmed after retry: attempt %s job %s",
                auth["attempt_id"][:8],
                job_id,
            )
            return
        if code == 409 or time.time() >= deadline:
            reason = (
                "adoption renewal rejected"
                if code == 409
                else "adoption confirmation grace expired"
            )
            container_name = auth.get("container_name")
            _v2_forget_attempt(job_id, auth)
            _v2_stop_container(
                job_id,
                reason,
                container_name,
                str(auth["attempt_id"]),
            )
            return
        stop.wait(min(10.0, max(0.1, deadline - time.time())))


def _v2_settle_aborted_start(auth: dict) -> str:
    """Release an exact claimed attempt that this agent never started."""
    with _v2_attempts_lock:
        if _v2_attempts.get(auth["job_id"]) is not auth:
            return "fenced"
    outcome = v2_report_attempt_status(
        auth,
        "failed",
        auth["pending_start_failure"],
        {"note": "lease claimed; container execution never started"},
    )
    if outcome != "error":
        _v2_forget_attempt(auth["job_id"], auth)
    return outcome


def _v2_retry_aborted_start(auth: dict) -> None:
    while not _shutdown.is_set():
        if _v2_settle_aborted_start(auth) != "error":
            return
        # A temporarily unwritable journal may become available again.
        _v2_journal_save()
        _shutdown.wait(5)


def _v2_abort_claimed_start(auth: dict, reason: str) -> None:
    """Persist no-execution evidence before NACK; retry settlement after outages."""
    auth["pending_start_failure"] = reason
    auth["stop"].set()
    with _v2_attempts_lock:
        current = _v2_attempts.get(auth["job_id"])
        if current is not None and not _v2_same_authority(current, auth):
            return
        _v2_attempts[auth["job_id"]] = auth
    if not _v2_journal_save():
        log.error("Could not persist aborted start for job %s", auth["job_id"])
    if _v2_settle_aborted_start(auth) == "error":
        threading.Thread(
            target=_v2_retry_aborted_start,
            args=(auth,),
            name=f"v2-abort-{auth['job_id'][:8]}",
            daemon=True,
        ).start()


def v2_adopt_attempts() -> int:
    """§11.6 restart adoption: re-arm authority for surviving containers.

    For each journaled attempt: a running container whose attempt label
    matches gets its renewal loop restarted (one immediate renewal
    verifies authority; a definitive rejection kills it). An exited
    container gets its terminal status reported. A missing or
    mismatched-label container just drops the record — never kill a
    container we cannot prove is ours.
    """
    if not _v2_enabled:
        return 0
    candidates: dict = {}
    for job_id, rec in _v2_journal_load().items():
        try:
            candidates[job_id] = _v2_auth_from_record(rec, _v2_journal_mtime)
        except (KeyError, TypeError, ValueError):
            continue
    with _v2_attempts_lock:
        for job_id, restored in _v2_attempts.items():
            if restored.get("_awaiting_adoption"):
                candidates.setdefault(job_id, restored)
    adopted = 0
    for job_id, auth in candidates.items():
        with _v2_attempts_lock:
            current = _v2_attempts.get(job_id)
            if current is not None:
                # The record restored at startup is the one the local deadline
                # loop watches; adopt that object. Anything else in memory is a
                # live authority (or one the deadline already settled).
                if not (
                    _v2_same_authority(current, auth) and current.pop("_awaiting_adoption", False)
                ):
                    continue
                auth = current
            _v2_attempts[job_id] = auth
        if _resume_take_over(job_id, auth):
            continue  # a paused job: restored then adopted, or its run ended
        if _v2_adopt_one(job_id, auth):
            adopted += 1
    _v2_retry_resource_cleanup()
    _v2_retry_fence_kills()
    _v2_journal_save()
    return adopted


def _v2_adopt_one(job_id: str, auth: dict) -> bool:
    """Settle one journaled attempt at restart. True when its running container
    was adopted (renewal loop and exit monitor started)."""
    adopted = False
    if auth.get("pending_start_failure"):
        # No container was launched. Retry the journaled failure directly;
        # neither Docker discovery nor a renewed execution grant is needed.
        _v2_abort_claimed_start(auth, auth["pending_start_failure"])
        return False
    state, exit_code, label = _v2_container_state(job_id, auth["container_name"])
    if (
        auth.get("container_started") is False
        and state in ("missing", "unknown")
        and not auth.get("pending_terminal_report")
        and not isinstance(auth.get("pending_command"), dict)
    ):
        # The previous process died during setup (typically an image
        # pull): the journal proves `docker run` was never reached, so the
        # name cannot exist. A terminal report would fail the user's
        # launch for an agent restart. Instead stop renewing and release
        # local resources; the server expires the lease (ttl + 30 s after
        # the last renewal) and requeues the job with a new attempt.
        log.warning(
            "adoption: attempt %s for job %s never started a container; "
            "leaving its lease to expire so the job is requeued",
            auth["attempt_id"][:8],
            job_id,
        )
        _v2_forget_attempt(job_id, auth)
        return False
    if state == "unknown":
        # A Docker timeout/daemon error is not evidence of workload loss.
        # Seek exact lease authority within the existing bounded grace;
        # the exit monitor will retry inspection after renewal succeeds.
        with _v2_attempts_lock:
            _v2_attempts[job_id] = auth
        threading.Thread(
            target=_v2_pending_adoption_loop,
            args=(auth,),
            name=f"v2-adopt-{job_id[:8]}",
            daemon=True,
        ).start()
        return False
    if state != "missing" and label != auth["attempt_id"]:
        log.warning(
            "adoption: container for job %s belongs to attempt %s "
            "(journal has %s) — dropping record",
            job_id,
            label[:8],
            auth["attempt_id"][:8],
        )
        _v2_forget_attempt(job_id, auth)
        return False
    if state == "running":
        code, _body = _v2_renew(auth)
        if code == 409:
            _v2_forget_attempt(job_id, auth)
            _v2_stop_container(
                job_id,
                "adoption renewal rejected",
                auth["container_name"],
                auth["attempt_id"],
            )
            return False
        with _v2_attempts_lock:
            _v2_attempts[job_id] = auth
        ready = code == 200 and _v2_restore_resource_lock(auth)
        _v2_track_adopted(auth, confirmed=ready)
        if ready:
            threading.Thread(
                target=_v2_renewal_loop,
                args=(auth,),
                name=f"v2-renew-{job_id[:8]}",
                daemon=True,
            ).start()
            _v2_start_exit_monitor(auth)
            adopted = True
            log.info(
                "adopted running attempt %s for job %s (fence=%s)",
                auth["attempt_id"][:8],
                job_id,
                auth["fencing_token"],
            )
        else:
            # Transport/server uncertainty is not confirmation. Keep the
            # labeled container only for one bounded lease window while a
            # dedicated retry loop seeks exact authority.
            threading.Thread(
                target=_v2_pending_adoption_loop,
                args=(auth,),
                name=f"v2-adopt-{job_id[:8]}",
                daemon=True,
            ).start()
    elif state == "exited":
        with _v2_attempts_lock:
            _v2_attempts[job_id] = auth
        pending = auth.get("pending_command")
        terminal = auth.get("pending_terminal_report") or {}
        outcome = (
            str(pending.get("terminal_status"))
            if isinstance(pending, dict) and pending.get("terminal_status")
            else terminal.get("status") or _V2_STATUS_MAP[_v2_exit_status(auth, exit_code)]
        )
        report_outcome = v2_report_attempt_status(
            auth,
            outcome,
            terminal.get("failure_code") or (None if outcome != "failed" else "container_exited"),
            {"exit_code": exit_code} if exit_code >= 0 else None,
        )
        if report_outcome == "ok" and isinstance(pending, dict):
            command_id = str(pending.get("command_id") or "")
            result = pending.get("result")
            if command_id and isinstance(result, dict):
                _v2_record_and_ack(command_id, result)
        if report_outcome == "error":
            # Retain the terminal intent so the next redelivery/restart
            # retries the fenced report instead of misclassifying a
            # deliberately stopped container as a successful workload.
            with _v2_attempts_lock:
                _v2_attempts[job_id] = auth
            _v2_start_exit_monitor(auth)
        else:
            _v2_forget_attempt(job_id, auth)
            _v2_cleanup_exited(auth)
        log.info(
            "adoption: job %s container exited (%d) — reported %s",
            job_id,
            exit_code,
            outcome,
        )
    else:
        terminal = auth.get("pending_terminal_report") or {}
        report_outcome = v2_report_attempt_status(
            auth,
            terminal.get("status") or "failed",
            terminal.get("failure_code") if terminal else "container_missing",
            {
                "note": "agent restarted; container not found",
                **(
                    {"exit_code": terminal["exit_code"]}
                    if type(terminal.get("exit_code")) is int and 0 <= terminal["exit_code"] < 2**31
                    else {}
                ),
            },
        )
        if report_outcome == "error":
            with _v2_attempts_lock:
                _v2_attempts[job_id] = auth
            if terminal:
                _v2_start_exit_monitor(auth)
        else:
            _v2_forget_attempt(job_id, auth)
    return adopted


def _v2_renewal_loop(auth: dict) -> None:
    """Renew the lease; any definitive rejection or expiry stops the job.

    Disconnected grace: transport errors are tolerated until the local
    deadline (last successful renewal + TTL - margin) — past that the worker
    must assume it has been fenced out (§11.5). The loop wakes for the
    deadline itself rather than only every ``interval``: waiting for the next
    regular renewal could overshoot the server's expiry by a whole interval.
    """
    job_id = auth["job_id"]
    interval = max(10, _v2_renewal_ttl(auth) // 3)
    stop: threading.Event = auth["stop"]
    _v2_local_deadline(auth)  # a window without a recorded renewal starts now
    while not stop.wait(min(interval, max(0.1, _v2_local_deadline(auth) - time.time()))):
        code, body = _v2_renew(auth)
        if stop.is_set():
            return  # Exit reporting now owns completion and journal cleanup.
        if code == 200:
            _v2_retry_runtime_reports(auth)
            continue
        if code == 409:
            container_name = auth.get("container_name")
            _v2_forget_attempt(job_id, auth)
            _v2_stop_container(
                job_id,
                "lease renewal rejected",
                container_name,
                auth["attempt_id"],
            )
            return
        # Transport / server error: keep the container while inside the
        # authority window, but no further.
        if time.time() >= _v2_local_deadline(auth):
            container_name = auth.get("container_name")
            _v2_forget_attempt(job_id, auth)
            _v2_stop_container(
                job_id,
                "renewal window expired while disconnected",
                container_name,
                auth["attempt_id"],
            )
            return


_V2_STATUS_MAP = {
    "starting": "starting",
    "running": "running",
    "completed": "succeeded",
    "failed": "failed",
    "stopped": "stopped",
    "terminated": "failed",
}


def _v2_on_job_status(
    job_id: str,
    status: str,
    error_message: str | None = None,
    policy_reason: str | None = None,
    expected_auth: dict | None = None,
    runtime_metadata: dict | None = None,
    observed_exit_code: int | None = None,
) -> str:
    """Report through fenced authority and forget it only after resolution.

    The server settles allocations and the placement lease atomically with
    a terminal report. A rejected fence stops only this attempt's container.
    """
    v2_status = _V2_STATUS_MAP.get(status)
    if v2_status is None:
        return "unsupported"
    with _v2_attempts_lock:
        auth = _v2_attempts.get(job_id)
    if expected_auth is not None and not _v2_same_authority(auth or {}, expected_auth):
        return "fenced"
    if auth is None:
        return "not_v2"
    failure_code = (policy_reason or "container_failed") if v2_status == "failed" else None
    detail = {"error": error_message[:300]} if (error_message and failure_code) else None
    if type(observed_exit_code) is int and 0 <= observed_exit_code < 2**31:
        detail = {**(detail or {}), "exit_code": observed_exit_code}
    outcome = (
        v2_report_attempt_status(
            auth, v2_status, failure_code, detail, runtime_metadata=runtime_metadata
        )
        if runtime_metadata
        else v2_report_attempt_status(auth, v2_status, failure_code, detail)
    )
    if outcome == "fenced":
        container_name = auth.get("container_name")
        _v2_forget_attempt(job_id, auth)
        _v2_stop_container(job_id, "status report fenced", container_name, auth["attempt_id"])
        return outcome
    if outcome == "ok" and v2_status in ("succeeded", "failed", "stopped"):
        _v2_forget_attempt(job_id, auth)
    elif outcome == "error" and v2_status in ("succeeded", "failed", "stopped"):
        with _v2_attempts_lock:
            if _v2_attempts.get(job_id) is auth:
                auth["pending_terminal_report"] = {
                    "status": v2_status,
                    "failure_code": failure_code,
                    **(
                        {"exit_code": observed_exit_code}
                        if type(observed_exit_code) is int and 0 <= observed_exit_code < 2**31
                        else {}
                    ),
                }
                _v2_journal_save()
        _v2_start_exit_monitor(auth)
    return outcome


def compute_spec_hash(spec: dict) -> str:
    """Worker-side canonical spec hash — the tamper check at start_attempt.

    Kept as an *independent* implementation of the control-plane's
    ``canonical_spec_hash`` (the worker deliberately recomputes rather than
    trusting the control plane), but extracted into a function so a drift
    guard (Track B B2.2) can assert the two agree byte-for-byte. Any change
    to either side without the other fails that test.
    """
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def handle_start_attempt(cmd: dict) -> None:
    """Run one start_attempt delivery unless this process already is.

    A command redelivered while its first delivery is still between lease
    claim and ACK must not claim again: the API replays a same-session claim,
    so a second handler would start a second container for one attempt. The
    running handler owns the ACK or NACK.
    """
    args = cmd.get("args") or {}
    attempt_id = str(cmd.get("attempt_id") or args.get("attempt_id") or "")
    with _v2_attempts_lock:
        # The benchmark runs `--gpus all` for minutes; a tenant container
        # started beside it would share every GPU it was granted.
        benchmarking = _reverify_running.is_set()
        duplicate = bool(attempt_id) and attempt_id in _v2_starts_in_progress
        if attempt_id and not duplicate and not benchmarking:
            _v2_starts_in_progress.add(attempt_id)
    if duplicate:
        log.warning(
            "start_attempt redelivered while attempt %s is starting; ignoring", attempt_id[:8]
        )
        return
    if benchmarking:
        log.info("start_attempt %s deferred: host benchmark in progress", attempt_id[:8])
        v2_nack_command(str(cmd.get("command_id") or ""), "host_benchmarking", retryable=True)
        return
    try:
        _handle_start_attempt(cmd)
    finally:
        with _v2_attempts_lock:
            _v2_starts_in_progress.discard(attempt_id)


def _handle_start_attempt(cmd: dict) -> None:
    """Execute one fenced start_attempt command (thread body).

    Order is the whole point: lease claim FIRST (abort on rejection —
    the container is never started without authority), then ACK the
    command (execution has begun; the job itself outlives any command
    claim TTL), then the existing run_job machinery with the v1 status
    funnel mirroring every transition onto the fenced attempt.
    """
    command_id = str(cmd.get("command_id"))
    args = cmd.get("args") or {}
    job_id = str(cmd.get("job_id") or args.get("job_id") or "")
    auth = {
        "lease_id": str(args.get("lease_id") or ""),
        "job_id": job_id,
        "attempt_id": str(cmd.get("attempt_id") or args.get("attempt_id") or ""),
        "fencing_token": int(cmd.get("fencing_token") or args.get("fencing_token") or 0),
        "spec_hash": cmd.get("spec_hash") or args.get("spec_hash"),
        "stop": threading.Event(),
    }
    if not (job_id and auth["lease_id"] and auth["attempt_id"] and auth["fencing_token"]):
        v2_nack_command(
            command_id, "malformed_start_attempt", {"args_keys": sorted(args)}, retryable=False
        )
        return

    spec = args.get("spec")
    expected_spec_hash = str(auth.get("spec_hash") or "")
    if not isinstance(spec, dict) or not expected_spec_hash:
        v2_nack_command(
            command_id,
            "malformed_start_attempt",
            {"missing": "spec_or_spec_hash"},
            retryable=False,
        )
        return
    actual_spec_hash = compute_spec_hash(spec)
    if not secrets.compare_digest(actual_spec_hash, expected_spec_hash):
        v2_nack_command(
            command_id,
            "spec_hash_mismatch",
            {"expected": expected_spec_hash, "actual": actual_spec_hash},
            retryable=False,
        )
        return

    with _v2_attempts_lock:
        previous = _v2_attempts.get(job_id)
    if previous and _v2_same_authority(previous, auth) and previous.get("pending_start_failure"):
        reason = previous["pending_start_failure"]
        _v2_abort_claimed_start(previous, reason)
        v2_nack_command(command_id, reason, retryable=False)
        return

    # §11.2 hard gate — no grant, no container. Non-retryable: the offer
    # is single-shot; the lease-expiry sweep requeues with a new fence.
    grant = v2_claim_lease_fenced(auth)
    if grant is None:
        v2_nack_command(command_id, "lease_claim_rejected", retryable=False)
        return
    auth["renewal_ttl_sec"] = grant.get("renewal_ttl_sec") or 300
    auth.setdefault("last_renewed_at", time.time())
    auth["container_name"] = _v2_container_name(job_id, auth["attempt_id"])
    auth["interactive"] = bool(spec.get("interactive", False))
    auth["container_started"] = False
    if not _v2_register_attempt(auth):
        v2_nack_command(command_id, "lease_authority_superseded", retryable=False)
        return

    if spec.get("job_type") == "serverless_worker" and not grant.get("callback_token"):
        _v2_abort_claimed_start(auth, "callback_credential_missing")
        v2_nack_command(command_id, "callback_credential_missing", retryable=False)
        return

    devices = grant.get("gpu_device_uuids")
    count = spec.get("num_gpus", 1)
    if (
        type(count) is not int
        or not 1 <= count <= 64
        or not isinstance(devices, list)
        or len(devices) != count
        or any(
            not isinstance(u, str) or not re.fullmatch(r"GPU-[A-Za-z0-9-]{1,100}", u)
            for u in devices
        )
        or len(set(devices)) != len(devices)
    ):
        _v2_abort_claimed_start(auth, "gpu_allocation_authority_missing")
        v2_nack_command(command_id, "gpu_allocation_authority_missing", retryable=False)
        return
    if not all(gpu_is_offered(u) for u in devices):
        # The host keeps this GPU for its own work (XCELSIOR_GPU_UUIDS). The
        # server placed from an inventory that still listed it.
        _v2_abort_claimed_start(auth, "gpu_not_offered")
        v2_nack_command(command_id, "gpu_not_offered", retryable=False)
        return
    auth["gpu_device_uuids"] = list(devices)

    runtime_environment = None
    if spec.get("job_type") == "serverless_worker" and spec.get("environment"):
        runtime_environment = grant.get("runtime_environment")
        if (
            grant.get("runtime_environment_spec_hash") != expected_spec_hash
            or not isinstance(runtime_environment, dict)
            or runtime_environment.keys() != spec["environment"].keys()
            or not all(isinstance(v, str) for v in runtime_environment.values())
        ):
            _v2_abort_claimed_start(auth, "runtime_environment_missing")
            v2_nack_command(command_id, "runtime_environment_missing", retryable=False)
            return

    broker = _gpu_broker
    if broker is not None and broker.gpu_uuid in devices:
        from gpu_broker import BrokerError

        share = _gpu_share_for(spec)
        try:
            granted = broker.acquire_for_job(
                job_id,
                cls=share["class"],
                vram_mb=share.get("vram_mb"),
                exclusive=share["exclusive"],
                timeout_s=GPU_SHARE_START_WAIT_SEC,
                cancelled=auth["stop"].is_set,
            )
        except BrokerError as exc:
            log.warning("start_attempt refused on the shared GPU: %s", exc)
            _v2_abort_claimed_start(auth, "gpu_shared_busy")
            v2_nack_command(command_id, "gpu_shared_busy", retryable=False)
            return
        share["vram_mb"] = granted.vram_mb
        share["total_vram_mb"] = broker.broker.total_vram_mb
        auth["gpu_share"] = share

    if "gpu_occupancy_required" in grant:
        outside = gpu_outside_use()
        if outside is None:
            log.warning("Could not verify GPU compute occupancy before start")
            reason = "gpu_outside_use_unavailable" if grant["gpu_occupancy_required"] else ""
        else:
            held = {
                device: outside[device]
                for device in devices
                if (outside.get(device) or {}).get("processes", 0) > 0
            }
            reason = "gpu_outside_use" if held else ""
            if held:
                log.warning("start_attempt refused: %s", describe_outside_use(held))
        if reason:
            if broker is not None:
                broker.release_job(job_id)
            _v2_abort_claimed_start(auth, reason)
            v2_nack_command(command_id, reason, retryable=False)
            return

    with _v2_attempts_lock:
        registered = _v2_attempts.get(job_id) is auth
    if not registered:
        v2_nack_command(command_id, "lease_authority_lost_before_start", retryable=False)
        return
    if not _v2_journal_save():
        _v2_abort_claimed_start(auth, "journal_unavailable")
        v2_nack_command(command_id, "journal_unavailable", retryable=False)
        return
    lease_report = v2_report_attempt_status(auth, "lease_claimed")
    if lease_report == "fenced":
        _v2_forget_attempt(job_id, auth)
        v2_nack_command(command_id, "lease_authority_lost_before_start", retryable=False)
        return
    start_result = {"lease_claimed": True, "session": WORKER_SESSION_ID}
    if not _v2_record_and_ack(command_id, start_result, retryable_on_journal_error=False):
        _v2_abort_claimed_start(auth, "journal_unavailable")
        return

    threading.Thread(
        target=_v2_renewal_loop,
        args=(auth,),
        name=f"v2-renew-{job_id[:8]}",
        daemon=True,
    ).start()

    job = dict(spec)
    if runtime_environment is not None:
        job["environment"] = runtime_environment
    job.setdefault("job_id", job_id)
    job["_serverless_callback_token"] = str(grant.get("callback_token") or "")
    job["_v2_attempt_id"] = auth["attempt_id"]
    job["_v2_fencing_token"] = auth["fencing_token"]
    job["_v2_spec_hash"] = auth.get("spec_hash") or ""
    job["_v2_container_name"] = auth["container_name"]
    share = auth.get("gpu_share") or {}
    if not share.get("exclusive", True) and share.get("vram_mb") and share.get("total_vram_mb"):
        # The engine's budget, as a share of the card, so it stays inside its lease.
        job["_gpu_memory_utilization"] = round(
            int(share["vram_mb"]) / int(share["total_vram_mb"]), 3
        )
    restore = grant.get("restore_disk")
    if restore is not None and spec.get("job_type") != "serverless_worker":
        # The instance holds the disk a stopped run stored: this run starts
        # from it. run_job pulls it with this config (and removes it).
        prepared = _prepare_disk_restore(restore) if isinstance(restore, dict) else None
        if prepared is None:
            # The run never starts, so the instance stays stopped with its disk.
            _v2_on_job_status(
                job_id,
                "failed",
                error_message="this host could not restore the instance's stored disk",
                policy_reason="disk_restore_failed",
                expected_auth=auth,
            )
            return
        job["image"], job["_disk_pull_config"] = prepared
        # A restored disk is the tenant's private data, not a shared image:
        # it stays out of the image cache and is removed with its container.
        auth["disk_image"] = job["image"]
    try:
        run_job(job)
    except Exception as e:
        log.exception("start_attempt run_job crashed for job %s", job_id)
        _v2_on_job_status(
            job_id,
            "failed",
            error_message=str(e),
            policy_reason="agent_exception",
            expected_auth=auth,
        )
    finally:
        if job.get("_disk_pull_config"):
            shutil.rmtree(job["_disk_pull_config"], ignore_errors=True)


def _v2_eviction_signal(cmd: dict, container_name: str, state: str, *, validate_only=False) -> bool:
    """An operator's host eviction: TERM, then KILL only once its grace has passed.

    A grace request never has Docker's implicit stop-timeout KILL.
    """
    args = cmd.get("args") or {}
    command_id = str(cmd.get("command_id") or "")
    force = args.get("force") is True
    try:
        deadline = datetime.fromisoformat(str(args["grace_deadline"]).replace("Z", "+00:00"))
        if deadline.tzinfo is None:
            raise ValueError("deadline needs timezone")
        elapsed = deadline.timestamp() <= time.time()
    except (KeyError, ValueError, TypeError, OverflowError):
        v2_nack_command(command_id, "eviction_policy_invalid", retryable=False)
        return False
    if (
        not args.get("eviction_plan_id")
        or args.get("checkpoint_policy") != "none"
        or args.get("preserve") is not False
        or (force and (args.get("allow_force") is not True or not elapsed))
    ):
        v2_nack_command(command_id, "eviction_policy_invalid", retryable=False)
        return False
    if validate_only:
        return True
    if state != "running":
        return state in ("exited", "missing")
    try:
        result = subprocess.run(
            ["docker", "kill", *([] if force else ["--signal", "TERM"]), container_name],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except subprocess.TimeoutExpired:
        v2_nack_command(command_id, "eviction_signal_timeout", retryable=True)
        return False
    if result.returncode != 0:
        v2_nack_command(command_id, "eviction_signal_failed", retryable=True)
        return False
    return True


# ── A stopped run's disk, kept in the disk registry ───────────────────
#
# 2.6.3. When the control plane runs a disk registry (control_plane/disk_store.py),
# a stop that keeps its container carries ``store_disk``: the agent commits the
# stopped container and pushes it there, and the run's disk is no longer tied
# to this machine. A run of an instance that holds a disk gets ``restore_disk``
# with its lease and starts from it, on whichever host took it. Each push or
# pull uses a token the API minted for that one instance's repository, in a
# docker config made for that one command and removed after it; the worker's
# own registry config never holds it.

_DISK_STORES_PATH = os.environ.get(
    "XCELSIOR_DISK_STORES_PATH", os.path.join(_WORKER_STATE_DIR, "disk-stores.json")
)
_disk_stores_lock = threading.Lock()
#: One store at a time: a commit and a push each read the whole disk.
_disk_store_turn = threading.Lock()
_disk_stores_running: set[str] = set()
#: Tries before the agent tells the control plane it could not store the disk.
DISK_STORE_TRIES = 6
DISK_STORE_RETRY_S = 60
#: How often a queued or running store tells the control plane it is alive,
#: so its six-hour wait (disk_store.STORE_WAIT_S) renews instead of expiring
#: behind an earlier store's push on this host.
DISK_STORE_RENEW_S = 600
DISK_COMMIT_TIMEOUT_S = 3600
#: Inside the push token's six hours.
DISK_PUSH_TIMEOUT_S = 5 * 3600
_DISK_REGISTRY = re.compile(r"[A-Za-z0-9.-]{1,253}(:[0-9]{1,5})?")
_DISK_REPOSITORY = re.compile(r"disks/[0-9a-f]{40}/run-[0-9]{1,9}")
_DISK_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_PUSHED_DIGEST = re.compile(r"digest: (sha256:[0-9a-f]{64})")


def _disk_store_key(entry: dict) -> str:
    return f"{entry['job_id']}:{entry['attempt_id']}"


def _disk_stores_load() -> dict[str, dict]:
    try:
        with open(_DISK_STORES_PATH) as fh:
            entries = json.load(fh)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        log.error("disk stores %s unreadable: %s", _DISK_STORES_PATH, e)
        return {}
    if not isinstance(entries, dict):
        return {}
    keep = {}
    for key, entry in entries.items():
        if (
            isinstance(entry, dict)
            and all(isinstance(entry.get(k), str) and entry[k] for k in ("job_id", "attempt_id"))
            and type(entry.get("fencing_token")) is int
            and isinstance(entry.get("container_name"), str)
        ):
            keep[key] = entry
    return keep


def _disk_stores_write(entries: dict[str, dict]) -> bool:
    try:
        os.makedirs(os.path.dirname(_DISK_STORES_PATH), mode=0o700, exist_ok=True)
        tmp_path = _DISK_STORES_PATH + ".tmp"
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump(entries, fh)
        os.replace(tmp_path, _DISK_STORES_PATH)
        return True
    except OSError as e:
        log.error("disk stores %s not written: %s", _DISK_STORES_PATH, e)
        return False


def _disk_store_update(entry: dict, *, drop: bool = False) -> bool:
    """Write (or drop) one store in the file the agent resumes from after a restart."""
    with _disk_stores_lock:
        entries = _disk_stores_load()
        key = _disk_store_key(entry)
        if drop:
            if entries.pop(key, None) is None:
                return True
        else:
            # Merged, so a digest already pushed is never forgotten.
            entries[key] = {**entries.get(key, {}), **entry}
        return _disk_stores_write(entries)


def _token_docker_config(registry: str, token: str) -> str:
    """A docker config directory holding only ``token`` for ``registry``; remove it after use."""
    directory = tempfile.mkdtemp(prefix="xcelsior-disk-")
    fd = os.open(
        os.path.join(directory, "config.json"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
    )
    with os.fdopen(fd, "w") as fh:
        # Docker sends a registry token as the bearer token itself, with no
        # call to the registry's token service.
        json.dump({"auths": {registry: {"registrytoken": token}}}, fh)
    return directory


def _docker_disk(args: list[str], timeout: float) -> tuple[int, str]:
    """``docker <args>``: (exit code, its output); a timeout reads as 124."""
    try:
        done = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, "timed out"
    except OSError as e:
        return 127, str(e)
    return done.returncode, (done.stdout or "") + (done.stderr or "")


def _disk_refusal(body: dict) -> str:
    """The code of a refusal: ``{"ok": false, "error": {"code": ...}}``."""
    error = body.get("error") if isinstance(body, dict) else None
    return str(error.get("code") or "") if isinstance(error, dict) else ""


def _disk_post(path: str, entry: dict, **extra) -> tuple[int, dict]:
    return _v2_post(
        path,
        {
            "job_id": entry["job_id"],
            "attempt_id": entry["attempt_id"],
            "host_id": HOST_ID,
            "fencing_token": entry["fencing_token"],
            **extra,
        },
        timeout=60,
    )


def _push_stopped_disk(entry: dict) -> str:
    """Commit the stopped container and push it; returns its digest, or ``retry``/``failed:...``/``dropped``."""
    code, body = _disk_post("/agent/v2/disks/grant", entry)
    if code == 409:
        # The stopped report may still be on its way; anything else means the
        # run is no longer the instance's latest stopped run on this host.
        return "retry" if _disk_refusal(body) == "run_not_stopped" else "dropped"
    if code == 503:
        return "failed:the disk registry is not configured"
    if code != 200:
        return "retry"
    registry, repo, tag, token = (body.get(k) for k in ("registry", "repository", "tag", "token"))
    if not (
        isinstance(registry, str)
        and _DISK_REGISTRY.fullmatch(registry)
        and isinstance(repo, str)
        and _DISK_REPOSITORY.fullmatch(repo)
        and isinstance(tag, str)
        and re.fullmatch(r"run-[0-9]{1,9}", tag)
        and isinstance(token, str)
        and token
    ):
        return "failed:the disk grant was malformed"
    ref = f"{registry}/{repo}:{tag}"
    rc, out = _docker_disk(["commit", entry["container_name"], ref], DISK_COMMIT_TIMEOUT_S)
    if rc != 0:
        if "no such container" in out.lower():
            return "failed:the stopped container is gone"
        log.warning("disk store %s: commit failed: %s", entry["job_id"], out.strip()[-300:])
        return "retry"
    config = _token_docker_config(registry, token)
    try:
        rc, out = _docker_disk(["--config", config, "push", ref], DISK_PUSH_TIMEOUT_S)
    finally:
        shutil.rmtree(config, ignore_errors=True)
    found = _PUSHED_DIGEST.findall(out)
    # The local tag only: the stopped container still holds the disk.
    _docker_disk(["rmi", ref], 600)
    if rc != 0 or not found:
        log.warning("disk store %s: push failed: %s", entry["job_id"], out.strip()[-300:])
        return "retry"
    return found[-1]


def _store_disk_once(entry: dict) -> str:
    """One try at storing a stopped run's disk: ``stored``, ``retry``, ``dropped`` or ``failed:<why>``."""
    digest = entry.get("digest")
    if not (isinstance(digest, str) and _DISK_DIGEST.fullmatch(digest)):
        digest = _push_stopped_disk(entry)
        if not _DISK_DIGEST.fullmatch(digest):
            return digest
        # Pushed: a retry only reports it, it never pushes the disk again.
        entry = {**entry, "digest": digest}
        _disk_store_update(entry)
    code, body = _disk_post("/agent/v2/disks/stored", entry, digest=digest)
    if code == 200:
        # The registry holds the disk; this machine no longer needs the container.
        _docker_disk(["rm", entry["container_name"]], 120)
        return "stored"
    if code == 409:
        why = _disk_refusal(body)
        if why in ("run_unknown", "not_this_hosts_run", "run_not_latest", "run_not_stopped"):
            return "dropped"
        return f"failed:the control plane refused the stored disk ({why or 'refused'})"
    return "retry"


def _store_disk(entry: dict) -> None:
    """Thread body: store one stopped run's disk, retrying, and say so if it cannot."""
    key = _disk_store_key(entry)
    try:
        outcome = "retry"
        for attempt in range(DISK_STORE_TRIES):
            if _shutdown.is_set():
                return  # resumed when the agent starts again
            entry = _disk_stores_load().get(key, entry)
            with _disk_store_turn:
                outcome = _store_disk_once(entry)
            if outcome != "retry":
                break
            if attempt + 1 < DISK_STORE_TRIES:
                _shutdown.wait(DISK_STORE_RETRY_S * 2**attempt)
        if outcome == "retry" and _shutdown.is_set():
            return
        if outcome == "retry":
            outcome = "failed:the disk could not be stored"
        if outcome.startswith("failed:"):
            why = outcome.split(":", 1)[1]
            log.warning("disk store %s: %s; the container stays here", entry["job_id"], why)
            # If this report is lost, the control plane gives up on the store
            # itself after its wait (disk_store.expire_stale_stores).
            _disk_post("/agent/v2/disks/failed", entry, detail=why[:500])
        elif outcome == "stored":
            log.info("disk store %s: stored in the disk registry", entry["job_id"])
        _disk_store_update(entry, drop=True)
    finally:
        with _disk_stores_lock:
            _disk_stores_running.discard(key)


def _disk_store_renew(key: str, entry: dict) -> None:
    """Thread body: while this store is queued or pushing, keep its wait alive."""
    while not _shutdown.wait(DISK_STORE_RENEW_S):
        with _disk_stores_lock:
            if key not in _disk_stores_running:
                return
        _disk_post("/agent/v2/disks/progress", entry)


def _disk_store_start(entry: dict) -> None:
    key = _disk_store_key(entry)
    with _disk_stores_lock:
        if key in _disk_stores_running:
            return
        _disk_stores_running.add(key)
    threading.Thread(
        target=_store_disk, args=(entry,), name=f"disk-store-{entry['job_id'][:8]}", daemon=True
    ).start()
    threading.Thread(
        target=_disk_store_renew,
        args=(key, entry),
        name=f"disk-renew-{entry['job_id'][:8]}",
        daemon=True,
    ).start()


def resume_disk_stores() -> int:
    """At start: carry on with every store a previous run of the agent did not finish."""
    entries = _disk_stores_load()
    for entry in entries.values():
        _disk_store_start(entry)
    return len(entries)


def _prepare_disk_restore(restore: dict) -> tuple[str, str] | None:
    """The image to start a run from and a docker config to pull it with, or None."""
    registry, image, digest, token = (
        restore.get(k) for k in ("registry", "image", "digest", "token")
    )
    if not (
        isinstance(registry, str)
        and _DISK_REGISTRY.fullmatch(registry)
        and isinstance(digest, str)
        and _DISK_DIGEST.fullmatch(digest)
        and isinstance(image, str)
        and re.fullmatch(
            re.escape(registry) + r"/disks/[0-9a-f]{40}/run-[0-9]{1,9}@" + re.escape(digest), image
        )
        and isinstance(token, str)
        and token
    ):
        return None
    try:
        return image, _token_docker_config(registry, token)
    except OSError as e:
        log.error("disk restore: no docker config for the pull: %s", e)
        return None


def handle_stop_attempt(cmd: dict) -> None:
    """Stop a container only while the command's attempt/fence is current.

    User-stop enqueues ``preserve=True`` (docker stop, then restart policy
    "no" so a reboot does not start it again). Terminate/cancel enqueue
    ``preserve=False`` (stop + rm). The fenced terminal status report
    then releases lease/allocation and projects the job; only then is the
    command ACKed.
    """
    command_id = str(cmd.get("command_id") or "")
    args = cmd.get("args") or {}
    result = {
        "stopped": True,
        "preserved": bool(args.get("preserve", True)),
        "intent": args.get("intent"),
    }
    job_id = str(cmd.get("job_id") or args.get("job_id") or "")
    attempt_id = str(cmd.get("attempt_id") or args.get("attempt_id") or "")
    fencing_token = int(cmd.get("fencing_token") or args.get("fencing_token") or 0)
    with _v2_attempts_lock:
        local = _v2_attempts.get(job_id)
    if not local or (
        str(local.get("attempt_id")) != attempt_id
        or int(local.get("fencing_token") or 0) != fencing_token
    ):
        v2_nack_command(
            command_id,
            "authority_not_local",
            {"job_id": job_id, "attempt_id": attempt_id},
            retryable=False,
        )
        return

    auth = local
    # Revalidate immediately before the side effect; a stale command that
    # survived re-placement must never touch the new container.
    code, _body = _v2_renew(auth)
    if code != 200:
        v2_nack_command(
            command_id,
            "stop_authority_rejected" if code == 409 else "stop_authority_unavailable",
            retryable=code != 409,
        )
        if code == 409:
            container_name = auth.get("container_name")
            _v2_forget_attempt(job_id, auth)
            _v2_stop_container(
                job_id,
                "stop command authority rejected",
                container_name,
                auth["attempt_id"],
            )
        return

    container_name = str(auth.get("container_name") or _v2_container_name(job_id, attempt_id))
    state, _exit_code, label = _v2_container_state(job_id, container_name)
    if state == "unknown":
        # A Docker timeout or daemon error has no label to compare; it is not
        # evidence of another attempt's container. Redeliver, don't dead-letter.
        v2_nack_command(command_id, "container_state_unknown", {"state": state}, retryable=True)
        return
    if label != attempt_id and state != "missing":
        v2_nack_command(
            command_id,
            "container_attempt_mismatch",
            {"expected": attempt_id, "observed": label},
            retryable=False,
        )
        return

    if args.get("eviction") is True and not _v2_eviction_signal(
        cmd, container_name, state, validate_only=True
    ):
        return

    # Persist the intended terminal interpretation before the Docker side
    # effect. If the process dies after `docker stop` but before the status
    # report/ACK, restart adoption must report `stopped` (not `succeeded`) and
    # replay the command outcome.
    with _v2_attempts_lock:
        current = _v2_attempts.get(job_id)
        authority_changed = current is not auth
        if not authority_changed:
            previous_pending = auth.get("pending_command")
            auth["pending_command"] = {
                "command_id": command_id,
                "terminal_status": "stopped",
                "result": result,
            }
    if authority_changed:
        v2_nack_command(command_id, "authority_changed_before_stop", retryable=False)
        return
    if not _v2_journal_save():
        with _v2_attempts_lock:
            if _v2_attempts.get(job_id) is auth:
                if previous_pending is None:
                    auth.pop("pending_command", None)
                else:
                    auth["pending_command"] = previous_pending
        v2_nack_command(command_id, "stop_journal_unavailable", retryable=True)
        return
    if args.get("eviction") is True:
        if not _v2_eviction_signal(cmd, container_name, state):
            return
        state, _exit_code, label = _v2_container_state(job_id, container_name)
        if state != "missing" and (state != "exited" or label != attempt_id):
            v2_nack_command(command_id, "eviction_grace_pending", retryable=True)
            return
    if state == "running":
        try:
            stopped = subprocess.run(
                ["docker", "stop", "-t", "30", container_name],
                capture_output=True,
                text=True,
                timeout=45,
            )
        except subprocess.TimeoutExpired:
            v2_nack_command(command_id, "container_stop_timeout", retryable=True)
            return
        if stopped.returncode != 0:
            v2_nack_command(
                command_id,
                "container_stop_failed",
                {"stderr": (stopped.stderr or "")[:300]},
                retryable=True,
            )
            return
    elif state not in ("exited", "missing"):
        v2_nack_command(command_id, "container_state_unknown", {"state": state}, retryable=True)
        return

    # Terminate/cancel controllers enqueue preserve=False so the attempt
    # container is removed after stop; user-stop keeps the container.
    preserve = bool(args.get("preserve", True))
    result = {"stopped": True, "preserved": preserve, "intent": args.get("intent")}
    if not preserve and state != "missing":
        try:
            removed = subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except subprocess.TimeoutExpired:
            v2_nack_command(command_id, "container_remove_timeout", retryable=True)
            return
        # "No such container" is success (already gone); other failures retry.
        if removed.returncode != 0:
            err = (removed.stderr or "") + (removed.stdout or "")
            if "No such container" not in err and "no such container" not in err.lower():
                v2_nack_command(
                    command_id,
                    "container_remove_failed",
                    {"stderr": err[:300]},
                    retryable=True,
                )
                return
    elif preserve and state != "missing":
        _keep_stopped(container_name)

    # The kept container goes to the disk registry once the stop is reported.
    # The journal says so before the report (a replay after an agent restart
    # reports it and starts the store), and so does the store's own record,
    # which carries a store on across a restart after the report.
    store = None
    if preserve and state != "missing" and args.get("store_disk") is True:
        store = {
            "job_id": job_id,
            "attempt_id": attempt_id,
            "fencing_token": fencing_token,
            "container_name": container_name,
        }
    detail = {"disk": "storing"} if store else None

    # Refresh pending terminal result after preserve/remove decision.
    with _v2_attempts_lock:
        current = _v2_attempts.get(job_id)
        if (
            current is not None
            and current is auth
            and isinstance(current.get("pending_command"), dict)
        ):
            current["pending_command"]["result"] = result
            current["pending_command"]["terminal_status"] = "stopped"
            if store:
                current["pending_command"]["detail"] = detail
                current["pending_command"]["store_disk"] = store
    _v2_journal_save()
    if store:
        _disk_store_update(store)

    stop_event = auth.get("stop")
    if stop_event is not None:
        stop_event.set()
    outcome = v2_report_attempt_status(auth, "stopped", detail=detail)
    if outcome == "ok":
        _v2_record_and_ack(command_id, result)
        _v2_forget_attempt(job_id, auth)
        if store:
            _disk_store_start(store)
    elif outcome == "fenced":
        v2_nack_command(command_id, "stop_status_fenced", retryable=False)
        _v2_forget_attempt(job_id, auth)
        if store:
            _disk_store_update(store, drop=True)
    else:
        v2_nack_command(command_id, "stop_status_error", retryable=True)


_OBSERVATION_INTERVAL_SEC = int(os.environ.get("XCELSIOR_OBSERVATION_INTERVAL", "60"))
_last_observation_at = 0.0


def _collect_local_workloads() -> list[dict]:
    """Everything actually running here: xcl-* containers with labels."""
    try:
        ps = subprocess.run(
            [
                "docker",
                "ps",
                "-a",
                "--filter",
                "name=xcl-",
                "--format",
                "{{.ID}}\t{{.Names}}\t{{.State}}\t"
                '{{.Label "ai.xcelsior.job_id"}}\t'
                '{{.Label "ai.xcelsior.attempt_id"}}\t'
                '{{.Label "ai.xcelsior.fencing_token"}}\t'
                '{{.Label "ai.xcelsior.spec_hash"}}\t'
                '{{.Label "xcelsior.job_id"}}\t'
                '{{.Label "xcelsior.attempt_id"}}\t'
                '{{.Label "xcelsior.fencing_token"}}\t'
                '{{.Label "xcelsior.spec_hash"}}',
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except Exception as e:
        log.warning("observation: docker ps failed: %s", e)
        return []
    if ps.returncode != 0:
        return []
    state_map = {
        "running": "running",
        "paused": "paused",
        "exited": "exited",
        "created": "preparing",
        "restarting": "preparing",
        "removing": "removing",
        "dead": "exited",
    }
    workloads = []
    for line in (ps.stdout or "").splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        cid, name, state = parts[0], parts[1], parts[2]
        label_job = (parts[7] if len(parts) > 7 else "") or (parts[3] if len(parts) > 3 else "")
        attempt = (parts[8] if len(parts) > 8 else "") or (parts[4] if len(parts) > 4 else "")
        fence = (parts[9] if len(parts) > 9 else "") or (parts[5] if len(parts) > 5 else "")
        spec_hash = (parts[10] if len(parts) > 10 else "") or (parts[6] if len(parts) > 6 else "")
        # Container name is xcl-{job_id}; the label wins when present.
        job_id = label_job or (name[4:] if name.startswith("xcl-") else "")
        workloads.append(
            {
                "job_id": job_id or None,
                "attempt_id": attempt or None,
                "fencing_token": int(fence) if fence.isdigit() else None,
                "container_id": cid,
                "container_name": name,
                "spec_hash": spec_hash or None,
                "state": state_map.get(state.strip().lower(), "unknown"),
            }
        )
    return workloads


# ── GPU use outside Xcelsior ─────────────────────────────────────────

#: The benchmark container carries this label (see run_compute_benchmark).
_BENCH_CONTAINER_LABEL = "ai.xcelsior.benchmark"
#: And this one, naming the agent run that started it (AGENT_RUN_ID).
_BENCH_RUN_LABEL = "ai.xcelsior.benchmark.run"
#: This agent process. A benchmark container from any other run is an orphan:
#: the agent that started it has exited (an upgrade's restart, a crash), so
#: nothing will read its report, and it still loads its card. Until
#: remove_orphaned_benchmarks clears it, its load is outside use, so a new
#: benchmark waits instead of measuring the card under the orphan's load.
AGENT_RUN_ID = uuid.uuid4().hex
#: Names of the benchmark containers this run started and has not removed yet
#: (_bench_card), for stop_own_benchmarks.
_running_benchmarks: set[str] = set()
_running_benchmarks_lock = threading.Lock()


def _benchmark_containers() -> list[tuple[str, str]] | None:
    """Every benchmark container, running or exited, as ``(id, run)``. None when Docker cannot say."""
    try:
        ps = subprocess.run(
            [
                "docker",
                "ps",
                "--all",
                "--no-trunc",
                "--filter",
                f"label={_BENCH_CONTAINER_LABEL}=true",
                "--format",
                '{{.ID}}\t{{.Label "' + _BENCH_RUN_LABEL + '"}}',
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if ps.returncode != 0:
        return None
    rows = []
    for line in ps.stdout.splitlines():
        cid, _, run = line.strip().partition("\t")
        if cid:
            rows.append((cid, run.strip()))
    return rows


#: ``docker rm`` of a container that is already gone, or that ``--rm`` is
#: removing: older Docker exits non-zero, Docker 29 exits 0, both print this.
_CONTAINER_ALREADY_GONE = ("No such container", "is already in progress")


def _remove_benchmark_containers(containers: list[str]) -> int:
    """``docker rm --force`` each benchmark container, by id or name. Returns how many are gone."""
    removed = 0
    for cid in containers:
        shown = cid[:12] if len(cid) == 64 else cid
        try:
            result = subprocess.run(
                ["docker", "rm", "--force", cid], capture_output=True, text=True, timeout=30
            )
        except (OSError, subprocess.SubprocessError) as exc:
            log.warning("Could not remove benchmark container %s: %s", shown, exc)
            continue
        if result.returncode == 0 or any(
            gone in (result.stderr or "") for gone in _CONTAINER_ALREADY_GONE
        ):
            removed += 1
        else:
            log.warning(
                "Could not remove benchmark container %s: %s",
                shown,
                (result.stderr or "").strip()[-200:],
            )
    return removed


def remove_orphaned_benchmarks() -> int:
    """Remove the benchmark containers an earlier agent run left. Returns how many are gone.

    Run at startup and before every benchmark. An agent that exits mid-benchmark
    for an upgrade's restart kills its ``docker run`` client, and the container
    outlived it: on 2026-12-19 the next agent's benchmark ran beside it on the
    same card, measured a third of the card's compute and half its free memory,
    and the host was de-verified. One agent runs per host, so a benchmark
    container from another run has no reader.
    """
    rows = _benchmark_containers()
    if rows is None:
        log.warning(
            "Benchmark containers could not be listed: none an earlier run left was removed"
        )
        return 0
    orphans = [cid for cid, run in rows if run != AGENT_RUN_ID]
    if not orphans:
        return 0
    removed = _remove_benchmark_containers(orphans)
    log.warning(
        "Removed %d of %d benchmark container(s) an earlier agent run left", removed, len(orphans)
    )
    return removed


def stop_own_benchmarks() -> None:
    """Remove the benchmark containers this run has running, before the agent exits.

    Call with ``_shutdown`` set: no benchmark starts after this, and the
    verification cycle whose benchmark this cuts short reports nothing
    (run_verification_cycle), because a run cut short measures the shutdown,
    not the GPU. The next agent run benchmarks again. Without a benchmark
    running this calls nothing, so a shutdown still leaves Docker alone.
    """
    with _running_benchmarks_lock:
        names = sorted(_running_benchmarks)
    if names:
        removed = _remove_benchmark_containers(names)
        log.info("Stopped %d of %d benchmark container(s) before exiting", removed, len(names))


#: A Docker container's id in /proc/<pid>/cgroup, for both cgroup drivers:
#: ``/system.slice/docker-<id>.scope`` (systemd) and ``/docker/<id>`` (cgroupfs).
_CONTAINER_ID_IN_CGROUP = re.compile(r"docker[-/]([0-9a-f]{64})")

# ── A GPU shared with the host's own work ─────────────────────────────
#
# With XCELSIOR_GPU_SHARING=1 on a single-GPU host, this agent runs the GPU
# broker (workers/gpu_broker.py): the one scheduler for the card, by the rules
# in api/docs/shared-gpu-scheduler.md. The host's own work leases the card over
# /run/xcelsior/gpu-broker.sock or is declared in /etc/xcelsior/gpu-broker.json;
# either way it is a host workload, not outside use. Xcelsior's jobs take a
# lease before their container starts. Without sharing, nothing changes: every
# compute process the agent did not start is outside use.

GPU_SHARING = os.environ.get("XCELSIOR_GPU_SHARING", "").strip().lower() in ("1", "true", "yes")
#: How long a start waits for the host's work to yield: the batch grace and some.
GPU_SHARE_START_WAIT_SEC = 150
#: How long the benchmark waits for the card, held exclusively, before deferring.
GPU_SHARE_BENCH_WAIT_SEC = 300
_gpu_broker = None  # gpu_broker.HostBroker once sharing has started
#: Running containers' names by full id, as last listed by `_own_container_ids`.
_container_names: dict[str, str] = {}


def _gpu_share_for(spec: dict) -> dict:
    """The lease an Xcelsior job takes on a shared GPU.

    A managed vLLM serverless worker shares the card within the VRAM budget the
    server set (``gpu_share``), and the agent tells the engine that budget. Any
    other workload runs code the host does not control and takes the card
    exclusive of the host's work. A rental is ``committed``: the host's work never
    takes the card from it.
    """
    raw = spec.get("gpu_share")
    share: dict = raw if isinstance(raw, dict) else {}
    if str(spec.get("job_type") or "") == "serverless_worker":
        vram_mb = share.get("vram_mb")
        if share.get("engine") == "vllm" and type(vram_mb) is int and vram_mb > 0:
            return {"class": "interactive", "exclusive": False, "vram_mb": vram_mb}
        return {"class": "interactive", "exclusive": True}
    return {"class": "committed", "exclusive": True}


def _with_gpu_memory_budget(command, job: dict, *, serverless: bool):
    """A managed engine's arguments with the share of the card its lease allows.

    Only for a serverless engine given its flags (a list), on a shared GPU, and
    never over a budget the endpoint set itself.
    """
    budget = job.get("_gpu_memory_utilization")
    if (
        not serverless
        or not budget
        or not isinstance(command, list)
        or any(str(arg).startswith("--gpu-memory-utilization") for arg in command)
    ):
        return command
    return [*command, "--gpu-memory-utilization", str(budget)]


def _start_gpu_broker() -> None:
    """Start sharing this host's GPU, or say why not. A failure leaves it unshared."""
    global _gpu_broker
    if not GPU_SHARING or _gpu_broker is not None:
        return
    try:
        from gpu_broker import BrokerError, HostBroker, load_host_config
        from nvml_telemetry import collect_gpu_inventory

        gpus = collect_gpu_inventory() or []
        if len(gpus) != 1:
            log.warning(
                "GPU sharing is built for hosts that offer one GPU; this one offers %d. "
                "Not sharing.",
                len(gpus),
            )
            return
        broker = HostBroker(
            gpu_uuid=str(gpus[0]["gpu_uuid"]),
            total_vram_mb=int(gpus[0]["total_vram_mb"]),
            config=load_host_config(),
            on_action=_on_gpu_broker_action,
        )
    except (BrokerError, OSError, ImportError, KeyError, TypeError, ValueError) as exc:
        log.error("GPU sharing not started (%s); the GPU stays unshared", exc)
        return
    broker.start()
    _gpu_broker = broker
    status = broker.status()
    log.info(
        "GPU sharing on %s: %d MiB reserved for %d declared workload(s), %d MiB claimable",
        broker.gpu_uuid,
        status["reserved_mb"],
        len(broker.declared),
        status["claimable_vram_mb"],
    )


def _on_gpu_broker_action(action) -> None:
    """Carry out what the broker decided for Xcelsior's own leases. Runs under its lock."""
    if action.side != "xcelsior" or action.kind not in ("yield", "stop"):
        return
    broker = _gpu_broker
    job_id = broker.job_of(action.lease_id) if broker is not None else None
    if not job_id:
        return
    threading.Thread(
        target=_gpu_share_stop,
        args=(job_id, action.kind, action.detail),
        name=f"gpu-share-{job_id[:8]}",
        daemon=True,
    ).start()


def _gpu_share_stop(job_id: str, kind: str, detail: str) -> None:
    """Stop a job's container because the shared GPU's rules asked for the card back.

    A yield gets the class's grace to stop; a lease that let the grace pass is
    killed. The exit monitor reports the outcome.
    """
    from gpu_broker import YIELD_GRACE_S

    with _v2_attempts_lock:
        auth = _v2_attempts.get(job_id) or {}
        name = str(auth.get("container_name") or "")
        share = dict(auth.get("gpu_share") or {})
    if not name:
        return
    grace = int(YIELD_GRACE_S.get(str(share.get("class") or "interactive"), 30.0))
    log.warning(
        "gpu share: %s job %s (%s): %s",
        "stopping" if kind == "yield" else "killing",
        job_id[:8],
        name,
        detail or "the card is needed",
    )
    command = (
        ["docker", "stop", "-t", str(grace), name] if kind == "yield" else ["docker", "kill", name]
    )
    try:
        subprocess.run(command, capture_output=True, text=True, timeout=grace + 30)
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("gpu share: could not stop %s: %s", name, exc)


def _gpu_share_sync() -> None:
    """Keep Xcelsior's leases equal to the jobs this agent holds (each observation)."""
    broker = _gpu_broker
    if broker is None:
        return
    with _v2_attempts_lock:
        running = {
            job_id: dict(auth.get("gpu_share") or {})
            for job_id, auth in _v2_attempts.items()
            if auth.get("container_started")
        }
        keep = set(_v2_attempts)
    if _reverify_running.is_set():
        keep.add("bench")
    broker.sync_jobs(running, keep)


def _process_facts(pid: int, vram_mb: int):
    """What attribution needs about one GPU process: its container, name and lineage."""
    from gpu_broker import ProcessFacts

    container_id = comm = argv0 = ""
    ancestors: list[int] = []
    with suppress(OSError):
        match = _CONTAINER_ID_IN_CGROUP.search(_proc_text(pid, "cgroup"))
        container_id = match.group(1) if match else ""
    with suppress(OSError):
        comm = _proc_text(pid, "comm").strip()
    with suppress(OSError):
        argv0 = _proc_text(pid, "cmdline").split("\0", 1)[0]
    current = pid
    for _ in range(64):
        try:
            current = int(_proc_text(current, "stat").rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            break
        if current <= 0:
            break
        ancestors.append(current)
        if current == 1:
            break
    return ProcessFacts(
        pid=pid,
        vram_mb=vram_mb,
        container_id=container_id,
        container_name=_container_names.get(container_id, ""),
        comm=comm,
        argv0=argv0,
        ancestors=tuple(ancestors),
    )


def _own_container_ids() -> set[str] | None:
    """Full ids of the running containers this agent holds authority for.

    That is a benchmark container this agent run started, and a job container
    whose attempt the agent tracks (including one restored from the journal
    and awaiting adoption), whose start is in progress, or that the v1 path
    runs. Any other ``xcl-*`` container (one that outlived its attempt, from a
    lost journal or a crash Docker restarted), and a benchmark container an
    earlier run left (AGENT_RUN_ID), is not the agent's: what it runs on a GPU
    is outside use. None when Docker cannot say.
    """
    with _v2_attempts_lock:
        attempts = {
            str(auth.get("attempt_id")) for auth in _v2_attempts.values() if auth.get("attempt_id")
        }
        starting = {str(job_id) for job_id in _v2_starts_in_progress if job_id}
    names = {str(name) for name in _active_containers.values() if name}
    try:
        ps = subprocess.run(
            [
                "docker",
                "ps",
                "--no-trunc",
                "--format",
                '{{.ID}}\t{{.Names}}\t{{.Label "' + _BENCH_CONTAINER_LABEL + '"}}\t'
                '{{.Label "ai.xcelsior.attempt_id"}}\t{{.Label "xcelsior.attempt_id"}}\t'
                '{{.Label "ai.xcelsior.job_id"}}\t{{.Label "xcelsior.job_id"}}\t'
                '{{.Label "' + _BENCH_RUN_LABEL + '"}}',
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if ps.returncode != 0:
        return None
    own = set()
    listed: dict[str, str] = {}
    for line in ps.stdout.splitlines():
        fields = [field.strip() for field in line.split("\t")]
        fields += [""] * (8 - len(fields))
        cid, name, bench, attempt, legacy_attempt, job, legacy_job, bench_run = fields[:8]
        listed[cid] = name
        if (
            (bench == "true" and bench_run == AGENT_RUN_ID)
            or name in names
            or (attempt or legacy_attempt) in attempts
            or (job or legacy_job) in starting
        ):
            own.add(cid)
    _container_names.clear()
    _container_names.update(listed)
    return own


def _proc_text(pid: int, name: str) -> str:
    """/proc/<pid>/<name>. FileNotFoundError once the process has exited."""
    with open(f"/proc/{pid}/{name}") as fh:
        return fh.read()


def _descends_from_agent(pid: int) -> bool:
    """Whether this agent is an ancestor of `pid`: the benchmark run in the agent's own Python."""
    me = os.getpid()
    for _ in range(64):
        if pid == me:
            return True
        if pid <= 1:
            return False
        try:
            # The name in parentheses may itself hold spaces or ')': the parent
            # pid is the second field after the last ')'.
            pid = int(_proc_text(pid, "stat").rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            return False
    return False


def _is_outside_gpu_process(pid: int, own_containers: set[str] | None) -> bool | None:
    """A compute process this agent did not start. One whose owner cannot be read counts.

    None when it runs in a container and Docker could not say which containers
    are the agent's: it may be the renter's own job, and the server records
    outside use on a leased GPU as the host's breach.
    """
    try:
        cgroup = _proc_text(pid, "cgroup")
    except FileNotFoundError:
        return False  # exited after nvidia-smi listed it: no longer on the GPU
    except OSError:
        return True
    match = _CONTAINER_ID_IN_CGROUP.search(cgroup)
    if match:
        if own_containers is None:
            return None
        return match.group(1) not in own_containers
    return not _descends_from_agent(pid)


def gpu_outside_use() -> dict[str, dict] | None:
    """Compute processes on each GPU that this agent did not start, by GPU UUID.

    A GPU the host also uses for its own work cannot be rented as a whole GPU:
    the renter would share its memory and its compute with a process nobody
    admitted. The server takes a GPU with outside use out of placement, and the
    agent defers its benchmark while there is any, because a benchmark taken
    under another process's load measures that process, not the hardware.

    Xcelsior's own processes are those in a job container (``xcl-*``), in the
    benchmark container, or descended from this agent (the benchmark when it
    runs in the agent's Python). A desktop compositor is a graphics client, not
    a compute process, and is not listed.

    Returns ``{gpu_uuid: {"processes": n, "vram_mb": m}}`` for the GPUs that
    have outside processes (an empty dict when none do), or None when the
    processes cannot be listed, or a container process is listed while Docker
    cannot say whose it is, so a caller can tell "nothing else is on these
    GPUs" from "we cannot tell".
    """
    try:
        apps = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if apps.returncode != 0:
        return None
    rows: list[tuple[str, int, int]] = []
    for line in apps.stdout.splitlines():
        if not line.strip() or "no running processes" in line.lower():
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 3 or not fields[0].startswith("GPU-") or not fields[1].isdigit():
            return None
        if not gpu_is_offered(fields[0]):
            continue  # a GPU the host kept for itself: its processes are the host's own
        # used_memory reads "[N/A]" where the driver will not say; the process still counts.
        rows.append((fields[0], int(fields[1]), int(fields[2]) if fields[2].isdigit() else 0))
    broker = _gpu_broker
    if not rows:
        if broker is not None:
            broker.classify([])
        return {}
    own_containers = _own_container_ids()
    outside: dict[str, dict] = {}
    shared: list = []
    for gpu_uuid, pid, vram_mb in rows:
        is_outside = _is_outside_gpu_process(pid, own_containers)
        if is_outside is None:
            return None
        if not is_outside:
            continue
        if broker is not None and gpu_uuid == broker.gpu_uuid:
            # On a shared GPU, a process the host leased or declared is a host
            # workload; only the rest is outside use.
            shared.append(_process_facts(pid, vram_mb))
            continue
        entry = outside.setdefault(gpu_uuid, {"processes": 0, "vram_mb": 0})
        entry["processes"] += 1
        entry["vram_mb"] += vram_mb
    if broker is not None:
        unleased, _attributed = broker.classify(shared)
        for proc in unleased:
            entry = outside.setdefault(broker.gpu_uuid, {"processes": 0, "vram_mb": 0})
            entry["processes"] += 1
            entry["vram_mb"] += proc.vram_mb
    return outside


def describe_outside_use(outside: dict[str, dict]) -> str:
    """One line for the log: how many processes outside Xcelsior hold how much of which GPU."""
    return "; ".join(
        f"{use['processes']} process(es) outside Xcelsior hold {use['vram_mb']} MiB of {uuid}"
        for uuid, use in sorted(outside.items())
    )


def _observation_inventory() -> tuple[list[dict] | None, dict]:
    """Report actual per-device identities, never environment-declared slots.

    Each device also carries its ``outside_use``: compute processes this agent
    did not start (see `gpu_outside_use`). Zero counts mean none; the key is
    left out when the processes could not be listed.
    """
    if not is_nvml_available():
        return None, {"gpu_inventory": "unavailable"}
    try:
        from nvml_telemetry import collect_gpu_inventory

        raw = collect_gpu_inventory()
        if raw is None:
            raise ValueError("physical inventory unavailable")
        inventory = []
        for gpu in raw:
            gpu_uuid = str(gpu.get("gpu_uuid") or "")
            if (
                not gpu_uuid.startswith("GPU-")
                or not gpu.get("total_vram_mb")
                or not gpu.get("model")
            ):
                raise ValueError("incomplete physical GPU identity")
            inventory.append(
                {
                    "gpu_uuid": gpu_uuid,
                    "device_index": gpu["device_index"],
                    "pci_bus_id": gpu.get("pci_bus_id"),
                    "model": _canonicalize_gpu_model(gpu["model"]),
                    "total_vram_mb": gpu["total_vram_mb"],
                }
            )
    except Exception as exc:
        log.warning("Physical inventory unavailable (%s)", type(exc).__name__)
        return None, {"gpu_inventory": "unavailable"}
    conditions = {"gpu_inventory": "reported", "gpu_outside_use": "unavailable"}
    try:
        outside = gpu_outside_use()
    except Exception as exc:
        log.warning("GPU process listing failed (%s)", type(exc).__name__)
        outside = None
    if outside is not None:
        conditions["gpu_outside_use"] = "reported"
        for item in inventory:
            item["outside_use"] = outside.get(item["gpu_uuid"]) or {"processes": 0, "vram_mb": 0}
    broker = _gpu_broker
    if broker is not None:
        with suppress(Exception):
            _gpu_share_sync()
        for item in inventory:
            if item["gpu_uuid"] == broker.gpu_uuid:
                item["host_workloads"] = broker.host_workloads()
    return inventory, conditions


def report_observations_v2(force: bool = False) -> bool:
    """§12.2 full-state report, throttled to the observation interval."""
    global _last_observation_at
    if not _v2_enabled:
        return False
    _resume_pending_log_delivery()
    _v2_retry_resource_cleanup(background=True)
    _v2_retry_fence_kills(background=True)
    now = time.monotonic()
    if not force and now - _last_observation_at < _OBSERVATION_INTERVAL_SEC:
        return False
    _last_observation_at = now
    inventory, conditions = _observation_inventory()
    from egress_isolation import isolation_ready
    from hardware_isolation import qualified_capabilities

    hardware_caps = (
        qualified_capabilities()
        if inventory
        else {"gpu_uuid_binding": False, "gpu_exclusivity": False, "dedicated_host": False}
    )

    code, _body = _v2_post(
        "/agent/v2/observations",
        {
            "host_id": HOST_ID,
            "worker_session_id": WORKER_SESSION_ID,
            # Monotonic per process session even if the wall clock moves.
            "observation_generation": time.monotonic_ns(),
            "workloads": _collect_local_workloads(),
            "agent_version": VERSION,
            "worker_reported_at": time.time(),
            "capabilities": {
                "egress_isolation": isolation_ready(),
                "disk_restore": True,
                **hardware_caps,
            },
            "conditions": conditions,
            "gpu_inventory": inventory,
        },
        timeout=15,
    )
    return code == 200


def _complete_host_restart_command(command_id: str, name: str) -> None:
    """Retain success before the process exits to run newly installed bytes."""
    result = {"dispatched": True, "command": name}
    _v2_mark_command_complete(command_id, result, strict=True)
    v2_ack_command(command_id, result)


def drain_v2_commands() -> int:
    """Claim host and attempt commands without sharing delivery identity.

    start_attempt/stop_attempt only spawn their handler threads, while a host
    directive runs inline and can take many minutes (snapshot_container,
    promote_artifacts, prepull_image). Attempt commands of a batch therefore
    go first, so a long directive cannot hold a start already claimed in the
    same batch past its 60 s claim TTL. Order within each group is kept.

    Directives stay inline on purpose: run on threads while this loop kept
    claiming, every claim expiry during a long directive would redeliver it
    and spend one of its ``max_attempts`` (10), dead-lettering directives
    that today succeed. That needs a claim-extension endpoint first.
    """
    if not _v2_enabled:
        return 0
    commands = sorted(
        v2_claim_commands(),
        key=lambda command: command.get("command") not in ("start_attempt", "stop_attempt"),
    )
    return sum(_v2_run_claimed_command(_dispatch_v2_command, command) for command in commands)


# `promote_artifacts` is a host directive: it names a promotion, not a running
# attempt, and the API authorizes it by the promotion's volume and host.
_V2_JOB_DIRECTIVES = frozenset(
    {
        "reinject_shell",
        "snapshot_container",
        "mount_volume",
        "unmount_volume",
        "fingerprint_environment",
    }
)


def _v2_authorize_job_directive(cmd: dict) -> str:
    """A container operation needs the same live authority as execution."""
    job_id = str(cmd.get("job_id") or "")
    args = cmd.get("args") or {}
    with _v2_attempts_lock:
        auth = _v2_attempts.get(job_id)
        if (
            auth is None
            or cmd.get("attempt_id") != auth.get("attempt_id")
            or cmd.get("fencing_token") != auth.get("fencing_token")
            or cmd.get("spec_hash") != auth.get("spec_hash")
            or not cmd.get("spec_hash")
            or args.get("job_id") != job_id
            or args.get("container_name") != auth.get("container_name")
            or args.get("container_name") != _v2_container_name(job_id, str(auth["attempt_id"]))
            or (auth.get("stop") is not None and auth["stop"].is_set())
        ):
            return "fenced"
    code, _ = _v2_renew(auth)
    if code != 200:
        return "fenced" if code in (404, 409, 410) else "error"
    state, _, label = _v2_container_state(job_id, auth["container_name"])
    with _v2_attempts_lock:
        current = _v2_attempts.get(job_id) is auth and not (
            auth.get("stop") is not None and auth["stop"].is_set()
        )
        if current and state == "unknown":
            return "error"  # Docker could not answer; retry rather than dead-letter
        if (
            _v2_attempts.get(job_id) is not auth
            or state != "running"
            or label != auth["attempt_id"]
            or (auth.get("stop") is not None and auth["stop"].is_set())
        ):
            return "fenced"
    return "ok"


def _dispatch_v2_command(cmd: dict) -> int:
    dispatched = 0
    command_id = str(cmd.get("command_id") or "")
    completed_result = _v2_completed_command_result(command_id)
    if completed_result is not None:
        # The side effect and terminal status completed before an earlier
        # ACK reached the API. Replay only the durable result; never touch
        # Docker twice.
        if v2_ack_command(command_id, completed_result):
            dispatched += 1
        return dispatched
    name = cmd.get("command")
    if name == "start_attempt":
        job_ref = str(cmd.get("job_id") or "?")
        threading.Thread(
            target=_v2_run_claimed_command,
            args=(handle_start_attempt, cmd),
            name=f"v2-start-{job_ref[:8]}",
            daemon=True,
        ).start()
        dispatched += 1
    elif name == "stop_attempt":
        job_ref = str(cmd.get("job_id") or "?")
        threading.Thread(
            target=_v2_run_claimed_command,
            args=(handle_stop_attempt, cmd),
            name=f"v2-stop-{job_ref[:8]}",
            daemon=True,
        ).start()
        dispatched += 1
    elif name in _AGENT_COMMAND_ALLOWED:
        if name in _V2_JOB_DIRECTIVES:
            authority = _v2_authorize_job_directive(cmd)
            if authority != "ok":
                v2_nack_command(
                    command_id,
                    "job_directive_authority_" + authority,
                    retryable=authority == "error",
                )
                return 0
        elif cmd.get("attempt_id"):
            v2_nack_command(command_id, "host_directive_has_attempt", retryable=False)
            return 0
        # Host commands now share the durable command protocol. A lost ACK
        # replays the journaled result rather than deleting work on fetch.
        host_cmd = {**cmd, "id": command_id, "_durable": True}
        if _dispatch_agent_commands([host_cmd]) == 1:
            result = {
                "dispatched": True,
                "command": name,
                "worker_session_id": WORKER_SESSION_ID,
                "protocol": 2,
            }
            try:
                _v2_mark_command_complete(command_id, result, strict=True)
            except OSError:
                v2_nack_command(command_id, "journal_unavailable", retryable=True)
                return dispatched
            if v2_ack_command(command_id, result):
                dispatched += 1
        else:
            v2_nack_command(command_id, "host_command_failed", retryable=True)
    else:
        v2_nack_command(
            command_id,
            "unsupported_command",
            {"command": str(name)},
            retryable=False,
        )
    return dispatched


def report_mining_alert(gpu_index, confidence, reason):
    """Alert the scheduler about a mining detection.

    POST /agent/mining-alert
    """
    data = {
        "host_id": HOST_ID,
        "gpu_index": gpu_index,
        "confidence": confidence,
        "reason": reason,
        "timestamp": time.time(),
    }
    try:
        _api_request(
            "post",
            _api_url("/agent/mining-alert"),
            json=data,
            headers=_api_headers(),
            timeout=10,
        )
    except requests.RequestException:
        pass  # Best-effort


def report_benchmark(score_data, gpu_model):
    """Report compute benchmark score to scheduler.

    POST /agent/benchmark
    """
    data = {
        "host_id": HOST_ID,
        "gpu_model": gpu_model,
        "score": score_data.get("tflops", 0) / 10,  # XCU = TFLOPS / 10
        "tflops": score_data.get("tflops", 0),
        "details": score_data,
    }
    try:
        _api_request(
            "post",
            _api_url("/agent/benchmark"),
            json=data,
            headers=_api_headers(),
            timeout=10,
        )
    except requests.RequestException:
        pass


# ── The host panel's log ─────────────────────────────────────────────
#
# A host used to learn what its machine was doing only from this journal, on
# the machine. The lines its owner should see (a check, what the server made
# of it, a network re-test, an upgrade) also go to the host panel: they queue
# here and are sent with POST /agent/events, at most _HOST_EVENTS_BATCH a
# request. Recording a line never blocks and never raises; sending one never
# runs on the heartbeat. The server cleans what it stores, and no line carries
# a token, a key or an environment value in the first place.

#: Lines kept while the API cannot take them; past this the oldest go first.
_HOST_EVENTS_MAX = 500
#: Lines in one POST /agent/events (the server takes at most 50).
_HOST_EVENTS_BATCH = 50
#: After a send fails, the next try waits this long.
_HOST_EVENTS_RETRY_SEC = 60.0
#: Lines not yet sent when the agent exits to restart into other code (an
#: upgrade or a rollback) are kept beside the agent, with its upgrade markers,
#: and sent by the next run.
_HOST_EVENTS_FILE = ".host-events.json"
#: Levels the server knows.
_HOST_EVENT_LEVELS = ("info", "warn", "error")

_host_events: list[dict] = []
_host_events_lock = threading.Lock()
_host_events_flushing = threading.Lock()
_host_events_retry_at = 0.0
#: Lines dropped because the queue was full, reported with the next line sent.
_host_events_overflow = 0


def host_event(
    kind: str,
    message: str,
    *,
    level: str = "info",
    issue_code: str | None = None,
    data: dict | None = None,
) -> None:
    """Queue one line for the host panel. Never raises, never blocks on the network."""
    global _host_events_overflow
    try:
        event = {
            "at": time.time() + _clock_shift(),
            "kind": str(kind)[:64],
            "level": level if level in _HOST_EVENT_LEVELS else "info",
            "message": str(message)[:2000],
        }
        if issue_code:
            event["issue_code"] = str(issue_code)
        if data:
            event["data"] = dict(data)
        with _host_events_lock:
            _host_events.append(event)
            excess = len(_host_events) - _HOST_EVENTS_MAX
            if excess > 0:
                del _host_events[:excess]
                _host_events_overflow += excess
    except Exception as exc:  # a log line must never fail what it describes
        log.debug("host event %s not queued: %s", kind, exc)


def _requeue_host_events(batch: list[dict]) -> None:
    """Put an unsent batch back in front, still keeping only the newest lines."""
    global _host_events_overflow
    with _host_events_lock:
        merged = batch + _host_events
        excess = len(merged) - _HOST_EVENTS_MAX
        if excess > 0:
            del merged[:excess]
            _host_events_overflow += excess
        _host_events[:] = merged


def flush_host_events(*, timeout: float = 10.0, max_batches: int = 4, force: bool = False) -> int:
    """Send queued lines to the host panel. Returns how many the server took.

    One sender at a time; a call while another is sending returns 0. After a
    failure the queue waits _HOST_EVENTS_RETRY_SEC unless ``force`` (an exit
    for a restart, where this is the last chance). A batch the server rejects
    as malformed, or an API without the endpoint, is dropped rather than
    retried for ever; anything else is kept for the next try.
    """
    global _host_events_retry_at, _host_events_overflow
    if not HOST_ID or not SCHEDULER_URL:
        return 0
    if not force and time.monotonic() < _host_events_retry_at:
        return 0
    if not _host_events_flushing.acquire(blocking=False):
        return 0
    sent = 0
    try:
        for _ in range(max(1, int(max_batches))):
            with _host_events_lock:
                batch = _host_events[:_HOST_EVENTS_BATCH]
                del _host_events[: len(batch)]
                overflow, _host_events_overflow = _host_events_overflow, 0
            if not batch:
                return sent
            if overflow:
                batch[0] = {
                    **batch[0],
                    "data": {**(batch[0].get("data") or {}), "dropped_before": overflow},
                }
            try:
                resp = _api_request(
                    "post",
                    _api_url("/agent/events"),
                    json={"host_id": HOST_ID, "events": batch},
                    headers=_api_headers(),
                    timeout=timeout,
                )
            except Exception as exc:
                _requeue_host_events(batch)
                _host_events_retry_at = time.monotonic() + _HOST_EVENTS_RETRY_SEC
                log.debug("host panel lines not sent (%s); kept for later", type(exc).__name__)
                return sent
            status = getattr(resp, "status_code", 0)
            if 200 <= status < 300:
                sent += len(batch)
                continue
            if status in (400, 404, 405, 410, 413, 422):
                log.debug("host panel lines dropped: the API answered %s", status)
                continue
            _requeue_host_events(batch)
            _host_events_retry_at = time.monotonic() + _HOST_EVENTS_RETRY_SEC
            log.debug("host panel lines not sent (HTTP %s); kept for later", status)
            return sent
        return sent
    finally:
        _host_events_flushing.release()


def flush_host_events_soon() -> None:
    """Send queued lines on a thread of their own, so the caller never waits on the API."""
    with _host_events_lock:
        if not _host_events:
            return
    if _host_events_flushing.locked() or time.monotonic() < _host_events_retry_at:
        return
    try:
        threading.Thread(target=flush_host_events, name="host-events", daemon=True).start()
    except RuntimeError:
        pass


def _host_events_path() -> Path:
    return Path(__file__).resolve().parent / _HOST_EVENTS_FILE


def _save_host_events() -> None:
    """Keep unsent lines on disk for the next run (called before a restart exit)."""
    with _host_events_lock:
        pending = list(_host_events)
    if not pending:
        return
    path = _host_events_path()
    try:
        tmp = path.with_name(path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(pending[-_HOST_EVENTS_MAX:], fh, default=str)
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError) as exc:
        log.debug("host panel lines not saved for the next run: %s", exc)


def _load_host_events() -> int:
    """Queue the lines an earlier run saved before it exited. Returns how many."""
    path = _host_events_path()
    try:
        with open(path, encoding="utf-8") as fh:
            saved = json.load(fh)
    except FileNotFoundError:
        return 0
    except (OSError, ValueError) as exc:
        log.debug("saved host panel lines unreadable: %s", exc)
        saved = []
    with suppress(OSError):
        path.unlink()
    lines = (
        [e for e in saved if isinstance(e, dict) and e.get("kind")]
        if isinstance(saved, list)
        else []
    )
    if lines:
        _requeue_host_events(lines[-_HOST_EVENTS_MAX:])
    return len(lines)


#: systemd starts a worker that exits again within seconds; the panel hears
#: "the GPU is gone" once per this long, not on every restart.
_GPU_LOST_SAY_EVERY_SEC = 1800
_GPU_LOST_MARK = ".gpu-lost-said"


def _gpu_lost_mark_path() -> Path:
    """Beside the agent, with the lines it keeps for its next run."""
    return Path(__file__).resolve().parent / _GPU_LOST_MARK


def _say_gpu_lost(error: str) -> None:
    """Tell the panel the worker is stopping because the GPU did not answer."""
    mark = _gpu_lost_mark_path()
    try:
        if time.time() - mark.stat().st_mtime < _GPU_LOST_SAY_EVERY_SEC:
            return
    except OSError:
        pass
    data: dict = {"error": error[:300], "version": VERSION}
    code = "gpu_lost"
    versions = driver_versions()
    if "mismatch" in error.lower() or (versions is not None and versions[0] != versions[1]):
        # The driver was updated and the machine not restarted: a restart fixes it.
        code = "driver_mismatch"
        if versions is not None:
            data.update(loaded=versions[0], installed=versions[1])
    host_event(
        "agent.gpu_lost",
        f"The worker could not read the GPU and stopped: {error}. It starts again in a few "
        "seconds; the machine shows offline until the GPU answers.",
        level="error",
        issue_code=code,
        data=data,
    )
    _send_host_events_before_exit()
    try:
        mark.touch()
    except OSError:
        pass


def _send_host_events_before_exit() -> None:
    """The last chance before os._exit: try to send, and keep what did not go."""
    try:
        flush_host_events(timeout=5.0, max_batches=2, force=True)
    except Exception:
        pass
    _save_host_events()


# ── Reporting a check ────────────────────────────────────────────────

#: The network test's fields in a report; a network re-test replaces exactly these.
_NETWORK_REPORT_FIELDS = (
    "packet_loss_pct",
    "jitter_ms",
    "throughput_mbps",
    "latency_min_ms",
    "latency_avg_ms",
    "latency_max_ms",
    # Why a part got no reading; a new measurement that read it clears it.
    "ping_error",
    "throughput_error",
)
#: However often the server asks, the network is measured at most this many
#: times in one check, and a wait between two is at most this long.
_NETWORK_RETRY_MAX = 5
_NETWORK_RETRY_WAIT_CAP_SEC = 300


def report_verification(full_report):
    """Submit full verification report to scheduler. Returns the server's answer, or None.

    POST /agent/verify — feeds verification.py's run_verification().
    """
    payload = {
        "host_id": HOST_ID,
        "report": full_report,
    }
    try:
        r = _api_request(
            "post",
            _api_url("/agent/verify"),
            json=payload,
            headers=_api_headers(),
            timeout=15,
        )
        if r.ok:
            result = r.json()
            log.info(
                "Verification result: state=%s score=%.0f",
                result.get("state", "?"),
                result.get("score", 0) or 0,
            )
            return result if isinstance(result, dict) else None
        log.warning("Verification submission failed: %s", r.status_code)
    except (requests.RequestException, ValueError) as e:
        log.warning("Verification report failed: %s", e)
    return None


def _network_retry_asked(result, attempt: int) -> dict | None:
    """The server's request to measure the network again, when it is one to honour."""
    retry = result.get("retry") if isinstance(result, dict) else None
    if not isinstance(retry, dict) or retry.get("check") != "network_quality":
        return None
    try:
        of = int(retry.get("of") or 0)
        after = float(retry.get("after_sec") or 0)
    except (TypeError, ValueError):
        return None
    if attempt >= min(of, _NETWORK_RETRY_MAX):
        return None
    return {"of": of, "after_sec": max(1.0, min(after, float(_NETWORK_RETRY_WAIT_CAP_SEC)))}


def _apply_network_bench(report: dict, net_bench: dict | None) -> None:
    """Replace a report's network figures with a new measurement."""
    for name in _NETWORK_REPORT_FIELDS:
        report.pop(name, None)
    if net_bench:
        report.update(net_bench)


def _network_words(net_bench: dict | None) -> str:
    if not net_bench:
        return "no reading"
    words = "%.1f Mbps, %.1f%% packet loss, %.1f ms jitter" % (
        net_bench.get("throughput_mbps", 0) or 0,
        net_bench.get("packet_loss_pct", 0) or 0,
        net_bench.get("jitter_ms", 0) or 0,
    )
    missing = [
        f"{part}: {net_bench[key]}"
        for part, key in (("ping", "ping_error"), ("download", "throughput_error"))
        if net_bench.get(key)
    ]
    return words + (f" (no reading from {', '.join(missing)})" if missing else "")


def submit_verification(full_report: dict) -> dict | None:
    """Send a check, measuring the network again while the server asks. Returns its answer.

    A report says the agent can re-test (``network_retry``). When only the
    network test fell short, the server answers ``retry`` without saving
    anything; the agent waits, measures the network alone and sends the whole
    report again with the next attempt number, the other six checks' results
    unchanged. It stops when the server stops asking, at the server's ``of``,
    at _NETWORK_RETRY_MAX, or when the agent is shutting down.
    """
    attempt = 1
    while True:
        full_report["network_retry"] = {"supported": True, "attempt": attempt}
        result = report_verification(full_report)
        asked = _network_retry_asked(result, attempt)
        if asked is None:
            break
        wait = asked["after_sec"]
        log.warning(
            "Network test fell short (measurement %d of %d); measuring again in %.0f s",
            attempt,
            asked["of"],
            wait,
        )
        host_event(
            "check.network_retry",
            f"The internet connection test fell short (measurement {attempt} of "
            f"{asked['of']}). Measuring again in {wait:.0f} seconds.",
            level="warn",
            issue_code="network_quality",
            data={"attempt": attempt, "of": asked["of"], "after_sec": wait},
        )
        flush_host_events_soon()
        if _shutdown.wait(wait):
            log.info("Verification not reported again: the agent is shutting down")
            return result
        net_bench = run_network_benchmark()
        _apply_network_bench(full_report, net_bench)
        log.info("  Network, measured again: %s", _network_words(net_bench))
        attempt += 1
    _after_verification(result)
    return result


def _after_verification(result) -> None:
    """Say what the check found: in the journal, in plain words, and on the host panel."""
    if not isinstance(result, dict):
        host_event(
            "check.finished",
            "The check ran but its report did not reach Xcelsior; the next check sends a new one.",
            level="warn",
            data={"state": "unreported"},
        )
        flush_host_events_soon()
        return
    state = str(result.get("state") or "?")
    verified = state == "verified"
    level = logging.INFO if verified else logging.WARNING
    summary = str(result.get("summary") or "")
    if summary:
        log.log(level, "%s", summary)
    issues = result.get("issues")
    for issue in issues[:8] if isinstance(issues, list) else ():
        if not isinstance(issue, dict):
            continue
        steps = issue.get("steps")
        first = f" What to do: {steps[0]}" if isinstance(steps, list) and steps else ""
        log.log(level, "  %s.%s", issue.get("title") or issue.get("code") or "?", first)
    panel_url = str(result.get("panel_url") or "")
    if panel_url and not verified:
        log.log(level, "  Details and fixes: %s", panel_url)
    # The server's issue for each failed layer: it may name a cause more exact
    # than the layer (a missing ping command, not a slow connection).
    layer_codes = {
        str(i["layer"]): str(i["code"])
        for i in (issues if isinstance(issues, list) else ())
        if isinstance(i, dict) and i.get("layer") and i.get("code")
    }
    checks = result.get("checks")
    for check in checks if isinstance(checks, list) else ():
        if not isinstance(check, dict) or not check.get("check_name"):
            continue
        name = str(check["check_name"])
        status = check.get("status")
        if status not in ("pass", "fail", "unknown"):
            status = "pass" if check.get("passed") else "fail"
        measured = str(check.get("actual") or "")
        required = str(check.get("expected") or "")
        words = {"pass": "passed", "fail": "failed", "unknown": "got no reading"}[status]
        message = f"{name}: {words}"
        if measured:
            message += f" (measured {measured}"
            message += f"; needs {required})" if required else ")"
        host_event(
            "check.step",
            message,
            level="info" if status == "pass" else "warn",
            issue_code=layer_codes.get(name, name) if status == "fail" else None,
            data={"layer": name, "status": status, "measured": measured[:300]},
        )
    host_event(
        "check.finished",
        summary or f"Check finished: {state}.",
        level="info" if verified else "warn",
        data={"state": state, "score": result.get("score")},
    )
    flush_host_events_soon()


#: Set while a reverification is in flight. A `reverify` command arriving during
#: one is dropped rather than queued: two concurrent benchmarks contend for the
#: same GPU and both report worse numbers than either would alone, which would
#: deverify a healthy host for being asked twice.
_reverify_running = threading.Event()


#: Set when a reverification was declined because workloads were running. The
#: main loop starts it the moment the host is idle, rather than waiting up to an
#: hour for the sweep to ask again and finding the host busy once more.
_reverify_pending = threading.Event()

#: When a reverification was last deferred because the GPU was in use outside
#: Xcelsior (monotonic), or None; see _run_pending_reverification.
_outside_use_deferred_at: float | None = None

#: The pending request, kept across restarts. In memory only, an agent restart
#: (an upgrade, a reboot) forgot it, and a host that went idle afterwards waited
#: for the next hourly sweep to be asked again.
_REVERIFY_PENDING_PATH = os.path.join(_WORKER_STATE_DIR, "reverify-pending")

#: What the pending request asked for: "network" only while every request
#: waiting asked for the network alone; one asking for the full check wins.
_reverify_pending_scope = "full"


def _set_reverify_pending(scope: str = "full") -> None:
    global _reverify_pending_scope
    if _reverify_pending.is_set() and _reverify_pending_scope == "full":
        scope = "full"
    _reverify_pending_scope = "network" if scope == "network" else "full"
    _reverify_pending.set()
    try:
        os.makedirs(os.path.dirname(_REVERIFY_PENDING_PATH), exist_ok=True)
        with open(_REVERIFY_PENDING_PATH, "w") as fh:
            fh.write(f"{time.time():.0f}\n{_reverify_pending_scope}\n")
    except OSError as e:
        log.debug("reverify: could not record the pending request: %s", e)


def _clear_reverify_pending() -> None:
    global _reverify_pending_scope
    _reverify_pending.clear()
    _reverify_pending_scope = "full"
    try:
        os.unlink(_REVERIFY_PENDING_PATH)
    except FileNotFoundError:
        pass
    except OSError as e:
        log.debug("reverify: could not clear the pending request: %s", e)


def _restore_reverify_pending() -> bool:
    """Pick up a request a previous run deferred. True when one was waiting."""
    global _reverify_pending_scope
    if os.path.exists(_REVERIFY_PENDING_PATH):
        try:
            with open(_REVERIFY_PENDING_PATH, encoding="utf-8") as fh:
                lines = fh.read().split()
        except OSError:
            lines = []
        _reverify_pending_scope = "network" if lines[1:2] == ["network"] else "full"
        _reverify_pending.set()
        log.info("reverify: a request deferred before the restart is still pending")
        return True
    return False


#: Set by run_verification_cycle; the heartbeat loop reports it once known.
_latest_compute_score: float | None = None

#: The last full check that benchmarked every GPU without a failure, so a
#: network-only re-test (reverify scope "network") sends the other six checks'
#: results again instead of running the GPU benchmark, which is the slow part.
#: In memory, and on disk (written by the reverification thread) for a re-test
#: after a restart. {"at": epoch, "version": agent version, "report": {...}}.
_last_full_report: dict | None = None
_FULL_REPORT_PATH = os.path.join(_WORKER_STATE_DIR, "last-full-check.json")
#: How long a full check's GPU results stand in for a new benchmark.
_FULL_REPORT_REUSE_SEC = 24 * 3600


def _remember_full_report(report: dict) -> None:
    global _last_full_report
    kept = {
        k: v for k, v in report.items() if k not in _NETWORK_REPORT_FIELDS and k != "network_retry"
    }
    _last_full_report = {"at": time.time(), "version": VERSION, "report": kept}


def _save_full_report() -> None:
    """Keep the last full check on disk, readable by this host's agent only."""
    record = _last_full_report
    if record is None:
        return
    try:
        os.makedirs(os.path.dirname(_FULL_REPORT_PATH), exist_ok=True)
        tmp = _FULL_REPORT_PATH + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(record, fh, default=str)
        os.replace(tmp, _FULL_REPORT_PATH)
    except (OSError, TypeError, ValueError) as exc:
        log.debug("last full check not saved: %s", exc)


def _recent_full_report(now: float | None = None) -> dict | None:
    """The last full check, when it is from the last day and from this agent version."""
    record = _last_full_report
    if record is None:
        try:
            with open(_FULL_REPORT_PATH, encoding="utf-8") as fh:
                record = json.load(fh)
        except (OSError, ValueError):
            return None
    if not isinstance(record, dict) or not isinstance(record.get("report"), dict):
        return None
    at = record.get("at")
    if not isinstance(at, (int, float)) or isinstance(at, bool):
        return None
    age = (time.time() if now is None else now) - float(at)
    if age < 0 or age > _FULL_REPORT_REUSE_SEC or record.get("version") != VERSION:
        return None
    return record


def _gpu_uuids(identities) -> list[str]:
    return sorted(
        str(i.get("gpu_uuid"))
        for i in identities or ()
        if isinstance(i, dict) and i.get("gpu_uuid")
    )


def _usable_full_report() -> dict | None:
    """The last full check, when a network-only re-test may stand on it.

    Not when it is more than a day old, from another agent version, or when
    the GPUs in the machine are not the ones it benchmarked.
    """
    record = _recent_full_report()
    if record is None:
        return None
    cached = _gpu_uuids(record["report"].get("gpu_identities"))
    if not cached or cached != _gpu_uuids(collect_gpu_identities_for_verification()):
        log.info("reverify: the GPUs are not the ones the last full check measured")
        return None
    return record


def _effective_scope(scope: str) -> str:
    """``network`` only when a recent full check can stand in for the GPU benchmark."""
    if scope != "network":
        return "full"
    if _usable_full_report() is None:
        log.info("reverify: no full check from the last day to reuse; running the full check")
        return "full"
    return "network"


def _age_words(seconds: float) -> str:
    minutes = max(1, int(seconds // 60))
    if minutes < 90:
        return f"{minutes} min"
    return f"{minutes // 60} h"


def _network_only_cycle(record: dict, versions: dict):
    """Measure the network alone and send it with the last full check's GPU results."""
    global _latest_compute_score
    age = time.time() - float(record["at"])
    log.info(
        "Running the network benchmark alone; the GPU results are from the full check %s ago",
        _age_words(age),
    )
    host_event(
        "check.started",
        "Testing the internet connection again. The GPU results are from this machine's "
        f"full check {_age_words(age)} ago.",
        data={"scope": "network", "stage": "network"},
    )
    flush_host_events_soon()
    report = json.loads(json.dumps(record["report"], default=str))
    report["versions"] = versions
    report["reused_full_check_at"] = record["at"]
    net_bench = run_network_benchmark()
    if _shutdown.is_set():
        log.info("Verification not reported: the agent is shutting down")
        return None
    _apply_network_bench(report, net_bench)
    log.info("  Network: %s", _network_words(net_bench))
    submit_verification(report)
    score = float(report.get("tflops") or 0) / 10
    if _latest_compute_score is None:
        _latest_compute_score = score
    return score


def run_verification_cycle(gpu_info: dict, versions: dict, scope: str = "full"):
    """Benchmark this host and submit its verification report. Returns the XCU score.

    **One builder, two callers** — startup and the `reverify` command. Two
    builders would let a scheduled report differ in shape from a startup report,
    and `run_verification`'s checks would then disagree for reasons invisible
    from either side. The server cannot assemble this: PCIe bandwidth,
    temperature under load, packet loss and jitter are facts only the host can measure,
    which is precisely why a stamp goes stale with nothing able to refresh it.

    ``scope="network"`` measures the network alone and reuses the GPU results of
    the last full check (see _usable_full_report); without one it runs the full
    check.
    """
    if scope == "network":
        record = _usable_full_report()
        if record is not None:
            return _network_only_cycle(record, versions)
        log.info("reverify: no full check to reuse; running the full check")
    log.info(
        "Running xcelsior-bench (every GPU at once, %ss sustained load) and the network benchmark...",
        BENCH_SUSTAINED_SEC,
    )
    host_event(
        "check.started",
        f"Checking this machine: every GPU under full load for {BENCH_SUSTAINED_SEC} seconds, "
        "then the internet connection.",
        data={"scope": "full", "stage": "gpu", "seconds": BENCH_SUSTAINED_SEC},
    )
    flush_host_events_soon()
    identities = collect_gpu_identities_for_verification()
    if not identities:
        host_event(
            "check.stage",
            "The driver did not give this machine's GPU serial numbers (neither NVML nor "
            "nvidia-smi answered), so Xcelsior cannot confirm which GPU it is.",
            level="warn",
            issue_code="gpu_identity",
            data={"stage": "identity"},
        )
        flush_host_events_soon()
    global _last_bench_skip
    _last_bench_skip = ""
    benches, waiting, failed = bench_each_gpu(identities)
    if _shutdown.is_set():
        # Exiting stops this run's benchmarks (stop_own_benchmarks), and a run
        # cut short measures the shutdown, not the GPU. The next run benchmarks.
        log.info("Verification not reported: the agent is shutting down")
        return None
    if not benches and not failed:
        if waiting:
            log.info("Benchmark skipped: every GPU is in use outside Xcelsior")
            host_event(
                "check.finished",
                "The check did not run: every GPU is in use by a program outside Xcelsior. "
                "It runs once a GPU is free, or press Check again after closing the program.",
                level="warn",
                issue_code="gpus_busy",
                data={"state": "waiting", "waiting": waiting[:16]},
            )
        else:
            why = _last_bench_skip or "PyTorch/CUDA is not available to the worker"
            log.info("Benchmark skipped (%s)", why)
            host_event(
                "check.finished",
                f"The check could not run the GPU test: {why}.",
                level="error",
                issue_code="bench_not_run",
                data={"state": "not_run", "reason": why[:300]},
            )
        flush_host_events_soon()
        return None
    # Every card failed under load: still reported, so the verification fails
    # with the reason instead of the host waiting on a report that never comes.
    bench: dict = benches[0] if benches else {"tflops": 0}

    global _latest_compute_score
    compute_score = bench.get("tflops", 0) / 10  # XCU
    _latest_compute_score = compute_score
    if benches:
        log.info("GPU Benchmark: %.1f TFLOPS = %.1f XCU", bench["tflops"], compute_score)
        log.info(
            "  CUDA %s | Driver %s | CC %s",
            bench.get("cuda_version", "?"),
            bench.get("driver_version", "?"),
            bench.get("compute_capability", "?"),
        )
        log.info(
            "  PCIe: %.2f GB/s | Peak Temp: %s°C",
            bench.get("pcie_bandwidth_gbps", 0),
            bench.get("gpu_temp_celsius", "?"),
        )
        report_benchmark(bench, gpu_info["gpu_model"])
    host_event(
        "check.stage",
        _gpu_stage_words(benches, failed, waiting)
        + " Testing the internet connection next (under a minute).",
        level="warn" if failed else "info",
        data={
            "stage": "network",
            "gpus_tested": len(benches),
            "gpus_failed": len(failed),
            "gpus_waiting": len(waiting),
        },
    )
    flush_host_events_soon()

    # Network benchmark (ping + throughput to scheduler)
    log.info("Running network quality benchmark...")
    net_bench = run_network_benchmark()
    if net_bench:
        log.info(
            "  Latency: %.1fms avg | Jitter: %.1fms | Loss: %.1f%% | Throughput: %.1f Mbps",
            net_bench.get("latency_avg_ms", 0),
            net_bench.get("jitter_ms", 0),
            net_bench.get("packet_loss_pct", 0),
            net_bench.get("throughput_mbps", 0),
        )
        bench.update(net_bench)

    # Merge benchmark data with security versions for the complete check set.
    # `claimed_*` is this agent's own reading and is kept for the record only:
    # the server compares the measurements with the host's listing, not with
    # what the agent says about itself.
    full_report = {**bench}
    full_report["claimed_gpu_model"] = gpu_info["gpu_model"]
    full_report["claimed_vram_gb"] = gpu_info["total_vram_gb"]
    full_report["versions"] = versions
    # Every card's own run (the first is the one the flat fields describe), the
    # cards that waited for their host to stop using them, the cards whose run
    # failed under load and why, and the machine they are in.
    full_report["benches"] = [b["bench"] for b in benches if isinstance(b.get("bench"), dict)]
    full_report["bench_waiting"] = waiting
    full_report["bench_failed"] = failed
    full_report["concurrent_gpus"] = len(benches) + len(failed)
    try:
        full_report["system"] = collect_system_specs()
    except Exception as exc:
        log.warning("System specs unavailable: %s", exc)
    if identities:
        full_report["gpu_identities"] = identities
        full_report["gpu_uuid"] = identities[0].get("gpu_uuid", "")
        full_report["serial"] = identities[0].get("serial", "")
        log.info(
            "  GPU identity: %s | serial %s",
            ", ".join(i.get("gpu_uuid", "?") for i in identities),
            ", ".join(i.get("serial") or "unavailable" for i in identities),
        )
    else:
        log.warning("  GPU identity unavailable: the server will not verify this host without it")
    if _shutdown.is_set():
        log.info("Verification not reported: the agent is shutting down")
        return None
    if benches and not failed and identities:
        _remember_full_report(full_report)
    submit_verification(full_report)
    return compute_score


def _gpu_stage_words(benches: list[dict], failed: list[dict], waiting: list[str]) -> str:
    """The GPU half of a check, in one sentence for the host panel."""
    parts = []
    if benches:
        first = benches[0]
        figures = [
            f"{float(first['tflops']):.1f} TFLOPS" if first.get("tflops") else "",
            f"peak {first['gpu_temp_celsius']} °C" if first.get("gpu_temp_celsius") else "",
            (
                f"PCIe {float(first['pcie_bandwidth_gbps']):.1f} GB/s"
                if first.get("pcie_bandwidth_gbps")
                else ""
            ),
        ]
        shown = ", ".join(f for f in figures if f)
        count = "GPU" if len(benches) == 1 else f"{len(benches)} GPUs"
        parts.append(f"{count} tested under load" + (f" ({shown})." if shown else "."))
    if failed:
        parts.append(
            f"{len(failed)} GPU{'s' if len(failed) != 1 else ''} stopped under load: "
            f"{failed[0].get('reason') or 'no reason given'}."
        )
    if waiting:
        parts.append(
            f"{len(waiting)} GPU{'s' if len(waiting) != 1 else ''} skipped: in use outside Xcelsior."
        )
    return " ".join(parts) or "GPU test done."


def collect_gpu_identities_for_verification() -> list[dict] | None:
    """Every offered GPU's UUID, board serial and PCI bus id, for the server's baseline.

    Imported here rather than with the other NVML helpers: `nvml_telemetry.py`
    is not one of the sibling modules `upgrade_agent` refreshes, so a host can
    run this agent beside an older copy that lacks the function, and a failed
    name in the shared import above would switch off NVML entirely.
    """
    try:
        from nvml_telemetry import collect_gpu_identities
    except ImportError:
        collect_gpu_identities = None
    if collect_gpu_identities is not None:
        try:
            found = collect_gpu_identities()
            if found:
                return found
        except Exception as exc:
            log.warning("GPU identity via nvml_telemetry failed: %s", exc)
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,serial,pci.bus_id,name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    identities = []
    for line in result.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6 or not parts[1].startswith("GPU-"):
            return None
        if not gpu_is_offered(parts[1]):
            continue
        serial = parts[2]
        if serial.upper() in ("", "[N/A]", "N/A", "0") or serial.startswith("GPU-"):
            serial = ""
        try:
            identities.append(
                {
                    "index": int(parts[0]),
                    "gpu_uuid": parts[1],
                    "serial": serial,
                    "pci_bus_id": parts[3],
                    "model": parts[4],
                    "total_vram_mb": int(float(parts[5])),
                }
            )
        except ValueError:
            return None
    return identities or None


def _reverification_worker(scope: str = "full"):
    # A network-only re-test leaves the GPU alone, so it does not hold the card.
    broker = _gpu_broker if scope != "network" else None
    try:
        if broker is not None:
            # On a shared GPU the benchmark holds the card like a renter would:
            # exclusive of the host's work, never asked to yield, reservations kept.
            from gpu_broker import BrokerError

            try:
                broker.acquire_for_job(
                    "bench",
                    cls="committed",
                    vram_mb=None,
                    exclusive=True,
                    timeout_s=GPU_SHARE_BENCH_WAIT_SEC,
                )
            except BrokerError as exc:
                log.info("reverify: deferred, the shared GPU is busy: %s", exc)
                _set_reverify_pending(scope)
                return
        run_verification_cycle(get_gpu_info(), get_local_versions(), scope=scope)
        _save_full_report()
    except Exception as exc:
        log.warning("scheduled reverification failed: %s", exc)
        host_event(
            "check.finished",
            "The check stopped before it finished; the next check runs it again.",
            level="warn",
            data={"state": "error", "error": type(exc).__name__},
        )
        flush_host_events_soon()
    finally:
        if broker is not None:
            broker.release_job("bench")
        _reverify_running.clear()


def _start_reverification(scope: str = "full", *, asked: bool = False) -> bool:
    """Begin a scheduled reverification, or decline and say why.

    ``scope="network"`` (2.6.5) re-tests the network alone when a full check
    from the last day can stand in for the GPU benchmark (_effective_scope);
    it still waits for Xcelsior's own workloads, whose traffic would be
    measured, but not for the host's own GPU use, which it does not touch.

    **Off the command loop.** Host directive delivery also owns maintenance checks
    and job polling, and the benchmark takes about a minute — running it inline
    would stall this host's ability to notice an operator's stop or eviction.

    **Declined while a job is running.** The benchmark saturates the GPU, so
    running one under a customer's workload would corrupt their timings to
    refresh a stamp. A permanently busy host therefore stays stale, and the
    placement gate says exactly that — which is the honest answer, and better
    than a fresh stamp bought out of someone's paid run.

    **Declined while the GPU is in use outside Xcelsior.** A process the host
    runs for itself (see `gpu_outside_use`) holds memory and compute, so the
    benchmark would measure what that process left over and de-verify sound
    hardware. The server already keeps such a GPU out of placement; the
    benchmark runs once the GPU is free. Memory held by a process the agent
    cannot see still fails the allocatable-VRAM check.
    """
    global _outside_use_deferred_at
    scope = "network" if scope == "network" else "full"
    with _active_lock:
        busy = set(_active_containers)
    # Journaled attempts count too: at startup, before adoption (or while the
    # API is unreachable) _active_containers is still empty although their
    # containers run. Deciding under _v2_attempts_lock makes the check and
    # the flag one step against _handle_start_attempt, which refuses new work
    # while the flag is set.
    with _v2_attempts_lock:
        if _reverify_running.is_set():
            log.info("reverify: a verification is already running — request dropped")
            return False
        busy |= set(_v2_attempts) | set(_v2_starts_in_progress)
        if not busy:
            _reverify_running.set()
    if busy:
        if not _reverify_pending.is_set():
            log.info(
                "reverify: deferred until idle, %d workload(s) on this host (%s). The "
                "benchmark saturates the GPU and would corrupt a paying job's timings.",
                len(busy),
                ", ".join(sorted(busy)[:5]),
            )
        if asked:
            host_event(
                "check.deferred",
                "The check waits until the rental on this machine ends: it loads every GPU at "
                "full power, which would slow the renter's work. It starts by itself once the "
                "machine is idle.",
                issue_code="check_deferred",
                data={"reason": "renting", "workloads": len(busy), "scope": scope},
            )
            flush_host_events_soon()
        _set_reverify_pending(scope)
        return False

    # Holding the flag (so no job starts meanwhile), decide whether a network
    # re-test can stand on the last full check, and list the GPU's processes.
    # Both may shell out, which must not happen under the attempts lock.
    try:
        scope = _effective_scope(scope)
    except Exception as exc:
        log.warning("reverify: could not read the last full check (%s)", type(exc).__name__)
        scope = "full"
    outside = None
    if scope != "network":
        try:
            outside = gpu_outside_use()
        except Exception as exc:
            log.warning("reverify: GPU process listing failed (%s)", type(exc).__name__)
            outside = None
    if outside:
        _reverify_running.clear()
        _outside_use_deferred_at = time.monotonic()
        if not _reverify_pending.is_set():
            log.info(
                "reverify: deferred until the GPU is free: %s. A benchmark under another "
                "process's load measures that process, not the hardware.",
                describe_outside_use(outside),
            )
        if asked:
            host_event(
                "check.deferred",
                f"The check waits until the GPU is free: {describe_outside_use(outside)}. It "
                "starts by itself once the GPU is free.",
                level="warn",
                issue_code="gpus_busy",
                data={"reason": "outside_use", "scope": scope},
            )
            flush_host_events_soon()
        _set_reverify_pending(scope)
        return False

    _clear_reverify_pending()
    try:
        thread = threading.Thread(
            target=_reverification_worker,
            kwargs={"scope": scope},
            name="reverification",
            daemon=True,
        )
        thread.start()
    except RuntimeError:
        _reverify_running.clear()
        _set_reverify_pending(scope)
        raise
    return True


def _run_pending_reverification() -> bool:
    """Start a deferred reverification once the host is idle. True when started.

    Called from the main loop. `_start_reverification` re-checks for workloads
    under the attempts lock, so a job that arrives between this call and the
    start is still seen, and the request stays pending.

    After a deferral for outside GPU use the host is asked again once per
    observation interval, not on every pass: listing GPU processes shells out.
    """
    if not _reverify_pending.is_set():
        return False
    if (
        _outside_use_deferred_at is not None
        and time.monotonic() - _outside_use_deferred_at < _OBSERVATION_INTERVAL_SEC
    ):
        return False
    return _start_reverification(_reverify_pending_scope)


def report_telemetry(metrics):
    """Push periodic GPU telemetry to scheduler.

    POST /agent/telemetry — stores metrics for monitoring and SLA.
    """
    payload = {
        "host_id": HOST_ID,
        "timestamp": time.time(),
        "metrics": metrics,
    }
    try:
        _api_request(
            "post",
            _api_url("/agent/telemetry"),
            json=payload,
            headers=_api_headers(),
            timeout=5,
        )
    except requests.RequestException:
        pass  # Best-effort; don't log every failure


# ── Container Image Cache Manager ─────────────────────────────────────
# Per REPORT_XCELSIOR_TECHNICAL_FINAL.md: pull-based agent enables
# "local image caching" (REPORT_EXCELSIOR_TECHNICAL_2.md §3.4).
# LRU tracking, cache eviction, and idle-time pre-pulling.
# Extracted to worker_image_cache.py; re-imported here so existing
# worker_agent.* call sites (and tests patching worker_agent globals)
# keep working unchanged.
from worker_image_cache import (  # noqa: E402
    IMAGE_CACHE_EVICT_LOW_GB,
    IMAGE_CACHE_MAX_GB,
    _get_local_images,
    _image_cache_index,
    _image_cache_lock,
    _parse_docker_size,
    _total_cache_size_mb,
    cache_evict_lru,
    cache_image_available,
    cache_init,
    cache_prepull_popular,
    cache_track_pull,
    fetch_popular_images,
)


def _image_warmer_report(tried, catalog_total):
    """The warmer's closing line, from what the cache holds after its batch.

    A pre-pull can be skipped (no room under the cache cap or the free-disk
    reserve, a job starting, shutdown) or fail, and the skips log only at debug,
    so the line counts what landed instead of assuming every pull did. On
    2026-12-04 the tower skipped all five images for disk and still logged that
    every catalog image was cached.
    """
    with _image_cache_lock:
        cached = sum(1 for image in tried if image in _image_cache_index)
    if cached == len(tried):
        return f"Image warmer: done — all {catalog_total} catalog images cached"
    return (
        f"Image warmer: cached {cached} of the {len(tried)} images it tried; "
        f"{len(tried) - cached} not pulled (no room under the cache cap or free-disk "
        "reserve, a job started, or the pull failed)"
    )


# ── NFS Support ──────────────────────────────────────────────────────
# Extracted to worker_nfs.py (NFS mounts + hot-mounting volumes into
# running containers); re-imported here for existing call sites/tests.
from worker_nfs import (  # noqa: E402
    MANAGED_VOLUME_HOST_DIR,
    _container_bind,
    _container_unbind,
    _hot_mount_volume,
    _hot_unmount_volume,
    _mount_nfs,
    _unmount_nfs,
    failure_message,
    job_failure_code,
    mount_failure_code,
)

# ── NVMe Model Cache (Cold Start Optimization) ──────────────────────
# Per Phase 3.4: pre-pull model weights to local NVMe cache on first deploy.
# Tiered cache hierarchy: VRAM → NVMe SSD → Network Storage (NFS)
# Extracted to worker_nvme_cache.py; re-imported here for existing call
# sites/tests.
from worker_nvme_cache import (  # noqa: E402
    MODEL_CACHE_MOUNT,
    NVME_CACHE_DIR,
    NVME_CACHE_MAX_GB,
    nvme_cache_evict_lru,
    nvme_cache_has,
    nvme_cache_init,
    nvme_cache_path,
    nvme_cache_size_gb,
    nvme_prepull_model,
    prepare_model_cache,
)

# ── LUKS Encrypted Volume Provisioning ───────────────────────────────
# Per Phase 10.2: encrypted at rest via LUKS with per-volume key.
# Provides cryptographic erasure on volume delete (destroy LUKS key).
# Extracted to worker_luks_volumes.py; re-imported here for existing call
# sites/tests.
from worker_luks_volumes import (  # noqa: E402
    VOLUME_BASE_DIR,
    VOLUME_KEY_DIR,
    _cleanup_partial_volume,
    attach_encrypted_volume,
    destroy_encrypted_volume,
    detach_encrypted_volume,
    provision_encrypted_volume,
)

# ── Serverless worker helpers ────────────────────────────────────────


def _is_serverless_job(job: dict) -> bool:
    return str(job.get("job_type") or "").strip() == "serverless_worker"


def _container_command(command, *, serverless: bool):
    """Return Docker arguments and entrypoint overrides for a noninteractive job."""
    if not isinstance(command, str) or not command.strip():
        return command, []
    stripped = command.strip()
    # Managed engines supply flags to the image's ENTRYPOINT. Running those
    # through sh -c replaces the server with a shell trying to execute --model.
    if serverless and stripped.startswith("-"):
        return shlex.split(stripped), []
    if stripped.startswith("sh -c "):
        stripped = stripped[6:].strip().strip('"').strip("'")
    return ["-c", stripped], ["--entrypoint", "sh"]


def _allocate_host_port_mappings(
    job_id: str, container_ports: list
) -> tuple[dict[str, int], list[str]]:
    """Map container ports to deterministic host ports (55000–59999)."""
    port_map: dict[str, int] = {}
    extra_args: list[str] = []
    _seen: set[int] = set()
    _hports_used: set[int] = set()
    try:
        _base = int(str(job_id)[:4], 16)
    except (ValueError, TypeError):
        _base = 0
    for _p in container_ports:
        try:
            cport = int(_p)
        except (TypeError, ValueError):
            continue
        if cport < 1 or cport > 65535 or cport == 22 or cport in _seen:
            continue
        _seen.add(cport)
        hport = 55000 + (_base + cport) % 5000
        for _attempt in range(5000):
            if hport not in _hports_used:
                break
            hport = 55000 + (hport - 55000 + 1) % 5000
        else:
            log.warning("No free host port for cport=%d; skipping", cport)
            continue
        _hports_used.add(hport)
        extra_args.extend(["-p", f"{hport}:{cport}"])
        port_map[str(cport)] = hport
        log.info("Serverless expose port: host:%d -> container:%d", hport, cport)
    return port_map, extra_args


_SERVERLESS_HEALTH_TIMEOUT_SEC = 600


def _serverless_health_url(host_port: int, health_path: str) -> str:
    path = health_path if str(health_path).startswith("/") else f"/{health_path}"
    return f"http://127.0.0.1:{int(host_port)}{path}"


def _serverless_health_ok(host_port: int, health_path: str) -> bool:
    url = _serverless_health_url(host_port, health_path)
    try:
        resp = requests.get(url, timeout=5)
    except requests.RequestException:
        return False
    if 200 <= resp.status_code < 300:
        log.info("Serverless health OK: %s → %d", url, resp.status_code)
        return True
    return False


def _wait_serverless_health(
    host_port: int, health_path: str, *, timeout_sec: int = 600, ended=None
) -> bool:
    """True once healthy; False on timeout, agent shutdown, or when ``ended()``
    gives a reason to stop waiting (callers tell them apart)."""
    deadline = time.time() + timeout_sec
    while time.time() < deadline and not _shutdown.is_set():
        if _serverless_health_ok(host_port, health_path):
            return True
        if ended is not None and ended():
            return False
        time.sleep(3)
    if not _shutdown.is_set():
        log.error(
            "Serverless health check timed out: %s", _serverless_health_url(host_port, health_path)
        )
    return False


def _serverless_wait_ended(auth: dict) -> str:
    """Why a warming worker's health is no longer worth waiting for, or "".

    The wait used to run its full ten minutes after the server had stopped the
    worker or its container had died, then report a health failure for an
    attempt that was already over (2026-12-08, every drained cold start).
    """
    job_id = auth["job_id"]
    with _v2_attempts_lock:
        if _v2_attempts.get(job_id) is not auth:
            return "the attempt is no longer this one"
    if auth["stop"].is_set():
        return "the attempt is being stopped"
    # Only an exited container: a missing one is not proof (see
    # _v2_fail_serverless_health), and the wait's timeout still settles it.
    state, _exit_code, label = _v2_container_state(job_id, auth["container_name"])
    if state == "exited" and label == auth["attempt_id"]:
        return "its container has exited"
    return ""


def _v2_fail_serverless_health(auth: dict, error: str) -> None:
    """Settle a serverless worker that never became healthy.

    The failed outcome is journaled before the container is removed. Without
    it, an exit monitor finds the container missing, which is not proof of
    failure, and waits forever while renewals keep the lease and its GPUs.
    """
    job_id = auth["job_id"]
    with _v2_attempts_lock:
        if _v2_attempts.get(job_id) is not auth:
            return
        auth.pop("serverless_health", None)
        auth["pending_terminal_report"] = {
            "status": "failed",
            "failure_code": "serverless_health_failed",
        }
        if not _v2_journal_save():
            log.error("Serverless health failure for job %s could not be journaled", job_id)
    log.error("Serverless worker %s unhealthy: %s", job_id, error)
    _kill_container(auth["container_name"])
    # On a lost response the exit monitor retries the journaled failure.
    report_job_status(
        job_id,
        "failed",
        error_message=error,
        policy_reason="serverless_health_failed",
        expected_v2_auth=auth,
    )


# ── Container Lifecycle ──────────────────────────────────────────────

_V2_RUNNING_METADATA = ("container_id", "container_name", "ssh_port", "interactive")


def _v2_report_running(auth: dict, **metadata) -> bool:
    """Report `running` with the intent journaled first, for every job type.

    The server sets ``started_at``, and with it metering, only on this
    transition. While ``running_report_pending`` is journaled the exit
    monitor re-sends a lost report with the same runtime metadata (merged
    across reports, so an interactive SSH port is not lost either).
    """
    job_id = auth["job_id"]
    with _v2_attempts_lock:
        if _v2_attempts.get(job_id) is not auth:
            return False
        auth["running_report_pending"] = True
        auth["running_report_metadata"] = {
            **(auth.get("running_report_metadata") or {}),
            **{k: v for k, v in metadata.items() if k in _V2_RUNNING_METADATA and v is not None},
        }
        _v2_journal_save()
    confirmed = report_job_status(job_id, "running", expected_v2_auth=auth, **metadata)
    if confirmed:
        with _v2_attempts_lock:
            if _v2_attempts.get(job_id) is auth:
                auth["running_report_pending"] = False
                auth.pop("running_report_metadata", None)
                if isinstance(auth.get("automatic_resume"), dict):
                    # Only a job the renter sees running is ever paused.
                    auth["automatic_resume"]["live"] = True
                _v2_journal_save()
    return confirmed


#: Pauses between retries of an unconfirmed `starting` report (about 15 s).
_V2_STARTING_RETRY_DELAYS_SEC = (1, 2, 4, 8)


def _v2_confirm_starting(job_id: str, auth: dict) -> bool:
    """Confirm `starting` before any setup, and never strand a claimed attempt.

    An unconfirmed report is retried while the attempt is still this
    process's authority. If it stays unconfirmed, the attempt is failed
    through the durable terminal path (journaled pending report plus exit
    monitor), so it settles once the API answers. Returning without either
    left the renewal loop holding the lease and GPUs with nothing running.
    """
    delays = list(_V2_STARTING_RETRY_DELAYS_SEC)
    while True:
        if report_job_status(job_id, "starting", host_id=HOST_ID, expected_v2_auth=auth):
            return True
        with _v2_attempts_lock:
            stop = auth.get("stop")
            current = _v2_attempts.get(job_id) is auth and not (stop and stop.is_set())
        # Fenced: the report path already stopped and forgot it. Shutdown:
        # restart adoption owns the attempt, which never started a container.
        if not current or _shutdown.is_set():
            return False
        if not delays:
            break
        if _shutdown.wait(delays.pop(0)):
            return False
    report_job_status(
        job_id,
        "failed",
        error_message="starting transition could not be confirmed",
        policy_reason="starting_unconfirmed",
        expected_v2_auth=auth,
    )
    return False


def run_job(job):
    """Execute a job in a hardened Docker container.

    Lifecycle:
      1. Mount NFS volume (if configured)
      1b. Attach encrypted volumes (if specified)
      2. Pull/verify image
      3. Build secure Docker args (from security.py)
      4. Start container
      5. Apply egress rules
      6. Monitor until completion
      7. Report final status
      8. Unmount NFS (if mounted)
      8b. Detach encrypted volumes
    """
    job_id = job.get("job_id", "unknown")
    v2_attempt_id = str(job.get("_v2_attempt_id") or "")
    container_name = str(job.get("_v2_container_name") or "")
    with _v2_attempts_lock:
        authority = _v2_attempts.get(job_id)
    if (
        not v2_attempt_id
        or not container_name
        or authority is None
        or authority.get("attempt_id") != v2_attempt_id
        or authority.get("fencing_token") != job.get("_v2_fencing_token")
        or authority.get("container_name") != container_name
    ):
        log.error("Job %s: no matching local fenced authority; refusing execution", job_id)
        return

    def report_status(*args, **kwargs):
        return report_job_status(*args, expected_v2_auth=authority, **kwargs)

    job_name = job.get("name", "unnamed")
    image = job.get("image", job.get("docker_image", ""))
    command = job.get("command")
    env_vars = job.get("environment", {}) or {}
    # P1.4: inject platform env AFTER user env so the reserved XCELSIOR_* keys
    # always win (user containers cannot spoof job id / owner / api url).
    try:
        _gpu_info_for_env = get_gpu_info()
    except Exception:
        _gpu_info_for_env = {}
    env_vars = {**env_vars, **build_platform_env(job, _gpu_info_for_env)}
    volumes = job.get("volumes", [])

    # Shared workload mounts must be part of immutable admission. Host-wide
    # legacy defaults cannot add a dataset mount to a job that requested none.
    nfs_server = job.get("nfs_server") or ""
    nfs_path = job.get("nfs_path") or ""
    nfs_mount_point = job.get("nfs_mount_point") or "/mnt/xcelsior-nfs"
    nfs_mounted = False
    log_fwd = None
    is_interactive = bool(job.get("interactive", False))
    is_serverless = _is_serverless_job(job)
    if is_serverless:
        is_interactive = False

    if not image:
        log.error("Job %s has no image specified — skipping", job_id)
        report_status(job_id, "failed")
        return

    # ── Requeue guard: stop old container if this job was already running ──
    with _active_lock:
        if job_id in _active_containers:
            log.info("Job %s already has active container — stopping for requeue", job_id)
            del _active_containers[job_id]
    _kill_container(container_name)  # No-op if container doesn't exist
    _remove_container(container_name)  # Force remove stale container to prevent name conflict
    time.sleep(2)  # Let old monitor thread notice removal and exit

    log.info("Starting job %s (%s) — image=%s", job_id, job_name, image)

    # The start handler already claimed this attempt's lease and armed its
    # native renewal loop. Confirm the starting transition before setup.
    if not _v2_confirm_starting(job_id, authority):
        log.error("Job %s: fenced starting report failed — refusing container setup", job_id)
        return

    with _active_lock:
        _active_containers[job_id] = container_name

    encrypted_ws_vid = None
    current_stage = "preparing instance"

    # A whole-machine rental holds every GPU on the host before any container/IO setup.
    whole_machine = bool(job.get("host_exclusive"))
    try:
        if whole_machine:
            log.info("Job %s rents the whole machine — holding every GPU on it", job_id)
            from hardware_isolation import acquire_scope

            intent = {"kind": "paid_hardware", "gpu_uuids": list(authority["gpu_device_uuids"])}
            _v2_resource_intent(authority, "exclusive", intent)
            try:
                hold = {
                    "ok": True,
                    "hardware_scope": acquire_scope(intent["gpu_uuids"], physical_host=True),
                }
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                hold = {"ok": False, "error": str(exc)}
            authority["_exclusive_state"] = hold
            if not hold.get("ok"):
                authority["resources"].pop("exclusive", None)
                _v2_journal_save()
                err = hold.get("error", "unknown")
                log.error("Job %s: whole-machine GPU hold failed: %s", job_id, err)
                # hosts/ladder.py classifies this text as a host hardware fault.
                report_status(
                    job_id,
                    "failed",
                    error_message=f"exclusive_gpu acquire failed: {err}",
                    policy_reason="host_gpu_unavailable",
                )

                return

        # 0. Mount legacy shared NFS (models/datasets). Skip when managed
        # volume_ids are present — those mount per-volume under /mnt/xcelsior-volumes/{id}.
        # Also skip interactive instances (30s mount timeout blocks SSH startup).
        has_managed_volumes = bool(job.get("volume_ids"))
        job_requires_nfs = bool(
            job.get("require_nfs") or job.get("nfs_server") or job.get("nfs_path")
        )
        if job_requires_nfs and not has_managed_volumes and not (nfs_server and nfs_path):
            err = "required NFS configuration incomplete"
            log.error("Job %s aborting — %s", job_id, err)
            report_status(job_id, "failed", error_message=err)

            return
        if (
            nfs_server
            and nfs_path
            and not has_managed_volumes
            and (not is_interactive or job_requires_nfs)
        ):
            # The legacy shared-dataset mount has exactly one mount point. The
            # managed root is reserved for `volume_ids` the control plane
            # validated (mounted in 0c); a spec must never be able to name a
            # managed volume's path here and bind it into its container.
            if os.path.normpath(nfs_mount_point) != worker_privileged.NFS_SHARED_MOUNT:
                err = "legacy NFS mount point is reserved; attach storage with volume_ids"
                log.error("Job %s aborting — %s (%s)", job_id, err, nfs_mount_point)
                report_status(job_id, "failed", error_message=err)

                return
            _v2_resource_intent(authority, "nfs_mounts", nfs_mount_point)
            nfs_mounted = _mount_nfs(nfs_server, nfs_path, nfs_mount_point)
            if nfs_mounted:
                log.info("NFS mounted: %s:%s → %s", nfs_server, nfs_path, nfs_mount_point)
                volumes = list(volumes) + [f"{nfs_mount_point}:/data/nfs:rw"]
            else:
                _v2_cancel_mount_intent(authority, nfs_mount_point)
                if job_requires_nfs:
                    code = job_failure_code(
                        [mount_failure_code(nfs_mount_point)], "host_nfs_mount_failed"
                    )
                    err = failure_message("required NFS mount failed", code)
                    log.error("Job %s aborting — %s", job_id, err)
                    report_status(job_id, "failed", error_message=err, policy_reason=code)

                    return
                log.warning("NFS mount failed — optional shared storage unavailable")

        # 0b. Attach encrypted volumes (if specified)
        failed_encrypted_vol_ids: list[str] = []
        for vol in job.get("encrypted_volumes", []):
            vol_id = vol.get("volume_id")
            vol_mount = vol.get("mount_path", f"/data/vol-{vol_id[:8]}")
            vol_mode = vol.get("mode", "rw")
            if vol_id:
                _v2_resource_intent(authority, "encrypted_volumes", vol_id)
                mount_path = attach_encrypted_volume(vol_id)
                if mount_path:
                    volumes = list(volumes) + [f"{mount_path}:{vol_mount}:{vol_mode}"]
                    log.info("Encrypted volume %s attached at %s", vol_id, vol_mount)
                else:
                    log.error("Encrypted volume %s attach failed", vol_id)
                    failed_encrypted_vol_ids.append(str(vol_id))

        if failed_encrypted_vol_ids:
            err = "required encrypted volume attach failed: " + ", ".join(failed_encrypted_vol_ids)
            log.error("Job %s aborting — %s", job_id, err)
            report_status(
                job_id, "failed", error_message=err, policy_reason="host_volume_mount_failed"
            )

            return

        # 0c. Mount managed volumes (volume_ids from job payload)
        # Prefer API-injected nfs_server (prod Mac appliance); fall back to worker env.
        nfs_vol_server = job.get("nfs_server") or os.environ.get("XCELSIOR_NFS_SERVER", "")
        nfs_vol_export_base = os.environ.get("XCELSIOR_NFS_EXPORT_BASE", "/exports/volumes")
        vol_mount_paths = job.get("volume_mounts", {})  # vid → container path from API
        required_volume_ids = list(job.get("volume_ids") or [])
        failed_volume_ids: list[str] = []
        # Why each managed volume failed to mount ("" when not clear).
        failed_volume_causes: list[str] = []

        def mount_managed_volume(vid: str, container_path: str) -> bool:
            nonlocal volumes
            vol_host_mount = f"/mnt/xcelsior-volumes/{vid}"
            vol_nfs_path = f"{nfs_vol_export_base}/{vid}"
            if not nfs_vol_server:
                log.error("Managed volume %s: NFS server not configured", vid)
                failed_volume_causes.append("")
                return False
            _v2_resource_intent(authority, "nfs_mounts", vol_host_mount)
            if _mount_nfs(nfs_vol_server, vol_nfs_path, vol_host_mount):
                volumes = list(volumes) + [f"{vol_host_mount}:{container_path}:rw"]
                log.info("Managed volume %s mounted: %s → %s", vid, vol_host_mount, container_path)
                return True
            _v2_cancel_mount_intent(authority, vol_host_mount)
            failed_volume_causes.append(mount_failure_code(vol_host_mount))
            log.error("Managed volume %s mount failed", vid)
            return False

        # A managed engine's model cache stays on this host when it can (made
        # after the image is pulled, below). The NFS cache volume it replaces is
        # then never mounted; it is the fallback when the host copy cannot be made.
        model_cache = job.get("model_cache") if isinstance(job.get("model_cache"), dict) else {}
        wants_model_cache = model_cache.get("mount") == MODEL_CACHE_MOUNT and bool(
            model_cache.get("key")
        )
        deferred_cache_vid = str(model_cache.get("replaces_volume_id") or "")
        if not (
            wants_model_cache
            and deferred_cache_vid in required_volume_ids
            and vol_mount_paths.get(deferred_cache_vid) == MODEL_CACHE_MOUNT
        ):
            deferred_cache_vid = ""
        _vol_idx = 0
        for vid in required_volume_ids:
            # Determine container mount path — from payload or auto-assign
            container_path = vol_mount_paths.get(vid)
            if not container_path:
                container_path = "/workspace" if _vol_idx == 0 else f"/workspace/vol-{_vol_idx}"
            _vol_idx += 1
            if vid == deferred_cache_vid:
                continue
            if not mount_managed_volume(vid, container_path):
                failed_volume_ids.append(vid)

        if required_volume_ids and failed_volume_ids:
            code = job_failure_code(failed_volume_causes, "host_volume_mount_failed")
            err = failure_message(
                f"required volume mount failed: {', '.join(failed_volume_ids)}", code
            )
            log.error("Job %s aborting — %s", job_id, err)
            report_status(job_id, "failed", error_message=err, policy_reason=code)

            return

        # 0d. Encrypted workspace (ephemeral LUKS volume on GPU host)
        if job.get("encrypted_workspace"):
            encrypted_ws_vid = (
                "ws-" + hashlib.sha256(f"{job_id}:{v2_attempt_id}".encode()).hexdigest()[:40]
            )
            _v2_resource_intent(authority, "workspaces", encrypted_ws_vid)
            ws_size_gb = 20  # Default ephemeral workspace size
            if provision_encrypted_volume(encrypted_ws_vid, ws_size_gb):
                ws_mount = os.path.join(VOLUME_BASE_DIR, encrypted_ws_vid)
                # Ensure container user can write
                subprocess.run(["chmod", "1777", ws_mount], capture_output=True, timeout=10)
                volumes = list(volumes) + [f"{ws_mount}:/workspace:rw"]
                log.info(
                    "Encrypted workspace provisioned for job %s: %dGB LUKS at %s",
                    job_id,
                    ws_size_gb,
                    ws_mount,
                )
                _push_log_lines(
                    job_id,
                    [
                        {
                            "message": "Encrypted workspace ready (LUKS2+AES-256)",
                            "level": "info",
                            "timestamp": time.time(),
                        }
                    ],
                )
            else:
                log.error("Encrypted workspace provisioning failed for job %s — aborting", job_id)
                report_status(
                    job_id,
                    "failed",
                    error_message="encrypted workspace provisioning failed",
                    policy_reason="host_workspace_failed",
                )

                return

        # 1. Pull image (with cache tracking + LRU eviction)
        current_stage = "pulling image"
        # A stored disk is pulled by the digest the control plane recorded from
        # the disk registry, with a token for that one repository; it is the
        # image's own container, committed, so its signature was checked when
        # the instance first started.
        disk_pull_config = str(job.get("_disk_pull_config") or "")

        if job.get("require_image_signature") and not disk_pull_config:
            cosign = shutil.which("cosign")
            public_key = str(
                job.get("image_signature_key") or os.environ.get("XCELSIOR_COSIGN_PUBLIC_KEY", "")
            ).strip()
            if not cosign or not public_key:
                err = "required image signature verifier/key is unavailable"
                report_status(job_id, "failed", error_message=err)

                return
            verified = subprocess.run(
                [cosign, "verify", "--key", public_key, image],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if verified.returncode != 0:
                err = "required image signature verification failed"
                log.error("Job %s: %s: %s", job_id, err, verified.stderr[:300])
                report_status(
                    job_id, "failed", error_message=err, policy_reason="image_signature_failed"
                )

                return

        # Check if image already cached — skip eviction + pull if so. A
        # restored disk is private: it is never read from or written to the
        # shared cache index, so it is always pulled with its own token.
        image_already_cached = False if disk_pull_config else cache_image_available(image)

        if image_already_cached:
            if disk_pull_config:
                shutil.rmtree(disk_pull_config, ignore_errors=True)
            log.info("Image %s already cached — skipping pull", image)
            _push_log_lines(
                job_id,
                [
                    {
                        "message": f"Image {image} (cached ✓)",
                        "level": "info",
                        "timestamp": time.time(),
                    }
                ],
            )
            cache_track_pull(image)
        else:
            cache_evict_lru(exclude_images={image})  # Evict before pulling — protect job's image
            log.info("Pulling image %s...", image)
            pulling = (
                "Restoring the instance's stored disk…"
                if disk_pull_config
                else f"Pulling image {image}…"
            )
            _push_log_lines(
                job_id,
                [{"message": pulling, "level": "info", "timestamp": time.time()}],
            )

            with _image_pull_lock:
                pull_proc = subprocess.Popen(
                    (
                        ["docker", "--config", disk_pull_config, "pull", image]
                        if disk_pull_config
                        else registry_docker_cmd("pull", image)
                    ),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                pull_last_send = time.time()
                pull_lines = []
                pull_tail = ""
                for raw_line in pull_proc.stdout:
                    line = raw_line.rstrip("\n")
                    if not line:
                        continue
                    pull_tail = line
                    # Send pull progress to API every 3 seconds (avoid flooding)
                    now = time.time()
                    if now - pull_last_send >= 3.0:
                        pull_lines.append({"message": line, "level": "info", "timestamp": now})
                        _push_log_lines(job_id, pull_lines)
                        pull_lines = []
                        pull_last_send = now
                    else:
                        pull_lines.append({"message": line, "level": "info", "timestamp": now})
                # Flush remaining
                if pull_lines:
                    _push_log_lines(job_id, pull_lines)

                pull_rc = pull_proc.wait(timeout=1800)
            if disk_pull_config:
                shutil.rmtree(disk_pull_config, ignore_errors=True)
            if pull_rc != 0 and disk_pull_config:
                err = f"The instance's stored disk could not be restored on this host (exit {pull_rc})"
                log.error(
                    "Disk restore failed for %s (exit %d): %s", image, pull_rc, pull_tail[:300]
                )
                _push_log_lines(
                    job_id, [{"message": err, "level": "error", "timestamp": time.time()}]
                )
                # The run never started: the instance stays stopped with its disk.
                report_status(
                    job_id, "failed", error_message=err, policy_reason="disk_restore_failed"
                )
                return
            if pull_rc != 0:
                err = _pull_failure_message(pull_rc, pull_tail)
                log.error("Image pull failed for %s (exit %d): %s", image, pull_rc, pull_tail[:300])
                _push_log_lines(
                    job_id,
                    [
                        {
                            "message": err,
                            "level": "error",
                            "timestamp": time.time(),
                        }
                    ],
                )
                report_status(
                    job_id,
                    "failed",
                    error_message=err,
                    policy_reason=_pull_failure_code(pull_tail),
                )
                return

            # Track in LRU cache index — never a restored disk (private).
            if not disk_pull_config:
                local_images = _get_local_images()
                cache_track_pull(image, local_images.get(image, 0))

        # 2. Determine runtime
        gpu_info = get_gpu_info()
        runtime_name = "runc"
        is_interactive = bool(job.get("interactive", False))
        required_runtime = str(job.get("required_runtime") or "").strip().lower()
        if required_runtime in ("gvisor", "runsc"):
            if has_managed_volumes or wants_model_cache or is_interactive:
                err = (
                    "required gVisor runtime is incompatible with this "
                    "interactive/managed-volume workload"
                )
                report_status(job_id, "failed", error_message=err)

                return
            if not is_gvisor_available():
                err = "required gVisor runtime is unavailable"
                report_status(
                    job_id, "failed", error_message=err, policy_reason="host_runtime_unavailable"
                )

                return
            runtime_name = "runsc"
            log.info("Runtime: runsc (hard requirement)")
        elif required_runtime and required_runtime != "runc":
            err = f"unsupported required runtime: {required_runtime}"
            report_status(job_id, "failed", error_message=err)

            return
        elif has_managed_volumes or wants_model_cache:
            # A managed engine ran on runc with its NFS cache volume; its
            # host-local cache keeps it there.
            log.info("Runtime: runc (managed volume or model cache mount)")
        elif PREFER_GVISOR and not is_interactive:
            runtime_name, reason = recommend_runtime(gpu_info["gpu_model"])
            log.info("Runtime: %s (%s)", runtime_name, reason)
        elif is_interactive:
            log.info("Runtime: runc (interactive GPU — gVisor nvproxy incompatible)")

        # Multi-GPU: get requested GPU count from job
        num_gpus = job.get("num_gpus", 1) or 1
        if num_gpus > 1:
            log.info("Multi-GPU job: requesting %d GPUs", num_gpus)

        # 3. Build secure Docker args
        # Container-side SSH port is always 22 (OpenSSH default). The
        # `ssh_port` we report back to the control plane is the PUBLIC
        # host port users connect to — if we read it back here from the
        # job payload on a requeue we'd end up with `-p 14096:14096`
        # and sshd (listening on 22) would refuse the gateway's relay,
        # producing "Connection closed by <vps>" on the client. See
        # incident 2026-04-23. Keep this value hardcoded.
        ssh_port = 22

        # Interactive mode: override entrypoint to keep container alive
        # and expose SSH port for user access
        extra_docker_args = []
        # Phase 5 (§11.4): attempt-specific container identity. Labels
        # let restart adoption verify a container belongs to the exact
        # attempt it holds authority for — same job, different fence,
        # different container.
        _v2_attempt = job.get("_v2_attempt_id")
        container_labels = {
            "xcelsior.managed": "true",
            "xcelsior.job_id": job_id,
            "xcelsior.container_name": container_name,
        }
        if _v2_attempt:
            v2_labels = {
                "xcelsior.attempt_id": str(_v2_attempt),
                "xcelsior.fencing_token": str(job.get("_v2_fencing_token") or ""),
                "xcelsior.spec_hash": str(job.get("_v2_spec_hash") or ""),
                # Transitional aliases consumed by the Phase 6 observation
                # parser on already-enrolled workers.
                "ai.xcelsior.managed": "true",
                "ai.xcelsior.job_id": job_id,
                "ai.xcelsior.attempt_id": str(_v2_attempt),
                "ai.xcelsior.fencing_token": str(job.get("_v2_fencing_token") or ""),
                "ai.xcelsior.spec_hash": str(job.get("_v2_spec_hash") or ""),
            }
            container_labels.update(v2_labels)
        port_map: dict[str, int] = {}
        effective_command = command
        if is_serverless:
            http_port = int(job.get("http_port") or 8080)
            _sl_ports = job.get("exposed_ports") or [http_port]
            port_map, _sl_port_args = _allocate_host_port_mappings(job_id, list(_sl_ports))
            extra_docker_args.extend(_sl_port_args)
        if effective_command and not is_interactive:
            effective_command, entrypoint_args = _container_command(
                effective_command,
                serverless=is_serverless,
            )
            extra_docker_args.extend(entrypoint_args)
            effective_command = _with_gpu_memory_budget(
                effective_command, job, serverless=is_serverless
            )
        if is_interactive:
            log.info("INTERACTIVE MODE for job %s — container will stay running", job_id)
            # --- Interactive terminal UI (stdout banner + status notes) ---
            # This whole section is LOCKED at TERMINAL_UI_VERSION = "v3" per
            # user approval on 2026-04-22. Do not edit the echo lines, the
            # final 'Terminal ready …' summary lines, or the 'Tip:'/'SSH
            # daemon …'/'OpenSSH server …' notes without bumping the version
            # marker AND updating tests/test_terminal_ui_v1.py in lockstep.
            TERMINAL_UI_VERSION = "v3"  # noqa: F841 — referenced by tests via regex
            # Override entrypoint with an init script that prints startup info
            # (forwarded to UI via LogForwarder) then keeps the container alive.
            init_script = (
                "echo '[xcelsior] Initialising interactive instance…';"
                "echo '[xcelsior] GPU:' $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'not detected');"
                "echo '[xcelsior] CUDA:' $(nvcc --version 2>/dev/null | grep -oP 'release \\K[0-9.]+' || echo 'N/A');"
                "echo '[xcelsior] Python:' $(python3 --version 2>/dev/null || python --version 2>/dev/null || echo 'N/A');"
                "echo '[xcelsior] PyTorch:' $(python3 -c 'import torch;print(torch.__version__)' 2>/dev/null || echo 'N/A');"
                "echo '[xcelsior] Setting up SSH…';"
                "exec tail -f /dev/null"
            )
            extra_docker_args.extend(["--entrypoint", "sh"])
            effective_command = ["-c", init_script]
            # Expose SSH port (map to a unique host port based on job_id hash)
            host_port = 10000 + (int(job_id[:4], 16) % 55000)
            extra_docker_args.extend(["-p", f"{host_port}:{ssh_port}"])
            # P2.1: bind-mount host-side tools dir (rsync, git, etc) read-only
            # so interactive instances have these on $PATH without paying an
            # apt-install tax at boot. We skip the mount when the dir doesn't
            # exist on the host so unprovisioned dev machines still work.
            host_tools_dir = os.environ.get(
                "XCELSIOR_TOOLS_DIR", os.path.join(_WORKER_STATE_DIR, "tools")
            )
            try:
                if os.path.isdir(host_tools_dir):
                    extra_docker_args.extend(["-v", f"{host_tools_dir}:/opt/xcelsior/bin:ro"])
                    log.info("Mounted host tools: %s -> /opt/xcelsior/bin (ro)", host_tools_dir)
            except Exception as e:
                log.debug("Tools mount skipped: %s", e)
            # P2.1: publish user-requested HTTP ports. We allocate each host
            # port deterministically in the 55000-59999 range so the public
            # reverse proxy (P2.2) can resolve {job}-{port}.xcelsior.ca without
            # a lookup. Port 22 is reserved — validated at the API boundary.
            _user_ports = job.get("exposed_ports") or []
            # P2.2: capture the final {container_port: host_port} mapping so
            # we can report it back after docker run succeeds. The API uses
            # this to serve `/instances/{id}/expose` and the nginx internal
            # route lookup — without this, collisions from the linear probe
            # are invisible to the control plane.
            if isinstance(_user_ports, (list, tuple)):
                _seen: set[int] = set()
                _hports_used: set[int] = set()
                try:
                    _base = int(job_id[:4], 16)
                except (ValueError, TypeError):
                    _base = 0
                for _p in _user_ports:
                    try:
                        cport = int(_p)
                    except (TypeError, ValueError):
                        continue
                    # Port 22 is reserved for our SSH gateway path — silently
                    # skip if a user re-lists it in exposed_ports rather than
                    # erroring (RunPod / Vast both treat 22 as implicit SSH).
                    if cport < 1 or cport > 65535 or cport == 22 or cport in _seen:
                        continue
                    _seen.add(cport)
                    # Linear-probe to avoid host-port collisions when two
                    # different cports hash to the same hport (rare but real
                    # — without this, the second -p silently shadows the
                    # first and the user sees a confusing "port already
                    # bound" error from dockerd).
                    hport = 55000 + (_base + cport) % 5000
                    for _attempt in range(5000):
                        if hport not in _hports_used:
                            break
                        hport = 55000 + (hport - 55000 + 1) % 5000
                    else:
                        log.warning("No free host port for cport=%d; skipping", cport)
                        continue
                    _hports_used.add(hport)
                    extra_docker_args.extend(["-p", f"{hport}:{cport}"])
                    port_map[str(cport)] = hport
                    log.info("Expose port: host:%d -> container:%d", hport, cport)
            # Interactive containers need writable filesystem for SSH
            # Remove --read-only and add writable tmpfs for home/ssh
            extra_docker_args.extend(
                [
                    "-w",
                    "/workspace",
                    "--tmpfs",
                    "/home:rw,size=1g",
                    "--tmpfs",
                    "/run:rw,size=64m",
                    "--tmpfs",
                    "/var/log:rw,size=256m",
                ]
            )
            log.info("SSH port mapping: host:%d → container:%d", host_port, ssh_port)

        # Tenant egress: restricted jobs join the isolated bridge and reach the
        # internet only through the allowlisting proxy. Checked here, at the
        # last moment, so a host whose isolation broke never starts one open.
        try:
            from egress_isolation import EgressUnavailable, launch_args

            egress_args, env_vars = launch_args(job, env_vars)
        except (ImportError, EgressUnavailable) as exc:
            log.error("Job %s not started: egress isolation unavailable: %s", job_id, exc)
            report_status(
                job_id,
                "failed",
                error_message=(
                    "This machine could not start your instance with its network "
                    "protection in place. Launch it again to use another machine."
                ),
            )

            return
        extra_docker_args.extend(egress_args)

        model_cache_volume = None
        if wants_model_cache:
            current_stage = "preparing the model cache"
            model_cache_volume = prepare_model_cache(
                str(model_cache["key"]),
                image,
                docker_root=_docker_storage_info()["root"],
                state_path=os.path.join(_WORKER_STATE_DIR, "model_caches.json"),
            )
            if model_cache_volume:
                log.info(
                    "Model cache on this host: %s at %s", model_cache_volume, MODEL_CACHE_MOUNT
                )
            elif not (
                deferred_cache_vid and mount_managed_volume(deferred_cache_vid, MODEL_CACHE_MOUNT)
            ):
                err = "the model cache could not be made on this host"
                log.error("Job %s aborting — %s", job_id, err)
                report_status(
                    job_id, "failed", error_message=err, policy_reason="host_volume_mount_failed"
                )
                return

        writable_home = None
        if not is_interactive:
            writable_home = batch_home_to_cover(image, env_vars)
            if writable_home and any(
                str(v).split(":")[1:2] == [writable_home] for v in (volumes or [])
            ):
                writable_home = None  # the job mounts its own volume there
            if writable_home:
                log.info(
                    "Batch home %s: an empty writable tmpfs (the root is read-only)", writable_home
                )

        docker_args = build_secure_docker_args(
            image=image,
            container_name=container_name,
            gpu=True,
            num_gpus=num_gpus,
            gpu_device_uuids=authority.get("gpu_device_uuids"),
            runtime=runtime_name,
            environment=env_vars,
            volumes=volumes,
            labels=container_labels,
            command=effective_command,
            extra_args=extra_docker_args if extra_docker_args else None,
            interactive=is_interactive,
            memory_share=_memory_share(num_gpus),
            disk_quota_gb=container_disk_quota_gb(is_interactive),
            writable_home=writable_home,
            model_cache_volume=model_cache_volume,
        )
        docker_args = _gpu_request_via_cdi(docker_args, authority.get("gpu_device_uuids"))
        # Automatic Resume: a protected job's network lives in a holder container
        # (criu_hosts.split_launch_for_holder), so the job can be restored later.
        resume_holder_args = None
        unprotected_args = docker_args
        if _resume_offered():
            resume_reason, docker_args, resume_holder_args = _resume_launch_plan(
                docker_args,
                image=image,
                command=effective_command,
                container_name=container_name,
                interactive=bool(is_interactive),
                num_gpus=int(num_gpus or 0),
            )
            with _v2_attempts_lock:
                authority["automatic_resume"] = {
                    "protected": resume_reason == "protected",
                    "reason": resume_reason,
                    "state": "running",
                    "pause_windows": [],
                }

        # 4. Start container — remove stale container with same name (e.g. requeue)
        current_stage = "starting container"
        # Image pulls and mount setup may outlive the lease. A grant accepted
        # before setup cannot authorize a later start after renewal/stop won.
        with _v2_attempts_lock:
            can_start = (
                _v2_attempts.get(job_id) is authority
                and not authority["stop"].is_set()
                and not _shutdown.is_set()
            )
        if not can_start:
            return
        code, body = _v2_renew(authority, require_running_intent=True)
        if code != 200:
            stopped = (
                code == 409 and (body.get("error") or {}).get("code") == "lease_start_rejected"
            )
            report_status(
                job_id,
                "stopped" if stopped else "failed",
                policy_reason="lease_unconfirmed_before_container_start",
            )
            return
        with _v2_attempts_lock:
            if (
                _v2_attempts.get(job_id) is not authority
                or authority["stop"].is_set()
                or _shutdown.is_set()
            ):
                return
            # Durable before the side effect: adoption treats an attempt whose
            # journal says no container was started as safely requeueable.
            authority["container_started"] = True
            start_journaled = _v2_journal_save()
        if not start_journaled:
            report_status(
                job_id,
                "failed",
                error_message="worker journal unavailable before container start",
                policy_reason="journal_unavailable",
            )
            return
        _remove_container(container_name)
        if resume_holder_args:
            try:
                holder = subprocess.run(
                    resume_holder_args,
                    capture_output=True,
                    text=True,
                    timeout=CONTAINER_START_TIMEOUT,
                )
                holder_error = "" if holder.returncode == 0 else (holder.stderr or "").strip()
            except (OSError, subprocess.SubprocessError) as exc:
                holder_error = str(exc)
            if holder_error:
                # The job starts exactly as it would without Automatic Resume.
                log.warning(
                    "automatic resume: holder for %s failed: %s", container_name, holder_error[:300]
                )
                _remove_resume_companions(container_name)
                docker_args = unprotected_args
                with _v2_attempts_lock:
                    authority["automatic_resume"].update(protected=False, reason="no_holder")
        log.info("Starting container %s", container_name)
        _push_log_lines(
            job_id,
            [
                {
                    "message": "Pull complete — starting container…",
                    "level": "info",
                    "timestamp": time.time(),
                }
            ],
        )
        start = subprocess.run(
            docker_args,
            capture_output=True,
            text=True,
            timeout=CONTAINER_START_TIMEOUT,
        )
        with _v2_attempts_lock:
            lost_authority = _v2_attempts.get(job_id) is not authority or authority["stop"].is_set()
        if lost_authority:
            _v2_stop_container(
                job_id, "authority lost during container start", container_name, v2_attempt_id
            )
            return
        if start.returncode != 0:
            err = f"Container start failed: {start.stderr.strip()}"
            log.error("%s", err)
            if resume_holder_args:
                _remove_resume_companions(container_name)
            _push_log_lines(
                job_id,
                [
                    {
                        "message": err,
                        "level": "error",
                        "timestamp": time.time(),
                    }
                ],
            )
            report_status(job_id, "failed", error_message=err[:500])
            return

        container_id = start.stdout.strip()[:12]
        log.info("Container started: %s", container_id)
        _push_log_lines(
            job_id,
            [
                {
                    "message": f"Container started ({container_id})",
                    "level": "info",
                    "timestamp": time.time(),
                }
            ],
        )

        # 4a. Register container metadata with scheduler (status still "starting")
        #     so the web terminal backend can resolve container_name before we
        #     flip to "running". Keeping the UI badge on "starting" until SSH
        #     injection actually finishes means "Running" is a truthful signal.
        report_status(
            job_id,
            "starting",
            host_id=HOST_ID,
            container_id=container_id,
            container_name=container_name,
        )

        if is_serverless:
            http_port = int(job.get("http_port") or 8080)
            health_path = str(job.get("health_check_path") or "/health")
            host_http_port = int(port_map.get(str(http_port)) or http_port)
            if port_map:
                _report_http_ports(job_id, port_map, expected_auth=authority)
            _push_log_lines(
                job_id,
                [
                    {
                        "message": f"Waiting for serverless health on :{host_http_port}{health_path}",
                        "level": "info",
                        "timestamp": time.time(),
                    }
                ],
            )
            # Journal the readiness wait: an agent restart hands a warming
            # worker to adoption, whose exit monitor resumes this same wait.
            with _v2_attempts_lock:
                authority["serverless_health"] = {
                    "port": host_http_port,
                    "path": health_path,
                    "deadline": time.time() + _SERVERLESS_HEALTH_TIMEOUT_SEC,
                }
                _v2_journal_save()
            wait_ended: list[str] = []

            def health_wait_ended() -> bool:
                why = _serverless_wait_ended(authority)
                if why:
                    wait_ended.append(why)
                return bool(why)

            if not _wait_serverless_health(
                host_http_port,
                health_path,
                timeout_sec=_SERVERLESS_HEALTH_TIMEOUT_SEC,
                ended=health_wait_ended,
            ):
                if _shutdown.is_set():
                    # Not a health verdict: the agent is restarting. Leave the
                    # warming container and its lease for restart adoption.
                    return
                if wait_ended:
                    # Not a health verdict either: the worker was stopped or its
                    # container ended. The exit monitor reports what happened
                    # (the stop, or the crash with its exit code).
                    log.info(
                        "Stopped waiting for serverless health of job %s: %s",
                        job_id,
                        wait_ended[-1],
                    )
                    _monitor_container(job_id, container_name)
                    return
                _v2_fail_serverless_health(
                    authority, f"health check failed on :{host_http_port}{health_path}"
                )
                return
            with _v2_attempts_lock:
                authority.pop("serverless_health", None)
            _v2_report_running(authority, container_id=container_id, container_name=container_name)
            _push_log_lines(
                job_id,
                [
                    {
                        "message": f"Serverless worker {job.get('serverless_worker_id', job_id)} ready",
                        "level": "info",
                        "timestamp": time.time(),
                    }
                ],
            )
        else:
            # 4b. Inject user's SSH keys into the container (best-effort, 45s base
            #     budget, extended by 45s when openssh-server must be installed).
            #     _inject_ssh_keys is guaranteed to emit a final summary line via
            #     both the log stream AND the container's PID-1 stdout, so the user
            #     never sees "Setting up SSH…" hang indefinitely.
            _inject_ssh_keys(job_id, container_name, interactive=is_interactive)

            # 4c. SSH is either ready or has emitted a reason — flip to "running".
            _v2_report_running(authority, container_id=container_id, container_name=container_name)

            # P2.2: report the final HTTP port mapping to the API so
            # `/instances/{id}/expose` and the nginx subdomain router can
            # resolve public URLs. Best-effort — a failed report just means
            # the public URL won't resolve yet; the next heartbeat cycle
            # retries the journaled callback after its next lease renewal.
            if is_interactive and port_map:
                _report_http_ports(job_id, port_map, expected_auth=authority)

            # For interactive jobs, report SSH connection info
            if is_interactive:
                _v2_report_running(authority, ssh_port=host_port, interactive=True)
                log.info("Interactive instance %s ready — SSH port %d", job_id, host_port)
                _push_log_lines(
                    job_id,
                    [
                        {
                            "message": f"Interactive instance ready — SSH: root@{get_host_ip() or 'host'}:{host_port}",
                            "level": "info",
                            "timestamp": time.time(),
                        },
                    ],
                )

            # P2.1: user-supplied provisioning hooks. These run AFTER SSH is ready
            # so the banner timing is not affected, each capped at 15 s via the
            # `timeout` coreutil so a stuck clone or hanging init can't strand
            # the instance.
            _run_provisioning_hooks(job_id, container_name, job)

            # P2.3: Jupyter / VSCode (code-server) auto-launch. Runs after
            # provisioning hooks so user init scripts can seed a venv /
            # conda env before Jupyter installs into the default python.
            # Never fatal — a failed auto-launch must not kill the instance.
            try:
                _run_auto_launch(job_id, container_name, job, expected_auth=authority)
            except Exception as e:
                log.debug("auto_launch error (non-fatal): %s", e)

        # 5. Apply egress rules (best-effort)
        try:
            egress_rules = build_egress_iptables_rules(container_name)
            for rule in egress_rules:
                subprocess.run(
                    rule.split(),
                    capture_output=True,
                    timeout=5,
                )
        except Exception as e:
            log.debug("Egress rules failed (non-fatal): %s", e)

        # 6. Start log forwarding (container → API → SSE → frontend)
        try:
            log_fwd = LogForwarder(job_id, container_name)
            log_fwd.start()
            authority["_log_forwarder"] = log_fwd
        except Exception as exc:
            log.warning("Log forwarding unavailable for job %s: %s", job_id, exc)

        # 7. Monitor container until completion
        current_stage = "monitoring container"
        if is_interactive:
            _monitor_interactive(
                job_id,
                container_name,
                log_forwarder=log_fwd,
            )
        else:
            _monitor_container(
                job_id,
                container_name,
                log_forwarder=log_fwd,
            )

    except subprocess.TimeoutExpired:
        log.error("Job %s timed out while %s", job_id, current_stage)
        timeout_msg = f"timed out while {current_stage}"
        _push_log_lines(
            job_id,
            [
                {
                    "message": f"Timed out while {current_stage}",
                    "level": "error",
                    "timestamp": time.time(),
                }
            ],
        )
        _kill_container(container_name)
        report_status(job_id, "failed", error_message=timeout_msg)

    except Exception as e:
        stage_msg = f"{current_stage}: {e}"
        log.error("Job %s failed during %s: %s", job_id, current_stage, e, exc_info=True)
        _push_log_lines(
            job_id,
            [
                {
                    "message": f"Instance failed during {current_stage}: {e}",
                    "level": "error",
                    "timestamp": time.time(),
                }
            ],
        )
        _kill_container(container_name)
        report_status(job_id, "failed", error_message=stage_msg)

    finally:
        # Stop log forwarding (final flush)
        if log_fwd:
            try:
                log_fwd.stop()
            except Exception:
                pass

        with _v2_attempts_lock:
            handoff = _shutdown.is_set() and _v2_same_authority(
                _v2_attempts.get(job_id) or {}, authority
            )
        if handoff:
            # The workload still owns its fenced lease. Preserve its mounts,
            # encrypted workspace and bookkeeping for restart adoption.
            log.info("Preserving resources for journaled job %s during shutdown", job_id)
        else:
            with _active_lock:
                _active_containers.pop(job_id, None)
            _v2_cleanup_resources(authority)


# ── Log Forwarding ───────────────────────────────────────────────────
# Streams container stdout/stderr to the API via HTTP POST batches.
# Disk-backed buffer survives transient API downtime.
# Gzip compression on batches > 1KB, exponential backoff retry.

import gzip as _gzip
import tempfile as _tempfile

_LOG_BATCH_SIZE = 50  # flush every N lines
_LOG_FLUSH_INTERVAL = 1.0  # or every N seconds
_LOG_BACKOFF_MAX = 60  # max retry delay (seconds)
_LOG_SPOOL_MAX = 50_000  # max lines in disk spool before dropping oldest
_LOG_SPOOL_MAX_BYTES = 10_000_000
_LOG_DRAIN_TIMEOUT = 10.0  # bound on delivering an exited container's output

# Spools a running forwarder is delivering. The orphan replay must not send them
# too: a batch is written to disk before its POST, so a second deliverer re-sends
# whatever the first still has in flight, and every line lands twice.
_live_log_spools: set[str] = set()
_live_log_spools_lock = threading.Lock()


class LogForwarder:
    """Forward container stdout/stderr to the API server.

    Runs two threads:
    - _tail_thread: reads `docker logs --follow --timestamps`
    - _flush_thread: batches lines and POSTs them to /agent/logs/{job_id}
    """

    def __init__(self, job_id: str, container_name: str):
        from math import isfinite

        self.job_id = job_id
        self.container_name = container_name
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._buffer: list[dict] = []
        self._delivery_lock = threading.Lock()
        self._cursor = 0.0
        scope = hashlib.sha256(f"{job_id}\0{container_name}".encode()).hexdigest()
        directory = os.path.join(os.path.dirname(os.path.abspath(_V2_JOURNAL_PATH)), "logs")
        self._spool_path = os.path.join(directory, f"{scope}.json")
        try:
            with open(self._spool_path) as source:
                saved = json.load(source)
            if saved.get("job_id") != job_id or saved.get("container_name") != container_name:
                raise ValueError("log spool belongs to another execution")
            if saved.get("version") != 1:
                raise ValueError("unsupported log spool version")
            self._cursor = float(saved.get("cursor") or 0)
            self._buffer = list(saved.get("lines") or [])[-_LOG_SPOOL_MAX:]
            if not isfinite(self._cursor) or not all(
                isinstance(e, dict)
                and isinstance(e.get("message"), str)
                and isinstance(e.get("timestamp"), (int, float))
                and isfinite(e["timestamp"])
                for e in self._buffer
            ):
                raise ValueError("invalid saved log records")
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, AttributeError):
            log.warning("Could not restore log spool for job %s; retaining its file", job_id)
            raise
        self._tail_proc = None
        self._tail_thread = None
        self._flush_thread = None
        self._backoff = 1.0

    def start(self):
        """Start tailing container logs and flushing to the API."""
        with _live_log_spools_lock:
            _live_log_spools.add(self._spool_path)
        self._tail_thread = threading.Thread(
            target=self._tail_loop, daemon=True, name=f"log-tail-{self.job_id[:8]}"
        )
        self._flush_thread = threading.Thread(
            target=self._flush_loop, daemon=True, name=f"log-flush-{self.job_id[:8]}"
        )
        self._tail_thread.start()
        self._flush_thread.start()
        log.debug("LogForwarder started for %s", self.job_id)

    def stop(self):
        """Stop tailing and do a final flush."""
        self._stop.set()
        if self._tail_proc:
            with suppress(Exception):
                self._tail_proc.kill()
        # Wait for threads to finish processing
        if self._tail_thread:
            self._tail_thread.join(timeout=5)
        if self._flush_thread:
            self._flush_thread.join(timeout=5)
        # Final flush of remaining lines after threads have stopped
        try:
            self._flush_batch()
        finally:
            with _live_log_spools_lock:
                _live_log_spools.discard(self._spool_path)
        log.debug("LogForwarder stopped for %s", self.job_id)

    def drain(self, timeout: float = _LOG_DRAIN_TIMEOUT) -> bool:
        """Deliver an exited container's output before its terminal report.

        `docker logs --follow` ends by itself once the container has exited, so
        the tail is joined rather than killed. Delivery stops at the first
        refusal; the spool keeps the rest for the replay.
        """
        deadline = time.monotonic() + timeout
        if self._tail_thread:
            self._tail_thread.join(timeout=timeout)
        while self._buffer and time.monotonic() < deadline:
            if not self._flush_batch():
                return False
        return not self._buffer

    def _tail_loop(self):
        """Run `docker logs --follow --timestamps` and buffer lines."""
        try:
            command = ["docker", "logs", "--follow", "--timestamps"]
            if self._cursor:
                command.extend(["--since", str(self._cursor)])
            command.append(self.container_name)
            self._tail_proc = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for raw_line in self._tail_proc.stdout:
                if self._stop.is_set():
                    break
                line = raw_line.rstrip("\n")
                if not line:
                    continue

                # Docker --timestamps format: "2026-04-05T12:00:00.123456789Z <message>"
                ts = time.time()
                msg = line
                if len(line) > 31 and line[0].isdigit() and "T" in line[:30]:
                    # Try to parse the Docker timestamp
                    space = line.find(" ")
                    if space > 0:
                        try:
                            dt = datetime.fromisoformat(line[:space].replace("Z", "+00:00"))
                            ts = dt.timestamp()
                            msg = line[space + 1 :]
                        except (ValueError, IndexError):
                            pass

                level = "stderr" if "ERROR" in msg[:50] or "FATAL" in msg[:50] else "info"

                entry = {"message": msg[:16_384], "level": level, "timestamp": ts}
                with self._lock:
                    self._buffer.append(entry)
                    self._buffer = self._buffer[-_LOG_SPOOL_MAX:]

                # Flush if batch is full
                if len(self._buffer) >= _LOG_BATCH_SIZE:
                    self._flush_batch()

        except Exception as e:
            if not self._stop.is_set():
                log.debug("Log tail ended for %s: %s", self.job_id, e)
        finally:
            if self._tail_proc:
                with suppress(Exception):
                    self._tail_proc.kill()

    def _flush_loop(self):
        """Periodically flush buffered log lines to the API."""
        while not self._stop.is_set():
            self._stop.wait(_LOG_FLUSH_INTERVAL)
            if self._buffer:
                self._flush_batch()

    def _flush_batch(self):
        """Send buffered lines to the API. Retry with exponential backoff."""
        # Tail, periodic flush and shutdown can race. A delivery owns its batch
        # until the API acknowledges it, and disk always retains pending lines.
        with self._delivery_lock:
            with self._lock:
                if not self._buffer:
                    return True
                try:
                    self._persist_spool()
                except OSError:
                    log.warning("Cannot persist pending logs for job %s", self.job_id)
                    return False
                batch = self._buffer[:_LOG_BATCH_SIZE]

            body = json.dumps({"lines": batch}).encode()
            headers = {**_api_headers()}
            if len(body) > 1024:
                body = _gzip.compress(body)
                headers["Content-Encoding"] = "gzip"
            try:
                resp = _api_request(
                    "post",
                    _api_url(f"/agent/logs/{self.job_id}"),
                    data=body,
                    headers=headers,
                    timeout=10,
                )
                if resp.status_code == 200:
                    with self._lock:
                        old_buffer, old_cursor = list(self._buffer), self._cursor
                        self._buffer = self._buffer[len(batch) :]
                        self._cursor = max(self._cursor, *(float(e["timestamp"]) for e in batch))
                        try:
                            self._persist_spool()
                        except OSError:
                            # An acknowledged batch may replay after disk loss,
                            # but an unacknowledged batch is never discarded.
                            self._buffer, self._cursor = old_buffer, old_cursor
                            return False
                    self._backoff = 1.0
                    return True
                log.debug("Log POST returned %d for %s", resp.status_code, self.job_id)
                self._backoff_wait()
            except requests.RequestException:
                self._backoff_wait()
            return False

    def _persist_spool(self):
        """Write under _lock; replacing one state file binds cursor and backlog."""
        while True:
            data = json.dumps(
                {
                    "version": 1,
                    "job_id": self.job_id,
                    "container_name": self.container_name,
                    "cursor": self._cursor,
                    "lines": self._buffer,
                },
                allow_nan=False,
            ).encode()
            if len(data) <= _LOG_SPOOL_MAX_BYTES:
                break
            keep = max(1, int(len(self._buffer) * _LOG_SPOOL_MAX_BYTES / len(data)) - 1)
            if keep >= len(self._buffer):
                raise OSError("one log record exceeds spool capacity")
            self._buffer = self._buffer[-keep:]
        directory = os.path.dirname(self._spool_path)
        os.makedirs(directory, mode=0o700, exist_ok=True)
        fd, temporary = _tempfile.mkstemp(prefix=".logs-", dir=directory)
        try:
            with os.fdopen(fd, "wb") as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, self._spool_path)
            directory_fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(temporary)

    def _backoff_wait(self):
        """Wait with exponential backoff, capped at _LOG_BACKOFF_MAX."""
        self._stop.wait(self._backoff)
        self._backoff = min(self._backoff * 2, _LOG_BACKOFF_MAX)


_log_replay_running = threading.Lock()
_log_replay_offset = 0


def _resume_pending_log_delivery() -> None:
    """Retry terminal-attempt output without blocking observations or renewals."""
    directory = os.path.join(os.path.dirname(os.path.abspath(_V2_JOURNAL_PATH)), "logs")
    if not os.path.isdir(directory) or not _log_replay_running.acquire(blocking=False):
        return

    def replay():
        global _log_replay_offset
        try:
            files = sorted(Path(directory).glob("*.json"))
            if not files:
                return
            start = _log_replay_offset % len(files)
            selected = (files[start:] + files[:start])[:32]
            _log_replay_offset = (start + len(selected)) % len(files)
            with _v2_attempts_lock:
                active = {a.get("container_name") for a in _v2_attempts.values()}
            for path in selected:
                if _shutdown.is_set():
                    return
                with _live_log_spools_lock:
                    if os.path.abspath(path) in _live_log_spools:
                        continue
                try:
                    with path.open() as source:
                        record = json.load(source)
                    if record.get("container_name") in active:
                        continue
                    forwarder = LogForwarder(record["job_id"], record["container_name"])
                    if os.path.abspath(forwarder._spool_path) != str(path):
                        continue
                    for _ in range(4):
                        if not forwarder._buffer or not forwarder._flush_batch():
                            break
                    if not forwarder._buffer:
                        path.unlink(missing_ok=True)
                except (OSError, ValueError, TypeError, KeyError, AttributeError):
                    log.warning("Could not replay retained worker log spool %s", path.name)
        finally:
            _log_replay_running.release()

    try:
        threading.Thread(target=replay, name="v2-log-replay", daemon=True).start()
    except RuntimeError:
        _log_replay_running.release()


def _v2_start_exit_monitor(auth: dict) -> None:
    with _v2_attempts_lock:
        if auth.get("_exit_monitor_started"):
            return
        auth["_exit_monitor_started"] = True
    threading.Thread(
        target=_v2_monitor_container,
        args=(auth,),
        name=f"v2-exit-{auth['job_id'][:8]}",
        daemon=True,
    ).start()


def _v2_cleanup_exited(auth: dict) -> None:
    _v2_cleanup_resources(auth)
    pending = auth.get("pending_command") or {}
    if (pending.get("result") or {}).get("preserved"):
        return
    state, _exit_code, label = _v2_container_state(auth["job_id"], auth["container_name"])
    if state == "exited" and label == auth["attempt_id"]:
        _remove_container(auth["container_name"])
        disk_image = auth.get("disk_image")
        if isinstance(disk_image, str) and disk_image:
            # The container is gone: the tenant's restored disk goes with it,
            # instead of lingering in this host's local images.
            _docker_disk(["rmi", disk_image], 120)


def _v2_exit_status(auth: dict, exit_code: int) -> str:
    if auth.get("interactive"):
        return "stopped" if exit_code in (0, 130, 137, 143) else "failed"
    return "completed" if exit_code == 0 else "failed"


# ── Automatic Resume, Phase 1 (criu_hosts.py has the engine) ──────────
# When this host reboots or powers off, a protected job is saved to local disk
# and its container stopped; when the agent starts again the job continues in
# a fresh container on the same GPU. The attempt stays `running` throughout,
# and its pause windows are reported so they are not billed. Off unless the
# host owner sets XCELSIOR_AUTOMATIC_RESUME=1 and the control plane issues
# checkpoint keys. A job that cannot continue (a failed save that already
# stopped it, or a failed restore) is never started again from the beginning
# in the same run: the run ends as a host failure.

_RESUME_FEATURE = "attempts.checkpoint_key"
_RESUME_STATES = ("running", "paused", "resumed", "restore_failed")
_RESUME_MAX_WINDOWS = 50
#: How long shutdown waits for pauses. Inside the unit's TimeoutStopSec, so
#: systemd never kills the agent while Docker is still writing an image.
_RESUME_PAUSE_BUDGET_SEC = int(os.environ.get("XCELSIOR_RESUME_PAUSE_BUDGET_SEC", "240"))
_RESUME_SWEEP_INTERVAL_SEC = 600


def _resume_offered() -> bool:
    """The host owner turned it on and the control plane issues checkpoint keys."""
    import criu_hosts

    return criu_hosts.automatic_resume_enabled() and _RESUME_FEATURE in _v2_features


def _resume_record(raw) -> dict | None:
    """A journaled ``automatic_resume`` record, or None when it is not one."""
    if not isinstance(raw, dict) or raw.get("state") not in _RESUME_STATES:
        return None
    windows = []
    for window in raw.get("pause_windows") or []:
        if (
            isinstance(window, (list, tuple))
            and len(window) == 2
            and type(window[0]) in (int, float)
            and (window[1] is None or type(window[1]) in (int, float))
        ):
            windows.append([float(window[0]), None if window[1] is None else float(window[1])])
    return {
        "protected": raw.get("protected") is True,
        "reason": str(raw.get("reason") or "off"),
        "state": str(raw["state"]),
        "pause_windows": windows[-_RESUME_MAX_WINDOWS:],
        **({"live": True} if raw.get("live") is True else {}),
        **({"cold_start": True} if raw.get("cold_start") is True else {}),
    }


def _resume_metadata(auth: dict) -> dict | None:
    """The renter-visible ``automatic_resume`` runtime metadata for this attempt."""
    record = auth.get("automatic_resume")
    # Not gated on the host flag: a job paused before the flag went off still
    # reports its pause windows, which billing subtracts.
    if not isinstance(record, dict) or _RESUME_FEATURE not in _v2_features:
        return None
    return {
        "attempt_id": auth["attempt_id"],
        "protected": bool(record.get("protected")),
        "reason": str(record.get("reason") or "off"),
        "state": str(record.get("state") or "running"),
        "pause_windows": [list(w) for w in record.get("pause_windows") or []][
            -_RESUME_MAX_WINDOWS:
        ],
    }


def _resume_update(auth: dict, **changes) -> None:
    """Change this attempt's record and journal it."""
    with _v2_attempts_lock:
        record = auth.setdefault(
            "automatic_resume",
            {"protected": False, "reason": "off", "state": "running", "pause_windows": []},
        )
        record.update(changes)
        record["pause_windows"] = list(record.get("pause_windows") or [])[-_RESUME_MAX_WINDOWS:]
        if _v2_attempts.get(auth["job_id"]) is auth:
            _v2_journal_save()


def _resume_failure_reason(auth: dict, default: str) -> str:
    """The reason already recorded for a failure, else ``default``."""
    reason = str((auth.get("automatic_resume") or {}).get("reason") or "")
    return reason if reason and reason != "protected" else default


def _resume_report(auth: dict) -> bool:
    """Send the record now (a running-to-running report only merges metadata)."""
    return report_job_status(auth["job_id"], "running", expected_v2_auth=auth)


def _resume_ids(auth: dict) -> dict:
    return {
        "host_id": HOST_ID,
        "job_id": auth["job_id"],
        "attempt_id": auth["attempt_id"],
        "fencing_token": auth["fencing_token"],
    }


def _resume_key(auth: dict) -> bytes | None:
    """This attempt's checkpoint key from the control plane. Never logged or stored."""
    import base64
    import binascii

    code, body = _v2_post("/agent/v2/attempts/checkpoint-key", _resume_ids(auth))
    if code != 200 or not isinstance(body, dict):
        log.warning(
            "automatic resume: no checkpoint key for job %s (HTTP %s)", auth["job_id"], code
        )
        return None
    try:
        key = base64.b64decode(str(body.get("key") or ""), validate=True)
    except (binascii.Error, ValueError):
        return None
    return key if len(key) == 32 else None


def _resume_erase_key(ids: dict, reason: str, blob_sha256: str | None = None) -> None:
    """Tell the control plane the saved image is gone, so it deletes the key too."""
    code, _ = _v2_post(
        "/agent/v2/attempts/checkpoint-key/erase",
        {**ids, "reason": reason, **({"blob_sha256": blob_sha256} if blob_sha256 else {})},
    )
    if code != 200:
        log.warning(
            "automatic resume: key erase for job %s not confirmed (HTTP %s)", ids["job_id"], code
        )


def _resume_privd(op: str, **args) -> dict:
    try:
        return worker_privileged.call(op, **args) or {"ok": False}
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": f"helper unavailable: {exc}"}


def _resume_launch_plan(
    docker_args: list[str],
    *,
    image: str,
    command,
    container_name: str,
    interactive: bool,
    num_gpus: int,
) -> tuple[str, list[str], list[str] | None]:
    """Why this launch is or is not protected, its job argv, and the holder's argv."""
    import criu_hosts

    try:
        probe = criu_hosts.probe_checkpoint_stack()
    except Exception as exc:  # a probe that breaks must never block a launch
        log.warning("automatic resume: checkpoint probe failed: %s", exc)
        probe = {}
    reason = criu_hosts.resume_launch_reason(
        enabled=True,
        probe=probe,
        interactive=interactive,
        num_gpus=num_gpus,
        docker_args=docker_args,
    )
    if reason != "protected":
        return reason, docker_args, None
    split = criu_hosts.split_launch_for_holder(
        docker_args, image=image, command=command, container_name=container_name
    )
    if split is None:
        return "launch_shape", docker_args, None
    return "protected", split[0], split[1]


def _remove_resume_companions(container_name: str) -> None:
    """The holder, a parked source and the snapshot image that go with a job container."""
    import criu_hosts

    if not str(container_name).startswith("xcl-"):
        return
    with suppress(Exception):
        subprocess.run(
            [
                "docker",
                "rm",
                "-f",
                criu_hosts.holder_name(container_name),
                criu_hosts.parked_name(container_name),
            ],
            capture_output=True,
            timeout=30,
        )
    for argv in (
        ["docker", "rmi", criu_hosts.snapshot_image(container_name)],
        criu_hosts.prune_snapshots_command(container_name),
    ):
        with suppress(Exception):
            subprocess.run(argv, capture_output=True, timeout=120)


def _host_going_down() -> bool:
    """True when this stop is part of a reboot or power-off, or Docker is stopping.

    An ordinary agent restart (an upgrade) keeps its containers running and
    adopts them, so nothing is paused then.
    """
    try:
        state = subprocess.run(
            ["systemctl", "is-system-running"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
        if state == "stopping":
            return True
        jobs = subprocess.run(
            ["systemctl", "list-jobs", "--no-legend", "--plain", "docker.service"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return any(
        len(parts) >= 3 and parts[1] == "docker.service" and parts[2] == "stop"
        for parts in (line.split() for line in jobs.splitlines())
    )


def _resume_may_pause(auth: dict) -> bool:
    record = auth.get("automatic_resume") or {}
    return bool(
        record.get("protected")
        and record.get("live")
        and record.get("state") in ("running", "resumed")
        and not auth["stop"].is_set()
        and not auth.get("_awaiting_adoption")
        and not auth.get("pending_terminal_report")
        and not isinstance(auth.get("pending_command"), dict)
        and _v2_attempts.get(auth["job_id"]) is auth
    )


def _resume_pause_one(auth: dict) -> None:
    """Save one protected job on the way down. Any refusal leaves it as it was.

    The pause window is opened, journaled and reported before anything is
    frozen. Billing charges a running attempt in slices and never gives money
    back within one, so a pause it learned of only afterwards would leave the
    charges above the meter, and provider settlement refuses that job. Reported
    first, the paused total only ever grows. No report, no pause.
    """
    import criu_hosts

    job_id = auth["job_id"]
    auth["_resume_pausing"] = True
    try:
        # A fresh renewal first: the reboot has a whole lease window from here.
        code, _ = _v2_renew(auth)
        if code != 200:
            log.warning("automatic resume: job %s not paused, lease renewal HTTP %s", job_id, code)
            return
        before = list((auth.get("automatic_resume") or {}).get("pause_windows") or [])
        opened = time.time()
        windows = [*before, [opened, None]]
        _resume_update(auth, pause_windows=windows)
        if not _resume_report(auth):
            _resume_update(auth, pause_windows=before)
            log.warning(
                "automatic resume: job %s not paused, the pause could not be reported", job_id
            )
            return
        key = _resume_key(auth)
        result = criu_hosts.pause_job(
            job_id=job_id,
            attempt_id=auth["attempt_id"],
            fencing_token=int(auth["fencing_token"]),
            container_name=auth["container_name"],
            key=key or b"",
            privd=_resume_privd,
        )
        key = None
        if result.get("ok"):
            _resume_update(auth, state="paused", pause_windows=windows)
            _v2_renew(auth)  # the lease now counts from the end of the pause
            _resume_report(auth)
            log.info(
                "automatic resume: job %s saved (%d bytes, %.1f s)",
                job_id,
                int(result.get("image_bytes") or 0),
                float(result.get("seconds") or 0.0),
            )
            return
        # Not saved. Protection is off for this attempt from here on, and the
        # renter is told why. A job the dump already stopped cannot continue:
        # it stays paused, and when the agent starts again its run ends as a
        # host failure. One still running is paused no longer.
        if not result.get("stopped"):
            windows[-1] = [opened, max(opened, time.time())]
        _resume_update(
            auth,
            protected=False,
            reason=str(result.get("reason") or "checkpoint_failed"),
            pause_windows=windows,
            **({"cold_start": True} if result.get("stopped") else {}),
        )
        _resume_report(auth)
    except Exception:  # never let a pause crash shutdown
        log.exception("automatic resume: pause of job %s failed", job_id)
    finally:
        if (auth.get("automatic_resume") or {}).get("state") != "paused":
            auth.pop("_resume_pausing", None)


def _resume_pause_on_shutdown() -> int:
    """Pause every protected job when the host itself is going down. Returns how many."""
    if not _v2_enabled or not _resume_offered():
        return 0
    with _v2_attempts_lock:
        candidates = [a for a in _v2_attempts.values() if _resume_may_pause(a)]
    if not candidates:
        return 0
    if not _host_going_down():
        log.info(
            "automatic resume: agent stopping but the host is not; %d protected jobs keep running",
            len(candidates),
        )
        return 0
    log.info("automatic resume: host going down, saving %d jobs", len(candidates))
    threads = [
        threading.Thread(
            target=_resume_pause_one, args=(a,), name=f"resume-pause-{a['job_id'][:8]}", daemon=True
        )
        for a in candidates
    ]
    deadline = time.monotonic() + _RESUME_PAUSE_BUDGET_SEC
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    return sum(1 for a in candidates if (a.get("automatic_resume") or {}).get("state") == "paused")


def _resume_take_over(job_id: str, auth: dict) -> bool:
    """At adoption: True when this attempt was paused here and a thread now owns it."""
    import criu_hosts

    record = auth.get("automatic_resume") or {}
    windows = list(record.get("pause_windows") or [])
    still_open = bool(windows) and windows[-1][1] is None
    pending = criu_hosts.pending_resume(job_id, auth["attempt_id"])
    if pending is None and not record.get("cold_start") and not still_open:
        return False
    state, _exit_code, label = _v2_container_state(job_id, auth["container_name"])
    if state == "unknown" or (state != "missing" and label != auth["attempt_id"]):
        return False
    if state == "running" and not record.get("cold_start"):
        if still_open:
            # A pause that never finished (the agent was stopped during it):
            # the job is running, so it is paused no longer, and CUDA must not
            # stay locked. Today's adoption takes it from here.
            criu_hosts.release_cuda(_resume_privd, auth["container_name"])
            windows[-1] = [windows[-1][0], max(windows[-1][0], time.time())]
            _resume_update(auth, pause_windows=windows, cold_start=False)
            _resume_report(auth)
        return False
    # Running after a save that stopped it ("cold_start"): Docker started it
    # again from the beginning, because an agent before 2.6.2 gave its restart
    # policy back. Its run cannot continue; the thread ends it as a host failure.
    if pending is None and state not in ("exited", "running"):
        return False
    _v2_track_adopted(auth, confirmed=False)
    threading.Thread(
        target=_resume_restore_attempt,
        args=(auth, pending is not None),
        name=f"resume-restore-{job_id[:8]}",
        daemon=True,
    ).start()
    return True


def _resume_restore_attempt(auth: dict, saved: bool) -> None:
    """Bring one paused job back and adopt it as usual, or end its run as a host failure."""
    import criu_hosts

    job_id = auth["job_id"]
    name = auth["container_name"]
    ids = _resume_ids(auth)
    stop: threading.Event = auth["stop"]
    while True:
        if stop.is_set() or _shutdown.is_set():
            return  # the next start finds the saved image where it is
        code, _ = _v2_renew(auth)
        if code == 200:
            break
        if code == 409 or time.time() >= _v2_local_deadline(auth):
            # The attempt is over; its job may be running elsewhere now. Never
            # start it here. Delete what was saved, then settle as usual.
            log.warning("automatic resume: job %s lost its lease while paused", job_id)
            gone = criu_hosts.discard_resume(
                job_id, auth["attempt_id"], privd=_resume_privd, container_name=name
            )
            _resume_erase_key(ids, "attempt_lost", gone.get("blob_sha256"))
            _v2_forget_attempt(job_id, auth)
            _v2_stop_container(job_id, "lease lost while paused", name, auth["attempt_id"])
            return
        stop.wait(5)
    now = time.time()
    paused = list((auth.get("automatic_resume") or {}).get("pause_windows") or [])
    windows = list(paused)
    if windows and windows[-1][1] is None:
        windows[-1] = [windows[-1][0], now]
    result: dict = {"ok": False, "reason": "restore_failed"}
    if saved:
        key = _resume_key(auth)
        if key is None:
            result = {"ok": False, "reason": "no_key", "error": "no checkpoint key"}
        else:
            result = criu_hosts.restore_job(
                job_id=job_id,
                attempt_id=auth["attempt_id"],
                fencing_token=int(auth["fencing_token"]),
                container_name=name,
                key=key,
                privd=_resume_privd,
            )
        key = None
    if result.get("ok"):
        if windows:
            windows[-1] = [windows[-1][0], float(result.get("resumed_at") or now)]
        _resume_update(auth, state="resumed", pause_windows=windows)
        _resume_erase_key(ids, "restored")
        log.info(
            "automatic resume: job %s continued in a fresh container (%.1f s)",
            job_id,
            float(result.get("seconds") or 0.0),
        )
    else:
        # The machine could not continue the run, so it ends as a host failure.
        # It is never started again from the beginning in the same run.
        gone = criu_hosts.discard_resume(
            job_id, auth["attempt_id"], privd=_resume_privd, container_name=name
        )
        _resume_erase_key(ids, "restore_failed", gone.get("blob_sha256"))
        reason = "no_key" if result.get("reason") == "no_key" else "restore_failed"
        _resume_update(
            auth,
            protected=False,
            # A pause that failed already reported why; keep that reason.
            reason=reason if saved else _resume_failure_reason(auth, "checkpoint_failed"),
            state="restore_failed",
            # Still paused: the job never ran again.
            pause_windows=paused,
            cold_start=False,
        )
        log.warning(
            "automatic resume: job %s could not continue (%s); its run ends as a host failure",
            job_id,
            result.get("error") or result.get("reason"),
        )
        auth.pop("_resume_pausing", None)
        # The control plane ends the run when it hears this and answers as to
        # a fenced worker, which stops the container. Heard or not, this host
        # gives up the attempt: a lease left to expire ends the run the same way.
        _resume_report(auth)
        if _v2_forget_attempt(job_id, auth):
            _v2_stop_container(job_id, "run ended as a host failure", name, auth["attempt_id"])
        return
    auth.pop("_resume_pausing", None)
    with _v2_attempts_lock:
        still_ours = _v2_attempts.get(job_id) is auth and not stop.is_set()
    if not still_ours:
        # Stopped or superseded while it was coming back: it must not run on.
        _v2_stop_container(job_id, "attempt ended during restore", name, auth["attempt_id"])
        return
    _resume_report(auth)
    # Whatever the container is now, today's adoption settles it: a running
    # container is renewed and watched, an exited one is reported.
    _v2_adopt_one(job_id, auth)


def _resume_sweep() -> None:
    """Delete saved images, holders and snapshots no attempt on this host owns."""
    import criu_hosts

    with _v2_attempts_lock:
        if not _v2_journal_loaded:
            return
        held = {(a["job_id"], a["attempt_id"]) for a in _v2_attempts.values()}
        names = {str(a.get("container_name") or "") for a in _v2_attempts.values()}
    root = criu_hosts.resume_root()
    with suppress(OSError):
        for job_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.is_symlink()):
            for attempt_dir in sorted(
                p for p in job_dir.iterdir() if p.is_dir() and not p.is_symlink()
            ):
                job_id, attempt_id = job_dir.name, attempt_dir.name
                if (job_id, attempt_id) in held:
                    continue
                manifest = criu_hosts.pending_resume(job_id, attempt_id) or {}
                gone = criu_hosts.discard_resume(job_id, attempt_id, privd=_resume_privd)
                log.info("automatic resume: deleted the saved image of a finished attempt")
                if type(manifest.get("fencing_token")) is int:
                    _resume_erase_key(
                        {
                            "host_id": HOST_ID,
                            "job_id": job_id,
                            "attempt_id": attempt_id,
                            "fencing_token": manifest["fencing_token"],
                        },
                        "attempt_ended",
                        gone.get("blob_sha256"),
                    )
            with suppress(OSError):
                job_dir.rmdir()
    try:
        listed = subprocess.run(
            [
                "docker",
                "ps",
                "-a",
                "--filter",
                f"label={criu_hosts.HOLDER_LABEL}",
                "--format",
                '{{.Names}}\t{{.Label "' + criu_hosts.HOLDER_LABEL + '"}}',
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return
    for line in (listed.stdout or "").splitlines():
        holder, _, job_container = line.partition("\t")
        if not holder.startswith(criu_hosts.HOLDER_PREFIX) or job_container in names:
            continue
        if _v2_container_state("", job_container)[0] == "running":
            continue
        _remove_resume_companions(job_container)
        log.info("automatic resume: removed the network holder of a finished job")


def _resume_sweep_loop() -> None:
    while not _shutdown.wait(_RESUME_SWEEP_INTERVAL_SEC):
        try:
            _resume_sweep()
        except Exception as exc:
            log.warning("automatic resume sweep failed: %s", exc)


def _v2_drain_logs(auth: dict) -> None:
    """A terminal status reads as "the output is in", so deliver it first.

    Once per attempt: while the API refuses, the terminal report's retries must
    not wait out the log backoff as well.
    """
    forwarder = auth.get("_log_forwarder")
    if forwarder is None or auth.get("_logs_drained"):
        return
    auth["_logs_drained"] = True
    with suppress(Exception):
        forwarder.drain()


def _v2_monitor_container(auth: dict) -> None:
    """Retain exited-container evidence until a fenced report resolves.

    The existing journal plus the labeled container survives a worker restart.
    Transport failure is retried; a definitive fence rejection ends retries.
    An old monitor never borrows a replacement attempt's authority.
    """
    job_id = auth["job_id"]
    auth["_exit_monitor_started"] = True
    while not _shutdown.is_set():
        with _v2_attempts_lock:
            if _v2_attempts.get(job_id) is not auth:
                return
        if auth.get("_resume_pausing"):
            # Automatic Resume is stopping this container on purpose; its exit
            # is not the job's.
            if _shutdown.wait(1):
                return
            continue
        state, exit_code, label = _v2_container_state(job_id, auth["container_name"])
        health = auth.get("serverless_health")
        if (
            health
            and not auth.get("pending_terminal_report")
            and state == "running"
            and label == auth["attempt_id"]
        ):
            # A warming serverless worker adopted after an agent restart.
            if _serverless_health_ok(health["port"], health["path"]):
                with _v2_attempts_lock:
                    auth.pop("serverless_health", None)
                    auth["running_report_pending"] = True
                    _v2_journal_save()
            elif time.time() >= float(health["deadline"]):
                with _v2_attempts_lock:
                    auth.pop("serverless_health", None)
                    auth["pending_terminal_report"] = {
                        "status": "failed",
                        "failure_code": "serverless_health_failed",
                    }
                    _v2_journal_save()
        terminal = auth.get("pending_terminal_report")
        if terminal and state == "running" and label == auth["attempt_id"]:
            _v2_stop_container(
                job_id, "terminal report pending", auth["container_name"], auth["attempt_id"]
            )
        if terminal and (state == "missing" or (state == "exited" and label == auth["attempt_id"])):
            auth["stop"].set()
            _v2_drain_logs(auth)
            recorded_exit = terminal.get("exit_code", exit_code)
            outcome = v2_report_attempt_status(
                auth,
                terminal["status"],
                terminal.get("failure_code"),
                (
                    {"exit_code": recorded_exit}
                    if type(recorded_exit) is int and 0 <= recorded_exit < 2**31
                    else None
                ),
            )
            if outcome != "error":
                _v2_forget_attempt(job_id, auth)
                _v2_cleanup_exited(auth)
                return
        if (
            state == "running"
            and label == auth["attempt_id"]
            and auth.get("running_report_pending")
            and not terminal
        ):
            metadata = {
                "container_name": auth["container_name"],
                **(auth.get("running_report_metadata") or {}),
            }
            if report_job_status(job_id, "running", expected_v2_auth=auth, **metadata):
                with _v2_attempts_lock:
                    auth["running_report_pending"] = False
                    auth.pop("running_report_metadata", None)
                    if isinstance(auth.get("automatic_resume"), dict):
                        auth["automatic_resume"]["live"] = True
                    _v2_journal_save()
        elif state == "exited" and label == auth["attempt_id"] and not terminal:
            # Do not let a renewal's post-completion 409 erase the journal
            # while an uncertain terminal report is still being retried.
            auth["stop"].set()
            _v2_drain_logs(auth)
            pending = auth.get("pending_command")
            if isinstance(pending, dict) and pending.get("terminal_status"):
                # A stop that was storing its disk says so again (the store
                # itself resumes from its own record, resume_disk_stores).
                store = pending.get("store_disk")
                if not (isinstance(store, dict) and pending.get("detail") == {"disk": "storing"}):
                    store = None
                outcome = v2_report_attempt_status(
                    auth,
                    str(pending["terminal_status"]),
                    detail={"disk": "storing"} if store else None,
                )
                if store and outcome == "ok":
                    _disk_store_update(store)
                    _disk_store_start(store)
                elif store and outcome == "fenced":
                    _disk_store_update(store, drop=True)
                if outcome == "ok":
                    command_id = str(pending.get("command_id") or "")
                    result = pending.get("result")
                    if command_id and isinstance(result, dict):
                        _v2_record_and_ack(command_id, result)
                if outcome != "error":
                    _v2_forget_attempt(job_id, auth)
            else:
                confirmed = report_job_status(
                    job_id,
                    _v2_exit_status(auth, exit_code),
                    expected_v2_auth=auth,
                    observed_exit_code=exit_code if exit_code >= 0 else None,
                )
                with _v2_attempts_lock:
                    still_current = _v2_attempts.get(job_id) is auth
                outcome = "ok" if confirmed else "error" if still_current else "fenced"
            if outcome != "error":
                _v2_cleanup_exited(auth)
                return
            log.warning(
                "Terminal report pending for job %s; retaining container and journal", job_id
            )
        elif state not in ("missing", "unknown") and label != auth["attempt_id"]:
            log.warning("Exit monitor refused mismatched attempt label for job %s", job_id)
            return
        # Missing/uncertain inspect results are not proof that execution failed.
        # Lease authority and reconciliation handle that case; keep evidence.
        for _ in range(5):
            if _shutdown.is_set():
                return
            time.sleep(1)


def _monitor_container(job_id, container_name, log_forwarder=None):
    """Monitor only a locally journaled attempt with the exact container name."""
    with _v2_attempts_lock:
        auth = _v2_attempts.get(job_id)
    if auth is not None and auth.get("container_name") == container_name:
        _v2_monitor_container(auth)


def _monitor_interactive(job_id, container_name, log_forwarder=None):
    """Preserve clean interactive stops through the native terminal monitor."""
    with _v2_attempts_lock:
        auth = _v2_attempts.get(job_id)
    if auth is not None and auth.get("container_name") == container_name:
        auth["interactive"] = True
        _v2_journal_save()
        _v2_monitor_container(auth)


def _run_provisioning_hooks(job_id: str, container_name: str, job: dict):
    """P2.1 — apply optional init_script and git_repo, both capped at 15 s.

    Runs via ``docker exec`` against an already-running container. Each hook
    fails open so a broken hook can never wedge the instance: a timeout just
    surfaces as a warning in the user's log stream and execution proceeds. The
    interactive terminal UI v1 banner has already finished by the time we
    reach here, so these hooks do not affect the "SSH ready" perceived boot
    time.
    """
    if not job.get("interactive"):
        return
    init_script = (job.get("init_script") or "").strip()
    git_repo = (job.get("git_repo") or "").strip()
    if not init_script and not git_repo:
        return

    def _exec_capped(tag: str, shell_cmd: str, seconds: int = 15) -> None:
        # `timeout --kill-after=2 15 bash -c …` — hard-kill after grace so a
        # runaway process doesn't hold the agent thread. We still honour the
        # agent's outer timeout as a belt-and-braces measure.
        started = time.time()
        cmd = [
            "docker",
            "exec",
            container_name,
            "sh",
            "-c",
            f"timeout --kill-after=2 {seconds} bash -c {shlex.quote(shell_cmd)}"
            f" 2>&1 | tail -c 4096",
        ]
        _push_log_lines(
            job_id,
            [
                {
                    "message": f"[xcelsior] {tag} starting (≤{seconds}s)…",
                    "level": "info",
                    "timestamp": started,
                }
            ],
        )
        try:
            # Outer timeout is slightly larger to let `timeout` emit its own
            # exit code first, giving us a cleaner message.
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds + 5)
            out = (proc.stdout or "").strip()
            if proc.returncode == 124:  # coreutils timeout signal
                _push_log_lines(
                    job_id,
                    [
                        {
                            "message": f"[xcelsior] {tag} exceeded {seconds}s — continuing without waiting",
                            "level": "warn",
                            "timestamp": time.time(),
                        }
                    ],
                )
                return
            if proc.returncode != 0:
                _push_log_lines(
                    job_id,
                    [
                        {
                            "message": f"[xcelsior] {tag} failed (rc={proc.returncode}): {out[-512:]}",
                            "level": "warn",
                            "timestamp": time.time(),
                        }
                    ],
                )
                return
            elapsed = int((time.time() - started) * 1000)
            _push_log_lines(
                job_id,
                [
                    {
                        "message": f"[xcelsior] {tag} ok ({elapsed} ms)",
                        "level": "info",
                        "timestamp": time.time(),
                    }
                ],
            )
        except subprocess.TimeoutExpired:
            _push_log_lines(
                job_id,
                [
                    {
                        "message": f"[xcelsior] {tag} hung — abandoned",
                        "level": "warn",
                        "timestamp": time.time(),
                    }
                ],
            )
        except Exception as e:
            log.debug("provisioning %s error: %s", tag, e)

    # Git clone first — users' init scripts often want the repo present.
    if git_repo:
        # git_repo has been validated at the API boundary to be a plain
        # https:// URL with no credentials; we still wrap in quotes.
        safe_repo = shlex.quote(git_repo)
        clone_cmd = (
            "mkdir -p /workspace && cd /workspace && "
            # Idempotency: a relaunch with the same persistent volume will
            # already have /workspace/repo. Remove it so the user always
            # gets a fresh clone of the requested URL (matches `git clone`
            # semantics on a clean dir).
            "rm -rf /workspace/repo && "
            "if command -v git >/dev/null 2>&1; then "
            f"git clone --depth 1 {safe_repo} repo 2>&1 | tail -n 10; "
            "else echo 'git not installed in image'; fi"
        )
        _exec_capped("git_repo", clone_cmd, seconds=15)

    if init_script:
        # Caller's script runs under bash -lc so profile is loaded. We write
        # it to a file inside the container (via stdin) rather than inlining
        # to avoid shell-escaping pitfalls with multiline scripts.
        # docker exec -i streams stdin → temp file → bash -l.
        try:
            started = time.time()
            _push_log_lines(
                job_id,
                [
                    {
                        "message": "[xcelsior] init_script starting (≤15s)…",
                        "level": "info",
                        "timestamp": started,
                    }
                ],
            )
            write_cmd = [
                "docker",
                "exec",
                "-i",
                container_name,
                "sh",
                "-c",
                "cat > /tmp/xcelsior_init.sh && chmod +x /tmp/xcelsior_init.sh && "
                "timeout --kill-after=2 15 bash -l /tmp/xcelsior_init.sh 2>&1 | tail -c 4096",
            ]
            proc = subprocess.run(
                write_cmd,
                input=init_script,
                capture_output=True,
                text=True,
                timeout=20,
            )
            out = (proc.stdout or "").strip()
            if proc.returncode == 124:
                _push_log_lines(
                    job_id,
                    [
                        {
                            "message": "[xcelsior] init_script exceeded 15s — continuing without waiting",
                            "level": "warn",
                            "timestamp": time.time(),
                        }
                    ],
                )
            elif proc.returncode != 0:
                _push_log_lines(
                    job_id,
                    [
                        {
                            "message": f"[xcelsior] init_script failed (rc={proc.returncode}): {out[-512:]}",
                            "level": "warn",
                            "timestamp": time.time(),
                        }
                    ],
                )
            else:
                elapsed = int((time.time() - started) * 1000)
                _push_log_lines(
                    job_id,
                    [
                        {
                            "message": f"[xcelsior] init_script ok ({elapsed} ms)",
                            "level": "info",
                            "timestamp": time.time(),
                        }
                    ],
                )
        except subprocess.TimeoutExpired:
            _push_log_lines(
                job_id,
                [
                    {
                        "message": "[xcelsior] init_script hung — abandoned",
                        "level": "warn",
                        "timestamp": time.time(),
                    }
                ],
            )
        except Exception as e:
            log.debug("provisioning init_script error: %s", e)


def _auto_launch_token(job_id: str) -> str:
    """Mint an independent service credential for each container launch.

    The owner API stores the reported token; no consumer reconstructs it from
    a public job ID or requires a shared host secret for service credentials.
    """
    return secrets.token_hex(16)


def _run_auto_launch(job_id: str, container_name: str, job: dict, *, expected_auth=None) -> None:
    """P2.3 — bring up Jupyter and/or code-server inside the container.

    Mirrors the safety posture of ``_run_provisioning_hooks``: each
    launcher has a 15 s wall-clock cap, never blocks the agent thread,
    and surfaces one user-visible log line per service (the pip /
    curl install can take most of the budget on a cold image so a
    longer grace would just waste the user's perception of boot time).

    Security:
      * Token contains 128 cryptographically random bits per launch.
      * Token is never echoed to stdout; we print a prefix hash only
        (`token_sha=xxxxxxxx`) and the user retrieves it via the API.
      * ``--allow-root`` is acceptable because the container is
        ephemeral and already isolated by gVisor/Kata (see security.py).
    """
    if not job.get("interactive"):
        return
    services = job.get("auto_launch") or []
    if isinstance(services, str):
        services = [s.strip().lower() for s in services.split(",") if s.strip()]
    else:
        services = [str(s).strip().lower() for s in services if str(s).strip()]
    if not services:
        return

    with _v2_attempts_lock:
        if (
            expected_auth is None
            or _v2_attempts.get(job_id) is not expected_auth
            or expected_auth.get("container_name") != container_name
        ):
            return
        token = expected_auth.setdefault("auto_launch_token", _auto_launch_token(job_id))
        if not _v2_journal_save():
            raise OSError("cannot persist the native service credential before launch")
    token_prefix = hashlib.sha256(token.encode()).hexdigest()[:8]

    def _exec_bg(tag: str, shell_cmd: str, seconds: int = 15) -> None:
        started = time.time()
        _push_log_lines(
            job_id,
            [
                {
                    "message": f"[xcelsior] auto-launch {tag} starting…",
                    "level": "info",
                    "timestamp": started,
                }
            ],
        )
        # ``docker exec -d`` detaches the exec process so the agent
        # returns immediately; we still wrap the inner command with
        # ``nohup`` + ``&`` so the process survives the exec session.
        cmd = [
            "docker",
            "exec",
            "-d",
            container_name,
            "bash",
            "-lc",
            shell_cmd,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds)
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "").strip()[-256:]
                _push_log_lines(
                    job_id,
                    [
                        {
                            "message": f"[xcelsior] auto-launch {tag} rc={proc.returncode}: {err}",
                            "level": "warn",
                            "timestamp": time.time(),
                        }
                    ],
                )
                return
            elapsed_ms = int((time.time() - started) * 1000)
            _push_log_lines(
                job_id,
                [
                    {
                        "message": f"[xcelsior] auto-launch {tag} ok ({elapsed_ms} ms) token_sha={token_prefix}",
                        "level": "info",
                        "timestamp": time.time(),
                    }
                ],
            )
        except subprocess.TimeoutExpired:
            _push_log_lines(
                job_id,
                [
                    {
                        "message": f"[xcelsior] auto-launch {tag} exceeded {seconds}s — abandoned",
                        "level": "warn",
                        "timestamp": time.time(),
                    }
                ],
            )
        except Exception as e:
            log.debug("auto_launch %s error: %s", tag, e)

    ports: dict[str, int] = {}
    for svc in services:
        if svc == "jupyter":
            # JupyterLab on :8888. We install to a user-writable path
            # if pip is available and lab is not already present; if
            # both fail we try ``jupyter`` (classic notebook) as a
            # last resort. Token is passed via env so it doesn't show
            # up in ``ps``.
            shell = (
                f"export JUPY_TOKEN={shlex.quote(token)}; "
                "mkdir -p /workspace && cd /workspace && "
                "( command -v jupyter >/dev/null 2>&1 || "
                "  pip install --quiet --no-cache-dir jupyterlab 2>/dev/null || "
                "  pip3 install --quiet --no-cache-dir jupyterlab 2>/dev/null || true ); "
                "nohup jupyter lab --allow-root --no-browser --ip=0.0.0.0 "
                '--port=8888 --ServerApp.token="$JUPY_TOKEN" '
                "--ServerApp.password='' "
                ">/tmp/xcelsior-jupyter.log 2>&1 &"
            )
            _exec_bg("jupyter", shell, seconds=30)
            ports["jupyter"] = 8888
        elif svc == "vscode":
            # code-server on :8443. Install via the official script if
            # not already present (fast if present; ~15 s on first boot).
            shell = (
                f"export PASSWORD={shlex.quote(token)}; "
                "( command -v code-server >/dev/null 2>&1 || "
                "  (curl -fsSL https://code-server.dev/install.sh | sh -s -- --quiet 2>/dev/null) || true ); "
                "nohup code-server --bind-addr 0.0.0.0:8443 --auth password "
                ">/tmp/xcelsior-code-server.log 2>&1 &"
            )
            _exec_bg("vscode", shell, seconds=45)
            ports["vscode"] = 8443
        else:
            _push_log_lines(
                job_id,
                [
                    {
                        "message": f"[xcelsior] auto-launch {svc} not supported — skipping",
                        "level": "warn",
                        "timestamp": time.time(),
                    }
                ],
            )

    # Stash the port mapping in job.payload.http_ports so P2.2's
    # subdomain proxy can route `<job>-8888.xcelsior.ca` → host:port.
    # Best-effort: failing to record the mapping just means the user
    # must SSH-tunnel manually. Report back via the API so the UI can
    # display the URL.
    if ports:
        _v2_runtime_report(
            expected_auth,
            "auto-launch",
            {"ports": ports, "token_sha": token_prefix, "token": token},
        )


#: `ssh-keygen -lf` prints "<bits> <hash> <comment> (<TYPE>)". The middle field
#: is the fingerprint; the comment can contain spaces, so this takes field two
#: rather than splitting and hoping.
_HOST_KEY_FINGERPRINT = re.compile(r"\bSHA256:[A-Za-z0-9+/]{43}\b")


def read_container_host_key_fingerprint(container_name: str) -> str:
    """The host-key fingerprint the container's sshd will present, or "".

    Read in the client's own negotiation order — Ed25519 first, then ECDSA, then
    RSA — and the first that exists wins. **The first draft read Ed25519 only**,
    on the reasoning that it is OpenSSH's default `HostKeyAlgorithms` preference
    and therefore the key a modern client negotiates. That is true only when the
    server offers one. Checked against a real GPU host on 2026-08-09, the
    endpoint presented **RSA-2048 and no Ed25519 at all**, so the original code
    would have reported "unknown" for a host whose key was perfectly verifiable.

    Returns `""` when nothing can be read — no key files, no `ssh-keygen`, an
    exec that times out. **Empty is a real answer here**, and the caller must
    treat it as "unknown" rather than substituting anything: a fingerprint the
    platform did not observe is worse than none, because `null` makes a model
    say "this cannot be verified" while a wrong value makes it say "verified".

    **This is only meaningful where SSH terminates in the container.** Xcelsior's
    own gateway DNATs to the container's sshd, so the container's key is the key
    the user sees. A proxy-terminated provider is the opposite: the same 2026-08-09
    check found a cloud host with *no sshd and no host keys in the container at
    all*, because the provider's proxy terminates SSH and pipes in. There, the key
    a client verifies belongs to the proxy, and reading the container would
    publish the wrong one — so returning "" is not a degraded answer, it is the
    correct one.
    """
    try:
        proc = subprocess.run(
            [
                "docker",
                "exec",
                container_name,
                "sh",
                "-c",
                # Client negotiation order. `ssh-keygen -lf` on the first file
                # that exists; a host offering only RSA still yields a usable
                # fingerprint instead of an unnecessary "unknown".
                "for t in ed25519 ecdsa rsa; do "
                "  f=/etc/ssh/ssh_host_${t}_key.pub; "
                '  [ -f "$f" ] && ssh-keygen -lf "$f" 2>/dev/null && break; '
                "done",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return ""
    match = _HOST_KEY_FINGERPRINT.search(proc.stdout or "")
    return match.group(0) if match else ""


#: Last fingerprint logged per container, so a re-observation is not a new
#: data point. See `_log_container_host_key_fingerprint`.
_host_key_seen: dict[str, str] = {}


def _log_container_host_key_fingerprint(container_name: str, job_id: str) -> None:
    """Observe only. Never raises, never changes what the caller returns.

    SSH setup is on the launch path, so a failure here must cost the user
    nothing — the instance is more important than the telemetry about it.

    **Logged at INFO only when the value is new or has changed**, because
    `_inject_ssh_keys` also runs on the periodic shell re-injection pass over
    adopted containers, not only at launch. A0's purpose is to measure the blank
    rate across *images*, and a count that tracks re-injection cadence instead of
    launches invites reading n=1 as n=54.

    **This dedupe is in-memory and therefore restart-scoped.** It suppresses
    repeats within one agent lifetime and nothing more. The 54 identical lines
    that prompted it were *not* re-injection at all — they were one line per
    process start, from a worker crash-looping every 15m20s against a 410 from
    the retired public agent ingress. This mechanism would not have prevented
    them. Recorded because the justification and the mechanism were sound
    separately and never checked against each other, which is how the same shape
    got past review three times in one phase.

    **Do not persist this across restarts.** Making it survive would "complete"
    the fix and silence a crash loop: a repeat across restarts is not noise the
    dedupe missed, it is the agent announcing a restart. The 15m20s
    cadence in those 54 lines is what surfaced a half-finished agent-ingress
    cutover that had the whole fleet locked out — persisting the dedupe deletes
    exactly that evidence.

    The wider rule, since it is easy to get backwards: a limiter that can drop a
    *distinct* fact is worse than one that duplicates a *known* fact. Duplicate a
    fact you already hold and you pay storage; collapse a repeat and you lose
    that it recurred — which here was the entire information content.

    A fingerprint that *changes* for one container is worth an INFO line on its
    own: it means the container was recreated underneath the job.
    """
    try:
        fingerprint = read_container_host_key_fingerprint(container_name)
        value = fingerprint or ""
        previous = _host_key_seen.get(container_name)
        _host_key_seen[container_name] = value
        if previous == value:
            log.debug("host_key.unchanged job=%s container=%s", job_id, container_name)
            return
        if value:
            log.info(
                "host_key.observed job=%s fingerprint=%s%s",
                job_id,
                value,
                " (changed)" if previous else "",
            )
        else:
            log.info("host_key.unreadable job=%s container=%s", job_id, container_name)
    except Exception:  # pragma: no cover - observation must never break a launch
        pass


SSHD_INSTALL_BUDGET_DIRECT_SEC = 90.0
SSHD_INSTALL_BUDGET_PROXIED_SEC = 240.0


def _sshd_install_budget(container_name: str) -> float:
    """Seconds allowed for installing openssh-server in one container.

    A container on the restricted egress class reaches its package mirror
    through the filtering proxy, which is several times slower than a direct
    route; it is recognised by the proxy variables that class sets.
    """
    try:
        probe = subprocess.run(
            [
                "docker",
                "exec",
                container_name,
                "sh",
                "-c",
                'test -n "$http_proxy$HTTP_PROXY$https_proxy$HTTPS_PROXY"',
            ],
            capture_output=True,
            timeout=5,
        )
        proxied = probe.returncode == 0
    except (OSError, subprocess.SubprocessError):
        proxied = False
    return SSHD_INSTALL_BUDGET_PROXIED_SEC if proxied else SSHD_INSTALL_BUDGET_DIRECT_SEC


def _inject_ssh_keys(job_id: str, container_name: str, interactive: bool = False):
    """Fetch the job owner's SSH public keys from the API and inject into the container.

    Sets up /root/.ssh/authorized_keys and starts sshd if available.
    Best-effort: failures are logged but don't block the job. For interactive
    jobs, pushes user-visible log lines at each phase so the UI log stream
    doesn't silently end at "Setting up SSH…".

    Production guarantees (Phase 1.4 hardening):
      * Hard wall-clock budget of 45s — no single subprocess can exceed
        min(its-default, remaining-budget).
      * The `finally:` block ALWAYS emits a single summary line via _note()
        AND mirrors it to the container's PID-1 stdout (/proc/1/fd/1) so
        an already-attached web terminal sees the final state inline.
      * Exceptions and timeouts are caught and translated into a
        user-readable summary — nothing ever escapes this function.
    """

    def _note(msg: str, level: str = "info"):
        """Push a user-visible log line (only for interactive jobs)."""
        if interactive:
            try:
                _push_log_lines(
                    job_id, [{"message": msg, "level": level, "timestamp": time.time()}]
                )
            except Exception:
                pass

    def _mirror_to_container(msg: str):
        """Best-effort: echo a line to the container's PID-1 stdout so it
        shows up in docker logs AND any web terminal that's already attached
        via ``docker exec``. Wrapped in its own try/except with a 3s timeout
        so this can never block the finally block."""
        if not interactive:
            return
        try:
            subprocess.run(
                [
                    "docker",
                    "exec",
                    container_name,
                    "sh",
                    "-c",
                    f"printf '%s\\n' {_shell_quote(msg)} > /proc/1/fd/1 2>/dev/null || true",
                ],
                capture_output=True,
                timeout=3,
                check=False,
            )
        except Exception:
            pass

    start = time.monotonic()
    # Base budget 45s; extended by 45s if we have to install sshd on-demand.
    deadline = start + 45.0

    def _extend_budget(seconds: float) -> None:
        nonlocal deadline
        deadline += seconds

    def _remaining(default: float) -> float:
        """Clamp a subprocess timeout to the remaining wall-clock budget.
        Never returns less than 1s (so very-near-deadline calls still get
        a real chance, and TimeoutExpired will cleanly bubble to finally)."""
        return max(1.0, min(default, deadline - time.monotonic()))

    # Tracking flags for final summary composition.
    keys: list[str] = []
    sshd_present: bool = False
    sshd_started: bool = False
    root_password: str = ""
    final_msg: str = "[xcelsior] SSH setup complete"
    final_level: str = "info"

    try:
        # --- Fetch authorized keys from API (10s budget clamped to remaining) ---
        try:
            resp = _api_request(
                "get",
                _api_url(f"/agent/ssh-keys/{job_id}"),
                headers=_api_headers(),
                timeout=_remaining(10),
            )
            if resp.status_code == 200:
                keys = resp.json().get("keys", []) or []
            else:
                log.debug("SSH keys endpoint returned %d for job %s", resp.status_code, job_id)
        except Exception as e:
            log.warning("SSH key fetch failed for job %s: %s", job_id, e)

        if not keys:
            _note(
                "Tip: add an SSH public key at Settings → SSH Keys to enable direct SSH (root@host:port) into this instance. The web terminal works without a key.",
                level="info",
            )
            log.info(
                "No SSH keys for job %s — skipping authorized_keys setup; sshd will still start for future key injection",
                job_id,
            )

        # --- Prepare /root/.ssh (always — sshd needs it even with no keys) ---
        subprocess.run(
            ["docker", "exec", container_name, "mkdir", "-p", "/root/.ssh"],
            capture_output=True,
            timeout=_remaining(5),
        )
        subprocess.run(
            ["docker", "exec", container_name, "chmod", "700", "/root/.ssh"],
            capture_output=True,
            timeout=_remaining(5),
        )

        if keys:
            # Write authorized_keys
            authorized_keys = "\n".join(keys) + "\n"
            subprocess.run(
                [
                    "docker",
                    "exec",
                    container_name,
                    "sh",
                    "-c",
                    f"echo {_shell_quote(authorized_keys)} > /root/.ssh/authorized_keys && "
                    "chmod 600 /root/.ssh/authorized_keys",
                ],
                capture_output=True,
                timeout=_remaining(5),
            )
            log.info(
                "Injected %d SSH key(s) into container %s for job %s",
                len(keys),
                container_name,
                job_id,
            )
            _note(f"Injected {len(keys)} SSH key(s)")

        # --- Detect sshd, install if missing ---
        sshd_check = subprocess.run(
            ["docker", "exec", container_name, "which", "sshd"],
            capture_output=True,
            timeout=_remaining(5),
        )
        sshd_present = sshd_check.returncode == 0

        if not sshd_present:
            # Install openssh-server on demand so SSH keys actually work on
            # images that ship without it (pytorch, cuda, etc). Detect package
            # manager; install quietly; re-check for sshd. Extends the budget
            # by the install's own allowance only when we actually have to install.
            # The install used to get a 30 s slice of a 90 s total. Through the
            # restricted class's filtering proxy `apt-get update` alone takes
            # longer, so the customer's key was written and no sshd ever listened
            # (CVP-01 D8). The allowance now depends on how the container reaches
            # its package mirror.
            install_budget = _sshd_install_budget(container_name)
            _extend_budget(install_budget)
            _note("Installing OpenSSH server in container (one-time setup)…")
            install_script = (
                "set -e; "
                "if command -v apt-get >/dev/null 2>&1; then "
                "  export DEBIAN_FRONTEND=noninteractive; "
                "  apt-get update -qq >/dev/null 2>&1 && "
                "  apt-get install -y -qq --no-install-recommends openssh-server >/dev/null 2>&1; "
                "elif command -v dnf >/dev/null 2>&1; then "
                "  dnf install -y -q openssh-server >/dev/null 2>&1; "
                "elif command -v yum >/dev/null 2>&1; then "
                "  yum install -y -q openssh-server >/dev/null 2>&1; "
                "elif command -v apk >/dev/null 2>&1; then "
                "  apk add --quiet --no-cache openssh-server >/dev/null 2>&1; "
                "elif command -v microdnf >/dev/null 2>&1; then "
                "  microdnf install -y -q openssh-server >/dev/null 2>&1; "
                "else "
                "  echo 'no-package-manager' >&2; exit 2; "
                "fi; "
                "command -v sshd >/dev/null || "
                "  [ -x /usr/sbin/sshd ] || "
                "  { echo 'sshd still missing after install' >&2; exit 3; }"
            )
            install = subprocess.run(
                ["docker", "exec", container_name, "sh", "-c", install_script],
                capture_output=True,
                timeout=_remaining(install_budget),
            )
            sshd_present = install.returncode == 0
            if sshd_present:
                log.info("Installed openssh-server in container %s", container_name)
                _note("OpenSSH server installed")
            else:
                err = (
                    install.stderr.decode(errors="replace").strip()
                    if isinstance(install.stderr, bytes)
                    else (install.stderr or "").strip()
                )[:200]
                log.warning("sshd install failed in %s: %s", container_name, err)
                _note(
                    "Could not install OpenSSH server in this image — web terminal still works. "
                    "Add SSH keys at Settings → SSH Keys; direct SSH will be enabled on next launch with a compatible image.",
                    level="warning",
                )

        if sshd_present:
            # Generate host keys if missing
            subprocess.run(
                [
                    "docker",
                    "exec",
                    container_name,
                    "sh",
                    "-c",
                    "ls /etc/ssh/ssh_host_*_key 2>/dev/null || ssh-keygen -A",
                ],
                capture_output=True,
                timeout=_remaining(10),
            )
            # A0 of docs/host-key-fingerprint-plan.md: observe the value, store
            # nothing, publish nothing. `open_instance_access` returns
            # `host_key_fingerprint: null` today and says so honestly, which is
            # right but leaves an agent telling users their first SSH connection
            # cannot be verified.
            #
            # This ships alone and logs only, because instance images vary far
            # more than the control plane does — the rate of blanks across real
            # base images has to be known before anything depends on the value.
            _log_container_host_key_fingerprint(container_name, job_id)
            # Ensure PermitRootLogin is enabled and configure keepalive so SSH
            # sessions don't get cut by NAT/firewall idle timeouts. A password
            # is a second way in that a key holder never needs, open to anyone
            # who reaches the port; with a key, password sign-in is off.
            password_auth = "no" if keys else "yes"
            subprocess.run(
                [
                    "docker",
                    "exec",
                    container_name,
                    "sh",
                    "-c",
                    # Root signs in with the renter's SSH key. Only without a
                    # key is there a password: a strong random one per instance
                    # (see below), so a renter without a key can still connect.
                    "sed -i 's/^#*PermitRootLogin.*/PermitRootLogin yes/' /etc/ssh/sshd_config 2>/dev/null || true; "
                    f"sed -i 's/^#*PasswordAuthentication.*/PasswordAuthentication {password_auth}/' /etc/ssh/sshd_config 2>/dev/null || true; "
                    "sed -i 's/^#*KbdInteractiveAuthentication.*/KbdInteractiveAuthentication no/' /etc/ssh/sshd_config 2>/dev/null || true; "
                    "sed -i 's/^#*ChallengeResponseAuthentication.*/ChallengeResponseAuthentication no/' /etc/ssh/sshd_config 2>/dev/null || true; "
                    "sed -i '/^ClientAliveInterval/d;/^ClientAliveCountMax/d;/^TCPKeepAlive/d' /etc/ssh/sshd_config 2>/dev/null || true; "
                    f"printf '\\nPermitRootLogin yes\\nPasswordAuthentication {password_auth}\\nKbdInteractiveAuthentication no\\nClientAliveInterval 30\\nClientAliveCountMax 6\\nTCPKeepAlive yes\\n' >> /etc/ssh/sshd_config",
                ],
                capture_output=True,
                timeout=_remaining(5),
            )

            # Without an SSH key, a strong random root password per instance,
            # so the renter can still connect. The dashboard surfaces it in the
            # connection panel, and it's unique-per-job so compromise is scoped.
            # 20 chars, URL/terminal-safe alphabet (no ambiguous 0/O/1/l/I).
            # With a key there is none: password sign-in is off (above).
            if not keys:
                _pw_alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789"
                root_password = "".join(secrets.choice(_pw_alphabet) for _ in range(20))
                try:
                    pw_set = subprocess.run(
                        [
                            "docker",
                            "exec",
                            "-i",
                            container_name,
                            "chpasswd",
                        ],
                        input=f"root:{root_password}\n".encode(),
                        capture_output=True,
                        timeout=_remaining(5),
                    )
                    if pw_set.returncode != 0:
                        err = pw_set.stderr.decode(errors="replace").strip()
                        log.warning("chpasswd failed in %s: %s", container_name, err)
                        root_password = ""  # don't surface a password that wasn't set
                except Exception as e:
                    log.warning("chpasswd exception in %s: %s", container_name, e)
                    root_password = ""

            # Common CLI tools (rsync, git, curl, jq) — best-effort apt/apk install.
            try:
                tools_script = (
                    "need=''; "
                    "for b in rsync git curl jq; do "
                    '  command -v "$b" >/dev/null 2>&1 || need="$need $b"; '
                    "done; "
                    '[ -z "$need" ] && exit 0; '
                    "if command -v apt-get >/dev/null 2>&1; then "
                    "  export DEBIAN_FRONTEND=noninteractive; "
                    "  apt-get update -qq && "
                    "  apt-get install -y -qq rsync git curl jq ca-certificates "
                    "  >/tmp/xcelsior-apt.log 2>&1; "
                    "elif command -v apk >/dev/null 2>&1; then "
                    "  apk add --no-cache rsync git curl jq ca-certificates "
                    "  >/tmp/xcelsior-apk.log 2>&1; "
                    "fi"
                )
                # Detached: these are conveniences, not readiness. Run in the
                # foreground they shared the SSH budget, and on a slow mirror
                # were cut off half-installed (CVP-01 D9).
                subprocess.run(
                    ["docker", "exec", "-d", container_name, "sh", "-c", tools_script],
                    capture_output=True,
                    timeout=_remaining(10),
                )
            except Exception as e:
                log.debug("CLI tools install skipped for %s: %s", container_name, e)

            # Set up MOTD + custom shell prompt for the interactive instance.
            short = job_id[:8]
            # ASCII box — inner width matches "| " + title + " |" exactly.
            _motd_inner = 55
            _motd_title = "Xcelsior - GPU compute, on demand"
            _motd_pad = _motd_title[: _motd_inner - 2].ljust(_motd_inner - 2)
            motd = (
                "\n"
                f"  \033[36m+{'-' * _motd_inner}+\033[0m\n"
                f"  \033[36m|\033[0m {_motd_pad} \033[36m|\033[0m\n"
                f"  \033[36m+{'-' * _motd_inner}+\033[0m\n"
                "\n"
                f"  \033[2mInstance\033[0m  \033[1m{short}\033[0m\n"
                f"  \033[2mContainer\033[0m \033[1m{container_name}\033[0m\n"
                "  \033[2mGPU      \033[0m $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo 'detached')\n"
                "  \033[2mDocs     \033[0m \033[34mhttps://xcelsior.ca/docs\033[0m\n"
                "\n"
                "  \033[2mTip: run \033[0m\033[33mnvidia-smi\033[0m\033[2m to see GPU status, \033[0m\033[33mexit\033[0m\033[2m to disconnect.\033[0m\n"
                "\n"
            )
            # The box is 59 columns and a phone's terminal about 36, where it
            # wrapped into a mess. The same facts without the box fit 36.
            motd_narrow = (
                "\n"
                f"  \033[1;36m{_motd_title}\033[0m\n"
                "\n"
                f"  \033[2mInstance\033[0m  \033[1m{short}\033[0m\n"
                f"  \033[2mContainer\033[0m \033[1m{container_name}\033[0m\n"
                "  \033[2mGPU      \033[0m $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo 'detached')\n"
                "  \033[2mDocs     \033[0m \033[34mxcelsior.ca/docs\033[0m\n"
                "\n"
                "  \033[2mRun \033[0m\033[33mnvidia-smi\033[0m\033[2m for GPU status,\033[0m\n"
                "  \033[33mexit\033[0m\033[2m to disconnect.\033[0m\n"
                "\n"
            )
            # Shell rc snippet — idempotent. Sets PS1, prints Last login + MOTD once per session.
            # Uses a sentinel env var so it doesn't print twice if both /etc/profile.d and
            # /root/.bashrc end up sourcing it.
            profile = (
                "# Xcelsior interactive shell setup (managed — safe to re-run)\n"
                f"export XCELSIOR_INSTANCE='{short}'\n"
                "# Host-side tools (rsync, git, …) when bind-mounted\n"
                'if [ -d /opt/xcelsior/bin ]; then export PATH="/opt/xcelsior/bin:$PATH"; fi\n'
                "# Always land in /workspace (override vendor images like runpod/*)\n"
                "if [ -d /workspace ]; then cd /workspace 2>/dev/null || true; fi\n"
                "# Coloured prompt: user@xcelsior-<id>:cwd $\n"
                "PS1='\\[\\e[1;36m\\]\\u\\[\\e[0m\\]@\\[\\e[1;35m\\]xcelsior-'\"$XCELSIOR_INSTANCE\"'\\[\\e[0m\\]:\\[\\e[1;33m\\]\\w\\[\\e[0m\\]\\$ '\n"
                "export PS1\n"
                'if [ -z "$XCELSIOR_MOTD_SHOWN" ] && [ -t 1 ] && [ -r /etc/motd.xcelsior ]; then\n'
                "  export XCELSIOR_MOTD_SHOWN=1\n"
                "  printf 'Last login: %s\\n' \"$(date '+%a %b %e %H:%M:%S %Y')\" 2>/dev/null || true\n"
                # Width: the browser's, passed at connect (the PTY can still
                # read 0x0 here), else the PTY's (ssh sets it before the shell).
                "  _xcl_motd=/etc/motd.xcelsior\n"
                '  _xcl_cols="${XCELSIOR_TERM_COLS:-}"\n'
                "  case \"$_xcl_cols\" in ''|*[!0-9]*) _xcl_cols=$(stty size 2>/dev/null); "
                '_xcl_cols="${_xcl_cols#* }";; esac\n'
                "  case \"$_xcl_cols\" in ''|*[!0-9]*) _xcl_cols=0;; esac\n"
                '  if [ "$_xcl_cols" -gt 0 ] && [ "$_xcl_cols" -lt 60 ] && [ -r /etc/motd.xcelsior.narrow ]; then '
                "_xcl_motd=/etc/motd.xcelsior.narrow; fi\n"
                '  eval "echo \\"$(cat "$_xcl_motd")\\""\n'
                "  unset _xcl_motd _xcl_cols XCELSIOR_TERM_COLS\n"
                "fi\n"
            )
            # Loader injected into every login-shell startup file. Sourcing /etc/profile.d/xcelsior.sh
            # directly is safe because the file itself is idempotent (sentinel env guard).
            loader = "[ -r /etc/profile.d/xcelsior.sh ] && . /etc/profile.d/xcelsior.sh"
            # `grep -qF` matches literal string; `|| echo >>` makes the append idempotent.
            append_loader = (
                f"for rc in /etc/profile /etc/bash.bashrc /root/.bashrc /root/.profile /root/.bash_profile; do "
                f'  touch "$rc" 2>/dev/null; '
                f"  grep -qF 'profile.d/xcelsior.sh' \"$rc\" 2>/dev/null || "
                f'  echo {_shell_quote(loader)} >> "$rc"; '
                f"done"
            )
            # Some minimal images (Alpine, nvidia/cuda:*-base, distroless-ish) ship /etc/profile
            # WITHOUT the `for f in /etc/profile.d/*.sh` loop, so profile.d entries are dead.
            # Detect & inject the loop if missing.
            ensure_profile_d_loop = (
                "grep -qF '/etc/profile.d' /etc/profile 2>/dev/null || "
                "printf '\\n# Xcelsior: source /etc/profile.d/*.sh\\n"
                'for f in /etc/profile.d/*.sh; do [ -r "$f" ] && . "$f"; done\\n\' '
                ">> /etc/profile"
            )
            # Force root's login shell to bash if available (default on ubuntu is /bin/bash already,
            # but `nvidia/cuda:*-base` on debian-slim defaults root to /bin/sh which doesn't do PS1).
            set_root_shell = (
                "if command -v bash >/dev/null 2>&1; then "
                '  (command -v usermod >/dev/null 2>&1 && usermod -s "$(command -v bash)" root) '
                '  || (command -v chsh    >/dev/null 2>&1 && chsh -s "$(command -v bash)" root) '
                "  || sed -i 's|^root:\\(.*\\):[^:]*$|root:\\1:'\"$(command -v bash)\"'|' /etc/passwd 2>/dev/null "
                "  || true; "
                "fi"
            )
            subprocess.run(
                [
                    "docker",
                    "exec",
                    container_name,
                    "sh",
                    "-c",
                    f"echo {_shell_quote(motd)} > /etc/motd.xcelsior && "
                    f"echo {_shell_quote(motd_narrow)} > /etc/motd.xcelsior.narrow && "
                    f"echo {_shell_quote(profile)} > /etc/profile.d/xcelsior.sh && "
                    "chmod 644 /etc/motd.xcelsior /etc/motd.xcelsior.narrow /etc/profile.d/xcelsior.sh && "
                    + ensure_profile_d_loop
                    + " ; "
                    + _name_supplementary_groups_script(_device_group_names())
                    + " ; "
                    + append_loader
                    + " ; "
                    + set_root_shell
                    + " ; "
                    # Silence default debian/ubuntu motd noise so ours is the only banner shown
                    "rm -f /etc/update-motd.d/* 2>/dev/null; " ": > /etc/motd 2>/dev/null || true",
                ],
                capture_output=True,
                timeout=_remaining(15),
            )

            # Start sshd. Ensure privsep dir exists in the SAME exec so there's
            # no window for /run/sshd to disappear (seen on Ubuntu 24.04 pytorch
            # images where openssh-server postinst does not create /run/sshd —
            # it relies on systemd-tmpfiles which never runs in a container).
            sshd_start = subprocess.run(
                [
                    "docker",
                    "exec",
                    container_name,
                    "sh",
                    "-c",
                    "mkdir -p /run/sshd /var/run/sshd && "
                    "chmod 0755 /run/sshd /var/run/sshd && "
                    "/usr/sbin/sshd",
                ],
                capture_output=True,
                timeout=_remaining(8),
            )
            sshd_started = sshd_start.returncode == 0
            if sshd_started:
                log.info("sshd started in container %s", container_name)
                _note(
                    "SSH daemon ready — connections accepted"
                    if keys
                    else "SSH daemon started — password available on dashboard"
                )
            else:
                err = (
                    sshd_start.stderr.decode(errors="replace").strip()
                    if isinstance(sshd_start.stderr, bytes)
                    else (sshd_start.stderr or "").strip()
                )
                log.warning("sshd start failed in %s: %s", container_name, err)
                _note(f"SSH daemon failed to start: {err[:200]}", level="warning")
        else:
            log.info("sshd not found in image — web terminal only (container %s)", container_name)

        # --- Compose final summary based on observed state ---
        # When sshd isn't in the image, SSH keys do nothing — don't mention them.
        if sshd_started and keys:
            final_msg = f"[xcelsior] Terminal ready — SSH enabled ({len(keys)} key(s))"
        elif sshd_started and root_password:
            final_msg = "[xcelsior] Terminal ready — SSH enabled (password on dashboard; add a key at Settings → SSH Keys for passwordless login)"
        elif sshd_started:
            final_msg = "[xcelsior] Terminal ready — SSH daemon up but no credentials set"
            final_level = "warning"
        elif sshd_present and not sshd_started:
            final_msg = "[xcelsior] Terminal ready — web terminal only (sshd failed to start)"
            final_level = "warning"
        else:
            final_msg = "[xcelsior] Terminal ready — web terminal only (image has no sshd)"

    except subprocess.TimeoutExpired:
        final_msg = "[xcelsior] SSH setup timed out — web terminal still works"
        final_level = "warning"
        log.warning("SSH inject exceeded wall-clock budget for job %s", job_id)
    except Exception as e:
        final_msg = f"[xcelsior] SSH setup failed: {e} — web terminal still works"
        final_level = "warning"
        log.warning("SSH key injection failed for job %s: %s", job_id, e)
    finally:
        elapsed = time.monotonic() - start
        summary = f"{final_msg} ({elapsed:.1f}s)"
        log.info("SSH inject for job %s completed in %.1fs: %s", job_id, elapsed, final_msg)
        # Guarantee: the UI always sees exactly one final summary line, via both
        # the log stream and the container's PID-1 stdout (for already-attached WS).
        _note(summary, level=final_level)
        _mirror_to_container(summary)
        # Report final SSH state back to the control plane so the dashboard
        # can surface a customer-facing notice when something went wrong
        # (no sshd installable, daemon failed to start, key fetch failed,
        # etc). Best-effort — never blocks or raises.
        try:
            # "ok" means the user can connect via at least one auth method
            # (key OR password). Without sshd_started neither works.
            ssh_ok = bool(sshd_started) and (len(keys) > 0 or bool(root_password))
            _api_request(
                "post",
                _api_url(f"/agent/ssh-status/{job_id}"),
                headers=_api_headers(),
                json={
                    "ok": ssh_ok,
                    "sshd_present": bool(sshd_present),
                    "sshd_started": bool(sshd_started),
                    "key_count": len(keys),
                    "root_password": root_password if sshd_started else "",
                    "summary": final_msg,
                    "level": final_level,
                    "elapsed_sec": round(elapsed, 2),
                    "ts": time.time(),
                    # A1 of docs/host-key-fingerprint-plan.md. Read *after* the
                    # sshd setup above, so it is the key the container will
                    # actually present. `""` when nothing is readable — a
                    # non-interactive launch, or a host where the provider's
                    # proxy terminates SSH and the container holds no keys — and
                    # the API stores that as null rather than inventing one.
                    "host_key_fingerprint": read_container_host_key_fingerprint(container_name),
                },
                timeout=5,
            )
        except Exception as e:
            log.debug("ssh-status report failed for job %s: %s", job_id, e)


def _cdi_offers_gpus(uuids) -> bool:
    """True when Docker on this host can inject every one of these GPUs by CDI.

    An instance whose GPU came through the --gpus hook lost it at the host's
    next `systemctl daemon-reload` ("Failed to initialize NVML: Unknown
    Error"); one whose GPU came through CDI keeps it. Docker lists the CDI
    devices it can resolve (`nvidia.com/gpu=<UUID>`, from the spec the NVIDIA
    Container Toolkit writes). Anything short of all of them, or no answer,
    keeps the --gpus path. XCELSIOR_GPU_CDI=0 turns it off.
    """
    if os.environ.get("XCELSIOR_GPU_CDI", "").strip() == "0":
        return False
    if not isinstance(uuids, (list, tuple)) or not uuids:
        return False
    try:
        out = subprocess.run(
            ["docker", "info", "--format", "{{json .DiscoveredDevices}}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        listed = json.loads(out.stdout or "null") or []
    except (OSError, subprocess.SubprocessError, ValueError):
        return False
    if not isinstance(listed, list):
        return False
    ids = {str(d.get("ID", "")) for d in listed if isinstance(d, dict) and d.get("Source") == "cdi"}
    return all(f"nvidia.com/gpu={u}" in ids for u in uuids)


def _gpu_request_via_cdi(docker_args: list[str], uuids) -> list[str]:
    """Ask for the reserved GPUs by CDI instead of --gpus, where the host can.

    ``security.build_secure_docker_args`` writes ``--gpus "device=<UUIDs>"``.
    upgrade_agent does not refresh security.py on a host, so the swap happens
    here: for a runc container (no ``--runtime``; gVisor keeps its own GPU
    path) whose GPUs Docker can all inject by CDI, that pair becomes one
    ``--device nvidia.com/gpu=<UUID>`` per GPU. The same GPUs, the same
    NVIDIA_VISIBLE_DEVICES; only how the device nodes get in changes.
    """
    if "--runtime" in docker_args or "--gpus" not in docker_args:
        return docker_args
    if not isinstance(uuids, (list, tuple)) or not uuids:
        return docker_args
    at = docker_args.index("--gpus")
    if at + 1 >= len(docker_args) or docker_args[at + 1] != f'"device={",".join(uuids)}"':
        return docker_args
    if not _cdi_offers_gpus(uuids):
        return docker_args
    cdi = [part for uuid in uuids for part in ("--device", f"nvidia.com/gpu={uuid}")]
    return docker_args[:at] + cdi + docker_args[at + 2 :]


def _shell_quote(s: str) -> str:
    """Shell-escape a string for use in sh -c."""
    return "'" + s.replace("'", "'\\''") + "'"


_GROUP_NAME_RE = re.compile(r"\A[a-z_][a-z0-9_-]{0,31}\Z")


def _device_group_names() -> dict[int, str]:
    """This host's names for the groups that own the GPU device nodes.

    NVIDIA's CDI spec adds those groups' ids to a container's processes
    (``additionalGids``, e.g. 992 for /dev/dri/renderD128), but the image has
    no name for them, so Ubuntu's bashrc printed ``groups: cannot find name
    for group ID 992`` in every shell.
    """
    import glob
    import grp

    names: dict[int, str] = {}
    for path in sorted(glob.glob("/dev/dri/*") + glob.glob("/dev/nvidia*")):
        try:
            gid = os.stat(path).st_gid
            if gid and gid not in names:
                name = grp.getgrgid(gid).gr_name
                if _GROUP_NAME_RE.fullmatch(name):
                    names[gid] = name
        except (OSError, KeyError):
            continue
    return names


def _name_supplementary_groups_script(names: dict[int, str]) -> str:
    """Shell giving each unnamed group id of the container's processes a name.

    The host's name when it has one the image does not already use, else
    ``hostgid<id>``. Groups the image already names are left alone.
    """
    pairs = " ".join(
        f"{gid}:{name}" for gid, name in sorted(names.items()) if _GROUP_NAME_RE.fullmatch(name)
    )
    lookup = (
        f'for p in {pairs}; do [ "${{p%%:*}}" = "$g" ] && n="${{p#*:}}"; done; ' if pairs else ""
    )
    return (
        "for g in $(id -G 2>/dev/null); do "
        'grep -q "^[^:]*:[^:]*:$g:" /etc/group 2>/dev/null && continue; '
        "n=; "
        + lookup
        + 'if [ -z "$n" ] || grep -q "^$n:" /etc/group 2>/dev/null; then n="hostgid$g"; fi; '
        'echo "$n:x:$g:" >> /etc/group; '
        "done"
    )


def _kill_container(container_name):
    """Force-kill and remove a container."""
    with suppress(Exception):
        subprocess.run(
            ["docker", "unpause", container_name],
            capture_output=True,
            timeout=10,
        )
    with suppress(Exception):
        subprocess.run(
            ["docker", "kill", container_name],
            capture_output=True,
            timeout=10,
        )
    _remove_container(container_name)


def _remove_container(container_name):
    """Remove a container (force). Falls back to removing by ID if name fails."""
    with suppress(Exception):
        subprocess.run(
            ["docker", "unpause", container_name],
            capture_output=True,
            timeout=10,
        )
    try:
        result = subprocess.run(
            ["docker", "rm", "-f", container_name],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if result.returncode != 0 and "No such container" not in result.stderr:
            log.warning(
                "docker rm -f %s failed: %s — trying by ID", container_name, result.stderr.strip()
            )
            # Fallback: find container ID by name and remove by ID
            ps = subprocess.run(
                ["docker", "ps", "-a", "--filter", f"name=^/{container_name}$", "-q"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            for cid in ps.stdout.strip().splitlines():
                if cid:
                    with suppress(Exception):
                        subprocess.run(["docker", "unpause", cid], capture_output=True, timeout=10)
                    subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=10)
                    log.info("Removed container %s by ID %s", container_name, cid)
    except Exception as e:
        log.warning("_remove_container(%s) error: %s", container_name, e)
    # After the container, so its snapshot image is no longer in use.
    _remove_resume_companions(container_name)


# ── Telemetry Push Thread ─────────────────────────────────────────────
# Per REPORT_FEATURE_2.md §3: "Enhance agent to report GPU metrics every 5s."
# Reuses security.py's get_gpu_telemetry() which delegates to NVML when available.
# Per REPORT_FEATURE_1.md: collect metrics at 10-15 second intervals.

TELEMETRY_INTERVAL = int(os.environ.get("XCELSIOR_TELEMETRY_INTERVAL", "10"))


def _sample_io_delta(state: dict) -> dict:
    """Return host-level net/disk throughput in Mbps / MB/s since the previous
    sample. ``state`` is a mutable dict carrying the previous counters between
    calls; first call returns zeros and primes the state.

    P2.4 — surfaces bandwidth + disk IO on the host dashboard. We sum across
    interfaces/disks (renter cares about aggregate throughput, not per-NIC).
    Falls back to zeros if psutil is unavailable or the counters are missing,
    so the telemetry pipeline never breaks.
    """
    if psutil is None:
        return {
            "net_rx_mbps": 0.0,
            "net_tx_mbps": 0.0,
            "disk_read_mb_s": 0.0,
            "disk_write_mb_s": 0.0,
        }
    now = time.monotonic()
    out = {"net_rx_mbps": 0.0, "net_tx_mbps": 0.0, "disk_read_mb_s": 0.0, "disk_write_mb_s": 0.0}
    try:
        net = psutil.net_io_counters(pernic=False)
        disk = psutil.disk_io_counters(perdisk=False)
    except Exception:
        return out
    prev_t = state.get("t")
    prev_net = state.get("net")
    prev_disk = state.get("disk")
    state["t"] = now
    state["net"] = net
    state["disk"] = disk
    if prev_t is None or prev_net is None or prev_disk is None:
        return out
    dt = max(now - prev_t, 0.001)
    # Net counters are cumulative bytes. Mbps = megabits per second.
    try:
        rx_bytes = max(net.bytes_recv - prev_net.bytes_recv, 0)
        tx_bytes = max(net.bytes_sent - prev_net.bytes_sent, 0)
        out["net_rx_mbps"] = round((rx_bytes * 8) / dt / 1_000_000, 2)
        out["net_tx_mbps"] = round((tx_bytes * 8) / dt / 1_000_000, 2)
    except Exception:
        pass
    if disk is not None and prev_disk is not None:
        try:
            r_bytes = max(disk.read_bytes - prev_disk.read_bytes, 0)
            w_bytes = max(disk.write_bytes - prev_disk.write_bytes, 0)
            out["disk_read_mb_s"] = round(r_bytes / dt / 1_000_000, 2)
            out["disk_write_mb_s"] = round(w_bytes / dt / 1_000_000, 2)
        except Exception:
            pass
    return out


def _sample_host_utilization() -> dict:
    """Return host CPU/RAM percentages for lightweight dashboard telemetry."""
    if psutil is None:
        return {"cpu_util_pct": 0.0, "system_memory_pct": 0.0}
    try:
        mem = psutil.virtual_memory()
        return {
            "cpu_util_pct": round(float(psutil.cpu_percent(interval=None)), 1),
            "system_memory_pct": round(float(getattr(mem, "percent", 0.0) or 0.0), 1),
        }
    except Exception:
        return {"cpu_util_pct": 0.0, "system_memory_pct": 0.0}


def _gpu_sample(gpu: dict, position: int) -> dict:
    """One GPU's entry in the telemetry report's ``gpus`` list.

    The server keeps these per GPU (``telemetry_samples``) and shows a renter
    only the entries for the GPUs their run was given, with only these fields
    (``gpu_telemetry.RENTER_GPU_FIELDS`` on the server; a test holds the two
    equal). ``gpu_uuid`` is empty when the reading came from the nvidia-smi
    fallback without one; the server then matches the entry by index.
    """

    def num(key: str) -> float | None:
        value = gpu.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return round(float(value), 2)
        return None

    index = gpu.get("index")
    return {
        "index": index if type(index) is int else position,
        "gpu_uuid": str(gpu.get("gpu_uuid") or gpu.get("uuid") or ""),
        "utilization": num("utilization"),
        "memory_util": num("memory_util"),
        "memory_used_gb": num("memory_used_gb"),
        "memory_total_gb": num("memory_total_gb"),
        "temp": num("temperature_c"),
        "power_draw_w": num("power_draw_w"),
        "power_limit_w": num("power_limit_w"),
    }


def telemetry_loop():
    """Background thread: push GPU metrics to scheduler every TELEMETRY_INTERVAL seconds.

    Per REPORT_FEATURE_1.md §Lightweight Monitoring with NVML:
    Collects GPU utilization, memory utilization (allocated + reserved for
    fragmentation detection), thermal data (current + rolling average),
    power consumption, and PCIe bandwidth at 10-15 second intervals.
    NFS health probe runs every ~60 seconds (every 6th iteration).
    """
    _nfs_probe_counter = 0
    _NFS_PROBE_EVERY = max(1, 60 // max(TELEMETRY_INTERVAL, 1))  # ~60s
    # P2.4 — prime last-sample state for bandwidth / disk IO delta math.
    _io_state: dict = {"t": None, "net": None, "disk": None}
    while not _shutdown.is_set():
        try:
            telemetry = get_gpu_telemetry()
            if telemetry:
                # Build compact metrics payload from first GPU (multi-GPU: aggregate)
                gpu = telemetry[0]
                metrics = {
                    "utilization": gpu.get("utilization", 0),
                    "memory_util": gpu.get("memory_util", 0),
                    "temp": gpu.get("temperature_c", 0),
                    "temp_avg": gpu.get("temperature_avg_c", gpu.get("temperature_c", 0)),
                    "power_draw_w": gpu.get("power_draw_w", 0),
                    "power_limit_w": gpu.get("power_limit_w", 0),
                    "pcie_gen": gpu.get("pcie_gen", ""),
                    "pcie_width": gpu.get("pcie_width", ""),
                    "pcie_tx_mb_s": gpu.get("pcie_tx_mb_s", 0),
                    "pcie_rx_mb_s": gpu.get("pcie_rx_mb_s", 0),
                    "gpu_count": len(telemetry),
                    # Memory fragmentation detection (REPORT_FEATURE_1.md)
                    "memory_total_gb": gpu.get("memory_total_gb", 0),
                    "memory_used_gb": gpu.get("memory_used_gb", 0),
                    "memory_free_gb": gpu.get("memory_free_gb", 0),
                    "torch_memory_allocated_bytes": gpu.get("torch_memory_allocated_bytes", 0),
                    "torch_memory_reserved_bytes": gpu.get("torch_memory_reserved_bytes", 0),
                    "memory_fragmentation_pct": gpu.get("memory_fragmentation_pct", 0.0),
                }

                # ECC memory errors
                metrics["memory_errors"] = gpu.get("memory_errors", 0)

                # Every GPU, for per-GPU history and each renter's own view.
                # One entry per index: the server drops a list that repeats one.
                samples = {}
                for position, reading in enumerate(telemetry):
                    entry = _gpu_sample(reading, position)
                    samples.setdefault(entry["index"], entry)
                metrics["gpus"] = list(samples.values())

                # P2.4 — host bandwidth + disk IO deltas (aggregate across NICs/disks)
                metrics.update(_sample_io_delta(_io_state))
                metrics.update(_sample_host_utilization())

                # Active container count
                with _active_lock:
                    metrics["active_jobs"] = len(_active_containers)

                # Volume mount health — only probe every ~60s to avoid overhead
                _nfs_probe_counter += 1
                if _nfs_probe_counter >= _NFS_PROBE_EVERY:
                    _nfs_probe_counter = 0
                    try:
                        vol_health = []
                        nfs_healthy = True
                        if os.path.isdir(VOLUME_BASE_DIR):
                            for entry in os.listdir(VOLUME_BASE_DIR):
                                if entry.endswith(".img"):
                                    continue
                                mp = os.path.join(VOLUME_BASE_DIR, entry)
                                # Skip symlinks to prevent information disclosure
                                if os.path.islink(mp):
                                    continue
                                if not os.path.isdir(mp):
                                    continue
                                try:
                                    # Use a subprocess with timeout to avoid hanging Python
                                    # if the NFS mount is stale. With hard mounts, stat will
                                    # block indefinitely on an unreachable server, so the 3s
                                    # timeout is the critical safety guard here.
                                    stat_result = subprocess.run(
                                        ["stat", "-f", "--format=%b %f %S", mp],
                                        capture_output=True,
                                        text=True,
                                        timeout=3,
                                    )
                                    if stat_result.returncode == 0:
                                        parts = stat_result.stdout.strip().split()
                                        blocks, bfree, bsize = (
                                            int(parts[0]),
                                            int(parts[1]),
                                            int(parts[2]),
                                        )
                                        total = (blocks * bsize) / (1024**3)
                                        used = ((blocks - bfree) * bsize) / (1024**3)
                                        vol_health.append(
                                            {
                                                "volume_id": entry,
                                                "mounted": True,
                                                "total_gb": round(total, 2),
                                                "used_gb": round(used, 2),
                                            }
                                        )
                                    else:
                                        vol_health.append(
                                            {
                                                "volume_id": entry,
                                                "mounted": False,
                                                "total_gb": 0,
                                                "used_gb": 0,
                                            }
                                        )
                                        nfs_healthy = False
                                except (subprocess.TimeoutExpired, OSError):
                                    vol_health.append(
                                        {
                                            "volume_id": entry,
                                            "mounted": False,
                                            "total_gb": 0,
                                            "used_gb": 0,
                                        }
                                    )
                                    nfs_healthy = False
                        if vol_health:
                            metrics["volume_health"] = vol_health
                        metrics["nfs_healthy"] = nfs_healthy
                    except Exception:
                        pass  # Non-critical; don't let volume scan break telemetry

                report_telemetry(metrics)
            else:
                metrics = {
                    "utilization": 0,
                    "memory_util": 0,
                    "gpu_count": 0,
                    "memory_total_gb": 0,
                    "memory_used_gb": 0,
                    "memory_free_gb": 0,
                }
                metrics.update(_sample_io_delta(_io_state))
                metrics.update(_sample_host_utilization())
                with _active_lock:
                    metrics["active_jobs"] = len(_active_containers)
                report_telemetry(metrics)
        except Exception as e:
            log.debug("Telemetry loop error: %s", e)

        # Interruptible sleep
        for _ in range(TELEMETRY_INTERVAL):
            if _shutdown.is_set():
                return
            time.sleep(1)


# ── Mining Detection Thread ──────────────────────────────────────────


_DOCKER_CGROUP_ID = re.compile(r"(?:docker-|/docker/)([0-9a-f]{64})")


def _container_id_for_pid(pid):
    """Docker container ID that host PID `pid` runs in, or None for host processes."""
    try:
        with open(f"/proc/{pid}/cgroup") as f:
            m = _DOCKER_CGROUP_ID.search(f.read())
    except OSError:
        return None
    return m.group(1) if m else None


def _job_containers_on_gpu(gpu_index, active):
    """Subset of `active` (job_id -> container name) whose processes use GPU `gpu_index`.

    Returns None when GPU-process attribution is unavailable. An empty dict
    means the load on that GPU comes from processes that are not job
    containers (e.g. the host's own inference services), which must never
    get a tenant's job killed or reported as mining.
    """
    pids = get_gpu_compute_pids(gpu_index)
    if pids is None:
        return None
    gpu_cids = {cid for cid in map(_container_id_for_pid, pids) if cid}
    if not gpu_cids:
        return {}
    on_gpu = {}
    for job_id, cname in active.items():
        r = subprocess.run(
            ["docker", "inspect", "-f", "{{.Id}}", cname],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip() in gpu_cids:
            on_gpu[job_id] = cname
    return on_gpu


def _gpu_sample_key(gpu: dict) -> str:
    """The key mining_response.Responder.record_gpu_samples files a GPU under."""
    return str(gpu.get("gpu_uuid") or gpu.get("uuid") or gpu.get("index"))


def _gpu_shared_with_host(gpu_index) -> bool:
    """True when a process outside every container holds a compute context on this GPU.

    The power rung lowers the whole device, so it is skipped on a GPU the
    provider's own services are using. Unknown counts as shared.
    """
    pids = get_gpu_compute_pids(gpu_index)
    if pids is None:
        return True
    return any(not _container_id_for_pid(pid) for pid in pids)


def _mining_docker(args: list[str], timeout: int) -> tuple[int, str]:
    try:
        r = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        log.debug("docker %s failed: %s", args[:1], e)
        return 1, ""
    return r.returncode, r.stdout or ""


def _mining_privd(op: str, **args) -> dict:
    try:
        return worker_privileged.call(op, **args) or {"ok": False}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _mining_report(episode, evidence: dict) -> dict:
    """One pass of an episode to the control plane; its reply, or {} when unreachable."""
    signals = evidence.get("signals") or []
    reason = "; ".join(str(sig.get("detail") or sig.get("name") or "") for sig in signals)[:500]
    data = {
        "host_id": HOST_ID,
        "job_id": episode.job_id,
        "container_name": episode.container_name,
        "rung": episode.rung or None,
        "confidence": max(0.0, min(1.0, float(episode.confidence or 0.0))),
        "reason": reason,
        "evidence": evidence,
        "timestamp": time.time(),
    }
    try:
        resp = _api_request(
            "post",
            _api_url("/agent/mining-alert"),
            json=data,
            headers=_api_headers(),
            timeout=10,
        )
        reply = resp.json() if resp is not None and resp.status_code == 200 else {}
    except (requests.RequestException, ValueError):
        return {}
    return reply if isinstance(reply, dict) else {}


def _mining_notify(job_id: str, text: str) -> None:
    with suppress(Exception):
        _push_log_lines(job_id, [{"message": text, "level": "warning", "timestamp": time.time()}])


def _mining_terminate(job_id: str, container_name: str) -> None:
    # Never under _active_lock: the terminal report settles the attempt, and
    # forgetting it takes that (non-reentrant) lock again.
    _kill_container(container_name)
    report_job_status(job_id, "terminated", policy_reason="mining_detected")
    with _active_lock:
        if _active_containers.get(job_id) == container_name:
            _active_containers.pop(job_id, None)


def _build_mining_responder():
    """The §3 responder bound to this host, or None when its module is missing."""
    try:
        import mining_response
        from security import MINING_POOL_PORTS
    except ImportError as e:
        log.error("Resource-abuse response unavailable (%s); reporting only", e)
        return None
    return mining_response.Responder(
        docker=_mining_docker,
        privd=_mining_privd,
        report=_mining_report,
        notify=_mining_notify,
        terminate=_mining_terminate,
        pool_ports=tuple(MINING_POOL_PORTS),
    )


def mining_detection_loop():
    """Background thread: watch each job container for resource abuse (CVP-01 §3).

    Every pass records GPU telemetry and then looks at one container at a
    time: the GPUs it holds a compute context on, its processes, its
    connections and its CPU. `mining_response.Responder` scores that and moves
    that one container along flag, throttle, suspend, terminate. The GPU
    profile alone tops out below the suspend threshold, so nothing is ended on
    a load pattern that single-GPU training also produces.

    A response acts only on a workload it can name. Load from processes that
    are not job containers is ignored. When GPU-process attribution is
    unavailable no container is given that GPU's samples, so nothing is done
    on them; the control plane is told once per episode so an operator can
    look. (The old fallback treated every active job as a suspect.)
    """
    responder = _build_mining_responder()
    restored = False
    unattributed_reported = set()

    while not _shutdown.is_set():
        # Wait for the check interval (interruptible)
        for _ in range(MINING_CHECK_INTERVAL):
            if _shutdown.is_set():
                return
            time.sleep(1)

        telemetry = get_gpu_telemetry()
        if _shutdown.is_set():
            return
        with _active_lock:
            active = dict(_active_containers)
        if responder is not None and not restored:
            responder.restore_after_restart(set(active.values()))
            restored = True
        if responder is not None:
            responder.record_gpu_samples(telemetry, time.time())

        held: dict[str, dict[str, int]] = {}  # container name -> {gpu key: nvml index}
        shared: dict[str, bool] = {}
        for gpu in telemetry:
            idx = gpu["index"]
            suspects = _job_containers_on_gpu(idx, active) if active else {}
            if suspects is None:
                is_mining, confidence, reason = check_mining_heuristic(gpu)
                if is_mining and idx not in unattributed_reported:
                    log.warning(
                        "GPU %d matches the mining signature but its processes cannot be "
                        "attributed to a job; reporting only, nothing is acted on (%s)",
                        idx,
                        reason,
                    )
                    report_mining_alert(
                        idx, confidence, f"{reason}; attribution unavailable, no action taken"
                    )
                    unattributed_reported.add(idx)
                elif not is_mining:
                    unattributed_reported.discard(idx)
                continue
            unattributed_reported.discard(idx)
            if not suspects:
                continue
            gpu_shared = _gpu_shared_with_host(idx)
            for cname in suspects.values():
                held.setdefault(cname, {})[_gpu_sample_key(gpu)] = idx
                shared[cname] = shared.get(cname, False) or gpu_shared

        if responder is None:
            continue
        for job_id, cname in active.items():
            gpus = held.get(cname, {})
            try:
                responder.observe(
                    job_id,
                    cname,
                    gpu_keys=list(gpus),
                    shared_gpu=shared.get(cname, True),
                    gpu_indices=dict(gpus),
                )
            except Exception as e:
                # One container's failed pass must not end the watch on the others.
                log.warning("Resource-abuse pass failed for %s: %s", cname, e)
        for cname in set(responder.episodes) - set(active.values()):
            responder.forget(cname)


def _memory_share(num_gpus) -> float:
    """This job's share of the host's RAM: GPUs leased over GPUs on the host."""
    try:
        total = len(get_gpu_telemetry() or [])
        leased = int(num_gpus or 1)
    except Exception:
        return 1.0
    if total <= 0 or leased <= 0:
        return 1.0
    return min(1.0, leased / total)


# ── Disk guard ───────────────────────────────────────────────────────
#
# CVP-01 T-17. An interactive container has a writable layer and nothing
# bounded it: one tenant could fill Docker's disk, which stalls every other
# container on the host and the worker's own journal. Where the storage driver
# can enforce a quota Docker is given one at create. Everywhere else (ext4,
# which is most provider machines) this loop is the bound. The unit of action
# is one container: the one over its quota, or, when the disk is nearly full,
# the largest writable layer if it is large enough to be the cause. A full disk
# no tenant caused ends no tenant's work.

DISK_GUARD_INTERVAL = int(os.environ.get("XCELSIOR_DISK_GUARD_INTERVAL", "30"))
DISK_GUARD_MEASURE_EVERY = 10  # passes between full measurements while space is fine
CONTAINER_DISK_GB = int(os.environ.get("XCELSIOR_CONTAINER_DISK_GB", "100"))
HOST_DISK_FLOOR_GB = int(os.environ.get("XCELSIOR_HOST_DISK_FLOOR_GB", "10"))
DISK_QUOTA_REASON = "disk_quota_exceeded"
_GIB = 1024**3
_docker_storage: dict | None = None


def _docker_storage_info() -> dict:
    """Docker's data directory and whether it can enforce a per-container size."""
    global _docker_storage
    if _docker_storage is not None:
        return _docker_storage
    info = {"root": "/var/lib/docker", "quota": False}
    try:
        out = subprocess.run(
            ["docker", "info", "--format", "{{.DockerRootDir}}|{{.Driver}}|{{json .DriverStatus}}"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if out.returncode:
            return info  # not cached: Docker may only be starting
        root, driver, status = (out.stdout.strip().split("|", 2) + ["", ""])[:3]
        if root:
            info["root"] = root
        on_xfs = driver == "overlay2" and '"xfs"' in status.lower()
        if on_xfs:
            mount = subprocess.run(
                ["findmnt", "-no", "OPTIONS", "-T", info["root"]],
                capture_output=True,
                text=True,
                timeout=10,
            )
            options = set(mount.stdout.strip().split(","))
            info["quota"] = mount.returncode == 0 and bool(options & {"prjquota", "pquota"})
    except (OSError, subprocess.SubprocessError):
        return info
    _docker_storage = info
    return info


def container_disk_quota_gb(interactive: bool) -> int | None:
    """The size Docker itself can hold a container's writable layer to, or None.

    Batch containers have a read-only root and bounded tmpfs, so only an
    interactive one needs it. Passing --storage-opt where the driver cannot
    enforce it makes Docker refuse the container, so the answer is None unless
    the host is known to support it.
    """
    if not interactive or CONTAINER_DISK_GB <= 0:
        return None
    return CONTAINER_DISK_GB if _docker_storage_info()["quota"] else None


#: The most an image may keep in its home for a batch job to get an empty,
#: writable one in its place: a shell's dotfiles and a tool's config, not software.
_BATCH_HOME_SKELETON_BYTES = 1 << 20
_BATCH_HOME_SKELETON_ENTRIES = 200


def _image_home_is_skeleton(image: str, home: str) -> bool:
    """Whether the image's ``home`` holds only dot-entries and empty directories.

    Read from a container that is created and never started, so no code in the
    image runs. A home the image does not have hides nothing. Anything this
    cannot read counts as content, which leaves the home as the image has it.
    """
    try:
        made = subprocess.run(
            ["docker", "create", "--label", "xcelsior.inspect=home", "--entrypoint", "/", image],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if made.returncode != 0 or not made.stdout.strip():
        return False
    cid = made.stdout.strip()
    proc = None
    try:
        proc = subprocess.Popen(
            ["docker", "cp", f"{cid}:{home}", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None
        total = entries = 0
        top_dirs: set[str] = set()
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
                for member in tar:
                    parts = member.name.strip("/").split("/")[1:]
                    if not parts:
                        continue  # the home itself
                    entries += 1
                    total += max(member.size, 0)
                    if entries > _BATCH_HOME_SKELETON_ENTRIES or total > _BATCH_HOME_SKELETON_BYTES:
                        return False
                    top = parts[0]
                    if top.startswith("."):
                        continue
                    if len(parts) == 1 and member.isdir():
                        top_dirs.add(top)
                        continue
                    return False  # a file, a link, or something inside a directory
        except tarfile.ReadError:
            # Nothing was streamed: the image has no such home, or cp failed.
            proc.wait(timeout=30)
            err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
            return "could not find the file" in err.lower() or "no such" in err.lower()
        return proc.wait(timeout=30) == 0
    except (OSError, subprocess.SubprocessError, tarfile.TarError):
        return False
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            with suppress(Exception):
                proc.wait(timeout=10)
        with suppress(Exception):
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=30)


def batch_home_to_cover(image: str, environment: dict | None) -> str | None:
    """The home a batch container gets a writable tmpfs over, or None to leave it.

    A batch container runs as 1000:1000 on a read-only root, so an image whose
    home is part of that root cannot write there, and anything that caches to ~
    (pip, Hugging Face, matplotlib, Jupyter) fails. See security.batch_home_tmpfs.

    The tmpfs replaces what the image keeps in its home, so it goes only over a
    home that holds nothing a job could need (_image_home_is_skeleton). A home
    the job's own environment names is the job's (serverless workers put theirs
    on a cache volume), and a working directory below the home would be hidden
    with it, so both are left as they are. So is an image that declares no
    HOME: Docker then picks one from the image's passwd, which may be anything.
    """
    if environment and "HOME" in environment:
        return None
    try:
        out = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{json .Config}}", image],
            capture_output=True,
            text=True,
            timeout=30,
        )
        config = json.loads(out.stdout) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    declared = [
        str(e).split("=", 1)[1] for e in (config.get("Env") or []) if str(e).startswith("HOME=")
    ]
    if not declared or not declared[-1].startswith("/"):
        return None
    home = posixpath.normpath(declared[-1])
    if home == "/" or home.startswith("//"):
        return None
    workdir = posixpath.normpath(str(config.get("WorkingDir") or "/"))
    if workdir.startswith(home + "/"):
        return None
    if not _image_home_is_skeleton(image, home):
        return None
    return home


def _container_writable_bytes(container_name: str) -> int | None:
    try:
        out = subprocess.run(
            ["docker", "inspect", "--size", "--format", "{{.SizeRw}}", container_name],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return int(out.stdout.strip()) if out.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def disk_guard_decide(
    free_bytes: int, sizes: dict[str, int], *, quota_bytes: int, floor_bytes: int
) -> tuple[list[str], bool]:
    """Which jobs to stop, and whether the disk is low with no tenant to name.

    Pure, so the rule can be tested without a disk.
    """
    over = sorted(job for job, size in sizes.items() if quota_bytes > 0 and size > quota_bytes)
    if over:
        return over, False
    if floor_bytes > 0 and free_bytes < floor_bytes:
        if sizes:
            job = max(sizes, key=lambda j: sizes[j])
            if sizes[job] >= floor_bytes:
                return [job], False
        return [], True
    return [], False


def _stop_for_disk(job_id: str, container_name: str, used_bytes: int, message: str) -> None:
    """End one container for its disk use; the outcome is journaled first.

    Without the journaled outcome the exit monitor finds the container
    missing, which is not proof of failure (see _v2_fail_serverless_health).
    """
    with _v2_attempts_lock:
        auth = _v2_attempts.get(job_id)
        if auth is None or auth.get("container_name") != container_name:
            return
        auth["pending_terminal_report"] = {"status": "failed", "failure_code": DISK_QUOTA_REASON}
        if not _v2_journal_save():
            log.error("Disk stop for job %s could not be journaled", job_id)
    log.error(
        "Stopping job %s (%s): writable layer is %.1f GiB — %s",
        job_id,
        container_name,
        used_bytes / _GIB,
        message,
    )
    _kill_container(container_name)
    report_job_status(
        job_id,
        "failed",
        error_message=message,
        policy_reason=DISK_QUOTA_REASON,
        expected_v2_auth=auth,
    )
    with _active_lock:
        if _active_containers.get(job_id) == container_name:
            _active_containers.pop(job_id, None)


def disk_guard_pass(*, measure: bool) -> bool:
    """One look at the disk. Returns True when the next pass should measure too."""
    try:
        free = shutil.disk_usage(_docker_storage_info()["root"]).free
    except OSError:
        return False
    floor = HOST_DISK_FLOOR_GB * _GIB
    quota = CONTAINER_DISK_GB * _GIB
    tight = floor > 0 and free < 2 * floor
    if not (measure or tight):
        return False
    with _active_lock:
        active = dict(_active_containers)
    sizes = {}
    for job_id, cname in active.items():
        size = _container_writable_bytes(cname)
        if size is not None:
            sizes[job_id] = size
    stop, unattributed = disk_guard_decide(free, sizes, quota_bytes=quota, floor_bytes=floor)
    for job_id in stop:
        if sizes[job_id] > quota > 0:
            message = (
                f"This instance wrote more than {CONTAINER_DISK_GB} GB to its own disk and was "
                "stopped to protect the machine. Keep large files on a volume."
            )
        else:
            message = (
                "The machine ran out of disk space and this instance held the most; it was "
                "stopped to protect the machine. Keep large files on a volume."
            )
        _stop_for_disk(job_id, active[job_id], sizes[job_id], message)
    if unattributed:
        log.error(
            "Docker disk has %.1f GiB free (floor %d GiB) and no job's writable layer accounts "
            "for it; stopping nothing",
            free / _GIB,
            HOST_DISK_FLOOR_GB,
        )
    return tight


def disk_guard_loop():
    """Background thread: bound what a tenant can write to Docker's disk."""
    passes = 0
    measure_next = True
    while not _shutdown.is_set():
        for _ in range(DISK_GUARD_INTERVAL):
            if _shutdown.is_set():
                return
            time.sleep(1)
        passes += 1
        try:
            measure_next = disk_guard_pass(
                measure=measure_next or passes % DISK_GUARD_MEASURE_EVERY == 0
            )
        except Exception as exc:  # the guard must outlive one bad pass
            log.warning("disk guard pass failed: %s", exc)
            measure_next = False


# ── The machine itself, on the host panel (2.6.6) ────────────────────
#
# What a check of the GPUs does not see but stops rentals all the same: the
# machine went to sleep, Docker stopped, Docker's disk is nearly full, the
# clock is wrong. Each condition is a ``machine.warning`` line naming its fix
# when it starts and again every few hours while it lasts, and a
# ``machine.ok`` line when it ends (hosts/host_health.machine_conditions reads
# them). A new run starts with none said, so it says again what still holds.

MACHINE_HEALTH_EVERY_SEC = 600
MACHINE_WARNING_AGAIN_SEC = 6 * 3600
#: Docker's disk is nearly full below this, twice the floor where the disk
#: guard starts stopping containers; it has room again 5 GB above it.
DISK_LOW_GB = 2 * HOST_DISK_FLOOR_GB
DISK_ROOM_AGAIN_GB = DISK_LOW_GB + 5
#: Secure connections and signed updates tolerate a clock off by less than this.
CLOCK_SKEW_SEC = 120
#: A suspend shorter than this is not worth a line.
SLEEP_NOTED_SEC = 120

_machine_warned: dict[str, float] = {}
_machine_checked_at = 0.0
_suspended_seen: float | None = None
#: Xcelsior's time minus this machine's, from the newest heartbeat's answer.
_clock_offset_sec: float | None = None


def _suspended_sec() -> float | None:
    """How long this machine has been suspended since it booted, or None off Linux.

    CLOCK_BOOTTIME counts time asleep and CLOCK_MONOTONIC does not, so their
    difference grows by exactly the time the machine slept.
    """
    try:
        return time.clock_gettime(time.CLOCK_BOOTTIME) - time.clock_gettime(time.CLOCK_MONOTONIC)
    except (AttributeError, OSError):
        return None


def note_clock(sent_at: float, answered_at: float, answer: object) -> None:
    """Measure this machine's clock against the Date of an API answer. Never raises."""
    global _clock_offset_sec
    try:
        from datetime import timezone
        from email.utils import parsedate_to_datetime

        date_header = getattr(answer, "headers", {}).get("Date")
        if not isinstance(date_header, str) or answered_at - sent_at > 5:
            return  # no Date, or an answer too slow to time anything by
        server = parsedate_to_datetime(date_header)
        if server.tzinfo is None:
            server = server.replace(tzinfo=timezone.utc)
        # The header is whole seconds: the middle of that second.
        _clock_offset_sec = server.timestamp() + 0.5 - (sent_at + answered_at) / 2
    except Exception as exc:  # a measurement must never fail the heartbeat
        log.debug("clock not measured: %s", exc)


def _clock_shift() -> float:
    """What to add to this machine's time to date a line by Xcelsior's clock."""
    offset = _clock_offset_sec
    return offset if offset is not None and abs(offset) > 5 else 0.0


def _docker_answer() -> str | None:
    """Why Docker does not answer, or None when it does."""
    try:
        out = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except subprocess.TimeoutExpired:
        return "docker info did not answer within 20 seconds"
    except (OSError, subprocess.SubprocessError) as exc:
        return str(exc)
    if out.returncode == 0 and out.stdout.strip():
        return None
    said = (out.stderr or out.stdout or "").strip().splitlines()
    return said[-1][:300] if said else f"docker info exited with status {out.returncode}"


_DRIVER_LIB_DIRS = (
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib64",
    "/usr/lib/aarch64-linux-gnu",
    "/usr/lib",
)


def driver_versions() -> tuple[str, str] | None:
    """The NVIDIA driver version the kernel has loaded, and the one programs load, or None.

    The kernel's is in /proc/driver/nvidia/version; a program's is the library
    libnvidia-ml.so.1 points to. They differ when the driver was updated and
    the machine not restarted: every program started since fails with "Driver/
    library version mismatch" (both of Xcelsior's own machines hit this on
    2026-12-04). Both are readable without root.
    """
    try:
        text = Path("/proc/driver/nvidia/version").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    found = re.search(r"Kernel Module(?: for \S+)?\s+(\d+(?:\.\d+)+)", text)
    if not found:
        return None
    for libdir in _DRIVER_LIB_DIRS:
        link = os.path.join(libdir, "libnvidia-ml.so.1")
        if not os.path.exists(link):
            continue
        name = os.path.basename(os.path.realpath(link))
        lib = re.fullmatch(r"libnvidia-ml\.so\.(\d+(?:\.\d+)+)", name)
        if lib:
            return found.group(1), lib.group(1)
    return None


def _boot_id() -> str:
    """This boot's id: a line written on another boot is from before a restart."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()[:64]
    except OSError:
        return ""


def machine_conditions_now() -> tuple[dict[str, tuple[str, dict]], dict[str, str]]:
    """What is wrong with the machine now: condition -> (line, data); and the
    words for each that has ended."""
    found: dict[str, tuple[str, dict]] = {}
    ended: dict[str, str] = {}
    error = _docker_answer()
    if error:
        found["docker_down"] = (f"Docker does not answer: {error}", {"error": error})
    else:
        ended["docker_down"] = "Docker answers again."
    # Docker that does not answer is not asked again for its data directory.
    storage = (_docker_storage or {}) if error else _docker_storage_info()
    root = str(storage.get("root") or "/var/lib/docker")
    disk = _disk_usage_gb(root) if os.path.isdir(root) else _disk_usage_gb("/")
    if disk is not None:
        limit = DISK_ROOM_AGAIN_GB if "disk_low" in _machine_warned else DISK_LOW_GB
        if disk["free_gb"] < limit:
            found["disk_low"] = (
                f"Docker's disk is nearly full: {disk['free_gb']} GB free of "
                f"{disk['total_gb']} GB at {disk['path']}.",
                {**disk, "floor_gb": DISK_LOW_GB},
            )
        else:
            ended["disk_low"] = f"Docker's disk has room again: {disk['free_gb']} GB free."
    versions = driver_versions()
    if versions is not None:
        loaded, installed = versions
        if loaded != installed:
            found["driver_mismatch"] = (
                f"The NVIDIA driver was updated to {installed} but {loaded} is still loaded: "
                "programs started since cannot use the GPU until the machine restarts.",
                {"loaded": loaded, "installed": installed},
            )
        else:
            ended["driver_mismatch"] = f"The NVIDIA driver {loaded} is loaded."
    offset = _clock_offset_sec
    if offset is not None:
        limit = CLOCK_SKEW_SEC / 2 if "clock_skew" in _machine_warned else CLOCK_SKEW_SEC
        if abs(offset) > limit:
            side = "behind" if offset > 0 else "ahead of"
            found["clock_skew"] = (
                f"This machine's clock is {abs(offset):.0f} seconds {side} Xcelsior's.",
                {"offset_sec": round(offset, 1), "limit_sec": CLOCK_SKEW_SEC},
            )
        else:
            ended["clock_skew"] = "This machine's clock agrees with Xcelsior's again."
    return found, ended


def check_machine_health(now: float | None = None) -> None:
    """Say on the panel what is wrong with the machine itself, when it starts and
    when it ends. Called on every pass of the main loop; never raises."""
    global _machine_checked_at, _suspended_seen
    try:
        current = time.time() if now is None else now
        suspended = _suspended_sec()
        if suspended is not None:
            slept = suspended - _suspended_seen if _suspended_seen is not None else 0.0
            _suspended_seen = suspended
            if slept >= SLEEP_NOTED_SEC:
                minutes = int(slept // 60)
                log.warning("This machine was asleep for %d minutes", minutes)
                host_event(
                    "machine.warning",
                    f"This machine was asleep for {minutes} minutes: it could not report in "
                    "or take rentals meanwhile.",
                    level="warn",
                    issue_code="host_sleeps",
                    data={"condition": "host_sleeps", "minutes": minutes},
                )
        if current - _machine_checked_at < MACHINE_HEALTH_EVERY_SEC:
            return
        _machine_checked_at = current
        found, ended = machine_conditions_now()
        for code, (message, data) in found.items():
            said = _machine_warned.get(code)
            if said is not None and current - said < MACHINE_WARNING_AGAIN_SEC:
                continue
            _machine_warned[code] = current
            log.warning("%s", message)
            host_event(
                "machine.warning",
                message,
                level="error" if code in ("docker_down", "driver_mismatch") else "warn",
                issue_code=code,
                data={"condition": code, **data},
            )
        for code in [c for c in _machine_warned if c not in found]:
            del _machine_warned[code]
            if code in ended:
                log.info("%s", ended[code])
                host_event("machine.ok", ended[code], data={"condition": code})
    except Exception as exc:  # the panel's lines must never stop the loop
        log.warning("machine health check failed: %s", exc)


#: NVIDIA's Xid catalog (docs.nvidia.com/deploy/xid-errors), grouped by what an
#: owner does about them: the catalog's words, and the panel issue. The Xids
#: it puts on the application (13, 31, 43, 45, 68, 69 and others) are a
#: renter's program, not the machine, and stay in the journal.
XID_ISSUES: dict[int, tuple[str, str]] = {
    79: ("gpu_fell_off_bus", "GPU has fallen off the bus"),
    48: ("gpu_memory_errors", "double bit ECC error"),
    64: ("gpu_memory_errors", "GPU memory remapping failure"),
    95: ("gpu_memory_errors", "uncontained memory error"),
    140: ("gpu_memory_errors", "ECC unrecovered error"),
    62: ("gpu_needs_reset", "internal micro-controller halt"),
    119: ("gpu_needs_reset", "GSP RPC timeout"),
    120: ("gpu_needs_reset", "GSP error"),
    143: ("gpu_needs_reset", "GPU initialization error"),
}
#: A card that repeats an Xid is said once per this long.
XID_SAY_EVERY_SEC = 3600


def note_xid(nvml, event, said: dict, boot: str, now: float | None = None) -> str | None:
    """Say one Xid event on the panel when the catalog puts it on the machine.

    Returns the issue it was said as, or None. Never raises.
    """
    try:
        xid = int(getattr(event, "eventData", 0) or 0)
        uuid = ""
        with suppress(Exception):
            raw = nvml.nvmlDeviceGetUUID(event.device)
            uuid = raw.decode() if isinstance(raw, bytes) else str(raw or "")
        known = XID_ISSUES.get(xid)
        log.warning("GPU %s reported Xid %d%s", uuid or "?", xid, f" ({known[1]})" if known else "")
        if known is None or (uuid and not gpu_is_offered(uuid)):
            return None
        code, words = known
        current = time.time() if now is None else now
        if current - said.get((code, uuid), float("-inf")) < XID_SAY_EVERY_SEC:
            return None
        said[(code, uuid)] = current
        host_event(
            "machine.warning",
            f"The NVIDIA driver reported Xid {xid} on {uuid or 'a GPU'}: {words}.",
            level="error",
            issue_code=code,
            data={"condition": code, "xid": xid, "words": words, "gpu_uuid": uuid, "boot_id": boot},
        )
        flush_host_events_soon()
        return code
    except Exception as exc:  # a GPU line must never stop the listener
        log.warning("Xid event not noted: %s", exc)
        return None


def xid_listener() -> None:
    """Background thread: the driver's Xid events as they happen, through NVML.

    NVML delivers them without root (the kernel log needs it on most hosts),
    on every GPU that supports them, GeForce included.
    """
    try:
        import pynvml
    except ImportError:
        log.info("Xid events: pynvml is not installed")
        return
    said: dict = {}
    boot = _boot_id()
    while not _shutdown.is_set():
        event_set = None
        try:
            event_set = pynvml.nvmlEventSetCreate()
            registered = 0
            for index in range(pynvml.nvmlDeviceGetCount()):
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                kinds = pynvml.nvmlDeviceGetSupportedEventTypes(handle)
                if kinds & pynvml.nvmlEventTypeXidCriticalError:
                    pynvml.nvmlDeviceRegisterEvents(
                        handle, pynvml.nvmlEventTypeXidCriticalError, event_set
                    )
                    registered += 1
            if not registered:
                log.info("Xid events: no GPU here reports them")
                return
            while not _shutdown.is_set():
                try:
                    event = pynvml.nvmlEventSetWait_v2(event_set, 5000)
                except pynvml.NVMLError as exc:
                    if getattr(exc, "value", None) == pynvml.NVML_ERROR_TIMEOUT:
                        continue
                    raise
                note_xid(pynvml, event, said, boot)
        except Exception as exc:
            log.warning("Xid events: %s; listening again in a minute", exc)
            if _shutdown.wait(60):
                return
        finally:
            if event_set is not None:
                with suppress(Exception):
                    pynvml.nvmlEventSetFree(event_set)


# ── Heartbeat Thread ─────────────────────────────────────────────────


def _maybe_rollback_after_upgrade(consecutive_failures: int) -> bool:
    """Undo an upgrade whose agent the API refuses (B12 local watchdog).

    Three heartbeats in a row that the API answered and refused (a 4xx), on the
    first boot after an upgrade, mean the new agent cannot speak to this
    control plane. Heartbeats that got no answer, or a 5xx, are an outage or a
    deploy: they say nothing about the agent, and rolling back on them would
    take a host off a release because the API blinked.
    """
    if consecutive_failures < 3 or _last_heartbeat_failure != "refused":
        return False
    self_path = Path(__file__).resolve()
    if not (self_path.parent / ".upgrade_boot").is_file():
        return False
    try:
        if not _restore_previous_release():
            return False
        log.error("The API refuses this agent since the upgrade — restored the previous release")
        host_event(
            "agent.rollback",
            f"Xcelsior refused worker {VERSION} three times in a row after the update, so the "
            "previous release was put back.",
            level="warn",
            issue_code="upgrade_failed",
            data={"reason": "refused", "undone": VERSION},
        )
        _send_host_events_before_exit()
        _stop_benchmarks_for_restart()
        logging.shutdown()
        os._exit(1)
    except OSError as e:
        log.error("Post-upgrade rollback failed: %s", e)
    return False


def heartbeat_loop(host_ip, compute_score=None):
    """Background thread: periodic heartbeat/registration updates."""
    consecutive_failures = 0
    self_path = Path(__file__).resolve()
    boot_marker = self_path.parent / ".upgrade_boot"

    while not _shutdown.is_set():
        try:
            gpu_info = get_gpu_info()
            score = compute_score if compute_score is not None else _latest_compute_score
            success = heartbeat(gpu_info, host_ip, score)

            if success:
                consecutive_failures = 0
                if boot_marker.is_file():
                    boot_marker.unlink(missing_ok=True)
                    _note_upgrade_applied(self_path.parent)
            else:
                consecutive_failures += 1
                if _maybe_rollback_after_upgrade(consecutive_failures):
                    return
                if consecutive_failures > MAX_CONSECUTIVE_FAILURES:
                    log.error(
                        "Too many heartbeat failures (%d) — shutting down", consecutive_failures
                    )
                    _shutdown.set()
                    return
        except RuntimeError as e:
            log.error("Heartbeat GPU query failed: %s", e)
            consecutive_failures += 1

        # Interruptible sleep
        for _ in range(HEARTBEAT_INTERVAL):
            if _shutdown.is_set():
                return
            time.sleep(1)


# ── Graceful Shutdown ────────────────────────────────────────────────


def graceful_shutdown():
    """Checkpoint fenced workloads for restart without stopping their containers.

    The one exception is Automatic Resume: when the host itself is going down,
    a protected job is saved to disk and its container stopped, to continue
    when this agent starts again.
    """
    _shutdown.set()
    try:
        stop_own_benchmarks()
    except Exception:
        log.exception("Stopping this run's benchmarks failed")
    try:
        _resume_pause_on_shutdown()
    except Exception:
        log.exception("automatic resume: shutdown pause failed")
    with _v2_attempts_lock:
        # Saving first installs a journal this process has not read yet, so
        # the count below includes work it would otherwise not know about.
        if not _v2_journal_save():
            log.error("Shutdown journal checkpoint failed; retaining existing recovery evidence")
        # An unreadable journal may still describe surviving work.
        pending_attempts = len(_v2_attempts) + (0 if _v2_journal_loaded else 1)
    with _active_lock:
        active = dict(_active_containers)
    log.info(
        "Graceful shutdown — preserving %d native attempts and %d tracked containers",
        pending_attempts,
        len(active),
    )
    # Cleanup must not detach mounts or destroy workspaces of surviving work.
    if not pending_attempts and not active:
        try:
            cleanup_orphaned_volume_mounts()
        except Exception as e:
            log.warning("Volume cleanup during shutdown failed: %s", e)

    # Deregister from the scheduler — only when this host is genuinely being
    # decommissioned, never on an ordinary restart.
    #
    # This used to run on every graceful shutdown, and it destroyed the host's
    # admission. `DELETE /host/{id}` removes the `hosts` row, and both
    # `host_admission_decisions` and `host_admission_evidence` are ON DELETE
    # CASCADE, so a `systemctl restart` deleted the operator-signed decision and
    # every evidence record with it, then re-registered as a fresh `pending`
    # host. Measured on production 2026-08-29: work polls returned 204 up to
    # 09:53:21 and 403 from 09:53:27, the moment of a restart, with
    # `admission_version` back to 0 and zero decision rows.
    #
    # That is a privilege inversion — the host revoking an operator's trust
    # decision about itself, by restarting. Admission is deliberately versioned
    # with `expected_version` and idempotency keys precisely because it is meant
    # to be durable and auditable.
    #
    # Absence needs no announcement: `check_hosts()` marks a host dead after a
    # grace period, which is how the four existing dead hosts got there. So the
    # default is now to say nothing and let staleness speak.
    if _DEREGISTER_ON_EXIT and not pending_attempts and not active:
        try:
            _api_request(
                "delete",
                _api_url(f"/host/{HOST_ID}"),
                headers=_api_headers(),
                timeout=10,
            )
            log.info("Deregistered from scheduler (decommission requested)")
        except requests.RequestException:
            log.warning("Failed to deregister from scheduler")
    else:
        log.info("Shutdown without deregistering — drain work before decommissioning")


# ── Main Loop ─────────────────────────────────────────────────────────


def validate_config():
    """Validate required configuration."""
    errors = []
    if not HOST_ID:
        errors.append("XCELSIOR_HOST_ID is not set")
    if not SCHEDULER_URL:
        errors.append("XCELSIOR_SCHEDULER_URL is not set")
    if errors:
        log.error("Configuration errors:")
        for e in errors:
            log.error("  - %s", e)
        sys.exit(1)


def print_startup_banner(gpu_info, host_ip, admitted, runtime):
    """Print startup banner with configuration info."""
    auth_mode = "none"
    if _oauth_client_credentials_enabled():
        auth_mode = f"oauth-client ({OAUTH_CLIENT_ID})"
    elif API_TOKEN:
        auth_mode = "api-token"
    log.info("=" * 64)
    log.info("  Xcelsior Worker Agent v%s (pull-based)", VERSION)
    log.info("=" * 64)
    log.info("  Host ID:        %s", HOST_ID)
    log.info("  Scheduler URL:  %s", SCHEDULER_URL)
    log.info("  Host IP:        %s", host_ip)
    log.info(
        "  GPU:            %s (%.1f GB VRAM)", gpu_info["gpu_model"], gpu_info["total_vram_gb"]
    )
    if HOST_REGION or HOST_COUNTRY:
        log.info(
            "  Region:         %s%s",
            HOST_REGION or "-",
            f" / {HOST_COUNTRY}" if HOST_COUNTRY else "",
        )
    log.info("  Poll interval:  %ds", POLL_INTERVAL)
    log.info("  Heartbeat:      %ds", HEARTBEAT_INTERVAL)
    log.info("  Runtime:        %s", runtime)
    log.info("  Auth:           %s", auth_mode)
    log.info("  Admitted:       %s", "YES" if admitted else "NO (limited to heartbeats)")
    log.info("  Headscale:      %s", "enabled" if TAILSCALE_ENABLED else "disabled")
    log.info("=" * 64)


def reinject_shells_for_running():
    """Re-run `_inject_ssh_keys` for every running container on this host.

    Rationale: MOTD / PS1 / sshd-config logic in `_inject_ssh_keys` evolves
    over time. Existing containers started with an older version don't get
    the new shell setup, so SSH sessions land in a bare prompt. On every
    worker_agent boot, re-apply the injection (idempotent) to all containers
    currently in state=running. Each call exec's into the container to write
    files; safe to run repeatedly.

    Guardrails:
      - Gated by env `WORKER_AGENT_AUTO_REINJECT` (default "true"); set to
        anything else to disable (e.g. during debugging).
      - Rate-limited to 1 container per 2s so a host with many containers
        coming back online doesn't saturate the docker daemon.
      - Skips containers whose actual docker state is not `running` (caller
        list might include briefly stopped/exiting containers).
      - Each attempt is logged with container name, outcome, and duration.
    """
    if os.environ.get("WORKER_AGENT_AUTO_REINJECT", "true").strip().lower() not in (
        "1",
        "true",
        "yes",
        "on",
    ):
        log.info("Shell re-injection disabled via WORKER_AGENT_AUTO_REINJECT")
        return

    try:
        with _active_lock:
            candidates = list(_active_containers.items())  # [(job_id, container_name), ...]
    except Exception:
        candidates = []

    if not candidates:
        return

    log.info("Re-injecting shell setup for %d adopted container(s)", len(candidates))
    stats = {"success": 0, "failure": 0, "skipped": 0}

    for idx, (job_id, container_name) in enumerate(candidates):
        if _shutdown.is_set():
            break

        # Rate-limit between containers (but not before the first)
        if idx > 0:
            time.sleep(2.0)

        t0 = time.monotonic()
        try:
            # Verify container is actually running in docker's view
            inspect = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Running}}", container_name],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if inspect.returncode != 0 or inspect.stdout.strip() != "true":
                stats["skipped"] += 1
                log.debug("Skipping %s — not in running state", container_name)
                _motd_reinjection_total.labels(result="skipped").inc()
                continue

            _inject_ssh_keys(job_id, container_name)
            dur = time.monotonic() - t0
            stats["success"] += 1
            _motd_reinjection_total.labels(result="success").inc()
            log.info(
                "Re-injected shell for container=%s job=%s duration=%.2fs",
                container_name,
                job_id[:8],
                dur,
            )
        except Exception as e:
            dur = time.monotonic() - t0
            stats["failure"] += 1
            _motd_reinjection_total.labels(result="failure").inc()
            log.warning(
                "Re-inject failed container=%s job=%s duration=%.2fs err=%s",
                container_name,
                job_id[:8],
                dur,
                e,
            )

    log.info(
        "Shell re-injection complete: %d success, %d failure, %d skipped",
        stats["success"],
        stats["failure"],
        stats["skipped"],
    )


def cleanup_orphaned_volume_mounts():
    """Clean up NFS mounts for managed volumes that nothing owns any more.

    On agent restart (or periodically), there may be stale mounts under
    /mnt/xcelsior-volumes/ whose containers have exited. A mount is kept when
    a running container bind-mounts it, or when a live or cleanup-pending
    attempt journals it as its own: an attempt mounts its volumes before a
    long image pull, so no container can show the mount yet, and unmounting
    it there would start the job on an empty local directory.
    """
    vol_mount_base = "/mnt/xcelsior-volumes"
    if not os.path.isdir(vol_mount_base):
        return

    # Setup journals a mount's ownership under _v2_resources_lock before it
    # mounts, so holding the lock for the whole sweep means every mount is
    # either visible below as owned or created after this sweep finished.
    with _v2_resources_lock:
        with _v2_attempts_lock:
            owned = {
                os.path.normpath(str(mount))
                for auth in [*_v2_attempts.values(), *_v2_cleanup_pending.values()]
                for mount in ((auth.get("resources") or {}).get("nfs_mounts") or [])
            }
        # Mount paths used by running containers, plus journaled ownership
        active_mounts: set[str] = set(owned)
        try:
            result = subprocess.run(
                ["docker", "ps", "--filter", "name=xcl-", "--format", "{{.ID}}"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                for cid in result.stdout.strip().split("\n"):
                    cid = cid.strip()
                    if not cid:
                        continue
                    # Inspect container to get bind mount sources
                    insp = subprocess.run(
                        [
                            "docker",
                            "inspect",
                            "--format",
                            '{{range .Mounts}}{{if eq .Type "bind"}}{{.Source}}{{" "}}{{end}}{{end}}',
                            cid,
                        ],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    if insp.returncode == 0:
                        for src in insp.stdout.strip().split():
                            src = src.strip()
                            if src.startswith(vol_mount_base):
                                active_mounts.add(os.path.normpath(src))
        except Exception:
            return  # Can't determine running containers — don't clean up blindly

        # Get mounted volume dirs
        try:
            mounted_vols = os.listdir(vol_mount_base)
        except OSError:
            return

        cleaned = 0
        for vol_dir in mounted_vols:
            mount_path = os.path.join(vol_mount_base, vol_dir)
            if os.path.normpath(mount_path) in active_mounts:
                continue  # Volume is in use by a running container or an attempt

            # Check if it's actually a mountpoint
            try:
                check = subprocess.run(
                    ["mountpoint", "-q", mount_path],
                    capture_output=True,
                    timeout=5,
                )
            except subprocess.TimeoutExpired:
                log.warning(
                    "mountpoint check timed out for %s — skipping (possible stale NFS)",
                    mount_path,
                )
                continue
            if check.returncode != 0:
                continue  # Not mounted, skip

            _unmount_nfs(mount_path)
            cleaned += 1
            log.info("Cleaned up orphaned volume mount: %s", mount_path)

    if cleaned:
        log.info("Cleaned up %d orphaned volume mount(s)", cleaned)


def main():
    """Main entry point — pull-based worker agent."""
    _install_signal_handlers()
    validate_config()
    _use_worker_docker_config()
    # Before the first heartbeat reports this host's GPUs: an orphan's load
    # would read as outside use and take its card out of placement.
    remove_orphaned_benchmarks()
    _restore_reverify_pending()
    # Read the attempt journal first, whether or not the API is reachable:
    # surviving containers get a local lease deadline even before protocol
    # negotiation, and no later save can overwrite records not yet read.
    _v2_start_local_recovery()

    # ── Step 0: Initialize NVML (REPORT_FEATURE_1.md §Lightweight Monitoring) ──
    nvml_ok = nvml_init()
    if nvml_ok:
        log.info("NVML telemetry active — using pynvml bindings (no nvidia-smi overhead)")
    else:
        log.info("NVML not available — falling back to nvidia-smi subprocess")

    # ── Step 1: Tailscale / Headscale setup ──
    if TAILSCALE_ENABLED:
        setup_tailscale()

    # ── Step 2: Detect GPU ──
    try:
        gpu_info = get_gpu_info()
    except RuntimeError as e:
        log.error("GPU detection failed: %s", e)
        log.error("Make sure nvidia-smi is installed and NVIDIA drivers are loaded.")
        _say_gpu_lost(str(e))
        nvml_shutdown()
        sys.exit(1)

    host_ip = get_host_ip()
    _start_gpu_broker()

    # ── Step 2b: gVisor auto-install ──
    if PREFER_GVISOR:
        from security import is_gvisor_available

        if not is_gvisor_available():
            log.info("gVisor preferred but not installed — attempting auto-install...")
            success, msg = install_gvisor(enable_nvproxy=True)
            if success:
                log.info("gVisor auto-install: %s", msg)
            else:
                log.warning("gVisor auto-install failed: %s — falling back to runc", msg)
        else:
            log.info("gVisor (runsc) already available")

    # ── Step 3: Node admission control ──
    versions = get_local_versions()
    admitted, admission_details = admit_node(HOST_ID, versions, gpu_info["gpu_model"])
    runtime_name = admission_details.get("recommended_runtime", "runc")

    # Report versions to scheduler (best-effort)
    report_versions(versions)

    if not admitted:
        log.warning(
            "Node NOT ADMITTED — reasons: %s",
            "; ".join(admission_details.get("rejection_reasons", ["unknown"])),
        )
        log.warning("Agent will continue heartbeats but will NOT accept work.")
        log.warning("Upgrade vulnerable components to become eligible.")

    # ── Step 4: Initial heartbeat ──
    # Before the benchmark: it takes a minute or more (longer when the benchmark
    # image must be pulled), and install.sh and the wizard wait ~60 s for this
    # heartbeat. The benchmark runs in the background below (Step 7c).
    compute_score = None
    heartbeat(gpu_info, host_ip, compute_score)

    # ── Banner ──
    print_startup_banner(gpu_info, host_ip, admitted, runtime_name)
    # The host panel: what an earlier run had not sent before it restarted
    # (an upgrade, a rollback), then this run's own first line.
    restored_lines = _load_host_events()
    if restored_lines:
        log.info("host panel: %d line(s) from the previous run will be sent", restored_lines)
    host_event(
        "agent.started",
        f"Worker {VERSION} started ({gpu_info.get('gpu_model') or 'GPU model unknown'}).",
        data={"version": VERSION, "boot_id": _boot_id()},
    )

    # ── Protocol negotiation (Phase 5): v2 claim/ACK + fenced leases ──
    try:
        _ensure_work_protocol()
    except Exception as e:
        log.error("Worker protocol/adoption startup failed: %s", e)
    resumed = resume_disk_stores()
    if resumed:
        log.info("Carrying on with %d stopped disk(s) being stored", resumed)

    # ── Step 6: Initialize image cache ──
    cache_init()
    log.info(
        "Image cache initialized (%d images, %.0f MB)",
        len(_image_cache_index),
        _total_cache_size_mb(),
    )

    # ── Step 6b: Startup image warmer ──
    # Like RunPod/Lambda — pre-pull ALL catalog images on boot so instances
    # start in seconds, not minutes. Runs on a background thread so it doesn't
    # block the main loop.
    def _startup_image_warmer():
        """Pre-pull entire IMAGE_TEMPLATES catalog on startup."""
        try:
            # Wait for any adopted/running containers before warming — job pulls win.
            for _ in range(120):
                if _shutdown.is_set():
                    return
                if not _active_containers:
                    break
                time.sleep(5)
            if _active_containers:
                log.info(
                    "Image warmer: deferred — %d active container(s)",
                    len(_active_containers),
                )
                return

            from security import IMAGE_TEMPLATES

            catalog_images = [t["image"] for t in IMAGE_TEMPLATES]
            # Also fetch popular images from API (covers user-custom images)
            api_popular = fetch_popular_images()
            # Merge: catalog first (guaranteed), then API popular (de-duped)
            seen = set(catalog_images)
            for img in api_popular:
                if img not in seen:
                    catalog_images.append(img)
                    seen.add(img)
            # Filter to only those not already cached locally
            to_pull = []
            for img in catalog_images:
                with _image_cache_lock:
                    if img in _image_cache_index:
                        continue
                to_pull.append(img)
            if not to_pull:
                log.info("Image warmer: all %d catalog images already cached", len(catalog_images))
                return
            log.info(
                "Image warmer: pre-pulling %d/%d images in background...",
                len(to_pull),
                len(catalog_images),
            )
            cache_prepull_popular(to_pull, max_concurrent=1)
            log.info(_image_warmer_report(to_pull, len(catalog_images)))
        except Exception as e:
            log.warning("Image warmer error: %s", e)

    if IMAGE_WARMER_ENABLED:
        warmer_thread = threading.Thread(
            target=_startup_image_warmer,
            name="image-warmer",
            daemon=True,
        )
        warmer_thread.start()
    else:
        log.info("Image warmer disabled by XCELSIOR_IMAGE_WARMER_ENABLED")

    # ── Step 7a: Re-apply shell setup (MOTD/PS1/sshd keepalive) to adopted containers ──
    # The injection logic evolves; existing containers started under older agent
    # versions otherwise stay on a bare `#` prompt indefinitely. Idempotent, gated
    # by WORKER_AGENT_AUTO_REINJECT, rate-limited to 1 container per 2s.
    try:
        reinject_shells_for_running()
    except Exception as e:
        log.warning("reinject_shells_for_running failed: %s", e)

    # ── Step 7b: Clean up orphaned volume mounts ──
    cleanup_orphaned_volume_mounts()

    # ── Step 7c: Benchmark + verification report, in the background ──
    # After adoption, so a job that survived the restart is known: the benchmark
    # saturates the GPU and is deferred while one runs (see _start_reverification).
    if os.environ.get("XCELSIOR_WORKER_VERIFY_ON_STARTUP", "true").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        _start_reverification()
    else:
        log.info("Startup verification deferred by operator; serving workloads retain the GPU")

    # ── Step 8: Start background threads ──
    threads = []

    # Heartbeat thread
    hb_thread = threading.Thread(
        target=heartbeat_loop,
        args=(host_ip, compute_score),
        name="heartbeat",
        daemon=True,
    )
    hb_thread.start()
    threads.append(hb_thread)

    # Telemetry push thread (GPU metrics every 5s)
    telem_thread = threading.Thread(
        target=telemetry_loop,
        name="telemetry",
        daemon=True,
    )
    telem_thread.start()
    threads.append(telem_thread)
    log.info("Telemetry push started (every %ds)", TELEMETRY_INTERVAL)

    # Mining detection thread
    mining_thread = threading.Thread(
        target=mining_detection_loop,
        name="mining-detection",
        daemon=True,
    )
    mining_thread.start()
    threads.append(mining_thread)

    # Disk guard thread: bounds a tenant's writable layer (CVP-01 T-17)
    disk_thread = threading.Thread(target=disk_guard_loop, name="disk-guard", daemon=True)
    disk_thread.start()
    threads.append(disk_thread)

    # The driver's Xid events, for the host panel (2.6.6)
    if nvml_ok:
        xid_thread = threading.Thread(target=xid_listener, name="xid-events", daemon=True)
        xid_thread.start()
        threads.append(xid_thread)

    # Periodic volume orphan cleanup thread (every 30 min)
    def _volume_orphan_cleanup_loop():
        """Periodically clean up NFS mounts for containers that have exited."""
        while not _shutdown.is_set():
            for _ in range(1800):  # 30 minutes, interruptible
                if _shutdown.is_set():
                    return
                time.sleep(1)
            try:
                cleanup_orphaned_volume_mounts()
            except Exception as e:
                log.debug("Periodic volume cleanup error: %s", e)

    vol_cleanup_thread = threading.Thread(
        target=_volume_orphan_cleanup_loop,
        name="volume-orphan-cleanup",
        daemon=True,
    )
    vol_cleanup_thread.start()
    threads.append(vol_cleanup_thread)

    # Automatic Resume leftovers: saved images, holders and snapshots of
    # attempts that ended. Idle (one docker ps) on a host that never used it.
    resume_sweep_thread = threading.Thread(
        target=_resume_sweep_loop, name="resume-sweep", daemon=True
    )
    resume_sweep_thread.start()
    threads.append(resume_sweep_thread)

    # ── Step 8: Main polling loop ──
    log.info("Entering main polling loop...")
    consecutive_poll_failures = 0
    _last_prepull_time = 0
    PREPULL_INTERVAL = IMAGE_PREPULL_INTERVAL
    if not IMAGE_PREPULL_ENABLED:
        log.info("Idle image pre-pull disabled by XCELSIOR_IMAGE_PREPULL_ENABLED")

    while not _shutdown.is_set():
        try:
            _ensure_work_protocol()
            # Renew this host's own credential well before it expires
            # (§19.2). No-op unless a per-host token has been issued.
            try:
                maybe_rotate_host_token()
            except Exception as e:
                log.warning("agent token rotation check failed: %s", e)

            # Phase 5: claim + dispatch fenced attempt commands (v2 hosts)
            if _v2_enabled:
                drain_v2_commands()
                # Phase 6: periodic full-state observation (§12.2)
                try:
                    report_observations_v2()
                except Exception as e:
                    log.warning("observation report failed: %s", e)

            # A reverification declined while jobs ran starts once idle.
            try:
                if _run_pending_reverification():
                    log.info("reverify: host idle, running the deferred verification")
            except Exception as e:
                log.warning("deferred reverification failed to start: %s", e)

            # What is wrong with the machine itself (asleep, Docker, disk, clock),
            # then the host panel's lines, sent off this loop (a no-op when none wait).
            check_machine_health()
            flush_host_events_soon()

            # Native command delivery is the sole execution transport.
            if admitted and _protocol_negotiated:
                # Idle-time pre-pulling: if no active containers and enough
                # time has passed, pre-pull popular images for faster cold starts
                if IMAGE_PREPULL_ENABLED and len(_active_containers) == 0:
                    now = time.time()
                    if now - _last_prepull_time >= PREPULL_INTERVAL:
                        _last_prepull_time = now
                        popular = fetch_popular_images()
                        if popular:
                            log.info("Idle — pre-pulling %d popular images", len(popular))

                            def _idle_prepull(images):
                                try:
                                    cache_prepull_popular(images)
                                except Exception as exc:
                                    log.debug("Idle pre-pull error: %s", exc)

                            threading.Thread(
                                target=_idle_prepull,
                                args=(popular,),
                                name="idle-prepull",
                                daemon=True,
                            ).start()

            consecutive_poll_failures = 0

        except Exception as e:
            consecutive_poll_failures += 1
            log.error("Poll loop error: %s", e, exc_info=True)

            if consecutive_poll_failures > MAX_CONSECUTIVE_FAILURES:
                log.error("Too many poll failures — shutting down")
                _shutdown.set()
                break

            # Exponential backoff on repeated failures
            backoff = min(2**consecutive_poll_failures, 300)
            log.warning("Backing off %ds before next poll", backoff)
            for _ in range(backoff):
                if _shutdown.is_set():
                    break
                time.sleep(1)
            continue

        # Normal poll interval (interruptible)
        for _ in range(POLL_INTERVAL):
            if _shutdown.is_set():
                break
            time.sleep(1)

    # ── Shutdown ──
    graceful_shutdown()
    nvml_shutdown()
    log.info("Worker agent stopped.")


# ── P3 A1: artifact → volume promotion ───────────────────────────────
# One host, an already-attached volume, no resume. The narrowest end-to-end
# path, built before holds and idempotency because if a host cannot stream from
# object storage to a mount at a usable rate, everything after it is rework.


def _report_environment_fingerprint(
    sweep_id: str, member_index: int, container_name: str, image_digest: str
) -> bool:
    """Run the collector **inside** the container and post what it says.

    Gate P7's fingerprint has to come from the running environment. The control
    plane knows the digest it sent to all N members; comparing that to itself
    establishes the request was consistent, not the containers. So the
    collector is copied in and executed there, and this function only carries
    the answer back.

    Returns True when a fingerprint was reported. **A failure here is reported
    as a failure, never as an empty fingerprint** — a member that silently
    reported nothing would be counted as agreeing with every other member by a
    comparison written the obvious way, and the sweep would show a perfect pass
    on an environment nobody measured.
    """
    collector = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "environment_fingerprint.py"
    )
    if not os.path.exists(collector):
        log.warning("fingerprint: collector missing at %s", collector)
        return False
    try:
        subprocess.run(
            ["docker", "cp", collector, f"{container_name}:/tmp/_xcl_fingerprint.py"],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        result = subprocess.run(
            [
                "docker",
                "exec",
                "-e",
                f"XCELSIOR_IMAGE_DIGEST={image_digest}",
                container_name,
                "python3",
                "/tmp/_xcl_fingerprint.py",
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
    except Exception as exc:
        log.warning("fingerprint: could not run the collector in %s: %s", container_name, exc)
        return False
    if result.returncode != 0:
        log.warning(
            "fingerprint: collector failed in %s: %s",
            container_name,
            (result.stderr or "").strip()[:300],
        )
        return False
    try:
        payload = json.loads(result.stdout or "{}")
        digest, manifest = payload["hash"], payload["manifest"]
    except Exception as exc:
        log.warning("fingerprint: unreadable collector output from %s: %s", container_name, exc)
        return False
    if not digest or not isinstance(manifest, dict) or not manifest:
        # Half a fingerprint is refused server-side too; refusing here as well
        # keeps a partial read from ever reaching the comparison.
        log.warning("fingerprint: incomplete reading from %s", container_name)
        return False

    try:
        response = _api_request(
            "post",
            _api_url(f"/api/v1/image-sweeps/{sweep_id}/members/{member_index}/fingerprint"),
            headers=_api_headers(),
            json={"hash": digest, "manifest": manifest},
            timeout=60,
        )
        if response.status_code >= 400:
            log.warning(
                "fingerprint: report rejected (%s): %s",
                response.status_code,
                response.text[:200],
            )
            return False
    except Exception as exc:
        log.warning("fingerprint: could not report for sweep %s: %s", sweep_id, exc)
        return False
    log.info("fingerprint reported sweep=%s member=%s", sweep_id, member_index)
    return True


def _read_repo_digest(image_ref: str) -> str:
    """The manifest digest docker recorded for `image_ref`, or "" if unknown.

    Read with `docker inspect` immediately after a successful push, because
    that is the only moment anything knows this digest belongs to the bytes
    just pushed. Resolving the tag from the registry later answers a different
    question — "what does this tag point at now" — and a tag is mutable, which
    is the whole reason Gate P7 cannot be proven from one.

    Never raises: a snapshot that pushed successfully must not be reported as
    failed because an inspect did. The digest is evidence, not the artifact.
    """
    try:
        result = subprocess.run(
            ["docker", "inspect", "--format", "{{index .RepoDigests 0}}", image_ref],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception as exc:  # pragma: no cover - defensive
        log.warning("could not read repo digest for %s: %s", image_ref, exc)
        return ""
    if result.returncode != 0:
        log.warning(
            "could not read repo digest for %s: %s",
            image_ref,
            (result.stderr or "").strip()[:200],
        )
        return ""
    digest = (result.stdout or "").strip()
    # `repo@sha256:…` is the shape; anything else is not a digest and saying
    # nothing beats recording a value that will not match a later comparison.
    return digest if "@sha256:" in digest else ""


def _promotion_dest_dir(volume_id: str) -> str:
    """Where a promoted artifact lands on this host."""
    return os.path.join(MANAGED_VOLUME_HOST_DIR, str(volume_id), "promoted")


class _PromotionCopyError(ValueError):
    """A stable failure code; never includes a signed download URL."""


def _copy_promoted_artifact(volume_id: str, name: str, item: dict) -> tuple[bool, int]:
    """Copy through pinned directory descriptors and an exclusive private staging file.

    The configured mount root is operator-owned. Every tenant-controlled path
    component is opened without following symlinks. A tenant can change its
    published data afterward; a previous successful copy is never proof that
    the current bytes are still intact.
    """
    import stat

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", volume_id):
        raise _PromotionCopyError("bad_volume_id")
    if not name or name in (".", "..") or "/" in name or "\x00" in name:
        raise _PromotionCopyError("bad_logical_name")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    with ExitStack() as stack:
        root = os.open(MANAGED_VOLUME_HOST_DIR, flags)
        stack.callback(os.close, root)
        parent = root
        for component in (volume_id, "promoted"):
            with suppress(FileExistsError):
                os.mkdir(component, 0o755, dir_fd=parent)
            parent = os.open(component, flags, dir_fd=parent)
            stack.callback(os.close, parent)
        dest = parent
        expected = str(item.get("sha256") or "")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
            raise _PromotionCopyError("unverifiable_artifact")
        expected = expected.lower()
        limit = item.get("size_bytes")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise _PromotionCopyError("invalid_artifact_size")

        if item.get("already_done"):
            try:
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dest)
                with os.fdopen(fd, "rb") as existing:
                    before = os.fstat(existing.fileno())
                    if stat.S_ISREG(before.st_mode) and before.st_size == limit:
                        digest, count = hashlib.sha256(), 0
                        while chunk := existing.read(min(1024 * 1024, limit - count + 1)):
                            count += len(chunk)
                            if count > limit:
                                break
                            digest.update(chunk)
                        after = os.fstat(existing.fileno())
                        if (
                            count == limit
                            and digest.hexdigest() == expected
                            and before.st_mtime_ns == after.st_mtime_ns
                            and before.st_ctime_ns == after.st_ctime_ns
                        ):
                            return False, 0
            except OSError:
                pass  # missing, symlink, or changed data must be copied again

        stage_name = ".xcelsior-promotion-" + secrets.token_hex(16)
        os.mkdir(stage_name, 0o700, dir_fd=dest)

        def remove_stage():
            with suppress(OSError):
                os.rmdir(stage_name, dir_fd=dest)

        stack.callback(remove_stage)
        stage = os.open(stage_name, flags, dir_fd=dest)
        stack.callback(os.close, stage)

        def remove_part():
            with suppress(OSError):
                os.unlink("data.part", dir_fd=stage)

        stack.callback(remove_part)
        fd = os.open(
            "data.part", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=stage
        )
        digest, size = hashlib.sha256(), 0
        with os.fdopen(fd, "wb") as out:
            # Presigned object-store destinations can deliberately be private.
            # Their origin comes from the authenticated manifest; redirects
            # must not change that origin. Public callback policy is separate.
            with requests.get(
                str(item.get("url") or ""), stream=True, timeout=(15, 30), allow_redirects=False
            ) as src:
                if src.status_code != 200:
                    raise _PromotionCopyError(f"fetch_{src.status_code}")
                for chunk in src.iter_content(chunk_size=64 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise _PromotionCopyError("size_mismatch")
                    out.write(chunk)
                    digest.update(chunk)
            if size != limit:
                raise _PromotionCopyError("size_mismatch")
            if digest.hexdigest() != expected:
                raise _PromotionCopyError("digest_mismatch")
            out.flush()
            os.fsync(out.fileno())
            os.fchmod(out.fileno(), 0o644)
        os.replace("data.part", name, src_dir_fd=stage, dst_dir_fd=dest)
        os.fsync(dest)
        return True, size


def _promote_artifacts(args: dict) -> bool:
    """Copy one promotion's files onto its volume, verifying each digest.

    The command carries only `{promotion_id}`; the manifest — including the
    presigned read grants — is fetched over the agent's own authenticated
    channel, so no credential is ever written to a queued command row.

    **Every file is verified before it is visible.** Each object streams to a
    exclusive staging file, its size and sha256 are checked against the manifest, and only then is
    it renamed into place. A rename within one filesystem is atomic, so a
    process killed mid-copy leaves a `.part` and never a truncated file that
    looks like a complete checkpoint — which is the failure this whole design
    is arranged around, because a partially written volume the user believes is
    complete is worse than no volume at all.

    Returns True when every file landed and the result was reported.
    """
    promotion_id = str(args.get("promotion_id") or "").strip()
    if not promotion_id:
        log.warning("promote_artifacts: no promotion_id in args")
        return False

    def _report(state: str, failure_code: str = "", written: int = 0) -> None:
        try:
            _api_request(
                "post",
                _api_url(f"/api/v1/promotions/{promotion_id}/result"),
                json={"state": state, "failure_code": failure_code, "bytes_written": written},
                headers=_api_headers(),
                timeout=30,
            )
        except requests.RequestException as exc:
            # The copy either happened or did not; failing to *say so* leaves a
            # promotion stuck in `running` for the sweep to expire. Logged loudly
            # because the bytes on disk and the row now disagree.
            log.error("promote_artifacts: could not report %s for %s: %s", state, promotion_id, exc)

    try:
        resp = _api_request(
            "get",
            _api_url(f"/api/v1/promotions/{promotion_id}/manifest"),
            headers=_api_headers(),
            timeout=60,
        )
    except requests.RequestException as exc:
        log.warning("promote_artifacts: manifest fetch failed for %s: %s", promotion_id, exc)
        return False
    if resp.status_code != 200:
        log.warning(
            "promote_artifacts: manifest %s for %s: %s",
            resp.status_code,
            promotion_id,
            (resp.text or "")[:200],
        )
        _report("failed", f"manifest_{resp.status_code}")
        return False

    manifest = resp.json()
    volume_id = str(manifest.get("volume_id") or "")
    files = manifest.get("files") or []
    if not volume_id or not files:
        _report("failed", "empty_manifest")
        return False

    def _report_file(artifact_id, name, size, verified, state, failure_code=""):
        """Record one file's outcome so a retry can skip it (§3.5)."""
        try:
            _api_request(
                "post",
                _api_url(f"/api/v1/promotions/{promotion_id}/files"),
                json={
                    "artifact_id": str(artifact_id),
                    "logical_name": name,
                    "size_bytes": int(size),
                    "sha256_verified": bool(verified),
                    "state": state,
                    "failure_code": failure_code,
                },
                headers=_api_headers(),
                timeout=30,
            )
        except requests.RequestException as exc:
            # Losing this costs a re-copy of one file on the next attempt, not
            # correctness — so it is logged and the copy continues rather than
            # failing a promotion that is otherwise succeeding.
            log.warning("promote_artifacts: could not record %s: %s", name, exc)

    written_total = 0
    skipped = 0
    for f in files:
        name = os.path.basename(str(f.get("logical_name") or f.get("artifact_id")))
        if not name or name in (".", ".."):
            _report("failed", "bad_logical_name")
            return False
        try:
            copied, size = _copy_promoted_artifact(volume_id, name, f)
        except (_PromotionCopyError, requests.RequestException, OSError, ValueError) as exc:
            code = str(exc) if isinstance(exc, _PromotionCopyError) else "copy_error"
            log.warning("promote_artifacts: copy refused (%s)", code)
            _report_file(f.get("artifact_id"), name, 0, False, "failed", code)
            _report("failed", code)
            return False
        if not copied:
            skipped += 1
            continue

        written_total += size
        _report_file(f.get("artifact_id"), name, size, True, "done")
        log.info("promote_artifacts: %s verified and placed (%d bytes)", name, size)

    _report("succeeded", "", written_total)
    log.info(
        "promote_artifacts: promotion %s complete — %d copied, %d skipped, %d bytes",
        promotion_id,
        len(files) - skipped,
        skipped,
        written_total,
    )
    return True


def _cleanup_part(path: str) -> None:
    """Remove a partial file. Never raises — the caller is already failing."""
    try:
        os.unlink(path)
    except OSError:
        pass


if __name__ == "__main__":
    main()
