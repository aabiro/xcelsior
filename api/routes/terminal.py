"""Routes: Interactive web terminal.

Architecture
------------
Browser (xterm.js) <- binary WebSocket -> FastAPI (/ws/terminal/{instance_id})
    -> Docker SDK (docker-py) -> container exec attach -> tmux / bare shell

For remote hosts, the Docker SDK connects via ``ssh://user@host`` transport
(paramiko). For local containers, it uses the default Docker socket.

Protocol
--------
Client -> server (text JSON):
    {"type": "input",  "data": "<chars>"}
    {"type": "resize", "cols": N, "rows": N}
    {"type": "ping"}

Server -> client (binary): raw PTY bytes (xterm.js writes directly; no JSON wrap)

Server -> client (text JSON, control only):
    {"type": "status", "message": "...", "retry": true|false}
    {"type": "error",  "message": "...", "code": N}
    {"type": "exit",   "code": N}
    {"type": "pong",   "ts": <float>}

Security
--------
- Browser origin validated before accept().
- WebSocket auth validated before accept() via cookie or short-lived one-time ticket.
- Per-IP connection throttling and per-user concurrent session limits.
- Container refs, host IPs, and shell paths validated against strict allowlists.
- Docker SDK exec always runs inside the container sandbox.
- No Docker socket exposed to the browser.
"""

import asyncio
from collections import defaultdict
from collections.abc import Mapping
import json
import os
import re as _re

import env_config
import secrets
import socket
import subprocess
import threading
import time
from typing import Any, Optional, cast

import anyio
import docker
from docker.errors import APIError, DockerException, NotFound
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from routes._deps import (
    _check_ws_connect_rate_limit,
    _consume_ws_ticket,
    _get_ws_client_ip,
    _issue_ws_ticket,
    _require_auth,
    _require_scope,
    _require_team_instance_write,
    _shared_state_update,
    _user_owns_job,
    _validate_ws_auth,
    _validate_ws_origin,
    append_user_audit_event,
    log,
)
from scheduler import (
    SSH_KEY_PATH,
    SSH_USER,
    list_hosts,
    list_jobs,
)
from routes.stream_auth import (
    bind_stream_principal,
    refresh_stream_principal,
    require_terminal_attempt,
    watch_job_authorization,
)

# -- Prometheus metrics --------------------------------------------------------

from prometheus_client import Counter, Gauge, Histogram

_active_sessions: object = Gauge(
    "xcelsior_terminal_active_sessions",
    "Number of active terminal WebSocket sessions",
)
_sessions_opened: object = Counter(
    "xcelsior_terminal_sessions_opened_total",
    "Terminal WebSocket sessions that reached the relay loop (PTY ready)",
)
_session_duration: object = Histogram(
    "xcelsior_terminal_session_duration_seconds",
    "Wall-clock duration of completed terminal sessions",
    buckets=(1, 5, 15, 60, 300, 900, 1800, 7200, 14400, 28800),
)
_bytes_sent: object = Counter(
    "xcelsior_terminal_bytes_sent_total",
    "Total raw PTY bytes relayed to terminal clients",
)
_bytes_recv: object = Counter(
    "xcelsior_terminal_bytes_recv_total",
    "Total raw bytes received from terminal clients",
)
_conn_errors: object = Counter(
    "xcelsior_terminal_errors_total",
    "Terminal WebSocket connection errors by reason",
    ["reason"],
)
_disconnections: object = Counter(
    "xcelsior_terminal_disconnections_total",
    "Terminal session disconnections by cause",
    ["cause"],
)
_host_probe_failure_total: object = Counter(
    "xcelsior_terminal_host_probe_failure_total",
    "Failed async TCP probes to GPU host SSH port by reason",
    ["host_id", "reason"],
)

# Flag indicating the real prometheus_client is available (vs. _Noop fallback).
# Tests assert on this to distinguish "metrics no-op" vs "metrics live" modes.
_PROMETHEUS: bool = True


router = APIRouter()

# -- Constants -----------------------------------------------------------------

_SESSION_TIMEOUT_SEC: int = 14_400
_IDLE_WARN_THRESHOLD_SEC: int = _SESSION_TIMEOUT_SEC - 300
_RATE_LIMIT_BYTES_PER_SEC: int = 524_288
_EXEC_READ_CHUNK: int = 4096
_CONTAINER_POLL_INTERVAL_SEC: float = 1.0
_CONTAINER_POLL_MAX_ATTEMPTS: int = 15  # kept for backwards compat (unused after refactor)
_CONTAINER_POLL_BUDGET_SEC: float = 60.0  # total wait for container to appear
_STDIN_RECV_TIMEOUT_SEC: float = 10.0
_EXEC_READ_TIMEOUT_SEC: float = 30.0
_EXEC_INSPECT_TIMEOUT_SEC: float = 2.0
_DOCKER_CLIENT_TIMEOUT_SEC: float = float(
    os.environ.get("XCELSIOR_TERMINAL_DOCKER_CLIENT_TIMEOUT_SEC", "10")
)
_DOCKER_CONTAINER_GET_TIMEOUT_SEC: float = float(
    os.environ.get("XCELSIOR_TERMINAL_DOCKER_CONTAINER_GET_TIMEOUT_SEC", "10")
)
_DOCKER_EXEC_CREATE_TIMEOUT_SEC: float = float(
    os.environ.get("XCELSIOR_TERMINAL_DOCKER_EXEC_CREATE_TIMEOUT_SEC", "10")
)
_DOCKER_EXEC_START_TIMEOUT_SEC: float = float(
    os.environ.get("XCELSIOR_TERMINAL_DOCKER_EXEC_START_TIMEOUT_SEC", "10")
)
_REMOTE_DOCKER_TIMEOUT_SEC: float = float(
    os.environ.get("XCELSIOR_REMOTE_DOCKER_TIMEOUT_SEC", "10")
)
_MAX_SESSION_LIFETIME_SEC: int = int(
    os.environ.get("XCELSIOR_TERMINAL_MAX_SESSION_LIFETIME_SEC", "14400")
)
_MAX_INPUT_FRAME_BYTES: int = int(
    os.environ.get("XCELSIOR_TERMINAL_MAX_INPUT_FRAME_BYTES", "65536")
)
_MAX_CONCURRENT_SESSIONS_PER_USER: int = int(
    os.environ.get("XCELSIOR_TERMINAL_MAX_CONCURRENT_SESSIONS_PER_USER", "3")
)
_TERMINAL_SESSION_STATE_NAMESPACE: str = os.environ.get(
    "XCELSIOR_TERMINAL_SESSION_STATE_NAMESPACE",
    "runtime.terminal_session_slots",
)
_TERMINAL_SESSION_LEASE_TTL_SEC: float = float(
    os.environ.get("XCELSIOR_TERMINAL_SESSION_LEASE_TTL_SEC", "120")
)
_TERMINAL_SESSION_LEASE_REFRESH_SEC: float = float(
    os.environ.get("XCELSIOR_TERMINAL_SESSION_LEASE_REFRESH_SEC", "30")
)
_MAX_RESIZE_COLS: int = int(os.environ.get("XCELSIOR_TERMINAL_MAX_RESIZE_COLS", "500"))
_MAX_RESIZE_ROWS: int = int(os.environ.get("XCELSIOR_TERMINAL_MAX_RESIZE_ROWS", "200"))


def _initial_terminal_size(query_params: Mapping[str, str]) -> tuple[int, int] | None:
    """The browser's terminal size from ``?cols=&rows=``, clamped like a resize frame.

    The shell starts before the first resize frame is read, so without this it
    printed its welcome banner at the 80x24 seed and a phone showed it wrapped.
    Absent or unreadable values give None (an older client): the 80x24 seed.
    """
    try:
        cols = int(query_params.get("cols", ""))
        rows = int(query_params.get("rows", ""))
    except (TypeError, ValueError):
        return None
    if cols < 1 or rows < 1:
        return None
    return min(_MAX_RESIZE_COLS, cols), min(_MAX_RESIZE_ROWS, rows)


_MAX_MALFORMED_CONTROL_FRAMES: int = int(
    os.environ.get("XCELSIOR_TERMINAL_MAX_MALFORMED_CONTROL_FRAMES", "5")
)
# SSH host-key pinning is MITM protection on the terminal. The default was
# `env in {"prod", "production"}`, so staging, a typo, or an unset variable all
# left it **off** — the environments most likely to be misconfigured were the
# ones that silently lost the protection. It is now on everywhere except an
# explicitly named development environment, and can still be forced either way
# by setting the variable directly.
_REQUIRE_PINNED_HOST_KEYS: bool = os.environ.get(
    "XCELSIOR_TERMINAL_REQUIRE_PINNED_HOST_KEYS",
    "false" if env_config.is_relaxed_env() else "true",
).lower() not in {"0", "false", "no", "off"}


def _resolve_known_hosts_path() -> str:
    """Find or create a writable known_hosts file. Tries in order:
    1. Explicit env override
    2. /data/.ssh/known_hosts (persistent volume)
    3. ~/.ssh/known_hosts (home dir)
    4. /tmp/.ssh/known_hosts (always writable fallback)
    """
    explicit = os.environ.get("XCELSIOR_TERMINAL_KNOWN_HOSTS_PATH")
    if explicit:
        candidates = [explicit]
    else:
        candidates = [
            "/data/.ssh/known_hosts",
            os.path.expanduser("~/.ssh/known_hosts"),
            "/tmp/.ssh/known_hosts",
        ]
    for path in candidates:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # Test write access
            with open(path, "a") as f:
                f.flush()
            return path
        except OSError:
            continue
    # Last resort: /tmp is always writable
    fallback = "/tmp/.ssh/known_hosts"
    os.makedirs("/tmp/.ssh", exist_ok=True)
    open(fallback, "a").close()
    return fallback


_KNOWN_HOSTS_PATH: str = _resolve_known_hosts_path()

_HOST_IP_RE: _re.Pattern[str] = _re.compile(r"\A[a-zA-Z0-9.\-]+\Z")
_SSH_USER_RE: _re.Pattern[str] = _re.compile(r"\A[a-zA-Z0-9_.-]{1,64}\Z")
_CONTAINER_REF_RE: _re.Pattern[str] = _re.compile(r"\A[a-zA-Z0-9][a-zA-Z0-9_.-]{0,254}\Z")
_DEFAULT_ALLOWED_SHELLS = (
    "/bin/bash,/bin/sh,/bin/zsh,/usr/bin/bash,/usr/bin/sh,/usr/bin/zsh,/bin/ash"
)
_ALLOWED_SHELL_PATHS: frozenset[str] = frozenset(
    shell.strip()
    for shell in os.environ.get(
        "XCELSIOR_TERMINAL_ALLOWED_SHELLS",
        _DEFAULT_ALLOWED_SHELLS,
    ).split(",")
    if shell.strip()
)

_terminal_session_counts: dict[str, int] = defaultdict(int)
_terminal_session_lock = threading.Lock()


# -- Docker client factory -----------------------------------------------------

_ssh_identity_configured = False
_ssh_identity_lock = threading.Lock()


def _ensure_ssh_identity(ssh_key_path: str) -> None:
    """Make *ssh_key_path* discoverable by the system `ssh` client.

    The Docker SDK's ssh:// transport (with use_ssh_client=True) spawns
    /usr/bin/ssh but does NOT pass `-i <keyfile>`. Without this helper, ssh
    falls back to ~/.ssh/id_* which doesn't exist in our API container,
    causing `BrokenPipeError` during the initial API version handshake.

    We write a minimal `~/.ssh/config` that binds the given IdentityFile
    to any host — idempotent, thread-safe, done once per process.
    """
    global _ssh_identity_configured
    if _ssh_identity_configured:
        return
    with _ssh_identity_lock:
        if _ssh_identity_configured:
            return
        try:
            ssh_key_path = _resolve_ssh_key_path(ssh_key_path)
            if not ssh_key_path or not os.path.isfile(ssh_key_path):
                return
            ssh_dir = os.path.expanduser("~/.ssh")
            os.makedirs(ssh_dir, mode=0o700, exist_ok=True)
            cfg_path = os.path.join(ssh_dir, "config")
            marker = "# xcelsior-terminal-identity"
            existing = ""
            if os.path.isfile(cfg_path):
                try:
                    with open(cfg_path, "r", encoding="utf-8") as f:
                        existing = f.read()
                except OSError:
                    existing = ""
            if marker not in existing:
                block = (
                    f"\n{marker}\n"
                    "Host *\n"
                    f"    IdentityFile {ssh_key_path}\n"
                    "    IdentitiesOnly yes\n"
                    "    BatchMode yes\n"
                    "    ConnectTimeout 10\n"
                )
                try:
                    with open(cfg_path, "a", encoding="utf-8") as f:
                        f.write(block)
                    os.chmod(cfg_path, 0o600)
                except OSError as e:
                    log.warning("TERMINAL could not write ~/.ssh/config: %s", e)
                    return
            _ssh_identity_configured = True
        except Exception as e:  # pragma: no cover - defensive
            log.warning("TERMINAL _ensure_ssh_identity failed: %s", e)


_paramiko_host_keys_patched = False
_paramiko_identity_key_path = ""


def _resolve_ssh_key_path(ssh_key_path: str | None = None) -> str:
    return os.path.expanduser(
        str(ssh_key_path or os.environ.get("XCELSIOR_SSH_KEY_PATH") or SSH_KEY_PATH or "")
    )


def _valid_ssh_user(value: str | None) -> str:
    value = str(value or "").strip()
    if value and _SSH_USER_RE.fullmatch(value):
        return value
    return ""


def _resolve_host_ssh_user(host_rec: dict | None = None) -> str:
    """Resolve the Unix account used for Docker-over-SSH on a provider host.

    New worker heartbeats report ``ssh_user`` from the provider wizard so
    heterogeneous provider machines don't depend on one global
    ``XCELSIOR_SSH_USER``. Older hosts fall back to the deployment default.
    """
    reported = _valid_ssh_user((host_rec or {}).get("ssh_user"))
    if reported:
        return reported
    fallback = _valid_ssh_user(SSH_USER)
    host_id = (host_rec or {}).get("host_id", "unknown")
    if host_rec is not None:
        log.debug(
            "TERMINAL host %s has no ssh_user in heartbeat — falling back "
            "to global SSH_USER=%r. Set XCELSIOR_HOST_SSH_USER in the "
            "worker .env for this provider.",
            host_id,
            fallback,
        )
    return fallback


def _ssh_key_diagnostics(ssh_key_path: str) -> dict[str, Any]:
    path = _resolve_ssh_key_path(ssh_key_path)
    diag: dict[str, Any] = {
        "path": path,
        "exists": os.path.exists(path),
        "is_file": os.path.isfile(path),
        "readable": os.access(path, os.R_OK) if path else False,
    }
    try:
        st = os.stat(path)
        diag["mode"] = oct(st.st_mode & 0o777)
        diag["size"] = st.st_size
    except Exception:
        pass
    return diag


def _require_remote_docker_ssh_identity(ssh_key_path: str | None = None) -> str:
    path = _resolve_ssh_key_path(ssh_key_path)
    diag = _ssh_key_diagnostics(path)
    if not (diag.get("is_file") and diag.get("readable") and int(diag.get("size") or 0) > 0):
        raise DockerException(
            "Platform SSH key unavailable for Docker-over-SSH "
            f"(path={diag.get('path')}, exists={diag.get('exists')}, "
            f"is_file={diag.get('is_file')}, readable={diag.get('readable')}, "
            f"size={diag.get('size', 0)}, mode={diag.get('mode', 'unknown')}). "
            "Check the API container XCELSIOR_SSH_KEY_PATH mount."
        )
    return path


def _set_paramiko_identity_key_path(ssh_key_path: str | None = None) -> str:
    global _paramiko_identity_key_path
    path = _require_remote_docker_ssh_identity(ssh_key_path)
    _paramiko_identity_key_path = path
    return path


def _remote_docker_error_detail(
    exc: Exception,
    host_ip: str | None = None,
    ssh_user: str | None = None,
) -> str:
    """Return a sanitized, actionable remote Docker-over-SSH error string."""
    base = f"{type(exc).__name__}: {exc}"
    exc_name = type(exc).__name__.lower()
    exc_text = str(exc).lower()
    if "auth" not in exc_name and "auth" not in exc_text and "permission" not in exc_text:
        return base

    diag = _ssh_key_diagnostics(_paramiko_identity_key_path or SSH_KEY_PATH)
    return (
        f"{base} "
        f"(docker_ssh_user={ssh_user or SSH_USER}, host={host_ip or 'unknown'}, "
        f"key_path={diag.get('path')}, key_exists={diag.get('exists')}, "
        f"key_readable={diag.get('readable')}, key_size={diag.get('size', 0)}, "
        f"key_mode={diag.get('mode', 'unknown')}). "
        "Verify the host's reported ssh_user/XCELSIOR_SSH_USER and that the API container's "
        "XCELSIOR_SSH_KEY_PATH public key is authorized on the GPU host."
    )


def _apply_paramiko_identity_kwargs(kwargs: dict) -> None:
    """Force the configured platform SSH key into paramiko connect kwargs."""
    try:
        ssh_key_path = _resolve_ssh_key_path(_paramiko_identity_key_path or SSH_KEY_PATH)
        if ssh_key_path and os.path.isfile(ssh_key_path):
            kwargs["key_filename"] = ssh_key_path
            kwargs["look_for_keys"] = False
            kwargs["allow_agent"] = False
    except Exception:
        pass


def _patch_paramiko_host_keys() -> bool:
    """Ensure paramiko's SSHClient auto-loads host keys and our identity.

    Why a monkey-patch?
        The Docker SDK (``use_ssh_client=False``) instantiates
        ``paramiko.SSHClient`` inside ``SSHHTTPAdapter._create_paramiko_client``
        and gives callers no hook to supply a pre-configured client. Docker-py
        7.1.0 *does* call ``load_system_host_keys()`` (sshconn.py L213), but
        on hosts where the system file is empty / missing while
        ``~/.ssh/known_hosts`` has been populated out-of-band (our ssh-keyscan
        pinning), paramiko can still raise ``SSHException: not found in
        known_hosts``. Belt-and-braces: we wrap ``connect`` so every SDK
        client also explicitly loads ``~/.ssh/known_hosts`` before dialing.
        The wrapper also injects ``SSH_KEY_PATH`` as ``key_filename`` because
        docker-py's paramiko adapter discovers identities only through
        ``~/.ssh/config``; stale or missing managed config can otherwise
        produce ``AuthenticationException: Authentication failed`` even when
        the API container has the correct host key mounted.
        Load-time idempotent \u2014 second call is a no-op.

    Hardening (Phase 1.6):
        * Every step is wrapped in try/except so a paramiko API change in a
          future release degrades to a logged warning instead of crashing
          module import.
        * Returns ``True`` when the patch is live, ``False`` if the import
          was unavailable or the target attribute couldn't be reassigned \u2014
          callers can log this but must still function (direct SSH fallback).
        * Never raises.
    """
    global _paramiko_host_keys_patched
    if _paramiko_host_keys_patched:
        return True
    try:
        import paramiko  # type: ignore
    except Exception as e:
        log.warning("TERMINAL paramiko unavailable \u2014 host-key patch skipped: %s", e)
        return False
    if not hasattr(paramiko, "SSHClient"):
        log.warning("TERMINAL paramiko.SSHClient missing \u2014 host-key patch skipped")
        return False
    try:
        _orig_connect = paramiko.SSHClient.connect
    except Exception as e:
        log.warning("TERMINAL paramiko.SSHClient.connect unavailable \u2014 patch skipped: %s", e)
        return False

    def _patched_connect(self, *args, **kwargs):  # type: ignore[override]
        try:
            self.load_system_host_keys()
        except Exception:
            pass
        try:
            kh = os.path.expanduser("~/.ssh/known_hosts")
            if os.path.isfile(kh):
                self.load_host_keys(kh)
        except Exception:
            pass
        # Override stale docker-py SSHConfig identityfile values and avoid
        # falling back to random container-local keys/agents.
        _apply_paramiko_identity_kwargs(kwargs)
        return _orig_connect(self, *args, **kwargs)

    try:
        paramiko.SSHClient.connect = _patched_connect  # type: ignore[assignment]
    except Exception as e:
        log.warning("TERMINAL paramiko.SSHClient.connect not patchable: %s", e)
        return False
    _paramiko_host_keys_patched = True
    log.info("TERMINAL paramiko.SSHClient.connect patched for host keys + identity")
    return True


# -- Docker client pool --------------------------------------------------------
# One persistent Docker SDK client per (ssh_user, host_ip). This eliminates the
# ~60 SSH handshakes per terminal open that the previous "new client per call"
# model produced (container probe loop × 60, plus probe, exec attach, tmux
# check, etc.). The SSH transport stays up with paramiko keepalive(20), and is
# evicted + rebuilt on any exception so a dead tunnel can't get stuck.
_docker_client_cache: dict[str, "docker.DockerClient"] = {}
_docker_client_cache_lock = threading.RLock()
_PARAMIKO_KEEPALIVE_INTERVAL_SEC: int = int(
    os.environ.get("XCELSIOR_TERMINAL_PARAMIKO_KEEPALIVE_SEC", "20")
)

# -- Probe / capability result cache ------------------------------------------
# Caches *positive* container-probe and tmux-availability results for a short
# TTL so that back-to-back calls within a WS session (probe → tmux_check →
# exec_create) don't each pay a full SSH+exec round trip, and so a quick
# client reconnect inside the TTL skips re-verification.
#
# NotFound and unreachable results are NEVER cached — those must always be
# re-probed so a freshly-created container is picked up without delay.
# Entries are invalidated whenever the underlying Docker client is evicted
# (e.g. the SSH transport died), so a rebuilt daemon reference always
# re-verifies its containers.
_PROBE_CACHE_TTL_SEC: float = float(os.environ.get("XCELSIOR_TERMINAL_PROBE_CACHE_TTL_SEC", "30"))
# Key: (cache_key-or-"local", container_ref)  →  (expires_at, result_dict)
_probe_cache: dict[tuple[str, str], tuple[float, dict]] = {}
# Key: (cache_key-or-"local", container_ref)  →  (expires_at, tmux_present)
_tmux_cache: dict[tuple[str, str], tuple[float, bool]] = {}
_probe_cache_lock = threading.RLock()


def _probe_cache_scope(host_ip: str | None, ssh_user: str = SSH_USER) -> str:
    return _docker_client_cache_key(host_ip, ssh_user) or "local"


def _invalidate_probe_cache(scope: str) -> None:
    """Drop every cached probe/tmux entry whose scope matches *scope*.

    Called from ``_evict_docker_client`` so a dead SSH tunnel never leaves
    stale positive results behind."""
    with _probe_cache_lock:
        for key in [k for k in _probe_cache if k[0] == scope]:
            _probe_cache.pop(key, None)
        for key in [k for k in _tmux_cache if k[0] == scope]:
            _tmux_cache.pop(key, None)


async def _verify_host_reachable(host_ip: str) -> tuple[bool, str]:
    """Async TCP probe to ``host_ip:22`` with 3 attempts at 1 s spacing.

    Returns ``(ok, reason)``. ``reason`` is "ok" on success, or one of
    "timeout" / "refused" / "oserror:<errno>" / "error:<ExcName>" on failure.

    Isolated at module scope so tests can monkeypatch the whole function
    without standing up a real listener on tcp/22. We probe the SSH port
    (not ICMP) because Tailscale meshes sometimes drop ICMP while TCP flows
    fine, and Docker-over-SSH needs 22 open anyway — so tcp/22 is the exact
    precondition we care about.
    """
    reason = "timeout"
    for attempt in range(3):
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host_ip, 22),
                timeout=3.0,
            )
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            return True, "ok"
        except asyncio.TimeoutError:
            reason = "timeout"
        except ConnectionRefusedError:
            reason = "refused"
        except OSError as oe:
            reason = f"oserror:{oe.errno}"
        except Exception as e:  # pragma: no cover
            reason = f"error:{type(e).__name__}"
        if attempt < 2:
            await asyncio.sleep(1)
    return False, reason


def _paramiko_transport_from_client(cl: "docker.DockerClient"):
    """Best-effort: reach into the docker SDK to get the paramiko Transport.

    Returns None if the SDK internals change, which is fine — keepalive/health
    is a nice-to-have, never required for correctness.
    """
    try:
        # SSHHTTPAdapter instance; docker-py registers it for ssh:// base URLs.
        adapter = getattr(cl.api, "_custom_adapter", None)
        if adapter is None:
            return None
        ssh_client = getattr(adapter, "ssh_client", None)
        if ssh_client is None:
            return None
        return ssh_client.get_transport()
    except Exception:
        return None


def _docker_client_alive(cl: "docker.DockerClient") -> bool:
    """Cheap liveness probe: just check the paramiko transport is still up.

    We deliberately DO NOT issue a Docker API call here — that would cost an
    HTTP round-trip over SSH, negating the pool. Transport.is_active() is a
    local flag check. If we're wrong and the transport looks active but the
    next API call fails, callers will evict + rebuild.
    """
    transport = _paramiko_transport_from_client(cl)
    if transport is None:
        # Can't inspect — assume alive; real failures will cause eviction.
        return True
    try:
        return bool(transport.is_active())
    except Exception:
        return False


def _evict_docker_client(cache_key: str) -> None:
    """Remove and close a cached Docker client. Safe to call repeatedly.

    Also invalidates every cached probe/tmux result scoped to this client
    so a stale positive can never survive a tunnel rebuild.
    """
    with _docker_client_cache_lock:
        cl = _docker_client_cache.pop(cache_key, None)
    _invalidate_probe_cache(cache_key)
    if cl is not None:
        try:
            cl.close()
        except Exception:
            pass


def _docker_client_cache_key(host_ip: str | None, ssh_user: str) -> str | None:
    if not host_ip or host_ip in ("127.0.0.1", "localhost", "0.0.0.0"):
        return None
    return f"{ssh_user}@{host_ip}"


def _docker_client(
    host_ip: str | None = None,
    ssh_user: str = SSH_USER,
    ssh_key_path: str | None = None,
) -> docker.DockerClient:
    """Return a (pooled) Docker SDK client for the given host.

    - For LOCAL (no host_ip), returns a fresh docker.from_env() each call —
      caller owns closing it. These clients are cheap (unix socket).
    - For REMOTE hosts, returns a pooled paramiko-backed ssh:// client that
      callers MUST NOT close — use `_evict_docker_client(cache_key)` to drop
      it on error. Cache is keyed by (ssh_user, host_ip).

    The remote client is built lazily on first use or after eviction. We set
    paramiko keepalive to keep NAT/firewall state warm.
    """
    cache_key = _docker_client_cache_key(host_ip, ssh_user)
    if cache_key is None:
        # Local daemon — unix socket is cheap, keep the simple per-call pattern.
        return docker.from_env()

    with _docker_client_cache_lock:
        cached = _docker_client_cache.get(cache_key)
        if cached is not None and _docker_client_alive(cached):
            return cached
        if cached is not None:
            # Dead transport — drop it and build fresh below.
            try:
                cached.close()
            except Exception:
                pass
            _docker_client_cache.pop(cache_key, None)

        # Build a fresh client. Prerequisites live on disk / global paramiko.
        # cache_key is non-None only for remote hosts, so host_ip is set here.
        assert host_ip is not None
        ssh_key_path = _set_paramiko_identity_key_path(ssh_key_path)
        _ensure_remote_host_key_pinned(host_ip)
        _ensure_ssh_identity(ssh_key_path)
        if not _patch_paramiko_host_keys():
            log.warning(
                "TERMINAL paramiko host-key patch not active \u2014 SSH to %s "
                "may fail with 'not found in known_hosts'",
                host_ip,
            )
        # paramiko-native transport (use_ssh_client=False). The subprocess-ssh
        # path breaks with BrokenPipeError during `docker system dial-stdio`.
        cl = docker.DockerClient(
            base_url=f"ssh://{ssh_user}@{host_ip}",
            use_ssh_client=False,
            timeout=_REMOTE_DOCKER_TIMEOUT_SEC,
        )
        # Enable TCP/SSH keepalive on the underlying paramiko transport so
        # long-idle tunnels don't silently die behind NAT/firewalls.
        transport = _paramiko_transport_from_client(cl)
        if transport is not None:
            try:
                transport.set_keepalive(_PARAMIKO_KEEPALIVE_INTERVAL_SEC)
            except Exception:
                pass
        _docker_client_cache[cache_key] = cl
        return cl


# -- Preflight helpers ---------------------------------------------------------


def _container_exists(
    container_ref: str,
    host_ip: str | None = None,
    ssh_user: str = SSH_USER,
) -> bool:
    """Return True when *container_ref* exists on the Docker daemon."""
    return _container_probe(container_ref, host_ip, ssh_user)["found"]


def _container_probe(
    container_ref: str,
    host_ip: str | None = None,
    ssh_user: str = SSH_USER,
) -> dict:
    """Probe the Docker daemon for *container_ref*.

    Returns a dict with keys:
        found  (bool)          — True iff the container exists
        reason (str|None)      — "ok" | "not_found" | "unreachable"
        error  (str|None)      — human-readable error detail (if any)

    Uses the pooled remote client for remote hosts — does NOT close it. On
    unreachable errors we evict the pooled entry so the next call rebuilds
    the SSH tunnel.

    Positive results are cached for ``_PROBE_CACHE_TTL_SEC`` seconds so the
    probe→tmux_available→exec_create sequence inside a single WS session
    pays at most one SSH round trip per step. Negative and error results
    are never cached.
    """
    scope = _probe_cache_scope(host_ip, ssh_user)
    cache_key = _docker_client_cache_key(host_ip, ssh_user)
    now = time.monotonic()
    with _probe_cache_lock:
        entry = _probe_cache.get((scope, container_ref))
        if entry is not None and entry[0] > now:
            return entry[1]
    cl = None
    try:
        cl = _docker_client(host_ip, ssh_user=ssh_user)
        cl.containers.get(container_ref)
        result = {"found": True, "reason": "ok", "error": None}
        with _probe_cache_lock:
            _probe_cache[(scope, container_ref)] = (now + _PROBE_CACHE_TTL_SEC, result)
        return result
    except NotFound:
        return {"found": False, "reason": "not_found", "error": None}
    except Exception as e:
        error_detail = _remote_docker_error_detail(e, host_ip, ssh_user)
        log.warning(
            "TERMINAL _container_probe(%s, host=%s) unreachable: %s: %s",
            container_ref,
            host_ip,
            type(e).__name__,
            error_detail,
        )
        if cache_key is not None:
            _evict_docker_client(cache_key)
        return {
            "found": False,
            "reason": "unreachable",
            "error": error_detail,
        }
    finally:
        # Close only unpooled (local) clients. Pooled remote clients stay up.
        if cl is not None and cache_key is None:
            try:
                cl.close()
            except Exception:
                pass


def _tmux_available(
    container_ref: str,
    host_ip: str | None = None,
    ssh_user: str = SSH_USER,
) -> bool:
    """Return True when tmux is on PATH inside *container_ref*.

    Result is cached for ``_PROBE_CACHE_TTL_SEC`` — tmux presence doesn't
    change for the lifetime of a container image, so this is safe and
    eliminates an SSH round-trip on every reconnect. Cache scope is tied
    to the Docker client; ``_evict_docker_client`` invalidates it.
    """
    scope = _probe_cache_scope(host_ip, ssh_user)
    cache_key = _docker_client_cache_key(host_ip, ssh_user)
    now = time.monotonic()
    with _probe_cache_lock:
        entry = _tmux_cache.get((scope, container_ref))
        if entry is not None and entry[0] > now:
            return entry[1]
    cl = None
    try:
        cl = _docker_client(host_ip, ssh_user=ssh_user)
        container = cl.containers.get(container_ref)
        result = container.exec_run("which tmux")
        has_tmux = result.exit_code == 0
        with _probe_cache_lock:
            _tmux_cache[(scope, container_ref)] = (now + _PROBE_CACHE_TTL_SEC, has_tmux)
        return has_tmux
    except NotFound:
        return False
    except Exception:
        if cache_key is not None:
            _evict_docker_client(cache_key)
        return False
    finally:
        if cl is not None and cache_key is None:
            try:
                cl.close()
            except Exception:
                pass


# -- Legacy subprocess helpers (kept for backward compat in tests) -------------


def _build_ssh_opts(key_path: str) -> list[str]:
    return [
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"UserKnownHostsFile={_KNOWN_HOSTS_PATH}",
        "-o",
        "BatchMode=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "ConnectTimeout=10",
        "-i",
        key_path,
    ]


def _terminal_session_key(user: dict) -> str:
    return str(user.get("customer_id") or user.get("user_id") or user.get("email") or "anonymous")


def _session_slot_is_shared(session_slot: str | None) -> bool:
    return bool(session_slot and session_slot.startswith("shared:"))


def _purge_shared_terminal_sessions(
    sessions: dict[str, dict] | None,
    now: float,
) -> dict[str, dict]:
    pruned: dict[str, dict] = {}
    for lease_id, payload in (sessions or {}).items():
        expires_at = float((payload or {}).get("expires_at", 0) or 0)
        if expires_at > now:
            pruned[lease_id] = {
                "user_key": str((payload or {}).get("user_key", "") or ""),
                "expires_at": expires_at,
            }
    return pruned


def _acquire_terminal_session_slot(user: dict) -> str | None:
    if _MAX_CONCURRENT_SESSIONS_PER_USER <= 0:
        return "unlimited"

    key = _terminal_session_key(user)
    lease_id = secrets.token_urlsafe(16)
    now = time.time()

    shared_ok, shared_slot = _shared_state_update(
        _TERMINAL_SESSION_STATE_NAMESPACE,
        lambda: {"sessions": {}},
        lambda state: _mutate_shared_terminal_sessions_acquire(state, key, lease_id, now),
    )
    if shared_ok:
        return f"shared:{shared_slot}" if shared_slot else None

    with _terminal_session_lock:
        if _terminal_session_counts[key] >= _MAX_CONCURRENT_SESSIONS_PER_USER:
            return None
        _terminal_session_counts[key] += 1
    return f"local:{lease_id}"


def _refresh_terminal_session_slot(user: dict, session_slot: str | None) -> None:
    if not _session_slot_is_shared(session_slot):
        return

    key = _terminal_session_key(user)
    lease_id = str(session_slot).split(":", 1)[1]
    now = time.time()
    _shared_state_update(
        _TERMINAL_SESSION_STATE_NAMESPACE,
        lambda: {"sessions": {}},
        lambda state: _mutate_shared_terminal_sessions_refresh(state, key, lease_id, now),
    )


def _release_terminal_session_slot(user: dict, session_slot: str | None) -> None:
    if _MAX_CONCURRENT_SESSIONS_PER_USER <= 0 or not session_slot or session_slot == "unlimited":
        return

    if _session_slot_is_shared(session_slot):
        lease_id = str(session_slot).split(":", 1)[1]
        _shared_state_update(
            _TERMINAL_SESSION_STATE_NAMESPACE,
            lambda: {"sessions": {}},
            lambda state: _mutate_shared_terminal_sessions_release(state, lease_id),
        )
        return

    key = _terminal_session_key(user)
    with _terminal_session_lock:
        remaining = _terminal_session_counts.get(key, 0) - 1
        if remaining > 0:
            _terminal_session_counts[key] = remaining
        else:
            _terminal_session_counts.pop(key, None)


def _mutate_shared_terminal_sessions_acquire(
    state: dict,
    user_key: str,
    lease_id: str,
    now: float,
) -> tuple[dict, str | None]:
    sessions = _purge_shared_terminal_sessions(state.get("sessions"), now)
    active_for_user = sum(1 for payload in sessions.values() if payload.get("user_key") == user_key)
    if active_for_user >= _MAX_CONCURRENT_SESSIONS_PER_USER:
        return {"sessions": sessions, "updated_at": now}, None

    sessions[lease_id] = {
        "user_key": user_key,
        "expires_at": now + max(1.0, _TERMINAL_SESSION_LEASE_TTL_SEC),
    }
    return {"sessions": sessions, "updated_at": now}, lease_id


def _mutate_shared_terminal_sessions_refresh(
    state: dict,
    user_key: str,
    lease_id: str,
    now: float,
) -> tuple[dict, bool]:
    sessions = _purge_shared_terminal_sessions(state.get("sessions"), now)
    payload = sessions.get(lease_id)
    if payload and payload.get("user_key") == user_key:
        payload["expires_at"] = now + max(1.0, _TERMINAL_SESSION_LEASE_TTL_SEC)
        sessions[lease_id] = payload
        return {"sessions": sessions, "updated_at": now}, True
    return {"sessions": sessions, "updated_at": now}, False


def _mutate_shared_terminal_sessions_release(
    state: dict,
    lease_id: str,
) -> tuple[dict, bool]:
    sessions = _purge_shared_terminal_sessions(state.get("sessions"), time.time())
    removed = lease_id in sessions
    sessions.pop(lease_id, None)
    return {"sessions": sessions, "updated_at": time.time()}, removed


def _sanitize_container_ref(container_ref: object) -> str | None:
    raw_value = str(container_ref or "")
    value = raw_value.strip()
    if not value or raw_value != value or not _CONTAINER_REF_RE.fullmatch(value):
        return None
    return value


def _container_candidates_for_attempt(attempt: Any) -> list[str]:
    """The one container a shell may enter: the current attempt's.

    Legacy names (``xcl-{job_id}``, a stored ``container_name`` or
    ``container_id``, ``xcelsior-{job_id}``) can name a container an earlier
    attempt, or the host itself, left behind. Probing them first meant a shell
    could open in a container the current attempt does not own.
    """
    ref = _sanitize_container_ref(str(getattr(attempt, "container_name", "") or ""))
    return [ref] if ref else []


def _shell_path_allowed(shell: str) -> bool:
    return shell in _ALLOWED_SHELL_PATHS


def _frame_size_exceeded(payload: bytes | str | None) -> bool:
    if payload is None:
        return False
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    return len(payload) > _MAX_INPUT_FRAME_BYTES


def _container_identity_matches(
    container: object,
    *,
    instance_id: str,
    expected_name: str,
    expected_container_id: str = "",
) -> bool:
    actual_name = str(getattr(container, "name", "") or "").lstrip("/")
    if actual_name and actual_name != expected_name:
        return False

    actual_id = str(getattr(container, "id", "") or "")
    if expected_container_id and actual_id and not actual_id.startswith(expected_container_id):
        return False

    labels = getattr(container, "labels", None)
    if labels is None:
        attrs = getattr(container, "attrs", {}) or {}
        labels = attrs.get("Config", {}).get("Labels", {}) or {}

    job_label = str((labels or {}).get("xcelsior.job_id", "") or "")
    if job_label:
        return job_label == instance_id

    return bool(
        actual_name == expected_name
        or (expected_container_id and actual_id.startswith(expected_container_id))
    )


def _ensure_remote_host_key_pinned(host_ip: str) -> None:
    if not host_ip or not _REQUIRE_PINNED_HOST_KEYS:
        return
    # Paramiko (used by docker SDK with use_ssh_client=False) only reads the
    # user's ~/.ssh/known_hosts via load_system_host_keys(). Maintain BOTH the
    # primary managed path and the home-dir path so subprocess-ssh and
    # paramiko transports stay in sync.
    targets = [_KNOWN_HOSTS_PATH]
    home_kh = os.path.expanduser("~/.ssh/known_hosts")
    if home_kh not in targets:
        targets.append(home_kh)
    for path in targets:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if not os.path.exists(path):
                open(path, "a").close()
        except OSError:
            continue
    try:
        result = subprocess.run(
            ["ssh-keygen", "-F", host_ip, "-f", _KNOWN_HOSTS_PATH],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except FileNotFoundError as exc:
        raise DockerException("ssh-keygen is required for remote host key verification") from exc
    except subprocess.TimeoutExpired as exc:
        raise DockerException(f"Timed out verifying pinned SSH host key for {host_ip}") from exc

    pinned_key_block: str | None = None
    if result.returncode == 0 and result.stdout.strip():
        pinned_key_block = result.stdout
    else:
        # TOFU: auto-scan and pin the key on first encounter (Tailscale already
        # authenticates both endpoints via WireGuard, so this is safe).
        try:
            scan = subprocess.run(
                ["ssh-keyscan", "-H", host_ip],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if scan.returncode == 0 and scan.stdout.strip():
                pinned_key_block = scan.stdout
                log.info("TERMINAL: auto-pinned host key for %s", host_ip)
            else:
                raise DockerException(f"ssh-keyscan failed for {host_ip}: {scan.stderr.strip()}")
        except subprocess.TimeoutExpired:
            raise DockerException(f"Timed out scanning SSH host key for {host_ip}")
        except OSError as exc:
            raise DockerException(f"Failed to pin host key for {host_ip}: {exc}")

    # Mirror the pinned key into every target that doesn't already have it.
    if pinned_key_block:
        for path in targets:
            try:
                # Skip if already present
                check = subprocess.run(
                    ["ssh-keygen", "-F", host_ip, "-f", path],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if check.returncode == 0 and check.stdout.strip():
                    continue
                with open(path, "a") as f:
                    f.write(pinned_key_block)
            except (OSError, subprocess.TimeoutExpired) as exc:
                log.warning("TERMINAL: could not mirror host key to %s: %s", path, exc)


def _check_terminal_access(user: dict, instance: dict | None, *, instance_id: str) -> None:
    _require_scope(user, "instances:connect")
    if not instance:
        raise HTTPException(404, "Instance not found")
    if not _user_owns_job(user, instance):
        raise HTTPException(403, "Not authorized")
    _require_team_instance_write(user)


class TerminalTicketIn(BaseModel):
    instance_id: str = Field(min_length=1, max_length=128)


# -- Control-frame helpers -----------------------------------------------------


async def _send_status(ws: WebSocket, message: str, *, retry: bool = False) -> None:
    try:
        await ws.send_json({"type": "status", "message": message, "retry": retry})
    except Exception:
        pass


async def _send_error(ws: WebSocket, message: str, code: int) -> None:
    """Send a structured ``{type:'error'}`` frame to the client.

    INVARIANT (Phase 1.7): every ``await websocket.close(code=...)`` that
    happens *after* ``websocket.accept()`` MUST be preceded by a matching
    ``_send_error(ws, msg, code)`` so the client always has a structured
    reason available (the ``close`` ``reason`` field is opaque/unavailable
    in many browser WS APIs). Silent failure modes — e.g. send on a
    half-closed socket — are swallowed so the close can still proceed.

    The origin check is the one close that happens before ``accept``. Rate
    limit, auth and session-cap refusals go through
    ``_refuse_after_accept`` so the browser can read them.
    """
    try:
        await ws.send_json({"type": "error", "message": message, "code": code})
    except Exception:
        pass


async def _refuse_after_accept(ws: WebSocket, message: str, code: int) -> None:
    """Accept only to tell the browser why it is refused, then close.

    A close sent before ``accept()`` becomes an HTTP 403 on the upgrade, and
    browsers report every failed upgrade as close code 1006 with no reason:
    the ``reason`` and ``code`` never arrive. The web terminal treats 1006 as
    a dropped connection, so a refused phone retried for minutes and ended on
    "Could not reconnect". Accepting first delivers the real code, which the
    client treats as final. Nothing is sent but the error frame.
    """
    try:
        await ws.accept()
    except Exception:
        return
    await _send_error(ws, message, code)
    try:
        await ws.close(code=code)
    except Exception:
        pass


@router.post("/api/terminal/ticket")
def api_terminal_ticket(body: TerminalTicketIn, request: Request) -> dict:
    """Issue a short-lived one-time WebSocket ticket for terminal access.

    **`instances:connect`, and this is the route that clause was written for.**
    `406c0a1` enforced that scope on `/api/instances/{job_id}/stream-ticket`,
    `/instances/{job_id}/auto-launch` and `/instances/{job_id}/expose`, and
    described the first of those as "mints the WebSocket ticket for the browser
    terminal". That was wrong. The stream ticket carries `purpose="instance_stream"`;
    the *terminal* ticket is minted here with `purpose="terminal"`, and
    `/ws/terminal/{instance_id}` accepts only the latter.

    So the consent screen promised that granting `instances:connect` is what
    lets a client "open a terminal on your running instances", and the route
    that actually opens one checked ownership but never the scope. A credential
    narrowed to exclude it was refused at the streaming door and admitted at
    the terminal door.

    Ownership was always enforced (`_check_terminal_access`), so this was never
    a route to *someone else's* machine. The question it failed to ask is the
    other one: given that it is your instance, may *this credential* open a
    shell on it.
    """
    user = _require_auth(request)
    _require_scope(user, "instances:connect")
    from scheduler import get_job

    # One row by id, not a scan of the whole jobs table (CVP-01 T1, D1 class).
    instance = get_job(body.instance_id) if body.instance_id else None
    _check_terminal_access(user, instance, instance_id=body.instance_id)
    ticket = _issue_ws_ticket(
        user,
        request=request,
        purpose="terminal",
        target=body.instance_id,
    )
    return {
        "ok": True,
        "ticket": ticket["ticket"],
        "expires_in": int(max(0, ticket["expires_at"] - time.time())),
    }


# -- WebSocket endpoint --------------------------------------------------------


@router.websocket("/ws/terminal/{instance_id}")
async def ws_terminal(websocket: WebSocket, instance_id: str) -> None:
    """Interactive terminal session for a running GPU instance."""
    client_ip = _get_ws_client_ip(websocket)

    # ---- Refusals before the session starts -------------------------------
    # Only the origin check closes before ``websocket.accept()``: a page on
    # another site gets nothing, not even an accepted socket. The refusals
    # after it accept first and send an error frame (``_refuse_after_accept``)
    # because a pre-accept close reaches the browser as a bare 1006, which
    # the client can't tell from a dropped connection. See Phase 1.7.
    if not _validate_ws_origin(
        websocket,
        require_for_cookie_auth=True,
        allow_query_token=False,
    ):
        _conn_errors.labels(reason="origin_rejected").inc()  # type: ignore[attr-defined]
        log.warning("terminal.ws.origin_rejected ip=%s instance=%s", client_ip, instance_id)
        await websocket.close(code=1008, reason="Invalid origin")
        return

    if not _check_ws_connect_rate_limit(websocket, bucket="terminal"):
        _conn_errors.labels(reason="connect_rate_limited").inc()  # type: ignore[attr-defined]
        log.warning("terminal.ws.rate_limited ip=%s instance=%s", client_ip, instance_id)
        await _refuse_after_accept(
            websocket,
            "Too many terminal connections from this address. Wait a minute, then reconnect.",
            4429,
        )
        return

    ticket = websocket.query_params.get("ticket", "").strip()
    initial_size = _initial_terminal_size(websocket.query_params)
    if ticket:
        user = _consume_ws_ticket(
            ticket,
            websocket,
            purpose="terminal",
            target=instance_id,
        )
    else:
        user = _validate_ws_auth(websocket, allow_query_token=False)
    if not user:
        log.warning(
            "terminal.ws.unauthorized ip=%s instance=%s ticket=%s",
            client_ip,
            instance_id,
            bool(ticket),
        )
        await _refuse_after_accept(
            websocket,
            (
                "Terminal access was refused: the ticket expired, was already used, "
                "or came from a different IP address. Reconnect to get a new one."
                if ticket
                else "Unauthorized"
            ),
            4001,
        )
        return
    user = bind_stream_principal(user, websocket)

    session_slot = _acquire_terminal_session_slot(user)
    if not session_slot:
        _conn_errors.labels(reason="session_limit").inc()  # type: ignore[attr-defined]
        log.warning(
            "terminal.ws.session_limit user=%s ip=%s instance=%s",
            _terminal_session_key(user),
            client_ip,
            instance_id,
        )
        await _refuse_after_accept(
            websocket,
            f"Too many open terminals: {_MAX_CONCURRENT_SESSIONS_PER_USER} at a time per "
            "account. Close one in another tab or device, then reconnect.",
            4429,
        )
        return

    session_opened = False
    try:
        await websocket.accept()

        # Use a single-row DB lookup via scheduler.get_job() executed in a
        # thread pool — scanning list_jobs() on every poll was blocking the
        # event loop and causing the WS to drop with 1006 every ~2 s while
        # the user waited for a queued/assigned instance to start.
        from scheduler import get_job as _get_job_by_id

        async def _load_instance():
            return await asyncio.to_thread(_get_job_by_id, instance_id)

        instance = await _load_instance()
        try:
            _check_terminal_access(user, instance, instance_id=instance_id)
        except HTTPException as exc:
            ws_code = 4004 if exc.status_code == 404 else 4003
            if exc.status_code == 404:
                _conn_errors.labels(reason="not_found").inc()  # type: ignore[attr-defined]
            elif exc.status_code == 403:
                _conn_errors.labels(reason="unauthorized").inc()  # type: ignore[attr-defined]
            await _send_error(websocket, str(exc.detail), ws_code)
            await websocket.close(code=ws_code)
            return
        if instance is None:
            await _send_error(websocket, "Instance not found", 4004)
            await websocket.close(code=4004)
            return

        # Allow WS connections for any active (non-terminal) status. For
        # queued/assigned/starting we stream lifecycle log lines while polling
        # for the running transition — the UX is "you can open a terminal as
        # soon as you click launch; it'll auto-connect when the container is
        # up" rather than "connection refused until fully booted". Only
        # terminal states (failed/completed/cancelled/terminated) get rejected.
        startup_statuses = {"queued", "assigned", "leased", "starting"}
        if instance.get("status") not in startup_statuses | {"running"}:
            detail = f"Instance is '{instance.get('status', 'unknown')}', not running"
            reason = str(instance.get("error_message") or "").strip()
            if reason:
                detail += f": {reason[:500]}"
            await _send_error(
                websocket,
                detail,
                4003,
            )
            await websocket.close(code=4003)
            _conn_errors.labels(reason="not_running").inc()  # type: ignore[attr-defined]
            return

        status_poll_max = 90
        status_poll_sec = 2.0
        if instance.get("status") in startup_statuses:
            # Budget: 30 min (600 polls × 3s) for large image pulls (e.g. 20GB
            # pytorch). Workers advance queued→assigned→starting→running; if we
            # reach 30 min total without running, we drop. The reaper will also
            # clean up stale jobs on its cadence.
            status_poll_max = 600
            status_poll_sec = 3.0
            prev_status = str(instance.get("status") or "pending")
            for s_attempt in range(status_poll_max):
                if s_attempt % 10 == 0:
                    await asyncio.to_thread(_refresh_terminal_session_slot, user, session_slot)
                await _send_status(
                    websocket,
                    f"{prev_status.capitalize()}… ({s_attempt + 1})",
                    retry=True,
                )
                await asyncio.sleep(status_poll_sec)
                instance = await _load_instance()
                try:
                    current_user = await asyncio.to_thread(refresh_stream_principal, user)
                    _check_terminal_access(current_user, instance, instance_id=instance_id)
                except Exception:
                    await _send_error(websocket, "Terminal authorization ended", 4003)
                    await websocket.close(code=4003)
                    return
                if not instance:
                    await _send_error(websocket, "Instance disappeared", 4004)
                    await websocket.close(code=4004)
                    return
                cur = instance.get("status", "")
                if cur != prev_status:
                    prev_status = cur
                if cur == "running":
                    break
                if cur not in startup_statuses:
                    reason = str(instance.get("error_message") or "").strip()
                    detail = f"Instance {cur or 'unavailable'} during startup"
                    if reason:
                        detail += f": {reason[:500]}"
                    await _send_error(websocket, detail, 4003)
                    await websocket.close(code=4003)
                    return
            else:
                await _send_error(
                    websocket,
                    "Instance did not reach running state in time — please retry",
                    4410,
                )
                await websocket.close(code=4410)
                return

        try:
            attempt_target = await asyncio.to_thread(
                require_terminal_attempt, instance, instance_id
            )
        except HTTPException as exc:
            await _send_error(websocket, str(exc.detail), 4003)
            await websocket.close(code=4003)
            _conn_errors.labels(reason="no_running_attempt").inc()  # type: ignore[attr-defined]
            return
        host_id = attempt_target.host_id or ""
        container_candidates = _container_candidates_for_attempt(attempt_target)
        if not container_candidates:
            await _send_error(websocket, "Invalid container reference", 4003)
            await websocket.close(code=4003)
            _conn_errors.labels(reason="invalid_container_ref").inc()  # type: ignore[attr-defined]
            return
        container_ref = container_candidates[0]

        host_rec: dict | None = None
        host_ip = str(instance.get("host_ip") or "").strip()
        if host_id:
            hosts = await asyncio.to_thread(list_hosts, False)
            hmap = {h["host_id"]: h for h in hosts}
            host_rec = hmap.get(host_id)
        if not host_ip and host_rec:
            host_ip = str(host_rec.get("ip", "") if host_rec else "").strip()

        if host_ip and not _HOST_IP_RE.fullmatch(host_ip):
            await _send_error(websocket, "Invalid host address", 4003)
            await websocket.close(code=4003)
            return

        shell = str(instance.get("shell") or "/bin/bash").strip()
        if not _shell_path_allowed(shell):
            await _send_error(websocket, "Unsupported shell path", 4003)
            await websocket.close(code=4003)
            _conn_errors.labels(reason="invalid_shell").inc()  # type: ignore[attr-defined]
            return

        is_remote = bool(host_ip) and host_ip not in ("127.0.0.1", "localhost", "0.0.0.0")
        ssh_user = _resolve_host_ssh_user(host_rec)
        if is_remote and not ssh_user:
            await _send_error(websocket, "Invalid host SSH user", 4003)
            await websocket.close(code=4003)
            _conn_errors.labels(reason="invalid_ssh_user").inc()  # type: ignore[attr-defined]
            return

        loop = asyncio.get_running_loop()
        if is_remote:
            try:
                _ensure_remote_host_key_pinned(host_ip)
            except DockerException as exc:
                await _send_error(websocket, str(exc), 4003)
                await websocket.close(code=4003)
                _conn_errors.labels(reason="ssh_host_key_unpinned").inc()  # type: ignore[attr-defined]
                return

        async def _docker_call(callable_obj, timeout_sec: float):
            return await asyncio.wait_for(
                loop.run_in_executor(None, callable_obj),
                timeout=timeout_sec,
            )

        # Fast-fail if the remote host is unreachable (avoids 30 s Docker timeout).
        # Delegates to the module-level _verify_host_reachable helper so tests
        # can monkeypatch it without needing an actual listener on tcp/22.
        if is_remote:
            _reach_ok, _probe_reason = await _verify_host_reachable(host_ip)
            if not _reach_ok:
                log.warning(
                    "TERMINAL host %s unreachable via tcp/22 (reason=%s) host_id=%s",
                    host_ip,
                    _probe_reason,
                    host_id,
                )
                cast(Any, _host_probe_failure_total).labels(
                    host_id=host_id or "unknown",
                    reason=_probe_reason,
                ).inc()
                await _send_error(
                    websocket,
                    f"GPU host {host_ip} is not accepting SSH connections "
                    f"(tcp/22 {_probe_reason}). If you just launched the instance, "
                    "retry in ~30 s; otherwise the host may be offline.",
                    4410,
                )
                await websocket.close(code=4410)
                _conn_errors.labels(reason="host_unreachable").inc()  # type: ignore[attr-defined]
                return

        # Attempt to attach to the container. First call is immediate — if the
        # docker daemon is reachable and the container is present we proceed
        # right away (no artificial 2 s delay). We only keep polling while the
        # container is genuinely not yet created; any non-NotFound error
        # (ssh/paramiko/timeout/auth) surfaces immediately with the real reason.
        attach_deadline = time.monotonic() + _CONTAINER_POLL_BUDGET_SEC
        attempt = 0
        last_probe_error: str | None = None
        while True:
            attempt += 1
            found_ref: str | None = None
            unreachable_error: str | None = None
            for candidate in container_candidates:
                probe_result = await loop.run_in_executor(
                    None,
                    _container_probe,
                    candidate,
                    host_ip if is_remote else None,
                    ssh_user,
                )
                if probe_result["found"]:
                    found_ref = candidate
                    break
                last_probe_error = probe_result.get("error")
                if probe_result.get("reason") == "unreachable":
                    unreachable_error = last_probe_error
                    break
            if found_ref:
                container_ref = found_ref
                break
            if unreachable_error:
                await _send_error(
                    websocket,
                    f"Cannot reach docker daemon on host: {unreachable_error}",
                    4410,
                )
                await websocket.close(code=4410)
                _conn_errors.labels(reason="docker_unreachable").inc()  # type: ignore[attr-defined]
                return
            if time.monotonic() >= attach_deadline:
                tried = ", ".join(container_candidates)
                await _send_error(
                    websocket,
                    f"Container not found (tried: {tried}) within "
                    f"{_CONTAINER_POLL_BUDGET_SEC:.0f} s — the instance may have "
                    "failed to start. Check the instance logs for details.",
                    4410,
                )
                await websocket.close(code=4410)
                _conn_errors.labels(reason="container_not_found").inc()  # type: ignore[attr-defined]
                return
            await _send_status(
                websocket,
                f"Waiting for container ({container_ref})…",
                retry=True,
            )
            await asyncio.sleep(_CONTAINER_POLL_INTERVAL_SEC)

        has_tmux = await loop.run_in_executor(
            None,
            _tmux_available,
            container_ref,
            host_ip if is_remote else None,
            ssh_user,
        )

        tmux_session = f"xcl-{instance_id}"
        exec_socket = None
        docker_cl = None
        exec_id = None
        raw_sock = None

        try:
            docker_cl = await _docker_call(
                lambda: _docker_client(host_ip if is_remote else None, ssh_user=ssh_user),
                _DOCKER_CLIENT_TIMEOUT_SEC,
            )
            container = await _docker_call(
                lambda: docker_cl.containers.get(container_ref),
                _DOCKER_CONTAINER_GET_TIMEOUT_SEC,
            )
            if not _container_identity_matches(
                container,
                instance_id=instance_id,
                expected_name=container_ref,
                expected_container_id=str(instance.get("container_id", "") or ""),
            ):
                raise DockerException(
                    "Resolved container identity does not match the instance record"
                )

            env_vars = {"TERM": "xterm-256color", "PS1": "\\u@xcelsior:\\w\\$ "}
            if initial_size is not None:
                # The agent's login profile (2.4.1+) picks the banner that fits
                # this width; the PTY may still read 0x0 when it runs.
                env_vars["XCELSIOR_TERM_COLS"] = str(initial_size[0])
            if has_tmux:
                env_vars["TMUX_SESSION"] = tmux_session
                exec_cmd = ["tmux", "new-session", "-A", "-s", tmux_session, shell]
            elif shell.endswith("bash") or shell == "bash":
                exec_cmd = [
                    shell,
                    "-lc",
                    "cd /workspace 2>/dev/null || cd ~; "
                    'export PATH="/opt/xcelsior/bin:$PATH"; '
                    "exec bash -l",
                ]
            else:
                exec_cmd = [shell]

            exec_id = await _docker_call(
                lambda: docker_cl.api.exec_create(
                    container.id,
                    exec_cmd,
                    stdin=True,
                    tty=True,
                    environment=env_vars,
                )["Id"],
                _DOCKER_EXEC_CREATE_TIMEOUT_SEC,
            )
            exec_socket = await _docker_call(
                lambda: docker_cl.api.exec_start(
                    exec_id,
                    socket=True,
                    tty=True,
                ),
                _DOCKER_EXEC_START_TIMEOUT_SEC,
            )
        except (asyncio.TimeoutError, NotFound, APIError, DockerException, OSError) as exc:
            error_detail = _remote_docker_error_detail(
                exc,
                host_ip if is_remote else None,
                ssh_user,
            )
            # Pooled remote clients: evict so the next session rebuilds the SSH
            # tunnel. Local clients: close outright.
            if docker_cl is not None:
                if is_remote:
                    cache_key = _docker_client_cache_key(host_ip, ssh_user)
                    if cache_key is not None:
                        _evict_docker_client(cache_key)
                else:
                    try:
                        docker_cl.close()
                    except Exception:
                        pass
            log.warning(
                "TERMINAL spawn failed instance=%s host=%s container=%s: %s",
                instance_id,
                host_ip if is_remote else "local",
                container_ref,
                error_detail,
            )
            await _send_error(websocket, f"Failed to spawn terminal: {error_detail}", 4500)
            await websocket.close(code=4500)
            _conn_errors.labels(reason="spawn_failed").inc()  # type: ignore[attr-defined]
            return

        # docker-py's exec_start(socket=True) returns different types depending
        # on transport:
        #   - HTTP(S)/TCP: SocketIO wrapper with ._sock -> real socket.socket
        #   - SSH (paramiko): a paramiko.Channel directly (no ._sock attr)
        #   - Unix/npipe: the raw socket itself
        # Build a uniform async recv/sendall pair so downstream code doesn't
        # care which transport we're on. (Previously we assumed ._sock always
        # existed, which crashed every remote SSH terminal with AttributeError.)
        _paramiko_channel_cls = None
        try:
            import paramiko as _paramiko  # local import: only needed here

            _paramiko_channel_cls = _paramiko.Channel
        except Exception:
            _paramiko_channel_cls = None

        _is_paramiko_chan = _paramiko_channel_cls is not None and isinstance(
            exec_socket, _paramiko_channel_cls
        )
        if _is_paramiko_chan:
            raw_sock = exec_socket  # keep non-None so cleanup paths still run
        else:
            raw_sock = cast(Any, getattr(exec_socket, "_sock", exec_socket))
            try:
                raw_sock.setblocking(False)
            except (OSError, AttributeError):
                pass
            # TCP keepalive so long-idle sessions don't silently die behind NAT.
            try:
                raw_sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                if hasattr(socket, "TCP_KEEPIDLE"):
                    raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 30)
                if hasattr(socket, "TCP_KEEPINTVL"):
                    raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10)
                if hasattr(socket, "TCP_KEEPCNT"):
                    raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 6)
            except (OSError, AttributeError):
                pass

        async def _exec_recv(n: int) -> bytes:
            """Read up to n bytes from the exec PTY, uniform across transports."""
            if _is_paramiko_chan:
                # paramiko Channel.recv is blocking; run in executor so we don't
                # block the event loop. EOF returns b"".
                return await loop.run_in_executor(None, exec_socket.recv, n)
            return await loop.sock_recv(cast(Any, raw_sock), n)

        async def _exec_sendall(data: bytes) -> None:
            """Write all bytes to the exec PTY, uniform across transports."""
            if not data:
                return
            if _is_paramiko_chan:

                def _send_blocking() -> None:
                    remaining = memoryview(data)
                    while remaining:
                        sent = exec_socket.send(cast(Any, remaining))
                        if sent <= 0:
                            raise ConnectionError("paramiko channel closed")
                        remaining = remaining[sent:]

                await loop.run_in_executor(None, _send_blocking)
            else:
                await loop.sock_sendall(cast(Any, raw_sock), data)

        # Seed the PTY so bash has a WINSIZE before it renders PS1: the size
        # the browser connected with, else 80x24 until its first resize frame.
        seed_cols, seed_rows = initial_size or (80, 24)
        try:
            await _docker_call(
                lambda: docker_cl.api.exec_resize(exec_id, height=seed_rows, width=seed_cols),
                _DOCKER_EXEC_CREATE_TIMEOUT_SEC,
            )
        except (asyncio.TimeoutError, APIError, DockerException, OSError, Exception):
            pass
        # Force an immediate prompt render so the user sees PS1 right away
        # instead of a blank screen (root cause of "no initial $ prompt").
        try:
            await _exec_sendall(b"\r")
        except (OSError, ConnectionError):
            pass

        log.info(
            "terminal.session.open user=%s ip=%s instance=%s container=%s tmux=%s remote=%s",
            user.get("email", "?"),
            client_ip,
            instance_id,
            container_ref,
            has_tmux,
            is_remote,
        )
        _active_sessions.inc()  # type: ignore[attr-defined]
        _sessions_opened.inc()  # type: ignore[attr-defined]
        session_opened = True
        append_user_audit_event(
            "user.terminal.session_started",
            "job",
            instance_id,
            user,
            data={
                "container_ref": container_ref,
                "remote": is_remote,
                "tmux": has_tmux,
            },
        )

        session_start = time.monotonic()
        # Per-session byte tallies (module-level counters are cumulative across
        # all sessions; these feed the structured session_close log so we can
        # correlate duration with traffic volume in a single log line).
        try:
            current_user = await asyncio.to_thread(refresh_stream_principal, user)
            current_instance = await _load_instance()
            _check_terminal_access(current_user, current_instance, instance_id=instance_id)
        except Exception:
            await _send_error(websocket, "Terminal authorization ended", 4003)
            await websocket.close(code=4003)
            return

        session_bytes = {"rx": 0, "tx": 0}
        last_input_ts = time.monotonic()
        closed = False
        idle_warned = False
        bytes_this_second = 0
        rate_window_start = time.monotonic()
        malformed_control_frames = 0

        await _send_status(
            websocket,
            f"Connected to {instance.get('name', instance_id)}",
            retry=False,
        )

        def _resize_exec(cols: int, rows: int) -> None:
            try:
                docker_cl.api.exec_resize(exec_id, height=rows, width=cols)
            except (APIError, DockerException, OSError):
                pass

        async def _stdout_relay() -> None:
            nonlocal closed, bytes_this_second, idle_warned, rate_window_start

            while not closed:
                session_age = time.monotonic() - session_start
                if session_age >= _MAX_SESSION_LIFETIME_SEC:
                    await _send_error(websocket, "Session reached maximum lifetime", 4408)
                    _disconnections.labels(cause="max_lifetime").inc()  # type: ignore[attr-defined]
                    closed = True
                    break

                idle_time = time.monotonic() - last_input_ts
                if idle_time >= _SESSION_TIMEOUT_SEC:
                    await _send_error(websocket, "Session timed out due to inactivity", 4408)
                    _disconnections.labels(cause="idle_timeout").inc()  # type: ignore[attr-defined]
                    closed = True
                    break

                if not idle_warned and idle_time >= _IDLE_WARN_THRESHOLD_SEC:
                    idle_warned = True
                    await _send_status(websocket, "Session closing in 5 min due to inactivity")

                try:
                    chunk = await asyncio.wait_for(
                        _exec_recv(_EXEC_READ_CHUNK),
                        timeout=_EXEC_READ_TIMEOUT_SEC,
                    )
                except asyncio.TimeoutError:
                    continue
                except (OSError, ConnectionError):
                    _disconnections.labels(cause="process_exit").inc()  # type: ignore[attr-defined]
                    break

                if not chunk:
                    _disconnections.labels(cause="eof").inc()  # type: ignore[attr-defined]
                    break

                now = time.monotonic()
                if now - rate_window_start >= 1.0:
                    bytes_this_second = 0
                    rate_window_start = now
                bytes_this_second += len(chunk)
                if bytes_this_second > _RATE_LIMIT_BYTES_PER_SEC:
                    await asyncio.sleep(0.05)

                try:
                    await websocket.send_bytes(chunk)
                    _bytes_sent.inc(len(chunk))  # type: ignore[attr-defined]
                    session_bytes["tx"] += len(chunk)
                except (WebSocketDisconnect, RuntimeError):
                    _disconnections.labels(cause="client_disconnect").inc()  # type: ignore[attr-defined]
                    closed = True
                    break

        async def _stdin_relay() -> None:
            nonlocal closed, idle_warned, last_input_ts, malformed_control_frames

            while not closed:
                session_age = time.monotonic() - session_start
                if session_age >= _MAX_SESSION_LIFETIME_SEC:
                    await _send_error(websocket, "Session reached maximum lifetime", 4408)
                    _disconnections.labels(cause="max_lifetime").inc()  # type: ignore[attr-defined]
                    closed = True
                    break

                if time.monotonic() - last_input_ts > _SESSION_TIMEOUT_SEC:
                    await _send_error(websocket, "Session timed out due to inactivity", 4408)
                    _disconnections.labels(cause="idle_timeout").inc()  # type: ignore[attr-defined]
                    closed = True
                    break

                try:
                    raw = await asyncio.wait_for(
                        websocket.receive(),
                        timeout=_STDIN_RECV_TIMEOUT_SEC,
                    )
                except asyncio.TimeoutError:
                    try:
                        await websocket.send_json({"type": "pong", "ts": time.time()})
                    except (WebSocketDisconnect, RuntimeError):
                        _disconnections.labels(cause="client_disconnect").inc()  # type: ignore[attr-defined]
                        closed = True
                    continue
                except WebSocketDisconnect:
                    _disconnections.labels(cause="client_disconnect").inc()  # type: ignore[attr-defined]
                    closed = True
                    break

                if raw.get("type") == "websocket.disconnect":
                    _disconnections.labels(cause="client_disconnect").inc()  # type: ignore[attr-defined]
                    closed = True
                    break

                if raw.get("type") != "websocket.receive":
                    continue

                payload_bytes: Optional[bytes] = raw.get("bytes")
                if payload_bytes is not None:
                    if _frame_size_exceeded(payload_bytes):
                        await _send_error(websocket, "Input frame too large", 1009)
                        await websocket.close(code=1009)
                        _conn_errors.labels(reason="frame_too_large").inc()  # type: ignore[attr-defined]
                        closed = True
                        break
                    if payload_bytes:
                        try:
                            await _exec_sendall(payload_bytes)
                            _bytes_recv.inc(len(payload_bytes))  # type: ignore[attr-defined]
                            session_bytes["rx"] += len(payload_bytes)
                            last_input_ts = time.monotonic()
                            idle_warned = False
                        except (OSError, ConnectionError):
                            closed = True
                    continue

                payload_text: Optional[str] = raw.get("text")
                if payload_text is None:
                    continue
                if _frame_size_exceeded(payload_text):
                    await _send_error(websocket, "Input frame too large", 1009)
                    await websocket.close(code=1009)
                    _conn_errors.labels(reason="frame_too_large").inc()  # type: ignore[attr-defined]
                    closed = True
                    break
                if not payload_text:
                    continue

                try:
                    msg: dict = json.loads(payload_text)
                except (json.JSONDecodeError, ValueError):
                    malformed_control_frames += 1
                    if malformed_control_frames >= _MAX_MALFORMED_CONTROL_FRAMES:
                        await _send_error(websocket, "Too many malformed control frames", 1008)
                        await websocket.close(code=1008)
                        _conn_errors.labels(reason="malformed_control_frames").inc()  # type: ignore[attr-defined]
                        closed = True
                        break
                    continue

                if not isinstance(msg, dict):
                    malformed_control_frames += 1
                    if malformed_control_frames >= _MAX_MALFORMED_CONTROL_FRAMES:
                        await _send_error(websocket, "Too many malformed control frames", 1008)
                        await websocket.close(code=1008)
                        _conn_errors.labels(reason="malformed_control_frames").inc()  # type: ignore[attr-defined]
                        closed = True
                        break
                    continue

                msg_type = msg.get("type", "")
                if msg_type == "input":
                    data = msg.get("data", "")
                    if not isinstance(data, str):
                        malformed_control_frames += 1
                        if malformed_control_frames >= _MAX_MALFORMED_CONTROL_FRAMES:
                            await _send_error(websocket, "Too many malformed control frames", 1008)
                            await websocket.close(code=1008)
                            _conn_errors.labels(reason="malformed_control_frames").inc()  # type: ignore[attr-defined]
                            closed = True
                            break
                        continue
                    if _frame_size_exceeded(data):
                        await _send_error(websocket, "Input frame too large", 1009)
                        await websocket.close(code=1009)
                        _conn_errors.labels(reason="frame_too_large").inc()  # type: ignore[attr-defined]
                        closed = True
                        break
                    malformed_control_frames = 0
                    if data:
                        try:
                            encoded = data.encode("utf-8")
                            await _exec_sendall(encoded)
                            _bytes_recv.inc(len(encoded))  # type: ignore[attr-defined]
                            session_bytes["rx"] += len(encoded)
                            last_input_ts = time.monotonic()
                            idle_warned = False
                        except (OSError, ConnectionError):
                            closed = True

                elif msg_type == "resize":
                    try:
                        cols = min(_MAX_RESIZE_COLS, max(1, int(msg.get("cols", 80))))
                        rows = min(_MAX_RESIZE_ROWS, max(1, int(msg.get("rows", 24))))
                        malformed_control_frames = 0
                        await loop.run_in_executor(None, _resize_exec, cols, rows)
                    except (TypeError, ValueError):
                        malformed_control_frames += 1
                        if malformed_control_frames >= _MAX_MALFORMED_CONTROL_FRAMES:
                            await _send_error(websocket, "Too many malformed control frames", 1008)
                            await websocket.close(code=1008)
                            _conn_errors.labels(reason="malformed_control_frames").inc()  # type: ignore[attr-defined]
                            closed = True
                            break

                elif msg_type == "ping":
                    try:
                        malformed_control_frames = 0
                        await websocket.send_json({"type": "pong", "ts": time.time()})
                    except (WebSocketDisconnect, RuntimeError):
                        closed = True
                else:
                    malformed_control_frames += 1
                    if malformed_control_frames >= _MAX_MALFORMED_CONTROL_FRAMES:
                        await _send_error(websocket, "Too many malformed control frames", 1008)
                        await websocket.close(code=1008)
                        _conn_errors.labels(reason="malformed_control_frames").inc()  # type: ignore[attr-defined]
                        closed = True
                        break

        async def _session_slot_keepalive() -> None:
            if (
                not _session_slot_is_shared(session_slot)
                or _TERMINAL_SESSION_LEASE_REFRESH_SEC <= 0
            ):
                return
            while not closed:
                await asyncio.sleep(_TERMINAL_SESSION_LEASE_REFRESH_SEC)
                if closed:
                    break
                await loop.run_in_executor(
                    None,
                    _refresh_terminal_session_slot,
                    user,
                    session_slot,
                )

        exit_code = 0
        keepalive_task = None
        relay_tasks = []
        cancelled = False
        try:
            if _session_slot_is_shared(session_slot) and _TERMINAL_SESSION_LEASE_REFRESH_SEC > 0:
                keepalive_task = asyncio.ensure_future(_session_slot_keepalive())
            relay_tasks.append(asyncio.ensure_future(_stdout_relay()))
            relay_tasks.append(asyncio.ensure_future(_stdin_relay()))
            relay_tasks.append(
                asyncio.ensure_future(
                    watch_job_authorization(websocket, user, instance_id, terminal=True)
                )
            )
            await asyncio.wait(
                relay_tasks,
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            # A disconnect may cancel the ASGI task while relays are stopping,
            # and so does a server shutdown (a deploy). Finish owned resource
            # cleanup before returning the closed session.
            cancelled = True
        finally:
            closed = True
            with anyio.CancelScope(shield=True):
                owned_tasks = relay_tasks + ([keepalive_task] if keepalive_task is not None else [])
                for task in owned_tasks:
                    task.cancel()
                await asyncio.gather(*owned_tasks, return_exceptions=True)

                if not has_tmux and docker_cl is not None and exec_id is not None:
                    try:
                        inspect = await asyncio.wait_for(
                            loop.run_in_executor(None, docker_cl.api.exec_inspect, exec_id),
                            timeout=_EXEC_INSPECT_TIMEOUT_SEC,
                        )
                        exit_code = inspect.get("ExitCode") or 0
                    except (asyncio.TimeoutError, APIError, DockerException, OSError, Exception):
                        pass

                if has_tmux and raw_sock is not None:
                    try:
                        await _exec_sendall(b"\x02d")
                        await asyncio.sleep(0.1)
                    except (OSError, ConnectionError, NameError):
                        pass

                if exec_socket is not None:
                    try:
                        exec_socket.close()
                    except Exception:
                        pass

                # Pool-aware cleanup: remote clients stay in the pool (keep SSH
                # tunnel alive for subsequent sessions). Local clients close.
                if docker_cl is not None and not is_remote:
                    try:
                        docker_cl.close()
                    except Exception:
                        pass

                if session_opened:
                    _active_sessions.dec()  # type: ignore[attr-defined]
                    _duration = time.monotonic() - session_start
                    try:
                        _session_duration.observe(_duration)  # type: ignore[attr-defined]
                    except Exception:
                        pass
                    log.info(
                        "terminal.session.close user=%s ip=%s instance=%s "
                        "duration=%.1fs rx=%d tx=%d exit_code=%s remote=%s tmux=%s",
                        user.get("email", "?"),
                        client_ip,
                        instance_id,
                        _duration,
                        session_bytes["rx"],
                        session_bytes["tx"],
                        exit_code,
                        is_remote,
                        has_tmux,
                    )
                    append_user_audit_event(
                        "user.terminal.session_ended",
                        "job",
                        instance_id,
                        user,
                        data={
                            "duration_sec": round(_duration, 1),
                            "rx_bytes": session_bytes["rx"],
                            "tx_bytes": session_bytes["tx"],
                            "exit_code": exit_code,
                            "container_ref": container_ref,
                        },
                    )

            try:
                if cancelled:
                    # The shell did not exit: this server is going away. 1012
                    # (service restart) tells a browser that is still there to
                    # reconnect, where "exit" plus 1000 made it give up and
                    # look stopped.
                    await websocket.close(code=1012, reason="Server restarting; reconnecting")
                else:
                    await websocket.send_json({"type": "exit", "code": exit_code})
                    await websocket.close()
            except (Exception, asyncio.CancelledError):
                pass
    finally:
        _release_terminal_session_slot(user, session_slot)
