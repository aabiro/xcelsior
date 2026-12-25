# Xcelsior Persistent Volume Management
# NFS-based persistent storage that can be attached to GPU instances.
#
# Per REPORT_XCELSIOR_TECHNICAL_FINAL.md:
# - Create/delete volumes per user
# - Attach/detach to running instances
# - Encrypted at rest (LUKS or provider-managed)
# - Region-aware (same-region for performance)
# - Mount as /workspace by default

import base64
import logging
import os
import re
import shlex
import subprocess
import time
import uuid
from contextlib import contextmanager
from typing import Optional

log = logging.getLogger("xcelsior.volumes")


def storage_rate_micros(conn=None) -> int:
    """What a volume costs per GB-month, in micros: the pricing config in force.

    ``pricing_configs.volume_storage_rate_micros`` (migration 224), read
    through ``price_book.billing_terms_in_force``, so a new config changes
    every quote and the billing at the next publish.
    """
    from price_book import billing_terms_in_force

    return billing_terms_in_force(conn).volume_storage_rate_micros


def storage_rate_over(conn, start: float, end: float) -> tuple[int, float]:
    """``(rate, until)``: the GB-month rate in force at ``start``, in micros, and the
    first moment before ``end`` a publish changed it, else ``end``
    (``price_book.rate_over``), so a span is never billed at a later rate."""
    from price_book import rate_over

    rate, _book, until = rate_over(conn, start, end, lambda s: s.volume_storage_rate_micros)
    return rate, until


MAX_VOLUME_SIZE_GB = int(os.environ.get("XCELSIOR_MAX_VOLUME_GB", "2000"))
MAX_TOTAL_STORAGE_GB = int(os.environ.get("XCELSIOR_MAX_TOTAL_STORAGE_GB", "2000"))
MAX_VOLUMES_PER_OWNER = int(os.environ.get("XCELSIOR_MAX_VOLUMES_PER_OWNER", "50"))

# Model-weight caches the platform provisions for serverless presets
# (serverless/cache.py). The user never asked for one, so it does not count
# against their own volume quota: a single 50 GB cache was leaving a 100 GB
# account with "0GB available" before it had created anything. Bounded anyway:
# one per (model, revision, region). The prefix is reserved, so a user cannot
# name a volume this way to slip past the quota.
PLATFORM_CACHE_PREFIX = "slvr-cache-"
MANAGED_VOLUME_HOST_DIR = "/mnt/xcelsior-volumes"
DEFAULT_MOUNT_PATH = "/workspace"
HOT_MOUNT_POLL_TIMEOUT_SEC = int(os.environ.get("XCELSIOR_HOT_MOUNT_TIMEOUT_SEC", "45"))
NFS_SERVER = os.environ.get("XCELSIOR_NFS_SERVER", "")

# A volume is mounted into a live container. `running` is the only status
# that has one; queued, starting and stopped instances are refused.
ATTACHABLE_INSTANCE_STATUSES = frozenset({"running"})
# SSH target for provision/destroy (may differ from mount server when API colocates NFS).
NFS_SSH_HOST = os.environ.get("XCELSIOR_NFS_SSH_HOST", "") or NFS_SERVER
NFS_SSH_USER = os.environ.get("XCELSIOR_NFS_SSH_USER", "") or os.environ.get(
    "XCELSIOR_SSH_USER", "aaryn"
)
# When NFS is colocated in Docker, LUKS must run on the host (dm_mod) via SSH loopback.
NFS_LUKS_SSH_HOST = os.environ.get("XCELSIOR_NFS_LUKS_SSH_HOST", "127.0.0.1")
NFS_LUKS_SSH_USER = (
    os.environ.get("XCELSIOR_NFS_LUKS_SSH_USER", "")
    or os.environ.get("XCELSIOR_NFS_SSH_USER", "")
    or os.environ.get("XCELSIOR_SSH_USER", "aaryn")
)
NFS_EXPORT_BASE = os.environ.get("XCELSIOR_NFS_EXPORT_BASE", "/exports/volumes")
# Optional remote command wrapper (legacy Mac appliance only; empty on VPS).
NFS_SSH_CMD_WRAP = os.environ.get("XCELSIOR_NFS_SSH_CMD_WRAP", "").strip()

_LOCAL_NFS_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# Canonical NFS mount options — used by volumes.py, scheduler.py, worker_agent.py.
# hard: I/O blocks-and-retries on NFS server reboot (never silently fails).
#   Required for data durability on GPU checkpoints / training state.
# timeo=600: 60-second initial RPC timeout (in deciseconds); retrans=3: 3 retries.
# rsize/wsize=1M: large buffers for GPU checkpoint throughput.
# _netdev: wait for network before mounting at boot.
# Legacy Mac Ganesha: nfsvers=4.0,port=12049 — VPS uses kernel NFS defaults.
_DEFAULT_NFS_MOUNT_OPTS = (
    "hard,timeo=600,retrans=3,rsize=1048576,wsize=1048576,noatime,nosuid,nodev,_netdev,tcp"
)
NFS_MOUNT_OPTS = (
    os.environ.get("XCELSIOR_NFS_MOUNT_OPTS", _DEFAULT_NFS_MOUNT_OPTS).strip()
    or _DEFAULT_NFS_MOUNT_OPTS
)


def nfs_mount_fstype() -> str:
    """Return ``mount -t`` filesystem type for the configured NFS_MOUNT_OPTS."""
    return "nfs4" if "nfsvers=4" in NFS_MOUNT_OPTS else "nfs"


class VolumeEngine:
    """Manages persistent volumes and their attachments to instances.

    Volumes are NFS-backed directories exported from a central storage server.
    On attach, the volume is NFS-mounted on the instance's host.
    On detach, it is unmounted.
    On create, the directory and NFS export are provisioned on the storage server.
    On delete, the export is removed and data destroyed.
    """

    @contextmanager
    def _conn(self):
        from db import _get_pg_pool
        from psycopg.rows import dict_row

        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def _nfs_is_local_host(self, ip: str) -> bool:
        return ip.strip().lower() in _LOCAL_NFS_HOSTS

    def _nfs_runs_privileged_local(self, ip: str) -> bool:
        """True when LUKS/mount commands run locally as root (no sudo wrapper)."""
        return self._nfs_is_local_host(ip) and NFS_SSH_USER == "root"

    def _runs_privileged_remotely(self, ip: str, *, user: str | None = None) -> bool:
        """True when remote commands already run as root (colocated or docker wrap)."""
        ssh_user = user or NFS_SSH_USER
        if self._nfs_is_local_host(ip) and ssh_user == "root":
            return True
        # Mac NFS appliance: xcelsior-nfs-exec → docker exec as root.
        if NFS_SSH_CMD_WRAP and ip == NFS_SSH_HOST:
            return True
        return False

    def _privileged(self, ip: str, cmd: str, *, user: str | None = None) -> str:
        """Prefix privileged commands with sudo unless already running as root."""
        stripped = cmd.strip()
        if stripped.startswith("sudo "):
            stripped = stripped[5:]
        if self._runs_privileged_remotely(ip, user=user):
            return stripped
        return f"sudo {stripped}"

    @staticmethod
    def _in_docker() -> bool:
        return os.path.exists("/.dockerenv") or os.environ.get(
            "XCELSIOR_IN_DOCKER", ""
        ).lower() in ("1", "true", "yes")

    def _luks_ssh_host(self) -> str:
        """SSH target for LUKS ops — Docker gateway when API/NFS are colocated."""
        if self._nfs_is_local_host(NFS_SSH_HOST):
            configured = (NFS_LUKS_SSH_HOST or "").strip()
            # 127.0.0.1 inside a container is the container, not the VPS host.
            if self._in_docker() and configured.lower() in _LOCAL_NFS_HOSTS:
                return os.environ.get("XCELSIOR_NFS_LUKS_DOCKER_GATEWAY", "172.17.0.1")
            return configured or NFS_LUKS_SSH_HOST
        return NFS_SSH_HOST

    def _luks_ssh_user(self) -> str:
        if self._nfs_is_local_host(NFS_SSH_HOST):
            return NFS_LUKS_SSH_USER
        return NFS_SSH_USER

    def _luks_force_ssh(self) -> bool:
        """LUKS needs the host kernel (device-mapper).

        Phase 10: production API/bg-worker never mount ``/exports`` and must
        not run cryptsetup in-process. Default privilege mode is ``host_ssh``
        (always force SSH). Only the optional volume-provisioner profile sets
        ``XCELSIOR_VOLUME_PRIVILEGE=local`` when it has the export mount.
        """
        mode = (os.environ.get("XCELSIOR_VOLUME_PRIVILEGE") or "host_ssh").strip().lower()
        if mode in ("host_ssh", "ssh", "remote"):
            return True
        if mode == "local":
            # Explicit local provisioner: only when export base is present.
            return not os.path.isdir(NFS_EXPORT_BASE)
        # Unknown mode → fail closed toward SSH (never invent local privilege).
        if not self._nfs_is_local_host(NFS_SSH_HOST):
            return True
        if self._in_docker():
            return True
        return not os.path.isdir(NFS_EXPORT_BASE)

    def _nfs_ssh_user(self, ip: str) -> str:
        return NFS_SSH_USER if self._nfs_is_local_host(ip) or ip == NFS_SSH_HOST else NFS_SSH_USER

    def _local_exec(
        self, cmd: str, *, timeout: int = 30, stdin_data: bytes | None = None
    ) -> tuple[int, str, str]:
        try:
            result = subprocess.run(
                cmd,
                shell=True,
                input=stdin_data,
                capture_output=True,
                timeout=timeout,
            )
            return (
                result.returncode,
                (result.stdout or b"").decode(errors="replace"),
                (result.stderr or b"").decode(errors="replace"),
            )
        except subprocess.TimeoutExpired:
            return 255, "", "timeout"
        except Exception as exc:
            return 255, "", str(exc)

    @staticmethod
    def _ssh_identity_args() -> list[str]:
        """Return `-i <key>` args only when the configured key file exists.

        In containers the key is mounted at SSH_KEY_PATH (e.g.
        /run/secrets/ssh_key); in local/dev environments that path is absent,
        so we omit `-i` and let SSH fall back to the agent / default keys
        instead of emitting a noisy 'Identity file not accessible' warning on
        every call.
        """
        from scheduler import SSH_KEY_PATH

        if SSH_KEY_PATH and os.path.exists(SSH_KEY_PATH):
            return ["-i", SSH_KEY_PATH]
        return []

    def _wrap_remote_cmd(self, cmd: str, ip: str) -> str:
        """Apply optional SSH command wrapper (e.g. docker exec on Mac NFS appliance).

        Only applied when targeting the NFS SSH host — worker GPU hosts must
        receive commands directly, not via the Mac ``xcelsior-nfs-exec`` wrap.
        """
        if not NFS_SSH_CMD_WRAP or ip != NFS_SSH_HOST:
            return cmd
        inner = cmd.replace("'", "'\\''")
        return f"{NFS_SSH_CMD_WRAP} '{inner}'"

    def _ssh_exec(
        self,
        ip: str,
        cmd: str,
        timeout: int = 30,
        *,
        user: str | None = None,
        force_ssh: bool = False,
    ) -> tuple[int, str, str]:
        """Execute a command on the NFS host via SSH (or locally when colocated)."""
        ssh_user = user or NFS_SSH_USER
        remote_cmd = self._wrap_remote_cmd(cmd, ip)
        if self._nfs_is_local_host(ip) and not force_ssh:
            return self._local_exec(cmd, timeout=timeout)

        full_cmd = [
            "ssh",
            *self._ssh_identity_args(),
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "PasswordAuthentication=no",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            f"{ssh_user}@{ip}",
            remote_cmd,
        ]
        try:
            result = subprocess.run(full_cmd, capture_output=True, text=True, timeout=timeout)
            return result.returncode, result.stdout.strip(), result.stderr.strip()
        except subprocess.TimeoutExpired:
            return 255, "", f"ssh timeout after {timeout}s"

    def _export_exec(self, cmd: str, *, timeout: int = 30) -> tuple[int, str, str]:
        """Run a command where the exports live, on the storage host.

        Production API and bg-worker containers never mount ``/exports``
        (Phase 10), so plain-directory volume work takes the same host-SSH path
        as LUKS and the readiness probe. Running it in-process made every
        unencrypted create, delete and snapshot fail against a missing path.
        """
        return self._ssh_exec_with_retry(
            self._luks_ssh_host(),
            cmd,
            timeout=timeout,
            user=self._luks_ssh_user(),
            force_ssh=self._luks_force_ssh(),
        )

    def _ssh_exec_with_retry(
        self,
        ip: str,
        cmd: str,
        *,
        max_retries: int = 3,
        timeout: int = 30,
        user: str | None = None,
        force_ssh: bool = False,
    ) -> tuple[int, str, str]:
        """SSH exec with exponential backoff on timeout / connection refused.

        Retries only on transient failures (timeout, connection refused rc=255).
        Non-zero exit from the remote command itself is NOT retried.
        """
        delays = [2, 4, 8]  # seconds between retries
        for attempt in range(max_retries):
            rc, out, err = self._ssh_exec(ip, cmd, timeout=timeout, user=user, force_ssh=force_ssh)
            # rc == 255 with specific stderr patterns = SSH-level failure (not remote cmd)
            ssh_transient = rc == 255 and (
                "timeout" in err.lower()
                or "connection refused" in err.lower()
                or "no route to host" in err.lower()
            )
            if rc != 255 or not ssh_transient:
                return rc, out, err
            if attempt < max_retries - 1:
                delay = delays[min(attempt, len(delays) - 1)]
                log.warning(
                    "SSH transient failure to %s (attempt %d/%d), retrying in %ds: %s",
                    ip,
                    attempt + 1,
                    max_retries,
                    delay,
                    err[:120],
                )
                time.sleep(delay)
        return rc, out, err  # last attempt's result

    # ── SSH with stdin (for piping LUKS keys) ──────────────────────────

    def _ssh_exec_with_stdin(
        self,
        ip: str,
        cmd: str,
        stdin_data: bytes,
        *,
        timeout: int = 60,
        user: str | None = None,
        force_ssh: bool = False,
    ) -> tuple[int, str, str]:
        """SSH exec that pipes stdin_data to the remote command.

        Used for LUKS operations where the key must be piped via stdin
        (never written to disk on the remote host).
        """
        ssh_user = user or NFS_SSH_USER
        remote_cmd = self._wrap_remote_cmd(cmd, ip)
        if self._nfs_is_local_host(ip) and not force_ssh:
            return self._local_exec(cmd, timeout=timeout, stdin_data=stdin_data)

        full_cmd = [
            "ssh",
            *self._ssh_identity_args(),
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            f"{ssh_user}@{ip}",
            remote_cmd,
        ]
        try:
            result = subprocess.run(
                full_cmd,
                input=stdin_data,
                capture_output=True,
                timeout=timeout,
            )
            return (
                result.returncode,
                result.stdout.decode(errors="replace").strip(),
                result.stderr.decode(errors="replace").strip(),
            )
        except subprocess.TimeoutExpired:
            log.warning("SSH+stdin command timed out after %ds to %s", timeout, ip)
            return 255, "", f"ssh timeout after {timeout}s"

    # ── Volume Encryption Key Management ─────────────────────────────
    # Keys are 256-bit random, Fernet-encrypted, stored in DB.
    # LUKS key material never touches disk on the NFS server — piped via stdin.

    @staticmethod
    def _generate_volume_key() -> bytes:
        """Generate a 256-bit random key for LUKS encryption."""
        return os.urandom(32)

    @staticmethod
    def _encrypt_key(raw_key: bytes) -> str:
        """Fernet-encrypt a raw LUKS key for DB storage."""
        from security import encrypt_secret

        return encrypt_secret(base64.b64encode(raw_key).decode())

    @staticmethod
    def _decrypt_key(ciphertext: str) -> bytes:
        """Recover raw LUKS key from Fernet ciphertext."""
        from security import decrypt_secret

        return base64.b64decode(decrypt_secret(ciphertext))

    def _store_key(self, conn, volume_id: str, raw_key: bytes) -> None:
        """Encrypt and store a LUKS key in the database."""
        ct = self._encrypt_key(raw_key)
        conn.execute(
            "UPDATE volumes SET key_ciphertext = %s WHERE volume_id = %s",
            (ct, volume_id),
        )

    def _retrieve_key(self, conn, volume_id: str) -> bytes | None:
        """Retrieve and decrypt the LUKS key for a volume. Returns None if no key."""
        row = conn.execute(
            "SELECT key_ciphertext FROM volumes WHERE volume_id = %s",
            (volume_id,),
        ).fetchone()
        if not row or not row["key_ciphertext"]:
            return None
        return self._decrypt_key(row["key_ciphertext"])

    def _destroy_key(self, conn, volume_id: str) -> None:
        """Destroy the stored encryption key (cryptographic erasure)."""
        conn.execute(
            "UPDATE volumes SET key_ciphertext = '' WHERE volume_id = %s",
            (volume_id,),
        )
        log.info("Volume %s: encryption key destroyed (cryptographic erasure)", volume_id)

    def _emit_event(
        self, event_type: str, volume_id: str, actor: str = "", data: dict | None = None
    ):
        """Best-effort emit a volume lifecycle event into the tamper-evident event store."""
        try:
            from events import Event, EventStore

            store = EventStore()
            store.append(
                Event(
                    event_type=event_type,
                    entity_type="volume",
                    entity_id=volume_id,
                    actor=f"user:{actor}" if actor else "system",
                    data=data or {},
                )
            )
        except Exception as e:
            log.warning("Failed to emit volume event %s for %s: %s", event_type, volume_id, e)

    # ── Volume State Machine ─────────────────────────────────────────
    #   provisioning ──→ available ──→ attached ──→ available
    #        │               │                          │
    #        ↓               ↓                          ↓
    #      error          deleting ──→ deleted        (detach)
    #        │               │
    #        ↓               ↓
    #   provisioning    available (rollback on NFS fail)
    #
    _VALID_TRANSITIONS: dict[str, set[str]] = {
        "provisioning": {"available", "error"},
        "available": {"attached", "deleting"},
        "attached": {"available"},
        "deleting": {"deleted", "available"},  # available = rollback if NFS delete fails
        "error": {"provisioning", "deleting"},  # user can retry or delete errored volumes
        # "deleted" is terminal — no outgoing transitions
    }

    def _transition_status(
        self, conn, volume_id: str, new_status: str, *, current: str | None = None
    ) -> str:
        """Atomically transition a volume's status with guard validation.

        If `current` is provided, it's used as the expected current status
        (avoids a SELECT). Otherwise, the current status is read from DB.

        Returns the new status. Raises ValueError on invalid transition.
        """
        if current is None:
            row = conn.execute(
                "SELECT status FROM volumes WHERE volume_id = %s FOR UPDATE",
                (volume_id,),
            ).fetchone()
            if not row:
                raise ValueError(f"Volume {volume_id} not found")
            current = str(row["status"])

        allowed = self._VALID_TRANSITIONS.get(current, set())
        if new_status not in allowed:
            raise ValueError(
                f"Invalid volume transition: {current} → {new_status} "
                f"(allowed: {', '.join(sorted(allowed)) or 'none — terminal state'})"
            )

        conn.execute(
            "UPDATE volumes SET status = %s WHERE volume_id = %s",
            (new_status, volume_id),
        )
        log.debug("Volume %s: %s → %s", volume_id, current, new_status)
        return new_status

    def _worker_ssh_user(self) -> str:
        """SSH user for GPU worker hosts (distinct from NFS provision user)."""
        from scheduler import SSH_USER

        return SSH_USER

    def _get_instance_host(self, instance_id: str) -> tuple[str | None, str | None]:
        """Return (host_id, host_ip) for an instance, or (None, None)."""
        with self._conn() as conn:
            row = conn.execute(
                """SELECT j.host_id, h.payload->>'ip' AS ip FROM jobs j
                   JOIN hosts h ON j.host_id = h.host_id
                   WHERE j.job_id = %s AND j.host_id IS NOT NULL""",
                (instance_id,),
            ).fetchone()
            if not row:
                return None, None
            return str(row["host_id"] or "") or None, row["ip"]

    def _get_instance_host_ip(self, instance_id: str) -> Optional[str]:
        """Look up which host an instance was/is running on, return its IP.

        Does NOT filter by job status — volumes must be unmountable even after
        the job reaches a terminal state (completed, failed, terminated).
        """
        _, host_ip = self._get_instance_host(instance_id)
        return host_ip

    def _get_instance_host_id(self, instance_id: str) -> Optional[str]:
        host_id, _ = self._get_instance_host(instance_id)
        return host_id

    def _managed_host_mount(self, volume_id: str) -> str:
        return f"{MANAGED_VOLUME_HOST_DIR}/{volume_id}"

    def _wait_for_hot_mount(
        self,
        host_ip: str,
        volume_id: str,
        instance_id: str,
        container_path: str,
        *,
        timeout_sec: int | None = None,
        container_name: str | None = None,
    ) -> bool:
        """Poll worker until NFS host mount and container bind are present."""
        timeout = timeout_sec or HOT_MOUNT_POLL_TIMEOUT_SEC
        host_mount = self._managed_host_mount(volume_id)
        cname = container_name or f"xcl-{instance_id}"
        safe_host = shlex.quote(host_mount)
        safe_cname = shlex.quote(cname)
        safe_path = shlex.quote(container_path)
        check_cmd = (
            f"mountpoint -q {safe_host} && "
            f"docker inspect -f '{{{{.State.Running}}}}' {safe_cname} | grep -q true && "
            f"docker exec {safe_cname} test -d {safe_path}"
        )
        deadline = time.time() + timeout
        worker_user = self._worker_ssh_user()
        while time.time() < deadline:
            rc, _, _ = self._ssh_exec(host_ip, check_cmd, user=worker_user, timeout=15)
            if rc == 0:
                return True
            time.sleep(2)
        return False

    def _resolve_instance_container_target(self, instance_id: str):
        """Resolve residual mount target; None when fenced without authority."""
        from control_plane.job_targets import resolve_job_command_target

        target = resolve_job_command_target(instance_id)
        if target is None:
            return None
        if not target.has_live_attempt:
            log.warning(
                "volume residual refused for fenced-history instance=%s "
                "(no live attempt authority)",
                instance_id,
            )
            return None
        return target

    def _enqueue_hot_mount(
        self,
        host_id: str,
        instance_id: str,
        volume_id: str,
        mount_path: str,
        mode: str,
        *,
        container_name: str | None = None,
    ) -> None:
        from routes.agent import enqueue_agent_command

        cname = container_name
        if not cname:
            target = self._resolve_instance_container_target(instance_id)
            if target is None:
                raise ValueError(f"instance {instance_id} has no residual container target")
            cname = target.container_name
            if target.host_id:
                host_id = target.host_id

        enqueue_agent_command(
            host_id=host_id,
            command="mount_volume",
            args={
                "job_id": instance_id,
                "volume_id": volume_id,
                "container_path": mount_path,
                "mode": mode,
                "container_name": cname,
                "nfs_server": NFS_SERVER,
                "nfs_export_base": NFS_EXPORT_BASE,
            },
            created_by="volume-engine",
        )

    def _enqueue_hot_unmount(
        self,
        host_id: str,
        instance_id: str,
        volume_id: str,
        mount_path: str,
        *,
        container_name: str | None = None,
    ) -> None:
        from routes.agent import enqueue_agent_command

        cname = container_name
        if not cname:
            target = self._resolve_instance_container_target(instance_id)
            if target is None:
                raise ValueError(f"instance {instance_id} has no residual container target")
            cname = target.container_name
            if target.host_id:
                host_id = target.host_id

        enqueue_agent_command(
            host_id=host_id,
            command="unmount_volume",
            args={
                "job_id": instance_id,
                "volume_id": volume_id,
                "container_path": mount_path,
                "container_name": cname,
            },
            created_by="volume-engine",
        )

    def check_new_volume(self, owner_id: str, name: str, size_gb: int) -> str:
        """Run every check `create_volume` runs, and create nothing.

        A preview that skipped these would tell the caller a volume can be
        created when the real call refuses it, so preview and create share one
        function. Returns the name as it would be stored.
        """
        with self._conn() as conn:
            return self._check_new_volume(conn, owner_id, name, size_gb)

    def _check_new_volume(
        self, conn, owner_id: str, name: str, size_gb: int, *, platform_cache: bool = False
    ) -> str:
        if not name or not name.strip():
            raise ValueError("Volume name is required")
        name = name.strip()
        if name.startswith(PLATFORM_CACHE_PREFIX) != platform_cache:
            raise ValueError(
                f"Volume names starting with '{PLATFORM_CACHE_PREFIX}' are reserved for "
                "serverless model caches"
                if not platform_cache
                else f"A platform cache volume's name must start with '{PLATFORM_CACHE_PREFIX}'"
            )
        if len(name) > 128:
            raise ValueError("Volume name must be 128 characters or fewer")
        if not re.match(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$", name):
            raise ValueError(
                "Volume name must start with alphanumeric and contain only letters, digits, hyphens, underscores, and dots"
            )
        if size_gb > MAX_VOLUME_SIZE_GB:
            raise ValueError(f"Volume size {size_gb}GB exceeds max {MAX_VOLUME_SIZE_GB}GB")
        if size_gb < 1:
            raise ValueError("Volume size must be at least 1GB")
        vol_count = conn.execute(
            "SELECT COUNT(*) AS cnt FROM volumes WHERE owner_id = %s AND status != 'deleted' "
            "AND name NOT LIKE 'slvr-cache-%%'",
            (owner_id,),
        ).fetchone()
        if not platform_cache and vol_count["cnt"] >= MAX_VOLUMES_PER_OWNER:
            raise ValueError(
                f"Volume count limit reached ({MAX_VOLUMES_PER_OWNER} volumes per owner)"
            )
        total = conn.execute(
            "SELECT COALESCE(SUM(size_gb), 0) AS total FROM volumes WHERE owner_id = %s "
            "AND status != 'deleted' AND name NOT LIKE 'slvr-cache-%%'",
            (owner_id,),
        ).fetchone()
        if not platform_cache and total["total"] + size_gb > MAX_TOTAL_STORAGE_GB:
            remaining = MAX_TOTAL_STORAGE_GB - total["total"]
            raise ValueError(
                f"Insufficient storage capacity. Requested {size_gb}GB but only {remaining}GB available "
                f"(total limit: {MAX_TOTAL_STORAGE_GB}GB)"
            )
        existing = conn.execute(
            "SELECT volume_id FROM volumes WHERE owner_id = %s AND name = %s AND status != 'deleted'",
            (owner_id, name),
        ).fetchone()
        if existing:
            raise ValueError(f"Volume name '{name}' already exists")
        return name

    def create_volume(
        self,
        owner_id: str,
        name: str,
        size_gb: int,
        storage_type: str = "nfs",
        region: str = "",
        province: str = "",
        encrypted: bool = True,
        *,
        platform_cache: bool = False,
    ) -> dict:
        """Create a new persistent volume.

        Provisions storage on the NFS server (creates directory, sets quota),
        then records metadata in the database.
        """
        now = time.time()
        volume_id = f"vol-{uuid.uuid4().hex[:12]}"

        with self._conn() as conn:
            # Lock user's volume rows to prevent TOCTOU race, then sum outside the lock
            conn.execute(
                "SELECT volume_id FROM volumes WHERE owner_id = %s AND status != 'deleted' FOR UPDATE",
                (owner_id,),
            )
            name = self._check_new_volume(
                conn, owner_id, name, size_gb, platform_cache=platform_cache
            )

            conn.execute(
                """INSERT INTO volumes
                   (volume_id, owner_id, name, storage_type, size_gb,
                    region, province, encrypted, status, created_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'provisioning', %s)""",
                (
                    volume_id,
                    owner_id,
                    name,
                    storage_type,
                    size_gb,
                    region,
                    province,
                    encrypted,
                    now,
                ),
            )

        # Provision actual storage on the NFS server
        raw_key = self._generate_volume_key() if encrypted else None
        provision_ok = self._provision_volume_storage(
            volume_id,
            size_gb,
            encrypted=encrypted,
            raw_key=raw_key,
        )
        if not provision_ok:
            log.warning("NFS provision failed for %s — retrying once", volume_id)
            provision_ok = self._provision_volume_storage(
                volume_id,
                size_gb,
                encrypted=encrypted,
                raw_key=raw_key,
            )

        with self._conn() as conn:
            new_status = "available" if provision_ok else "error"
            self._transition_status(conn, volume_id, new_status, current="provisioning")
            if provision_ok and encrypted and raw_key:
                self._store_key(conn, volume_id, raw_key)

        if not provision_ok:
            log.warning(
                "Volume storage provisioning deferred for %s — NFS unreachable, will retry on attach",
                volume_id,
            )
            # Status already set to 'error' above — user can retry via UI

        vol_status = "available" if provision_ok else "error"
        log.info(
            "Volume created: %s name=%s size=%dGB owner=%s status=%s",
            volume_id,
            name,
            size_gb,
            owner_id,
            vol_status,
        )
        self._emit_event(
            "volume.created",
            volume_id,
            actor=owner_id,
            data={
                "name": name,
                "size_gb": size_gb,
                "region": region,
                "encrypted": encrypted,
            },
        )
        return {
            "volume_id": volume_id,
            "name": name,
            "size_gb": size_gb,
            "status": vol_status,
            "encrypted": encrypted,
        }

    def _provision_volume_storage(
        self,
        volume_id: str,
        size_gb: int,
        *,
        encrypted: bool = False,
        raw_key: bytes | None = None,
    ) -> bool:
        """Create the volume directory/image on the NFS server.

        For encrypted volumes: creates a sparse LUKS2 loopback image,
        formats with ext4, and mounts at the export path. Key is piped via
        stdin and never written to disk on the NFS server.
        For unencrypted: simple mkdir -p.
        """
        if not NFS_SERVER:
            log.warning(
                "XCELSIOR_NFS_SERVER not configured — volume %s is metadata-only", volume_id
            )
            return True  # Allow metadata-only operation in dev/test

        vol_path = f"{NFS_EXPORT_BASE}/{volume_id}"
        safe_path = shlex.quote(vol_path)

        if not encrypted:
            # Plain unencrypted NFS directory
            cmd = f"mkdir -p {safe_path} && chmod 1777 {safe_path}"
            rc, _, stderr = self._export_exec(cmd)
            if rc != 0:
                log.error("NFS volume provision failed for %s: %s", volume_id, stderr)
                return False
            log.info("NFS storage created for volume %s at %s:%s", volume_id, NFS_SERVER, vol_path)
            return True

        # ── Encrypted volume: LUKS2 loopback ──────────────────────────
        if not raw_key:
            log.error("Cannot provision encrypted volume %s without a key", volume_id)
            return False

        img_path = f"{vol_path}.img"
        safe_img = shlex.quote(img_path)
        mapper = f"xcelsior-vol-{volume_id[:12]}"
        safe_mapper = shlex.quote(mapper)
        luks_host = self._luks_ssh_host()
        luks_user = self._luks_ssh_user()

        # Step 0: Clean up stale LUKS state from any previous failed attempt
        self._ssh_exec_with_retry(
            luks_host,
            f"{self._privileged(luks_host, f'umount -l {safe_path}', user=luks_user)} 2>/dev/null; "
            f"{self._privileged(luks_host, f'cryptsetup luksClose {safe_mapper}', user=luks_user)} 2>/dev/null; true",
            user=luks_user,
            force_ssh=self._luks_force_ssh(),
        )

        # Step 1: Create sparse image file
        luks_ssh = self._luks_force_ssh()
        rc, _, err = self._ssh_exec_with_retry(
            luks_host,
            f"truncate -s {size_gb}G {safe_img}",
            user=luks_user,
            force_ssh=luks_ssh,
        )
        if rc != 0:
            log.error("LUKS truncate failed for %s: %s", volume_id, err)
            return False

        # Step 2: luksFormat — key piped via stdin
        # --key-size 512 = AES-256-XTS (256-bit AES + 256-bit XTS tweak)
        rc, _, err = self._ssh_exec_with_stdin(
            luks_host,
            self._privileged(
                luks_host,
                f"cryptsetup luksFormat --batch-mode --type luks2 "
                f"--key-file /dev/stdin --key-size 512 "
                f"--cipher aes-xts-plain64 --hash sha256 {safe_img}",
                user=luks_user,
            ),
            raw_key,
            timeout=120,
            user=luks_user,
            force_ssh=luks_ssh,
        )
        if rc != 0:
            log.error("LUKS luksFormat failed for %s: %s", volume_id, err)
            self._ssh_exec_with_retry(
                luks_host, f"rm -f {safe_img}", user=luks_user, force_ssh=luks_ssh
            )
            return False

        # Step 3: luksOpen — key piped via stdin
        rc, _, err = self._ssh_exec_with_stdin(
            luks_host,
            self._privileged(
                luks_host,
                f"cryptsetup luksOpen --key-file /dev/stdin {safe_img} {safe_mapper}",
                user=luks_user,
            ),
            raw_key,
            timeout=60,
            user=luks_user,
            force_ssh=luks_ssh,
        )
        if rc != 0:
            log.error("LUKS luksOpen failed for %s: %s", volume_id, err)
            self._ssh_exec_with_retry(
                luks_host, f"rm -f {safe_img}", user=luks_user, force_ssh=luks_ssh
            )
            return False

        # Step 4: mkfs.ext4
        rc, _, err = self._ssh_exec_with_retry(
            luks_host,
            self._privileged(
                luks_host,
                f"mkfs.ext4 -q -L vol-{volume_id[:8]} /dev/mapper/{safe_mapper}",
                user=luks_user,
            ),
            user=luks_user,
            force_ssh=luks_ssh,
        )
        if rc != 0:
            log.error("LUKS mkfs failed for %s: %s", volume_id, err)
            self._ssh_exec_with_retry(
                luks_host,
                f"{self._privileged(luks_host, f'cryptsetup luksClose {safe_mapper}', user=luks_user)} 2>/dev/null; rm -f {safe_img}",
                user=luks_user,
                force_ssh=luks_ssh,
            )
            return False

        # Step 5: Mount (chmod best-effort — LUKS rootfs may reject sticky bit)
        rc, _, err = self._ssh_exec_with_retry(
            luks_host,
            f"mkdir -p {safe_path} && {self._privileged(luks_host, f'mount /dev/mapper/{safe_mapper} {safe_path}', user=luks_user)}",
            user=luks_user,
            force_ssh=luks_ssh,
        )
        if rc != 0:
            log.error("LUKS mount failed for %s: %s", volume_id, err)
            self._ssh_exec_with_retry(
                luks_host,
                f"{self._privileged(luks_host, f'cryptsetup luksClose {safe_mapper}', user=luks_user)} 2>/dev/null; rm -f {safe_img}; rmdir {safe_path} 2>/dev/null",
                user=luks_user,
                force_ssh=luks_ssh,
            )
            return False

        self._ssh_exec_with_retry(
            luks_host,
            f"{self._privileged(luks_host, f'chmod 1777 {safe_path}', user=luks_user)} 2>/dev/null || chmod 1777 {safe_path} 2>/dev/null || true",
            user=luks_user,
            force_ssh=luks_ssh,
        )

        log.info(
            "Encrypted NFS storage created for volume %s: LUKS2 %dGB at %s:%s",
            volume_id,
            size_gb,
            NFS_SERVER,
            vol_path,
        )
        return True

    def retry_provision(self, volume_id: str, owner_id: str) -> dict:
        """Retry provisioning for a volume stuck in 'error' status.

        Only the owner can retry. Transitions error → provisioning → available/error.
        For encrypted volumes, re-uses the existing key from the DB (or generates new).

        The volume starts again from now: ``created_at`` is when its storage was
        made, which is what billing starts from and what
        ``cleanup_stale_volumes`` counts a stuck provisioning from. An earlier
        deletion that got stuck is forgotten with it.
        """
        with self._conn() as conn:
            row = conn.execute(
                "SELECT volume_id, owner_id, status, size_gb, encrypted, key_ciphertext FROM volumes WHERE volume_id = %s FOR UPDATE",
                (volume_id,),
            ).fetchone()
            if not row:
                raise ValueError(f"Volume {volume_id} not found")
            if row["owner_id"] != owner_id:
                raise PermissionError("Not authorised to retry this volume")
            if row["status"] != "error":
                raise ValueError(f"Volume is '{row['status']}', not 'error' — cannot retry")

            self._transition_status(conn, volume_id, "provisioning", current="error")
            conn.execute(
                "UPDATE volumes SET created_at = %s, deleted_at = 0 WHERE volume_id = %s",
                (time.time(), volume_id),
            )

        # Prepare encryption key if needed
        raw_key = None
        is_encrypted = bool(row["encrypted"])
        if is_encrypted:
            if row["key_ciphertext"]:
                raw_key = self._decrypt_key(row["key_ciphertext"])
            else:
                raw_key = self._generate_volume_key()

        provision_ok = self._provision_volume_storage(
            volume_id,
            row["size_gb"],
            encrypted=is_encrypted,
            raw_key=raw_key,
        )

        with self._conn() as conn:
            new_status = "available" if provision_ok else "error"
            self._transition_status(conn, volume_id, new_status, current="provisioning")
            # Store key if we generated a new one and provisioning succeeded
            if provision_ok and raw_key and not row["key_ciphertext"]:
                self._store_key(conn, volume_id, raw_key)

        if not provision_ok:
            raise RuntimeError("Re-provisioning failed — NFS server may be unavailable")

        self._emit_event("volume.retried", volume_id, actor=owner_id)
        return {"volume_id": volume_id, "status": "available"}

    # Public-facing columns (excludes encryption_key_id, mount_path_host, deleted_at)
    _PUBLIC_COLUMNS = (
        "volume_id",
        "owner_id",
        "name",
        "storage_type",
        "size_gb",
        "region",
        "province",
        "encrypted",
        "status",
        "created_at",
    )

    def get_volume(self, volume_id: str) -> Optional[dict]:
        from psycopg import sql

        columns = sql.SQL(", ").join(sql.Identifier(name) for name in self._PUBLIC_COLUMNS)
        with self._conn() as conn:
            row = conn.execute(
                sql.SQL(
                    "SELECT {} FROM volumes WHERE volume_id = %s AND status != 'deleted'"
                ).format(columns),
                (volume_id,),
            ).fetchone()
            if not row:
                return None
            vol = dict(row)
            # Enrich with current attachment info
            att = conn.execute(
                "SELECT instance_id FROM volume_attachments WHERE volume_id = %s AND detached_at = 0 LIMIT 1",
                (volume_id,),
            ).fetchone()
            vol["attached_to"] = att["instance_id"] if att else None
            return vol

    def rename_volume(self, volume_id: str, owner_id: str, new_name: str) -> dict:
        """Rename a volume. Only the owner can rename."""
        new_name = (new_name or "").strip()
        if not new_name:
            raise ValueError("Volume name is required")
        if len(new_name) > 128:
            raise ValueError("Volume name must be 128 characters or fewer")
        if not re.match(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$", new_name):
            raise ValueError(
                "Volume name must start with alphanumeric and contain only letters, digits, hyphens, underscores, and dots"
            )

        with self._conn() as conn:
            row = conn.execute(
                "SELECT volume_id, owner_id, name, status FROM volumes WHERE volume_id = %s AND status != 'deleted'",
                (volume_id,),
            ).fetchone()
            if not row:
                raise ValueError(f"Volume {volume_id} not found")
            if row["owner_id"] != owner_id:
                raise PermissionError("Not authorised to rename this volume")
            # Check name uniqueness for this owner
            existing = conn.execute(
                "SELECT volume_id FROM volumes WHERE owner_id = %s AND name = %s AND status != 'deleted' AND volume_id != %s",
                (owner_id, new_name, volume_id),
            ).fetchone()
            if existing:
                raise ValueError(f"Volume name '{new_name}' already exists")
            conn.execute(
                "UPDATE volumes SET name = %s WHERE volume_id = %s",
                (new_name, volume_id),
            )

        log.info("Volume renamed: %s → %s (owner=%s)", volume_id, new_name, owner_id)
        self._emit_event("volume.renamed", volume_id, actor=owner_id, data={"name": new_name})
        return {"volume_id": volume_id, "name": new_name}

    def list_volumes(self, owner_id: str) -> list[dict]:
        return self.list_volumes_for_owner_ids([owner_id])

    def list_volumes_for_owner_ids(self, owner_ids: list[str]) -> list[dict]:
        from psycopg import sql

        unique = [oid for oid in dict.fromkeys(str(x).strip() for x in owner_ids) if oid]
        if not unique:
            return []
        with self._conn() as conn:
            columns = sql.SQL(", ").join(sql.Identifier(name) for name in self._PUBLIC_COLUMNS)
            placeholders = sql.SQL(", ").join(sql.Placeholder() for _ in unique)
            rows = conn.execute(
                sql.SQL(
                    "SELECT {} FROM volumes WHERE owner_id IN ({}) "
                    "AND status != 'deleted' ORDER BY created_at DESC"
                ).format(columns, placeholders),
                unique,
            ).fetchall()
            vols = [dict(r) for r in rows]
            if not vols:
                return vols
            vol_ids = [v["volume_id"] for v in vols]
            atts = conn.execute(
                "SELECT volume_id, instance_id FROM volume_attachments WHERE volume_id = ANY(%s) AND detached_at = 0",
                (vol_ids,),
            ).fetchall()
            att_map = {a["volume_id"]: a["instance_id"] for a in atts}
            for v in vols:
                v["attached_to"] = att_map.get(v["volume_id"])
            return vols

    def delete_volume(self, volume_id: str, owner_id: str) -> dict:
        """Delete a volume. Must not be attached to any instance.

        Removes the NFS directory on the storage server, then marks deleted in DB.
        """
        with self._conn() as conn:
            vol = conn.execute(
                "SELECT * FROM volumes WHERE volume_id = %s AND owner_id = %s FOR UPDATE",
                (volume_id, owner_id),
            ).fetchone()
            if not vol:
                raise ValueError("Volume not found")

            # Check no active attachments
            att = conn.execute(
                "SELECT attachment_id FROM volume_attachments WHERE volume_id = %s AND detached_at = 0",
                (volume_id,),
            ).fetchone()
            if att:
                raise ValueError("Cannot delete volume with active attachments. Detach first.")

            # Validate transition via state machine
            current = str(vol["status"])
            allowed = self._VALID_TRANSITIONS.get(current, set())
            if "deleting" not in allowed:
                raise ValueError(
                    f"Cannot delete volume in '{current}' state "
                    f"(allowed transitions: {', '.join(sorted(allowed)) or 'none'})"
                )
            conn.execute(
                "UPDATE volumes SET status = 'deleting', deleted_at = %s WHERE volume_id = %s",
                (time.time(), volume_id),
            )

        # Destroy actual storage on the NFS server
        destroyed = self._destroy_volume_storage(volume_id, encrypted=bool(vol.get("encrypted")))
        if not destroyed:
            # Revert from 'deleting' back to 'available' — storage still exists
            with self._conn() as conn:
                self._transition_status(conn, volume_id, "available", current="deleting")
                conn.execute(
                    "UPDATE volumes SET deleted_at = 0 WHERE volume_id = %s",
                    (volume_id,),
                )
            raise RuntimeError(f"Failed to destroy storage for volume {volume_id}")

        with self._conn() as conn:
            self._transition_status(conn, volume_id, "deleted", current="deleting")
            if vol.get("encrypted"):
                self._destroy_key(conn, volume_id)
            # Cascade: soft-delete snapshot rows so they don't appear in
            # listings or get restored to a non-existent volume.
            conn.execute(
                "UPDATE volume_snapshots SET deleted_at = %s "
                "WHERE volume_id = %s AND deleted_at = 0",
                (time.time(), volume_id),
            )

        # Best-effort: remove the snapshot dir on NFS too. Ignored on failure
        # because the rows are already soft-deleted and the next storage
        # janitor pass can sweep orphans.
        if NFS_SERVER:
            snap_dir = f"{NFS_EXPORT_BASE}/_snapshots/{volume_id}"
            try:
                self._export_exec(
                    f"case {shlex.quote(snap_dir)} in "
                    f"{shlex.quote(NFS_EXPORT_BASE)}/_snapshots/*) "
                    f"rm -rf --one-file-system {shlex.quote(snap_dir)};; "
                    f"esac",
                )
            except Exception as e:
                log.warning("Snapshot dir cleanup failed for %s: %s", volume_id, e)

        log.info("Volume deleted: %s", volume_id)
        self._emit_event("volume.deleted", volume_id, actor=owner_id)
        return {"volume_id": volume_id, "status": "deleted"}

    def _destroy_volume_storage(self, volume_id: str, *, encrypted: bool = False) -> bool:
        """Remove the volume storage from the NFS server.

        For encrypted volumes: unmount, close LUKS, delete image file.
        For unencrypted: remove directory.
        """
        if not NFS_SERVER:
            log.warning(
                "XCELSIOR_NFS_SERVER not configured — skipping storage deletion for %s", volume_id
            )
            return True

        vol_path = f"{NFS_EXPORT_BASE}/{volume_id}"
        safe_path = shlex.quote(vol_path)

        if encrypted:
            img_path = f"{vol_path}.img"
            safe_img = shlex.quote(img_path)
            mapper = f"xcelsior-vol-{volume_id[:12]}"
            safe_mapper = shlex.quote(mapper)
            luks_host = self._luks_ssh_host()
            luks_user = self._luks_ssh_user()
            luks_ssh = self._luks_force_ssh()

            # Flush the NFS server's export and filehandle caches first. A host
            # that mounted the volume leaves a cached filehandle that holds a
            # reference to this mount, so the unmount was busy; the lazy
            # unmount detached the filesystem, and the cache entry kept it and
            # the image's blocks alive (three deleted volumes on prod still held
            # this way after more than a day, 2026-12-09). The caches refill
            # from mountd on the next request for any live volume.
            self._ssh_exec_with_retry(
                luks_host,
                f"{self._privileged(luks_host, 'exportfs -f', user=luks_user)} 2>/dev/null; true",
                user=luks_user,
                force_ssh=luks_ssh,
            )
            # Unmount: a plain unmount first, lazy only when it is busy.
            umount = self._privileged(luks_host, f"umount {safe_path}", user=luks_user)
            lazy = self._privileged(luks_host, f"umount -l {safe_path}", user=luks_user)
            self._ssh_exec_with_retry(
                luks_host,
                f"{umount} 2>/dev/null || {lazy} 2>/dev/null; true",
                user=luks_user,
                force_ssh=luks_ssh,
            )
            # Close the mapping, deferred. A lazily unmounted filesystem stays
            # alive while anything still references it, and a plain close then
            # fails; it used to fail silently, the image was unlinked anyway,
            # and the mapping and its loop device held the deleted image's
            # blocks for good (four volumes, about 28 GB, on prod by 2026-12-09).
            # Deferred, the kernel removes the mapping when the last reference
            # goes, and the loop device (autoclear) frees the image with it.
            self._ssh_exec_with_retry(
                luks_host,
                f"{self._privileged(luks_host, f'cryptsetup luksClose --deferred {safe_mapper}', user=luks_user)} 2>/dev/null; true",
                user=luks_user,
                force_ssh=luks_ssh,
            )
            held_rc, _, _ = self._ssh_exec_with_retry(
                luks_host,
                f"test -e /dev/mapper/{safe_mapper}",
                user=luks_user,
                force_ssh=luks_ssh,
            )
            if held_rc == 0:
                log.warning(
                    "Volume %s: mapping %s is still held; the kernel removes it, "
                    "and frees the image, when its last reference goes "
                    "(api/scripts/volume_storage_leaks.py lists any that stay)",
                    volume_id,
                    mapper,
                )
            # Remove backing image and mount point
            rc, _, err = self._ssh_exec_with_retry(
                luks_host,
                f"rm -f {safe_img} && rmdir {safe_path} 2>/dev/null; true",
                user=luks_user,
                force_ssh=luks_ssh,
            )
            if rc != 0:
                log.error("NFS encrypted volume cleanup failed for %s: %s", volume_id, err)
                return False
            log.info(
                "Encrypted NFS storage destroyed for volume %s (LUKS + image removed)", volume_id
            )
            return True

        # Unencrypted: safe rm -rf with symlink traversal guard.
        # Cross-platform: GNU rm (Linux NFS server) supports --one-file-system
        # as defense-in-depth; BSD rm (macOS NFS server) rejects it, so detect
        # the rm flavor and fall back without the flag. `case` is POSIX so it
        # works regardless of the remote login shell.
        cmd = (
            f"real=$(readlink -f {safe_path}) && "
            f'case "$real" in {shlex.quote(NFS_EXPORT_BASE)}/*) : ;; *) exit 3 ;; esac && '
            f'if rm --version >/dev/null 2>&1; then rm -rf --one-file-system "$real"; '
            f'else rm -rf "$real"; fi'
        )
        rc, _, stderr = self._export_exec(cmd)
        if rc != 0:
            log.error("NFS volume deletion failed for %s: %s", volume_id, stderr)
            return False
        log.info("NFS storage destroyed for volume %s", volume_id)
        return True

    def reopen_luks_volume(self, volume_id: str) -> bool:
        """Re-open and mount a LUKS volume after NFS server reboot.

        Retrieves the encryption key from the database, opens the LUKS
        device, and re-mounts it at the export path.
        """
        if not NFS_SERVER:
            return False
        with self._conn() as conn:
            raw_key = self._retrieve_key(conn, volume_id)
        if not raw_key:
            log.error("Cannot reopen volume %s: no encryption key in database", volume_id)
            return False

        vol_path = f"{NFS_EXPORT_BASE}/{volume_id}"
        img_path = f"{vol_path}.img"
        mapper = f"xcelsior-vol-{volume_id[:12]}"
        safe_img = shlex.quote(img_path)
        safe_path = shlex.quote(vol_path)
        safe_mapper = shlex.quote(mapper)
        luks_host = self._luks_ssh_host()
        luks_user = self._luks_ssh_user()
        luks_ssh = self._luks_force_ssh()

        # luksOpen — key piped via stdin
        rc, _, err = self._ssh_exec_with_stdin(
            luks_host,
            self._privileged(
                luks_host,
                f"cryptsetup luksOpen --key-file /dev/stdin {safe_img} {safe_mapper}",
                user=luks_user,
            ),
            raw_key,
            user=luks_user,
            force_ssh=luks_ssh,
        )
        if rc != 0:
            log.error("luksOpen failed for %s: %s", volume_id, err)
            return False

        # Mount
        rc, _, err = self._ssh_exec_with_retry(
            luks_host,
            f"mkdir -p {safe_path} && {self._privileged(luks_host, f'mount /dev/mapper/{safe_mapper} {safe_path}', user=luks_user)}",
            user=luks_user,
            force_ssh=luks_ssh,
        )
        if rc != 0:
            log.error("Mount failed for %s: %s", volume_id, err)
            return False

        log.info("Volume %s LUKS device reopened and mounted successfully", volume_id)
        return True

    # ── P2.5 Snapshots ────────────────────────────────────────────────
    # Instant copy-on-write snapshots via `cp --reflink=auto`. On XFS or
    # btrfs this is O(1); on ext4 it falls back to a sparse copy (still no
    # rsync traffic across the wire, since everything happens server-side
    # on the NFS host). Snapshots require the volume to be detached so the
    # on-disk state is consistent — matches the RunPod/Vast model.

    def create_snapshot(self, volume_id: str, owner_id: str, label: str = "") -> dict:
        """Create an instant CoW snapshot. Volume must be detached."""
        # Soft cap: prevents runaway snapshot growth (each one consumes a
        # row + a server-side reflink that may diverge over time). Matches
        # RunPod's per-volume snapshot ceiling.
        MAX_SNAPSHOTS_PER_VOLUME = 50
        label = (label or "").strip()[:128]
        with self._conn() as conn:
            vol = conn.execute(
                "SELECT volume_id, owner_id, status, encrypted "
                "FROM volumes WHERE volume_id=%s AND deleted_at=0",
                (volume_id,),
            ).fetchone()
            if not vol or vol["owner_id"] != owner_id:
                raise ValueError("Volume not found")
            if vol["status"] != "available":
                raise ValueError(
                    f"Volume must be detached to snapshot (current status: {vol['status']})"
                )
            count_row = conn.execute(
                "SELECT COUNT(*) AS n FROM volume_snapshots " "WHERE volume_id=%s AND deleted_at=0",
                (volume_id,),
            ).fetchone()
            if count_row and count_row["n"] >= MAX_SNAPSHOTS_PER_VOLUME:
                raise ValueError(
                    f"Snapshot limit reached ({MAX_SNAPSHOTS_PER_VOLUME}); delete old snapshots first"
                )

        snap_id = f"snap-{uuid.uuid4().hex[:16]}"
        created_at = time.time()
        size_bytes = 0

        if NFS_SERVER:
            snap_dir = f"{NFS_EXPORT_BASE}/_snapshots/{volume_id}"
            self._export_exec(f"mkdir -p {shlex.quote(snap_dir)}")
            if vol["encrypted"]:
                src = f"{NFS_EXPORT_BASE}/{volume_id}.img"
                dst = f"{snap_dir}/{snap_id}.img"
                cmd = (
                    f"cp --reflink=auto --sparse=always "
                    f"{shlex.quote(src)} {shlex.quote(dst)} && "
                    f"stat -c%s {shlex.quote(dst)}"
                )
            else:
                src = f"{NFS_EXPORT_BASE}/{volume_id}"
                dst = f"{snap_dir}/{snap_id}"
                cmd = (
                    f"cp -a --reflink=auto {shlex.quote(src)} {shlex.quote(dst)} && "
                    f"du -sb {shlex.quote(dst)} | cut -f1"
                )
            rc, out, err = self._export_exec(cmd, timeout=300)
            if rc != 0:
                raise RuntimeError(f"Snapshot failed: {err.strip()[:200]}")
            try:
                size_bytes = int(out.strip().split()[0])
            except (ValueError, IndexError):
                size_bytes = 0

        with self._conn() as conn:
            conn.execute(
                "INSERT INTO volume_snapshots "
                "(snapshot_id, volume_id, owner_id, label, size_bytes, status, created_at) "
                "VALUES (%s, %s, %s, %s, %s, 'ready', %s)",
                (snap_id, volume_id, owner_id, label, size_bytes, created_at),
            )
        self._emit_event(
            "volume.snapshot.created",
            volume_id,
            actor=owner_id,
            data={"snapshot_id": snap_id, "label": label, "size_bytes": size_bytes},
        )
        log.info("Snapshot %s created for volume %s (%d bytes)", snap_id, volume_id, size_bytes)
        return {
            "snapshot_id": snap_id,
            "volume_id": volume_id,
            "label": label,
            "size_bytes": size_bytes,
            "status": "ready",
            "created_at": created_at,
        }

    def list_snapshots(self, volume_id: str, owner_id: str) -> list[dict]:
        with self._conn() as conn:
            vol = conn.execute(
                "SELECT owner_id FROM volumes WHERE volume_id=%s AND deleted_at=0",
                (volume_id,),
            ).fetchone()
            if not vol or vol["owner_id"] != owner_id:
                raise PermissionError("Volume not found")
            rows = conn.execute(
                "SELECT snapshot_id, volume_id, label, size_bytes, status, created_at "
                "FROM volume_snapshots WHERE volume_id=%s AND deleted_at=0 "
                "ORDER BY created_at DESC",
                (volume_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def restore_snapshot(self, volume_id: str, owner_id: str, snapshot_id: str) -> dict:
        """Restore volume data from a snapshot. Volume must be detached.

        Current data is preserved as a `.pre-restore-{ts}` sibling so the
        operator can recover if the wrong snapshot was chosen.
        """
        with self._conn() as conn:
            vol = conn.execute(
                "SELECT volume_id, owner_id, status, encrypted "
                "FROM volumes WHERE volume_id=%s AND deleted_at=0",
                (volume_id,),
            ).fetchone()
            if not vol or vol["owner_id"] != owner_id:
                raise ValueError("Volume not found")
            if vol["status"] != "available":
                raise ValueError(
                    f"Volume must be detached to restore (current status: {vol['status']})"
                )
            snap = conn.execute(
                "SELECT snapshot_id FROM volume_snapshots "
                "WHERE snapshot_id=%s AND volume_id=%s AND deleted_at=0",
                (snapshot_id, volume_id),
            ).fetchone()
            if not snap:
                raise ValueError("Snapshot not found")

        if NFS_SERVER:
            snap_dir = f"{NFS_EXPORT_BASE}/_snapshots/{volume_id}"
            ts = int(time.time())
            if vol["encrypted"]:
                src = f"{snap_dir}/{snapshot_id}.img"
                dst = f"{NFS_EXPORT_BASE}/{volume_id}.img"
                backup = f"{dst}.pre-restore-{ts}"
                cmd = (
                    f"cp --reflink=auto {shlex.quote(dst)} {shlex.quote(backup)} && "
                    f"cp --reflink=auto --sparse=always "
                    f"{shlex.quote(src)} {shlex.quote(dst)}"
                )
            else:
                src = f"{snap_dir}/{snapshot_id}"
                dst = f"{NFS_EXPORT_BASE}/{volume_id}"
                backup = f"{dst}.pre-restore-{ts}"
                # `mv -T` (no-target-dir) avoids the trap where if `backup`
                # exists as a dir, mv would nest inside it. If `dst` is
                # missing for any reason, fall through to the cp-only path.
                cmd = (
                    f"if [ -e {shlex.quote(dst)} ]; then "
                    f"mv -T {shlex.quote(dst)} {shlex.quote(backup)}; fi && "
                    f"cp -a --reflink=auto {shlex.quote(src)} {shlex.quote(dst)}"
                )
            rc, _, err = self._export_exec(cmd, timeout=600)
            if rc != 0:
                raise RuntimeError(f"Restore failed: {err.strip()[:200]}")
        self._emit_event(
            "volume.snapshot.restored",
            volume_id,
            actor=owner_id,
            data={"snapshot_id": snapshot_id},
        )
        log.info("Volume %s restored from snapshot %s", volume_id, snapshot_id)
        return {"volume_id": volume_id, "snapshot_id": snapshot_id, "status": "restored"}

    def delete_snapshot(self, volume_id: str, owner_id: str, snapshot_id: str) -> dict:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT vs.snapshot_id, v.owner_id AS vol_owner, v.encrypted "
                "FROM volume_snapshots vs JOIN volumes v ON v.volume_id = vs.volume_id "
                "WHERE vs.snapshot_id=%s AND vs.volume_id=%s AND vs.deleted_at=0",
                (snapshot_id, volume_id),
            ).fetchone()
            if not row or row["vol_owner"] != owner_id:
                raise ValueError("Snapshot not found")

        if NFS_SERVER:
            snap_dir = f"{NFS_EXPORT_BASE}/_snapshots/{volume_id}"
            if row["encrypted"]:
                path = f"{snap_dir}/{snapshot_id}.img"
                cmd = f"rm -f {shlex.quote(path)}"
            else:
                # Guard: only delete paths under the snapshot dir.
                path = f"{snap_dir}/{snapshot_id}"
                cmd = (
                    f"case {shlex.quote(path)} in "
                    f"{shlex.quote(NFS_EXPORT_BASE)}/_snapshots/*) "
                    f"rm -rf --one-file-system {shlex.quote(path)};; "
                    f"*) echo refuse; exit 1;; esac"
                )
            self._export_exec(cmd)

        with self._conn() as conn:
            conn.execute(
                "UPDATE volume_snapshots SET deleted_at=%s WHERE snapshot_id=%s",
                (time.time(), snapshot_id),
            )
        self._emit_event(
            "volume.snapshot.deleted",
            volume_id,
            actor=owner_id,
            data={"snapshot_id": snapshot_id},
        )
        return {"snapshot_id": snapshot_id, "status": "deleted"}

    def attach_volume(
        self,
        volume_id: str,
        instance_id: str,
        mount_path: str = DEFAULT_MOUNT_PATH,
        mode: str = "rw",
    ) -> dict:
        """Attach a volume to a running instance.

        Looks up which host the instance runs on, then SSH-mounts the NFS share
        into the container's filesystem.
        """
        now = time.time()
        with self._conn() as conn:
            vol = conn.execute(
                "SELECT * FROM volumes WHERE volume_id = %s FOR UPDATE",
                (volume_id,),
            ).fetchone()
            if not vol:
                raise ValueError("Volume not found")
            if vol["status"] not in ("available", "attached"):
                raise ValueError(f"Volume status '{vol['status']}' cannot be attached")

            # Same rule as the route, so a caller that skips it cannot mount
            # one customer's volume into another's instance.
            self._require_instance_accepts_volume(conn, vol, instance_id)

            # Check not already attached to this instance
            existing = conn.execute(
                """SELECT attachment_id FROM volume_attachments
                   WHERE volume_id = %s AND instance_id = %s AND detached_at = 0""",
                (volume_id, instance_id),
            ).fetchone()
            if existing:
                return {"attachment_id": existing["attachment_id"], "already_attached": True}

            # The volume row is locked, so a second attach waits and then sees
            # this one. Attaching it somewhere else while it is still mounted
            # would put one disk on two instances.
            elsewhere = conn.execute(
                """SELECT instance_id FROM volume_attachments
                   WHERE volume_id = %s AND detached_at = 0 AND instance_id <> %s""",
                (volume_id, instance_id),
            ).fetchone()
            if elsewhere:
                raise ValueError("Volume is already attached")

            attachment_id = f"att-{uuid.uuid4().hex[:12]}"
            conn.execute(
                """INSERT INTO volume_attachments
                   (attachment_id, volume_id, instance_id, mount_path, mode, attached_at)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                (attachment_id, volume_id, instance_id, mount_path, mode, now),
            )
            self._transition_status(conn, volume_id, "attached", current="available")

        # Mount the NFS share on the instance host
        mount_ok = self._mount_on_host(volume_id, instance_id, mount_path, mode)
        if not mount_ok:
            # Rollback: remove attachment record
            with self._conn() as conn:
                conn.execute(
                    "DELETE FROM volume_attachments WHERE attachment_id = %s",
                    (attachment_id,),
                )
                self._transition_status(conn, volume_id, "available", current="attached")
            raise ValueError(f"Failed to mount volume on instance host — attachment rolled back")

        log.info("Volume %s attached to %s at %s (%s)", volume_id, instance_id, mount_path, mode)
        self._emit_event(
            "volume.attached",
            volume_id,
            data={
                "instance_id": instance_id,
                "mount_path": mount_path,
                "mode": mode,
            },
        )
        return {
            "attachment_id": attachment_id,
            "volume_id": volume_id,
            "instance_id": instance_id,
            "mount_path": mount_path,
            "mode": mode,
        }

    def _require_instance_accepts_volume(self, conn, vol: dict, instance_id: str) -> None:
        """The instance must belong to the volume's owner and be running.

        A missing instance and a foreign instance raise the same error so a
        caller learns neither that the instance exists nor who owns it.
        """
        job = conn.execute(
            "SELECT owner_id, status FROM jobs WHERE job_id = %s",
            (instance_id,),
        ).fetchone()
        vol_owner = str(vol.get("owner_id") or "").strip()
        job_owner = str((job or {}).get("owner_id") or "").strip()
        if not job or not vol_owner or vol_owner != job_owner:
            raise PermissionError("Not authorised to attach this volume to the instance")
        status = str(job.get("status") or "")
        if status not in ATTACHABLE_INSTANCE_STATUSES:
            raise ValueError(f"Instance status '{status}' cannot take a volume")

    def _mount_on_host(self, volume_id: str, instance_id: str, mount_path: str, mode: str) -> bool:
        """Hot-attach: NFS-mount on GPU host and bind into the running container."""
        if not NFS_SERVER:
            log.warning(
                "XCELSIOR_NFS_SERVER not configured — skipping real mount for %s", volume_id
            )
            return True  # Allow metadata-only in dev/test

        host_id, host_ip = self._get_instance_host(instance_id)
        if not host_ip:
            log.error(
                "Cannot mount volume %s: instance %s has no host IP (not running?)",
                volume_id,
                instance_id,
            )
            return False

        if host_id:
            try:
                target = self._resolve_instance_container_target(instance_id)
                if target is None:
                    log.error(
                        "Cannot mount volume %s: instance %s has no residual "
                        "container target (fenced without live authority?)",
                        volume_id,
                        instance_id,
                    )
                    return False
                use_host = target.host_id or host_id
                self._enqueue_hot_mount(
                    use_host,
                    instance_id,
                    volume_id,
                    mount_path,
                    mode,
                    container_name=target.container_name,
                )
                if self._wait_for_hot_mount(
                    host_ip,
                    volume_id,
                    instance_id,
                    mount_path,
                    container_name=target.container_name,
                ):
                    log.info(
                        "Hot-attached volume %s on host %s at %s (%s) container=%s",
                        volume_id,
                        use_host,
                        mount_path,
                        mode,
                        target.container_name,
                    )
                    return True
                log.error(
                    "Hot mount timed out for volume %s on host %s (%s)",
                    volume_id,
                    use_host,
                    host_ip,
                )
                return False
            except Exception as e:
                log.warning(
                    "Agent mount_volume failed for %s on %s, cannot hot-attach: %s",
                    volume_id,
                    host_id,
                    e,
                )
                return False

        log.error("Cannot mount volume %s: instance %s has no host_id", volume_id, instance_id)
        return False

    def detach_volume(self, volume_id: str, instance_id: str | None = None) -> dict:
        """Detach a volume from an instance.

        If instance_id is None, finds and detaches the active attachment.
        Unmounts the NFS share on the host, then updates DB records atomically.
        """
        now = time.time()
        with self._conn() as conn:
            if instance_id:
                att = conn.execute(
                    """SELECT * FROM volume_attachments
                       WHERE volume_id = %s AND instance_id = %s AND detached_at = 0 FOR UPDATE""",
                    (volume_id, instance_id),
                ).fetchone()
            else:
                att = conn.execute(
                    """SELECT * FROM volume_attachments
                       WHERE volume_id = %s AND detached_at = 0 FOR UPDATE""",
                    (volume_id,),
                ).fetchone()
            if not att:
                raise ValueError("No active attachment found")

            instance_id = str(att["instance_id"])
            mount_path = att.get("mount_path", DEFAULT_MOUNT_PATH)

            # A failed unmount leaves the attachment. Marking it detached
            # would let the volume mount on a second instance while the
            # first container still has it.
            try:
                unmounted = self._unmount_from_host(volume_id, instance_id, mount_path)
            except Exception as e:
                log.warning(
                    "Unmount failed for volume %s on instance %s: %s", volume_id, instance_id, e
                )
                unmounted = False
            if not unmounted:
                log.warning(
                    "Unmount failed for volume %s on instance %s; attachment kept",
                    volume_id,
                    instance_id,
                )
                raise ValueError("Failed to unmount volume; it is still attached")

            # Atomic DB update within same transaction
            conn.execute(
                "UPDATE volume_attachments SET detached_at = %s WHERE attachment_id = %s",
                (now, att["attachment_id"]),
            )

            # Check if volume has any remaining attachments
            remaining = conn.execute(
                "SELECT COUNT(*) as cnt FROM volume_attachments WHERE volume_id = %s AND detached_at = 0",
                (volume_id,),
            ).fetchone()
            if remaining["cnt"] == 0:
                self._transition_status(conn, volume_id, "available", current="attached")

        log.info("Volume %s detached from %s", volume_id, instance_id)
        self._emit_event("volume.detached", volume_id, data={"instance_id": instance_id})
        return {"volume_id": volume_id, "instance_id": instance_id, "status": "detached"}

    def _unmount_from_host(self, volume_id: str, instance_id: str, mount_path: str) -> bool:
        """Hot-detach: unbind from container and lazy-unmount host NFS mount."""
        if not NFS_SERVER:
            log.warning(
                "XCELSIOR_NFS_SERVER not configured — skipping real unmount for %s", volume_id
            )
            return True

        host_id, host_ip = self._get_instance_host(instance_id)
        if not host_ip:
            log.warning(
                "Cannot unmount volume %s: instance %s has no host IP (already stopped?)",
                volume_id,
                instance_id,
            )
            return True  # Instance already gone, nothing to unmount

        if host_id:
            try:
                target = self._resolve_instance_container_target(instance_id)
                if target is None:
                    # Detach DB path continues; host may already be gone.
                    log.warning(
                        "Hot-unmount skipped for volume %s instance %s "
                        "(no residual container target)",
                        volume_id,
                        instance_id,
                    )
                    return True
                use_host = target.host_id or host_id
                self._enqueue_hot_unmount(
                    use_host,
                    instance_id,
                    volume_id,
                    mount_path,
                    container_name=target.container_name,
                )
            except Exception as e:
                log.warning(
                    "Agent unmount_volume enqueue failed for %s on %s: %s",
                    volume_id,
                    host_id,
                    e,
                )
                return False

        log.info("Hot-unmount enqueued for volume %s on %s at %s", volume_id, host_ip, mount_path)
        return True

    def get_volume_host_ids(self, volume_ids: list[str]) -> set[str]:
        """Return set of host_ids where any of the given volumes are currently attached.

        Queries volume_attachments → jobs → hosts to find which hosts
        have these volumes mounted. Used for data-gravity scheduling.
        """
        if not volume_ids:
            return set()
        host_ids: set[str] = set()
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT DISTINCT j.host_id
                   FROM volume_attachments va
                   JOIN jobs j ON j.job_id = va.instance_id
                   WHERE va.volume_id = ANY(%s)
                     AND va.detached_at = 0
                     AND j.host_id IS NOT NULL
                     AND j.status = 'running'""",
                (list(volume_ids),),
            ).fetchall()
            for r in rows:
                if r["host_id"]:
                    host_ids.add(r["host_id"])
        return host_ids

    def get_instance_volumes(self, instance_id: str) -> list[dict]:
        """Get all volumes attached to an instance."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT va.*, v.name, v.size_gb, v.storage_type, v.encrypted
                   FROM volume_attachments va
                   JOIN volumes v ON v.volume_id = va.volume_id
                   WHERE va.instance_id = %s AND va.detached_at = 0""",
                (instance_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def detach_all_for_instance(self, instance_id: str) -> int:
        """Detach all volumes from an instance (on instance termination).

        Unmounts each NFS share on the host (best-effort), then marks
        all attachments as detached and volumes as available atomically.
        """
        now = time.time()
        detached = 0
        with self._conn() as conn:
            atts = conn.execute(
                "SELECT volume_id, attachment_id, mount_path FROM volume_attachments WHERE instance_id = %s AND detached_at = 0",
                (instance_id,),
            ).fetchall()

            # A failed unmount stays attached so the volume cannot be
            # mounted on another instance while this one still has it.
            for att in atts:
                mount_path = att.get("mount_path", DEFAULT_MOUNT_PATH)
                try:
                    unmounted = self._unmount_from_host(att["volume_id"], instance_id, mount_path)
                except Exception as e:
                    log.warning(
                        "Unmount failed for volume %s on instance %s: %s",
                        att["volume_id"],
                        instance_id,
                        e,
                    )
                    unmounted = False
                if not unmounted:
                    log.warning(
                        "Unmount failed for volume %s on instance %s; attachment kept",
                        att["volume_id"],
                        instance_id,
                    )
                    continue

                conn.execute(
                    "UPDATE volume_attachments SET detached_at = %s WHERE attachment_id = %s",
                    (now, att["attachment_id"]),
                )
                # Only set volume back to available if no other active attachments remain
                remaining = conn.execute(
                    "SELECT COUNT(*) as cnt FROM volume_attachments WHERE volume_id = %s AND detached_at = 0",
                    (att["volume_id"],),
                ).fetchone()
                if remaining["cnt"] == 0:
                    self._transition_status(conn, att["volume_id"], "available", current="attached")
                detached += 1
            conn.commit()
        if detached:
            log.info("Detached %d volumes from instance %s", detached, instance_id)
        return detached

    def cleanup_stale_volumes(self, max_age_seconds: int = 600) -> int:
        """Clean up volumes stuck in transient states.

        - 'provisioning' for too long → 'error' (user can retry)
        - 'deleting' for too long → 'error' (user can retry delete)

        Volumes crash between INSERT and NFS export, or between NFS delete
        and DB update, stay in transient states forever. This sweeps them.
        """
        cutoff = time.time() - max_age_seconds
        total = 0
        with self._conn() as conn:
            r1 = conn.execute(
                "UPDATE volumes SET status = 'error' WHERE status = 'provisioning' AND created_at < %s",
                (cutoff,),
            )
            total += r1.rowcount
            r2 = conn.execute(
                "UPDATE volumes SET status = 'error' WHERE status = 'deleting' AND deleted_at < %s AND deleted_at > 0",
                (cutoff,),
            )
            total += r2.rowcount
            conn.commit()
        if total:
            log.warning(
                "Cleaned up %d stale volumes (provisioning=%d, deleting=%d, age > %ds)",
                total,
                r1.rowcount,
                r2.rowcount,
                max_age_seconds,
            )
        return total

    # Keep old name as alias for backward compatibility
    cleanup_stale_provisioning = cleanup_stale_volumes

    def reconcile_orphaned_attachments(self) -> int:
        """Find and fix orphaned volume states.

        Two cases:
        1. Volume status = 'attached' but no active attachment rows exist
           → set back to 'available'
        2. Active attachment rows referencing jobs in terminal states
           (completed, failed, terminated, cancelled) → close the attachment

        Called from the billing cycle to self-heal before charging.
        """
        fixed = 0
        now = time.time()
        with self._conn() as conn:
            # Case 1: volumes marked 'attached' with zero active attachments
            orphaned_vols = conn.execute(
                """SELECT v.volume_id FROM volumes v
                   WHERE v.status = 'attached'
                   AND NOT EXISTS (
                       SELECT 1 FROM volume_attachments a
                       WHERE a.volume_id = v.volume_id AND a.detached_at = 0
                   )""",
            ).fetchall()
            for ov in orphaned_vols:
                conn.execute(
                    "UPDATE volumes SET status = 'available' WHERE volume_id = %s",
                    (ov["volume_id"],),
                )
                log.warning(
                    "Reconciled orphaned volume %s: attached→available (no active attachments)",
                    ov["volume_id"],
                )
                fixed += 1

            # Case 2: active attachments to dead instances
            stale_atts = conn.execute(
                """SELECT a.attachment_id, a.volume_id, a.instance_id
                   FROM volume_attachments a
                   JOIN jobs j ON j.job_id = a.instance_id
                   WHERE a.detached_at = 0
                   AND j.status IN ('completed', 'failed', 'terminated', 'cancelled')""",
            ).fetchall()
            for sa in stale_atts:
                conn.execute(
                    "UPDATE volume_attachments SET detached_at = %s WHERE attachment_id = %s",
                    (now, sa["attachment_id"]),
                )
                # Check if volume has any remaining active attachments
                remaining = conn.execute(
                    "SELECT COUNT(*) as cnt FROM volume_attachments WHERE volume_id = %s AND detached_at = 0",
                    (sa["volume_id"],),
                ).fetchone()
                if remaining["cnt"] == 0:
                    conn.execute(
                        "UPDATE volumes SET status = 'available' WHERE volume_id = %s AND status = 'attached'",
                        (sa["volume_id"],),
                    )
                log.warning(
                    "Reconciled stale attachment %s: volume %s was attached to dead instance %s",
                    sa["attachment_id"],
                    sa["volume_id"],
                    sa["instance_id"],
                )
                fixed += 1
            conn.commit()
        if fixed:
            log.info("Reconciled %d orphaned volume attachments", fixed)
        return fixed

    def attach_region_warning(self, volume_id: str, instance_id: str) -> str | None:
        """Return a warning when volume region differs from the instance host region."""
        vol = self.get_volume(volume_id)
        if not vol:
            return None
        vol_region = (vol.get("region") or "").strip()
        if not vol_region:
            return None
        with self._conn() as conn:
            row = conn.execute(
                """SELECT COALESCE(NULLIF(h.region, ''), NULLIF(h.province, ''), '') AS region
                   FROM jobs j
                   JOIN hosts h ON j.host_id = h.host_id
                   WHERE j.job_id = %s AND j.host_id IS NOT NULL""",
                (instance_id,),
            ).fetchone()
        host_region = (row["region"] if row else "") or ""
        host_region = str(host_region).strip()
        if host_region and vol_region != host_region:
            return (
                f"Volume region '{vol_region}' differs from instance host region "
                f"'{host_region}' — cross-region attach may add latency"
            )
        return None


def get_volume_metrics() -> dict:
    """Aggregate volume counts for Prometheus / admin dashboards."""
    nfs = nfs_storage_healthcheck()
    metrics = {
        "total": 0,
        "error": 0,
        "attached": 0,
        "available": 0,
        "nfs_reachable": 1 if nfs.get("reachable") else 0,
        "nfs_mode": nfs.get("mode", "metadata-only"),
    }
    try:
        from db import _get_pg_pool
        from psycopg.rows import dict_row

        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            rows = conn.execute("""SELECT status, COUNT(*) AS cnt
                   FROM volumes WHERE status != 'deleted'
                   GROUP BY status""").fetchall()
            for row in rows:
                status = row["status"]
                cnt = int(row["cnt"] or 0)
                metrics["total"] += cnt
                if status == "error":
                    metrics["error"] = cnt
                elif status == "attached":
                    metrics["attached"] = cnt
                elif status == "available":
                    metrics["available"] = cnt
    except Exception as e:
        log.warning("get_volume_metrics failed: %s", e)
    return metrics


def nfs_storage_healthcheck() -> dict:
    """Report persistent-volume NFS readiness (SSH + export path).

    When ``XCELSIOR_NFS_SERVER`` is unset the engine runs in metadata-only mode
    (dev/test). Production should set the server and optionally
    ``XCELSIOR_NFS_REQUIRED=true`` so ``/readyz`` fails if SSH/export checks fail.
    """
    if not NFS_SERVER:
        return {
            "ok": True,
            "configured": False,
            "mode": "metadata-only",
            "reachable": False,
            "server": "",
            "ssh_host": "",
            "export_base": NFS_EXPORT_BASE,
        }
    export = shlex.quote(NFS_EXPORT_BASE)
    try:
        engine = get_volume_engine()
        health_host = NFS_SSH_HOST
        health_user = NFS_SSH_USER
        force_ssh = False
        # An unprivileged API container deliberately has no /exports bind
        # mount. For a colocated NFS server, checking that path inside the
        # container will therefore report a false outage. Cross the same
        # narrow host-SSH boundary used by privileged volume operations so
        # readiness proves the real export is available.
        if engine._in_docker() and engine._nfs_is_local_host(NFS_SSH_HOST):
            health_host = engine._luks_ssh_host()
            health_user = engine._luks_ssh_user()
            force_ssh = True
        rc, _, err = engine._ssh_exec_with_retry(
            health_host,
            f"test -d {export}",
            timeout=15,
            user=health_user,
            force_ssh=force_ssh,
        )
        reachable = rc == 0
        return {
            "ok": reachable,
            "configured": True,
            "mode": "full" if reachable else "degraded",
            "reachable": reachable,
            "server": NFS_SERVER,
            "ssh_host": NFS_SSH_HOST,
            "export_base": NFS_EXPORT_BASE,
            "error": (err or "")[:200] or None,
        }
    except Exception as exc:
        log.warning("NFS volume healthcheck failed: %s", exc)
        return {
            "ok": False,
            "configured": True,
            "mode": "degraded",
            "reachable": False,
            "server": NFS_SERVER,
            "ssh_host": NFS_SSH_HOST,
            "export_base": NFS_EXPORT_BASE,
            "error": str(exc)[:200],
        }


# ── Singleton ─────────────────────────────────────────────────────────

_volume_engine: Optional[VolumeEngine] = None


def get_volume_engine() -> VolumeEngine:
    global _volume_engine
    if _volume_engine is None:
        _volume_engine = VolumeEngine()
    return _volume_engine
