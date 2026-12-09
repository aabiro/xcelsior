# Xcelsior Worker Agent — NFS mount support + hot-mounting volumes into
# running containers.
#
# Extracted from worker_agent.py (NFS support section). Fully self-contained:
# only touches subprocess/os, the root helper client (worker_privileged) and the
# shared "xcelsior-worker" logger, no coupling to worker_agent's mutable state.

import logging
import os
import subprocess

import worker_privileged

log = logging.getLogger("xcelsior-worker")

# Mounting, unmounting and entering a job's mount namespace need root; the worker
# asks the root helper (worker_privileged, xcelsior-privd.socket) to do them.
MANAGED_VOLUME_HOST_DIR = worker_privileged.NFS_VOLUME_ROOT


def _mount_nfs(server, path, mount_point):
    """Mount an NFS share for shared model/data storage.

    Args:
        server: NFS server hostname or IP (must be on the mesh or in NFS_SERVERS)
        path: NFS export path (e.g., /exports/models)
        mount_point: /mnt/xcelsior-nfs, or /mnt/xcelsior-volumes/<volume id>

    Returns:
        True if mounted successfully, False otherwise; ``mount_failure_code``
        then says why, when the answer was clear.
    """
    key = os.path.normpath(mount_point)
    _last_failure.pop(key, None)
    # Mount options (`hard`, long timeo/retrans: I/O blocks and retries through an
    # NFS server reboot instead of returning errors) live in privileged.conf.
    if mount_point.startswith(MANAGED_VOLUME_HOST_DIR + "/"):
        volume_id = mount_point[len(MANAGED_VOLUME_HOST_DIR) + 1 :]
    elif os.path.normpath(mount_point) == worker_privileged.NFS_SHARED_MOUNT:
        volume_id = None
    else:
        log.warning(
            "NFS mount refused: %s is neither %s nor under %s",
            mount_point,
            worker_privileged.NFS_SHARED_MOUNT,
            MANAGED_VOLUME_HOST_DIR,
        )
        return False
    try:
        reply = worker_privileged.call("nfs_mount", server=server, export=path, volume_id=volume_id)
    except Exception as e:
        # The root helper is the host's: not installed, not running, or broken.
        log.warning("NFS mount error: %s", e)
        _last_failure[key] = HOST_CLIENT
        return False
    if not reply.get("ok"):
        log.warning("NFS mount failed: %s", reply.get("error"))
        cause = mount_failure_cause(str(reply.get("error") or ""))
        if cause:
            _last_failure[key] = cause
        return False
    return True


# ── Why a mount failed (agent 2.5.3) ─────────────────────────────────
# Only what a host caused counts against it. A mount of storage the platform
# serves can fail on either side, so the failure code the agent reports says
# which, read from what mount.nfs (through the root helper) answered:
#
#   storage_export_refused  the server refused this host, or has no such
#                           export: the platform's export list or path
#   storage_unreachable     the server did not answer: the network between
#                           them, or the platform's server down
#   host_nfs_client_failed  this host could not mount at all: no NFS client,
#                           no root helper, or a local error
#
# An answer not recognised here keeps the code agents sent before, so it is
# judged exactly as it was.

EXPORT_REFUSED = "storage_export_refused"
UNREACHABLE = "storage_unreachable"
HOST_CLIENT = "host_nfs_client_failed"

#: What each cause tells the renter and the host, after the fixed message.
CAUSE_TEXT = {
    EXPORT_REFUSED: "the storage server refused this host",
    UNREACHABLE: "the storage server could not be reached",
    HOST_CLIENT: "this host could not mount network storage",
}

# Matched lower-case, in this order: the server's own refusals first, since
# "reason given by server: Permission denied" also reads as a local error.
_REFUSED_SIGNS = ("access denied by server", "reason given by server", "stale file handle")
_HOST_SIGNS = (
    "privileged helper not installed",
    "helper produced no reply",
    "helper closed the connection",
    "helper speaks",
    "bad option",
    "helper program",
    "wrong fs type",
    "unknown filesystem type",
    "only root",
    "operation not permitted",
    "permission denied",
    "read-only file system",
    "no space left on device",
)
_UNREACHABLE_SIGNS = (
    "timed out",
    "connection refused",
    "no route to host",
    "network is unreachable",
    "host is down",
    "not responding",
)

_last_failure: dict[str, str] = {}


def mount_failure_cause(error: str) -> str:
    """The cause code for one failed mount's error, or "" when it is not clear."""
    text = error.lower()
    for signs, cause in (
        (_REFUSED_SIGNS, EXPORT_REFUSED),
        (_HOST_SIGNS, HOST_CLIENT),
        (_UNREACHABLE_SIGNS, UNREACHABLE),
    ):
        if any(sign in text for sign in signs):
            return cause
    return ""


def mount_failure_code(mount_point: str) -> str:
    """The cause of the last failed ``_mount_nfs`` at ``mount_point``, or "".

    Reading it forgets it, so a volume that failed once is not remembered for
    the life of the agent.
    """
    return _last_failure.pop(os.path.normpath(mount_point), "")


def job_failure_code(causes: list[str], legacy: str) -> str:
    """One failure code for a job whose mounts failed for ``causes``.

    The host's own fault wins over everything; then a cause not recognised,
    reported with ``legacy`` as before; then the network; then a refused export.
    """
    for cause in (HOST_CLIENT, "", UNREACHABLE, EXPORT_REFUSED):
        if cause in causes:
            return cause or legacy
    return legacy


def failure_message(message: str, code: str) -> str:
    """``message``, with what the cause tells the renter and the host."""
    text = CAUSE_TEXT.get(code)
    return f"{message} ({text})" if text else message


def _unmount_nfs(mount_point):
    """Unmount an NFS share (best-effort, lazy unmount)."""
    try:
        reply = worker_privileged.call("umount", path=mount_point, lazy=True)
        if reply.get("ok"):
            log.info("NFS unmounted: %s", mount_point)
            return True
        else:
            log.debug("NFS unmount failed (non-fatal): %s", reply.get("error"))
            return False
    except Exception as e:
        log.debug("NFS unmount failed (non-fatal): %s", e)
        return False


def _container_bind(
    container_name: str, host_src: str, container_dst: str, mode: str = "rw"
) -> bool:
    """Mount host_src at container_dst inside a running job container."""
    try:
        reply = worker_privileged.call(
            "container_attach",
            container=container_name,
            source=host_src,
            dst=container_dst,
            mode=mode,
        )
    except Exception as e:
        reply = {"ok": False, "error": str(e)}
    if not reply.get("ok"):
        log.warning(
            "bind mount into %s failed %s→%s: %s",
            container_name,
            host_src,
            container_dst,
            str(reply.get("error"))[:200],
        )
        return False
    return True


def _container_unbind(container_name: str, container_dst: str) -> None:
    """Lazy-unmount a path inside a running job container (best-effort)."""
    try:
        worker_privileged.call("container_detach", container=container_name, dst=container_dst)
    except Exception as e:
        log.debug("unbind %s:%s failed (non-fatal): %s", container_name, container_dst, e)


def _hot_mount_volume(args: dict) -> bool:
    """NFS-mount a managed volume on the host and bind it into a running container."""
    job_id = str(args.get("job_id") or "")
    volume_id = str(args.get("volume_id") or "")
    container_path = str(args.get("container_path") or "/workspace")
    mode = str(args.get("mode") or "rw")
    if not job_id or not volume_id:
        log.warning("mount_volume missing job_id/volume_id: %r", args)
        return False

    container_name = str(args.get("container_name") or f"xcl-{job_id}")
    inspect = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.Running}}", container_name],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if inspect.returncode != 0 or inspect.stdout.strip() != "true":
        log.warning("mount_volume container %s not running", container_name)
        return False

    host_mount = f"{MANAGED_VOLUME_HOST_DIR}/{volume_id}"
    nfs_server = str(args.get("nfs_server") or os.environ.get("XCELSIOR_NFS_SERVER", ""))
    nfs_export_base = str(
        args.get("nfs_export_base")
        or os.environ.get("XCELSIOR_NFS_EXPORT_BASE", "/exports/volumes")
    )
    if not nfs_server:
        log.warning("mount_volume: XCELSIOR_NFS_SERVER not configured")
        return False

    nfs_path = f"{nfs_export_base}/{volume_id}"
    if not _mount_nfs(nfs_server, nfs_path, host_mount):
        log.warning("mount_volume: NFS mount failed for %s", volume_id)
        return False

    if not _container_bind(container_name, host_mount, container_path, mode=mode):
        _unmount_nfs(host_mount)
        return False

    log.info(
        "Hot-mounted volume %s at %s in %s (host %s)",
        volume_id,
        container_path,
        container_name,
        host_mount,
    )
    return True


def _hot_unmount_volume(args: dict) -> bool:
    """Unbind a managed volume from a container and lazy-unmount the host NFS mount."""
    job_id = str(args.get("job_id") or "")
    volume_id = str(args.get("volume_id") or "")
    container_path = str(args.get("container_path") or "/workspace")
    if not job_id or not volume_id:
        log.warning("unmount_volume missing job_id/volume_id: %r", args)
        return False

    container_name = str(args.get("container_name") or f"xcl-{job_id}")
    host_mount = f"{MANAGED_VOLUME_HOST_DIR}/{volume_id}"

    _container_unbind(container_name, container_path)
    _unmount_nfs(host_mount)
    log.info("Hot-unmounted volume %s from %s at %s", volume_id, container_name, container_path)
    return True
