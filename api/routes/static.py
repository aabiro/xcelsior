"""Routes: /static/*

Serves a tightly-whitelisted set of static Python files used by the worker
bootstrap + self-update flow. Only files explicitly listed in ``_ALLOWED``
can be served — directory traversal / arbitrary file download is not possible.

Each response includes integrity headers:
- ``X-Xcelsior-Agent-SHA256`` — sha256 of body
- ``X-Xcelsior-Agent-Signature`` — base64 ed25519 detached signature (B6)

``agent-release.json`` is the signed release manifest: the agent version and
the sha256 of every signed file. A running agent upgrades only from it.
"""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

router = APIRouter()

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent if _HERE.parent.name == "api" else _HERE.parent
_SCRIPTS = (
    _REPO_ROOT / "api" / "scripts"
    if (_REPO_ROOT / "api" / "scripts").is_dir()
    else _REPO_ROOT / "scripts"
)


def _locate(pkg: str, name: str) -> Path:
    cand = _REPO_ROOT / pkg / name
    return cand if cand.exists() else (_REPO_ROOT / name)


_ALLOWED: dict[str, Path] = {
    "worker_agent.py": _locate("workers", "worker_agent.py"),
    "security.py": _locate("auth", "security.py"),
    "nvml_telemetry.py": _locate("workers", "nvml_telemetry.py"),
    "worker_image_cache.py": _locate("workers", "worker_image_cache.py"),
    "worker_nfs.py": _locate("workers", "worker_nfs.py"),
    "worker_nvme_cache.py": _locate("workers", "worker_nvme_cache.py"),
    "worker_luks_volumes.py": _locate("workers", "worker_luks_volumes.py"),
    # security.py imports env_config at module level; worker_agent imports criu_hosts
    # for checkpoint support. Without them an installed worker cannot start.
    "env_config.py": _locate("core", "env_config.py"),
    "criu_hosts.py": _locate("workers", "criu_hosts.py"),
    # Network protection for rented containers; root runs a copy of it.
    "egress_isolation.py": _locate("hosts", "egress_isolation.py"),
    # Root helper (client for the worker; also installed root-owned as xcelsior-privd).
    "worker_privileged.py": _locate("workers", "worker_privileged.py"),
    "hardware_isolation.py": _locate("workers", "hardware_isolation.py"),
    # Resource-abuse signals and the per-container response ladder (CVP-01 §3).
    "mining_response.py": _locate("workers", "mining_response.py"),
    # The benchmark the agent runs at verification; renters run the same file.
    "xcelsior_bench.py": _locate("workers", "xcelsior_bench.py"),
    # The shared-GPU scheduler the agent runs, and the client a host's own
    # services lease the GPU through (api/docs/shared-gpu-scheduler.md).
    "gpu_broker.py": _locate("workers", "gpu_broker.py"),
    "gpu_lease_client.py": _locate("workers", "gpu_lease_client.py"),
    "worker-requirements.txt": _SCRIPTS / "worker-requirements.txt",
}

#: The signed release manifest (api/scripts/sign-static-agent.py writes it).
RELEASE_MANIFEST = "agent-release.json"
_ALLOWED[RELEASE_MANIFEST] = _SCRIPTS / RELEASE_MANIFEST

_SIGNABLE = frozenset(
    {
        "worker_agent.py",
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
        "xcelsior_bench.py",
        "gpu_broker.py",
        # Not run by the agent: served so a host's own services can vendor it.
        "gpu_lease_client.py",
        "worker-requirements.txt",
    }
)


def _read_and_hash(path: Path) -> tuple[bytes, str]:
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    return data, sha


#: Everything that is never served without its signature.
_SIGNED = _SIGNABLE | {RELEASE_MANIFEST}


def _signature_b64(filename: str, data: bytes) -> str | None:
    if filename not in _SIGNED:
        return None
    sig_path = _SCRIPTS / f"{filename}.sig"
    if not sig_path.is_file():
        # Fall back to shared worker_agent signature file naming convention
        if filename == "worker_agent.py":
            sig_path = _SCRIPTS / "worker_agent.py.sig"
        else:
            sig_path = _SCRIPTS / f"{filename}.sig"
    if not sig_path.is_file():
        return None
    return base64.b64encode(sig_path.read_bytes()).decode("ascii")


def served_release() -> dict:
    """The release this deployment serves: ``{"version": str, "files": {name: sha256}}``.

    Read from the signed manifest, and only when its signature verifies against
    the published key and every file served is the one it names. A rollout is
    asked for by version; what that version contains comes from here, never
    from the request.
    """
    import json

    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        manifest = (_SCRIPTS / RELEASE_MANIFEST).read_bytes()
        signature = (_SCRIPTS / f"{RELEASE_MANIFEST}.sig").read_bytes()
        public = serialization.load_pem_public_key((_SCRIPTS / "agent-signing.pub").read_bytes())
    except OSError as exc:
        raise HTTPException(503, "this deployment has no signed agent release") from exc
    if not isinstance(public, Ed25519PublicKey):
        raise HTTPException(503, "the agent release key is not Ed25519")
    try:
        public.verify(signature, manifest)
    except InvalidSignature as exc:
        raise HTTPException(503, "the agent release manifest is not signed") from exc
    release = json.loads(manifest)
    files = release.get("files") or {}
    if set(files) != set(_SIGNABLE):
        raise HTTPException(503, "the agent release manifest does not list the signed files")
    for name, sha in files.items():
        if _read_and_hash(_ALLOWED[name])[1] != sha:
            raise HTTPException(503, f"{name} served here is not the one in the signed release")
    return {"version": str(release.get("version") or ""), "files": dict(files)}


@router.api_route("/install.sh", methods=["GET", "HEAD"])
def get_installer() -> Response:
    """The host installer behind ``curl -fsSL https://xcelsior.ca/install.sh | bash``.

    Not signed: it runs before anything could verify a signature, so it is trusted
    through TLS. It verifies the signature of every module it downloads.
    """
    data, sha = _read_and_hash(_SCRIPTS / "install.sh")
    return Response(
        content=data,
        media_type="text/x-shellscript; charset=utf-8",
        headers={"X-Xcelsior-Agent-SHA256": sha, "X-Content-Type-Options": "nosniff"},
    )


@router.api_route("/static/{filename}", methods=["GET", "HEAD"])
def get_static_file(filename: str) -> Response:
    if "/" in filename or "\\" in filename or filename.startswith("."):
        raise HTTPException(status_code=404, detail="not found")

    target = _ALLOWED.get(filename)
    if target is None:
        raise HTTPException(status_code=404, detail="not found")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="not found")

    data, sha = _read_and_hash(target)
    headers = {
        "X-Xcelsior-Agent-SHA256": sha,
        "X-Content-Type-Options": "nosniff",
    }
    sig = _signature_b64(filename, data)
    if sig:
        headers["X-Xcelsior-Agent-Signature"] = sig
    elif filename in _SIGNED:
        raise HTTPException(status_code=503, detail="agent signature unavailable")

    media = "text/plain; charset=utf-8"
    if filename.endswith(".py"):
        media = "text/x-python; charset=utf-8"
    elif filename.endswith(".json"):
        media = "application/json"

    return Response(content=data, media_type=media, headers=headers)
