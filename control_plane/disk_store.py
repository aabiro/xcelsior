"""A stopped run's disk leaves its host as an image in the disk registry and comes back on the next run.

The owner's Phase 5 decisions (2026-12-18): a stopped disk is not pinned to its
host. The host that ran the stopped run commits the container and pushes it to
the disk registry, an open-source registry (distribution) on a self-hosted S3
store; whichever host takes the next run pulls it and starts the run from it.

The registry trusts only tokens this module signs (Docker token auth, ES256,
the signing certificate in the token's ``x5c`` header and in the registry's
``rootcertbundle``). Each token names one instance's repository and only what
its holder may do there:

- **push** (and pull, which a push needs) for the host whose run of the
  instance just stopped, while that run is the instance's latest;
- **pull** for the host holding the lease of the instance's next run, for the
  disk the instance holds;
- **pull** and **delete** for the API itself, to read a pushed manifest (its
  digest and size are what is recorded and billed) and to remove a disk that
  is no longer held.

A host that pushes reports the digest; the size is read from the registry, not
taken from the host. Until a store finishes, a start of the instance waits
(``disk_stores``), so a run is never placed without the disk it should have.
A run of an instance holding a disk is placed only on a host whose agent
restores disks (capability ``disk_restore``, checked under the host lock in
``reserve_and_bind``).

What becomes of the held disk:

- a stop that stores a newer disk replaces it;
- a stop that stores nothing (the push failed, the container was gone, the
  host went quiet) carries it forward as that stop's disk
  (``stored_disks.carry_forward``): the newest copy there is;
- a start that never ran leaves the instance stopped with it
  (``stored_disks.keeps_instance_stopped``);
- a restart of a running instance starts a fresh container from the image, as
  restart always has, and lets it go;
- terminating or ending the instance lets it go, and the registry copy is
  deleted (:func:`purge_released`).

Configuration (all unset: the feature is off and a stop keeps the container on
its host, as before):

- ``XCELSIOR_DISK_REGISTRY``: the registry hosts push to and pull from
  (``host[:port]``, TLS).
- ``XCELSIOR_DISK_REGISTRY_URL``: where the API reaches the same registry
  (default ``https://`` + the above).
- ``XCELSIOR_DISK_REGISTRY_SERVICE`` / ``_ISSUER``: the token's audience and
  issuer, as the registry's ``auth.token`` names them.
- ``XCELSIOR_DISK_REGISTRY_TOKEN_KEY_FILE`` / ``_CERT_FILE``: the ES256 key that
  signs tokens and its certificate (``api/scripts/disk_registry_token_keys.py``).
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

log = logging.getLogger(__name__)

#: A push or pull of a large disk takes a while; a token outlives it.
TOKEN_TTL_S = 6 * 3600
#: The API's own reads and deletes are quick.
API_TOKEN_TTL_S = 300
#: How long a start waits for a stopped disk to be stored before it is refused
#: no longer (the host may be gone; it keeps the stopped container).
STORE_WAIT_S = 6 * 3600

MANIFEST_TYPES = (
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
)
DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
#: The most blobs (config + layers) a disk image may name. Far above any real
#: image, and a bound on the registry reads one stored report can cause.
MAX_DISK_BLOBS = 256


class DiskStoreRefused(Exception):
    """A request for a disk token or a stored disk that the instance's state does not allow."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Registry:
    host: str
    url: str
    service: str
    issuer: str
    key_pem: bytes
    cert_der: bytes


def _read(path: str) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()


@lru_cache(maxsize=4)
def _load(host, url, service, issuer, key_file, cert_file) -> Registry:
    from cryptography import x509

    cert = x509.load_pem_x509_certificate(_read(cert_file))
    from cryptography.hazmat.primitives.serialization import Encoding

    return Registry(
        host=host,
        url=url,
        service=service,
        issuer=issuer,
        key_pem=_read(key_file),
        cert_der=cert.public_bytes(Encoding.DER),
    )


def registry() -> Registry | None:
    """The disk registry, or None when it is not configured."""
    host = os.environ.get("XCELSIOR_DISK_REGISTRY", "").strip().rstrip("/")
    key_file = os.environ.get("XCELSIOR_DISK_REGISTRY_TOKEN_KEY_FILE", "").strip()
    cert_file = os.environ.get("XCELSIOR_DISK_REGISTRY_TOKEN_CERT_FILE", "").strip()
    if not host or not key_file or not cert_file:
        return None
    url = os.environ.get("XCELSIOR_DISK_REGISTRY_URL", "").strip().rstrip("/") or f"https://{host}"
    return _load(
        host,
        url,
        os.environ.get("XCELSIOR_DISK_REGISTRY_SERVICE", "").strip() or "xcelsior-disks",
        os.environ.get("XCELSIOR_DISK_REGISTRY_ISSUER", "").strip() or "xcelsior-api",
        key_file,
        cert_file,
    )


def repository(job_id: str) -> str:
    """The instance's repository: ``disks/`` and a digest of its id (any id is a valid name)."""
    return "disks/" + hashlib.sha256(job_id.encode()).hexdigest()[:40]


def run_repository(job_id: str, attempt_number: int) -> str:
    """One stopped run's repository, under the instance's repository.

    Push and pull tokens name this repository, so a token minted for one run
    cannot read or replace another run's disk of the same instance.
    """
    return f"{repository(job_id)}/run-{int(attempt_number)}"


def mint_token(
    reg: Registry, *, subject: str, repo: str, actions: list[str], ttl_s: int = TOKEN_TTL_S
) -> str:
    """A registry token for ``actions`` on ``repo`` only."""
    import jwt

    now = int(time.time())
    return jwt.encode(
        {
            "iss": reg.issuer,
            "sub": subject,
            "aud": reg.service,
            "iat": now,
            "nbf": now - 30,
            "exp": now + ttl_s,
            "jti": uuid.uuid4().hex,
            "access": [{"type": "repository", "name": repo, "actions": actions}],
        },
        reg.key_pem,
        algorithm="ES256",
        headers={"x5c": [base64.b64encode(reg.cert_der).decode()]},
    )


# ── Who may push and pull ─────────────────────────────────────────────


def _stopped_run(conn, job_id: str, attempt_id: str, fencing_token: int, host_id: str) -> int:
    """The number of ``job_id``'s latest run, if it is this host's stopped run."""
    row = conn.execute(
        """SELECT a.attempt_number, a.host_id, a.fencing_token, a.ended_at, j.status,
                  (SELECT max(b.attempt_number) FROM job_attempts b WHERE b.job_id = a.job_id)
             FROM job_attempts a JOIN jobs j ON j.job_id = a.job_id
            WHERE a.job_id = %s AND a.attempt_id = %s""",
        (job_id, attempt_id),
    ).fetchone()
    if row is None:
        raise DiskStoreRefused("run_unknown", "no such run of this instance")
    number, host, fence, ended, status, latest = row.values() if isinstance(row, dict) else row
    if host != host_id or int(fence) != int(fencing_token):
        raise DiskStoreRefused("not_this_hosts_run", "this run belongs to another host")
    if number != latest:
        raise DiskStoreRefused("run_not_latest", "a later run of this instance exists")
    if ended is None or status != "stopped":
        raise DiskStoreRefused("run_not_stopped", "the run is not stopped")
    return int(number)


def after_stopped_report(
    conn, *, job_id: str, attempt_id: str, host_id: str, storing: bool
) -> None:
    """In the transaction of a ``stopped`` report that changed the run: what it means for the disk.

    - The instance is stopped and its host is storing the run's disk: a start
      waits for it (``disk_stores``).
    - The instance is stopped and nothing is being stored: the disk it holds,
      if the run started from it, is carried forward as this stop's disk
      (``stored_disks.carry_forward``).
    - The stop was a restart (the instance is queued again): a restart starts a
      fresh container from the image, as it always has, so the disk it held is
      let go.
    - Terminated or cancelled: ``jobs_end_their_stored_disk`` already let it go.
    """
    from stored_disks import release_held_disk

    row = conn.execute(
        """SELECT a.attempt_number, j.status FROM job_attempts a JOIN jobs j ON j.job_id = a.job_id
            WHERE a.job_id = %s AND a.attempt_id = %s AND a.host_id = %s""",
        (job_id, attempt_id, host_id),
    ).fetchone()
    if row is None:
        return
    number, status = (row["attempt_number"], row["status"]) if isinstance(row, dict) else row
    if status == "queued":
        release_held_disk(conn, job_id, "replaced")
    elif status == "stopped" and storing:
        conn.execute(
            """INSERT INTO disk_stores (job_id, after_attempt_number, host_id)
               VALUES (%s, %s, %s) ON CONFLICT (job_id, after_attempt_number) DO NOTHING""",
            (job_id, int(number), host_id),
        )
    elif status == "stopped":
        _carry_forward(conn, job_id, int(number))


def _carry_forward(conn, job_id: str, attempt_number: int) -> None:
    """``stored_disks.carry_forward``; a disk it cannot carry stays as it was, logged."""
    from stored_disks import DiskRefused, StorageRateUnavailable, carry_forward

    try:
        carry_forward(conn, job_id=job_id, attempt_number=attempt_number)
    except (DiskRefused, StorageRateUnavailable) as exc:
        # Raised before anything is written; the report's transaction goes on.
        log.warning("disk of %s run %s not carried forward: %s", job_id, attempt_number, exc)


def store_in_progress(conn, job_id: str) -> bool:
    """Whether a start of ``job_id`` waits for its stopped disk to be stored."""
    return (
        conn.execute(
            """SELECT 1 FROM disk_stores
                WHERE job_id = %s AND finished_at IS NULL
                  AND requested_at > clock_timestamp() - make_interval(secs => %s)""",
            (job_id, STORE_WAIT_S),
        ).fetchone()
        is not None
    )


def start_refusal(conn, job_id: str) -> str | None:
    """Why a start of ``job_id`` cannot begin now, or None.

    ``disk_being_stored``: its stopped run's disk is still being pushed, and a
    run placed now would start without it. ``disk_registry_unavailable``: it
    holds a stored disk and no disk registry is configured to restore it from;
    a run placed now would start from the image while the disk stays held and
    billed. Either way the instance stays stopped, with its disk.
    """
    if store_in_progress(conn, job_id):
        return "disk_being_stored"
    from stored_disks import held_disk

    if registry() is None and held_disk(conn, job_id) is not None:
        return "disk_registry_unavailable"
    return None


def stop_keeps_disk() -> bool:
    """Whether a stop stores the instance's disk (a disk registry is configured)."""
    return registry() is not None


def disk_view(conn, job_id: str) -> dict[str, Any] | None:
    """A stopped instance's disk as its owner sees it, or None when it holds none.

    ``storing`` while its host pushes it (a start waits); ``stored`` with its
    size and what it is billed now: the stop's rate until ``lock_until``, then
    the live book's. ``last_store_failed`` when the latest stop's disk could
    not be stored, so the next run starts from the disk the last one started
    from.
    """
    from datetime import datetime, timezone

    from stored_disks import (
        SECONDS_PER_MONTH,
        StorageRateUnavailable,
        held_disk,
        slice_micros,
        storage_rate_today,
    )

    if store_in_progress(conn, job_id):
        return {"state": "storing"}
    disk = held_disk(conn, job_id)
    if disk is None:
        return None
    locked = datetime.now(timezone.utc) < disk.lock_until
    rate: int | None = disk.locked_rate_micros
    if not locked:
        try:
            rate = storage_rate_today(conn)[0]
        except StorageRateUnavailable:
            rate = None
    last = conn.execute(
        """SELECT 1 FROM disk_stores s
            WHERE s.job_id = %s AND s.outcome = 'failed'
              AND s.after_attempt_number = (SELECT max(a.attempt_number) FROM job_attempts a
                                             WHERE a.job_id = s.job_id)""",
        (job_id,),
    ).fetchone()
    return {
        "state": "stored",
        "size_bytes": disk.size_bytes,
        "rate_micros_per_gb_month": rate,
        "monthly_micros": (
            None if rate is None else slice_micros(rate, disk.size_bytes, SECONDS_PER_MONTH)
        ),
        "locked": locked,
        "lock_until": disk.lock_until.isoformat(),
        "last_store_failed": last is not None,
    }


def push_grant(
    conn, *, job_id: str, attempt_id: str, fencing_token: int, host_id: str
) -> dict[str, Any]:
    """A token for this host to push the disk of its stopped run of ``job_id``."""
    reg = registry()
    if reg is None:
        raise DiskStoreRefused("disk_registry_off", "no disk registry is configured")
    number = _stopped_run(conn, job_id, attempt_id, fencing_token, host_id)
    repo = run_repository(job_id, number)
    return {
        "registry": reg.host,
        "repository": repo,
        "tag": f"run-{number}",
        "token": mint_token(reg, subject=host_id, repo=repo, actions=["pull", "push"]),
        "expires_in": TOKEN_TTL_S,
    }


def restore_grant(conn, *, job_id: str, host_id: str) -> dict[str, Any] | None:
    """For the lease claim of a run of ``job_id``: the disk to start it from, and a pull token.

    A held disk with no registry to restore it from (the registry was turned
    off after the start was accepted) gets ``{"unavailable": ...}``: the agent
    cannot restore from it, so it fails the start before the run begins and
    the instance stays stopped with its disk
    (``stored_disks.keeps_instance_stopped``), instead of starting from the
    image while the disk stays held and billed.
    """
    from stored_disks import held_disk

    disk = held_disk(conn, job_id)
    if disk is None:
        return None
    reg = registry()
    if reg is None:
        return {"unavailable": "disk_registry_unavailable"}
    repo = run_repository(job_id, disk.after_attempt_number)
    return {
        "image": f"{reg.host}/{repo}@{disk.digest}",
        "registry": reg.host,
        "digest": disk.digest,
        "token": mint_token(reg, subject=host_id, repo=repo, actions=["pull"]),
    }


# ── What was pushed ───────────────────────────────────────────────────

#: An index: what a host whose Docker keeps images in containerd pushes. A
#: disk's index names one image; anything else in it is an attestation.
INDEX_TYPES = (
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
)
_ATTESTATION = "attestation-manifest"


def _api_token(reg: Registry, repo: str, actions: list[str]) -> str:
    return mint_token(reg, subject=reg.issuer, repo=repo, actions=actions, ttl_s=API_TOKEN_TTL_S)


def _fetch_manifest(http, reg: Registry, repo: str, digest: str, token: str) -> dict:
    response = http.get(
        f"{reg.url}/v2/{repo}/manifests/{digest}",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": ", ".join(MANIFEST_TYPES + INDEX_TYPES),
        },
        timeout=30,
    )
    if response.status_code == 404:
        raise DiskStoreRefused("manifest_unknown", "the registry has no such disk")
    response.raise_for_status()
    body = response.content
    if "sha256:" + hashlib.sha256(body).hexdigest() != digest:
        raise DiskStoreRefused("digest_mismatch", "the registry's manifest has another digest")
    return json.loads(body)


def _blob_size(http, reg: Registry, repo: str, digest: str, token: str) -> int:
    """A blob's size from the registry's own response headers, never the manifest's claim."""
    response = http.head(
        f"{reg.url}/v2/{repo}/blobs/{digest}",
        headers={"Authorization": f"Bearer {token}"},
        timeout=30,
    )
    if response.status_code == 404:
        raise DiskStoreRefused("blob_unknown", "the registry has no such disk blob")
    response.raise_for_status()
    headers = response.headers or {}
    length = headers.get("Content-Length")
    if length is None:
        length = headers.get("content-length")
    if not isinstance(length, str):
        raise DiskStoreRefused("blob_size_unknown", "the registry did not size a disk blob")
    try:
        size = int(length)
    except ValueError as exc:
        raise DiskStoreRefused(
            "blob_size_unknown", "the registry did not size a disk blob"
        ) from exc
    if size < 0:
        raise DiskStoreRefused("blob_size_unknown", "the registry did not size a disk blob")
    return size


def read_manifest(reg: Registry, repo: str, digest: str, *, client=None) -> int:
    """The stored size, in bytes, of ``repo@digest``: its config and layers as the registry holds them.

    The digest is checked against the manifest's own bytes. A disk is one
    image: an index is followed to the one image it names (attestations aside).
    """
    import httpx

    http = client or httpx
    token = _api_token(reg, repo, ["pull"])
    manifest = _fetch_manifest(http, reg, repo, digest, token)
    if manifest.get("mediaType") in INDEX_TYPES or "manifests" in manifest:
        images = [
            entry
            for entry in manifest.get("manifests") or []
            if (entry.get("annotations") or {}).get("vnd.docker.reference.type") != _ATTESTATION
        ]
        if len(images) != 1 or not DIGEST.match(str(images[0].get("digest") or "")):
            raise DiskStoreRefused("not_an_image", "a disk is a single image")
        manifest = _fetch_manifest(http, reg, repo, images[0]["digest"], token)
    if (
        manifest.get("mediaType", MANIFEST_TYPES[1]) not in MANIFEST_TYPES
        or "layers" not in manifest
    ):
        raise DiskStoreRefused("not_an_image", "a disk is a single image")
    blob_digests = [
        (manifest.get("config") or {}).get("digest"),
        *((layer or {}).get("digest") for layer in manifest["layers"]),
    ]
    if any(not DIGEST.match(str(item or "")) for item in blob_digests):
        raise DiskStoreRefused("not_an_image", "a disk is a single image")
    # Each blob is held once in the registry however many times the manifest
    # names it, so it is sized (and billed) once; and the count is capped, so
    # one report cannot keep an API worker reading sizes indefinitely.
    unique = list(dict.fromkeys(str(item) for item in blob_digests))
    if len(unique) > MAX_DISK_BLOBS:
        raise DiskStoreRefused("too_many_layers", "a disk image names too many blobs")
    size = sum(_blob_size(http, reg, repo, item, token) for item in unique)
    if size <= 0:
        raise DiskStoreRefused("empty_disk", "the disk image is empty")
    return size


def _referenced(conn, job_id: str, digest: str) -> bool:
    """Whether a disk of ``job_id`` with this digest is held, or not yet removed."""
    return (
        conn.execute(
            "SELECT 1 FROM instance_disks WHERE job_id = %s AND digest = %s AND purged_at IS NULL",
            (job_id, digest),
        ).fetchone()
        is not None
    )


def discard_unrecorded(
    reg: Registry, job_id: str, digest: str, *, attempt_number: int | None = None, client=None
) -> bool:
    """Delete a pushed image no disk records (its push was refused); True if it is gone.

    Never one that a disk of the instance names: a refused second report of a
    push already recorded must not remove the disk it recorded.
    """
    import httpx

    from db import _get_pg_pool

    with _get_pg_pool().connection() as conn:
        if _referenced(conn, job_id, digest):
            return False
    repo = repository(job_id) if attempt_number is None else run_repository(job_id, attempt_number)
    try:
        response = (client or httpx).delete(
            f"{reg.url}/v2/{repo}/manifests/{digest}",
            headers={"Authorization": f"Bearer {_api_token(reg, repo, ['delete'])}"},
            timeout=30,
        )
    except Exception as exc:
        log.warning("unrecorded disk %s of %s not removed: %s", digest, job_id, exc)
        return False
    return response.status_code in (202, 404)


def finish_store(conn, *, job_id: str, attempt_number: int, outcome: str, detail: str = "") -> None:
    conn.execute(
        """UPDATE disk_stores SET finished_at = clock_timestamp(), outcome = %s, detail = %s
            WHERE job_id = %s AND after_attempt_number = %s AND finished_at IS NULL""",
        (outcome, detail[:500], job_id, attempt_number),
    )


def _recorded(conn, *, job_id: str, attempt_id: str, host_id: str, digest: str):
    """The disk already recorded for this host's run with this digest, if any."""
    from stored_disks import stored_disk

    row = conn.execute(
        """SELECT d.disk_id FROM instance_disks d
             JOIN job_attempts a ON a.job_id = d.job_id
                                AND a.attempt_number = d.after_attempt_number
            WHERE a.job_id = %s AND a.attempt_id = %s AND a.host_id = %s AND d.digest = %s""",
        (job_id, attempt_id, host_id, digest),
    ).fetchone()
    if row is None:
        return None
    return stored_disk(conn, row["disk_id"] if isinstance(row, dict) else row[0])


def caller_attempt_number(conn, job_id: str, attempt_id: str, host_id: str) -> int | None:
    """The number of the caller's own run, for cleaning up a refused push of it."""
    row = conn.execute(
        """SELECT attempt_number FROM job_attempts
            WHERE job_id = %s AND attempt_id = %s AND host_id = %s""",
        (job_id, attempt_id, host_id),
    ).fetchone()
    if row is None:
        return None
    return int(row["attempt_number"] if isinstance(row, dict) else row[0])


def prepare_stored_report(
    conn, *, job_id: str, attempt_id: str, fencing_token: int, host_id: str, digest: str
):
    """What a ``/disks/stored`` report needs before the registry is read.

    An already-recorded push is returned as its disk. Otherwise the caller's
    run is validated and its number returned: the manifest is then read only
    from that run's repository, never from another run of the instance.
    """
    again = _recorded(conn, job_id=job_id, attempt_id=attempt_id, host_id=host_id, digest=digest)
    if again is not None:
        return again
    return _stopped_run(conn, job_id, attempt_id, fencing_token, host_id)


def record_push(
    conn,
    *,
    job_id: str,
    attempt_id: str,
    fencing_token: int,
    host_id: str,
    digest: str,
    size_bytes: int,
):
    """Hold the disk this host pushed for its stopped run (in the caller's transaction).

    A second report of a push already recorded returns that disk, even after a
    later run started: the host may not have heard the first answer.
    """
    from stored_disks import DiskRefused, record_stored_disk

    reg = registry()
    if reg is None:
        raise DiskStoreRefused("disk_registry_off", "no disk registry is configured")
    if not DIGEST.match(digest or ""):
        raise DiskStoreRefused("digest_invalid", "a disk digest is sha256:<64 hex>")
    again = _recorded(conn, job_id=job_id, attempt_id=attempt_id, host_id=host_id, digest=digest)
    if again is not None:
        return again
    number = _stopped_run(conn, job_id, attempt_id, fencing_token, host_id)
    try:
        disk = record_stored_disk(
            conn,
            job_id=job_id,
            attempt_number=number,
            image_ref=f"{reg.host}/{run_repository(job_id, number)}@{digest}",
            digest=digest,
            size_bytes=size_bytes,
            require_stopped=True,
        )
    except DiskRefused as exc:
        raise DiskStoreRefused("disk_refused", str(exc)) from exc
    finish_store(conn, job_id=job_id, attempt_number=number, outcome="stored")
    return disk


def renew_store(conn, *, job_id: str, attempt_id: str, fencing_token: int, host_id: str) -> None:
    """A host still working on (or queued behind) this store says so.

    Stores on one host run one at a time behind the agent's store lock, so a
    queued store may wait hours for an earlier push. Its wait began at the
    stop report; without this, :func:`expire_stale_stores` would give up on
    it while its host is still coming. ``requested_at`` is the last sign of
    life the expiry reads, so a live store renews it.
    """
    number = _stopped_run(conn, job_id, attempt_id, fencing_token, host_id)
    updated = conn.execute(
        """UPDATE disk_stores SET requested_at = clock_timestamp()
            WHERE job_id = %s AND after_attempt_number = %s AND finished_at IS NULL""",
        (job_id, number),
    ).rowcount
    if not updated:
        raise DiskStoreRefused("store_not_pending", "no store of this run is waiting")


def record_failure(
    conn, *, job_id: str, attempt_id: str, fencing_token: int, host_id: str, detail: str
) -> None:
    """The host could not store the disk and keeps the stopped container.

    The instance's held disk, when the run started from it, is carried forward
    as this stop's disk: the next run starts from it.
    """
    number = _stopped_run(conn, job_id, attempt_id, fencing_token, host_id)
    finish_store(conn, job_id=job_id, attempt_number=number, outcome="failed", detail=detail)
    _carry_forward(conn, job_id, number)


# ── Upkeep: stores that never finished, disks no longer held ──────────


def expire_stale_stores(conn) -> int:
    """Stores still unfinished after :data:`STORE_WAIT_S` fail; their instances carry their disk forward.

    The host that was storing went quiet: a start no longer waits for it, and
    the held disk (if the run started from it) is the stop's disk.
    """
    rows = conn.execute(
        """UPDATE disk_stores SET finished_at = clock_timestamp(), outcome = 'failed',
                  detail = 'the host did not finish storing the disk'
            WHERE finished_at IS NULL
              AND requested_at <= clock_timestamp() - make_interval(secs => %s)
        RETURNING job_id, after_attempt_number""",
        (STORE_WAIT_S,),
    ).fetchall()
    for row in rows:
        job_id, number = (
            (row["job_id"], row["after_attempt_number"]) if isinstance(row, dict) else row
        )
        _carry_forward(conn, str(job_id), int(number))
    return len(rows)


def purge_released(*, limit: int = 50, client=None) -> dict[str, int]:
    """Delete from the registry every disk image no longer held; returns counts.

    An image a held disk of the same instance still names (a disk carried
    forward) is left in place: the released row is marked removed, the image
    lives on as the held disk. The registry's garbage collection frees the
    blobs afterwards.
    """
    import httpx
    from psycopg.rows import dict_row

    from db import _get_pg_pool

    counts = {"expired": 0, "purged": 0, "kept": 0, "failed": 0}
    with _get_pg_pool().connection() as conn:
        counts["expired"] = expire_stale_stores(conn)
        conn.commit()
    reg = registry()
    if reg is None:
        return counts
    http = client or httpx
    with _get_pg_pool().connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        rows = cur.execute(
            """SELECT d.disk_id, d.job_id, d.after_attempt_number, d.digest,
                      EXISTS (SELECT 1 FROM instance_disks h
                               WHERE h.job_id = d.job_id AND h.digest = d.digest
                                 AND h.deleted_at IS NULL) AS still_held
                 FROM instance_disks d
                WHERE d.deleted_at IS NOT NULL AND d.purged_at IS NULL
                ORDER BY d.deleted_at LIMIT %s""",
            (limit,),
        ).fetchall()
        for row in rows:
            if row["still_held"]:
                cur.execute(
                    "UPDATE instance_disks SET purged_at = clock_timestamp() WHERE disk_id = %s",
                    (row["disk_id"],),
                )
                conn.commit()
                counts["kept"] += 1
                continue
            repo = run_repository(row["job_id"], int(row["after_attempt_number"]))
            token = _api_token(reg, repo, ["pull", "delete"])
            try:
                try:
                    manifest = _fetch_manifest(http, reg, repo, row["digest"], token)
                except Exception:
                    manifest = None
                children: list[str] = []
                if manifest is not None and (
                    manifest.get("mediaType") in INDEX_TYPES or "manifests" in manifest
                ):
                    children = [
                        str(entry.get("digest"))
                        for entry in manifest.get("manifests") or []
                        if (entry.get("annotations") or {}).get("vnd.docker.reference.type")
                        != _ATTESTATION
                        and DIGEST.match(str(entry.get("digest") or ""))
                    ]
                child_failed = False
                for child in children:
                    child_response = http.delete(
                        f"{reg.url}/v2/{repo}/manifests/{child}",
                        headers={"Authorization": f"Bearer {token}"},
                        timeout=30,
                    )
                    if child_response.status_code not in (202, 404):
                        child_failed = True
                        log.warning(
                            "disk purge %s: child manifest HTTP %s",
                            row["disk_id"],
                            child_response.status_code,
                        )
                        break
                if child_failed:
                    counts["failed"] += 1
                    continue
                response = http.delete(
                    f"{reg.url}/v2/{repo}/manifests/{row['digest']}",
                    headers={"Authorization": f"Bearer {token}"},
                    timeout=30,
                )
            except Exception as exc:
                counts["failed"] += 1
                log.warning("disk purge %s: %s", row["disk_id"], exc)
                continue
            if response.status_code in (202, 404):
                cur.execute(
                    "UPDATE instance_disks SET purged_at = clock_timestamp() WHERE disk_id = %s",
                    (row["disk_id"],),
                )
                conn.commit()
                counts["purged"] += 1
            else:
                counts["failed"] += 1
                log.warning("disk purge %s: HTTP %s", row["disk_id"], response.status_code)
    return counts
