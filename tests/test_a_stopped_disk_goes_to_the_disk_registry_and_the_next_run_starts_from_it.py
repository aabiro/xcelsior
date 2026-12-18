"""A stopped run's disk goes to the disk registry, and the next run starts from it, on any host.

The owner's Phase 5 decisions (2026-12-18): a stopped disk is not pinned to its
host; it leaves as an image through the same path for every stop and is
restored onto whichever matching host takes the next run. The registry is an
open-source registry on a self-hosted S3 store; it trusts only tokens the API
signs, each for one instance's repository and only what its holder may do.

Real PostgreSQL, the real agent routes, lifecycle and placement. The registry's
HTTP API is answered by :class:`Registry` below, which keeps real manifests and
checks every token's signature and grant the way the registry's token auth
does; ``test_the_agent_stores_a_stopped_disk_and_starts_the_next_run_from_it``
runs the same path against a real registry. No Stripe calls, no real payments.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import secrets
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("XCELSIOR_ENV", "test")

import httpx
import jwt
import pytest
from cryptography import x509

import control_plane.disk_store as disk_store
from billing import get_billing_engine
from control_plane.attempts import report_attempt_status
from control_plane.db import run_transaction
from control_plane.scheduler.reservation import HostNotEligible
from db import _get_pg_pool
from rate_quote import refresh_pending_funding
from stored_disks import held_disk
from tests._paid_fleet import claim, paid_fleet, reserve, start, submit  # noqa: F401  (fixture)
from tests.test_agent_v2 import client

HOST = "disks.xcelsior.test"
_ROOT = Path(__file__).resolve().parents[1]


def _keys_module():
    spec = importlib.util.spec_from_file_location(
        "disk_registry_token_keys", _ROOT / "api" / "scripts" / "disk_registry_token_keys.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Registry:
    """The registry's manifest API, with its token check: signature, issuer, audience, grant."""

    def __init__(self, cert_path: Path):
        self.public_key = x509.load_pem_x509_certificate(cert_path.read_bytes()).public_key()
        self.manifests: dict[tuple[str, str], bytes] = {}
        self.blobs: dict[str, int] = {}
        self.deleted: list[tuple[str, str]] = []

    def push(self, repo: str, *, layers: list[int], config: int = 1234) -> tuple[str, int]:
        """Hold a real image manifest; returns (digest, size of its config and layers)."""
        body = json.dumps(
            {
                "schemaVersion": 2,
                "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
                "config": {
                    "mediaType": "application/vnd.docker.container.image.v1+json",
                    "size": config,
                    "digest": "sha256:" + secrets.token_hex(32),
                },
                "layers": [
                    {
                        "mediaType": "application/vnd.docker.image.rootfs.diff.tar.gzip",
                        "size": size,
                        "digest": "sha256:" + secrets.token_hex(32),
                    }
                    for size in layers
                ],
            }
        ).encode()
        digest = "sha256:" + hashlib.sha256(body).hexdigest()
        self.manifests[(repo, digest)] = body
        manifest = json.loads(body)
        self.blobs[manifest["config"]["digest"]] = config
        for layer in manifest["layers"]:
            self.blobs[layer["digest"]] = layer["size"]
        return digest, config + sum(layers)

    def _granted(self, headers: dict, repo: str, action: str) -> bool:
        token = headers["Authorization"].removeprefix("Bearer ")
        claims = jwt.decode(
            token,
            self.public_key,
            algorithms=["ES256"],
            audience="xcelsior-disks",
            issuer="xcelsior-api",
        )
        return any(
            entry == {"type": "repository", "name": repo, "actions": entry["actions"]}
            and action in entry["actions"]
            for entry in claims["access"]
        )

    def _path(self, url: str) -> tuple[str, str]:
        rest = url.removeprefix(f"https://{HOST}/v2/")
        repo, _, digest = rest.partition("/manifests/")
        return repo, digest

    def head(self, url, headers=None, timeout=None):
        repo, _, digest = url.removeprefix(f"https://{HOST}/v2/").partition("/blobs/")
        if not self._granted(headers, repo, "pull"):
            return SimpleNamespace(status_code=401, headers={}, raise_for_status=_raise(401))
        size = self.blobs.get(digest)
        if size is None:
            return SimpleNamespace(status_code=404, headers={}, raise_for_status=_raise(404))
        return SimpleNamespace(
            status_code=200,
            headers={"Content-Length": str(size)},
            raise_for_status=lambda: None,
        )

    def get(self, url, headers=None, timeout=None):
        repo, digest = self._path(url)
        if not self._granted(headers, repo, "pull"):
            return SimpleNamespace(status_code=401, content=b"", raise_for_status=_raise(401))
        body = self.manifests.get((repo, digest))
        if body is None:
            return SimpleNamespace(status_code=404, content=b"", raise_for_status=_raise(404))
        return SimpleNamespace(status_code=200, content=body, raise_for_status=lambda: None)

    def delete(self, url, headers=None, timeout=None):
        repo, digest = self._path(url)
        if not self._granted(headers, repo, "delete"):
            return SimpleNamespace(status_code=401)
        if self.manifests.pop((repo, digest), None) is None:
            return SimpleNamespace(status_code=404)
        self.deleted.append((repo, digest))
        return SimpleNamespace(status_code=202)


def _raise(code: int):
    def raise_for_status():
        raise httpx.HTTPStatusError(
            f"HTTP {code}", request=httpx.Request("GET", "https://x"), response=httpx.Response(code)
        )

    return raise_for_status


@pytest.fixture
def registry(tmp_path, monkeypatch):
    key_path, cert_path = _keys_module().make(tmp_path / "keys")
    monkeypatch.setenv("XCELSIOR_DISK_REGISTRY", HOST)
    monkeypatch.delenv("XCELSIOR_DISK_REGISTRY_URL", raising=False)
    monkeypatch.setenv("XCELSIOR_DISK_REGISTRY_TOKEN_KEY_FILE", str(key_path))
    monkeypatch.setenv("XCELSIOR_DISK_REGISTRY_TOKEN_CERT_FILE", str(cert_path))
    fake = Registry(cert_path)
    monkeypatch.setattr(httpx, "get", fake.get)
    monkeypatch.setattr(httpx, "head", fake.head)
    monkeypatch.setattr(httpx, "delete", fake.delete)
    return fake


def _report(args: dict, status: str, **extra):
    response = client.post("/agent/v2/attempts/status", json={**args, "status": status, **extra})
    assert response.status_code == 200, response.text


def _disks(path: str, args: dict, **extra):
    return client.post(f"/agent/v2/disks/{path}", json={**args, **extra})


def _running(fleet) -> tuple[str, dict]:
    job = submit(fleet)
    _, args = start(fleet, reserve(fleet, claim(fleet)))
    return job["job_id"], args


def _stopped_storing(fleet) -> tuple[str, dict]:
    job_id, args = _running(fleet)
    _report(args, "stopped", detail={"disk": "storing"})
    return job_id, args


def _store(
    registry: Registry, job_id: str, args: dict, layers=(4 * 10**9,), attempt_number: int = 1
) -> tuple[str, int]:
    digest, size = registry.push(
        disk_store.run_repository(job_id, attempt_number), layers=list(layers)
    )
    stored = _disks("stored", args, digest=digest)
    assert stored.status_code == 200, stored.text
    assert stored.json()["size_bytes"] == size
    return digest, size


def _next_run(fleet, job_id: str) -> dict:
    assert get_billing_engine().start_instance(job_id)["started"] is True
    refresh_pending_funding(scope_gpu_models=[fleet["model"]])
    _, args = start(fleet, reserve(fleet, claim(fleet)))
    return args


def _store_row(job_id: str) -> tuple:
    with _get_pg_pool().connection() as conn:
        return conn.execute(
            "SELECT after_attempt_number, finished_at IS NOT NULL, outcome, detail "
            "FROM disk_stores WHERE job_id = %s ORDER BY after_attempt_number DESC LIMIT 1",
            (job_id,),
        ).fetchone()


def _disk_rows(job_id: str) -> list[tuple]:
    with _get_pg_pool().connection() as conn:
        return conn.execute(
            "SELECT after_attempt_number, digest, deleted_reason, purged_at IS NOT NULL "
            "FROM instance_disks WHERE job_id = %s ORDER BY after_attempt_number",
            (job_id,),
        ).fetchall()


def test_a_registry_token_names_one_repository_and_only_what_its_holder_may_do(registry):
    reg = disk_store.registry()
    token = disk_store.mint_token(reg, subject="host-a", repo="disks/" + "a" * 40, actions=["pull"])
    header = jwt.get_unverified_header(token)
    assert header["alg"] == "ES256"
    assert header["x5c"], "the registry verifies the token with the certificate it carries"
    claims = jwt.decode(
        token,
        registry.public_key,
        algorithms=["ES256"],
        audience="xcelsior-disks",
        issuer="xcelsior-api",
    )
    assert claims["sub"] == "host-a"
    assert claims["access"] == [
        {"type": "repository", "name": "disks/" + "a" * 40, "actions": ["pull"]}
    ]
    assert claims["exp"] - claims["iat"] == disk_store.TOKEN_TTL_S
    assert disk_store.repository("job-1") != disk_store.repository("job-2")
    assert disk_store.repository("job-1").startswith("disks/")


def test_only_the_host_whose_run_just_stopped_gets_a_token_to_push_its_disk(
    paid_fleet, registry  # noqa: F811
):
    job_id, args = _running(paid_fleet)
    refused = _disks("grant", args)
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "run_not_stopped"

    _report(args, "stopped", detail={"disk": "storing"})
    granted = _disks("grant", args)
    assert granted.status_code == 200, granted.text
    body = granted.json()
    assert body["registry"] == HOST
    assert body["repository"] == disk_store.run_repository(job_id, 1)
    assert body["tag"] == "run-1"
    assert granted.headers["cache-control"] == "no-store"
    claims = jwt.decode(
        body["token"],
        registry.public_key,
        algorithms=["ES256"],
        audience="xcelsior-disks",
        issuer="xcelsior-api",
    )
    assert claims["sub"] == args["host_id"]
    assert claims["access"][0]["actions"] == ["pull", "push"]

    other = _disks("grant", {**args, "host_id": "someone-else"})
    assert other.json()["error"]["code"] == "not_this_hosts_run"
    stale = _disks("grant", {**args, "fencing_token": args["fencing_token"] + 1})
    assert stale.json()["error"]["code"] == "not_this_hosts_run"


def test_with_no_registry_a_stop_keeps_its_container_as_before(
    paid_fleet, monkeypatch
):  # noqa: F811
    monkeypatch.delenv("XCELSIOR_DISK_REGISTRY", raising=False)
    job_id, args = _running(paid_fleet)
    _report(args, "stopped")
    off = _disks("grant", args)
    assert off.status_code == 503
    assert off.json()["error"]["code"] == "disk_registry_off"
    assert get_billing_engine().start_instance(job_id)["started"] is True


def test_a_start_waits_for_the_disk_being_stored_then_the_next_run_starts_from_it(
    paid_fleet, registry  # noqa: F811
):
    job_id, args = _stopped_storing(paid_fleet)
    waiting = get_billing_engine().start_instance(job_id)
    assert waiting["started"] is False and waiting["reason"] == "disk_being_stored"

    digest, size = _store(registry, job_id, args, layers=(3 * 10**9, 2 * 10**9))
    assert _store_row(job_id) == (1, True, "stored", "")
    again = _disks("stored", args, digest=digest)
    assert again.status_code == 200, "a second report of the same push is the same disk"
    with _get_pg_pool().connection() as conn:
        disk = held_disk(conn, job_id)
    assert disk.digest == digest and disk.size_bytes == size == 5 * 10**9 + 1234
    assert disk.image_ref == f"{HOST}/{disk_store.run_repository(job_id, 1)}@{digest}"
    assert again.json()["disk_id"] == disk.disk_id

    assert get_billing_engine().start_instance(job_id)["started"] is True
    refresh_pending_funding(scope_gpu_models=[paid_fleet["model"]])
    placed = reserve(paid_fleet, claim(paid_fleet))
    lease = client.post(
        "/agent/v2/leases/claim",
        json={
            "lease_id": placed.lease_id,
            "job_id": job_id,
            "attempt_id": placed.attempt_id,
            "host_id": paid_fleet["host"],
            "fencing_token": placed.fencing_token,
            "worker_session_id": "disk-test",
        },
    )
    assert lease.status_code == 200, lease.text
    restore = lease.json()["restore_disk"]
    assert restore["image"] == disk.image_ref and restore["digest"] == digest
    claims = jwt.decode(
        restore["token"],
        registry.public_key,
        algorithms=["ES256"],
        audience="xcelsior-disks",
        issuer="xcelsior-api",
    )
    assert claims["access"] == [
        {"type": "repository", "name": disk_store.run_repository(job_id, 1), "actions": ["pull"]}
    ]


def test_a_host_that_cannot_restore_a_disk_is_never_given_an_instance_that_holds_one(
    paid_fleet, registry  # noqa: F811
):
    job_id, args = _stopped_storing(paid_fleet)
    _store(registry, job_id, args)
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE hosts SET capabilities = capabilities - 'disk_restore' WHERE host_id = %s",
            (paid_fleet["host"],),
        )
    assert get_billing_engine().start_instance(job_id)["started"] is True
    refresh_pending_funding(scope_gpu_models=[paid_fleet["model"]])
    with pytest.raises(HostNotEligible) as refused:
        reserve(paid_fleet, claim(paid_fleet))
    assert refused.value.details["filter_reason"] == "disk_restore_unavailable"


def test_a_stop_whose_disk_could_not_be_stored_keeps_the_disk_its_run_started_from(
    paid_fleet, registry  # noqa: F811
):
    job_id, first = _stopped_storing(paid_fleet)
    digest, _ = _store(registry, job_id, first)
    second = _next_run(paid_fleet, job_id)
    _report(second, "stopped", detail={"disk": "storing"})
    failed = _disks("failed", second, detail="push failed")
    assert failed.status_code == 200, failed.text
    assert _store_row(job_id) == (2, True, "failed", "push failed")

    rows = _disk_rows(job_id)
    assert rows == [(1, digest, "replaced", False), (2, digest, None, False)]
    with _get_pg_pool().connection() as conn:
        carried = held_disk(conn, job_id)
        stopped_at = conn.execute(
            "SELECT ended_at FROM job_attempts WHERE attempt_id = %s", (second["attempt_id"],)
        ).fetchone()[0]
    assert carried.stopped_at == stopped_at, "locked from the second stop"

    counts = disk_store.purge_released()
    assert counts["kept"] == 1 and counts["purged"] == 0
    assert registry.deleted == [], "the image is still the instance's disk"
    assert _disk_rows(job_id)[0][3] is True
    assert get_billing_engine().start_instance(job_id)["started"] is True


def test_a_run_that_stops_with_nothing_stored_carries_the_disk_forward(
    paid_fleet, registry  # noqa: F811
):
    job_id, first = _stopped_storing(paid_fleet)
    digest, _ = _store(registry, job_id, first)
    second = _next_run(paid_fleet, job_id)
    _report(second, "stopped")
    assert [row[:3] for row in _disk_rows(job_id)] == [
        (1, digest, "replaced"),
        (2, digest, None),
    ]


def test_a_start_that_never_ran_leaves_the_instance_stopped_with_its_disk(
    paid_fleet, registry  # noqa: F811
):
    job_id, first = _stopped_storing(paid_fleet)
    digest, _ = _store(registry, job_id, first)
    assert get_billing_engine().start_instance(job_id)["started"] is True
    refresh_pending_funding(scope_gpu_models=[paid_fleet["model"]])
    placed = reserve(paid_fleet, claim(paid_fleet))
    args = dict(
        job_id=job_id,
        attempt_id=placed.attempt_id,
        host_id=paid_fleet["host"],
        fencing_token=placed.fencing_token,
    )
    run_transaction(lambda conn: report_attempt_status(conn, status="lease_claimed", **args))
    run_transaction(
        lambda conn: report_attempt_status(
            conn, status="failed", failure_code="disk_restore_failed", **args
        )
    )
    with _get_pg_pool().connection() as conn:
        status = conn.execute("SELECT status FROM jobs WHERE job_id = %s", (job_id,)).fetchone()[0]
        disk = held_disk(conn, job_id)
    assert status == "stopped"
    assert disk is not None and disk.digest == digest and disk.after_attempt_number == 1


def test_with_no_registry_an_instance_holding_a_disk_is_not_started_without_it(
    paid_fleet, registry, monkeypatch  # noqa: F811
):
    """Turning the registry off must not start a stored instance from its image.

    Its disk would stay held and billed while the run ignored it. The start is
    refused while the registry is off; a start accepted just before it went
    off gets a restore grant no agent can use, so the run fails before it
    begins and the instance stays stopped with its disk.
    """
    job_id, args = _stopped_storing(paid_fleet)
    digest, _ = _store(registry, job_id, args)

    monkeypatch.delenv("XCELSIOR_DISK_REGISTRY")
    refused = get_billing_engine().start_instance(job_id)
    assert refused["started"] is False and refused["reason"] == "disk_registry_unavailable"

    monkeypatch.setenv("XCELSIOR_DISK_REGISTRY", HOST)
    assert get_billing_engine().start_instance(job_id)["started"] is True
    refresh_pending_funding(scope_gpu_models=[paid_fleet["model"]])
    placed = reserve(paid_fleet, claim(paid_fleet))
    monkeypatch.delenv("XCELSIOR_DISK_REGISTRY")
    lease = client.post(
        "/agent/v2/leases/claim",
        json={
            "lease_id": placed.lease_id,
            "job_id": job_id,
            "attempt_id": placed.attempt_id,
            "host_id": paid_fleet["host"],
            "fencing_token": placed.fencing_token,
            "worker_session_id": "disk-test",
        },
    )
    assert lease.status_code == 200, lease.text
    assert lease.json()["restore_disk"] == {"unavailable": "disk_registry_unavailable"}
    run = dict(
        job_id=job_id,
        attempt_id=placed.attempt_id,
        host_id=paid_fleet["host"],
        fencing_token=placed.fencing_token,
    )
    run_transaction(
        lambda conn: report_attempt_status(
            conn, status="failed", failure_code="disk_restore_failed", **run
        )
    )
    with _get_pg_pool().connection() as conn:
        status = conn.execute("SELECT status FROM jobs WHERE job_id = %s", (job_id,)).fetchone()[0]
        disk = held_disk(conn, job_id)
    assert status == "stopped"
    assert disk is not None and disk.digest == digest


def test_a_run_that_never_ran_still_ends_an_instance_with_no_disk(paid_fleet):  # noqa: F811
    job = submit(paid_fleet)
    placed = reserve(paid_fleet, claim(paid_fleet))
    args = dict(
        job_id=job["job_id"],
        attempt_id=placed.attempt_id,
        host_id=paid_fleet["host"],
        fencing_token=placed.fencing_token,
    )
    run_transaction(lambda conn: report_attempt_status(conn, status="lease_claimed", **args))
    run_transaction(
        lambda conn: report_attempt_status(
            conn, status="failed", failure_code="gpu_shared_busy", **args
        )
    )
    with _get_pg_pool().connection() as conn:
        status = conn.execute(
            "SELECT status FROM jobs WHERE job_id = %s", (job["job_id"],)
        ).fetchone()[0]
    assert status == "failed"


def test_a_restart_of_a_running_instance_starts_fresh_and_lets_its_disk_go(
    paid_fleet, registry  # noqa: F811
):
    job_id, first = _stopped_storing(paid_fleet)
    _store(registry, job_id, first)
    second = _next_run(paid_fleet, job_id)
    restarted = get_billing_engine().restart_instance(job_id)
    assert restarted.get("restarted"), restarted
    _report(second, "stopped")
    with _get_pg_pool().connection() as conn:
        status = conn.execute("SELECT status FROM jobs WHERE job_id = %s", (job_id,)).fetchone()[0]
        assert held_disk(conn, job_id) is None
    assert status == "queued"
    assert _disk_rows(job_id)[0][2] == "replaced"


def test_a_disk_no_longer_held_is_deleted_from_the_registry(paid_fleet, registry):  # noqa: F811
    job_id, args = _stopped_storing(paid_fleet)
    digest, _ = _store(registry, job_id, args)
    assert disk_store.purge_released()["purged"] == 0
    with _get_pg_pool().connection() as conn:
        conn.execute("UPDATE jobs SET status = 'terminated' WHERE job_id = %s", (job_id,))
    assert _disk_rows(job_id) == [(1, digest, "ended", False)]
    assert disk_store.purge_released()["purged"] == 1
    assert registry.deleted == [(disk_store.run_repository(job_id, 1), digest)]
    assert _disk_rows(job_id) == [(1, digest, "ended", True)]


def test_a_push_the_control_plane_refuses_is_removed_from_the_registry(
    paid_fleet, registry  # noqa: F811
):
    job_id, first = _stopped_storing(paid_fleet)
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE disk_stores SET requested_at = requested_at - interval '7 hours' "
            "WHERE job_id = %s",
            (job_id,),
        )
    assert disk_store.purge_released()["expired"] == 1
    assert _store_row(job_id)[1:3] == (True, "failed")
    _next_run(paid_fleet, job_id)

    late, _ = registry.push(disk_store.run_repository(job_id, 1), layers=[10**9])
    refused = _disks("stored", first, digest=late)
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "run_not_latest"
    assert registry.deleted == [(disk_store.run_repository(job_id, 1), late)]
    assert _disk_rows(job_id) == []


def test_a_store_still_being_pushed_renews_its_wait(paid_fleet, registry):  # noqa: F811
    job_id, args = _stopped_storing(paid_fleet)
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE disk_stores SET requested_at = requested_at - interval '7 hours' "
            "WHERE job_id = %s",
            (job_id,),
        )
    progress = client.post("/agent/v2/disks/progress", json=args)
    assert progress.status_code == 200, progress.text
    assert disk_store.purge_released()["expired"] == 0, "a live store is not given up on"
    assert _store_row(job_id)[1:3] == (False, None), "the store is still unfinished"


def test_a_manifest_repeating_one_blob_bills_it_once(paid_fleet, registry):  # noqa: F811
    job_id, args = _stopped_storing(paid_fleet)
    repo = disk_store.run_repository(job_id, 1)
    digest, _size = registry.push(repo, layers=[1000], config=100)
    body = json.loads(registry.manifests[(repo, digest)])
    body["layers"] = [body["layers"][0]] * 3
    raw = json.dumps(body).encode()
    repeated = "sha256:" + hashlib.sha256(raw).hexdigest()
    registry.manifests[(repo, repeated)] = raw
    stored = _disks("stored", args, digest=repeated)
    assert stored.status_code == 200, stored.text
    assert stored.json()["size_bytes"] == 1100, "a blob named three times is held once"


def test_a_digest_the_registry_does_not_hold_is_never_recorded(paid_fleet, registry):  # noqa: F811
    job_id, args = _stopped_storing(paid_fleet)
    unknown = _disks("stored", args, digest="sha256:" + "0" * 64)
    assert unknown.status_code == 409
    assert unknown.json()["error"]["code"] == "manifest_unknown"
    assert _disk_rows(job_id) == []
    assert _store_row(job_id) == (1, False, None, "")


def test_a_stopped_instance_shows_its_disk_and_what_it_costs_now(
    paid_fleet, registry
):  # noqa: F811
    from stored_disks import SECONDS_PER_MONTH, slice_micros

    job_id, first = _stopped_storing(paid_fleet)
    shown = client.get(f"/instance/{job_id}")
    assert shown.status_code == 200, shown.text
    assert shown.json()["instance"]["stop_keeps_disk"] is True
    assert shown.json()["instance"]["stored_disk"] == {"state": "storing"}

    _, size = _store(registry, job_id, first)
    with _get_pg_pool().connection() as conn:
        disk = held_disk(conn, job_id)
    assert client.get(f"/instance/{job_id}").json()["instance"]["stored_disk"] == {
        "state": "stored",
        "size_bytes": size,
        "rate_micros_per_gb_month": disk.locked_rate_micros,
        "monthly_micros": slice_micros(disk.locked_rate_micros, size, SECONDS_PER_MONTH),
        "locked": True,
        "lock_until": disk.lock_until.isoformat(),
        "last_store_failed": False,
    }

    second = _next_run(paid_fleet, job_id)
    _report(second, "stopped", detail={"disk": "storing"})
    assert _disks("failed", second, detail="push failed").status_code == 200
    shown = client.get(f"/instance/{job_id}").json()["instance"]["stored_disk"]
    assert shown["state"] == "stored" and shown["last_store_failed"] is True
