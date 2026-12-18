"""The agent stores a stopped run's disk in the disk registry and starts the next run from it.

Agent 2.6.3 and the owner's Phase 5 decisions (2026-12-18): a stop that keeps
its container commits it and pushes it to the disk registry with a token for
that one instance's repository, in a docker config of its own; a run that comes
with a stored disk pulls it the same way and starts from it, and one that
cannot restore it never starts, so the instance stays stopped with its disk.

The first tests drive the agent's own code with the control plane's answers and
Docker's output given to it. The last one runs it all for real, once for each
registry image this machine already has (``registry:3.0.0``, the one the
infrastructure template runs, and ``registry:2``) with ``alpine:3``: a registry
with token auth on loopback, the real agent routes on the test database, a real
container committed, pushed, pulled and started, then deleted from the
registry. It never pulls an image; without them it is skipped.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("XCELSIOR_HOST_ID", "test-host-v2")
os.environ.setdefault("XCELSIOR_API_URL", "http://localhost:9500")
os.environ.setdefault("XCELSIOR_ENV", "test")

import worker_agent  # noqa: E402
from tests._paid_fleet import paid_fleet  # noqa: E402,F401  (fixture)

REGISTRY = "disks.xcelsior.test"
REPO = "disks/" + "ab" * 20 + "/run-1"
DIGEST = "sha256:" + "cd" * 32


def _resp(status_code=200, body=None):
    return SimpleNamespace(status_code=status_code, json=lambda: body or {})


def _stop_cmd(**args):
    return {
        "command_id": "cmd-stop-disk",
        "command": "stop_attempt",
        "job_id": "job-1",
        "attempt_id": "att-1",
        "fencing_token": 7,
        "args": {
            "job_id": "job-1",
            "lease_id": "lease-1",
            "attempt_id": "att-1",
            "fencing_token": 7,
            "preserve": True,
            **args,
        },
    }


@pytest.fixture
def authority(tmp_path, monkeypatch):
    monkeypatch.setattr(worker_agent, "_V2_JOURNAL_PATH", str(tmp_path / "v2.json"))
    monkeypatch.setattr(worker_agent, "_DISK_STORES_PATH", str(tmp_path / "disk-stores.json"))
    auth = {
        "lease_id": "lease-1",
        "job_id": "job-1",
        "attempt_id": "att-1",
        "fencing_token": 7,
        "renewal_ttl_sec": 300,
        "container_name": "xcl-job-1-att-1",
        "stop": threading.Event(),
    }
    with worker_agent._v2_attempts_lock:
        worker_agent._v2_attempts["job-1"] = auth
        worker_agent._v2_completed_commands.clear()
    yield tmp_path
    with worker_agent._v2_attempts_lock:
        worker_agent._v2_attempts.clear()
        worker_agent._v2_completed_commands.clear()


def _stop(cmd, started):
    events = []

    def fake_post(url, json=None, headers=None, timeout=None):
        events.append(("post", url, json))
        return _resp(200, {"ok": True})

    def fake_run(argv, **kwargs):
        events.append(("docker", list(argv)))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with (
        mock.patch.object(worker_agent.requests, "post", fake_post),
        mock.patch.object(
            worker_agent, "_v2_container_state", return_value=("running", -1, "att-1")
        ),
        mock.patch.object(worker_agent.subprocess, "run", fake_run),
        mock.patch.object(
            worker_agent,
            "_disk_store_start",
            lambda entry: (started.append(entry), events.append(("store", entry))),
        ),
    ):
        worker_agent.handle_stop_attempt(cmd)
    return events


def test_a_stop_that_asks_says_its_disk_is_being_stored_and_stores_it_after_the_ack(authority):
    started: list = []
    events = _stop(_stop_cmd(store_disk=True), started)
    reports = [
        body
        for kind, *rest in events
        if kind == "post"
        for url, body in [rest]
        if "/attempts/status" in url
    ]
    assert reports == [
        {
            "job_id": "job-1",
            "attempt_id": "att-1",
            "host_id": worker_agent.HOST_ID,
            "fencing_token": 7,
            "status": "stopped",
            "detail": {"disk": "storing"},
        }
    ]
    entry = {
        "job_id": "job-1",
        "attempt_id": "att-1",
        "fencing_token": 7,
        "container_name": "xcl-job-1-att-1",
    }
    assert started == [entry]
    ack = next(i for i, e in enumerate(events) if e[0] == "post" and e[1].endswith("/ack"))
    assert ack < events.index(("store", entry)), "the store starts once the stop is acknowledged"
    assert json.loads((authority / "disk-stores.json").read_text()) == {"job-1:att-1": entry}


def test_a_stop_that_does_not_ask_says_nothing_about_a_disk(authority):
    started: list = []
    events = _stop(_stop_cmd(), started)
    reports = [
        rest[1] for kind, *rest in events if kind == "post" and "/attempts/status" in rest[0]
    ]
    assert reports and "detail" not in reports[0]
    assert started == []
    assert not (authority / "disk-stores.json").exists()


def _entry(**extra):
    return {
        "job_id": "job-1",
        "attempt_id": "att-1",
        "fencing_token": 7,
        "container_name": "xcl-job-1-att-1",
        **extra,
    }


def _store_with(posts: dict, *, push_rc=0, entry=None):
    """Run one try with the control plane's answers in ``posts``; returns (outcome, calls)."""
    calls = []

    def fake_post(path, payload, timeout=10):
        calls.append(("post", path, payload))
        return posts[path]

    def fake_run(argv, **kwargs):
        calls.append(("docker", list(argv)))
        if argv[1:2] == ["--config"]:
            config = Path(argv[2]) / "config.json"
            calls.append(("config", json.loads(config.read_text()), oct(config.stat().st_mode)))
            if argv[3] == "push":
                out = f"run-1: digest: {DIGEST} size: 1234\n" if push_rc == 0 else "denied\n"
                return SimpleNamespace(returncode=push_rc, stdout=out, stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with (
        mock.patch.object(worker_agent, "_v2_post", fake_post),
        mock.patch.object(worker_agent.subprocess, "run", fake_run),
    ):
        outcome = worker_agent._store_disk_once(entry or _entry())
    return outcome, calls


GRANT = _resp(
    200,
    {"ok": True, "registry": REGISTRY, "repository": REPO, "tag": "run-1", "token": "tok-1"},
)


def test_a_store_commits_pushes_with_a_token_of_its_own_and_removes_the_container(authority):
    grant, stored = GRANT, _resp(200, {"ok": True, "disk_id": "dsk-1"})
    outcome, calls = _store_with(
        {
            "/agent/v2/disks/grant": (200, grant.json()),
            "/agent/v2/disks/stored": (200, stored.json()),
        }
    )
    assert outcome == "stored"
    docker = [c[1] for c in calls if c[0] == "docker"]
    ref = f"{REGISTRY}/{REPO}:run-1"
    assert docker[0] == ["docker", "commit", "xcl-job-1-att-1", ref]
    assert docker[1][0:2] == ["docker", "--config"] and docker[1][3:] == ["push", ref]
    config = next(c for c in calls if c[0] == "config")
    assert config[1] == {"auths": {REGISTRY: {"registrytoken": "tok-1"}}}
    assert config[2].endswith("600")
    assert not Path(docker[1][2]).exists(), "the token's config is removed after the push"
    assert ["docker", "rmi", ref] in docker
    assert docker[-1] == ["docker", "rm", "xcl-job-1-att-1"]
    stored_post = next(c for c in calls if c[0] == "post" and c[1] == "/agent/v2/disks/stored")
    assert stored_post[2] == {
        "job_id": "job-1",
        "attempt_id": "att-1",
        "host_id": worker_agent.HOST_ID,
        "fencing_token": 7,
        "digest": DIGEST,
    }


def test_a_disk_already_pushed_is_only_reported_again(authority):
    outcome, calls = _store_with(
        {"/agent/v2/disks/stored": (200, {"ok": True})}, entry=_entry(digest=DIGEST)
    )
    assert outcome == "stored"
    assert [c[1] for c in calls if c[0] == "docker"] == [["docker", "rm", "xcl-job-1-att-1"]]


def test_a_push_that_fails_keeps_the_container_and_is_tried_again(authority):
    outcome, calls = _store_with({"/agent/v2/disks/grant": (200, GRANT.json())}, push_rc=1)
    assert outcome == "retry"
    docker = [c[1] for c in calls if c[0] == "docker"]
    assert ["docker", "rm", "xcl-job-1-att-1"] not in docker
    assert not any(c[1] == "/agent/v2/disks/stored" for c in calls if c[0] == "post")


def test_a_run_that_is_no_longer_the_latest_is_dropped_without_a_push(authority):
    outcome, calls = _store_with(
        {"/agent/v2/disks/grant": (409, {"ok": False, "error": {"code": "run_not_latest"}})}
    )
    assert outcome == "dropped"
    assert not any(c[0] == "docker" for c in calls)


def test_a_store_that_cannot_be_done_tells_the_control_plane_and_keeps_the_container(
    authority, monkeypatch
):
    monkeypatch.setattr(worker_agent, "DISK_STORE_TRIES", 2)
    monkeypatch.setattr(worker_agent, "DISK_STORE_RETRY_S", 0)
    worker_agent._disk_store_update(_entry())
    posts = []

    def fake_post(path, payload, timeout=10):
        posts.append((path, payload))
        if path == "/agent/v2/disks/grant":
            return 200, GRANT.json()
        return 200, {"ok": True}

    with (
        mock.patch.object(worker_agent, "_v2_post", fake_post),
        mock.patch.object(
            worker_agent.subprocess,
            "run",
            lambda argv, **k: SimpleNamespace(returncode=1, stdout="", stderr="disk full"),
        ),
    ):
        worker_agent._store_disk(_entry())
    failed = [p for path, p in posts if path == "/agent/v2/disks/failed"]
    assert failed and failed[0]["detail"] == "the disk could not be stored"
    assert json.loads((authority / "disk-stores.json").read_text()) == {}


def test_a_store_carries_on_after_an_agent_restart(authority):
    pushed = _entry(digest=DIGEST)
    worker_agent._disk_store_update(pushed)
    worker_agent._disk_store_update(_entry())
    started = []
    with mock.patch.object(worker_agent, "_disk_store_start", started.append):
        assert worker_agent.resume_disk_stores() == 1
    assert started == [pushed], "a digest already pushed is never forgotten"


def test_a_restore_that_is_not_one_instances_disk_in_the_registry_is_refused():
    good = {
        "registry": REGISTRY,
        "image": f"{REGISTRY}/{REPO}@{DIGEST}",
        "digest": DIGEST,
        "token": "tok-pull",
    }
    for bad in (
        {**good, "image": f"evil.example/{REPO}@{DIGEST}"},
        {**good, "image": f"{REGISTRY}/library/ubuntu@{DIGEST}"},
        {**good, "image": f"{REGISTRY}/{REPO}:latest"},
        {**good, "digest": "sha256:" + "ef" * 32},
        {**good, "token": ""},
        {**good, "registry": "a b"},
        # A held disk with no registry to restore it from (disk_store.restore_grant).
        {"unavailable": "disk_registry_unavailable"},
    ):
        assert worker_agent._prepare_disk_restore(bad) is None, bad
    image, config = worker_agent._prepare_disk_restore(good)
    try:
        assert image == good["image"]
        held = json.loads((Path(config) / "config.json").read_text())
        assert held == {"auths": {REGISTRY: {"registrytoken": "tok-pull"}}}
    finally:
        shutil.rmtree(config)


def test_a_run_whose_disk_cannot_be_restored_never_starts(tmp_path):
    config = tmp_path / "pull-config"
    config.mkdir()
    job = {
        "job_id": "job-1",
        "name": "job-1",
        "image": f"{REGISTRY}/{REPO}@{DIGEST}",
        "require_image_signature": True,
        "_disk_pull_config": str(config),
        "_v2_attempt_id": "att-1",
        "_v2_fencing_token": 7,
        "_v2_container_name": "xcl-job-1-att-1",
    }
    pulled = []

    class Pull:
        def __init__(self, argv, **kwargs):
            pulled.append(list(argv))
            self.stdout = iter(["unauthorized: authentication required\n"])

        def wait(self, timeout=None):
            return 1

    with (
        mock.patch.object(
            worker_agent,
            "_v2_attempts",
            {
                "job-1": {
                    "attempt_id": "att-1",
                    "fencing_token": 7,
                    "container_name": "xcl-job-1-att-1",
                }
            },
        ),
        mock.patch.object(worker_agent, "get_gpu_info", return_value={}),
        mock.patch.object(worker_agent, "build_platform_env", return_value={}),
        mock.patch.object(worker_agent, "_kill_container"),
        mock.patch.object(worker_agent, "_remove_container"),
        mock.patch.object(worker_agent.time, "sleep"),
        mock.patch.object(worker_agent, "report_job_status", return_value=True) as report,
        mock.patch.object(worker_agent, "_push_log_lines"),
        mock.patch.object(worker_agent, "cache_image_available", return_value=False),
        mock.patch.object(worker_agent, "cache_evict_lru"),
        mock.patch.object(worker_agent.subprocess, "Popen", Pull),
        mock.patch.object(worker_agent, "build_secure_docker_args") as build,
    ):
        worker_agent.run_job(job)
    build.assert_not_called()
    assert pulled == [["docker", "--config", str(config), "pull", job["image"]]]
    assert not config.exists(), "the pull token's config is removed"
    failed = [c for c in report.call_args_list if c.args[1:2] == ("failed",)]
    assert failed and failed[0].kwargs["policy_reason"] == "disk_restore_failed"


# ── The whole path, for real ──────────────────────────────────────────


def _docker(*args, timeout=300, config=None) -> subprocess.CompletedProcess:
    argv = ["docker", *(["--config", config] if config else []), *args]
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)


def _have(*images: str) -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return all(
            _docker("image", "inspect", image, timeout=20).returncode == 0 for image in images
        )
    except (OSError, subprocess.SubprocessError):
        return False


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


#: The registry the infrastructure template runs (api/infra/disk-registry), and
#: the 2.x line, which takes the same token configuration.
REGISTRY_IMAGES = ("registry:3.0.0", "registry:2")


@pytest.mark.parametrize(
    "registry_image",
    [
        pytest.param(
            image,
            marks=pytest.mark.skipif(
                not _have(image, "alpine:3"), reason=f"needs Docker with {image} and alpine:3"
            ),
        )
        for image in REGISTRY_IMAGES
    ],
)
def test_a_real_disk_is_committed_pushed_restored_on_the_next_run_and_deleted(
    registry_image, tmp_path, monkeypatch, paid_fleet  # noqa: F811
):
    import httpx

    import control_plane.disk_store as disk_store
    from billing import get_billing_engine
    from db import _get_pg_pool
    from rate_quote import refresh_pending_funding
    from stored_disks import held_disk
    from tests.test_a_stopped_disk_goes_to_the_disk_registry_and_the_next_run_starts_from_it import (
        _keys_module,
    )
    from tests.test_agent_v2 import client

    from tests._paid_fleet import claim, reserve, start, submit

    fleet = paid_fleet

    key_path, cert_path = _keys_module().make(tmp_path / "keys")
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    shutil.copy(cert_path, trusted / "token.crt")
    port = _free_port()
    name = f"xcl-disk-registry-test-{uuid.uuid4().hex[:8]}"
    host = f"127.0.0.1:{port}"
    started = _docker(
        "run",
        "-d",
        "--name",
        name,
        "-p",
        f"{host}:5000",
        "-v",
        f"{trusted}:/certs:ro",
        "-e",
        "REGISTRY_AUTH=token",
        "-e",
        "REGISTRY_AUTH_TOKEN_REALM=https://xcelsior.test/no-token-service",
        "-e",
        "REGISTRY_AUTH_TOKEN_SERVICE=xcelsior-disks",
        "-e",
        "REGISTRY_AUTH_TOKEN_ISSUER=xcelsior-api",
        "-e",
        "REGISTRY_AUTH_TOKEN_ROOTCERTBUNDLE=/certs/token.crt",
        "-e",
        "REGISTRY_STORAGE_DELETE_ENABLED=true",
        registry_image,
    )
    assert started.returncode == 0, started.stderr
    container = f"xcl-disk-test-{uuid.uuid4().hex[:8]}"
    pulled: list[str] = []
    try:
        for _ in range(50):
            try:
                if httpx.get(f"http://{host}/v2/", timeout=2).status_code == 401:
                    break
            except httpx.HTTPError:
                time.sleep(0.2)
        monkeypatch.setenv("XCELSIOR_DISK_REGISTRY", host)
        monkeypatch.setenv("XCELSIOR_DISK_REGISTRY_URL", f"http://{host}")
        monkeypatch.setenv("XCELSIOR_DISK_REGISTRY_TOKEN_KEY_FILE", str(key_path))
        monkeypatch.setenv("XCELSIOR_DISK_REGISTRY_TOKEN_CERT_FILE", str(cert_path))
        monkeypatch.setattr(worker_agent, "HOST_ID", fleet["host"])
        monkeypatch.setattr(worker_agent, "_DISK_STORES_PATH", str(tmp_path / "stores.json"))

        def through_the_api(path, payload, timeout=10):
            response = client.post(path, json=payload)
            return response.status_code, response.json()

        monkeypatch.setattr(worker_agent, "_v2_post", through_the_api)

        # The first run writes to its disk, then stops; the host stores it.
        job = submit(fleet)
        _, first = start(fleet, reserve(fleet, claim(fleet)))
        marker = secrets.token_hex(8)
        made = _docker(
            "run", "--name", container, "alpine:3", "sh", "-c", f"echo {marker} > /root/kept"
        )
        assert made.returncode == 0, made.stderr
        stopped = client.post(
            "/agent/v2/attempts/status",
            json={**first, "status": "stopped", "detail": {"disk": "storing"}},
        )
        assert stopped.status_code == 200, stopped.text
        entry = {**{k: first[k] for k in ("job_id", "attempt_id", "fencing_token")}}
        entry["container_name"] = container
        assert worker_agent._store_disk_once(entry) == "stored"
        assert _docker("container", "inspect", container).returncode != 0, "the container is gone"
        with _get_pg_pool().connection() as conn:
            disk = held_disk(conn, job["job_id"])
        assert disk is not None and disk.size_bytes > 0

        # The next run's lease names the disk; the host pulls it and starts from it.
        assert get_billing_engine().start_instance(job["job_id"])["started"] is True
        refresh_pending_funding(scope_gpu_models=[fleet["model"]])
        placed = reserve(fleet, claim(fleet))
        lease = client.post(
            "/agent/v2/leases/claim",
            json={
                "lease_id": placed.lease_id,
                "job_id": job["job_id"],
                "attempt_id": placed.attempt_id,
                "host_id": fleet["host"],
                "fencing_token": placed.fencing_token,
                "worker_session_id": "disk-test",
            },
        )
        assert lease.status_code == 200, lease.text
        image, config = worker_agent._prepare_disk_restore(lease.json()["restore_disk"])
        try:
            got = _docker("pull", image, config=config)
        finally:
            shutil.rmtree(config)
        assert got.returncode == 0, got.stdout + got.stderr
        pulled.append(image)
        ran = _docker("run", "--rm", image, "cat", "/root/kept")
        assert ran.stdout.strip() == marker

        # Another instance's pull token cannot read this disk.
        reg = disk_store.registry()
        other = disk_store.mint_token(
            reg, subject="other", repo=disk_store.repository("another-job"), actions=["pull"]
        )
        _docker("rmi", image)
        pulled.remove(image)
        foreign = worker_agent._token_docker_config(host, other)
        try:
            refused = _docker("pull", image, config=foreign)
        finally:
            shutil.rmtree(foreign)
        assert refused.returncode != 0

        # The instance ends: the registry's copy is deleted.
        with _get_pg_pool().connection() as conn:
            conn.execute(
                "UPDATE jobs SET status = 'terminated' WHERE job_id = %s", (job["job_id"],)
            )
        assert disk_store.purge_released()["purged"] == 1
        pull_token = disk_store.mint_token(
            reg,
            subject="check",
            repo=disk_store.run_repository(job["job_id"], disk.after_attempt_number),
            actions=["pull"],
        )
        gone = httpx.get(
            f"http://{host}/v2/{disk_store.run_repository(job['job_id'], disk.after_attempt_number)}/manifests/{disk.digest}",
            headers={
                "Authorization": f"Bearer {pull_token}",
                "Accept": ", ".join(disk_store.MANIFEST_TYPES),
            },
            timeout=10,
        )
        assert gone.status_code == 404
    finally:
        _docker("rm", "-f", container)
        for image in pulled:
            _docker("rmi", image)
        _docker("rm", "-f", "-v", name)
