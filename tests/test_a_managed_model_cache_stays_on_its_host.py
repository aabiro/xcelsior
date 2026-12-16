"""A managed engine's model cache stays on the host that runs it (agent 2.5.1).

A bge-m3 cold start on the RTX 2060 took 8.6 minutes (2026-12-08): the cache
was an NFS volume on the VPS, read across the tailnet at 12 MiB/s with ~35 ms
per file lookup, and the weights were written to it twice (Hugging Face's Xet
chunk cache beside the files). The agent now keeps one Docker volume per owner
and model on Docker's own disk and mounts the NFS volume only when that copy
cannot be made; an agent that predates this ignores the field and mounts the
volume as before.

The same release stops waiting for a warming worker's health once its
container has exited: the wait used to poll for the full ten minutes and then
report a health failure for an attempt that was already over.
"""

from __future__ import annotations

import os
import re
import threading
from types import SimpleNamespace
from unittest import mock

import pytest

import worker_nvme_cache as cache
from security import build_secure_docker_args
from serverless.cache import host_model_cache_key
from serverless.service import CACHE_MOUNT, managed_runtime_env
from tests.test_worker_hardening import (  # noqa: F401  (fixtures)
    Api,
    agent,
    job_for,
    live_auth,
    runnable,
)

GIB = 1024**3


# ── The key the server sends, the name the agent makes of it ───────────


def test_the_server_key_is_one_the_agent_accepts_and_never_shared_across_owners():
    agent_key = re.compile(
        r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}/[A-Za-z0-9][A-Za-z0-9._-]{0,159}"
    )  # worker_nvme_cache._MODEL_CACHE_KEY
    assert cache._MODEL_CACHE_KEY.pattern == agent_key.pattern
    for owner, model, rev in [
        ("cust-0123456789ab", "BAAI/bge-m3", "main"),
        ("a@b.c", "Qwen/Qwen3-8B-AWQ", "0" * 40),
        ("..", "../..", ".."),
        ("x" * 300, "o/" + "m" * 300, "r" * 300),
    ]:
        key = host_model_cache_key(owner, model, rev)
        assert agent_key.fullmatch(key) and ".." not in key, key
    # Ids that a cleanup would make alike stay apart: a cache is one tenant's.
    assert host_model_cache_key("a@b.c", "BAAI/bge-m3", "main") != host_model_cache_key(
        "a-b.c", "BAAI/bge-m3", "main"
    )
    assert host_model_cache_key("o1", "BAAI/bge-m3", "main") != host_model_cache_key(
        "o1", "BAAI/bge-m3", "1" * 40
    )


def test_a_managed_engine_keeps_no_second_copy_of_its_weights():
    for has_cache_volume in (True, False):
        env = managed_runtime_env(has_cache_volume=has_cache_volume)
        assert env["HF_XET_CHUNK_CACHE_SIZE_BYTES"] == "0"


def _submit(serverless_config):
    from scheduler import submit_job

    return submit_job(
        "serverless-ep",
        3,
        job_type="serverless_worker",
        image="vllm/vllm-openai:v0.11.0",
        serverless_config=serverless_config,
    )


BINDING = {
    "serverless_worker_id": "swk-1",
    "serverless_endpoint_id": "sep-1",
    "environment": {},
    "volume_mounts": {"vol-1": CACHE_MOUNT},
    "http_port": 8080,
    "health_check_path": "/health",
    "serverless_billing_quote": {},
}


@pytest.mark.parametrize(
    "model_cache",
    [
        {"key": "o1/m-main", "mount": "/workspace", "replaces_volume_id": "vol-1"},
        {"key": "", "mount": CACHE_MOUNT},
        {"key": "o1/m-main", "mount": CACHE_MOUNT, "host_path": "/etc"},
        "o1/m-main",
    ],
    ids=["other-mount", "no-key", "extra-field", "not-a-dict"],
)
def test_the_scheduler_accepts_no_other_shape_of_model_cache(model_cache):
    with pytest.raises(ValueError, match="server-selected binding"):
        _submit({**BINDING, "model_cache": model_cache})


def test_the_execution_spec_carries_the_model_cache():
    from control_plane.job_specs import EXECUTION_FIELDS

    assert "model_cache" in EXECUTION_FIELDS


# ── The volume on the host ─────────────────────────────────────────────


class Docker:
    """Scripted docker CLI for the cache: volumes by name, every call recorded."""

    def __init__(self, volumes=(), *, chown_fails=False, create_fails=False):
        self.volumes = set(volumes)
        self.in_use: set[str] = set()
        self.chown_fails = chown_fails
        self.create_fails = create_fails
        self.calls: list[list[str]] = []

    def __call__(self, argv, **_kw):
        argv = list(argv)
        self.calls.append(argv)
        ok = SimpleNamespace(returncode=0, stdout="", stderr="")
        no = SimpleNamespace(returncode=1, stdout="", stderr="refused")
        sub = argv[1:3]
        if sub == ["volume", "ls"]:
            return SimpleNamespace(returncode=0, stdout="\n".join(sorted(self.volumes)), stderr="")
        if sub == ["volume", "inspect"]:
            return ok if argv[3] in self.volumes else no
        if sub == ["volume", "create"]:
            if self.create_fails:
                return no
            self.volumes.add(argv[-1])
            return ok
        if sub == ["volume", "rm"]:
            if argv[3] in self.in_use or argv[3] not in self.volumes:
                return no
            self.volumes.discard(argv[3])
            return ok
        if argv[1] == "run":
            return no if self.chown_fails else ok
        raise AssertionError(argv)

    def ran(self, *prefix):
        return [c for c in self.calls if c[1 : 1 + len(prefix)] == list(prefix)]


@pytest.fixture
def host(monkeypatch, tmp_path):
    docker = Docker()
    free = {"bytes": 500 * GIB}
    monkeypatch.setattr(cache.subprocess, "run", docker)
    monkeypatch.setattr(cache, "_free_bytes", lambda _path: free["bytes"])
    return SimpleNamespace(
        docker=docker, free=free, state=str(tmp_path / "model_caches.json"), root=str(tmp_path)
    )


def prepare(host, key="o1/BAAI--bge-m3-main", image="vllm/vllm-openai:v0.11.0"):
    return cache.prepare_model_cache(key, image, docker_root=host.root, state_path=host.state)


def test_a_new_cache_is_a_labelled_volume_the_engine_user_owns(host):
    name = prepare(host)
    assert name == cache.model_cache_volume_name("o1/BAAI--bge-m3-main")
    assert cache.MODEL_CACHE_VOLUME.fullmatch(name)
    (create,) = host.docker.ran("volume", "create")
    assert f"{cache.MODEL_CACHE_LABEL}=1" in create
    (chown,) = host.docker.ran("run")
    # The job's own image, with nothing but CAP_CHOWN, no network, and only
    # the new empty volume mounted.
    for flag in (["--network", "none"], ["--cap-drop", "ALL"], ["--cap-add", "CHOWN"]):
        assert any(chown[i : i + 2] == flag for i in range(len(chown))), flag
    assert "--read-only" in chown and "--pull" in chown
    assert chown[-3:] == ["vllm/vllm-openai:v0.11.0", "1000:1000", "/c"]
    assert f"type=volume,src={name},dst=/c" in chown
    # A second start reuses it.
    assert prepare(host) == name
    assert len(host.docker.ran("volume", "create")) == 1


@pytest.mark.parametrize("key", ["", "no-slash", "../x", "o1/..", "o/" + "m" * 200, None])
def test_a_malformed_key_makes_no_volume(host, key):
    assert prepare(host, key=key) is None
    assert host.docker.calls == []


def test_no_new_cache_when_dockers_disk_is_under_its_floor(host):
    host.free["bytes"] = int((cache.MODEL_CACHE_MIN_FREE_GB - 1) * GIB)
    assert prepare(host) is None
    assert host.docker.ran("volume", "create") == []


def test_an_existing_cache_is_used_even_when_the_disk_is_low(host):
    name = prepare(host)
    host.free["bytes"] = int((cache.MODEL_CACHE_MIN_FREE_GB - 1) * GIB)
    assert prepare(host) == name


def test_a_cache_the_engine_could_not_own_is_removed(host):
    host.docker.chown_fails = True
    assert prepare(host) is None
    assert host.docker.volumes == set()


def test_docker_refusing_the_volume_falls_back(host):
    host.docker.create_fails = True
    assert prepare(host) is None


def test_idle_caches_are_evicted_and_recent_or_busy_ones_kept(host):
    now = 1_000_000_000.0
    old, recent, busy, current = (cache.model_cache_volume_name(f"o{i}/m-main") for i in range(4))
    host.docker.volumes |= {old, recent, busy, current}
    host.docker.in_use.add(busy)
    days = cache.MODEL_CACHE_IDLE_DAYS * 86400
    cache._save_uses(
        host.state,
        {old: now - days - 1, recent: now - 60, busy: now - days - 1, current: now - days - 1},
    )
    removed = cache.evict_model_caches(
        docker_root=host.root, state_path=host.state, keep=current, now=now
    )
    assert removed == [old]
    assert host.docker.volumes == {recent, busy, current}
    assert set(cache._load_uses(host.state)) == {recent, busy, current}


def test_a_low_disk_evicts_least_recently_used_first(host, monkeypatch):
    now = 1_000_000_000.0
    a, b = cache.model_cache_volume_name("o1/a-main"), cache.model_cache_volume_name("o1/b-main")
    host.docker.volumes |= {a, b}
    cache._save_uses(host.state, {a: now - 7200, b: now - 3 * 7200})
    floor = cache.MODEL_CACHE_MIN_FREE_GB * GIB

    def free(_path):
        # Each removal frees what it held: one is enough here.
        return floor - 1 if len(host.docker.volumes) == 2 else floor + 1

    monkeypatch.setattr(cache, "_free_bytes", free)
    assert cache.evict_model_caches(docker_root=host.root, state_path=host.state, now=now) == [b]
    assert host.docker.volumes == {a}


def test_volumes_that_are_not_caches_are_never_touched(host):
    host.docker.volumes |= {"postgres-data", "xcl-model-cache-NOTHEX"}
    assert cache.evict_model_caches(docker_root=host.root, state_path=host.state, now=1e12) == []
    assert host.docker.ran("volume", "rm") == []


# ── The container gets the cache, and only at the cache mount ──────────


def test_the_job_container_mounts_the_cache_volume_at_the_cache_mount():
    name = cache.model_cache_volume_name("o1/m-main")
    args = build_secure_docker_args(
        image="vllm/vllm-openai:v0.11.0",
        container_name="xcl-job",
        gpu=False,
        model_cache_volume=name,
    )
    assert args[args.index("--mount") + 1] == f"type=volume,src={name},dst={CACHE_MOUNT}"


@pytest.mark.parametrize("bad", ["/etc", "xcl-model-cache-x", "other-volume", "src=/,dst=/c"])
def test_no_other_volume_can_be_mounted_through_it(bad):
    with pytest.raises(ValueError, match="not one"):
        build_secure_docker_args(
            image="img", container_name="xcl-job", gpu=False, model_cache_volume=bad
        )


@pytest.fixture
def cached_job(runnable, monkeypatch):
    """A managed vLLM worker whose NFS cache volume is vol-cache."""
    agent = runnable
    auth = live_auth(container_started=False)
    agent._v2_attempts["job-1"] = auth
    agent._v2_journal_save()
    monkeypatch.setattr(agent, "_v2_post", Api())
    monkeypatch.setattr(agent, "_wait_serverless_health", mock.Mock(return_value=True))
    monkeypatch.setattr(agent, "_docker_storage_info", lambda: {"root": "/d", "quota": False})
    monkeypatch.setenv("XCELSIOR_NFS_SERVER", "100.127.0.1")
    mounts = []

    def mount_nfs(server, export, host_path):
        mounts.append((export, host_path))
        return cached_job.nfs_ok

    cached_job.nfs_ok = True
    monkeypatch.setattr(agent, "_mount_nfs", mount_nfs)
    job = job_for(
        auth,
        job_type="serverless_worker",
        http_port=8080,
        volume_ids=["vol-cache", "vol-data"],
        volume_mounts={"vol-cache": CACHE_MOUNT, "vol-data": "/workspace"},
        model_cache={
            "key": "o1/BAAI--bge-m3-main",
            "mount": CACHE_MOUNT,
            "replaces_volume_id": "vol-cache",
        },
    )
    return SimpleNamespace(agent=agent, job=job, mounts=mounts, api=agent._v2_post)


def _docker_kwargs(agent):
    (call,) = agent.build_secure_docker_args.call_args_list
    return call.kwargs


def test_the_host_copy_replaces_the_nfs_cache_volume(cached_job, monkeypatch):
    agent = cached_job.agent
    prepared = mock.Mock(return_value="xcl-model-cache-" + "a" * 24)
    monkeypatch.setattr(agent, "prepare_model_cache", prepared)

    agent.run_job(cached_job.job)

    assert prepared.call_args.args == ("o1/BAAI--bge-m3-main", "image:1")
    assert prepared.call_args.kwargs["docker_root"] == "/d"
    kwargs = _docker_kwargs(agent)
    assert kwargs["model_cache_volume"] == "xcl-model-cache-" + "a" * 24
    # The cache volume is never mounted; the other volume still is.
    assert [host for _export, host in cached_job.mounts] == ["/mnt/xcelsior-volumes/vol-data"]
    assert not any(CACHE_MOUNT in v for v in kwargs["volumes"])
    assert kwargs["runtime"] == "runc"


def test_without_a_host_copy_the_nfs_volume_is_the_cache(cached_job, monkeypatch):
    agent = cached_job.agent
    monkeypatch.setattr(agent, "prepare_model_cache", mock.Mock(return_value=None))

    agent.run_job(cached_job.job)

    kwargs = _docker_kwargs(agent)
    assert kwargs["model_cache_volume"] is None
    assert "/mnt/xcelsior-volumes/vol-cache:/xcelsior-cache:rw" in kwargs["volumes"]
    assert sorted(host for _e, host in cached_job.mounts) == [
        "/mnt/xcelsior-volumes/vol-cache",
        "/mnt/xcelsior-volumes/vol-data",
    ]


def test_with_neither_the_worker_fails_before_its_container(cached_job, monkeypatch):
    agent = cached_job.agent
    monkeypatch.setattr(agent, "prepare_model_cache", mock.Mock(return_value=None))

    def mount_nfs(server, export, host_path):
        return not host_path.endswith("vol-cache")

    monkeypatch.setattr(agent, "_mount_nfs", mount_nfs)

    agent.run_job(cached_job.job)

    agent.build_secure_docker_args.assert_not_called()
    failed = cached_job.api.reports[-1]
    assert failed["status"] == "failed"
    assert failed["failure_code"] == "host_volume_mount_failed"
    assert "model cache" in failed["detail"]["error"]


def test_a_cache_volume_mounted_elsewhere_is_not_deferred(cached_job, monkeypatch):
    """Only the cache mount is replaced: a volume the server put anywhere else
    is the customer's data and is mounted as asked."""
    agent = cached_job.agent
    job = dict(cached_job.job)
    job["model_cache"] = {**job["model_cache"], "replaces_volume_id": "vol-data"}
    monkeypatch.setattr(
        agent, "prepare_model_cache", mock.Mock(return_value="xcl-model-cache-" + "b" * 24)
    )

    agent.run_job(job)

    assert sorted(host for _e, host in cached_job.mounts) == [
        "/mnt/xcelsior-volumes/vol-cache",
        "/mnt/xcelsior-volumes/vol-data",
    ]


def test_a_job_without_the_field_mounts_its_volumes_as_before(cached_job, monkeypatch):
    agent = cached_job.agent
    job = dict(cached_job.job)
    job.pop("model_cache")
    prepared = mock.Mock()
    monkeypatch.setattr(agent, "prepare_model_cache", prepared)

    agent.run_job(job)

    prepared.assert_not_called()
    assert _docker_kwargs(agent)["model_cache_volume"] is None
    assert len(cached_job.mounts) == 2


# ── The health wait ends with the container ────────────────────────────


def test_the_health_wait_stops_once_the_container_has_exited(runnable, monkeypatch):
    agent = runnable
    auth = live_auth(container_started=False)
    agent._v2_attempts["job-1"] = auth
    agent._v2_journal_save()
    api = Api()
    monkeypatch.setattr(agent, "_v2_post", api)
    monkeypatch.setattr(agent, "_serverless_health_ok", lambda *a: False)
    states = iter([("running", 0, "att-1")] * 2)
    monkeypatch.setattr(
        agent, "_v2_container_state", lambda *a: next(states, ("exited", 1, "att-1"))
    )
    polls = []
    monkeypatch.setattr(agent.time, "sleep", lambda s: polls.append(s))

    agent.run_job(job_for(auth, job_type="serverless_worker", http_port=8080))

    assert polls.count(3) == 2  # health polls: not ten minutes of them
    assert "failed" not in api.sent()  # not a health verdict
    agent._monitor_container.assert_called_once_with("job-1", auth["container_name"])
    agent._kill_container.assert_called_once()  # only the pre-setup name guard


def test_the_health_wait_stops_for_a_replaced_attempt(agent, monkeypatch):
    auth = live_auth()
    agent._v2_attempts["job-1"] = {**auth}
    monkeypatch.setattr(agent, "_v2_container_state", lambda *a: ("running", 0, "att-1"))
    assert agent._serverless_wait_ended(auth) == "the attempt is no longer this one"
    agent._v2_attempts["job-1"] = auth
    assert agent._serverless_wait_ended(auth) == ""
    auth["stop"].set()
    assert agent._serverless_wait_ended(auth) == "the attempt is being stopped"


def test_a_missing_container_is_still_waited_on(agent, monkeypatch):
    """Missing is not proof (an inspect during a Docker restart): the wait's
    own timeout still settles it as a health failure."""
    auth = live_auth()
    agent._v2_attempts["job-1"] = auth
    monkeypatch.setattr(agent, "_v2_container_state", lambda *a: ("missing", -1, ""))
    assert agent._serverless_wait_ended(auth) == ""
    monkeypatch.setattr(agent, "_v2_container_state", lambda *a: ("exited", 0, "att-other"))
    assert agent._serverless_wait_ended(auth) == ""


def test_the_wait_still_ends_at_its_timeout_without_a_reason(agent, monkeypatch):
    monkeypatch.setattr(agent, "_serverless_health_ok", lambda *a: False)
    ended = threading.Event()
    calls = []

    def why():
        calls.append(1)
        return ended.is_set()

    assert agent._wait_serverless_health(8080, "/health", timeout_sec=0.05, ended=why) is False
    assert calls


def test_the_cache_mount_constant_is_the_servers():
    assert cache.MODEL_CACHE_MOUNT == CACHE_MOUNT == "/xcelsior-cache"
    assert os.path.isabs(CACHE_MOUNT)
