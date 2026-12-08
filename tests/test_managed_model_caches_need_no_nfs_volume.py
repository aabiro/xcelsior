"""A managed vLLM endpoint's model cache is on the host: it gets no NFS volume.

Every host runs agent 2.5.1, which keeps that cache in a Docker volume per
owner and model. So a managed vLLM endpoint is no longer given (or billed for)
an NFS cache volume, its workers are sent the host cache without one, and the
volumes made before can be retired. Other endpoints with a model still use
theirs.
"""

from __future__ import annotations

import time
import uuid
from types import SimpleNamespace

import pytest
from psycopg.rows import dict_row

from serverless.cache import (
    host_model_cache_key,
    keeps_model_cache_on_host,
    needs_nfs_model_cache,
)
from serverless.repo import EndpointCreate, ServerlessRepo
from serverless.service import CACHE_MOUNT, ServerlessService
from tests.test_serverless_native_lifecycle import native  # noqa: F401


@pytest.mark.parametrize(
    "mode, engine, model, needs_volume",
    [
        ("preset", "vllm", "Qwen/Qwen3-8B", False),
        ("preset", None, "Qwen/Qwen3-8B", False),
        ("PRESET", " VLLM ", "Qwen/Qwen3-8B", False),
        ("preset", "tgi", "Qwen/Qwen3-8B", True),
        ("preset", "sglang", "Qwen/Qwen3-8B", True),
        # A custom image reads HF_HOME at the cache mount; the agent makes a
        # host copy only for the managed engine.
        ("custom", "vllm", "Qwen/Qwen3-8B", True),
        ("custom", "vllm", "", False),
        ("preset", "vllm", "", False),
    ],
)
def test_only_an_endpoint_without_a_host_cache_gets_an_nfs_volume(
    mode, engine, model, needs_volume
):
    assert needs_nfs_model_cache(mode=mode, managed_engine=engine, model_ref=model) is needs_volume
    if model:
        assert keeps_model_cache_on_host(mode, engine) is not needs_volume


@pytest.fixture
def made_volumes(monkeypatch):
    from serverless.registry_models import ResolvedPresetModel

    made: list[tuple] = []

    def replicate(repo, owner_id, model_ref, revision, region, **kw):
        made.append((owner_id, model_ref))
        return {region: "vol-nfs-cache"}

    monkeypatch.setattr(ServerlessService, "wallet_preflight", lambda *_: None)
    monkeypatch.setattr("serverless.service.replicate_cache_volumes", replicate)
    monkeypatch.setattr("serverless.service._preset_lmcache_env", lambda: {})
    monkeypatch.setattr(
        "serverless.registry_models.ensure_preset_model_local",
        lambda ref: ResolvedPresetModel(ref, ref),
    )
    return made


@pytest.mark.parametrize("engine, gets_volume", [("vllm", False), ("tgi", True)])
def test_creating_an_endpoint_makes_an_nfs_volume_only_when_it_needs_one(
    made_volumes, engine, gets_volume
):
    repo = ServerlessRepo()
    owner = f"cust-hostcache-{uuid.uuid4().hex[:10]}"
    endpoint = ServerlessService(repo).create_endpoint(
        EndpointCreate(
            owner_id=owner,
            name=f"hostcache-{engine}",
            mode="preset",
            managed_engine=engine,
            model_ref="Qwen/Qwen3-8B",
            min_workers=0,
        ),
        emit_sse=False,
    )
    try:
        stored = repo.get_endpoint(endpoint["endpoint_id"], owner_id=owner)
        assert bool(made_volumes) is gets_volume
        assert (stored.get("cache_volume_id") or None) == ("vol-nfs-cache" if gets_volume else None)
        if engine == "vllm":
            # The host cache is mounted where the NFS volume used to be.
            assert stored["env"]["HF_HOME"] == f"{CACHE_MOUNT}/huggingface"
    finally:
        repo.soft_delete_endpoint(endpoint["endpoint_id"], owner)


def _volume(pool, owner: str, *, status: str = "available", name: str | None = None) -> str:
    vid = f"vol-hc{uuid.uuid4().hex[:10]}"
    with pool.connection() as conn:
        conn.execute(
            "INSERT INTO volumes(volume_id, owner_id, name, size_gb, status, created_at, "
            "encrypted) VALUES (%s, %s, %s, 50, %s, %s, false)",
            (vid, owner, name or f"slvr-cache-test-{vid}", status, time.time()),
        )
    return vid


def _drop_volumes(pool, *vids: str) -> None:
    with pool.connection() as conn:
        conn.execute("DELETE FROM volumes WHERE volume_id = ANY(%s)", (list(vids),))


def _provisioned_spec(native, cache_volume_id: str | None) -> dict:  # noqa: F811
    with native.pool.connection() as conn:
        conn.execute(
            "UPDATE serverless_endpoints SET mode='preset', managed_engine='vllm', "
            "cache_volume_id=%s, vram_required_gb=6 WHERE endpoint_id=%s",
            (cache_volume_id, native.ep["endpoint_id"]),
        )
    worker = native.svc.provision_worker(native.ep["endpoint_id"], billable=False)
    assert worker
    jid = worker["scheduler_job_id"]
    try:
        with native.pool.connection() as conn:
            return conn.execute("SELECT spec FROM jobs WHERE job_id=%s", (jid,)).fetchone()[0]
    finally:
        with native.pool.connection() as conn:
            conn.execute("DELETE FROM outbox_events WHERE aggregate_id=%s", (jid,))
            conn.execute("DELETE FROM serverless_workers WHERE scheduler_job_id=%s", (jid,))
            conn.execute("DELETE FROM jobs WHERE job_id=%s", (jid,))


def _key(native) -> str:  # noqa: F811
    ep = native.repo.get_endpoint(native.ep["endpoint_id"])
    return host_model_cache_key(
        str(ep["owner_id"]), str(ep["model_ref"]), str(ep.get("model_revision") or "main")
    )


def test_a_worker_without_a_volume_is_sent_the_host_cache(native):  # noqa: F811
    spec = _provisioned_spec(native, None)
    assert spec["model_cache"] == {"key": _key(native), "mount": CACHE_MOUNT}
    assert not spec.get("volume_ids") and not spec.get("volume_mounts")
    # Its compile caches go on the host cache, not the noexec /tmp.
    assert spec["environment"]["TORCHINDUCTOR_CACHE_DIR"].startswith(f"{CACHE_MOUNT}/")


def test_a_volume_made_before_stays_the_fallback_while_it_exists(native):  # noqa: F811
    live = _volume(native.pool, native.owner)
    gone = _volume(native.pool, native.owner, status="deleted")
    try:
        spec = _provisioned_spec(native, live)
        assert spec["model_cache"] == {
            "key": _key(native),
            "mount": CACHE_MOUNT,
            "replaces_volume_id": live,
        }
        assert spec["volume_mounts"] == {live: CACHE_MOUNT}

        # A deleted volume has no storage: mounting it would fail the worker.
        spec = _provisioned_spec(native, gone)
        assert spec["model_cache"] == {"key": _key(native), "mount": CACHE_MOUNT}
        assert not spec.get("volume_ids") and not spec.get("volume_mounts")
    finally:
        _drop_volumes(native.pool, live, gone)


# ── Retiring the volumes made before ─────────────────────────────────


class _Engine:
    def __init__(self):
        self.deleted: list[tuple[str, str]] = []

    def delete_volume(self, volume_id, owner_id):
        self.deleted.append((volume_id, owner_id))
        return {"volume_id": volume_id, "status": "deleted"}


@pytest.fixture
def retiring():
    from db import _get_pg_pool
    from scripts.retire_model_cache_volumes import retire

    pool = _get_pg_pool()
    repo = ServerlessRepo()
    owner = f"cust-hostcache-{uuid.uuid4().hex[:10]}"
    made: dict[str, list[str]] = {"endpoints": [], "volumes": []}

    def endpoint(volume_id: str, *, mode="preset", engine="vllm", deleted=False) -> str:
        ep = repo.create_endpoint(
            EndpointCreate(
                owner_id=owner,
                name=f"retire-{uuid.uuid4().hex[:6]}",
                mode=mode,
                managed_engine=engine,
                model_ref="Qwen/Qwen3-8B",
                image_ref="ghcr.io/example/infer:1" if mode == "custom" else "",
                min_workers=0,
                cache_volume_id=volume_id,
            )
        )
        made["endpoints"].append(ep["endpoint_id"])
        if deleted:
            repo.soft_delete_endpoint(ep["endpoint_id"], owner)
        return ep["endpoint_id"]

    def volume(**kw) -> str:
        vid = _volume(pool, owner, **kw)
        made["volumes"].append(vid)
        return vid

    def cache_volume_of(endpoint_id: str):
        # Read directly: get_endpoint hides a deleted endpoint.
        with pool.connection() as conn:
            return conn.execute(
                "SELECT cache_volume_id FROM serverless_endpoints WHERE endpoint_id=%s",
                (endpoint_id,),
            ).fetchone()[0]

    engine = _Engine()
    yield SimpleNamespace(
        owner=owner,
        pool=pool,
        engine=engine,
        endpoint=endpoint,
        volume=volume,
        cache_volume_of=cache_volume_of,
        retire=lambda vids, apply: retire(vids, apply=apply, pool=pool, engine=engine),
    )
    with pool.connection() as conn:
        conn.execute(
            "DELETE FROM serverless_endpoints WHERE endpoint_id = ANY(%s)", (made["endpoints"],)
        )
    _drop_volumes(pool, *made["volumes"])


def test_a_managed_endpoints_volume_is_unhooked_and_deleted(retiring):
    vid = retiring.volume()
    live = retiring.endpoint(vid)
    old = retiring.endpoint(vid, deleted=True)

    [preview] = retiring.retire([vid], apply=False)
    assert preview["refused"] == [] and preview["waiting_for_jobs"] == []
    assert {e["endpoint_id"] for e in preview["endpoints"]} == {live, old}
    assert retiring.engine.deleted == [] and retiring.cache_volume_of(live) == vid

    [done] = retiring.retire([vid], apply=True)
    assert done["cleared_endpoints"] == 2 and done["deleted"] is True
    assert retiring.engine.deleted == [(vid, retiring.owner)]
    assert retiring.cache_volume_of(live) is None and retiring.cache_volume_of(old) is None


@pytest.mark.parametrize("case", ["not_a_cache", "custom_endpoint_needs_it", "attached"])
def test_a_volume_something_still_needs_is_refused_and_left_alone(retiring, case):
    vid = retiring.volume(name="my-data" if case == "not_a_cache" else None)
    ep = retiring.endpoint(vid, mode="custom" if case == "custom_endpoint_needs_it" else "preset")
    if case == "attached":
        with retiring.pool.connection() as conn:
            conn.execute(
                "INSERT INTO volume_attachments(attachment_id, volume_id, instance_id, "
                "mount_path, mode, attached_at, detached_at) "
                "VALUES (%s, %s, 'inst-hostcache', '/workspace', 'rw', %s, 0)",
                (f"att-{uuid.uuid4().hex[:10]}", vid, time.time()),
            )
    try:
        [report] = retiring.retire([vid], apply=True)
        assert report["refused"] and report["deleted"] is False
        assert report["cleared_endpoints"] == 0
        assert retiring.cache_volume_of(ep) == vid and retiring.engine.deleted == []
    finally:
        with retiring.pool.connection() as conn:
            conn.execute("DELETE FROM volume_attachments WHERE volume_id=%s", (vid,))


def test_a_volume_an_unfinished_job_lists_waits_for_it(retiring, native):  # noqa: F811
    vid = retiring.volume()
    retiring.endpoint(vid)
    with native.pool.connection() as conn:
        conn.execute(
            "UPDATE serverless_endpoints SET managed_engine='vllm', cache_volume_id=%s, "
            "vram_required_gb=6 WHERE endpoint_id=%s",
            (vid, native.ep["endpoint_id"]),
        )
        # The endpoint must be the volume owner's for the retirement to proceed.
        conn.execute("UPDATE volumes SET owner_id=%s WHERE volume_id=%s", (native.owner, vid))
        conn.execute(
            "UPDATE serverless_endpoints SET owner_id=%s WHERE cache_volume_id=%s",
            (native.owner, vid),
        )
    worker = native.svc.provision_worker(native.ep["endpoint_id"], billable=False)
    jid = worker["scheduler_job_id"]
    try:
        [report] = retiring.retire([vid], apply=True)
        assert report["refused"] == []
        assert report["waiting_for_jobs"] and report["waiting_for_jobs"][0].startswith(jid)
        assert report["cleared_endpoints"] >= 1 and report["deleted"] is False
        assert retiring.engine.deleted == []
        with native.pool.connection() as conn:
            conn.row_factory = dict_row
            conn.execute("UPDATE jobs SET status='completed' WHERE job_id=%s", (jid,))
        [again] = retiring.retire([vid], apply=True)
        assert again["deleted"] is True and retiring.engine.deleted == [(vid, native.owner)]
    finally:
        with native.pool.connection() as conn:
            conn.execute("DELETE FROM outbox_events WHERE aggregate_id=%s", (jid,))
            conn.execute("DELETE FROM serverless_workers WHERE scheduler_job_id=%s", (jid,))
            conn.execute("DELETE FROM jobs WHERE job_id=%s", (jid,))
