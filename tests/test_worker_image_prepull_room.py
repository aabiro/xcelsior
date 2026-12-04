"""A pre-pull checks the cache cap and Docker's free disk before every pull.

On 2026-12-03 the startup warmer queued four catalog images (77 GB) against
one cap check made before the batch, and filled a host whose disk it shares
with another product's serving files.
"""

import threading
from types import SimpleNamespace

import pytest
import worker_agent
import worker_image_cache as cache

GIB = 1024**3


class FakePull:
    """A `docker pull` that has already succeeded."""

    returncode = 0
    stdout = None

    def poll(self):
        return 0


@pytest.fixture
def host(monkeypatch):
    """An idle agent whose pulls succeed and whose disk and image sizes the test sets."""
    state = SimpleNamespace(free=10_000 * GIB, sizes={}, pulled=[], pulls_use_disk=False)

    def popen(cmd, **kwargs):
        state.pulled.append(cmd[-1])
        if state.pulls_use_disk:
            state.free -= state.sizes[cmd[-1]] * 1024**2
        return FakePull()

    def disk_usage(path):
        if state.free is None:
            raise OSError("unreadable")
        return SimpleNamespace(total=0, used=0, free=state.free)

    monkeypatch.setattr(cache, "_image_cache_index", {})
    # The agent re-imports the same index object; keep it the same one here too.
    monkeypatch.setattr(worker_agent, "_image_cache_index", cache._image_cache_index)
    monkeypatch.setattr(cache.subprocess, "Popen", popen)
    monkeypatch.setattr(cache.shutil, "disk_usage", disk_usage)
    monkeypatch.setattr(cache, "_get_local_images", lambda: dict(state.sizes))
    monkeypatch.setattr(worker_agent, "_active_containers", {})
    monkeypatch.setattr(worker_agent, "_shutdown", threading.Event())
    monkeypatch.setattr(worker_agent, "_image_pull_lock", threading.Lock())
    monkeypatch.setattr(worker_agent, "registry_docker_cmd", lambda *a: ["docker", *a])
    monkeypatch.setattr(worker_agent, "_docker_storage_info", lambda: {"root": "/docker"})
    monkeypatch.setattr(worker_agent, "IMAGE_CACHE_MAX_GB", 200)
    monkeypatch.setattr(worker_agent, "CONTAINER_DISK_GB", 100)
    monkeypatch.setattr(worker_agent, "HOST_DISK_FLOOR_GB", 10)
    return state


def test_batch_stops_at_the_cap_reached_by_its_own_pulls(host, monkeypatch):
    # Under the cap when the batch starts; over it once the first image lands.
    monkeypatch.setattr(worker_agent, "IMAGE_CACHE_MAX_GB", 20)
    host.sizes = {"first:1": 27 * 1024, "second:1": 16 * 1024}
    cache.cache_prepull_popular(["first:1", "second:1"])
    assert host.pulled == ["first:1"]


def test_prepull_leaves_room_for_a_jobs_disk_quota_above_the_guard(host):
    # 100 GB container quota + 2 x 10 GB host floor = 120 GB must be free.
    host.free = 120 * GIB - 1
    cache.cache_prepull_popular(["template:1"])
    assert host.pulled == []

    host.free = 120 * GIB
    cache.cache_prepull_popular(["template:1"])
    assert host.pulled == ["template:1"]


def test_batch_stops_when_its_pulls_use_up_the_free_disk(host):
    host.sizes = {"first:1": 27 * 1024, "second:1": 16 * 1024}
    host.free = 130 * GIB  # the tower after the 2026-12-02 cleanup
    host.pulls_use_disk = True
    cache.cache_prepull_popular(["first:1", "second:1"])
    assert host.pulled == ["first:1"]


def test_an_unreadable_disk_authorizes_no_prepull(host):
    host.free = None
    cache.cache_prepull_popular(["template:1"])
    assert host.pulled == []


def test_the_warmer_reports_the_images_that_landed_not_the_ones_it_asked_for(host):
    # The tower on 2026-12-04: 113 GB free, 120 GB needed, five catalog images.
    host.free = 113 * GIB
    images = [f"catalog-{n}:1" for n in range(5)]
    cache.cache_prepull_popular(images)
    assert host.pulled == []
    report = worker_agent._image_warmer_report(images, 5)
    assert "all 5 catalog images cached" not in report
    assert "cached 0 of the 5 images it tried; 5 not pulled" in report

    host.free = 10_000 * GIB
    host.sizes = {image: 1024 for image in images}
    cache.cache_prepull_popular(images)
    assert worker_agent._image_warmer_report(images, 7) == (
        "Image warmer: done — all 7 catalog images cached"
    )
