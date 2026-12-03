# Xcelsior Worker Agent — Docker image cache / pre-pull.
#
# Extracted from worker_agent.py (image pre-pull/cache manager section) to
# keep the agent monolith smaller. Tracks locally-cached Docker images with
# LRU eviction so popular images can be pre-pulled during idle time without
# unbounded disk growth.
#
# A couple of functions (`cache_prepull_popular`, `fetch_popular_images`) need
# agent-wide shared state owned by worker_agent.py (the shutdown event, the
# active-containers map, the API auth headers). Rather than restructure the
# whole agent around a shared context object, they import worker_agent lazily
# inside the function body — this avoids a circular import at module-load
# time (worker_agent imports *this* module at its own top level) while
# preserving the exact same shared objects/behavior as before the split.

import json
import logging
import shutil
import subprocess
import threading
import time
from os import environ

log = logging.getLogger("xcelsior-worker")

IMAGE_CACHE_MAX_GB = float(environ.get("XCELSIOR_IMAGE_CACHE_MAX_GB", "200"))
IMAGE_CACHE_EVICT_LOW_GB = float(environ.get("XCELSIOR_IMAGE_CACHE_EVICT_LOW_GB", "150"))

_image_cache_lock = threading.Lock()
# {image_tag: {"last_used": timestamp, "size_mb": float, "pull_count": int}}
_image_cache_index: dict[str, dict] = {}


def _get_local_images():
    """List locally cached Docker images with sizes."""
    try:
        result = subprocess.run(
            ["docker", "images", "--format", "{{.Repository}}:{{.Tag}} {{.Size}}"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if result.returncode != 0:
            return {}

        images = {}
        for line in result.stdout.strip().split("\n"):
            if not line.strip():
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) != 2:
                continue
            tag, size_str = parts
            # Parse size string (e.g., "2.5GB", "850MB")
            size_mb = _parse_docker_size(size_str)
            images[tag] = size_mb
        return images
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return {}


def _parse_docker_size(size_str):
    """Parse Docker size string to MB."""
    size_str = size_str.strip().upper()
    try:
        if "GB" in size_str:
            return float(size_str.replace("GB", "")) * 1024
        elif "MB" in size_str:
            return float(size_str.replace("MB", ""))
        elif "KB" in size_str:
            return float(size_str.replace("KB", "")) / 1024
        elif "B" in size_str:
            return float(size_str.replace("B", "")) / (1024 * 1024)
        return 0
    except (ValueError, TypeError):
        return 0


def _total_cache_size_mb():
    """Get total size of cached images in MB."""
    with _image_cache_lock:
        sizes = {}
        for reference, entry in _image_cache_index.items():
            identity = entry.get("image_id") or reference
            sizes[identity] = max(sizes.get(identity, 0), entry.get("size_mb", 0))
        return sum(sizes.values())


def _local_image_details(reference):
    """Resolve a local tag or digest without pulling or trusting a stale index."""
    try:
        result = subprocess.run(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                '{"id":{{json .Id}},"size":{{.Size}},'
                '"tags":{{json .RepoTags}},"digests":{{json .RepoDigests}}}',
                reference,
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode:
            return None
        details = json.loads(result.stdout)
        if not isinstance(details.get("id"), str) or not details["id"].startswith("sha256:"):
            return None
        size = details.get("size")
        if type(size) is not int or size < 0:
            return None
        aliases = {reference, details["id"]}
        for field in ("tags", "digests"):
            values = details.get(field) or []
            if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                return None
            aliases.update(values)
        return details["id"], size / (1024 * 1024), aliases
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError, TypeError, AttributeError):
        return None


def cache_image_available(reference):
    """Recognize digest aliases and externally cached images before eviction."""
    details = _local_image_details(reference)
    with _image_cache_lock:
        if details is None:
            _image_cache_index.pop(reference, None)
            return False
        identity, size_mb, aliases = details
        now = time.time()
        for alias in aliases | {reference}:
            if alias not in _image_cache_index and alias != reference:
                continue
            entry = _image_cache_index.setdefault(alias, {"pull_count": 0})
            entry.update(image_id=identity, size_mb=size_mb, last_used=now)
        _image_cache_index[reference]["pull_count"] += 1
        _image_cache_index[reference]["managed"] = True
    return True


def cache_track_pull(image_tag, size_mb=0):
    """Record that an image was pulled/used. Update LRU tracking."""
    with _image_cache_lock:
        if image_tag in _image_cache_index:
            _image_cache_index[image_tag]["last_used"] = time.time()
            _image_cache_index[image_tag]["pull_count"] += 1
            _image_cache_index[image_tag]["managed"] = True
            if size_mb > 0:
                _image_cache_index[image_tag]["size_mb"] = size_mb
        else:
            _image_cache_index[image_tag] = {
                "last_used": time.time(),
                "size_mb": size_mb,
                "pull_count": 1,
                "managed": True,
            }


def cache_evict_lru(exclude_images: set | None = None):
    """Evict least-recently-used images when cache exceeds limit.

    Evicts until cache is below IMAGE_CACHE_EVICT_LOW_GB.
    Never evicts currently-running container images or images in *exclude_images*.
    """
    import worker_agent  # lazy import — worker_agent.* is the source of truth so

    # tests/operators patching worker_agent.IMAGE_CACHE_MAX_GB still take effect.

    exclude_images = exclude_images or set()
    total_mb = _total_cache_size_mb()
    limit_mb = worker_agent.IMAGE_CACHE_MAX_GB * 1024

    if total_mb <= limit_mb:
        return 0

    target_mb = worker_agent.IMAGE_CACHE_EVICT_LOW_GB * 1024
    evicted = 0

    # Get currently running images (do not evict)
    try:
        result = subprocess.run(
            ["docker", "ps", "--format", "{{.Image}}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode:
            return 0  # Unknown running inventory cannot authorize eviction.
        running_images = set(result.stdout.split())
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return 0

    protected = set(exclude_images) | running_images
    for reference in protected.copy():
        details = _local_image_details(reference)
        if details is None:
            if reference in running_images:
                return 0
            continue  # A not-yet-pulled excluded reference has no local aliases.
        protected.update(details[2])

    # Sort by last_used ascending (oldest first)
    with _image_cache_lock:
        sorted_images = sorted(
            _image_cache_index.items(),
            key=lambda x: x[1].get("last_used", 0),
        )

    for image_tag, entry in sorted_images:
        if total_mb <= target_mb:
            break
        if (
            not entry.get("managed", False)
            or image_tag in protected
            or entry.get("image_id") in protected
        ):
            continue

        # Remove image
        try:
            rm = subprocess.run(
                ["docker", "rmi", image_tag],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if rm.returncode == 0:
                size = entry.get("size_mb", 0)
                evicted += 1
                with _image_cache_lock:
                    _image_cache_index.pop(image_tag, None)
                total_mb = _total_cache_size_mb()
                log.info("Cache evicted: %s (%.0f MB freed)", image_tag, size)
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass

    return evicted


def cache_init():
    """Initialize cache index from locally available Docker images.

    Ignore dangling entries. Global pruning could remove another project's
    retained build or rollback image and is not worker cache authority.
    """
    images = _get_local_images()
    with _image_cache_lock:
        for tag, size_mb in images.items():
            # Skip any residual untagged entries
            if "<none>" in tag:
                continue
            if tag not in _image_cache_index:
                _image_cache_index[tag] = {
                    "last_used": time.time(),
                    "size_mb": size_mb,
                    "pull_count": 0,
                    "managed": False,
                }


def _prepull_has_room(image_tag):
    """Whether an optional pull may start now.

    It may while the cache is under its cap and Docker's disk keeps room for one
    container's whole writable quota (``XCELSIOR_CONTAINER_DISK_GB``) above the
    disk guard's tight zone (2 x ``XCELSIOR_HOST_DISK_FLOOR_GB``, where the guard
    starts measuring layers to stop one). A pre-pull only saves a later job a
    wait, so it must never take the space a job needs. The image's size is
    unknown until it is pulled, which is why this runs before every pull rather
    than once per batch. A disk that cannot be read authorizes nothing.
    """
    import worker_agent  # lazy: the disk settings and Docker's root live there

    if _total_cache_size_mb() >= worker_agent.IMAGE_CACHE_MAX_GB * 1024:
        log.debug("Cache full — skipping pre-pull of %s", image_tag)
        return False
    try:
        free = shutil.disk_usage(worker_agent._docker_storage_info()["root"]).free
    except OSError:
        log.debug("Docker's disk could not be read — skipping pre-pull of %s", image_tag)
        return False
    need_gb = worker_agent.CONTAINER_DISK_GB + 2 * worker_agent.HOST_DISK_FLOOR_GB
    if free < need_gb * 1024**3:
        log.debug(
            "%.0f GB free on Docker's disk, a pre-pull needs %d — skipping %s",
            free / 1024**3,
            need_gb,
            image_tag,
        )
        return False
    return True


def cache_prepull_popular(popular_images, max_concurrent=3):
    """Pre-pull popular images during idle time.

    Called from the main loop when the agent has no active work.
    Only pulls images not already cached. Before every pull it checks the cache
    cap and Docker's free disk again (`_prepull_has_room`), so a batch stops
    where either runs out instead of where it started.
    Pulls up to max_concurrent images in parallel (serialized when jobs run).

    Args:
        popular_images: List of image tags ordered by popularity.
        max_concurrent: Max simultaneous docker pulls.
    """
    import concurrent.futures

    import worker_agent  # lazy import — shares worker_agent's shutdown/active-container state

    if worker_agent._active_containers:
        log.debug(
            "Skipping image pre-pull — %d active job(s)", len(worker_agent._active_containers)
        )
        return

    to_pull = []
    for image_tag in popular_images:
        with _image_cache_lock:
            if image_tag in _image_cache_index:
                continue  # Already cached

        to_pull.append(image_tag)

    if not to_pull:
        return

    def _pull_one(img_tag):
        if worker_agent._shutdown.is_set() or worker_agent._active_containers:
            return False
        log.info("Pre-pulling: %s", img_tag)
        try:
            with worker_agent._image_pull_lock:
                # Pulls are serialized by this lock, so the check below sees
                # every earlier pull of the batch already counted.
                if worker_agent._active_containers or not _prepull_has_room(img_tag):
                    return False
                pull = subprocess.Popen(
                    worker_agent.registry_docker_cmd("pull", img_tag),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                # Poll with shutdown check so we can abort quickly on SIGTERM
                while pull.poll() is None:
                    if worker_agent._shutdown.is_set():
                        pull.terminate()
                        pull.wait(timeout=5)
                        return False
                    time.sleep(1)
                if pull.returncode == 0:
                    images = _get_local_images()
                    size_mb = images.get(img_tag, 0)
                    cache_track_pull(img_tag, size_mb)
                    log.info("Pre-pulled %s (%.0f MB)", img_tag, size_mb)
                    return True
                stderr = pull.stdout.read() if pull.stdout else ""
                log.warning(
                    "Pre-pull failed %s: %s", img_tag, stderr[:200] if stderr else "unknown"
                )
        except subprocess.TimeoutExpired:
            log.warning("Pre-pull timed out: %s (>15 min)", img_tag)
        except FileNotFoundError:
            log.error("docker not found — cannot pre-pull")
        return False

    workers = 1 if worker_agent._active_containers else max_concurrent
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_pull_one, to_pull))  # list() forces consumption, surfaces exceptions


def fetch_popular_images():
    """Ask the scheduler for popular/frequently-used images.

    GET /agent/popular-images
    Returns list of image tags.
    """
    import worker_agent  # lazy import — shares worker_agent's requests/auth helpers

    try:
        resp = worker_agent.requests.get(
            worker_agent._api_url("/agent/popular-images"),
            headers=worker_agent._api_headers(),
            timeout=10,
        )
        if resp.status_code == 200:
            return resp.json().get("images", [])
        return []
    except worker_agent.requests.RequestException:
        return []
