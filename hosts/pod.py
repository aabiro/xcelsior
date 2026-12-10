"""The pod rack: a person's GPUs as one rack, what each is doing, and the owner's moves.

A host's GPUs are physical ``host_gpu_devices`` rows on the hosts a person
owns. The owner arranges them into up to eight bays (``gpu_rack_bays``), can
stop offering one (``gpu_rent_pauses``, which the scheduler honours), and a
renter can launch one exact card from the rack (``jobs.pinned_gpu_device_id``,
which the scheduler also honours). A visitor sees only the racked GPUs.

Every figure here is read from what the worker reported and what the platform
recorded; nothing is estimated. A GPU's state uses the scheduler's own rules
(``control_plane.scheduler.filters``) and the track record's hold rule
(``track_record``), so the rack, the hero and placement agree. Shapes match
``api/frontend/src/lib/profile-api.ts`` (``Pod``, ``PodGpu``, ``GpuBench``,
``ActivityItem``).
"""

from __future__ import annotations

import logging
import re
import statistics
import threading
import time
import uuid
from typing import Any, Callable, Iterable

from profiles import POD_MIN_GPUS, ProfileError, iso

log = logging.getLogger("xcelsior.pod")

#: A rack starts with four bays and grows to eight (``gpu_rack_bays.bay`` is 0-7).
BAYS_MIN = 4
BAYS_MAX = 8
#: The verified-GPU counts a pod levels up at. The first is the Pod tag.
POD_LEVELS = (POD_MIN_GPUS, 4, 8)
#: What each level unlocks: the Pod tag and its card art; an image sweep's
#: members land on the owner's GPUs first when nothing else between the
#: candidates differs (``control_plane.scheduler.pod_preference``); the holo
#: frame around the rack.
POD_PERKS = {POD_LEVELS[0]: "pod_tag", POD_LEVELS[1]: "sweeps_first", POD_LEVELS[2]: "holo_frame"}
SWEEPS_FIRST_LEVEL = POD_LEVELS[1]
#: The most items one activity read returns.
ACTIVITY_LIMIT = 40
#: How long a public read reuses the host status, the rate card and the
#: platform medians (seconds). The page polls the pod every 15 s.
HOST_STATUS_TTL_SEC = 15
CACHE_TTL_SEC = 60

#: ``GpuState`` keys.
STATES = ("idle", "busy", "host", "paused", "hold", "verify", "off")
#: A GPU a renter can ask to hear about: not free now, and past its checks.
NOTIFIABLE = frozenset({"busy", "host", "paused", "hold", "off"})
#: Activity kinds only the owner sees.
OWNER_ONLY_KINDS = frozenset({"racked", "moved", "unracked"})

_THROUGHPUT = re.compile(r"throughput=([0-9]+(?:\.[0-9]+)?)\s*Mbps")


def _connection() -> Any:
    from db import pg_connection

    return pg_connection()


def cursor() -> Any:
    """One pooled connection with a dict-row cursor, committed on success."""
    from profiles import cursor as profile_cursor

    return profile_cursor()


def _not_found() -> ProfileError:
    return ProfileError(404, "not_found", "No public profile with that handle")


def _no_gpu() -> ProfileError:
    return ProfileError(404, "gpu_not_found", "No such GPU on this profile")


# ── Pure rules ────────────────────────────────────────────────────────


def bay_count(filled: Iterable[int]) -> int:
    """How many bays the rack shows: four, then one spare past the last filled bay, up to eight."""
    last = max(filled, default=-1)
    return max(BAYS_MIN, min(BAYS_MAX, last + 2))


def pod_level(verified_racked: int) -> int:
    """0, or the highest of 2, 4 and 8 that the verified racked GPUs reach."""
    reached = [level for level in POD_LEVELS if verified_racked >= level]
    return reached[-1] if reached else 0


def pod_perks(level: int) -> list[str]:
    """The perks a pod at ``level`` holds, lowest level first (see ``POD_PERKS``)."""
    return [perk for at, perk in POD_PERKS.items() if level >= at]


def gpu_state(
    *,
    stale: bool,
    busy: bool,
    verifying: bool,
    paused: bool,
    host_using: bool,
    held: bool,
) -> str:
    """What one GPU is doing, as the rack shows it.

    A worker that stopped reporting reads as off whatever else is true. A job
    on the card reads as busy (a re-check or a pause lets it finish). A card
    whose host has not yet passed its checks is verifying. Then the owner's
    choices: a pause, then the host's own use of the card. A held host (a
    re-check is due, the host is draining or the card is unhealthy) holds back
    only what would otherwise be free.
    """
    if stale:
        return "off"
    if busy:
        return "busy"
    if verifying:
        return "verify"
    if paused:
        return "paused"
    if host_using:
        return "host"
    if held:
        return "hold"
    return "idle"


def rack_changes(before: dict[str, int], after: dict[str, int]) -> list[tuple[str, str, int]]:
    """``(kind, gpu_device_id, bay)`` for each GPU the new arrangement racks, moves or unracks."""
    changes: list[tuple[str, str, int]] = []
    for gpu, bay in sorted(after.items(), key=lambda item: item[1]):
        if gpu not in before:
            changes.append(("racked", gpu, bay))
        elif before[gpu] != bay:
            changes.append(("moved", gpu, bay))
    for gpu, bay in sorted(before.items(), key=lambda item: item[1]):
        if gpu not in after:
            changes.append(("unracked", gpu, bay))
    return changes


def display_model(model: str) -> str:
    """The model as the rack names it (``RTX 4090`` for ``NVIDIA GeForce RTX 4090``)."""
    from host_metadata import normalize_gpu_model

    return normalize_gpu_model(model) or str(model or "").strip()


def bench_title(model: str) -> str:
    """The card's own name without the vendor prefix (``GeForce RTX 4090``)."""
    name = str(model or "").strip()
    return name[len("NVIDIA ") :] if name.upper().startswith("NVIDIA ") else name


def network_line(actual: Any) -> str | None:
    """The throughput the worker measured at verification, or None when it measured none."""
    match = _THROUGHPUT.search(str(actual or ""))
    if not match:
        return None
    mbps = float(match.group(1))
    if mbps >= 1000:
        return f"{mbps / 1000:.1f}".rstrip("0").rstrip(".") + " Gbps"
    return f"{mbps:.0f} Mbps"


def pcie_line(gen: Any, width: Any) -> str | None:
    """``PCIe 4.0 ×16`` from the link the worker reported, or None when it reported none."""
    try:
        g, w = int(gen), int(width)
    except (TypeError, ValueError):
        return None
    if g <= 0 or w <= 0:
        return None
    return f"PCIe {g}.0 ×{w}"


def disk_line(total_gib: Any) -> str | None:
    """A disk's size as drives are sold (``2 TB``, ``512 GB``) from the GiB the worker measured."""
    if isinstance(total_gib, bool) or not isinstance(total_gib, (int, float)) or total_gib <= 0:
        return None
    gb = float(total_gib) * 1024**3 / 1000**3
    if gb >= 1000:
        return f"{gb / 1000:.1f}".rstrip("0").rstrip(".") + " TB"
    return f"{gb:.0f} GB"


def _uuid(value: Any) -> str | None:
    try:
        return str(uuid.UUID(str(value)))
    except (TypeError, ValueError, AttributeError):
        return None


# ── Small caches (per worker process) ─────────────────────────────────

_CACHE_LOCK = threading.Lock()
_RATES: dict[tuple[str, int | None, str], tuple[float, int | None]] = {}
_MEDIANS: dict[str, tuple[float, dict[str, float | None]]] = {}
_HOST_STATUS: dict[str, tuple[float, dict]] = {}
_CACHE_MAX = 4096


def _cache_get(store: dict, key: Any) -> Any:
    with _CACHE_LOCK:
        hit = store.get(key)
        if hit and hit[0] > time.monotonic():
            return hit
        store.pop(key, None)
    return None


def _cache_put(store: dict, key: Any, value: Any, ttl: float) -> None:
    with _CACHE_LOCK:
        if len(store) >= _CACHE_MAX:
            store.clear()
        store[key] = (time.monotonic() + ttl, value)


def clear_cache() -> None:
    with _CACHE_LOCK:
        _RATES.clear()
        _MEDIANS.clear()
        _HOST_STATUS.clear()


def listed_rate(model: str, vram_gb: int | None, mode: str) -> int | None:
    """The published rate card's micros per GPU-hour for this card, or None when unpriced.

    The same catalog row ``POST /instance`` quotes when the launch sends
    ``vram_needed_gb`` equal to the card's ``vram_gb``.
    """
    key = (str(model), vram_gb or None, mode)
    hit = _cache_get(_RATES, key)
    if hit is not None:
        return hit[1]
    from service_tier_pricing import listed_rate_micros

    try:
        micros = listed_rate_micros(str(model), vram_gb or None, mode)
    except Exception as exc:  # an unreachable catalog reads as unpriced
        log.debug("rate card read failed for %s: %s", model, type(exc).__name__)
        return None
    _cache_put(_RATES, key, micros, CACHE_TTL_SEC)
    return micros


def _spot_open(device: dict, rate_micros: int | None) -> bool:
    """Whether a spot launch on this card could be placed: the scheduler's spot rule."""
    from spot.feature import spot_global_enabled

    if rate_micros is None or not spot_global_enabled():
        return False
    if device.get("spot_enabled") is not True:
        return False
    slots, floor = device.get("spot_gpu_slots"), device.get("spot_min_cents") or 0
    if type(slots) is not int or slots <= 0 or type(floor) is not int or floor < 0:
        return False
    return floor * 10_000 <= rate_micros


# ── Reading a person's GPUs ───────────────────────────────────────────

_DEVICES = """
    SELECT d.gpu_device_id::text AS gpu_device_id, d.host_id, d.gpu_uuid, d.device_index,
           d.model, d.total_vram_mb, d.health, d.outside_processes, d.outside_vram_mb,
           d.owner_busy, d.gpu_draining,
           h.status AS host_state, h.administrative_state,
           COALESCE(NULLIF(h.payload->>'hostname', ''), h.host_id) AS host_name,
           h.payload->'spot_enabled' AS spot_enabled,
           h.payload->'spot_gpu_slots' AS spot_gpu_slots,
           h.payload->'spot_min_cents' AS spot_min_cents,
           (h.last_observed_at IS NULL
            OR h.last_observed_at < statement_timestamp()
                                   - make_interval(secs => %(fresh)s)) AS stale,
           p.paused_at IS NOT NULL AS paused,
           EXISTS (SELECT 1 FROM preemption_plan_devices n
                    WHERE n.gpu_device_id = d.gpu_device_id AND n.held) AS held_by_plan,
           a.allocated_at, a.started_at, a.job_owner,
           (SELECT max(b.run_at) FROM benchmarks b
             WHERE b.host_id = d.host_id AND b.gpu_uuid = d.gpu_uuid
               AND b.benchmark_type = 'xcelsior-bench') AS benched_at
      FROM host_gpu_devices d
      JOIN hosts h ON h.host_id = d.host_id
      LEFT JOIN gpu_rent_pauses p ON p.gpu_device_id = d.gpu_device_id
      LEFT JOIN LATERAL (
          SELECT a.allocated_at, t.started_at,
                 COALESCE(NULLIF(j.owner_id, ''), j.payload->>'owner') AS job_owner
            FROM gpu_device_allocations a
            JOIN job_attempts t ON t.attempt_id = a.attempt_id
            JOIN jobs j ON j.job_id = a.job_id
           WHERE a.gpu_device_id = d.gpu_device_id AND a.released_at IS NULL
           ORDER BY a.allocated_at DESC
           LIMIT 1) a ON TRUE
     WHERE d.host_id = ANY(%(hosts)s)
       AND d.retired_at IS NULL
       AND d.parent_gpu_device_id IS NULL
       AND d.gpu_uuid ~ %(pattern)s
     ORDER BY d.host_id, d.device_index NULLS LAST, d.gpu_uuid
"""


def _owner_row(cur: Any, user_id: str) -> dict | None:
    cur.execute(
        """SELECT user_id, email, customer_id, provider_id, username
             FROM users WHERE user_id = %(u)s""",
        {"u": user_id},
    )
    row = cur.fetchone()
    return dict(row) if row else None


def _freshness_timeout() -> int:
    from control_plane.scheduler.config import SchedulerConfig

    return SchedulerConfig.from_env().host_freshness_timeout_sec


def _devices(cur: Any, host_ids: list[str]) -> list[dict]:
    if not host_ids:
        return []
    from control_plane.scheduler.filters import PHYSICAL_GPU_UUID_PATTERN

    cur.execute(
        _DEVICES,
        {"hosts": host_ids, "fresh": _freshness_timeout(), "pattern": PHYSICAL_GPU_UUID_PATTERN},
    )
    return [dict(r) for r in cur.fetchall()]


def _rack(cur: Any, user_id: str) -> dict[str, int]:
    cur.execute(
        "SELECT gpu_device_id::text AS gpu, bay FROM gpu_rack_bays WHERE user_id = %(u)s",
        {"u": user_id},
    )
    return {str(r["gpu"]): int(r["bay"]) for r in cur.fetchall()}


def _verification_facts(cur: Any, host_ids: list[str], now: float) -> dict[str, dict]:
    """Per host: the track record's verification view, the hold rule, and when it verified."""
    if not host_ids:
        return {}
    from track_record import _held, _verifications

    facts = _verifications(cur, host_ids, now)
    cur.execute(
        "SELECT host_id, verified_at FROM host_verifications WHERE host_id = ANY(%(h)s)",
        {"h": host_ids},
    )
    verified_at = {str(r["host_id"]): r["verified_at"] for r in cur.fetchall()}
    out: dict[str, dict] = {}
    for host_id in host_ids:
        v = facts.get(host_id)
        out[host_id] = {
            "freshness": (v or {}).get("freshness") or "unverified",
            "held": _held(v),
            "checks_passed": (
                sum(1 for s in v["status"].values() if s == "pass") if v is not None else None
            ),
            "network": ((v or {}).get("checks") or {}).get("network_quality", {}).get("actual"),
            "verified_at": verified_at.get(host_id),
        }
    return out


def _gpu_view(
    device: dict,
    verification: dict,
    *,
    viewer_ids: set[str],
    notify: set[str],
) -> dict:
    """One ``PodGpu`` from a device row and its host's verification facts."""
    from control_plane.scheduler.filters import (
        SCHEDULABLE_DEVICE_HEALTH,
        device_host_busy,
        device_outside_use,
    )
    from verification import verification_check_count

    freshness = verification["freshness"]
    allocated = device.get("allocated_at") is not None
    busy = allocated or bool(device.get("held_by_plan"))
    host_using = (
        device_outside_use(device.get("outside_processes"), device.get("outside_vram_mb"))
        is not None
        or device_host_busy(device.get("owner_busy"), device.get("gpu_draining")) is not None
    )
    unschedulable = (
        str(device.get("host_state") or "") != "active"
        or str(device.get("administrative_state") or "") != "admitted"
        or str(device.get("health") or "") not in SCHEDULABLE_DEVICE_HEALTH
    )
    verified = freshness in ("verified", "overdue")
    state = gpu_state(
        stale=bool(device.get("stale")),
        busy=busy,
        verifying=freshness in ("unverified", "verifying"),
        paused=bool(device.get("paused")),
        host_using=host_using,
        held=verification["held"] or freshness != "verified" or unschedulable,
    )
    model = str(device.get("model") or "")
    vram_gb = round(int(device.get("total_vram_mb") or 0) / 1024)
    on_demand = listed_rate(model, vram_gb or None, "on_demand")
    spot = listed_rate(model, vram_gb or None, "spot")
    since = device.get("started_at") or device.get("allocated_at")
    return {
        "gpu_device_id": str(device["gpu_device_id"]),
        "host_id": str(device["host_id"]),
        "model": display_model(model),
        "vram_gb": vram_gb,
        "host_name": str(device.get("host_name") or device["host_id"]),
        "state": state,
        "busy_since": iso(since) if state == "busy" and since is not None else None,
        "mine": state == "busy" and str(device.get("job_owner") or "") in viewer_ids,
        "pause_pending": state == "busy" and bool(device.get("paused")),
        "checks_passed": verification["checks_passed"],
        "checks_total": verification_check_count(),
        "verified_at": iso(verification["verified_at"]) if verified else None,
        "benched_at": iso(device.get("benched_at")),
        "rate_micros_per_hour": {
            "on_demand": on_demand,
            "spot": spot if _spot_open(device, spot) else None,
        },
        "notify_requested": str(device["gpu_device_id"]) in notify,
    }


def _empty_host_status() -> dict:
    return {
        "online": False,
        "last_report_at": None,
        "hold": False,
        "free_gpus": 0,
        "pod_count": 0,
    }


def host_status(cur: Any, owner: dict, *, fresh: bool = False) -> dict:
    """``HostStatus`` for the person's machines, from the track record's one rule."""
    key = str(owner["user_id"])
    if not fresh:
        hit = _cache_get(_HOST_STATUS, key)
        if hit is not None:
            return dict(hit[1])
    from track_record import host_status as track_record_host_status

    status = track_record_host_status(cur, owner) or _empty_host_status()
    _cache_put(_HOST_STATUS, key, status, HOST_STATUS_TTL_SEC)
    return dict(status)


def _notify_set(cur: Any, viewer: dict | None, device_ids: list[str]) -> set[str]:
    viewer_id = str((viewer or {}).get("user_id") or "")
    if not viewer_id or not device_ids:
        return set()
    cur.execute(
        """SELECT gpu_device_id::text AS gpu FROM gpu_free_alerts
            WHERE user_id = %(u)s AND gpu_device_id = ANY(%(g)s::uuid[])""",
        {"u": viewer_id, "g": device_ids},
    )
    return {str(r["gpu"]) for r in cur.fetchall()}


def _load(cur: Any, owner: dict, *, now: float | None = None) -> dict:
    """Everything the rack needs about one person's GPUs, before any viewer filter."""
    from ownership import host_ids_owned_by

    current = now if now is not None else time.time()
    host_ids = host_ids_owned_by(cur, owner)
    devices = _devices(cur, host_ids)
    present = {d["gpu_device_id"] for d in devices}
    rack = {gpu: bay for gpu, bay in _rack(cur, str(owner["user_id"])).items() if gpu in present}
    return {
        "host_ids": host_ids,
        "devices": devices,
        "rack": rack,
        "verification": _verification_facts(cur, host_ids, current),
    }


def _is_partner(cur: Any, user_id: str) -> bool:
    cur.execute("SELECT kind FROM user_profiles WHERE user_id = %(u)s", {"u": user_id})
    row = cur.fetchone()
    return bool(row) and str(row["kind"]) == "partner"


def build_pod(
    cur: Any,
    owner: dict,
    viewer: dict | None,
    viewer_ids: set[str],
    *,
    now: float | None = None,
) -> dict:
    """The ``Pod`` as this viewer may see it: the owner sees the tray, others only the rack.

    A partner's whole fleet is its listing (a data centre racks no eight GPUs
    of a few hundred), so everyone sees all of a partner's GPUs.
    """
    is_owner = bool(viewer and str(viewer.get("user_id")) == str(owner["user_id"]))
    loaded = _load(cur, owner, now=now)
    rack: dict[str, int] = loaded["rack"]
    fleet = _is_partner(cur, str(owner["user_id"]))
    devices = [d for d in loaded["devices"] if is_owner or fleet or d["gpu_device_id"] in rack]
    notify = _notify_set(cur, None if is_owner else viewer, [d["gpu_device_id"] for d in devices])
    gpus = {
        d["gpu_device_id"]: _gpu_view(
            d,
            loaded["verification"].get(d["host_id"])
            or {
                "freshness": "unverified",
                "held": False,
                "checks_passed": None,
                "network": None,
                "verified_at": None,
            },
            viewer_ids=viewer_ids,
            notify=notify,
        )
        for d in devices
    }
    bays: list[str | None] = [None] * bay_count(rack.values())
    for gpu, bay in rack.items():
        bays[bay] = gpu
    tray = (
        [d["gpu_device_id"] for d in devices if d["gpu_device_id"] not in rack] if is_owner else []
    )
    count = sum(
        1
        for gpu in rack
        if (loaded["verification"].get(gpus[gpu]["host_id"]) or {}).get("freshness") == "verified"
    )
    return {
        "bays": bays,
        "tray": tray,
        "gpus": gpus,
        "count": count,
        "level": pod_level(count),
        "perks": pod_perks(pod_level(count)),
        "host": (
            host_status(cur, owner, fresh=is_owner) if loaded["host_ids"] else _empty_host_status()
        ),
    }


# ── Who is looking at whom ────────────────────────────────────────────


def visible_owner(cur: Any, raw_handle: str, viewer: dict | None) -> tuple[dict, bool]:
    """The person behind a handle and whether the viewer is them; not found when private.

    The same rule as the profile itself (``profiles.visible``): the owner
    always, everyone else once the profile is public.
    """
    from usernames import resolve

    found = resolve(cur, raw_handle)
    if not found:
        raise _not_found()
    owner = _owner_row(cur, found[0])
    if not owner:
        raise _not_found()
    is_owner = bool(viewer and str(viewer.get("user_id") or "") == str(owner["user_id"]))
    if not is_owner:
        cur.execute(
            "SELECT is_public FROM user_profiles WHERE user_id = %(u)s", {"u": owner["user_id"]}
        )
        row = cur.fetchone()
        if not (row and row["is_public"]):
            raise _not_found()
    return owner, is_owner


def _me(cur: Any, viewer: dict) -> dict:
    owner = _owner_row(cur, str(viewer.get("user_id") or ""))
    if not owner:
        raise ProfileError(403, "account_required", "Sign in with an Xcelsior account")
    return owner


def public_pod(cur: Any, raw_handle: str, viewer: dict | None, viewer_ids: set[str]) -> dict:
    """``GET /api/profiles/{handle}/pod``."""
    owner, _ = visible_owner(cur, raw_handle, viewer)
    return build_pod(cur, owner, viewer, viewer_ids)


# ── The owner's moves ─────────────────────────────────────────────────


def _lock_rack(cur: Any, user_id: str) -> None:
    cur.execute("SELECT pg_advisory_xact_lock(hashtext(%(k)s))", {"k": f"pod-rack:{user_id}"})


def _verified_racked(loaded: dict, rack: dict[str, int]) -> int:
    hosts = {d["gpu_device_id"]: d["host_id"] for d in loaded["devices"]}
    return sum(
        1
        for gpu in rack
        if gpu in hosts
        and (loaded["verification"].get(hosts[gpu]) or {}).get("freshness") == "verified"
    )


def owner_pod_level(cur: Any, user_id: str, *, now: float | None = None) -> int:
    """The pod level ``user_id`` holds now: their racked GPUs on verified hosts.

    The same count a profile shows (``build_pod``), read for the scheduler.
    """
    if not user_id:
        return 0
    loaded = _load(cur, {"user_id": user_id}, now=now)
    return pod_level(_verified_racked(loaded, loaded["rack"]))


def _record_level(cur: Any, user_id: str, level: int) -> None:
    """A ``pod_level`` event the first time the pod reaches a level it never held."""
    if level <= 0:
        return
    cur.execute(
        """SELECT COALESCE(max(level), 0) AS top FROM pod_events
            WHERE user_id = %(u)s AND kind = 'pod_level'""",
        {"u": user_id},
    )
    row = cur.fetchone()
    if level > int((row or {}).get("top") or 0):
        cur.execute(
            "INSERT INTO pod_events (user_id, kind, level) VALUES (%(u)s, 'pod_level', %(l)s)",
            {"u": user_id, "l": level},
        )


def set_rack(cur: Any, viewer: dict, bays: list[Any], viewer_ids: set[str]) -> dict:
    """``PUT /api/profiles/me/rack``: replace the whole arrangement in one transaction."""
    me = _me(cur, viewer)
    user_id = str(me["user_id"])
    if len(bays) > BAYS_MAX:
        raise ProfileError(422, "too_many_bays", f"A rack has at most {BAYS_MAX} bays")
    after: dict[str, int] = {}
    for bay, raw in enumerate(bays):
        if raw is None or raw == "":
            continue
        gpu = _uuid(raw)
        if gpu is None:
            raise ProfileError(422, "not_your_gpu", "That GPU is not one of yours")
        if gpu in after:
            raise ProfileError(422, "duplicate_gpu", "A GPU can sit in one bay only")
        after[gpu] = bay
    _lock_rack(cur, user_id)
    loaded = _load(cur, me)
    mine = {d["gpu_device_id"] for d in loaded["devices"]}
    if any(gpu not in mine for gpu in after):
        raise ProfileError(422, "not_your_gpu", "That GPU is not one of yours")
    before: dict[str, int] = loaded["rack"]
    changes = rack_changes(before, after)
    if changes:
        # A card that changed hands may still carry its old owner's bay.
        cur.execute(
            """DELETE FROM gpu_rack_bays
                WHERE user_id = %(u)s OR gpu_device_id = ANY(%(g)s::uuid[])""",
            {"u": user_id, "g": list(after)},
        )
        for gpu, bay in after.items():
            cur.execute(
                """INSERT INTO gpu_rack_bays (gpu_device_id, user_id, bay)
                   VALUES (%(g)s::uuid, %(u)s, %(b)s)""",
                {"g": gpu, "u": user_id, "b": bay},
            )
        for kind, gpu, bay in changes:
            cur.execute(
                """INSERT INTO pod_events (user_id, gpu_device_id, kind, bay)
                   VALUES (%(u)s, %(g)s::uuid, %(k)s, %(b)s)""",
                {"u": user_id, "g": gpu, "k": kind, "b": bay},
            )
        _record_level(cur, user_id, pod_level(_verified_racked(loaded, after)))
    return build_pod(cur, me, viewer, viewer_ids)


def _own_device(cur: Any, me: dict, gpu_id: str) -> tuple[dict, str]:
    gpu = _uuid(gpu_id)
    loaded = _load(cur, me)
    if gpu is None or gpu not in {d["gpu_device_id"] for d in loaded["devices"]}:
        raise ProfileError(404, "gpu_not_found", "That GPU is not one of yours")
    return loaded, gpu


def pause_gpu(cur: Any, viewer: dict, gpu_id: str, viewer_ids: set[str]) -> dict:
    """``PUT /api/profiles/me/gpus/{id}/pause``: stop offering one GPU; a running job finishes."""
    me = _me(cur, viewer)
    _lock_rack(cur, str(me["user_id"]))
    loaded, gpu = _own_device(cur, me, gpu_id)
    cur.execute(
        """INSERT INTO gpu_rent_pauses (gpu_device_id, paused_by)
           VALUES (%(g)s::uuid, %(u)s) ON CONFLICT (gpu_device_id) DO NOTHING
           RETURNING gpu_device_id""",
        {"g": gpu, "u": me["user_id"]},
    )
    if cur.fetchone():
        cur.execute(
            """INSERT INTO pod_events (user_id, gpu_device_id, kind, bay)
               VALUES (%(u)s, %(g)s::uuid, 'paused', %(b)s)""",
            {"u": me["user_id"], "g": gpu, "b": loaded["rack"].get(gpu)},
        )
    return build_pod(cur, me, viewer, viewer_ids)


def resume_gpu(cur: Any, viewer: dict, gpu_id: str, viewer_ids: set[str]) -> dict:
    """``DELETE /api/profiles/me/gpus/{id}/pause``: offer the GPU again."""
    me = _me(cur, viewer)
    _lock_rack(cur, str(me["user_id"]))
    loaded, gpu = _own_device(cur, me, gpu_id)
    cur.execute(
        "DELETE FROM gpu_rent_pauses WHERE gpu_device_id = %(g)s::uuid RETURNING gpu_device_id",
        {"g": gpu},
    )
    if cur.fetchone():
        cur.execute(
            """INSERT INTO pod_events (user_id, gpu_device_id, kind, bay)
               VALUES (%(u)s, %(g)s::uuid, 'resumed', %(b)s)""",
            {"u": me["user_id"], "g": gpu, "b": loaded["rack"].get(gpu)},
        )
    return build_pod(cur, me, viewer, viewer_ids)


# ── One GPU's benchmark ───────────────────────────────────────────────


def _visible_device(cur: Any, raw_handle: str, viewer: dict | None, gpu_id: str) -> tuple:
    owner, is_owner = visible_owner(cur, raw_handle, viewer)
    gpu = _uuid(gpu_id)
    loaded = _load(cur, owner)
    device = next((d for d in loaded["devices"] if d["gpu_device_id"] == gpu), None)
    if device is None or not (is_owner or gpu in loaded["rack"]):
        raise _no_gpu()
    return owner, is_owner, loaded, device


def platform_medians(cur: Any, model: str) -> dict[str, float | None]:
    """The median of each figure over the latest run of every GPU of this model on Xcelsior."""
    key = display_model(model)
    hit = _cache_get(_MEDIANS, key)
    if hit is not None:
        return hit[1]
    cur.execute(
        """SELECT gpu_model, details FROM (
               SELECT DISTINCT ON (host_id, gpu_uuid) gpu_model, details
                 FROM benchmarks
                WHERE benchmark_type = 'xcelsior-bench' AND gpu_uuid <> ''
                  AND gpu_model ILIKE %(like)s
                ORDER BY host_id, gpu_uuid, run_at DESC) latest""",
        {"like": "%" + key.replace("%", "").replace("_", "\\_") + "%"},
    )
    rows = [r for r in cur.fetchall() if display_model(str(r["gpu_model"] or "")) == key]
    medians: dict[str, float | None] = {}
    for field in ("fp16_tflops", "memory_bandwidth_gbps", "pcie_h2d_gbps"):
        values = []
        for r in rows:
            details = r["details"] if isinstance(r["details"], dict) else {}
            value = details.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                values.append(float(value))
        medians[field] = round(statistics.median(values), 2) if values else None
    _cache_put(_MEDIANS, key, medians, CACHE_TTL_SEC)
    return medians


def _machine(cur: Any, host_id: str) -> dict:
    """The host's CPU, memory and disk from its latest verification that reported them.

    They describe the machine, so every card in it shares them. Re-checked on
    read with the same rule that kept them (``verification.system_specs``).
    """
    from verification import system_specs

    cur.execute(
        """SELECT details->'system' AS system FROM benchmarks
            WHERE host_id = %(h)s AND benchmark_type = 'xcelsior-bench'
              AND details ? 'system'
            ORDER BY run_at DESC LIMIT 1""",
        {"h": host_id},
    )
    row = cur.fetchone()
    return system_specs((row or {}).get("system"))


def _whole(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


def _figure(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def gpu_bench(cur: Any, raw_handle: str, viewer: dict | None, gpu_id: str) -> dict:
    """``GET /api/profiles/{handle}/gpus/{id}/bench``: the card's latest xcelsior-bench run.

    From agent 2.5.2 the verification benches every card, each keyed by the
    UUID its own run measured; a card with no run of its own (an older agent
    benched only one, or its host was using it) reads as not benched, every
    figure null, rather than borrowing its neighbour's run. ``concurrent_gpus``
    is how many cards were under load together in that run (2.5.2 loads them
    all at once), so its temperature and throttling are the box at full load;
    ``verdict`` is ``fail`` with no figures for a card whose run failed under
    that load. The system line
    carries what the worker reports about the machine: the PCIe link (for the
    card its telemetry describes), the network throughput measured at
    verification, and the CPU, memory and Docker disk it read at the host's
    latest verification that reported them (``verification.system_specs``).
    Anything not reported is null.
    """
    from host_evidence import bench_summary

    _, _, loaded, device = _visible_device(cur, raw_handle, viewer, gpu_id)
    cur.execute(
        """SELECT gpu_model, run_at, details, bench_version, verdict
             FROM benchmarks
            WHERE host_id = %(h)s AND gpu_uuid = %(u)s AND benchmark_type = 'xcelsior-bench'
            ORDER BY run_at DESC LIMIT 1""",
        {"h": device["host_id"], "u": device["gpu_uuid"]},
    )
    row = cur.fetchone()
    summary = bench_summary(row["details"], dict(row)) if row else None
    details = row["details"] if row and isinstance(row["details"], dict) else {}
    medians = platform_medians(cur, str(device.get("model") or "")) if summary else {}
    sustained = (summary or {}).get("sustained") or {}
    throttle = _figure(sustained.get("thermal_throttle_share"))

    def perf(field: str) -> dict:
        return {
            "value": _figure((summary or {}).get(field)),
            "median": medians.get(field) if summary else None,
        }

    pcie = None
    if device.get("device_index") in (0, None):
        cur.execute(
            """SELECT sample FROM telemetry_latest
                WHERE host_id = %(h)s AND gpu_uuid = ''""",
            {"h": device["host_id"]},
        )
        sample = (cur.fetchone() or {}).get("sample") or {}
        metrics = sample.get("metrics") if isinstance(sample, dict) else None
        if isinstance(metrics, dict):
            pcie = pcie_line(metrics.get("pcie_gen"), metrics.get("pcie_width"))
    network = network_line((loaded["verification"].get(device["host_id"]) or {}).get("network"))
    machine = _machine(cur, str(device["host_id"]))
    return {
        "gpu_device_id": device["gpu_device_id"],
        "title": bench_title(str(device.get("model") or "")),
        "ran_at": iso(summary["ran_at"]) if summary else None,
        "bench_version": str((summary or {}).get("bench_version") or ""),
        "verdict": (summary or {}).get("verdict") or None,
        "concurrent_gpus": _whole(details.get("concurrent_gpus")),
        "allocatable_vram_gb": _figure((summary or {}).get("allocatable_vram_gb")),
        "sustained_clock_mhz": _figure(sustained.get("sm_clock_p50_mhz")),
        "peak_temp_c": _figure(sustained.get("temp_peak_c")),
        "thermal_throttle_pct": round(throttle * 100, 1) if throttle is not None else None,
        "perf": {
            "fp16_tflops": perf("fp16_tflops"),
            "memory_bandwidth_gbps": perf("memory_bandwidth_gbps"),
            "pcie_h2d_gbps": perf("pcie_h2d_gbps"),
        },
        "system": {
            "pcie": pcie,
            "cpu": machine.get("cpu_model"),
            "cpu_cores": machine.get("cpu_cores"),
            "cpu_threads": machine.get("cpu_threads"),
            "ram_gb": machine.get("ram_gb"),
            "disk": disk_line((machine.get("disk") or {}).get("total_gb")),
            "disk_free_gb": (machine.get("disk") or {}).get("free_gb"),
            "network": network,
        },
    }


# ── Activity ──────────────────────────────────────────────────────────


def _span(seconds: float) -> dict:
    """A duration as whole minutes under an hour, else hours to one decimal."""
    seconds = max(0.0, float(seconds))
    if seconds < 3600:
        return {"minutes": max(1, round(seconds / 60))}
    return {"hours": round(seconds / 3600, 1)}


def _epoch(value: Any) -> float | None:
    if value is None:
        return None
    if hasattr(value, "timestamp"):
        return float(value.timestamp())
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _host_use_items(cur: Any, gpus: list[str], add: Callable[..., None]) -> None:
    """``host_using`` when the host's own processes took a GPU, ``host_done`` when they let go.

    Read from the events ``control_plane.physical_inventory`` writes on each
    change; ``host_done`` carries how long the use lasted when its start is in
    the window. Process counts and memory stay in the event, never in the feed.
    """
    from events import EventType

    started, ended = EventType.GPU_OUTSIDE_USE_STARTED.value, EventType.GPU_OUTSIDE_USE_ENDED.value
    cur.execute(
        """SELECT event_id, entity_id AS gpu, event_type, timestamp FROM events
            WHERE entity_type = 'gpu' AND entity_id = ANY(%(g)s) AND event_type = ANY(%(k)s)
            ORDER BY timestamp DESC, event_id DESC LIMIT %(n)s""",
        {"g": gpus, "k": [started, ended], "n": ACTIVITY_LIMIT * 2},
    )
    rows = sorted(cur.fetchall(), key=lambda r: (float(r["timestamp"]), str(r["event_id"])))
    since: dict[str, float] = {}
    for r in rows:
        gpu, at, key = str(r["gpu"]), float(r["timestamp"]), f"host-{r['event_id']}"
        if r["event_type"] == started:
            if gpu not in since:
                since[gpu] = at
                add(at, "host_using", gpu=gpu, key=key)
            continue
        began = since.pop(gpu, None)
        add(
            at,
            "host_done",
            gpu=gpu,
            key=key,
            params=_span(at - began) if began is not None else None,
        )


def activity(
    cur: Any,
    raw_handle: str,
    viewer: dict | None,
    viewer_ids: set[str],
    gpu_id: str | None = None,
) -> dict:
    """``GET /api/profiles/{handle}/activity``: newest first, at most forty.

    Rentals say when a job started and how long it ran, never what it was,
    whose it was or what image it used; ``mine`` marks the viewer's own. The
    host's own use of a GPU (outside use, observed by its worker) says when it
    started and, once it ended, how long it lasted, never what ran or how much
    memory it held. Rack moves are the owner's only. A visitor sees only the
    racked GPUs and the machines they sit in.
    """
    owner, is_owner = visible_owner(cur, raw_handle, viewer)
    loaded = _load(cur, owner)
    host_of = {d["gpu_device_id"]: d["host_id"] for d in loaded["devices"]}
    shown = set(host_of) if is_owner else {g for g in host_of if g in loaded["rack"]}
    if gpu_id is not None:
        gpu = _uuid(gpu_id)
        if gpu is None or gpu not in shown:
            raise _no_gpu()
        shown = {gpu}
    hosts = sorted({host_of[g] for g in shown})
    items: list[tuple[float, dict]] = []

    def add(at: Any, kind: str, *, gpu: str | None, key: str, params=None, mine=False) -> None:
        epoch = _epoch(at)
        if epoch is None:
            return
        items.append(
            (
                epoch,
                {
                    "id": key,
                    "at": iso(epoch),
                    "gpu_device_id": gpu,
                    "kind": kind,
                    "params": params or {},
                    "mine": mine,
                    "owner_only": kind in OWNER_ONLY_KINDS,
                },
            )
        )

    if shown:
        cur.execute(
            """SELECT a.allocation_id::text AS id, a.gpu_device_id::text AS gpu,
                      t.started_at, a.released_at,
                      COALESCE(NULLIF(j.owner_id, ''), j.payload->>'owner') AS job_owner
                 FROM gpu_device_allocations a
                 JOIN job_attempts t ON t.attempt_id = a.attempt_id
                 JOIN jobs j ON j.job_id = a.job_id
                WHERE a.gpu_device_id = ANY(%(g)s::uuid[]) AND t.started_at IS NOT NULL
                ORDER BY COALESCE(a.released_at, t.started_at) DESC
                LIMIT %(n)s""",
            {"g": sorted(shown), "n": ACTIVITY_LIMIT},
        )
        for r in cur.fetchall():
            mine = str(r["job_owner"] or "") in viewer_ids
            add(r["started_at"], "rented", gpu=r["gpu"], key=f"rent-{r['id']}", mine=mine)
            if r["released_at"] is not None:
                ran = (_epoch(r["released_at"]) or 0) - (_epoch(r["started_at"]) or 0)
                add(
                    r["released_at"],
                    "finished",
                    gpu=r["gpu"],
                    key=f"done-{r['id']}",
                    params=_span(ran),
                    mine=mine,
                )
        _host_use_items(cur, sorted(shown), add)

    if hosts:
        from sla import MONITORING_STARTED

        cur.execute(
            """SELECT id, start_ts, end_ts FROM sla_downtime
                WHERE host_id = ANY(%(h)s) AND resolved = 1 AND reason <> %(m)s
                  AND end_ts > start_ts
                ORDER BY end_ts DESC LIMIT %(n)s""",
            {"h": hosts, "m": MONITORING_STARTED, "n": ACTIVITY_LIMIT},
        )
        for r in cur.fetchall():
            add(
                r["end_ts"],
                "online_again",
                gpu=None,
                key=f"up-{r['id']}",
                params=_span(float(r["end_ts"]) - float(r["start_ts"])),
            )
        # Verification history writes a row per run; only the changes are news.
        cur.execute(
            """SELECT id, state, prev, timestamp FROM (
                   SELECT id, state, timestamp,
                          lag(state) OVER (PARTITION BY host_id ORDER BY timestamp, id) AS prev
                     FROM verification_history WHERE host_id = ANY(%(h)s)) v
                WHERE (state = 'verified' AND prev IS DISTINCT FROM 'verified')
                   OR (state <> 'verified' AND prev IS NULL)
                ORDER BY timestamp DESC LIMIT %(n)s""",
            {"h": hosts, "n": ACTIVITY_LIMIT},
        )
        for r in cur.fetchall():
            kind = "verified" if r["state"] == "verified" else "verifying"
            add(r["timestamp"], kind, gpu=None, key=f"check-{r['id']}")

    cur.execute(
        """SELECT id, gpu_device_id::text AS gpu, kind, bay, level, at FROM pod_events
            WHERE user_id = %(u)s AND (%(owner)s OR kind NOT IN ('racked', 'moved', 'unracked'))
            ORDER BY at DESC, id DESC LIMIT %(n)s""",
        {"u": owner["user_id"], "owner": is_owner, "n": ACTIVITY_LIMIT * 2},
    )
    for r in cur.fetchall():
        gpu = r["gpu"]
        if gpu is not None and gpu not in shown:
            continue
        if gpu is None and gpu_id is not None:
            continue
        params: dict[str, int] = {}
        if r["bay"] is not None:
            params["bay"] = int(r["bay"])
        if r["level"] is not None:
            params["level"] = int(r["level"])
        add(r["at"], str(r["kind"]), gpu=gpu, key=f"pod-{r['id']}", params=params)

    items.sort(key=lambda item: (item[0], item[1]["id"]), reverse=True)
    return {"items": [item for _, item in items[:ACTIVITY_LIMIT]]}


# ── "Tell me when it is free" ─────────────────────────────────────────


def set_notify(
    cur: Any,
    raw_handle: str,
    viewer: dict,
    gpu_id: str,
    viewer_ids: set[str],
    *,
    locale: str | None = None,
) -> dict:
    """``PUT /api/profiles/{handle}/gpus/{id}/notify``: one notice when this GPU is next free.

    ``locale`` (``en`` or ``fr``, from the site's language cookie) is kept as
    the account's ``preferences.locale``, the language its notice email is
    written in (``gpu_free_emails``).
    """
    owner, is_owner, loaded, device = _visible_device(cur, raw_handle, viewer, gpu_id)
    if is_owner:
        raise ProfileError(409, "own_gpu", "This is your own GPU")
    if device["gpu_device_id"] not in loaded["rack"]:
        raise _no_gpu()
    view = _gpu_view(
        device,
        loaded["verification"].get(device["host_id"])
        or {
            "freshness": "unverified",
            "held": False,
            "checks_passed": None,
            "network": None,
            "verified_at": None,
        },
        viewer_ids=viewer_ids,
        notify=set(),
    )
    if view["state"] == "idle":
        raise ProfileError(409, "already_free", "That GPU is free now")
    if view["state"] not in NOTIFIABLE:
        raise ProfileError(409, "not_yet_offered", "That GPU is still running its checks")
    cur.execute(
        """INSERT INTO gpu_free_alerts (user_id, gpu_device_id)
           VALUES (%(u)s, %(g)s::uuid) ON CONFLICT DO NOTHING""",
        {"u": str(viewer["user_id"]), "g": device["gpu_device_id"]},
    )
    if locale in ("en", "fr"):
        cur.execute(
            """UPDATE users
                  SET preferences = COALESCE(preferences, '{}'::jsonb)
                                    || jsonb_build_object('locale', %(l)s::text)
                WHERE user_id = %(u)s""",
            {"u": str(viewer["user_id"]), "l": locale},
        )
    return {"notify_requested": True}


def clear_notify(cur: Any, raw_handle: str, viewer: dict, gpu_id: str) -> dict:
    """``DELETE /api/profiles/{handle}/gpus/{id}/notify``."""
    gpu = _uuid(gpu_id)
    visible_owner(cur, raw_handle, viewer)
    if gpu is not None:
        cur.execute(
            "DELETE FROM gpu_free_alerts WHERE user_id = %(u)s AND gpu_device_id = %(g)s::uuid",
            {"u": str(viewer["user_id"]), "g": gpu},
        )
    return {"notify_requested": False}


def send_free_gpu_alerts(
    *,
    send: Callable[[str, str, str, str], bool] | None = None,
    base_url: str | None = None,
) -> int:
    """Tell everyone waiting on a racked GPU that is free now, once, and forget the request.

    Runs as a background task. The GPU's state comes from the same rules the
    rack shows; a request on a GPU that is not racked on a public profile is
    kept until it is. Each notice and its row's removal commit together.
    After the commit, each person whose settings allow it also gets the
    notice by email (``gpu_free_emails``), through the mailer every other
    notice email uses; ``send(subject, text, html, to)`` replaces it in tests.
    A failed email is logged, never retried: the in-app notice stands.
    Returns the number of notices written.
    """
    import gpu_free_emails
    from db import NotificationStore
    from ownership import owner_user_id_of_host

    sent: list[str] = []
    emails: list[tuple[str, str, str, str, str]] = []  # (to, locale, handle, model, name)
    with cursor() as cur:
        cur.execute("""SELECT DISTINCT d.host_id FROM gpu_free_alerts a
                 JOIN host_gpu_devices d ON d.gpu_device_id = a.gpu_device_id
                WHERE d.retired_at IS NULL""")
        host_ids = [str(r["host_id"]) for r in cur.fetchall()]
        owners: set[str] = set()
        for host_id in host_ids:
            cur.execute(
                "SELECT host_id, owner_id, payload FROM hosts WHERE host_id = %(h)s",
                {"h": host_id},
            )
            host = cur.fetchone()
            user_id = owner_user_id_of_host(cur, dict(host)) if host else None
            if user_id:
                owners.add(user_id)
        for user_id in sorted(owners):
            owner = _owner_row(cur, user_id)
            if not owner or not owner.get("username"):
                continue
            cur.execute("SELECT is_public FROM user_profiles WHERE user_id = %(u)s", {"u": user_id})
            row = cur.fetchone()
            if not (row and row["is_public"]):
                continue
            pod = build_pod(cur, owner, None, set())
            free = [g for g, view in pod["gpus"].items() if view["state"] == "idle"]
            if not free:
                continue
            cur.execute(
                """DELETE FROM gpu_free_alerts a USING users u
                    WHERE a.gpu_device_id = ANY(%(g)s::uuid[]) AND u.user_id = a.user_id
                RETURNING a.gpu_device_id::text AS gpu, u.email, u.name,
                          u.notifications_enabled, u.preferences""",
                {"g": free},
            )
            handle = str(owner["username"])
            for r in cur.fetchall():
                model = pod["gpus"][str(r["gpu"])]["model"]
                if gpu_free_emails.wanted(dict(r)):
                    emails.append(
                        (
                            str(r["email"]),
                            gpu_free_emails.locale_of(dict(r)),
                            handle,
                            str(model),
                            str(r.get("name") or ""),
                        )
                    )
                nid = NotificationStore.create(
                    str(r["email"]),
                    "gpu_free",
                    "A GPU you watched is free",
                    f"@{handle}'s {model} is free to launch.",
                    {"handle": handle, "gpu_device_id": str(r["gpu"])},
                    action_url=f"/@{handle}",
                    entity_type="gpu",
                    entity_id=str(r["gpu"]),
                    conn=cur.connection,
                )
                if nid:
                    sent.append(nid)
    for nid in sent:
        NotificationStore.deliver(nid)
    _email_free_gpus(emails, send=send, base_url=base_url)
    return len(sent)


def _email_free_gpus(
    emails: list[tuple[str, str, str, str, str]],
    *,
    send: Callable[[str, str, str, str], bool] | None,
    base_url: str | None,
) -> None:
    """Email each free-GPU notice already committed in the app (see ``send_free_gpu_alerts``)."""
    import gpu_free_emails

    if not emails:
        return
    deliver = send
    if deliver is None:
        from scheduler import ALERT_CONFIG, send_email

        if not ALERT_CONFIG.get("email_enabled"):
            return

        def smtp(subject: str, text: str, html: str, to: str) -> bool:
            return bool(send_email(subject, text, to_email=to, html_body=html))

        deliver = smtp

    if base_url is None:
        from ai_assistant_config import BASE_URL

        base_url = BASE_URL
    root = base_url.rstrip("/")
    for to, locale, handle, model, name in emails:
        message = gpu_free_emails.render(locale, handle=handle, model=model, root=root, name=name)
        try:
            if not deliver(message.subject, message.text, message.html, to):
                log.warning("free-GPU email to an account was not sent")
        except Exception as exc:
            log.warning("free-GPU email failed: %s", type(exc).__name__)


# ── Launching one exact GPU ───────────────────────────────────────────


def pinned_device_problem(gpu_device_id: str, host_id: str) -> tuple[str | None, str]:
    """Why one GPU cannot be launched on its own, and the model its worker reported.

    Returns ``(None, model)`` for a schedulable physical card on ``host_id``,
    ``("not_found", "")`` for an id that is not one (another host's card, a
    retired card, a MIG slice, an unknown id), and ``("paused", model)`` when
    its owner stopped offering it. The scheduler checks the same facts again
    under its locks; this is the early, plain answer for the launch form.
    """
    from control_plane.scheduler.filters import PHYSICAL_GPU_UUID_PATTERN

    with _connection() as conn:
        row = conn.execute(
            """SELECT d.model,
                      EXISTS (SELECT 1 FROM gpu_rent_pauses p
                               WHERE p.gpu_device_id = d.gpu_device_id) AS paused
                 FROM host_gpu_devices d
                WHERE d.gpu_device_id = %s::uuid
                  AND d.host_id = %s
                  AND d.retired_at IS NULL
                  AND d.parent_gpu_device_id IS NULL
                  AND d.gpu_uuid ~ %s""",
            (gpu_device_id, host_id, PHYSICAL_GPU_UUID_PATTERN),
        ).fetchone()
    if row is None:
        return "not_found", ""
    model = str((row["model"] if isinstance(row, dict) else row[0]) or "")
    paused = bool(row["paused"] if isinstance(row, dict) else row[1])
    return ("paused" if paused else None), model
