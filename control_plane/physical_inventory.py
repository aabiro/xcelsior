"""Promote complete authenticated physical inventories without losing allocations.

A complete report changes device membership on a busy host too: only devices
that hold an allocation are deferred (marked unhealthy when missing). Old
synthetic rows remain as retired historical identities, while fresh
observations supply real GPU UUIDs. An unavailable probe is distinct from an
explicit complete empty inventory.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from typing import Any

log = logging.getLogger(__name__)


def validate_inventory(inventory: list[dict[str, Any]]) -> None:
    uuids, indices = set(), set()
    for item in inventory:
        uuid = item.get("gpu_uuid")
        index, memory = item.get("device_index"), item.get("total_vram_mb")
        if (
            not isinstance(uuid, str)
            or not re.fullmatch(r"GPU-[A-Za-z0-9-]{1,100}", uuid)
            or type(index) is not int
            or not 0 <= index < 64
            or type(memory) is not int
            or not 0 < memory < 2**31
            or not isinstance(item.get("model"), str)
            or not str(item["model"]).strip()
            or len(item["model"]) > 256
            or (item.get("pci_bus_id") is not None and not isinstance(item["pci_bus_id"], str))
            or uuid in uuids
            or index in indices
            or not _valid_outside_use(item.get("outside_use"))
            or not _valid_host_workloads(item.get("host_workloads"), memory)
        ):
            raise ValueError("physical GPU inventory is incomplete or ambiguous")
        uuids.add(uuid)
        indices.add(index)


def _valid_outside_use(value: Any) -> bool:
    """Absent (an agent before 2.4.0, or one that could not list processes) or two counts."""
    if value is None:
        return True
    return (
        isinstance(value, dict)
        and set(value) == {"processes", "vram_mb"}
        and all(type(value[key]) is int and 0 <= value[key] < 2**31 for key in value)
    )


_HOST_WORKLOAD_KEYS = {
    "leases",
    "vram_mb",
    "reserved_mb",
    "unyielding_mb",
    "owner_busy",
    "draining",
}


def _valid_host_workloads(value: Any, total_vram_mb: Any) -> bool:
    """Absent (a GPU its host does not share, or an agent before 2.4.7) or the broker's summary.

    A host cannot reserve the whole card: what is left is what it sells.
    """
    if value is None:
        return True
    return (
        isinstance(value, dict)
        and set(value) == _HOST_WORKLOAD_KEYS
        and all(
            type(value[key]) is int and 0 <= value[key] < 2**31
            for key in ("leases", "vram_mb", "reserved_mb", "unyielding_mb")
        )
        and type(value["owner_busy"]) is bool
        and type(value["draining"]) is bool
        and type(total_vram_mb) is int
        and value["reserved_mb"] < total_vram_mb
    )


def host_workload_values(item: dict[str, Any]) -> tuple[int, int, int, int, bool, bool]:
    """(reserved_mb, leases, vram_mb, unyielding_mb, owner_busy, draining) of a shared GPU;
    zeros when unshared.

    The host's own leased and declared work on the device (agent 2.4.7,
    api/docs/shared-gpu-scheduler.md). It is not outside use: the device stays
    placeable, with ``allocatable_vram_mb`` the card less its reservations.
    """
    use = item.get("host_workloads")
    if not isinstance(use, dict):
        return 0, 0, 0, 0, False, False
    return (
        int(use["reserved_mb"]),
        int(use["leases"]),
        int(use["vram_mb"]),
        int(use["unyielding_mb"]),
        bool(use["owner_busy"]),
        bool(use["draining"]),
    )


def placeable_vram_gb(allocatable_vram_mb: Any) -> float:
    """The most VRAM one job can be granted on a device, in GB rounded down to 0.1.

    ``allocatable_vram_mb`` is the card less what its host reserves for its own
    work (a shared GPU, api/docs/shared-gpu-scheduler.md). Placement refuses a
    job that asks for more, so a listing carries this beside the card's size.
    Rounded down so a renter who asks for the number shown is never refused.
    """
    return math.floor(max(int(allocatable_vram_mb or 0), 0) * 10 / 1024) / 10


def attach_placeable_vram(rows: list[dict]) -> list[dict]:
    """Give each listing row ``placeable_vram_gb`` from its host's live GPUs.

    The largest that any one of the host's GPUs of the row's model can grant. A
    row whose host reports no such device, or a read that fails, keeps the
    card's size (``vram_gb``), which is what every listing showed before.
    """
    from control_plane.scheduler.filters import (
        PHYSICAL_GPU_UUID_PATTERN,
        SCHEDULABLE_DEVICE_HEALTH,
    )
    from host_metadata import normalize_gpu_model

    host_ids = sorted({str(r.get("host_id") or "") for r in rows} - {""})
    best: dict[tuple[str, str], int] = {}
    if host_ids:
        try:
            from db import _get_pg_pool
            from psycopg.rows import dict_row

            with _get_pg_pool().connection() as conn, conn.cursor(row_factory=dict_row) as cur:
                for row in cur.execute(
                    """SELECT host_id, model, MAX(allocatable_vram_mb) AS mb
                         FROM host_gpu_devices
                        WHERE retired_at IS NULL AND host_id = ANY(%s)
                          AND health = ANY(%s) AND gpu_uuid ~ %s
                        GROUP BY host_id, model""",
                    (host_ids, list(SCHEDULABLE_DEVICE_HEALTH), PHYSICAL_GPU_UUID_PATTERN),
                ).fetchall():
                    key = (str(row["host_id"]), normalize_gpu_model(str(row["model"] or "")))
                    best[key] = max(best.get(key, 0), int(row["mb"] or 0))
        except Exception as e:
            log.warning("placeable VRAM read failed; listings show the card size: %s", e)
    for row in rows:
        mb = best.get(
            (str(row.get("host_id") or ""), normalize_gpu_model(str(row.get("gpu_model") or "")))
        )
        row["placeable_vram_gb"] = placeable_vram_gb(mb) if mb is not None else row.get("vram_gb")
    return rows


def reports_outside_use(item: dict[str, Any]) -> bool:
    """Whether the agent could list the device's processes for this report."""
    return isinstance(item.get("outside_use"), dict)


def outside_use_counts(item: dict[str, Any]) -> tuple[int, int]:
    """(processes, vram_mb) the agent saw on the device outside Xcelsior.

    Absent from the report (an agent before 2.4.0, or one that could not list
    processes) reads as none here. When the report's conditions say the listing
    failed, the sync keeps the device's stored counts instead of writing these
    zeros: one failed listing must neither offer a GPU the host was last seen
    using nor make the next report look like a new intrusion. An agent before
    2.4.0 never reports them, so its stale counts are cleared.
    """
    use = item.get("outside_use")
    if not isinstance(use, dict):
        return 0, 0
    return int(use["processes"]), int(use["vram_mb"])


def sync_physical_inventory(
    conn, *, host_id: str, inventory: list[dict], outside_use_unavailable: bool = False
) -> bool:
    """Caller holds the host row; use the reservation's host/device lock order.

    A complete inventory is authoritative for every device it can safely
    change. Devices that still hold an active allocation keep their row (the
    attempt's authority points at it) but a device missing from the report is
    marked ``unhealthy`` so it is never offered again; it is retired by the
    first complete report after its allocation is released. Every other
    device missing from the report is retired immediately, and new devices
    are added, whether or not some other GPU on the host is busy.

    ``outside_use_unavailable`` is the report's ``gpu_outside_use`` condition
    being ``"unavailable"``: the agent can list processes but this time could
    not, so devices keep their stored outside-use counts.
    """
    validate_inventory(inventory)
    from psycopg.rows import dict_row

    with conn.cursor(row_factory=dict_row) as cursor:
        rows = cursor.execute(
            "SELECT gpu_device_id,gpu_uuid,device_index,pci_bus_id,model,total_vram_mb,retired_at,"
            "health,outside_processes FROM host_gpu_devices WHERE host_id=%s "
            "ORDER BY gpu_uuid FOR UPDATE",
            (host_id,),
        ).fetchall()
        busy = {
            str(row["gpu_device_id"])
            for row in cursor.execute(
                "SELECT DISTINCT gpu_device_id FROM gpu_device_allocations "
                "WHERE host_id=%s AND released_at IS NULL",
                (host_id,),
            ).fetchall()
        }
    by_uuid = {row["gpu_uuid"]: row for row in rows}
    wanted = {item["gpu_uuid"] for item in inventory}
    missing = [row for row in rows if row["retired_at"] is None and row["gpu_uuid"] not in wanted]
    retire = [row["gpu_device_id"] for row in missing if str(row["gpu_device_id"]) not in busy]
    # A busy device that vanished is deferred, never yanked from its attempt.
    quarantine = [
        row["gpu_device_id"]
        for row in missing
        if str(row["gpu_device_id"]) in busy and row["health"] != "unhealthy"
    ]
    changed = bool(retire or quarantine)
    for item in inventory:
        old = by_uuid.get(item["gpu_uuid"])
        if (
            old is None
            or old["retired_at"] is not None
            or old["health"] == "unhealthy"
            or any(
                old[key] != item.get(key)
                for key in ("device_index", "pci_bus_id", "model", "total_vram_mb")
            )
        ):
            changed = True
    if changed:
        conn.execute(
            "UPDATE hosts SET inventory_generation=inventory_generation+1 WHERE host_id=%s",
            (host_id,),
        )
    if retire:
        conn.execute(
            "UPDATE host_gpu_devices SET retired_at=clock_timestamp() "
            "WHERE gpu_device_id=ANY(%s) AND retired_at IS NULL",
            (retire,),
        )
    if quarantine:
        conn.execute(
            "UPDATE host_gpu_devices SET health='unhealthy' WHERE gpu_device_id=ANY(%s)",
            (quarantine,),
        )
    for item in sorted(inventory, key=lambda record: record["gpu_uuid"]):
        # Reappearing in a complete report clears the missing-device mark;
        # nothing else writes device health. Outside use is replaced on every
        # report that could list processes and kept on one that could not; it
        # is not an inventory change, so it bumps no generation (the
        # reservation re-reads it under the device lock).
        keep_counts = outside_use_unavailable and not reports_outside_use(item)
        reserved, leases, workload_mb, unyielding_mb, owner_busy, draining = host_workload_values(
            item
        )
        conn.execute(
            """INSERT INTO host_gpu_devices
                (host_id,gpu_uuid,device_index,pci_bus_id,model,total_vram_mb,allocatable_vram_mb,
                 health,outside_processes,outside_vram_mb,host_reserved_mb,host_workload_leases,
                 host_workload_mb,host_unyielding_mb,owner_busy,gpu_draining,last_observed_at,
                 inventory_generation)
            SELECT %s,%s,%s,%s,%s,%s,%s,'unknown',%s,%s,%s,%s,%s,%s,%s,%s,clock_timestamp(),
                   inventory_generation
            FROM hosts WHERE host_id=%s
            ON CONFLICT(host_id,gpu_uuid) DO UPDATE SET
                device_index=EXCLUDED.device_index,pci_bus_id=EXCLUDED.pci_bus_id,
                model=EXCLUDED.model,total_vram_mb=EXCLUDED.total_vram_mb,
                allocatable_vram_mb=EXCLUDED.allocatable_vram_mb,
                last_observed_at=EXCLUDED.last_observed_at,retired_at=NULL,
                health=CASE WHEN host_gpu_devices.health='unhealthy' THEN 'unknown'
                            ELSE host_gpu_devices.health END,
                outside_processes=CASE WHEN %s THEN host_gpu_devices.outside_processes
                                       ELSE EXCLUDED.outside_processes END,
                outside_vram_mb=CASE WHEN %s THEN host_gpu_devices.outside_vram_mb
                                     ELSE EXCLUDED.outside_vram_mb END,
                host_reserved_mb=EXCLUDED.host_reserved_mb,
                host_workload_leases=EXCLUDED.host_workload_leases,
                host_workload_mb=EXCLUDED.host_workload_mb,
                host_unyielding_mb=EXCLUDED.host_unyielding_mb,
                owner_busy=EXCLUDED.owner_busy,
                gpu_draining=EXCLUDED.gpu_draining,
                inventory_generation=EXCLUDED.inventory_generation""",
            (
                host_id,
                item["gpu_uuid"],
                item["device_index"],
                item.get("pci_bus_id"),
                item["model"],
                item["total_vram_mb"],
                # What work may be given on a shared GPU: the card less its reservations.
                item["total_vram_mb"] - reserved,
                *outside_use_counts(item),
                reserved,
                leases,
                workload_mb,
                unyielding_mb,
                owner_busy,
                draining,
                host_id,
                keep_counts,
                keep_counts,
            ),
        )
    _record_rental_intrusions(conn, host_id=host_id, rows=rows, busy=busy, inventory=inventory)
    _record_outside_use_changes(
        conn,
        host_id=host_id,
        rows=rows,
        inventory=inventory,
        outside_use_unavailable=outside_use_unavailable,
    )
    return changed


def _record_outside_use_changes(
    conn, *, host_id: str, rows, inventory: list[dict], outside_use_unavailable: bool
) -> None:
    """One event when a GPU's outside use starts and one when it ends.

    The device row keeps only the latest counts, so these events are the
    history: ``gpu.outside_use.started`` when a report first shows host
    processes on a GPU that had none, ``gpu.outside_use.ended`` when a report
    first shows none on a GPU that had some. Both carry the report's time, the
    first moment Xcelsior saw the change. They follow the stored counts
    exactly: a report that could not list processes keeps the counts and
    changes nothing; repeating a report writes nothing. They commit with the
    sync, in the caller's transaction. The public profile's activity feed
    reads them (``pod.activity``).
    """
    from psycopg.rows import dict_row

    from events import Event, EventType, append_in

    by_uuid = {row["gpu_uuid"]: row for row in rows}
    changes: dict[str, tuple[int, int]] = {}
    for item in inventory:
        if outside_use_unavailable and not reports_outside_use(item):
            continue
        processes, vram_mb = outside_use_counts(item)
        old = by_uuid.get(item["gpu_uuid"])
        was_in_use = old is not None and int(old.get("outside_processes") or 0) > 0
        if (processes > 0) != was_in_use:
            changes[item["gpu_uuid"]] = (processes, vram_mb)
    if not changes:
        return
    with conn.cursor(row_factory=dict_row) as cursor:
        device_ids = {
            row["gpu_uuid"]: str(row["gpu_device_id"])
            for row in cursor.execute(
                "SELECT gpu_uuid, gpu_device_id FROM host_gpu_devices "
                "WHERE host_id=%s AND gpu_uuid=ANY(%s)",
                (host_id, sorted(changes)),
            ).fetchall()
        }
    for gpu_uuid in sorted(changes):
        processes, vram_mb = changes[gpu_uuid]
        gpu_device_id = device_ids.get(gpu_uuid)
        if gpu_device_id is None:
            continue
        started = processes > 0
        append_in(
            conn,
            Event(
                event_type=(
                    EventType.GPU_OUTSIDE_USE_STARTED
                    if started
                    else EventType.GPU_OUTSIDE_USE_ENDED
                ).value,
                entity_type="gpu",
                entity_id=gpu_device_id,
                actor=f"agent:{host_id}",
                data=(
                    {"host_id": host_id, "processes": processes, "vram_mb": vram_mb}
                    if started
                    else {"host_id": host_id}
                ),
            ),
        )


def _record_rental_intrusions(
    conn, *, host_id: str, rows, busy: set[str], inventory: list[dict]
) -> None:
    """One SLA event when a host process appears on a GPU a renter already holds.

    A GPU that was clean at the previous report and is now in outside use while
    its allocation is still open is the host taking the card back mid-job.
    Repeating the same report does not open another event, and neither does a
    report after one that could not list processes (the sync kept the counts).
    Placement already refuses a GPU whose last report showed outside use, so
    this is only the case that starts after the rental did.
    """
    from reputation import PENALTY_POINTS, PenaltyType

    by_uuid = {row["gpu_uuid"]: row for row in rows}
    now = time.time()
    for item in inventory:
        old = by_uuid.get(item["gpu_uuid"])
        if old is None or str(old["gpu_device_id"]) not in busy:
            continue
        if not reports_outside_use(item):
            continue
        processes, vram_mb = outside_use_counts(item)
        if int(old.get("outside_processes") or 0) > 0 or processes <= 0:
            continue
        details = json.dumps(
            {"gpu_uuid": item["gpu_uuid"], "processes": processes, "vram_mb": vram_mb}
        )
        conn.execute(
            """INSERT INTO sla_violations
                (host_id, violation_type, severity, metric_value, threshold, timestamp, details, created_at)
               VALUES (%s, 'gpu_outside_use', 'breach', %s, 0, %s, %s, %s)""",
            (host_id, float(processes), now, details, now),
        )
        conn.execute(
            """INSERT INTO reputation_events
                (entity_id, event_type, points_delta, reason, metadata, created_at)
               VALUES (%s, %s, %s, %s, %s::jsonb, %s)""",
            (
                host_id,
                PenaltyType.SLA_BREACH.value,
                PENALTY_POINTS[PenaltyType.SLA_BREACH],
                "host process used a GPU during a rental",
                details,
                now,
            ),
        )
