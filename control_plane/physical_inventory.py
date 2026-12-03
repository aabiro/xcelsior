"""Promote complete authenticated physical inventories without losing allocations.

A complete report changes device membership on a busy host too: only devices
that hold an allocation are deferred (marked unhealthy when missing). Old
synthetic rows remain as retired historical identities, while fresh
observations supply real GPU UUIDs. An unavailable probe is distinct from an
explicit complete empty inventory.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any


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
    return changed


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
