"""Consistent native queue and fleet snapshot for scheduling diagnostics.

Immutable admission specs supply workload constraints. Native phase, desired
state and persisted queue keys supply eligibility/order; only unreleased GPU
allocations consume capacity. Host telemetry is observation data, while the
normalized administrative state supplies admission authority.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from psycopg import Connection


def _decode(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        return dict(payload)
    if isinstance(payload, (str, bytes)):
        try:
            decoded = json.loads(payload)
        except (ValueError, TypeError):
            return {}
        return decoded if isinstance(decoded, dict) else {}
    return {}


def _get(row: Any, key: str, index: int) -> Any:
    if isinstance(row, dict):
        return row[key]
    return row[index]


@dataclass(frozen=True)
class SchedulerSnapshot:
    """Immutable read of the world at one DB instant."""

    taken_at: Any  # timestamptz from the snapshot transaction's clock
    jobs: list[dict[str, Any]] = field(default_factory=list)  # claim order
    hosts: list[dict[str, Any]] = field(default_factory=list)
    stale_host_ids: frozenset[str] = frozenset()


def take_snapshot(
    conn: Connection,
    *,
    host_freshness_timeout_sec: int = 300,
) -> SchedulerSnapshot:
    """Read jobs + hosts as one consistent picture on the caller's txn.

    Must be the first work done in the transaction: REPEATABLE READ can
    only be set before the transaction's first query.
    """
    conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
    now_row = conn.execute("SELECT clock_timestamp() AS now_ts").fetchone()
    if now_row is None:  # pragma: no cover - SELECT always returns a row
        raise RuntimeError("clock_timestamp returned no row")
    taken_at = _get(now_row, "now_ts", 0)

    # ── Admitted jobs, in the same persisted order as the claimer ─────
    job_rows = conn.execute("""
        SELECT job_id, status, host_id, priority, submitted_at, spec AS payload
          FROM jobs
         WHERE phase='pending' AND desired_state='running'
           AND spec->>'execution_spec_version'='v1'
         ORDER BY effective_priority DESC, fair_share_finish ASC,
                  queued_at ASC NULLS LAST, job_id ASC
        """).fetchall()
    jobs: list[dict[str, Any]] = []
    for row in job_rows:
        job = _decode(_get(row, "payload", 5))
        job["job_id"] = str(_get(row, "job_id", 0))
        job["status"] = _get(row, "status", 1) or job.get("status")
        job["host_id"] = _get(row, "host_id", 2)
        job.setdefault("priority", _get(row, "priority", 3))
        jobs.append(job)

    fleet = read_fleet(conn, host_freshness_timeout_sec=host_freshness_timeout_sec)
    return SchedulerSnapshot(
        taken_at=taken_at, jobs=jobs, hosts=fleet.hosts, stale_host_ids=fleet.stale_host_ids
    )


# A host whose offered leases keep timing out unclaimed cannot start work
# (wrong agent build, broken claim path, a GPU it cannot bind). After this many
# consecutive claim timeouts within the window it receives no new offers until
# the oldest timeout ages out, which then admits one probe placement.
LEASE_CLAIM_BACKOFF_THRESHOLD = 3
LEASE_CLAIM_BACKOFF_WINDOW_SEC = 900


def summarize_devices(host: dict[str, Any], devices: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive the scheduling capacity view of a host from its device rows.

    ``devices`` are the host's schedulable physical GPUs, each with a ``free``
    flag (no active allocation and no use by the host). Count, model and VRAM come
    from these rows, never from the heartbeat payload, which describes GPU0
    and a ``gpu_count`` nothing in production writes.
    """
    free = [d for d in devices if d.get("free")]
    models = sorted({str(d.get("model") or "") for d in devices})
    host["gpu_devices"] = devices
    host["gpu_count"] = len(devices)
    host["free_gpu_count"] = len(free)
    if models:
        host["gpu_model"] = models[0] if len(models) == 1 else ", ".join(models)
    host["free_vram_gb"] = max(
        (int(d.get("allocatable_vram_mb") or 0) / 1024 for d in free), default=0.0
    )
    return host


def read_fleet(
    conn: Connection,
    *,
    host_freshness_timeout_sec: int = 300,
    claim_backoff_threshold: int = LEASE_CLAIM_BACKOFF_THRESHOLD,
    claim_backoff_window_sec: int = LEASE_CLAIM_BACKOFF_WINDOW_SEC,
) -> SchedulerSnapshot:
    """Read current native capacity within an existing transaction snapshot."""
    from control_plane.scheduler.filters import (
        PHYSICAL_GPU_UUID_PATTERN,
        SCHEDULABLE_DEVICE_HEALTH,
        device_host_busy,
        device_outside_use,
        device_rent_paused,
    )

    now = conn.execute("SELECT statement_timestamp() AS now_ts").fetchone()
    if now is None:
        raise RuntimeError("database time unavailable")
    taken_at = _get(now, "now_ts", 0)
    # ── Physical devices: the only capacity a reservation can bind ──
    device_rows = conn.execute(
        """SELECT d.host_id, d.gpu_device_id, d.model, d.allocatable_vram_mb,
                  EXISTS (SELECT 1 FROM gpu_device_allocations a
                           WHERE a.gpu_device_id=d.gpu_device_id
                             AND a.released_at IS NULL) AS allocated, d.total_vram_mb,
                  d.outside_processes, d.outside_vram_mb, d.owner_busy, d.gpu_draining,
                  EXISTS (SELECT 1 FROM gpu_rent_pauses p
                           WHERE p.gpu_device_id=d.gpu_device_id) AS rent_paused
             FROM host_gpu_devices d
            WHERE d.retired_at IS NULL
              AND d.health = ANY(%s)
              AND d.gpu_uuid ~ %s
            ORDER BY d.host_id, d.gpu_uuid""",
        (list(SCHEDULABLE_DEVICE_HEALTH), PHYSICAL_GPU_UUID_PATTERN),
    ).fetchall()
    devices_by_host: dict[str, list[dict[str, Any]]] = {}
    for row in device_rows:
        allocated = bool(_get(row, "allocated", 4))
        # A GPU the host is using for its own work is counted, never free.
        outside_use = device_outside_use(
            _get(row, "outside_processes", 6), _get(row, "outside_vram_mb", 7)
        )
        # A GPU shared with the host's work is free unless that work holds it back.
        host_busy = device_host_busy(_get(row, "owner_busy", 8), _get(row, "gpu_draining", 9))
        # A GPU its owner stopped renting finishes its work and takes no more.
        rent_paused = device_rent_paused(_get(row, "rent_paused", 10))
        devices_by_host.setdefault(str(_get(row, "host_id", 0)), []).append(
            {
                "gpu_device_id": str(_get(row, "gpu_device_id", 1)),
                "model": str(_get(row, "model", 2) or ""),
                "allocatable_vram_mb": int(_get(row, "allocatable_vram_mb", 3) or 0),
                "total_vram_mb": int(_get(row, "total_vram_mb", 5) or 0),
                "allocated": allocated,
                "outside_use": outside_use,
                "host_busy": host_busy,
                "rent_paused": rent_paused,
                "free": not allocated
                and outside_use is None
                and host_busy is None
                and rent_paused is None,
            }
        )

    # ── Hosts whose offered leases keep expiring unclaimed ──
    backoff_rows = conn.execute(
        """SELECT a.host_id, count(*) AS timeouts, max(a.ended_at) AS last_timeout_at
             FROM job_attempts a
            WHERE a.failure_code='lease_claim_timeout' AND a.host_id IS NOT NULL
              AND a.ended_at > statement_timestamp() - make_interval(secs => %s)
              AND NOT EXISTS (SELECT 1 FROM job_attempts b
                               WHERE b.host_id=a.host_id AND b.lease_claimed_at > a.ended_at)
            GROUP BY a.host_id HAVING count(*) >= %s""",
        (claim_backoff_window_sec, claim_backoff_threshold),
    ).fetchall()
    backoff = {
        str(_get(row, "host_id", 0)): {
            "consecutive_claim_timeouts": int(_get(row, "timeouts", 1)),
            "last_timeout_at": str(_get(row, "last_timeout_at", 2)),
        }
        for row in backoff_rows
    }

    # ── Verification, read with the fleet so the gate sees the same instant ──
    from verification import verification_freshness

    now_epoch = taken_at.timestamp() if hasattr(taken_at, "timestamp") else None
    verification: dict[str, str] = {}
    for row in conn.execute(
        "SELECT host_id, state, last_check_at, next_check_at FROM host_verifications"
    ).fetchall():
        verification[str(_get(row, "host_id", 0))] = verification_freshness(
            _get(row, "state", 1),
            _get(row, "last_check_at", 2),
            _get(row, "next_check_at", 3),
            now=now_epoch,
        )

    # ── Host fleet: payload merged with control-plane columns ─────────
    # Freshness is the DB-clock receipt time of the host's last accepted
    # observation, never the payload's last_seen (an ICMP ping refreshes that).
    host_rows = conn.execute(
        """
        SELECT host_id, status, payload,
               administrative_state, availability_state, inventory_generation,
               region, country, province, capabilities,
               (last_observed_at IS NULL
                OR last_observed_at < statement_timestamp()
                                      - make_interval(secs => %s)) AS observation_stale,
               payout_floor_micros, owner_user_id
          FROM hosts
        """,
        (host_freshness_timeout_sec,),
    ).fetchall()
    hosts: list[dict[str, Any]] = []
    stale: set[str] = set()
    floors: dict[str, int] = {}
    owners: dict[str, str | None] = {}
    for row in host_rows:
        host = _decode(_get(row, "payload", 2))
        host_id = str(_get(row, "host_id", 0))
        host["host_id"] = host_id
        host["status"] = _get(row, "status", 1) or host.get("status")

        admin_state = _get(row, "administrative_state", 3)
        if not admin_state:
            admin_state = "pending"
        host["administrative_state"] = admin_state
        host["availability_state"] = _get(row, "availability_state", 4) or "unknown"
        host["inventory_generation"] = int(_get(row, "inventory_generation", 5) or 0)
        # Placement must see the same normalized facts as admission and API
        # reads. A mutable payload alias cannot move the host or grant egress.
        for field_name, index in (("region", 6), ("country", 7), ("province", 8)):
            host[field_name] = _get(row, field_name, index)
        host["capabilities"] = _decode(_get(row, "capabilities", 9))
        host.pop("lease_claim_backoff", None)
        if host_id in backoff:
            host["lease_claim_backoff"] = backoff[host_id]
        host["verification_freshness"] = verification.get(host_id, "unverified")

        summarize_devices(host, devices_by_host.get(host_id, []))

        if bool(_get(row, "observation_stale", 10)):
            stale.add(host_id)
        floor = _get(row, "payout_floor_micros", 11)
        if floor is not None:
            floors[host_id] = int(floor)
            owners[host_id] = _get(row, "owner_user_id", 12)
        hosts.append(host)

    # Rank and cap on what a renter is billed on each host, not its asking price.
    from rate_quote import (
        owners_payout,
        payout_floor_met,
        payout_lookup,
        price_hosts_at_listed_rate,
    )
    from take_rate import take_lookup

    hosts = price_hosts_at_listed_rate(hosts)
    # A host is offered only while today's payout meets its private floor. The
    # snapshot carries the answer, never the floor itself. The floor is
    # evaluated per physical GPU type: a mixed host's aggregate model label
    # ("RTX 3060, RTX 4090") names no book row, so pricing the label would
    # hide the whole host. The per-type answers ride along so device-level
    # filtering can leave out just the types under the floor. Today's payout
    # is at the host's own take (its owner's ladder level when the ladder is
    # on), the take a run placed on it now is written with.
    payout_at = payout_lookup(conn)
    takes = take_lookup(conn, owners=owners.values()) if floors else None
    for host in hosts:
        floor = floors.get(host["host_id"])
        if floor is None or takes is None:
            host["payout_floor_met"] = True
            continue
        payout = owners_payout(payout_at, takes(owners.get(host["host_id"])).take_rate_bp)
        types = {
            (
                str(d.get("model") or ""),
                round(int(d.get("total_vram_mb") or d.get("allocatable_vram_mb") or 0) / 1024)
                or None,
            )
            for d in host.get("gpu_devices") or []
        }
        if not types:
            host["payout_floor_met"] = payout_floor_met(host, floor, payout)
            continue
        met_by_type = {
            model: payout_floor_met({"gpu_model": model, "total_vram_gb": vram}, floor, payout)
            for model, vram in sorted(types)
        }
        host["payout_floor_met_by_type"] = met_by_type
        host["payout_floor_met"] = any(met_by_type.values())
    return SchedulerSnapshot(
        taken_at=taken_at,
        jobs=[],
        hosts=hosts,
        stale_host_ids=frozenset(stale),
    )
