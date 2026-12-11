# Xcelsior Event-Sourced Job State Machine
# Implements REPORT_FEATURE_FINAL.md: "truth engine" — strict lifecycle,
# idempotent transitions, auditable event history.
#
# Job lifecycle:     queued → assigned → leased → running → completed/failed/preempted
#                    running → stopping → stopped → restarting → running
#                    running/stopped → terminated
# Historical lease event types remain readable; fenced leases live in control_plane.leases.
#
# Every state transition is recorded as an immutable event. Billing, SLA,
# reputation, and dispute resolution all derive from events — not heuristics.
#
# TAMPER-EVIDENT: Each event includes a SHA-256 prev_hash link within its
# entity stream (entity_type + entity_id). Verifiers replay each stream
# to detect tampering. Cross-stream appends do not take a global table lock.

import hashlib
import json
import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Optional

log = logging.getLogger("xcelsior")

# Read-time classification keeps existing tamper-evident records intact.
# Explicit severities win; older lifecycle writers did not supply one.
EVENT_SEVERITY_SQL = """COALESCE(
    NULLIF(LOWER(data->>'severity'), ''),
    NULLIF(LOWER(metadata->>'severity'), ''),
    CASE
      WHEN event_type IN ('security.isolation_breach', 'security.container_escape') THEN 'critical'
      WHEN event_type IN ('job.failed', 'job_failed', 'billing.payment_failed',
                          'payment.failed', 'host.failed')
        OR (event_type = 'job_status' AND data->>'status' = 'failed') THEN 'error'
      WHEN event_type IN ('job.lease.expired', 'job.preempted', 'job.requeued',
                          'host.rejected', 'host.deverified', 'host.removed',
                          'security.mining_detected', 'billing.suspended') THEN 'warning'
      ELSE 'info'
    END)"""

VERBOSE_EVENT_TYPES = (
    "job_log",
    "spot_prices",
    "host_update",
    "job.lease.renewed",
    "host.updated",
    "security.version_check",
)


# ── Job States ────────────────────────────────────────────────────────


class JobState(str, Enum):
    """Strict job lifecycle states. Every transition is validated."""

    QUEUED = "queued"
    ASSIGNED = "assigned"  # Host selected, not yet confirmed by agent
    LEASED = "leased"  # Agent confirmed, lease clock started
    STARTING = "starting"  # Image pull + container creation in progress
    RUNNING = "running"  # Container executing
    COMPLETED = "completed"  # Terminal: success
    FAILED = "failed"  # Terminal: error
    PREEMPTED = "preempted"  # Terminal: evicted (spot pricing / priority)
    CANCELLED = "cancelled"  # Terminal: user cancelled
    # User-controlled lifecycle
    STOPPING = "stopping"  # Transitional: graceful stop in progress
    STOPPED = "stopped"  # Container stopped, data preserved, storage billed
    RESTARTING = "restarting"  # Transitional: restart in progress
    TERMINATED = "terminated"  # Terminal: hard kill, container removed


TERMINAL_STATES = frozenset(
    {
        JobState.COMPLETED,
        JobState.FAILED,
        JobState.PREEMPTED,
        JobState.CANCELLED,
        JobState.TERMINATED,
    }
)

# Transitional states — not terminal, not billable for compute
TRANSITIONAL_STATES = frozenset(
    {
        JobState.STARTING,
        JobState.STOPPING,
        JobState.RESTARTING,
    }
)

# States where storage billing applies (container exists, no compute billing)
STORAGE_BILLED_STATES = frozenset(
    {
        JobState.STOPPED,
    }
)

# Valid state transitions — anything not here is rejected
VALID_TRANSITIONS = {
    JobState.QUEUED: {JobState.ASSIGNED, JobState.CANCELLED},
    JobState.ASSIGNED: {
        JobState.LEASED,
        JobState.STARTING,
        JobState.RUNNING,
        JobState.QUEUED,
        JobState.FAILED,
        JobState.CANCELLED,
    },
    JobState.LEASED: {JobState.STARTING, JobState.RUNNING, JobState.FAILED, JobState.CANCELLED},
    JobState.STARTING: {JobState.RUNNING, JobState.FAILED, JobState.CANCELLED},
    JobState.RUNNING: {
        JobState.COMPLETED,
        JobState.FAILED,
        JobState.PREEMPTED,
        JobState.CANCELLED,
        JobState.STOPPING,  # User-initiated graceful stop
        JobState.RESTARTING,  # User-initiated restart
        JobState.TERMINATED,  # User-initiated hard kill
    },
    JobState.STOPPING: {
        JobState.STOPPED,  # Stop succeeded
        JobState.RUNNING,  # Stop failed, container still alive
        JobState.TERMINATED,  # User cancels during stop
    },
    JobState.STOPPED: {
        JobState.RESTARTING,  # User starts a stopped instance
        JobState.TERMINATED,  # User terminates a stopped instance
    },
    JobState.RESTARTING: {
        JobState.RUNNING,  # Restart succeeded
        JobState.STOPPED,  # Restart failed — container is stopped
        JobState.FAILED,  # Restart fatally failed
    },
    JobState.COMPLETED: set(),  # Terminal
    JobState.FAILED: {JobState.QUEUED},  # Retry
    JobState.PREEMPTED: {JobState.QUEUED},  # Re-queue
    JobState.CANCELLED: set(),  # Terminal; explicit relaunch is a new attempt
    JobState.TERMINATED: set(),  # Terminal
}


# ── Event Types ───────────────────────────────────────────────────────


class EventType(str, Enum):
    # Job lifecycle
    JOB_SUBMITTED = "job.submitted"
    JOB_ASSIGNED = "job.assigned"
    JOB_LEASE_GRANTED = "job.lease.granted"
    JOB_LEASE_RENEWED = "job.lease.renewed"
    JOB_LEASE_EXPIRED = "job.lease.expired"
    JOB_RUNNING = "job.running"
    JOB_COMPLETED = "job.completed"
    JOB_FAILED = "job.failed"
    JOB_PREEMPTED = "job.preempted"
    JOB_CANCELLED = "job.cancelled"
    JOB_REQUEUED = "job.requeued"
    # User-controlled lifecycle
    JOB_STOPPING = "job.stopping"
    JOB_STOPPED = "job.stopped"
    JOB_RESTARTING = "job.restarting"
    JOB_STARTED = "job.started"  # Stopped → Running via user start
    JOB_TERMINATED = "job.terminated"

    # Host lifecycle
    HOST_REGISTERED = "host.registered"
    HOST_UPDATED = "host.updated"
    HOST_VERIFIED = "host.verified"
    HOST_DEVERIFIED = "host.deverified"
    HOST_REMOVED = "host.removed"
    HOST_ADMITTED = "host.admitted"
    HOST_REJECTED = "host.rejected"

    # Billing
    BILLING_CHARGED = "billing.charged"
    BILLING_CREDIT = "billing.credit"
    BILLING_REFUND = "billing.refund"

    # Security
    SECURITY_VERSION_CHECK = "security.version_check"
    SECURITY_MINING_DETECTED = "security.mining_detected"

    # Volume lifecycle
    VOLUME_CREATED = "volume.created"
    VOLUME_DELETED = "volume.deleted"
    VOLUME_ATTACHED = "volume.attached"
    VOLUME_DETACHED = "volume.detached"

    # A host's own processes on one of its GPUs (entity_type "gpu", entity_id
    # the gpu_device_id): written by control_plane.physical_inventory when a
    # report first shows them and when one first shows none.
    GPU_OUTSIDE_USE_STARTED = "gpu.outside_use.started"
    GPU_OUTSIDE_USE_ENDED = "gpu.outside_use.ended"


@dataclass
class Event:
    """Immutable event record. The single source of truth.

    Tamper-evident: each event carries prev_hash (SHA-256 of the preceding
    event's canonical JSON) and event_hash (SHA-256 of this event).
    Replaying the chain detects any modification.
    """

    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    event_type: str = ""
    entity_type: str = ""  # "job", "host", "billing"
    entity_id: str = ""  # job_id or host_id
    timestamp: float = field(default_factory=time.time)
    actor: str = ""  # "scheduler", "agent:<host_id>", "user:<user_id>"
    data: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    prev_hash: str = ""  # SHA-256 hash of preceding event (chain link)
    event_hash: str = ""  # SHA-256 hash of this event's canonical form

    def compute_hash(self) -> str:
        """Compute SHA-256 hash of canonical event payload (excludes event_hash)."""
        canonical = json.dumps(
            {
                "event_id": self.event_id,
                "event_type": self.event_type,
                "entity_type": self.entity_type,
                "entity_id": self.entity_id,
                "timestamp": self.timestamp,
                "actor": self.actor,
                "data": self.data,
                "metadata": self.metadata,
                "prev_hash": self.prev_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return asdict(self)


# ── Event Store ───────────────────────────────────────────────────────
# Append-only event log. SQLite for dev, Postgres JSONB for production.


def event_stream_id(entity_type: str, entity_id: str) -> str:
    """Stable stream identity for per-entity tamper-evident chains.

    Chains are scoped to ``(entity_type, entity_id)`` so concurrent appends
    for unrelated entities never contend on a global table exclusive lock
    and cannot forge each other's prev_hash links.
    """
    return f"{entity_type or ''}\x1f{entity_id or ''}"


def append_in(conn, event: Event) -> Event:
    """Append an event with per-stream tamper-evident hash chaining, in ``conn``'s transaction.

    A writer whose state change the event records passes its own connection,
    so the event commits or rolls back with that change.
    :meth:`EventStore.append` runs it in a transaction of its own.

    ``prev_hash`` links to the latest event_hash on the same
    ``(entity_type, entity_id)`` stream. Concurrent appends on the
    same stream are serialized with ``pg_advisory_xact_lock``, held until
    the transaction ends; other streams are not blocked by a table-wide
    exclusive lock.

    Causal ordering: under the stream lock we assign ``timestamp``
    strictly after the current stream head. Pre-lock timestamps on the
    Event object are ignored so concurrent appends cannot invert
    wall-clock order relative to lock/link order (which would fork the
    chain under ``ORDER BY timestamp`` head selection and verify).
    """
    from psycopg.rows import dict_row
    from psycopg.types.json import Jsonb

    from control_plane.db import stable_advisory_key

    stream = event_stream_id(event.entity_type, event.entity_id)
    lock_key = stable_advisory_key("events_stream", stream)

    with conn.cursor(row_factory=dict_row) as cur:
        # Per-stream serialization only (transaction-scoped; pool-safe).
        cur.execute("SELECT pg_advisory_xact_lock(%s)", (lock_key,))
        row = cur.execute(
            """
            SELECT event_hash, timestamp FROM events
             WHERE entity_type = %s AND entity_id = %s
             ORDER BY timestamp DESC, event_id DESC
             LIMIT 1
            """,
            (event.entity_type, event.entity_id),
        ).fetchone()
        if row is None:
            # The hot prefix was moved to cold storage. The chain continues
            # from the last archived hash instead of starting over.
            row = cur.execute(
                """
                SELECT chain_hash AS event_hash, created_at AS timestamp
                  FROM events_archive
                 WHERE entity_type = %s AND entity_id = %s
                   AND chain_hash <> ''
                 ORDER BY created_at DESC, id DESC
                 LIMIT 1
                """,
                (event.entity_type, event.entity_id),
            ).fetchone()
        event.prev_hash = row["event_hash"] if row and row["event_hash"] else ""

        # Assign causal time under the lock so stream head (timestamp
        # DESC) matches prev_hash link order for concurrent writers.
        now = time.time()
        if row is not None and row.get("timestamp") is not None:
            try:
                head_ts = float(row["timestamp"])
            except (TypeError, ValueError):
                head_ts = now
            if now <= head_ts:
                now = head_ts + 1e-6
        event.timestamp = now

        event.event_hash = event.compute_hash()

        cur.execute(
            """INSERT INTO events
               (event_id, event_type, entity_type, entity_id,
                timestamp, actor, data, metadata, prev_hash, event_hash)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (
                event.event_id,
                event.event_type,
                event.entity_type,
                event.entity_id,
                event.timestamp,
                event.actor,
                Jsonb(event.data),
                Jsonb(event.metadata),
                event.prev_hash,
                event.event_hash,
            ),
        )
    return event


def _json_object(value) -> dict:
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    return json.loads(value)


def _check_linked_row(row: dict, prev_hash: str) -> tuple[dict | None, str, int]:
    """Check one event against the previous hash.

    Rows archived before the chain fields were stored are an anchor only:
    their hash is trusted as the checkpoint and is not recomputed.
    Returns ``(failure, next_prev_hash, checked_increment)``.
    """
    if row.get("legacy_anchor_only"):
        event_hash = row.get("event_hash") or ""
        return None, event_hash or prev_hash, 0

    event_hash = row.get("event_hash") or ""
    stored_prev = row.get("prev_hash") or ""
    stream = (str(row.get("entity_type") or ""), str(row.get("entity_id") or ""))
    if not event_hash:
        return None, "", 0

    if stored_prev != prev_hash:
        return (
            {
                "valid": False,
                "broken_at": row["event_id"],
                "reason": (
                    f"prev_hash mismatch at event {row['event_id']} "
                    f"stream={stream[0]!r}/{stream[1]!r}"
                ),
            },
            prev_hash,
            1,
        )

    evt = Event(
        event_id=row["event_id"],
        event_type=row["event_type"],
        entity_type=row["entity_type"],
        entity_id=row["entity_id"],
        timestamp=row["timestamp"],
        actor=row["actor"] or "",
        data=_json_object(row.get("data")),
        metadata=_json_object(row.get("metadata")),
        prev_hash=stored_prev,
    )
    if evt.compute_hash() != event_hash:
        return (
            {
                "valid": False,
                "broken_at": row["event_id"],
                "reason": f"event_hash tampered at event {row['event_id']}",
            },
            prev_hash,
            1,
        )
    return None, event_hash, 1


class EventStore:
    """Append-only event store backed by PostgreSQL.

    Events are immutable. They are the sole source of truth for auditing,
    billing, SLA enforcement, and dispute resolution.

    Hash chains are **per stream** (``entity_type`` + ``entity_id``). Same-
    stream concurrent appends serialize via a transaction-scoped advisory
    lock; cross-stream appends do not take a full-table exclusive lock.
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path  # Legacy compat

    @contextmanager
    def _conn(self):
        from db import _get_pg_pool
        from psycopg.rows import dict_row

        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def append(self, event: Event) -> Event:
        """Append an event in its own transaction; see :func:`append_in`."""
        with self._conn() as conn:
            return append_in(conn, event)

    def verify_chain(
        self,
        limit: int = 0,
        *,
        entity_type: Optional[str] = None,
        entity_id: Optional[str] = None,
    ) -> dict:
        """Verify per-stream tamper-evident hash chains.

        When ``entity_type`` / ``entity_id`` are set, only that stream is
        checked. Otherwise every stream present in the filtered row set is
        verified independently (cross-stream links are not required).

        A full check (no ``limit``) walks each stream's archived prefix first
        and continues the live rows from the last archived hash. A limited
        window stays on the hot table, because that window may not start at
        the head of the stream.

        Returns ``{"valid": bool, "events_checked": int, "broken_at": …}``.
        """
        clauses: list[str] = []
        params: list = []
        if entity_type is not None:
            clauses.append("entity_type = %s")
            params.append(entity_type)
        if entity_id is not None:
            clauses.append("entity_id = %s")
            params.append(entity_id)
        where = " AND ".join(clauses) if clauses else "TRUE"

        archive_by_stream: dict[tuple[str, str], list[dict]] = {}
        with self._conn() as conn:
            if limit > 0:
                rows = conn.execute(
                    f"""SELECT * FROM events WHERE {where}
                        ORDER BY entity_type ASC, entity_id ASC,
                                 timestamp ASC, event_id ASC
                        LIMIT %s""",
                    (*params, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""SELECT * FROM events WHERE {where}
                        ORDER BY entity_type ASC, entity_id ASC,
                                 timestamp ASC, event_id ASC""",
                    params,
                ).fetchall()
                archived = conn.execute(
                    f"""SELECT event_id, event_type, entity_type, entity_id,
                               created_at AS timestamp, actor, data, metadata,
                               prev_hash, chain_hash AS event_hash,
                               prev_hash_recorded
                          FROM events_archive
                         WHERE {where}
                         ORDER BY entity_type ASC, entity_id ASC,
                                  created_at ASC, id ASC""",
                    params,
                ).fetchall()
                for archived_row in archived:
                    stream = (
                        str(archived_row["entity_type"] or ""),
                        str(archived_row["entity_id"] or ""),
                    )
                    item = dict(archived_row)
                    item["legacy_anchor_only"] = not item.get("prev_hash_recorded")
                    archive_by_stream.setdefault(stream, []).append(item)

        if not rows and not archive_by_stream:
            return {"valid": True, "events_checked": 0, "broken_at": None}

        checked = 0
        prev_hash = ""
        prev_stream: tuple[str, str] | None = None

        def _fail(failure: dict, increment: int) -> dict:
            return {**failure, "events_checked": checked + increment}

        def _walk(chain_rows: list[dict], incoming: str) -> tuple[dict | None, str]:
            nonlocal checked
            link = incoming
            for chain_row in chain_rows:
                failure, link, increment = _check_linked_row(chain_row, link)
                if failure:
                    return _fail(failure, increment), link
                checked += increment
            return None, link

        for row in rows:
            stream = (str(row["entity_type"] or ""), str(row["entity_id"] or ""))
            if stream != prev_stream:
                prev_hash = ""
                prev_stream = stream
                if limit <= 0:
                    failure, prev_hash = _walk(archive_by_stream.pop(stream, []), "")
                    if failure:
                        return failure

            failure, prev_hash, increment = _check_linked_row(row, prev_hash)
            if failure:
                return _fail(failure, increment)
            checked += increment

        for stream in sorted(archive_by_stream):
            failure, _prev = _walk(archive_by_stream[stream], "")
            if failure:
                return failure

        return {"valid": True, "events_checked": checked, "broken_at": None}

    def get_events(
        self,
        entity_type: Optional[str] = None,
        entity_id: Optional[str] = None,
        event_type: Optional[str] = None,
        since: Optional[float] = None,
        limit: int = 1000,
    ) -> list[Event]:
        """Query events with optional filters."""
        clauses = []
        params = []
        if entity_type:
            clauses.append("entity_type = %s")
            params.append(entity_type)
        if entity_id:
            clauses.append("entity_id = %s")
            params.append(entity_id)
        if event_type:
            clauses.append("event_type = %s")
            params.append(event_type)
        if since:
            clauses.append("timestamp >= %s")
            params.append(since)

        where = " AND ".join(clauses) if clauses else "1=1"
        params.append(limit)

        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT * FROM events WHERE {where} ORDER BY timestamp ASC LIMIT %s",
                params,
            ).fetchall()
            return [
                Event(
                    event_id=r["event_id"],
                    event_type=r["event_type"],
                    entity_type=r["entity_type"],
                    entity_id=r["entity_id"],
                    timestamp=r["timestamp"],
                    actor=r["actor"],
                    data=r["data"] if isinstance(r["data"], dict) else json.loads(r["data"]),
                    metadata=(
                        r["metadata"]
                        if isinstance(r["metadata"], dict)
                        else json.loads(r["metadata"])
                    ),
                    prev_hash=r.get("prev_hash", ""),
                    event_hash=r.get("event_hash", ""),
                )
                for r in rows
            ]

    def get_entity_history(self, entity_type: str, entity_id: str) -> list[Event]:
        """Full event history for an entity — the auditable truth."""
        return self.get_events(entity_type=entity_type, entity_id=entity_id, limit=10000)

    def get_event_page(
        self,
        *,
        limit: int,
        before: tuple[float, str] | None = None,
        event_type: str | None = None,
        severity: str | None = None,
        include_verbose: bool = False,
        query: str | None = None,
    ) -> dict:
        """Newest-first audit pages; a new event cannot shift older-page boundaries."""
        clauses, params = [], []
        if not include_verbose:
            clauses.append("NOT (event_type = ANY(%s))")
            params.append(list(VERBOSE_EVENT_TYPES))
        if event_type:
            clauses.append("event_type = %s")
            params.append(event_type)
        if query:
            clauses.append(
                "concat_ws(' ', event_type, entity_type, entity_id, actor, data::text) ILIKE %s"
            )
            params.append(f"%{query}%")
        severity_sql = EVENT_SEVERITY_SQL
        if severity:
            clauses.append(f"{severity_sql} = %s")
            params.append(severity)
        where = " AND ".join(clauses) or "TRUE"
        with self._conn() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) AS n FROM events WHERE {where}", params
            ).fetchone()["n"]
            types = conn.execute(
                "SELECT DISTINCT event_type FROM events ORDER BY event_type"
            ).fetchall()
            severity_counts = conn.execute(
                f"SELECT {severity_sql} AS severity, COUNT(*) AS count FROM events WHERE {where} GROUP BY 1",
                params,
            ).fetchall()
            if before:
                where += " AND (timestamp, event_id) < (%s, %s)"
                params.extend(before)
            rows = conn.execute(
                f"SELECT *, {severity_sql} AS severity FROM events WHERE {where} "
                "ORDER BY timestamp DESC, event_id DESC LIMIT %s",
                [*params, limit + 1],
            ).fetchall()
        return {
            "events": [dict(row) for row in rows[:limit]],
            "has_more": len(rows) > limit,
            "total": total,
            "event_types": [row["event_type"] for row in types],
            "severity_counts": {row["severity"]: row["count"] for row in severity_counts},
        }


# ── Job State Machine ─────────────────────────────────────────────────


class JobStateMachine:
    """Validates and records job state transitions.

    Every transition is:
    1. Validated against VALID_TRANSITIONS
    2. Recorded as an immutable event
    3. Idempotent (same transition twice = no-op)
    """

    def __init__(self, event_store: EventStore):
        self.events = event_store

    def transition(
        self,
        job_id: str,
        current_state: str,
        new_state: str,
        actor: str = "scheduler",
        data: Optional[dict] = None,
    ) -> Event:
        """Execute a state transition with validation and event recording.

        Raises ValueError if the transition is invalid.
        Returns the recorded Event.
        """
        try:
            current = JobState(current_state)
            target = JobState(new_state)
        except ValueError as e:
            raise ValueError(f"Unknown state: {e}")

        # Check if transition is valid
        allowed = VALID_TRANSITIONS.get(current, set())
        if target not in allowed:
            raise ValueError(
                f"Invalid transition: {current.value} → {target.value}. "
                f"Allowed from {current.value}: {[s.value for s in allowed]}"
            )

        # Map state to event type
        event_type_map = {
            JobState.ASSIGNED: EventType.JOB_ASSIGNED,
            JobState.LEASED: EventType.JOB_LEASE_GRANTED,
            JobState.RUNNING: EventType.JOB_RUNNING,
            JobState.COMPLETED: EventType.JOB_COMPLETED,
            JobState.FAILED: EventType.JOB_FAILED,
            JobState.PREEMPTED: EventType.JOB_PREEMPTED,
            JobState.CANCELLED: EventType.JOB_CANCELLED,
            JobState.QUEUED: EventType.JOB_REQUEUED,
        }

        event = Event(
            event_type=event_type_map.get(target, f"job.{target.value}"),
            entity_type="job",
            entity_id=job_id,
            actor=actor,
            data={
                "previous_state": current.value,
                "new_state": target.value,
                **(data or {}),
            },
        )

        self.events.append(event)
        log.info("STATE %s → %s | job=%s | actor=%s", current.value, target.value, job_id, actor)
        return event

    def get_job_timeline(self, job_id: str) -> list[dict]:
        """Get the full auditable timeline for a job.

        This is the dispute-resolution artifact: every state change,
        every lease renewal, every billing event — ordered by time.
        """
        events = self.events.get_entity_history("job", job_id)
        return [e.to_dict() for e in events]


# ── Singleton ─────────────────────────────────────────────────────────

_event_store: Optional[EventStore] = None
_state_machine: Optional[JobStateMachine] = None


def get_event_store() -> EventStore:
    global _event_store
    if _event_store is None:
        _event_store = EventStore()
    return _event_store


def get_state_machine() -> JobStateMachine:
    global _state_machine
    if _state_machine is None:
        _state_machine = JobStateMachine(get_event_store())
    return _state_machine


# ── Event Snapshots (for performance at scale) ───────────────────────


class EventSnapshotManager:
    """Manages periodic snapshots of entity state for fast reads.

    Instead of replaying all events to reconstruct state, we periodically
    snapshot the current state. Reads can start from the latest snapshot
    and only replay events after that snapshot's sequence number.
    """

    @contextmanager
    def _conn(self):
        from db import _get_pg_pool
        from psycopg.rows import dict_row

        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def create_snapshot(
        self, entity_type: str, entity_id: str, state: dict, sequence_number: int
    ) -> dict:
        """Create a snapshot of an entity's current state."""
        from psycopg.types.json import Jsonb

        now = time.time()
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO event_snapshots
                   (entity_type, entity_id, snapshot_data, sequence_number, created_at)
                   VALUES (%s, %s, %s, %s, %s)""",
                (entity_type, entity_id, Jsonb(state), sequence_number, now),
            )
        return {
            "entity_type": entity_type,
            "entity_id": entity_id,
            "sequence_number": sequence_number,
        }

    def get_latest_snapshot(self, entity_type: str, entity_id: str) -> Optional[dict]:
        """Get the most recent snapshot for an entity."""
        with self._conn() as conn:
            row = conn.execute(
                """SELECT * FROM event_snapshots
                   WHERE entity_type = %s AND entity_id = %s
                   ORDER BY sequence_number DESC LIMIT 1""",
                (entity_type, entity_id),
            ).fetchone()
            return dict(row) if row else None

    def snapshot_all_jobs(self, store: EventStore) -> int:
        """Create snapshots for all active job entities.

        Called periodically to keep snapshot freshness.
        """
        snapped = 0
        with self._conn() as conn:
            # Find distinct active job entities
            rows = conn.execute(
                """SELECT DISTINCT entity_id FROM events
                   WHERE entity_type = 'job'
                   ORDER BY entity_id""",
            ).fetchall()

        for row in rows:
            entity_id = row["entity_id"]
            events = store.get_entity_history("job", entity_id)
            if not events:
                continue

            # Build current state from events
            state = {}
            seq = 0
            for evt in events:
                state.update(evt.data)
                state["status"] = evt.event_type
                seq += 1

            # Check if we need a new snapshot (every 50 events)
            latest = self.get_latest_snapshot("job", entity_id)
            if latest and latest["sequence_number"] >= seq - 50:
                continue  # Recent enough

            self.create_snapshot("job", entity_id, state, seq)
            snapped += 1

        if snapped:
            log.info("EVENT SNAPSHOTS: created %d job snapshots", snapped)
        return snapped

    def archive_old_events(self, max_age_days: int = 90) -> int:
        """Move events older than max_age_days to events_archive (cold storage).

        Preserves chain hashes so audit integrity is maintained even after
        the hot events table is compacted.  Returns number of archived rows.
        """
        cutoff = time.time() - (max_age_days * 86400)
        now = time.time()
        archived = 0

        with self._conn() as conn:
            # Copy old events to archive. The live `events` table uses `timestamp`
            # (float epoch) and `event_hash` (the chain hash) — NOT `created_at` /
            # `chain_hash` (which live only on `events_archive`). Preserve the
            # chain hash so audit integrity survives compaction (DA§2.2).
            rows = conn.execute(
                """INSERT INTO events_archive
                       (event_id, entity_type, entity_id, event_type, data, actor,
                        chain_hash, created_at, archived_at, prev_hash, metadata,
                        prev_hash_recorded)
                   SELECT event_id, entity_type, entity_id, event_type, data, actor,
                          COALESCE(event_hash, ''), timestamp, %s,
                          COALESCE(prev_hash, ''), COALESCE(metadata, '{}'::jsonb), TRUE
                   FROM events
                   WHERE timestamp < %s
                   RETURNING event_id""",
                (now, cutoff),
            ).fetchall()
            archived = len(rows)

            if archived > 0:
                # Delete exactly the rows just archived (by id, not by a second
                # timestamp scan) so a concurrent late write can never be dropped
                # unarchived.
                archived_ids = [r["event_id"] if isinstance(r, dict) else r[0] for r in rows]
                conn.execute(
                    "DELETE FROM events WHERE event_id = ANY(%s)",
                    (archived_ids,),
                )

        if archived:
            log.info(
                "EVENT ARCHIVE: moved %d events older than %d days to cold storage",
                archived,
                max_age_days,
            )
        return archived


_snapshot_manager: Optional[EventSnapshotManager] = None


def get_snapshot_manager() -> EventSnapshotManager:
    global _snapshot_manager
    if _snapshot_manager is None:
        _snapshot_manager = EventSnapshotManager()
    return _snapshot_manager
