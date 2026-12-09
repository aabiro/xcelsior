"""Strikes: incidents a host caused that hurt a customer, counted per host over 30 days.

Step 2 of the host reliability rules the owner approved on 2026-12-09. This
module only counts. Nothing here changes a tier, a placement or a payout, and
nothing is shown to a host or sent to one: notifications are step 3 and the
consequences step 5, and both will read from here. Until then the counts are
for the operator (``api/scripts/host_strikes.py``).

What is a strike
----------------
* A ``job_failure_log`` row (a failure ``failure_fault.classify_failure`` put on
  the host) whose ladder fault class is ``host_dropped`` or ``host_environment``
  (the host's own NFS client, agent 2.5.3). A GPU missing at start
  (``host_hardware``) and a failed mount of storage the platform serves
  (``platform``) are never strikes, as they never demote.
* A ``storage_unreachable`` attempt failure (``job_attempts.failure_code``):
  our storage server did not answer the host. It is the host's network only
  when no other host failed the same way within :data:`SHARED_OUTAGE_SECONDS`;
  if another did, the server was ours to blame. Nothing records the storage
  server's own health minute by minute, so other hosts seeing the same failure
  stands in for "our server was down". A network strike counts from the
  second one in 30 days on the same host; the first is excused.

Softeners
---------
* **One cause, one strike.** Incidents on one host that start within
  :data:`SAME_CAUSE_SECONDS` of the first one in a run are one strike.
* **Lost data counts 2.** The host's own workspace or encrypted volume
  failing (:data:`LOST_DATA_CODES`, :data:`_LOST_DATA_MESSAGES`).
* **Learning period.** In a host's first 30 days from its first admission a
  strike is a warning only: listed, not counted.
* **Expiry.** Each strike expires 30 days after it happened.

Not built here: the quarterly forgiveness needs the host to mark an incident,
which is a host-facing action; and "30 clean days remove the oldest strike" is
already true of a 30-day expiry.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterable

DAY = 86400
WINDOW_SECONDS = 30 * DAY
LEARNING_SECONDS = 30 * DAY
SAME_CAUSE_SECONDS = 3600
SHARED_OUTAGE_SECONDS = 600

#: Ladder fault classes of a ``job_failure_log`` row that are the host's own.
HOST_CLASSES = frozenset({"host_dropped", "host_environment"})
NETWORK_CODE = "storage_unreachable"
LOST_DATA_CODES = frozenset({"host_workspace_failed"})
_LOST_DATA_MESSAGES = ("required encrypted volume attach failed",)

#: The proposal's table, by counted strikes in 30 days. A label of what the
#: count reaches; nothing applies it until step 5.
STEPS = {0: "none", 1: "warning", 2: "progress_paused", 3: "demoted_one_tier", 4: "gpus_reverify"}


@dataclass(frozen=True)
class Incident:
    host_id: str
    job_id: str
    at: float
    reason: str
    network: bool = False


@dataclass(frozen=True)
class Strike:
    at: float
    expires_at: float
    weight: int
    warning_only: bool
    network: bool
    job_ids: tuple[str, ...]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Excused:
    at: float
    job_ids: tuple[str, ...]
    why: str


@dataclass(frozen=True)
class HostStrikes:
    host_id: str
    strikes: tuple[Strike, ...]
    excused: tuple[Excused, ...]

    @property
    def counted(self) -> int:
        return sum(s.weight for s in self.strikes if not s.warning_only)

    @property
    def warnings(self) -> int:
        return sum(1 for s in self.strikes if s.warning_only)

    @property
    def step(self) -> str:
        return STEPS[min(self.counted, 4)]


def _code(reason: str) -> tuple[str, str]:
    code, _, error = str(reason or "").partition(":")
    return code.strip(), error.strip()


def _weight(reason: str) -> int:
    code, error = _code(reason)
    lost = code in LOST_DATA_CODES or any(error.startswith(m) for m in _LOST_DATA_MESSAGES)
    return 2 if lost else 1


def _runs(incidents: list[Incident]) -> list[list[Incident]]:
    """Incidents in time order, split where one starts an hour after its run's first."""
    runs: list[list[Incident]] = []
    for incident in sorted(incidents, key=lambda i: i.at):
        if runs and incident.at - runs[-1][0].at <= SAME_CAUSE_SECONDS:
            runs[-1].append(incident)
        else:
            runs.append([incident])
    return runs


def count(
    incidents: Iterable[Incident],
    first_admitted: dict[str, float],
    *,
    now: float | None = None,
) -> dict[str, HostStrikes]:
    """Each host's live strikes and excused incidents, from its incidents."""
    from ladder import fault_class

    current = now if now is not None else time.time()
    seen: set[tuple[str, str, bool]] = set()
    unique: list[Incident] = []
    for incident in sorted(incidents, key=lambda i: i.at):
        key = (incident.host_id, incident.job_id, incident.network)
        if key not in seen:
            seen.add(key)
            unique.append(incident)

    network = [i for i in unique if i.network]
    by_host: dict[str, list[Incident]] = {}
    excused: dict[str, list[Excused]] = {}
    for incident in unique:
        if incident.network:
            ours = any(
                other.host_id != incident.host_id
                and abs(other.at - incident.at) <= SHARED_OUTAGE_SECONDS
                for other in network
            )
            if ours:
                excused.setdefault(incident.host_id, []).append(
                    Excused(incident.at, (incident.job_id,), "our_storage_server")
                )
                continue
        else:
            kind = fault_class(incident.reason)
            if kind not in HOST_CLASSES:
                excused.setdefault(incident.host_id, []).append(
                    Excused(incident.at, (incident.job_id,), kind)
                )
                continue
        by_host.setdefault(incident.host_id, []).append(incident)

    result: dict[str, HostStrikes] = {}
    for host_id in sorted(set(by_host) | set(excused)):
        strikes: list[Strike] = []
        last_network: float | None = None
        for run in _runs(by_host.get(host_id, [])):
            start = run[0].at
            only_network = all(i.network for i in run)
            job_ids = tuple(dict.fromkeys(i.job_id for i in run))
            if only_network:
                first_in_window = last_network is None or start - last_network > WINDOW_SECONDS
                last_network = start
                if first_in_window:
                    excused.setdefault(host_id, []).append(
                        Excused(start, job_ids, "first_network_failure_in_30_days")
                    )
                    continue
            if start < current - WINDOW_SECONDS:
                continue
            admitted = first_admitted.get(host_id)
            weight = max((_weight(i.reason) for i in run if not i.network), default=1)
            strikes.append(
                Strike(
                    at=start,
                    expires_at=start + WINDOW_SECONDS,
                    weight=weight,
                    warning_only=admitted is not None and start < admitted + LEARNING_SECONDS,
                    network=only_network,
                    job_ids=job_ids,
                    reasons=tuple(dict.fromkeys(i.reason for i in run)),
                )
            )
        live_excused = tuple(
            e
            for e in sorted(excused.get(host_id, []), key=lambda e: e.at)
            if e.at >= current - WINDOW_SECONDS
        )
        result[host_id] = HostStrikes(host_id, tuple(strikes), live_excused)
    return result


def read(conn: Any, *, now: float | None = None) -> dict[str, HostStrikes]:
    """Every host's strikes from the database. Reads only."""
    from psycopg.rows import dict_row

    current = now if now is not None else time.time()
    # Two windows back: a network failure counts only after another in the 30 days before it.
    since = current - 2 * WINDOW_SECONDS
    incidents: list[Incident] = []
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """SELECT host_id, job_id, failed_at, COALESCE(reason, '') AS reason
                 FROM job_failure_log WHERE failed_at >= %s AND failed_at <= %s""",
            (since, current),
        )
        for row in cur.fetchall():
            incidents.append(
                Incident(
                    str(row["host_id"]), str(row["job_id"]), float(row["failed_at"]), row["reason"]
                )
            )
        cur.execute(
            """SELECT host_id, job_id,
                      EXTRACT(EPOCH FROM COALESCE(ended_at, reserved_at))::float8 AS at
                 FROM job_attempts
                WHERE failure_code = %s AND host_id IS NOT NULL
                  AND COALESCE(ended_at, reserved_at) BETWEEN to_timestamp(%s) AND to_timestamp(%s)""",
            (NETWORK_CODE, since, current),
        )
        for row in cur.fetchall():
            incidents.append(
                Incident(
                    str(row["host_id"]), str(row["job_id"]), float(row["at"]), NETWORK_CODE, True
                )
            )
        hosts = sorted({i.host_id for i in incidents})
        cur.execute(
            """SELECT h.host_id,
                      EXTRACT(EPOCH FROM LEAST(h.admitted_at,
                          (SELECT MIN(d.created_at) FROM host_admission_decisions d
                            WHERE d.host_id = h.host_id AND d.resulting_state = 'admitted')
                      ))::float8 AS first_admitted
                 FROM hosts h WHERE h.host_id = ANY(%s)""",
            (hosts,),
        )
        first = {
            str(r["host_id"]): float(r["first_admitted"])
            for r in cur.fetchall()
            if r["first_admitted"] is not None
        }
    return count(incidents, first, now=current)
