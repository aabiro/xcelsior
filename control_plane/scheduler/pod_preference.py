"""Pod 4's perk: an image sweep's members land on Pod 4 owners' GPUs first.

A host owner whose pod holds level ``pod.SWEEPS_FIRST_LEVEL`` (four racked
GPUs on verified hosts, the profile's own count) gets sweep members before
another owner's host, but only when nothing a renter pays for or relies on
differs between the two:

- it reorders the ranked candidates and never adds one, so every filter and
  the renter's own placement preference have already held;
- it applies only between candidates with the same score *and* the same
  price, so a cheaper host, or one the score ranks higher on packing or
  reliability, still wins;
- it fails open: if anything here cannot be read, the ranking stands.

Sweep membership is read from ``image_sweep_members``, which records each
member's job id before the member is submitted
(``control_plane.image_sweeps.open_sweep``).
"""

from __future__ import annotations

import logging
from typing import Any

from control_plane.scheduler.host_projection import normalise_price_cents
from control_plane.scheduler.scoring import ScoreBreakdown

log = logging.getLogger("xcelsior")


def pod_first_hosts(cur: Any, job_id: str, host_ids: list[str]) -> set[str]:
    """The candidates whose owner holds the sweeps-first perk, when ``job_id`` is a sweep member.

    ``cur`` is a dict-row cursor. Empty for any other job.
    """
    import pod
    from control_plane.image_sweeps import is_sweep_member

    if not host_ids or not is_sweep_member(cur, job_id):
        return set()
    cur.execute(
        "SELECT host_id, owner_user_id FROM hosts WHERE host_id = ANY(%(h)s)",
        {"h": host_ids},
    )
    owners = {str(r["host_id"]): str(r["owner_user_id"] or "") for r in cur.fetchall()}
    levels = {
        owner: pod.owner_pod_level(cur, owner) for owner in sorted(set(owners.values())) if owner
    }
    return {
        host_id
        for host_id, owner in owners.items()
        if owner and levels.get(owner, 0) >= pod.SWEEPS_FIRST_LEVEL
    }


def pod_first(
    ranked: list[ScoreBreakdown], hosts: dict[str, dict], preferred: set[str]
) -> list[ScoreBreakdown]:
    """``ranked`` with the ``preferred`` hosts first among equal score and equal price."""
    if not preferred or len(ranked) < 2:
        return ranked

    def key(candidate: ScoreBreakdown) -> tuple:
        price = normalise_price_cents(hosts.get(candidate.host_id) or {})
        return (
            -candidate.total,
            price if price is not None else float("inf"),
            candidate.host_id not in preferred,
            -candidate.tie_break,
            candidate.host_id,
        )

    return sorted(ranked, key=key)


def apply(
    job_id: str, ranked: list[ScoreBreakdown], hosts: dict[str, dict]
) -> list[ScoreBreakdown]:
    """The scheduler's hook: ``ranked`` reordered for a sweep member, else unchanged."""
    if len(ranked) < 2:
        return ranked
    try:
        from psycopg.rows import dict_row

        from control_plane.db import run_transaction

        def read(conn: Any) -> set[str]:
            with conn.cursor(row_factory=dict_row) as cur:
                return pod_first_hosts(cur, job_id, [c.host_id for c in ranked])

        preferred = run_transaction(read, what="sched_pod_preference")
    except Exception as exc:  # the perk never blocks a placement
        log.warning("pod preference unavailable for %s: %s", job_id, exc)
        return ranked
    return pod_first(ranked, hosts, preferred)
