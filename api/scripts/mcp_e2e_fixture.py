#!/usr/bin/env python3
"""Real-stack fixture driver for the MCP §26.4 SDK test.

This is intentionally test-only orchestration: it seeds a schedulable host,
runs the real scheduler transaction once, and returns the fenced authority
tuple a deterministic fake worker must present to the public agent-v2 API.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import uuid

_ROOT = pathlib.Path(__file__).resolve().parents[2]
for _pkg in ("archive", "billing", "workers", "auth", "hosts", "privacy", "api", "core", ""):
    sys.path.insert(0, str(_ROOT / _pkg if _pkg else _ROOT))

from control_plane.scheduler.config import SchedulerConfig, SchedulerMode
from control_plane.scheduler.service import SchedulerService
from db import _get_pg_pool


def _why_not(job_id: str, host_id: str) -> object:
    """The scheduler's own filter verdict for this job on this host."""
    from control_plane.scheduler.filters import FilterContext, filter_hosts
    from control_plane.scheduler.snapshot import take_snapshot

    with _get_pg_pool().connection() as conn:
        snapshot = take_snapshot(conn)
        conn.rollback()
    job = next((j for j in snapshot.jobs if j.get("job_id") == job_id), None)
    if job is None:
        return "not in the queue snapshot (phase, desired_state or spec version)"
    hosts = [h for h in snapshot.hosts if h.get("host_id") == host_id]
    if not hosts:
        return f"host not in the fleet snapshot; stale={host_id in snapshot.stale_host_ids}"
    _eligible, rejections = filter_hosts(
        job, hosts, FilterContext(stale_host_ids=snapshot.stale_host_ids)
    )
    return {h: [(r.code, r.message) for r in rs] for h, rs in rejections.items()} or "eligible"


def place(job_id: str, gpu_model: str) -> None:
    marker = uuid.uuid4().hex[:10]
    host_id = f"mcp-e2e-host-{marker}"
    host = {
        "host_id": host_id,
        "gpu_model": gpu_model,
        "gpu_count": 2,
        "free_vram_gb": 48.0,
        "total_vram_gb": 48.0,
        "last_seen": time.time(),
    }
    pool = _get_pg_pool()
    with pool.connection() as conn:
        owner = conn.execute("SELECT owner_id FROM jobs WHERE job_id=%s", (job_id,)).fetchone()
        if not owner or not owner[0]:
            raise RuntimeError("The fixture job must have an admitted owner")
        # The host belongs to the job's account (a host is registered by an account).
        account = conn.execute(
            "SELECT user_id FROM users WHERE user_id = %s OR customer_id = %s LIMIT 1",
            (owner[0], owner[0]),
        ).fetchone()
        if not account:
            raise RuntimeError("The fixture job's owner must be an account")
        # Explicit fixture authority and observed physical inventory. The
        # production admission path never trusts worker-reported GPU counts.
        conn.execute(
            """
            INSERT INTO hosts (host_id, status, registered_at, payload, admission_state,
                               administrative_state,availability_state,owner_id,tenant_id,
                               owner_user_id,country,province,region,capabilities,
                               last_observed_at)
            VALUES (%s, 'active', %s, %s, 'admitted','admitted','ready',%s,%s,%s,
                    'CA','ON','ca-on','{"egress_isolation":true,"gpu_uuid_binding":true}',clock_timestamp())
            """,
            (host_id, time.time(), json.dumps(host), owner[0], owner[0], account[0]),
        )
        for index in range(2):
            conn.execute(
                """INSERT INTO host_gpu_devices(host_id,gpu_uuid,device_index,model,total_vram_mb,
                    allocatable_vram_mb,health,last_observed_at)
                    VALUES(%s,%s,%s,%s,24576,24576,'healthy',clock_timestamp())""",
                (host_id, f"GPU-{host_id}-{index}", index, gpu_model),
            )
        # The launch job already exists. Pin its requested model to the isolated
        # fixture host so no concurrent CI fleet row can steal this placement.
        # The claim ranks by priority plus an age boost, then by queued_at, and
        # recomputes effective_priority itself. The test database is shared,
        # so older queued jobs of the same model (left by other suites) win a
        # tie. The top unpaid priority (979, the claim's cap) on this job alone
        # puts it first without touching anyone else's rows.
        conn.execute(
            """
            UPDATE jobs
               SET payload = jsonb_set(payload, '{gpu_model}', to_jsonb(%s::text), true),
                   priority = 979,
                   queued_at = clock_timestamp() - interval '1 day',
                   schedule_claim_owner = NULL,
                   schedule_claim_token = NULL,
                   schedule_claim_expires_at = NULL,
                   next_schedule_at = NULL
             WHERE job_id = %s
            """,
            (gpu_model, job_id),
        )
        conn.commit()
    config = SchedulerConfig(
        mode=SchedulerMode.CANARY,
        replica_id=f"mcp-e2e-{marker}",
        canary_gpu_models=frozenset({gpu_model.lower()}),
        canary_host_ids=frozenset({host_id}),
        lease_claim_ttl_sec=600,
        tick_max_placements=1,
    )
    # The priority pin above only ranks an unpaid job. A launch-plan job is a
    # paid one (it carries a rate quote), and the claim ranks every paid job at
    # one priority with no age boost, so a same-model job another suite left
    # queued in the shared database can outrank it. The claim takes its job
    # with FOR UPDATE SKIP LOCKED, so holding row locks on those competitors for
    # the length of this one tick makes it skip them without changing their rows.
    with pool.connection() as hold:
        hold.execute(
            """
            SELECT job_id FROM jobs
             WHERE phase = 'pending' AND desired_state = 'running'
               AND lower(COALESCE(spec->>'gpu_model', '')) = lower(%s)
               AND job_id <> %s
               FOR UPDATE SKIP LOCKED
            """,
            (gpu_model, job_id),
        ).fetchall()
        report = SchedulerService(config).tick()
        hold.rollback()
    if not report.placements:
        raise RuntimeError(f"scheduler did not place {job_id}: {report}")
    reservation = report.placements[0]
    if reservation.job_id != job_id:
        # The test database is shared, so another queued job of the same model
        # can win the tick. Placing it would hand the caller a lease for a job
        # it never launched, which the claim then rejects for a reason that
        # does not name the cause.
        raise RuntimeError(
            f"scheduler placed {reservation.job_id}, not {job_id}; "
            f"why not {job_id} on {host_id}: {_why_not(job_id, host_id)}"
        )
    with pool.connection() as conn:
        command = conn.execute(
            """
            SELECT args, fencing_token
              FROM agent_commands
             WHERE command_id = %s
            """,
            (reservation.command_id,),
        ).fetchone()
        host_version = conn.execute(
            "SELECT version FROM hosts WHERE host_id=%s", (host_id,)
        ).fetchone()[0]
    args = dict(command[0])
    print(
        json.dumps(
            {
                "host_id": host_id,
                "host_version": int(host_version),
                "job_id": job_id,
                "attempt_id": reservation.attempt_id,
                "lease_id": reservation.lease_id,
                "command_id": reservation.command_id,
                "fencing_token": int(command[1]),
                "worker_session_id": f"mcp-e2e-worker-{marker}",
                "lease_args": args,
            }
        )
    )


def expire(plan_id: str) -> None:
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE action_plans SET expires_at=clock_timestamp()-interval '1 second' "
            "WHERE plan_id=%s",
            (plan_id,),
        )
        conn.commit()
    print(json.dumps({"ok": True, "plan_id": plan_id}))


def host_version(host_id: str) -> None:
    with _get_pg_pool().connection() as conn:
        row = conn.execute("SELECT version FROM hosts WHERE host_id=%s", (host_id,)).fetchone()
    if not row:
        raise RuntimeError(f"host not found: {host_id}")
    print(json.dumps({"host_id": host_id, "version": int(row[0])}))


def trace_chain(job_id: str) -> None:
    """Prove one W3C trace crosses MCP, API, outbox, attempt, and command."""
    with _get_pg_pool().connection() as conn:
        plan = conn.execute(
            """
            SELECT plan_id, trace_id
              FROM action_plans
             WHERE job_id=%s
            """,
            (job_id,),
        ).fetchone()
        if not plan:
            raise RuntimeError(f"action plan not found for job: {job_id}")
        plan_id, plan_trace = str(plan[0]), str(plan[1] or "")
        attempt = conn.execute(
            """
            SELECT trace_id FROM job_attempts
             WHERE job_id=%s ORDER BY attempt_number DESC LIMIT 1
            """,
            (job_id,),
        ).fetchone()
        command = conn.execute(
            """
            SELECT trace_id FROM agent_commands
             WHERE job_id=%s ORDER BY created_at DESC LIMIT 1
            """,
            (job_id,),
        ).fetchone()
        audit = conn.execute(
            """
            SELECT audit_id, trace_id FROM mcp_tool_audit
             WHERE action_plan_id=%s AND tool_name='create_instance'
               AND trace_id=%s
             ORDER BY occurred_at ASC LIMIT 1
            """,
            (plan_id, plan_trace),
        ).fetchone()
        outbox = (
            conn.execute(
                """
                SELECT headers->>'trace_id' FROM outbox_events
                 WHERE aggregate_type='mcp_tool_audit'
                   AND aggregate_id=%s
                 ORDER BY created_at DESC LIMIT 1
                """,
                (str(audit[0]),),
            ).fetchone()
            if audit
            else None
        )
    traces = {
        "plan": plan_trace,
        "attempt": str(attempt[0] or "") if attempt else "",
        "command": str(command[0] or "") if command else "",
        "audit": str(audit[1] or "") if audit else "",
        "outbox": str(outbox[0] or "") if outbox else "",
    }
    print(
        json.dumps(
            {
                "ok": bool(plan_trace)
                and len(plan_trace) == 32
                and all(value == plan_trace for value in traces.values()),
                "plan_id": plan_id,
                "traces": traces,
            }
        )
    )


def spend_counter_check() -> None:
    """Exercise the real Redis Lua reservation, replay, denial, and release."""
    from control_plane.launch import spend_counters

    suffix = uuid.uuid4().hex
    reservation = spend_counters.reserve(
        plan_id=f"plan-{suffix}",
        client_id=f"client-{suffix}",
        tenant_id=f"tenant-{suffix}",
        amount_micros=600,
        hourly_limit_micros=1_000,
        daily_limit_micros=1_000,
    )
    replay = spend_counters.reserve(
        plan_id=f"plan-{suffix}",
        client_id=f"client-{suffix}",
        tenant_id=f"tenant-{suffix}",
        amount_micros=600,
        hourly_limit_micros=1_000,
        daily_limit_micros=1_000,
    )
    denied = False
    try:
        spend_counters.reserve(
            plan_id=f"other-{suffix}",
            client_id=f"client-{suffix}",
            tenant_id=f"tenant-{suffix}",
            amount_micros=600,
            hourly_limit_micros=1_000,
            daily_limit_micros=1_000,
        )
    except spend_counters.SpendLimitExceeded:
        denied = True
    spend_counters.release(reservation)
    print(
        json.dumps(
            {
                "ok": bool(
                    reservation
                    and reservation.backend == "redis"
                    and replay
                    and replay.replay
                    and denied
                )
            }
        )
    )


def cleanup(prefix: str) -> None:
    """Best-effort cleanup scoped exclusively to this test's identifiers."""
    pool = _get_pg_pool()
    with pool.connection() as conn:
        job_ids = [
            row[0]
            for row in conn.execute(
                "SELECT job_id FROM jobs WHERE payload->>'name' LIKE %s",
                (f"{prefix}%",),
            ).fetchall()
        ]
        for job_id in job_ids:
            conn.execute("DELETE FROM outbox_events WHERE aggregate_id=%s", (job_id,))
            conn.execute("DELETE FROM agent_commands WHERE job_id=%s", (job_id,))
            conn.execute("DELETE FROM jobs WHERE job_id=%s", (job_id,))
        conn.execute("DELETE FROM hosts WHERE host_id LIKE 'mcp-e2e-host-%'")
        conn.commit()
    print(json.dumps({"ok": True, "jobs": len(job_ids)}))


def registry_up() -> None:
    """Record a healthy probe of the configured registry, as bg_worker would.

    The rehearsal runs with background tasks off, so nothing probes. Snapshots
    read the probe result to decide between "pending" and
    "queued_registry_down". Nothing is pushed: the worker is the rehearsal's.
    """
    from registry_health import _configured_registry, _write_probe_to_db

    registry = _configured_registry()
    if not registry:
        raise RuntimeError("XCELSIOR_REGISTRY_URL is not set")
    _write_probe_to_db(
        {
            "registry": registry,
            "reachable": True,
            "last_probe_at": time.time(),
            "latency_ms": 1.0,
            "status_code": 401,
            "error": None,
        }
    )
    print(json.dumps({"ok": True, "registry": registry}))


def authorize_operator(customer_id: str) -> None:
    """Elevate only this isolated journey's synthetic operator account."""
    with _get_pg_pool().connection() as conn:
        row = conn.execute(
            "UPDATE users SET is_admin=1,role='admin' WHERE customer_id=%s "
            "AND email LIKE 'mcp-sdk-e2e-%%@example.test' RETURNING user_id",
            (customer_id,),
        ).fetchone()
        if row is None:
            raise RuntimeError("Operator fixture requires the synthetic MCP test account")
    print(json.dumps({"ok": True}))


def publish_test_book() -> None:
    """Publish the test rate card's live price book (invented rates), as the suite does.

    Through the price book's own admin calls and publish; nothing writes a book row.
    """
    from tests._db_helpers import publish_test_rates
    from tests._rate_card import RATE_CARD

    print(json.dumps({"book_version": publish_test_rates(RATE_CARD)}))


def main() -> None:
    if os.environ.get("XCELSIOR_ENV") != "test":
        raise RuntimeError("MCP fixtures require an explicit test environment")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    place_parser = sub.add_parser("place")
    place_parser.add_argument("job_id")
    place_parser.add_argument("gpu_model")
    operator_parser = sub.add_parser("authorize-operator")
    operator_parser.add_argument("customer_id")
    expire_parser = sub.add_parser("expire")
    expire_parser.add_argument("plan_id")
    host_version_parser = sub.add_parser("host-version")
    host_version_parser.add_argument("host_id")
    trace_parser = sub.add_parser("trace-chain")
    trace_parser.add_argument("job_id")
    sub.add_parser("spend-counter-check")
    sub.add_parser("registry-up")
    sub.add_parser("publish-test-book")
    cleanup_parser = sub.add_parser("cleanup")
    cleanup_parser.add_argument("prefix")
    args = parser.parse_args()
    if args.command == "authorize-operator":
        authorize_operator(args.customer_id)
    elif args.command == "place":
        place(args.job_id, args.gpu_model)
    elif args.command == "expire":
        expire(args.plan_id)
    elif args.command == "host-version":
        host_version(args.host_id)
    elif args.command == "trace-chain":
        trace_chain(args.job_id)
    elif args.command == "spend-counter-check":
        spend_counter_check()
    elif args.command == "registry-up":
        registry_up()
    elif args.command == "publish-test-book":
        publish_test_book()
    else:
        cleanup(args.prefix)


if __name__ == "__main__":
    try:
        main()
    finally:
        import db

        if db._pg_pool is not None:
            db._pg_pool.close()
