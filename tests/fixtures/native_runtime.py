"""Explicitly admitted and actually claimed native runtime fixtures."""

from contextlib import contextmanager
import time
import uuid
from tests._db_helpers import db_now, insert_host_row, quote_test_launch


@contextmanager
def running_instance(
    *,
    exposed_ports=(8888, 8443),
    auto_launch=("jupyter", "vscode"),
    owner="alice",
    rate_cad=0.49,
    placement_rate_cad=None,
    age_sec=0,
    max_spend_micros=None,
    restart_elsewhere_on_host_failure=False,
    image="python:3.11",
):
    """A running instance quoted at ``rate_cad`` and optionally placed at a changed rate.

    The instance's GPU model is unique to it, priced at ``rate_cad`` per
    GPU-hour, and the launch is funded, as every billable launch is. When
    ``placement_rate_cad`` is given, the live rate changes after the quote and
    before placement.
    """
    from psycopg.types.json import Jsonb
    from db import _get_pg_pool
    from control_plane.attempts import report_attempt_status
    from control_plane.db import run_transaction
    from control_plane.leases import claim_lease
    from control_plane.scheduler.claim import claim_next_job
    from control_plane.scheduler.reservation import reserve_and_bind
    from tests.native_jobs import admit_fixture_job

    pool = _get_pg_pool()
    job_id = f"abcd{uuid.uuid4().hex[:20]}"
    host_id = f"host-al-{uuid.uuid4().hex[:8]}"
    model = f"Rate GPU {job_id}"
    quote = quote_test_launch(model, rate_cad=rate_cad, owner=owner, job_id=job_id)
    if placement_rate_cad is not None:
        from tests._db_helpers import price_test_gpu

        price_test_gpu(model, rate_cad=placement_rate_cad)
    now = time.time()
    host_payload = {
        "host_id": host_id,
        "status": "active",
        "owner": owner,
        "registered_at": now,
        "ip": "100.127.1.42",
        "gpu_model": model,
    }
    job_payload = {
        "job_id": job_id,
        "status": "queued",
        "owner": owner,
        "image": image,
        "name": "al-test",
        "submitted_at": now,
        "interactive": True,
        "gpu_model": model,
        "num_gpus": 1,
        "service_tier_quote": quote,
        "auto_launch": list(auto_launch),
        "exposed_ports": list(exposed_ports),
    }
    if max_spend_micros:
        # Admitted into the launch spec, as a capped launch plan admits it.
        job_payload["max_spend_micros"] = int(max_spend_micros)
    if restart_elsewhere_on_host_failure:
        # The renter's launch choice, admitted into the launch spec.
        job_payload["restart_elsewhere_on_host_failure"] = True
    with pool.connection() as conn:
        insert_host_row(
            conn,
            host_id,
            status="active",
            registered_at=now,
            payload=Jsonb(host_payload),
            admission_state="admitted",
            administrative_state="admitted",
            availability_state="ready",
            capabilities='{"egress_isolation":true,"gpu_uuid_binding":true}',
            last_observed_at=db_now(),
        )
        conn.execute(
            """INSERT INTO host_gpu_devices(host_id,gpu_uuid,model,total_vram_mb,
            allocatable_vram_mb,health) VALUES(%s,%s,%s,24576,24576,'healthy')""",
            (host_id, f"GPU-{host_id}", model),
        )
        conn.execute(
            """INSERT INTO jobs(job_id,status,priority,submitted_at,payload,phase,
            desired_state,effective_priority,queued_at,owner_id) VALUES(%s,'queued',0,
            %s,%s,'pending','running',0,clock_timestamp(),%s)""",
            (job_id, now, Jsonb(job_payload), owner),
        )
        admit_fixture_job(conn, job_id)

    try:

        def reserve(conn):
            claim = claim_next_job(conn, replica_id=job_id, scope_gpu_models=[model])
            assert claim and claim.job_id == job_id
            return reserve_and_bind(
                conn,
                job_id=job_id,
                claim_token=claim.claim_token,
                replica_id=job_id,
                host_id=host_id,
            )

        r = run_transaction(reserve)
        auth = dict(
            job_id=job_id, host_id=host_id, attempt_id=r.attempt_id, fencing_token=r.fencing_token
        )
        run_transaction(
            lambda conn: claim_lease(
                conn, lease_id=r.lease_id, worker_session_id="auto-launch-test", **auth
            )
        )
        run_transaction(lambda conn: report_attempt_status(conn, status="running", **auth))
        started = time.time() - age_sec
        with pool.connection() as conn:
            conn.execute(
                "UPDATE job_attempts SET started_at=to_timestamp(%s) WHERE attempt_id=%s",
                (started, r.attempt_id),
            )
            conn.execute("UPDATE usage_meters SET started_at=%s WHERE job_id=%s", (started, job_id))
            conn.execute(
                "UPDATE jobs SET payload=payload||%s WHERE job_id=%s",
                (Jsonb({"started_at": started}), job_id),
            )
        yield {
            "started_at": started,
            "job_id": job_id,
            "host_id": host_id,
            "slug": job_id[:12],
            "authority": {"attempt_id": r.attempt_id, "fencing_token": r.fencing_token},
        }
    finally:
        # Cleanup runs when the test fails too. Without it a failed test left a
        # running job and its host behind; every later billing cycle billed
        # them, and enough of them made one sweep outlast the race window in
        # test_billing_service_isolation, which then failed and leaked more.
        with pool.connection() as conn:
            conn.execute("DELETE FROM outbox_events WHERE aggregate_id=%s", (job_id,))
            conn.execute("DELETE FROM agent_commands WHERE job_id=%s", (job_id,))
            conn.execute("DELETE FROM usage_meters WHERE job_id=%s", (job_id,))
            conn.execute("DELETE FROM billing_cycles WHERE job_id=%s", (job_id,))
            conn.execute("DELETE FROM wallet_holds WHERE job_id=%s", (job_id,))
            conn.execute("DELETE FROM jobs WHERE job_id=%s", (job_id,))
            conn.execute("DELETE FROM hosts WHERE host_id=%s", (host_id,))
