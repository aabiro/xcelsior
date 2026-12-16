"""A placed job whose attempt the emulated worker has started and reported running."""

from control_plane.attempts import report_attempt_status
from control_plane.db import run_transaction
from control_plane.leases import claim_lease
from tests.test_control_plane_reservation import _reserve


def running(claimed, host):
    reservation = _reserve(claimed, host)

    def start(conn):
        claim_lease(
            conn,
            lease_id=reservation.lease_id,
            job_id=reservation.job_id,
            attempt_id=reservation.attempt_id,
            host_id=host,
            fencing_token=reservation.fencing_token,
            worker_session_id="running-attempt",
        )
        # The emulated worker consumed the start command before running.
        conn.execute(
            "UPDATE agent_commands SET status='acknowledged' WHERE attempt_id=%s AND command='start_attempt'",
            (reservation.attempt_id,),
        )
        report_attempt_status(
            conn,
            job_id=reservation.job_id,
            attempt_id=reservation.attempt_id,
            host_id=host,
            fencing_token=reservation.fencing_token,
            status="running",
        )

    run_transaction(start)
    return reservation
