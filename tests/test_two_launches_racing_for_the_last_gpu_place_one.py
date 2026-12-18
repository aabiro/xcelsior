"""Two launches racing for a machine's last free GPU: one is placed, the other is not.

The definitive billing rules list "two requests claiming the last machine at
once" among the cases to test before launch, and the build plan makes it a gate
of Phases 3 and 4. Placement (``reserve_and_bind``) takes its locks in one
order: the job, the scheduler's clock and the team's state, the host, then the
host's GPU rows. So of two customers' reservations for the last GPU, started
together on their own connections, exactly one binds it and writes its rental's
rates from the book; the other is refused with a capacity conflict and leaves
no attempt, no rates and no charge, so nothing is billed for a GPU it never
got. (With those locks taken out, the race test fails: both proceed and one
dies on the database's one-allocation-per-GPU index instead.)

Real PostgreSQL and real threads; no Stripe calls and no real payments.
"""

from __future__ import annotations

import threading
import uuid

import pytest

from billing import get_billing_engine
from db import _get_pg_pool
from control_plane.scheduler.reservation import CapacityConflict
from tests._paid_fleet import claim, paid_fleet, reserve, submit  # noqa: F401  (fixture)

#: Separate races, so a lucky interleaving cannot pass the test alone.
ROUNDS = 5


def _race(fleet, claims) -> list:
    """Reserve each claim on the fleet's host at the same moment; one result each."""
    barrier = threading.Barrier(len(claims))
    results: list = [None] * len(claims)

    def place(index: int) -> None:
        barrier.wait()
        try:
            results[index] = reserve(fleet, claims[index])
        except Exception as exc:  # recorded, so the assertion shows it
            results[index] = exc

    threads = [threading.Thread(target=place, args=(i,)) for i in range(len(claims))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not any(thread.is_alive() for thread in threads), "a placement never returned"
    return results


@pytest.fixture
def _rival_cleanup():
    owners: list[str] = []
    yield owners
    with _get_pg_pool().connection() as conn:
        for owner in owners:
            conn.execute("DELETE FROM wallet_holds WHERE customer_id=%s", (owner,))


def _rival(fleet) -> str:
    """A second funded customer, so the racers share no team or wallet lock."""
    owner = f"{fleet['owner']}-rival"
    get_billing_engine().deposit(owner, 50, description="isolated launch-race test")
    return owner


def _submit_as(fleet, owner: str) -> str:
    from scheduler import submit_job

    job = submit_job(f"race-{uuid.uuid4().hex[:8]}", 8, 10, gpu_model=fleet["model"], owner=owner)
    fleet["jobs"].append(job["job_id"])
    return job["job_id"]


@pytest.mark.parametrize("round_", range(ROUNDS))
def test_two_launches_for_the_last_gpu_place_exactly_one_and_the_other_leaves_nothing(
    paid_fleet, round_, _rival_cleanup  # noqa: F811
):
    # The machine has two GPUs; one is already rented.
    submit(paid_fleet)
    held = reserve(paid_fleet, claim(paid_fleet))
    rival = _rival(paid_fleet)
    _rival_cleanup.append(rival)
    jobs = [submit(paid_fleet)["job_id"], _submit_as(paid_fleet, rival)]
    claims = [claim(paid_fleet) for _ in jobs]
    assert sorted(c.job_id for c in claims) == sorted(jobs)

    results = _race(paid_fleet, claims)

    placed = [r for r in results if not isinstance(r, Exception)]
    refused = [r for r in results if isinstance(r, CapacityConflict)]
    assert (len(placed), len(refused)) == (1, 1), results
    assert "free schedulable GPUs" in str(refused[0])
    (winner,) = placed
    (loser,) = [c.job_id for c in claims if c.job_id != winner.job_id]
    assert set(winner.gpu_device_ids).isdisjoint(held.gpu_device_ids)
    with _get_pg_pool().connection() as conn:
        rates = conn.execute(
            "SELECT customer_rate_micros, billed_gpu_count, price_book_version "
            "FROM job_attempts WHERE attempt_id=%s",
            (winner.attempt_id,),
        ).fetchone()
        assert rates[0] == 490_000 and rates[1] == 1 and rates[2] is not None
        assert conn.execute(
            "SELECT (SELECT count(*) FROM job_attempts WHERE job_id=%s), "
            "(SELECT count(*) FROM billing_cycles WHERE job_id=%s), "
            "(SELECT count(*) FROM ledger_transactions WHERE job_id=%s "
            "AND tx_type='charge')",
            (loser, loser, loser),
        ).fetchone() == (0, 0, 0)
        # The host never has more open rentals than GPUs.
        assert conn.execute(
            "SELECT count(*) FROM job_attempts WHERE host_id=%s AND ended_at IS NULL",
            (paid_fleet["host"],),
        ).fetchone() == (2,)
