"""The Stripe meter queue forgets skipped rows 90 days after the skip and sent rows 400 days after the send.

The outbox had no retention: skipped rows (events Stripe would refuse) and
sent rows piled up. A daily job now deletes them in batches. A pending row is
never deleted, however old: it is a send still owed, or the evidence of one
that kept failing. The ledger, not this table, is the money record.
"""

from __future__ import annotations

import inspect
import time
import uuid

import pytest

import bg_worker
from control_plane.task_identities import TASK_SERVICES
from db import _get_pg_pool
from stripe_meters import (
    SENT_RETENTION_DAYS,
    SKIPPED_RETENTION_DAYS,
    prune_meter_outbox,
)

DAY = 86400


@pytest.fixture
def customer():
    name = f"meter-retention-{uuid.uuid4().hex[:12]}"
    yield name
    with _get_pg_pool().connection() as conn:
        conn.execute("DELETE FROM stripe_meter_event_outbox WHERE customer_id = %s", (name,))
        conn.commit()


def _row(customer: str, label: str, *, status: str, created: float, updated: float, sent=None):
    with _get_pg_pool().connection() as conn:
        conn.execute(
            """INSERT INTO stripe_meter_event_outbox
                   (event_id, customer_id, event_name, value, idempotency_key, status,
                    created_at, updated_at, sent_at)
               VALUES (%s, %s, 'xcelsior_gpu_hour', 1, %s, %s, %s, %s, %s)""",
            (
                f"{customer}-{label}",
                customer,
                f"{customer}-{label}",
                status,
                created,
                updated,
                sent,
            ),
        )
        conn.commit()


def _left(customer: str) -> set[str]:
    with _get_pg_pool().connection() as conn:
        rows = conn.execute(
            "SELECT event_id FROM stripe_meter_event_outbox WHERE customer_id = %s", (customer,)
        ).fetchall()
        conn.rollback()
    prefix = f"{customer}-"
    return {(r["event_id"] if isinstance(r, dict) else r[0])[len(prefix) :] for r in rows}


def test_expired_skipped_and_sent_rows_go_and_every_other_row_stays(customer):
    now = time.time()
    skipped_old = now - (SKIPPED_RETENTION_DAYS + 1) * DAY
    sent_old = now - (SENT_RETENTION_DAYS + 1) * DAY
    for n in range(3):
        _row(
            customer, f"skipped-old-{n}", status="skipped", created=skipped_old, updated=skipped_old
        )
    _row(customer, "sent-old", status="sent", created=sent_old, updated=sent_old, sent=sent_old)
    # Kept: skipped too recently, sent too recently, created long ago but
    # skipped only lately, and a pending row older than either limit.
    recent = now - (SKIPPED_RETENTION_DAYS - 1) * DAY
    _row(customer, "skipped-recent", status="skipped", created=recent, updated=recent)
    sent_recent = now - (SENT_RETENTION_DAYS - 1) * DAY
    _row(
        customer,
        "sent-recent",
        status="sent",
        created=sent_recent,
        updated=sent_recent,
        sent=sent_recent,
    )
    _row(customer, "skipped-lately", status="skipped", created=sent_old, updated=now - 10 * DAY)
    _row(customer, "pending-ancient", status="pending", created=sent_old, updated=sent_old)

    deleted = prune_meter_outbox(now=now, batch=2)

    assert deleted >= 4
    assert _left(customer) == {"skipped-recent", "sent-recent", "skipped-lately", "pending-ancient"}


def test_a_run_stops_after_its_batch_budget(customer):
    now = time.time()
    old = now - (SKIPPED_RETENTION_DAYS + 1) * DAY
    for n in range(5):
        _row(customer, f"skipped-old-{n}", status="skipped", created=old, updated=old)

    deleted = prune_meter_outbox(now=now, batch=2, max_batches=1)

    # Other tests' expired rows may share the batch, so between 0 and 2 of
    # these go, never all of them: the run is bounded.
    assert deleted <= 2
    assert 3 <= len(_left(customer)) <= 5


def test_the_retention_job_runs_daily_under_the_billing_role():
    source = inspect.getsource(bg_worker.main)
    assert (
        'register_task("stripe_meter_outbox_retention", _stripe_meter_outbox_retention, 86_400)'
        in source
    )
    assert TASK_SERVICES["stripe_meter_outbox_retention"] == "billing"
