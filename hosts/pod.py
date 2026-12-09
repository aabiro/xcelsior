"""The pod rack: a person's GPUs as one rack, what each is doing, and the owner's moves.

A host's GPUs are physical ``host_gpu_devices`` rows on the hosts a person
owns. The owner arranges the verified ones into up to eight bays
(``gpu_rack_bays``), can stop offering one (``gpu_rent_pauses``, which the
scheduler honours), and a renter can launch one exact card from the rack
(``jobs.pinned_gpu_device_id``, which the scheduler also honours).

Every figure here is read from what the worker reported and what the platform
recorded. Shapes match ``api/frontend/src/lib/profile-api.ts``.
"""

from __future__ import annotations

from typing import Any


def _connection() -> Any:
    from db import pg_connection

    return pg_connection()


# ── Launching one exact GPU ───────────────────────────────────────────


def pinned_device_problem(gpu_device_id: str, host_id: str) -> tuple[str | None, str]:
    """Why one GPU cannot be launched on its own, and the model its worker reported.

    Returns ``(None, model)`` for a schedulable physical card on ``host_id``,
    ``("not_found", "")`` for an id that is not one (another host's card, a
    retired card, a MIG slice, an unknown id), and ``("paused", model)`` when
    its owner stopped offering it. The scheduler checks the same facts again
    under its locks; this is the early, plain answer for the launch form.
    """
    from control_plane.scheduler.filters import PHYSICAL_GPU_UUID_PATTERN

    with _connection() as conn:
        row = conn.execute(
            """SELECT d.model,
                      EXISTS (SELECT 1 FROM gpu_rent_pauses p
                               WHERE p.gpu_device_id = d.gpu_device_id) AS paused
                 FROM host_gpu_devices d
                WHERE d.gpu_device_id = %s::uuid
                  AND d.host_id = %s
                  AND d.retired_at IS NULL
                  AND d.parent_gpu_device_id IS NULL
                  AND d.gpu_uuid ~ %s""",
            (gpu_device_id, host_id, PHYSICAL_GPU_UUID_PATTERN),
        ).fetchone()
    if row is None:
        return "not_found", ""
    model = str((row["model"] if isinstance(row, dict) else row[0]) or "")
    paused = bool(row["paused"] if isinstance(row, dict) else row[1])
    return ("paused" if paused else None), model
