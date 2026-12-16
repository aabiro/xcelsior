"""Automatic Resume, phase 1: what the agent reports and what the renter reads.

When a host shuts down, its agent saves a running GPU job to the host's disk and
stops the container; when the agent starts again it restores the job into a fresh
container on the same GPU. The attempt stays ``running`` throughout. The agent
reports what happened as the ``automatic_resume`` runtime metadata key of
``POST /agent/v2/attempts/status``, which is merged into ``jobs.payload`` (the
whole object each time) and is renter-visible there. It holds no secret. Its
pause windows are not the host's: the control plane times them itself, keeps
them on the attempt (``job_attempts.pause_windows``) and writes that list into
the stored report (:func:`record_pause_windows`).

This module is the one source for that report's vocabulary and limits, for the
renter's words about it, and for the outbox events a state change appends. The
billing arithmetic over its pause windows is
:func:`control_plane.attempt_billing.billable_attempt_seconds`.

A pause is never billed. It ends as a host failure, the way a host that stops
answering ends, when the machine is not back within its lease (the restart
window, :func:`restart_window_minutes`), when the run would be paused more
than :data:`MAX_PAUSE_WINDOWS` times (:func:`pause_limit_reached`), or when
the machine reports it could not continue the run (``restore_failed``). A run
is never started again from the beginning in the same attempt.
"""

from __future__ import annotations

import math
import uuid
from typing import Any

#: Why a job is or is not protected. The agent reports the code (its own copy is
#: ``criu_hosts.RESUME_REASONS``; a test holds the two equal).
REASONS = frozenset(
    {
        "protected",
        "off",
        "no_checkpoint_stack",
        "interactive",
        "gpu_count",
        "gpu_not_cdi",
        "runtime",
        "launch_shape",
        "no_holder",
        "cuda_processes",
        "unsupported_memory",
        "checkpoint_failed",
        "restore_failed",
        "no_key",
    }
)

#: Where the job is in the pause/restore cycle.
STATES = frozenset({"running", "paused", "resumed", "restore_failed"})

#: Most pause windows one report may carry, and the pause limit: a run that
#: would be paused once more ends as a host failure.
MAX_PAUSE_WINDOWS = 50

#: ``job_attempts.failure_code`` of a run that reached the pause limit.
PAUSE_LIMIT_FAILURE_CODE = "automatic_resume_pause_limit"
#: ``job_attempts.failure_code`` of a run its machine could not continue after
#: a restart (a failed restore, or a save that stopped the job and failed).
RESTORE_FAILED_FAILURE_CODE = "automatic_resume_restore_failed"

_FIELDS = frozenset({"attempt_id", "protected", "reason", "state", "pause_windows"})

#: The outbox event a change into each state appends (``running`` appends none).
EVENT_TYPES: dict[str, str] = {
    "paused": "job.v1.automatic_resume_paused",
    "resumed": "job.v1.automatic_resume_resumed",
    "restore_failed": "job.v1.automatic_resume_failed",
}

#: The line written to the renter's instance log on a change into each state,
#: with its log level.
RENTER_LOG_LINES: dict[str, tuple[str, str]] = {
    "paused": ("info", "This machine is restarting. Your job was saved and will continue here."),
    "resumed": ("info", "Your job continued from where it stopped."),
    "restore_failed": (
        "warning",
        "This machine could not continue your run after it restarted, so the run ended as a "
        "host failure. The time after the restart was not billed.",
    ),
}

#: The renter's log line when a run reaches the pause limit.
PAUSE_LIMIT_LOG_LINE: tuple[str, str] = (
    "warning",
    "This machine restarted more often than Automatic Resume allows, so the run on it ended "
    "as a host failure. The pauses were not billed.",
)

#: What the renter reads about protection, one sentence per reason.
PROTECTION_MESSAGES: dict[str, str] = {
    # {minutes} is the restart window (restart_window_minutes), filled in by
    # resume_protection and by the dashboard from the same response.
    "protected": (
        "Automatic Resume is on: if this machine restarts, your job continues from where it "
        "stopped, and the pause is not billed. If the machine is not back within {minutes} "
        "minutes, the run ends as a host failure."
    ),
    "off": "Automatic Resume is not on for this machine.",
    "no_checkpoint_stack": "This machine cannot save running jobs yet, so Automatic Resume is off.",
    "interactive": "Interactive instances are not protected by Automatic Resume yet.",
    "gpu_count": "Automatic Resume protects jobs that use exactly one GPU.",
    "gpu_not_cdi": "This machine connects its GPU in a way that cannot be saved yet.",
    "runtime": "This job runs in a sandbox that Automatic Resume cannot save yet.",
    "launch_shape": "This job's start command is not one Automatic Resume can save yet.",
    "no_holder": "This machine could not prepare Automatic Resume for this job.",
    "cuda_processes": "More than one process uses the GPU, so this job cannot be saved.",
    "unsupported_memory": "This job uses GPU memory that cannot be saved (unified memory).",
    "checkpoint_failed": "This machine could not save your job the last time it tried.",
    "restore_failed": (
        "This machine could not continue your run after it restarted, so the run ended as a "
        "host failure. The time after the restart was not billed."
    ),
    "no_key": "The key that locks your saved job was not available, so it could not be saved.",
}


def canonical_attempt_id(value: Any) -> str:
    """The attempt id as PostgreSQL prints a UUID, or the string unchanged."""
    text = str(value)
    try:
        return str(uuid.UUID(text))
    except ValueError:
        return text


def _epoch(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def validate_automatic_resume(value: Any, *, attempt_id: str | None) -> dict[str, Any]:
    """Return the report normalized, or raise ``ValueError`` saying what is wrong.

    ``attempt_id``, when given, is the reporting attempt; the report must name
    it. Each pause window is ``[start, end]`` in epoch seconds: ``start`` finite
    and above zero, ``end`` null (still paused) or at least ``start``. At most
    one window may be open, and only the last.
    """
    if not isinstance(value, dict):
        raise ValueError("automatic_resume must be an object")
    if set(value) != _FIELDS:
        raise ValueError("automatic_resume must have exactly " + ", ".join(sorted(_FIELDS)))
    reported = value["attempt_id"]
    if not isinstance(reported, str) or not reported or len(reported) > 64:
        raise ValueError("automatic_resume.attempt_id must be the attempt id")
    if attempt_id is not None and canonical_attempt_id(reported) != canonical_attempt_id(
        attempt_id
    ):
        raise ValueError("automatic_resume.attempt_id is not the reporting attempt")
    if type(value["protected"]) is not bool:
        raise ValueError("automatic_resume.protected must be true or false")
    if value["reason"] not in REASONS:
        raise ValueError("automatic_resume.reason is not a known reason")
    if value["state"] not in STATES:
        raise ValueError("automatic_resume.state is not a known state")
    return {
        "attempt_id": canonical_attempt_id(reported) if attempt_id is not None else reported,
        "protected": value["protected"],
        "reason": value["reason"],
        "state": value["state"],
        "pause_windows": _pause_windows(value["pause_windows"]),
    }


def restart_window_minutes() -> int:
    """Whole minutes a protected machine has to come back before its run ends.

    The run's lease: the agent renews it as it finishes saving the job, and a
    lease not renewed by then ends the run as a host failure. Rounded down, so
    the renter is never promised more than the lease gives.
    """
    from control_plane.scheduler.config import lease_renewal_ttl_sec

    return max(1, lease_renewal_ttl_sec() // 60)


def _pause_windows(
    windows: Any, *, limit: int | None = MAX_PAUSE_WINDOWS
) -> list[list[float | None]]:
    """``windows`` normalized, or ``ValueError`` saying which rule it breaks."""
    if not isinstance(windows, (list, tuple)) or (limit is not None and len(windows) > limit):
        raise ValueError(f"automatic_resume.pause_windows must be at most {MAX_PAUSE_WINDOWS}")
    normalized: list[list[float | None]] = []
    for index, window in enumerate(windows):
        if not isinstance(window, (list, tuple)) or len(window) != 2:
            raise ValueError("each pause window must be [start, end]")
        start = _epoch(window[0])
        if start is None or start <= 0:
            raise ValueError("a pause window must start at a finite time above zero")
        if window[1] is None:
            if index != len(windows) - 1:
                raise ValueError("only the last pause window may still be open")
            normalized.append([start, None])
            continue
        end = _epoch(window[1])
        if end is None or end < start:
            raise ValueError("a pause window must end at or after its start")
        normalized.append([start, end])
    return normalized


def stored_pause_windows(value: Any) -> list[list[float | None]]:
    """An attempt's ``job_attempts.pause_windows``, or none when it is unset or malformed.

    Only the control plane writes that column, so a malformed value is a bug;
    taking nothing out bills the time rather than guessing at a pause. The
    report's length limit does not apply: suspend windows have none.
    """
    if value is None:
        return []
    try:
        return _pause_windows(value, limit=None)
    except ValueError:
        return []


def record_pause_windows(stored: Any, reported: Any, now: float) -> list[list[float | None]]:
    """The attempt's pause windows after a report, timed by the control plane.

    From the host's report only one fact is taken: whether its job is paused
    now, which is whether the report's last window is open. A window opens at
    ``now`` (the control plane's clock) when a report first shows the job
    paused, and closes at ``now`` when one first shows it running again. The
    host's own times are never used, so it cannot remove, move or backdate a
    window. A backdated pause would reach into time a wallet slice already
    charged, leave the charges above the meter, and settlement would refuse
    the job. The agent reports the pause before it freezes the job and the
    return after the job runs again, so the control plane's window covers the
    real pause. A pause past the limit is never opened here, because it is
    never allowed: the caller checks :func:`pause_limit_reached` first and
    ends the run as a host failure instead.
    """
    windows = stored_pause_windows(stored)
    host_paused = bool(reported) and reported[-1][1] is None
    paused = bool(windows) and windows[-1][1] is None
    if host_paused and not paused and len(windows) < MAX_PAUSE_WINDOWS:
        windows.append([now, None])
    elif paused and not host_paused:
        opened = windows[-1][0] or now  # a start is always set; the "or" is for the checker
        windows[-1] = [opened, max(now, opened)]
    return windows


def pause_limit_reached(stored: Any, reported: Any) -> bool:
    """True when a report pauses a run that has already been paused the most times allowed.

    Such a run ends as a host failure (``PAUSE_LIMIT_FAILURE_CODE``) rather
    than being paused again; no pause is ever billed.
    """
    windows = stored_pause_windows(stored)
    host_paused = bool(reported) and reported[-1][1] is None
    paused = bool(windows) and windows[-1][1] is None
    return host_paused and not paused and len(windows) >= MAX_PAUSE_WINDOWS


def report_for_attempt(value: Any, attempt_id: Any) -> dict[str, Any] | None:
    """The stored report when it is well formed and belongs to ``attempt_id``."""
    if attempt_id is None:
        return None
    try:
        return validate_automatic_resume(value, attempt_id=str(attempt_id))
    except ValueError:
        return None


def resume_protection(report: dict[str, Any] | None) -> dict[str, Any]:
    """``{protected, reason, message}`` for the instance response.

    A protected run also carries ``restart_window_minutes``, the number its
    message names, so the dashboard says the same in each language.
    """
    if report is None:
        return {"protected": False, "reason": "off", "message": PROTECTION_MESSAGES["off"]}
    reason = str(report["reason"])
    protection: dict[str, Any] = {
        "protected": bool(report["protected"]),
        "reason": reason,
        "message": PROTECTION_MESSAGES[reason],
    }
    if reason == "protected":
        minutes = restart_window_minutes()
        protection["message"] = protection["message"].replace("{minutes}", str(minutes))
        protection["restart_window_minutes"] = minutes
    return protection
