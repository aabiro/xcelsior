"""Who hears about a rental: the host whose GPU it runs on, and the renter.

**The host.** A host that also works on its own machine had no way to know a
customer's instance had started on its GPU, and a process of its own on that
GPU during a rental is an SLA breach with a reputation penalty
(`_record_rental_intrusions` in control_plane/physical_inventory.py). Now the
host's account gets a notice when a rental starts on one of its GPUs and another
when it ends: the dashboard bell, and a web push to every browser or desktop app
where it allowed notifications. The platform operator's own hosts (hosts of an
admin account) also message the operator's Telegram chat, the channel the
operator already reads on a phone. On the machine itself, `install.sh --beacon`
adds the terminal line and desktop pop-up.

**The renter.** The dashboard's job notices looked the renter up by the job's
``owner_email``, a key no job has carried since accounts were keyed by user id,
so no renter got one. They are read from the job's owner now, only for the
changes a renter acts on (running, completed, failed), and once per
event however many API workers hear it.

**The renter, when the machine fails.** A rental its machine ended mid-run
(``billing/host_failures.py``) used to reach the renter as "Instance … has
failed" and one line in the instance log. The renter now also gets a notice,
the bell and a web push, once per failed attempt, that says why it ended, that
the time after the machine's last heartbeat is not billed, the credit, and
what happens next: a new rental already starting on another GPU of the same
model (when they chose that at launch), or how long they have to relaunch at
the front of the line.

Nothing here ever fails the report or event that triggered it.
"""

from __future__ import annotations

import html
import logging
import threading
from collections.abc import Callable, Mapping
from typing import Any

log = logging.getLogger("xcelsior.rental_notices")

#: The bell shows ``host`` notices with the host icon and links them to the host.
HOST_NOTICE_TYPE = "host"
#: With the attempt id, how a second call finds the first notice for a rental.
HOST_ENTITY = "host_rental"
STARTED = "rental_started"
ENDED = "rental_ended"

#: The worker's terminal reports (control_plane/attempts.py `_TERMINAL`).
_ENDED_STATUSES = frozenset({"succeeded", "failed", "stopped"})

#: Job events a renter hears about, and for ``job_status`` the statuses.
RENTER_EVENTS = frozenset({"job_status", "job_completed", "job_failed"})
RENTER_STATUSES = frozenset({"running", "completed", "failed"})


def _row(row: Any, key: str, index: int) -> Any:
    return row[key] if isinstance(row, Mapping) else row[index]


def account_of(owner: Any, team_id: Any = "") -> dict | None:
    """The account a job or plan is filed under, else its team's owner.

    A job's owner is a customer id, a user id, or (for older accounts) an email.
    A team's own billing customer has no account of its own, so it is the team
    owner's.
    """
    from db import UserStore

    ident = str(owner or "").strip()
    if ident:
        user = (
            UserStore.get_user_by_customer_id(ident)
            or UserStore.get_user_by_id(ident)
            or (UserStore.get_user(ident) if "@" in ident else None)
        )
        if user and user.get("email"):
            return user
    team = str(team_id or "").strip()
    if team:
        owner_email = str((UserStore.get_team(team) or {}).get("owner_email") or "").strip()
        if owner_email:
            return UserStore.get_user(owner_email)
    return None


def _wants_notices(user: Mapping[str, Any]) -> bool:
    enabled = user.get("notifications_enabled")
    return enabled is None or bool(enabled)


def _gpu_name(model: str) -> str:
    name = str(model or "").strip()
    for prefix in ("NVIDIA ", "GeForce "):
        name = name.removeprefix(prefix)
    return name


def which_gpus(gpus: list[tuple[int | None, str]]) -> str:
    """[(0, "NVIDIA GeForce RTX 3060")] → "GPU 0 (RTX 3060)"; two → "GPUs 0 and 1 (RTX 3090)"."""
    known = [(index, _gpu_name(model)) for index, model in gpus if index is not None]
    if not known:
        return "a GPU"
    names = ", ".join(dict.fromkeys(name for _, name in known if name))
    suffix = f" ({names})" if names else ""
    if len(known) == 1:
        return f"GPU {known[0][0]}{suffix}"
    indexes = [str(index) for index, _ in known]
    return f"GPUs {', '.join(indexes[:-1])} and {indexes[-1]}{suffix}"


def host_notice_text(
    kind: str, host_id: str, gpus: list[tuple[int | None, str]]
) -> tuple[str, str]:
    what = f"{which_gpus(gpus)} on {host_id}"
    if kind == STARTED:
        return (
            f"Rented now: {what}",
            "A customer's instance started on it. Until it ends, don't run your own GPU work "
            "there: a process of yours on a rented GPU counts as a breach against this host.",
        )
    return (f"Free again: {what}", "The rental ended, so the GPU is yours to use again.")


def _start(target: Callable[..., Any], *args: Any) -> None:
    threading.Thread(target=target, args=args, name="rental-notice", daemon=True).start()


def tell_host_later(job_id: str, attempt_id: str, host_id: str, status: str) -> None:
    """Tell the host about a rental's start or end, off the worker's request path."""
    if status == "running" or status in _ENDED_STATUSES:
        _start(tell_host, job_id, attempt_id, host_id, status)


def tell_host(job_id: str, attempt_id: str, host_id: str, status: str) -> str:
    """Notify the host's owner that a rental started or ended. Never raises.

    Returns the new notice's id, or ``""`` when none was created: the status is
    neither a start nor an end, the host has no owner account or turned notices
    off, the host's owner rented it, or this rental already has this notice. An
    end is told only after its start was.
    """
    try:
        return _tell_host(job_id, attempt_id, host_id, status)
    except Exception:
        log.warning("rental notice for attempt %s was not sent", attempt_id, exc_info=True)
        return ""


def _rental_facts(job_id: str, attempt_id: str, host_id: str) -> dict | None:
    from control_plane.db import run_transaction

    def read(conn):
        return conn.execute(
            """
            SELECT j.owner_id, j.team_id, h.owner_user_id, d.device_index, d.model
              FROM jobs j
              JOIN hosts h ON h.host_id = %(host_id)s
              LEFT JOIN gpu_device_allocations a
                     ON a.attempt_id::text = %(attempt_id)s AND a.job_id = j.job_id
              LEFT JOIN host_gpu_devices d ON d.gpu_device_id = a.gpu_device_id
             WHERE j.job_id = %(job_id)s
             ORDER BY d.device_index NULLS LAST
            """,
            {"job_id": job_id, "attempt_id": str(attempt_id), "host_id": host_id},
        ).fetchall()

    rows = run_transaction(read, what="rental_notice_facts")
    if not rows:
        return None
    first = rows[0]
    return {
        "job_owner": _row(first, "owner_id", 0),
        "team_id": _row(first, "team_id", 1),
        "host_owner": _row(first, "owner_user_id", 2),
        "gpus": [
            (_row(r, "device_index", 3), str(_row(r, "model", 4) or ""))
            for r in rows
            if _row(r, "device_index", 3) is not None
        ],
    }


def _tell_host(job_id: str, attempt_id: str, host_id: str, status: str) -> str:
    if status == "running":
        kind = STARTED
    elif status in _ENDED_STATUSES:
        kind = ENDED
    else:
        return ""
    facts = _rental_facts(job_id, attempt_id, host_id)
    if facts is None or not facts["host_owner"]:
        return ""
    from db import NotificationStore, UserStore, auth_transaction

    host_owner = UserStore.get_user_by_id(str(facts["host_owner"]))
    if not host_owner or not host_owner.get("email") or not _wants_notices(host_owner):
        return ""
    renter = account_of(facts["job_owner"], facts["team_id"])
    if renter and renter.get("user_id") == host_owner.get("user_id"):
        return ""  # the host's owner rented its own GPU and knows
    title, body = host_notice_text(kind, host_id, facts["gpus"])
    # Serialized per rental, so two API workers cannot both find no notice.
    with auth_transaction(f"host-rental-notice:{attempt_id}") as conn:
        told = {
            _row(r, "kind", 0)
            for r in conn.execute(
                "SELECT data->>'kind' AS kind FROM notifications"
                " WHERE entity_type = %s AND entity_id = %s",
                (HOST_ENTITY, str(attempt_id)),
            ).fetchall()
        }
        if kind in told or (kind == ENDED and STARTED not in told):
            return ""
        notice_id = NotificationStore.create(
            str(host_owner["email"]),
            HOST_NOTICE_TYPE,
            title,
            body,
            {
                "kind": kind,
                "host_id": host_id,
                "attempt_id": str(attempt_id),
                "gpus": [index for index, _ in facts["gpus"]],
            },
            action_url=f"/dashboard/hosts/{host_id}",
            entity_type=HOST_ENTITY,
            entity_id=str(attempt_id),
            priority=1 if kind == STARTED else 0,
            conn=conn,
        )
    if notice_id:
        NotificationStore.deliver(notice_id)
        if host_owner.get("role") == "admin" or host_owner.get("is_admin"):
            _telegram(title, body)
    return notice_id


def _telegram(title: str, body: str) -> None:
    from scheduler import send_telegram

    send_telegram(f"<b>{html.escape(title)}</b>\n{html.escape(body)}")


def tell_renter(
    event_type: str,
    data: Mapping[str, Any],
    notification: Mapping[str, Any],
    *,
    cursor: str | None = None,
) -> str:
    """Give the job's renter ``notification``. Returns the renter's email, or ``""``.

    ``cursor`` names the outbox event: every API worker hears it, and only the
    first creates the notice. Never raises.
    """
    try:
        return _tell_renter(event_type, data, notification, cursor=cursor)
    except Exception:
        log.warning("renter notice for %s was not sent", data.get("job_id"), exc_info=True)
        return ""


def _tell_renter(
    event_type: str,
    data: Mapping[str, Any],
    notification: Mapping[str, Any],
    *,
    cursor: str | None,
) -> str:
    if event_type not in RENTER_EVENTS:
        return ""
    if event_type == "job_status" and data.get("status") not in RENTER_STATUSES:
        return ""
    job_id = str(data.get("job_id") or "")
    if not job_id:
        return ""
    from scheduler import get_job

    job = get_job(job_id)
    if not job:
        return ""
    renter = account_of(job.get("owner_id") or job.get("owner"), job.get("team_id"))
    if not renter or not _wants_notices(renter):
        return ""
    email = str(renter["email"])
    from db import NotificationStore, auth_transaction

    fields = dict(notification)
    if cursor is None:
        NotificationStore.create(email, **fields)
        return email
    fields["data"] = {**dict(fields.get("data") or {}), "event_cursor": cursor}
    with auth_transaction(f"renter-notice:{cursor}") as conn:
        if conn.execute(
            "SELECT 1 FROM notifications WHERE entity_type = %s AND entity_id = %s"
            " AND data->>'event_cursor' = %s LIMIT 1",
            (fields.get("entity_type", ""), fields.get("entity_id", ""), cursor),
        ).fetchone():
            return email
        notice_id = NotificationStore.create(email, **fields, conn=conn)
    if notice_id:
        NotificationStore.deliver(notice_id)
    return email


#: ``data.kind`` of the renter's notice for a rental its machine ended.
HOST_FAILURE_KIND = "host_failure"


def host_failure_notice_text(record: Mapping[str, Any]) -> tuple[str, str]:
    """The title and body of the renter's notice for a presented ``host_failure`` record."""
    from host_failures import OFFERED, STARTED, STARTING

    state = (record.get("relaunch") or {}).get("state")
    gpu = _gpu_name(str(record.get("gpu_model") or "")) or "GPU"
    if state in (STARTED, STARTING):
        title = f"Your rental's machine failed: a new {gpu} rental is starting"
    elif state == OFFERED:
        title = "Your rental's machine failed: relaunch at the front of the line"
    else:
        title = "Your rental's machine failed"
    return title, str(record.get("message") or "")


def tell_renter_of_host_failure(job_id: str) -> str:
    """Tell the renter a rental ended because its machine failed. Never raises.

    Read from the failed job's ``host_failure`` record once its remedy (and an
    opted-in relaunch) ran. Returns the notice's id, or ``""`` when there is no
    record, no account to tell, notices are off, or this attempt was told.
    """
    try:
        return _tell_renter_of_host_failure(job_id)
    except Exception:
        log.warning("host failure notice for %s was not sent", job_id, exc_info=True)
        return ""


def _tell_renter_of_host_failure(job_id: str) -> str:
    from host_failures import STARTED, STARTING, present
    from scheduler import get_job

    job = get_job(job_id)
    record = present(job.get("host_failure")) if job else None
    if not job or not record:
        return ""
    renter = account_of(job.get("owner_id") or job.get("owner"), job.get("team_id"))
    if not renter or not _wants_notices(renter):
        return ""
    attempt_id = str(record.get("attempt_id") or "")
    relaunch = record.get("relaunch") or {}
    new_job = relaunch.get("job_id") if relaunch.get("state") in (STARTED, STARTING) else None
    title, body = host_failure_notice_text(record)
    from db import NotificationStore, auth_transaction

    with auth_transaction(f"renter-host-failure:{attempt_id}") as conn:
        if conn.execute(
            "SELECT 1 FROM notifications WHERE entity_type = 'job' AND entity_id = %s"
            " AND data->>'kind' = %s AND data->>'attempt_id' = %s LIMIT 1",
            (job_id, HOST_FAILURE_KIND, attempt_id),
        ).fetchone():
            return ""
        notice_id = NotificationStore.create(
            str(renter["email"]),
            "instance",
            title,
            body,
            {
                "kind": HOST_FAILURE_KIND,
                "job_id": job_id,
                "attempt_id": attempt_id,
                "cause": record.get("cause"),
                "relaunch": relaunch.get("state"),
                "relaunch_job_id": new_job,
            },
            action_url=f"/dashboard/instances/{new_job or job_id}",
            entity_type="job",
            entity_id=job_id,
            priority=1,
            conn=conn,
        )
    if notice_id:
        NotificationStore.deliver(notice_id)
    return notice_id
