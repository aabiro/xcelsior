"""Tell a plan's owner that it is waiting for their approval.

An agent prepared a launch plan that needed a person, and the person never saw
it: the only way to it was the link the agent put in its chat, and the plan
expired while nobody was looking. Every surface that creates a plan needing a
person calls :func:`ask_owner` once the plan is saved.

What reaches the person is a `NotificationStore` notice: the dashboard's
notification bell and notifications page, and a web push to every browser or
desktop app where they allowed notifications. The notice says what the plan is
for and how much it may spend, links to the plan's page, and carries the
``plan_id`` in its data.

A plan gets at most one notice, whoever calls this and however often. A notice
that cannot be sent is logged and dropped: it never fails the plan it is about.
"""

from __future__ import annotations

import datetime as _dt
import logging
import threading
from collections.abc import Mapping
from typing import Any

from control_plane.launch import spend_cap
from control_plane.launch.plan_summary import approval_url, display_name, plan_spend_cap

log = logging.getLogger("xcelsior.launch.approval_notice")

#: The notice's ``type`` and the entity it is about, which is also how a second
#: call finds the first notice for the same plan.
NOTICE_TYPE = "approval_needed"
ENTITY_TYPE = "action_plan"
# High, not critical: it needs an answer before the plan expires.
_PRIORITY = 1


def ask_owner(plan: Mapping[str, Any]) -> str:
    """Notify the owner that ``plan`` needs their approval. Never raises.

    Does nothing for a plan that approves itself (a spend envelope) or needs no
    approval, for a plan already decided, and for a plan that already has its
    notice. Returns the new notice's id, or ``""`` when none was created.
    """
    try:
        return _ask_owner(plan)
    except Exception:
        log.warning("approval notice for plan %s was not sent", plan.get("plan_id"), exc_info=True)
        return ""


def _ask_owner(plan: Mapping[str, Any]) -> str:
    if plan.get("approval_mode") != "human":
        return ""
    if plan.get("status") not in ("quoted", "awaiting_approval"):
        return ""
    plan_id = str(plan["plan_id"])
    email = _owner_email(plan)
    if not email:
        log.info("approval notice for plan %s has no owner account to reach", plan_id)
        return ""
    title, body = notice_text(plan)
    from db import NotificationStore, auth_transaction

    # Serialized per plan, so two callers cannot both find no notice and both
    # write one.
    with auth_transaction(f"approval-notice:{plan_id}") as conn:
        if conn.execute(
            "SELECT 1 FROM notifications WHERE entity_type = %s AND entity_id = %s LIMIT 1",
            (ENTITY_TYPE, plan_id),
        ).fetchone():
            return ""
        notice_id = NotificationStore.create(
            email,
            NOTICE_TYPE,
            title,
            body,
            _notice_data(plan),
            action_url=approval_url(plan_id),
            entity_type=ENTITY_TYPE,
            entity_id=plan_id,
            priority=_PRIORITY,
            conn=conn,
        )
    if notice_id:
        _deliver_later(notice_id)
    return notice_id


def _deliver_later(notice_id: str) -> None:
    """Push the committed notice off the request path; a slow push service must
    not hold up the agent that is waiting for its plan."""
    from db import NotificationStore

    threading.Thread(
        target=NotificationStore.deliver,
        args=(notice_id,),
        name="approval-notice-push",
        daemon=True,
    ).start()


def _owner_email(plan: Mapping[str, Any]) -> str:
    """The account that owns the plan's workspace, else the team's owner.

    A workspace is filed under a customer id, a user id, or (for older
    accounts) an email. A team's own billing customer has no account of its
    own, so its plans go to the team's owner.
    """
    from db import UserStore

    for ident in dict.fromkeys(
        str(plan.get(key) or "").strip() for key in ("tenant_id", "principal_id")
    ):
        if not ident:
            continue
        user = (
            UserStore.get_user_by_customer_id(ident)
            or UserStore.get_user_by_id(ident)
            or (UserStore.get_user(ident) if "@" in ident else None)
        )
        email = str((user or {}).get("email") or "").strip()
        if email:
            return email
    team_id = str(plan.get("team_id") or "").strip()
    if team_id:
        team = UserStore.get_team(team_id) or {}
        return str(team.get("owner_email") or "").strip()
    return ""


def _cad(micros: int) -> str:
    """CA$, with up to four places below a dollar: 13_300 → "CA$0.0133", 300_000 → "CA$0.30"."""
    dollars = int(micros) / 1_000_000
    if 0 < dollars < 1:
        figure = f"{dollars:.4f}"
        while figure.endswith("0") and len(figure.split(".")[1]) > 2:
            figure = figure[:-1]
        return f"CA${figure}"
    return f"CA${dollars:,.2f}"


def _about(minutes: float) -> str:
    """10 → "10 minutes", 60 → "1 hour", 90 → "1.5 hours", 4320 → "3 days"."""
    if minutes < 59.5:
        whole = max(1, round(minutes))
        return f"{whole} minute" if whole == 1 else f"{whole} minutes"
    hours = minutes / 60
    if hours < 47.5:
        figure = f"{hours:.1f}".removesuffix(".0")
        return f"{figure} hour" if figure == "1" else f"{figure} hours"
    figure = f"{hours / 24:.1f}".removesuffix(".0")
    return f"{figure} day" if figure == "1" else f"{figure} days"


def notice_text(plan: Mapping[str, Any], *, now: _dt.datetime | None = None) -> tuple[str, str]:
    """The notice's title (what, and how much) and body (by when)."""
    action_type = str(plan.get("action_type") or "")
    name = display_name(action_type, plan.get("canonical_args"))
    amount = int(plan.get("estimate_micros") or 0)
    if action_type == "create_instance":
        cap = plan_spend_cap(plan)
        if cap:
            runway = cap.get("runway_minutes")
            about = f" (about {_about(runway)})" if runway else ""
            title = f"Approve launch: {name}, limit {_cad(cap['max_spend_micros'])}{about}"
        else:
            # Without a limit the estimate is one hour of use, not a ceiling.
            title = f"Approve launch: {name}, {_cad(amount)}/hr, no spending limit"
    elif action_type == spend_cap.EXTEND_ACTION:
        title = f"Approve more budget: {name}, add {_cad(amount)} to its limit"
    elif action_type == "create_image_sweep":
        cap = plan_spend_cap(plan)
        if cap:
            title = (
                f"Approve sweep: {name}, limit {_cad(cap['max_spend_micros'])} per instance, "
                f"up to {_cad(cap['total_max_spend_micros'])} in all"
            )
        else:
            title = f"Approve sweep: {name}, {_cad(amount)} for the first hour, no spending limit"
    elif action_type == "run_pipeline":
        title = f"Approve pipeline: {name}, up to {_cad(amount)}"
    elif action_type == "run_serverless_job":
        title = f"Approve serverless job: {name}, up to {_cad(amount)}"
    elif action_type == "create_serverless_endpoint":
        # One hour at its most workers: a rate, not a total.
        title = f"Approve serverless endpoint: {name}, up to {_cad(amount)}/hr"
    elif action_type == "configure_auto_topup":
        title = f"Approve automatic top-up: {_cad(amount)} per charge"
    else:
        title = f"Approve plan: {name}, {_cad(amount)}"

    body = (
        "Open this plan on Xcelsior and enter your launch passphrase to start it. Never send it in chat."
        if plan.get("passphrase_required")
        else "Your agent prepared this plan and cannot approve it. Open it to review and approve."
    )
    expires_at = plan.get("expires_at")
    if isinstance(expires_at, _dt.datetime):
        now = now or _dt.datetime.now(_dt.timezone.utc)
        left = (expires_at - now).total_seconds() / 60
        if left > 0 and plan.get("passphrase_required"):
            body += f" This plan expires in about {_about(left)}."
        elif left > 0:
            body = (
                "Your agent prepared this plan and cannot approve it. It expires in about "
                f"{_about(left)}; open it to review and approve."
            )
    return title, body


def _notice_data(plan: Mapping[str, Any]) -> dict[str, Any]:
    action_type = str(plan.get("action_type") or "")
    canonical = plan.get("canonical_args")
    args = canonical if isinstance(canonical, Mapping) else {}
    data: dict[str, Any] = {
        "plan_id": str(plan["plan_id"]),
        "action_type": action_type,
        "estimate_micros": int(plan.get("estimate_micros") or 0),
        "approval_url": approval_url(str(plan["plan_id"])),
    }
    expires_at = plan.get("expires_at")
    if isinstance(expires_at, _dt.datetime):
        data["expires_at"] = expires_at.isoformat()
    cap = plan_spend_cap(plan)
    if cap:
        data["max_spend_micros"] = cap["max_spend_micros"]
        data["runway_minutes"] = cap["runway_minutes"]
    if action_type == spend_cap.EXTEND_ACTION and isinstance(args.get("job_id"), str):
        data["job_id"] = args["job_id"]
    return data
