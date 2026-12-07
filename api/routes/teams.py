"""Routes: teams."""

import threading as _threading
import time
import uuid

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from routes._deps import (
    _canonical_owner_id,
    _require_user_grant,
    broadcast_sse,
    log,
)
from scheduler import (
    ALERT_CONFIG,
    log,
)
from db import UserStore

router = APIRouter()


# ── Helper: _send_team_email ──


#: One warning per process for an unconfigured mailer — see below.
_MAILER_UNCONFIGURED_LOGGED = False


def greeting_name(user: dict | None) -> str:
    """The account's name for a greeting, or "" when it has none.

    `user.get("name", fallback)` returned "" for accounts saved with an empty
    name, because the key exists. The emails then read "Hi ," and
    "Welcome to Xcelsior, !". Callers greet without a name when this is empty.
    """
    return str((user or {}).get("name") or "").strip()


def hi_line(name: str) -> str:
    return f"Hi {name}," if name else "Hi there,"


def _send_team_email(
    to_email: str,
    subject: str,
    body_text: str,
    cta_url: str | None = None,
    cta_label: str = "Go to Dashboard",
    *,
    require_delivery: bool = False,
):
    """Send a styled team notification email in a background thread. Best-effort.

    Matches the dark-theme style from frontend/src/emails/layout.tsx.
    """
    from scheduler import ALERT_CONFIG
    import smtplib
    from email.mime.multipart import MIMEMultipart
    from email.mime.text import MIMEText
    from synthetic_accounts import is_synthetic_address

    if is_synthetic_address(to_email):
        # The synthetic monitor's accounts (synthetic_accounts.py) never get
        # mail: the domain is reserved and nobody would read it.
        log.debug("not mailing synthetic address %s: %s", to_email, subject)
        return

    cfg = ALERT_CONFIG
    if not cfg.get("email_enabled") or not cfg.get("smtp_host"):
        if require_delivery:
            raise RuntimeError("Email delivery is not configured")
        # Was a bare `return`. An unconfigured mailer in production is a
        # misconfiguration, and returning silently meant a user got "check your
        # email" while nothing was attempted and nothing was logged at any level.
        # Once per process rather than per send, so it is a signal and not noise.
        global _MAILER_UNCONFIGURED_LOGGED
        if not _MAILER_UNCONFIGURED_LOGGED:
            _MAILER_UNCONFIGURED_LOGGED = True
            log.warning(
                "email is not configured (email_enabled=%s smtp_host=%r) — "
                "no mail will be sent, including address verification",
                cfg.get("email_enabled"),
                cfg.get("smtp_host"),
            )
        return

    # Build styled HTML matching the React email templates
    cta_html = ""
    if cta_url:
        cta_html = f"""
        <div style="text-align:center;margin:32px 0">
          <a href="{cta_url}" style="display:inline-block;background-color:#dc2626;color:#ffffff;padding:12px 32px;border-radius:8px;font-size:16px;font-weight:600;text-decoration:none">{cta_label}</a>
        </div>"""

    # Convert newlines in body to styled paragraphs
    paragraphs = "".join(
        f'<p style="color:#94a3b8;font-size:16px;line-height:1.6;margin:0 0 16px">{line}</p>'
        for line in body_text.strip().split("\n\n")
        if line.strip()
    )

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/></head>
<body style="background-color:#0f172a;color:#f8fafc;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;margin:0;padding:0">
<div style="max-width:600px;margin:0 auto;padding:40px 24px">
  <div style="margin-bottom:32px">
    <img src="https://xcelsior.ca/site-assets/assets/png/app-gradient-rounded-512.png" width="40" height="40" style="vertical-align:middle;border-radius:8px" alt=""/>
    <a href="https://xcelsior.ca" style="font-size:22px;font-weight:700;color:#f8fafc;text-decoration:none;vertical-align:middle;margin-left:12px">Xcelsior</a>
  </div>
  <h1 style="color:#f8fafc;font-size:24px;font-weight:700;line-height:1.3;margin:0 0 16px">{subject}</h1>
  {paragraphs}
  {cta_html}
  <hr style="border:none;border-top:1px solid #334155;margin:32px 0"/>
  <p style="color:#64748b;font-size:13px;line-height:1.5">
    Xcelsior Computing Inc. · Canada<br/>
    <a href="https://xcelsior.ca/privacy" style="color:#38bdf8;text-decoration:underline">Privacy Policy</a> ·
    <a href="https://xcelsior.ca/terms" style="color:#38bdf8;text-decoration:underline">Terms</a>
  </p>
</div>
</body></html>"""

    def _do_send():
        try:
            msg = MIMEMultipart("alternative")
            # No "[Xcelsior]" prefix: the sender name already says who it is from,
            # and the subject is also the email's heading.
            msg["Subject"] = subject
            msg["From"] = cfg["email_from"]
            msg["To"] = to_email
            if cfg.get("reply_to"):
                msg["Reply-To"] = cfg["reply_to"]
            # Plain text fallback
            msg.attach(MIMEText(body_text, "plain"))
            # Styled HTML
            msg.attach(MIMEText(html, "html"))
            with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"], timeout=10) as server:
                server.starttls()
                server.login(cfg["smtp_user"], cfg["smtp_pass"])
                server.send_message(msg)
            log.info("TEAM EMAIL SENT: %s -> %s", subject, to_email)
        except Exception as e:
            log.warning("TEAM EMAIL FAILED: %s -> %s | %s", subject, to_email, e)
            if require_delivery:
                raise

    import threading

    if require_delivery:
        _do_send()
    else:
        threading.Thread(target=_do_send, daemon=True).start()


# ── Model: CreateTeamRequest ──


class CreateTeamRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    plan: str = Field(default="free", pattern="^(free|pro|enterprise)$")


# ── Model: AddTeamMemberRequest ──


class AddTeamMemberRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)  # RFC 5321 max
    role: str = Field(default="member", pattern="^(admin|member|viewer)$")


# ── Model: UpdateTeamMemberRoleRequest ──


class UpdateTeamMemberRoleRequest(BaseModel):
    role: str = Field(pattern="^(admin|member|viewer)$")


class SetActiveTeamRequest(BaseModel):
    team_id: str | None = Field(default=None, max_length=64)


@router.post("/api/teams", tags=["Teams"])
def api_create_team(body: CreateTeamRequest, request: Request):
    """Create a new team/organization. Creator becomes team admin."""
    from routes._deps import _require_scope

    user = _require_user_grant(request, allow_api_key=True)
    _require_scope(user, "teams:write")

    team_id = f"team-{uuid.uuid4().hex[:8]}"
    max_members = {"free": 5, "pro": 25, "enterprise": 100}.get(body.plan, 5)
    billing_customer_id = _canonical_owner_id(user)

    team = {
        "team_id": team_id,
        "name": body.name,
        "owner_email": user["email"],
        "created_at": time.time(),
        "plan": body.plan,
        "max_members": max_members,
        "billing_customer_id": billing_customer_id,
    }

    UserStore.create_team(team)
    UserStore.update_user(user["email"], {"team_id": team_id})
    broadcast_sse("team_created", {"team_id": team_id, "name": body.name})

    return {"ok": True, "team_id": team_id, "name": body.name, "plan": body.plan}


@router.get("/api/teams/me", tags=["Teams"])
def api_my_teams(request: Request):
    """Get teams the current user belongs to."""
    user = _require_user_grant(request, allow_api_key=True)

    teams = UserStore.get_user_teams(user["email"])
    full_user = UserStore.get_user(user["email"]) or {}
    active_team_id = str(full_user.get("team_id") or "").strip() or None
    return {"ok": True, "teams": teams, "active_team_id": active_team_id}


@router.patch("/api/teams/active", tags=["Teams"])
def api_set_active_team(body: SetActiveTeamRequest, request: Request):
    """Set the caller's active team context (wallet, concurrency, job scope)."""
    user = _require_user_grant(request, allow_api_key=True)
    email = user["email"]
    requested = str(body.team_id or "").strip()

    if not requested:
        UserStore.update_user(email, {"team_id": None})
        return {"ok": True, "active_team_id": None, "message": "Switched to personal workspace"}

    member_of = {str(t.get("team_id") or "").strip() for t in UserStore.get_user_teams(email)}
    if requested not in member_of:
        raise HTTPException(403, "You are not a member of this team")

    UserStore.update_user(email, {"team_id": requested})
    team = UserStore.get_team(requested)
    return {
        "ok": True,
        "active_team_id": requested,
        "team_name": team.get("name") if team else requested,
        "message": f"Active team set to {team.get('name') if team else requested}",
    }


# ── Invite routes must be declared BEFORE /{team_id} to avoid being swallowed by the wildcard ──


@router.get("/api/teams/invite/{token}", tags=["Teams"])
def api_preview_team_invite(token: str, request: Request):
    """Describe a pending invitation. Joins nobody.

    This used to *accept* the invitation: if the invited address already had an
    account, a bare GET added them to the team and deleted the single-use
    token. Three things were wrong with that.

    **A GET must be safe.** Anything that fetches a URL now joins a team and
    burns the invite — a browser prefetch, a crawler, a Slack or iMessage link
    preview, an Outlook Safe Links or Proofpoint scanner. An invitation emailed
    to someone behind a corporate mail scanner was consumed before they ever
    opened it, and the page they eventually reached said "Invitation Not
    Found". That is the practical bug: invites failing for the people most
    likely to have a scanner in front of them.

    **It bypassed consent.** Nobody has to be signed in for this route, and the
    address added is the invite's, not the caller's. So whoever holds the link
    joins that person to the team without them acting at all.

    **It defeated the frontend's own flow.** `accept-invite/page.tsx` calls this
    on mount purely to render "You've been invited to <team> as <role>", shows
    "This invitation is for X, you're signed in as Y" when they differ, and
    accepts only when the user presses the button — which calls
    `POST .../accept`. That POST requires an interactive session and checks the
    invite belongs to the caller. The join had already happened on page load,
    so all of that was decoration.

    Acceptance lives on the POST, which was always the half that did it
    properly. This one reads.
    """
    invite = UserStore.get_team_invite(token)
    if not invite:
        raise HTTPException(404, "Invitation not found or expired")
    if time.time() > invite["expires_at"]:
        # Deleting an *expired* invite is still safe in the HTTP sense: it
        # cannot be accepted by anyone, so removing it changes no outcome.
        UserStore.delete_team_invite(token)
        raise HTTPException(410, "Invitation has expired")

    team = UserStore.get_team(invite["team_id"])
    if not team:
        raise HTTPException(404, "Team no longer exists")

    return {
        "ok": True,
        "pending": True,
        "team_name": team["name"],
        "email": invite["email"],
        "role": invite["role"],
        "token": token,
        # Lets the UI offer "Create Account & Join" rather than "Sign In"
        # without a second round trip. Existence only — no user detail.
        "account_exists": UserStore.get_user(invite["email"]) is not None,
    }


@router.post("/api/teams/invite/{token}/accept", tags=["Teams"])
def api_accept_invite_authenticated(token: str, request: Request):
    """Accept invite for a logged-in user (completes after registration or sign-in)."""
    user = _require_user_grant(request)
    invite = UserStore.get_team_invite(token)
    if not invite:
        raise HTTPException(404, "Invitation not found or expired")
    if invite["email"].lower() != user["email"].lower():
        raise HTTPException(403, "This invitation is for a different email address")
    if time.time() > invite["expires_at"]:
        UserStore.delete_team_invite(token)
        raise HTTPException(410, "Invitation has expired")
    team = UserStore.get_team(invite["team_id"])
    if not team:
        raise HTTPException(404, "Team no longer exists")
    ok = UserStore.add_team_member(invite["team_id"], user["email"], invite["role"])
    UserStore.delete_team_invite(token)
    if not ok:
        raise HTTPException(400, "Team is at member capacity")
    broadcast_sse("team_member_added", {"team_id": invite["team_id"], "email": invite["email"]})
    return {"ok": True, "accepted": True, "team_name": team["name"], "role": invite["role"]}


@router.get("/api/teams/{team_id}", tags=["Teams"])
def api_get_team(team_id: str, request: Request):
    """Get team details including members."""
    user = _require_user_grant(request, allow_api_key=True)

    team = UserStore.get_team(team_id)
    if not team:
        raise HTTPException(404, "Team not found")

    members = UserStore.list_team_members(team_id)
    # Verify the requester is a member
    if not any(m["email"] == user["email"] for m in members):
        raise HTTPException(403, "Not a member of this team")

    return {"ok": True, "team": team, "members": members}


@router.post("/api/teams/{team_id}/members", tags=["Teams"])
def api_add_team_member(team_id: str, body: AddTeamMemberRequest, request: Request):
    """Add a member to a team. Only team admins can add members."""
    user = _require_user_grant(request, allow_api_key=True)

    team = UserStore.get_team(team_id)
    if not team:
        raise HTTPException(404, "Team not found")

    # Check requester is admin
    members = UserStore.list_team_members(team_id)
    requester = next((m for m in members if m["email"] == user["email"]), None)
    if not requester or requester["role"] != "admin":
        raise HTTPException(403, "Only team admins can add members")

    member_email = body.email.strip().lower()

    # Check if user already exists
    target = UserStore.get_user(member_email)
    if target:
        # User exists — add directly
        ok = UserStore.add_team_member(team_id, member_email, body.role)
        if not ok:
            raise HTTPException(400, "Team is at member capacity")
        broadcast_sse("team_member_added", {"team_id": team_id, "email": member_email})
        _send_team_email(
            member_email,
            f"You've been added to team {team['name']}",
            f"You've been added to the team \"{team['name']}\" on Xcelsior as a {body.role}.\n\nYou can now collaborate with your team, share billing, and manage GPU instances together.",
            cta_url="https://xcelsior.ca/dashboard/settings",
            cta_label="View Your Team",
        )
        return {"ok": True, "message": f"{member_email} added to team as {body.role}"}

    # User doesn't exist yet — create a pending invite
    import secrets as _secrets

    token = _secrets.token_urlsafe(32)
    UserStore.create_team_invite(
        {
            "token": token,
            "team_id": team_id,
            "email": member_email,
            "role": body.role,
            "invited_by": user["email"],
            "created_at": time.time(),
            "expires_at": time.time() + 7 * 24 * 3600,  # 7 days
        }
    )
    invite_url = f"https://xcelsior.ca/accept-invite?token={token}"
    _send_team_email(
        member_email,
        f"You've been invited to join team {team['name']} on Xcelsior",
        f"{user.get('name', user['email'])} has invited you to join the team \"{team['name']}\" on Xcelsior as a {body.role}.\n\nClick the link below to create your account and join the team.",
        cta_url=invite_url,
        cta_label="Accept Invitation",
    )
    return {"ok": True, "message": f"Invitation sent to {member_email}", "invited": True}


@router.delete("/api/teams/{team_id}/members/{email}", tags=["Teams"])
def api_remove_team_member(team_id: str, email: str, request: Request):
    """Remove a member from a team. Admins can remove anyone; members can leave."""
    user = _require_user_grant(request, allow_api_key=True)

    team = UserStore.get_team(team_id)
    if not team:
        raise HTTPException(404, "Team not found")

    members = UserStore.list_team_members(team_id)
    requester = next((m for m in members if m["email"] == user["email"]), None)
    if not requester:
        raise HTTPException(403, "Not a member of this team")

    # Non-admins can only remove themselves
    if requester["role"] != "admin" and email != user["email"]:
        raise HTTPException(403, "Only admins can remove other members")

    # Prevent removing the owner
    if email == team["owner_email"]:
        raise HTTPException(400, "Cannot remove team owner")

    UserStore.remove_team_member(team_id, email)
    # Send email notification (best-effort, non-blocking)
    _send_team_email(
        email,
        f"You've been removed from team {team['name']}",
        f"You've been removed from the team \"{team['name']}\" on Xcelsior.\n\nIf you believe this was a mistake, contact the team owner.",
        cta_url="https://xcelsior.ca/dashboard/settings",
        cta_label="Go to Dashboard",
    )
    return {"ok": True, "message": f"{email} removed from team"}


@router.patch("/api/teams/{team_id}/members/{email}", tags=["Teams"])
def api_update_team_member_role(
    team_id: str, email: str, body: UpdateTeamMemberRoleRequest, request: Request
):
    """Update a team member's role. Only admins can change roles."""
    user = _require_user_grant(request, allow_api_key=True)

    if body.role not in ("admin", "member", "viewer"):
        raise HTTPException(400, "Role must be admin, member, or viewer")

    team = UserStore.get_team(team_id)
    if not team:
        raise HTTPException(404, "Team not found")

    members = UserStore.list_team_members(team_id)
    requester = next((m for m in members if m["email"] == user["email"]), None)
    if not requester or requester["role"] != "admin":
        raise HTTPException(403, "Only team admins can change roles")

    if email == team["owner_email"]:
        raise HTTPException(400, "Cannot change the team owner's role")

    if not UserStore.update_team_member_role(team_id, email, body.role):
        raise HTTPException(404, f"{email} is not a member of this team")

    return {"ok": True, "message": f"{email} role updated to {body.role}"}


@router.delete("/api/teams/{team_id}", tags=["Teams"])
def api_delete_team(team_id: str, request: Request):
    """Delete a team. Only the team owner can delete it."""
    user = _require_user_grant(request, allow_api_key=True)

    team = UserStore.get_team(team_id)
    if not team:
        raise HTTPException(404, "Team not found")

    if team["owner_email"] != user["email"]:
        raise HTTPException(403, "Only the team owner can delete this team")

    UserStore.delete_team(team_id)
    broadcast_sse("team_deleted", {"team_id": team_id})
    return {"ok": True, "message": "Team deleted"}
