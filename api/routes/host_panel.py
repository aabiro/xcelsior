"""Routes: the host panel, the machine's own log, installs started from the panel,
support tickets and the public help content.

The host panel (``/dashboard/hosting``) is where an owner sees, for each of
their machines, whether it can take rentals, and when it cannot, what happened,
why, how to fix it and how to start again (``hosts/host_health.py`` builds the
view, ``hosts/host_issues.py`` holds the words). It is fed by three writers:

- the worker agent, through ``POST /agent/events`` (its checks, measurements,
  retries and updates) and ``POST /agent/verify``;
- the installer, through ``POST /api/hosts/setup/events`` with the setup
  token the panel put in the command the owner copied;
- the platform itself (verification results, holds, notices, the owner's own
  actions).

The panel lists the caller's own machines, also for an admin: an admin's fleet
view is the admin console. An admin may open any one machine by id.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

from routes._deps import _require_admin, _require_auth, _require_scope, _require_user_grant, log

router = APIRouter()

#: Lines a machine's agent may add to its log in an hour; the rest are dropped.
AGENT_EVENTS_PER_HOUR = 600
#: Lines one install session may add.
SESSION_EVENT_LIMIT = 300

#: Why an action is refused, in the owner's words.
REFUSALS = {
    "en": {
        "offline": "The machine is offline, so it cannot run a check. Start the worker first.",
        "checking": "A check is already running. It takes about 6 minutes.",
        "held": "This hold is reviewed by Xcelsior. Contact support to lift it.",
        "renting": "A rental is running on this machine. The check would slow it down, so it "
        "waits until the rental ends.",
        "allowance": "You asked for {n} checks in the last hour. Try again in a little while.",
        "updating": "An update is already on its way to this machine.",
        "current": "This machine already runs the newest worker.",
        "no_release": "No signed worker release is available to send right now.",
    },
    "fr": {
        "offline": "La machine est hors ligne : elle ne peut pas se vérifier. Démarrez d'abord "
        "le worker.",
        "checking": "Une vérification est déjà en cours. Elle dure environ 6 minutes.",
        "held": "Cette retenue est examinée par Xcelsior. Contactez le soutien pour la lever.",
        "renting": "Une location tourne sur cette machine. La vérification la ralentirait : elle "
        "attend la fin de la location.",
        "allowance": "Vous avez demandé {n} vérifications dans la dernière heure. Réessayez "
        "dans un moment.",
        "updating": "Une mise à jour est déjà en route vers cette machine.",
        "current": "Cette machine utilise déjà le worker le plus récent.",
        "no_release": "Aucune version signée du worker n'est disponible pour l'instant.",
    },
}

DONE = {
    "en": {
        "check": "Asked the machine to check again. The result shows here in about 6 minutes.",
        "check_network": "Asked the machine to test its connection again. The result shows "
        "here in about a minute.",
        "check_pending": "The machine already has a check waiting; it starts within a minute.",
        "confirmed": "Thanks. The pause is lifted, and the machine is checking itself now; a "
        "passing check puts it back on the market.",
        "update": "Sent worker {version} to the machine. It installs it within a minute and "
        "restarts; this page shows when it is done.",
    },
    "fr": {
        "check": "La machine va se vérifier de nouveau. Le résultat s'affiche ici dans environ "
        "6 minutes.",
        "check_network": "La machine va tester de nouveau sa connexion. Le résultat s'affiche "
        "ici dans environ une minute.",
        "check_pending": "Une vérification attend déjà la machine; elle commence d'ici une "
        "minute.",
        "confirmed": "Merci. La pause est levée et la machine se vérifie maintenant; une "
        "vérification réussie la remet sur le marché.",
        "update": "Le worker {version} a été envoyé à la machine. Elle l'installe d'ici une "
        "minute et redémarre; cette page indique quand c'est fait.",
    },
}


def _lang(request: Request, lang: str | None, user: dict | None = None) -> str:
    from host_issues import lang_of

    if lang:
        return lang_of(lang)
    cookie = request.cookies.get("xcelsior-locale")
    if cookie:
        return lang_of(cookie)
    if user:
        import host_notices

        return host_notices.locale_of(user)
    return lang_of(request.headers.get("accept-language"))


def _own_host_ids(user: dict) -> list[str]:
    """The caller's own machines, newest registration last, retired ones left out."""
    from routes.hosts import account_user_id
    from scheduler import list_hosts

    account = account_user_id(user)
    if not account:
        return []
    hosts = [
        h
        for h in list_hosts(active_only=False)
        if h.get("owner_user_id") == account and h.get("status") != "dead"
    ]
    hosts.sort(key=lambda h: (float(h.get("registered_at") or 0), str(h.get("host_id"))))
    return [str(h["host_id"]) for h in hosts]


def _visible_host(user: dict, host_id: str) -> str:
    """The full host id, if the caller may see it; 404 otherwise."""
    from routes.hosts import _require_host_visible, _resolve_host_id

    resolved, hosts = _resolve_host_id(host_id)
    if not resolved:
        raise HTTPException(404, "Host not found")
    _require_host_visible(user, next(h for h in hosts if h.get("host_id") == resolved))
    return resolved


def _operated_host(user: dict, host_id: str) -> str:
    from routes.hosts import _require_host_operator, _resolve_host_id

    resolved, _hosts = _resolve_host_id(host_id)
    if not resolved:
        raise HTTPException(404, "Host not found")
    _require_host_operator(user, resolved)
    return resolved


def _event_view(event: dict, lang: str) -> dict:
    from host_issues import describe

    out = dict(event)
    code = event.get("issue_code")
    out["issue"] = None
    if code:
        try:
            out["issue"] = describe(code, lang)
        except KeyError:
            out["issue"] = None
    return out


def _account(user: dict, own: list[str]) -> dict | None:
    """Hours served, earnings, uptime and the payout ladder: what the panel's usage card shows."""
    from money import CURRENCY

    if not own:
        return None
    try:
        from db import UserStore
        from ladder import current as current_tier, payout_weekdays
        from profiles import cursor
        from track_record import profile_stats

        from routes.hosts import account_user_id

        account = account_user_id(user)
        row = UserStore.get_user_by_id(account) if account else None
        if not row:
            return None
        with cursor() as cur:
            stats = profile_stats(cur, row, include_earnings=True)
            tier = current_tier(cur, str(row["user_id"]))
        return {
            "hours_served": stats["hours_served"],
            "hours_served_7d": stats["hours_served_7d"],
            "earned_micros": stats["earned_micros"],
            "earned_7d_micros": stats["earned_7d_micros"],
            "uptime_30d_pct": stats["uptime_30d_pct"],
            "jobs_run": stats.get("jobs_run"),
            "tier": (
                {
                    "key": tier,
                    "name": tier.capitalize(),
                    "payout_weekdays": list(payout_weekdays(tier)),
                }
                if tier
                else None
            ),
            "balance_micros": _withdrawable(row.get("provider_id")),
            "currency": CURRENCY,
        }
    except Exception:
        log.warning("host panel: account figures unavailable", exc_info=True)
        return None


def _withdrawable(provider_id: str | None) -> int | None:
    """What the host can withdraw now, as the earnings page reads it; None without a payout account."""
    if not provider_id:
        return None
    import provider_payouts

    try:
        return int(provider_payouts.get_balance(str(provider_id))["available_micros"])
    except provider_payouts.PayoutError:
        return None


def _assistant_hint(summary: dict, lang: str) -> dict | None:
    """What the Xcel AI button says when a machine has a problem."""
    worst = summary.get("worst")
    if not worst or worst["code"] == "agent_update_available":
        return None
    if lang == "fr":
        prompt = f"Ma machine {worst['name']} affiche : {worst['title']}. Que dois-je faire ?"
    else:
        prompt = f"My machine {worst['name']} shows: {worst['title']}. What should I do?"
    return {
        "alert": True,
        "code": worst["code"],
        "host_id": worst["host_id"],
        "bubble": worst["short"],
        "prompt": prompt,
        # Xcel AI can act on these from the site (check again, update, resume);
        # the rest it explains and walks through.
        "can_fix": worst["fix_on"] == "site",
    }


def _summary(views: list[dict], lang: str) -> dict:
    from host_health import summary

    out = summary(views)
    if out["worst"]:
        issue = next(
            i
            for v in views
            if v["host_id"] == out["worst"]["host_id"]
            for i in v["issues"]
            if i["code"] == out["worst"]["code"]
        )
        out["worst"]["short"] = issue["short"]
    out["assistant"] = _assistant_hint(out, lang)
    return out


# ── The owner's panel ────────────────────────────────────────────────


@router.get("/api/host-panel", tags=["Host panel"])
def api_host_panel(request: Request, lang: str | None = Query(default=None, max_length=8)):
    """Every machine the caller owns, with its state, problems, log pointers and earnings."""
    from host_health import host_views, tips
    from host_issues import SUPPORT_EMAIL

    user = _require_auth(request)
    _require_scope(user, "hosts:read")
    language = _lang(request, lang, user)
    own = _own_host_ids(user)
    views = host_views(own, language)
    return {
        "ok": True,
        "summary": _summary(views, language),
        "hosts": views,
        "account": _account(user, own),
        "tips": tips(language),
        "support_email": SUPPORT_EMAIL,
        "faq_url": "/faq",
    }


@router.get("/api/host-panel/summary", tags=["Host panel"])
def api_host_panel_summary(request: Request, lang: str | None = Query(default=None, max_length=8)):
    """The sidebar's numbers: GPUs online and the worst problem, for the caller's machines."""
    from host_health import host_views

    user = _require_auth(request)
    _require_scope(user, "hosts:read")
    language = _lang(request, lang, user)
    return _summary(host_views(_own_host_ids(user), language), language)


@router.get("/api/host-panel/hosts/{host_id}", tags=["Host panel"])
def api_host_panel_host(
    host_id: str, request: Request, lang: str | None = Query(default=None, max_length=8)
):
    from host_health import host_views

    user = _require_auth(request)
    _require_scope(user, "hosts:read")
    resolved = _visible_host(user, host_id)
    views = host_views([resolved], _lang(request, lang, user))
    if not views:
        raise HTTPException(404, "Host not found")
    return views[0]


@router.get("/api/host-panel/hosts/{host_id}/events", tags=["Host panel"])
def api_host_panel_events(
    host_id: str,
    request: Request,
    after: int = Query(default=0, ge=0),
    limit: int = Query(default=200, ge=1, le=500),
    lang: str | None = Query(default=None, max_length=8),
):
    """The machine's log: what its worker, its installer and the platform said, oldest first."""
    import host_events

    user = _require_auth(request)
    _require_scope(user, "hosts:read")
    resolved = _visible_host(user, host_id)
    language = _lang(request, lang, user)
    events = host_events.list_events(resolved, after_id=after, limit=limit)
    return {
        "events": [_event_view(e, language) for e in events],
        "last_id": events[-1]["event_id"] if events else after,
    }


def _count(conn, sql: str, params: tuple) -> int:
    row = conn.execute(sql, params).fetchone()
    if row is None:
        return 0
    return int(next(iter(row.values())) if isinstance(row, dict) else row[0])


def _refuse(lang: str, reason: str, **facts: Any) -> HTTPException:
    return HTTPException(409, REFUSALS[lang][reason].format(**facts))


@router.post("/api/host-panel/hosts/{host_id}/check", tags=["Host panel"])
def api_host_panel_check(
    host_id: str, request: Request, lang: str | None = Query(default=None, max_length=8)
):
    """Check the machine again now; after a job-failure pause, this is "I fixed it"."""
    user = _require_user_grant(request)
    _require_scope(user, "hosts:write")
    resolved = _operated_host(user, host_id)
    language = _lang(request, lang, user)
    return ask_for_check(resolved, by="owner", actor=str(user.get("email") or ""), lang=language)


def ask_for_check(host_id: str, *, by: str, actor: str, lang: str = "en") -> dict:
    """Queue a check for one machine, the way the owner's button does. Raises 409 when refused.

    ``by`` is who asked (``owner`` or ``assistant``), shown in the machine's log.
    """
    import host_events
    from host_health import host_views
    from routes.agent import enqueue_agent_command
    from verification import VERIFICATION_THRESHOLDS, get_verification_engine, retest_scope
    from verification_sweep import REVERIFY_COMMAND, hosts_with_pending_reverify

    views = host_views([host_id], lang)
    if not views:
        raise HTTPException(404, "Host not found")
    action = views[0]["actions"]["check_again"]
    if not action["allowed"]:
        raise _refuse(lang, action["reason"], n=VERIFICATION_THRESHOLDS["owner_checks_per_hour"])
    engine = get_verification_engine()
    confirms = bool(action["confirms_fix"])
    if confirms:
        engine.confirm_fixed(host_id)
        host_events.record(
            host_id,
            "hold.cleared",
            "You said the cause is fixed, so the pause for failed rentals is lifted. A passing "
            "check puts the machine back on the market.",
            source="owner",
            data={"by": by},
        )
    record = engine.store.get_verification(host_id)
    state = (getattr(record.state, "value", None) or str(record.state)) if record else "unverified"
    scope = retest_scope(record.checks) if record is not None and state == "deverified" else "full"

    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        pending = host_id in hosts_with_pending_reverify(conn, [host_id])
    if not pending:
        enqueue_agent_command(
            host_id,
            REVERIFY_COMMAND,
            {"reason": f"{by}_requested", "requested_at": time.time(), "scope": scope},
            created_by=f"{by}:{actor}"[:120],
            ttl_sec=900,
        )
    host_events.record(
        host_id,
        "check.requested",
        (
            "You asked the machine to check again"
            if by == "owner"
            else "Xcel AI asked the machine to check again, at your request"
        )
        + (" (the network test only)." if scope == "network" else "."),
        source="owner",
        data={"by": by, "scope": scope, "already_pending": pending},
    )
    done = DONE[lang]
    message = (
        done["confirmed"]
        if confirms
        else (
            done["check_pending"]
            if pending
            else done["check_network"] if scope == "network" else done["check"]
        )
    )
    return {
        "ok": True,
        "queued": True,
        "confirms_fix": confirms,
        "scope": scope,
        "message": message,
    }


@router.post("/api/host-panel/hosts/{host_id}/update-agent", tags=["Host panel"])
def api_host_panel_update_agent(
    host_id: str, request: Request, lang: str | None = Query(default=None, max_length=8)
):
    """Send the machine the worker release this deployment serves."""
    user = _require_user_grant(request)
    _require_scope(user, "hosts:write")
    resolved = _operated_host(user, host_id)
    language = _lang(request, lang, user)
    return send_update(resolved, by="owner", actor=str(user.get("email") or ""), lang=language)


def send_update(host_id: str, *, by: str, actor: str, lang: str = "en") -> dict:
    """Queue the served worker release for one machine. Raises 409 when refused."""
    import agent_upgrade
    import host_events
    from host_health import host_views

    views = host_views([host_id], lang)
    if not views:
        raise HTTPException(404, "Host not found")
    view = views[0]
    action = view["actions"]["update_agent"]
    if not action["allowed"]:
        raise _refuse(lang, action["reason"])
    try:
        args = agent_upgrade.release_args()
    except Exception as exc:
        log.warning("host panel: no served release to send: %s", exc)
        raise _refuse(lang, "no_release") from exc
    from scheduler import list_hosts

    host = next((h for h in list_hosts(active_only=False) if h.get("host_id") == host_id), {})
    agent_upgrade.send(
        host_id,
        from_sha=host.get("agent_sha256"),
        created_by=f"{by}:{actor}"[:120],
        args=args,
    )
    host_events.record(
        host_id,
        "agent.update.requested",
        f"Sent worker {args['version']} to the machine"
        + (" at your request, through Xcel AI." if by == "assistant" else "."),
        source="owner",
        data={"by": by, "version": args["version"]},
    )
    return {
        "ok": True,
        "version": args["version"],
        "message": DONE[lang]["update"].format(version=args["version"]),
    }


# ── Installs started from the panel ──────────────────────────────────


def install_command(token: str) -> str:
    from ai_assistant_config import BASE_URL

    return (
        f"curl -fsSL {BASE_URL.rstrip('/')}/install.sh | "
        f"XCELSIOR_SETUP_TOKEN={token} bash -s -- --agent-only"
    )


@router.post("/api/host-panel/setup-sessions", tags=["Host panel"])
def api_host_panel_setup_session(request: Request):
    """A new install the panel follows: its id, its token and the command that carries it."""
    import host_events
    from routes.hosts import account_user_id

    user = _require_user_grant(request)
    _require_scope(user, "hosts:write")
    account = account_user_id(user)
    if not account:
        raise HTTPException(403, "An account is required to add a machine")
    session = host_events.create_session(account)
    return {**session, "command": install_command(session["token"])}


@router.get("/api/host-panel/setup-sessions/{session_id}", tags=["Host panel"])
def api_host_panel_setup_session_events(
    session_id: str,
    request: Request,
    after: int = Query(default=0, ge=0),
    lang: str | None = Query(default=None, max_length=8),
):
    import host_events
    from routes.hosts import account_user_id

    user = _require_auth(request)
    _require_scope(user, "hosts:read")
    session = host_events.get_session(session_id, account_user_id(user) or "")
    if session is None:
        raise HTTPException(404, "Install not found")
    events = host_events.session_events(session_id, after_id=after)
    language = _lang(request, lang, user)
    session.pop("user_id", None)
    return {
        "session": session,
        "events": [_event_view(e, language) for e in events],
        "last_id": events[-1]["event_id"] if events else after,
    }


class SetupEvent(BaseModel):
    at: float | None = None
    kind: str = Field(default="install.step", max_length=64)
    level: str = Field(default="info", max_length=8)
    message: str = Field(default="", max_length=4000)
    issue_code: str | None = Field(default=None, max_length=64)
    data: dict = Field(default_factory=dict)


class SetupReport(BaseModel):
    state: str = Field(default="running", pattern="^(running|failed|finished)$")
    host_id: str | None = Field(default=None, max_length=128)
    events: list[SetupEvent] = Field(default_factory=list, max_length=50)


@router.post("/api/hosts/setup/events", tags=["Host panel"])
def api_setup_events(
    body: SetupReport,
    x_setup_token: str | None = Header(default=None, alias="X-Setup-Token"),
):
    """The installer's steps, for the panel that started it.

    No account: the token from the copied command is the credential, and it can
    only add lines to its own install (and, once the installer knows its
    machine, to that machine's log when the same account owns it).
    """
    import host_events
    from control_plane.db import control_plane_transaction
    from host_notices import panel_url, session_panel_url

    session = host_events.session_for_token(x_setup_token or "")
    if session is None:
        raise HTTPException(
            401, "This install link has expired. Copy a new command from the panel."
        )
    with control_plane_transaction() as conn:
        used = _count(
            conn,
            "SELECT count(*) FROM host_events WHERE session_id = %s",
            (session["session_id"],),
        )
        room = max(0, SESSION_EVENT_LIMIT - used)
        bound = host_events.note_session_step(
            session, state=body.state, host_id=body.host_id, conn=conn
        )
        events = [
            {
                **event.model_dump(),
                "source": "install",
                "session_id": session["session_id"],
                "host_id": bound,
            }
            for event in body.events[:room]
        ]
        stored = host_events.record_many(events, conn=conn) if events else []
    url = panel_url(bound) if bound else session_panel_url(session["session_id"])
    return {
        "ok": True,
        "session_id": session["session_id"],
        "stored": len(stored),
        "dropped": len(body.events) - len(stored),
        "panel_url": url,
    }


# ── The worker's own lines ───────────────────────────────────────────


class AgentEvents(BaseModel):
    host_id: str = Field(max_length=128)
    events: list[SetupEvent] = Field(default_factory=list, max_length=50)


@router.post("/agent/events", tags=["Agent"])
def api_agent_events(body: AgentEvents, request: Request):
    """What the worker did and measured, for its owner's panel. Agent-authenticated."""
    import host_events
    from control_plane.db import control_plane_transaction
    from routes.agent import _require_agent_auth

    _require_agent_auth(request, host_id=body.host_id)
    since = time.time() - 3600
    with control_plane_transaction() as conn:
        used = _count(
            conn,
            "SELECT count(*) FROM host_events WHERE host_id = %s AND source = 'agent' AND at >= %s",
            (body.host_id, datetime.fromtimestamp(since, timezone.utc)),
        )
        room = max(0, AGENT_EVENTS_PER_HOUR - used)
        events = [
            {**event.model_dump(), "source": "agent", "host_id": body.host_id}
            for event in body.events[:room]
        ]
        stored = host_events.record_many(events, conn=conn) if events else []
    return {"ok": True, "stored": len(stored), "dropped": len(body.events) - len(stored)}


# ── Public help content ──────────────────────────────────────────────


@router.get("/api/help/host-issues", tags=["Help"])
def api_help_host_issues(request: Request, lang: str | None = Query(default=None, max_length=8)):
    """Every problem a host can meet, in words true for any machine: the help page's
    troubleshooting section. Public."""
    from fastapi.responses import JSONResponse

    from host_issues import (
        KINDS,
        LAYER_NAMES,
        LAYER_PURPOSE,
        LAYERS,
        WHO_LABELS,
        anchor,
        describe_generic,
    )

    language = _lang(request, lang)
    issues = []
    for code in KINDS:
        issue = describe_generic(code, language)
        issue["anchor"] = anchor(code)
        issues.append(issue)
    return JSONResponse(
        {
            "issues": issues,
            "layers": [
                {
                    "code": c,
                    "name": LAYER_NAMES[language][c],
                    "purpose": LAYER_PURPOSE[language][c],
                }
                for c in LAYERS
            ],
            "who_labels": WHO_LABELS[language],
        },
        headers={"Cache-Control": "public, max-age=3600"},
    )


# ── Support tickets ──────────────────────────────────────────────────


class TicketOpen(BaseModel):
    category: str = Field(max_length=16)
    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=8000)
    host_id: str | None = Field(default=None, max_length=128)
    issue_code: str | None = Field(default=None, max_length=64)


class TicketReply(BaseModel):
    body: str = Field(min_length=1, max_length=8000)


def _ticket_error(exc: Any, request: Request, user: dict | None = None) -> HTTPException:
    """A refusal from ``support_tickets`` as the HTTP answer it names, in the reader's language."""
    return HTTPException(exc.status, exc.words(_lang(request, None, user)))


@router.post("/api/support/tickets", tags=["Support"])
def api_open_ticket(body: TicketOpen, request: Request):
    """Ask Xcelsior a question. A ticket about a machine carries what its panel showed."""
    import support_tickets as st
    from db import auth_connection

    user = _require_user_grant(request)
    context: dict = {}
    host_id = None
    if body.host_id:
        host_id = _operated_host(user, body.host_id)
        try:
            context = st.machine_context(host_id)
        except Exception:
            log.warning("ticket: machine context unavailable for %s", host_id, exc_info=True)
    try:
        with auth_connection() as conn:
            ticket = st.open_ticket(
                conn,
                user=user,
                category=body.category,
                subject=body.subject,
                body=body.body,
                host_id=host_id,
                issue_code=body.issue_code,
                context=context,
            )
    except st.TicketError as exc:
        raise _ticket_error(exc, request, user) from exc
    st.notify_staff(ticket, what="new")
    if host_id:
        import host_events

        host_events.record(
            host_id,
            "support.ticket",
            f"You reported a problem (ticket #{ticket['number']}). We answer in the ticket "
            "and tell you when we do.",
            source="owner",
            issue_code=ticket.get("issue_code"),
            data={"ticket_id": ticket["ticket_id"], "number": ticket["number"]},
        )
    return {"ticket": ticket}


@router.get("/api/support/tickets", tags=["Support"])
def api_my_tickets(request: Request):
    import support_tickets as st
    from db import auth_connection

    user = _require_user_grant(request)
    with auth_connection() as conn:
        return {"tickets": st.list_tickets(conn, user_id=str(user.get("user_id") or ""))}


@router.get("/api/support/tickets/{ticket_id}", tags=["Support"])
def api_my_ticket(ticket_id: str, request: Request):
    import support_tickets as st
    from db import auth_connection

    user = _require_user_grant(request)
    try:
        with auth_connection() as conn:
            return st.thread(conn, ticket_id, user_id=str(user.get("user_id") or ""))
    except st.TicketError as exc:
        raise _ticket_error(exc, request, user) from exc


@router.post("/api/support/tickets/{ticket_id}/messages", tags=["Support"])
def api_reply_ticket(ticket_id: str, body: TicketReply, request: Request):
    import support_tickets as st
    from db import auth_connection

    user = _require_user_grant(request)
    try:
        with auth_connection() as conn:
            ticket, message = st.reply(
                conn,
                ticket_id,
                author_user_id=str(user.get("user_id") or ""),
                body=body.body,
                staff=False,
            )
    except st.TicketError as exc:
        raise _ticket_error(exc, request, user) from exc
    st.notify_staff(ticket, what="reply")
    return {"ticket": ticket, "message": message}


@router.post("/api/support/tickets/{ticket_id}/close", tags=["Support"])
def api_close_ticket(ticket_id: str, request: Request):
    import support_tickets as st
    from db import auth_connection

    user = _require_user_grant(request)
    try:
        with auth_connection() as conn:
            ticket = st.close(conn, ticket_id, user_id=str(user.get("user_id") or ""), staff=False)
    except st.TicketError as exc:
        raise _ticket_error(exc, request, user) from exc
    return {"ticket": ticket}


@router.get("/api/admin/support/tickets", tags=["Admin"])
def api_admin_tickets(
    request: Request, status: str = Query(default="open", pattern="^(open|answered|closed|all)$")
):
    import support_tickets as st
    from db import auth_connection

    _require_admin(request)
    with auth_connection() as conn:
        return {"tickets": st.queue(conn, status=status)}


@router.get("/api/admin/support/tickets/{ticket_id}", tags=["Admin"])
def api_admin_ticket(ticket_id: str, request: Request):
    import support_tickets as st
    from db import auth_connection

    _require_admin(request)
    try:
        with auth_connection() as conn:
            return st.thread(conn, ticket_id, staff=True)
    except st.TicketError as exc:
        raise _ticket_error(exc, request) from exc


@router.post("/api/admin/support/tickets/{ticket_id}/messages", tags=["Admin"])
def api_admin_reply_ticket(ticket_id: str, body: TicketReply, request: Request):
    import support_tickets as st
    from db import auth_connection

    staff = _require_admin(request)
    try:
        with auth_connection() as conn:
            ticket, message = st.reply(
                conn,
                ticket_id,
                author_user_id=str(staff.get("user_id") or ""),
                body=body.body,
                staff=True,
            )
    except st.TicketError as exc:
        raise _ticket_error(exc, request, staff) from exc
    st.notify_owner_of_reply(ticket)
    return {"ticket": ticket, "message": message}


@router.post("/api/admin/support/tickets/{ticket_id}/close", tags=["Admin"])
def api_admin_close_ticket(ticket_id: str, request: Request):
    import support_tickets as st
    from db import auth_connection

    staff = _require_admin(request)
    try:
        with auth_connection() as conn:
            ticket = st.close(conn, ticket_id, user_id=str(staff.get("user_id") or ""), staff=True)
    except st.TicketError as exc:
        raise _ticket_error(exc, request, staff) from exc
    return {"ticket": ticket}
