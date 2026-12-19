"""Support tickets: a question a person asks Xcelsior, and the thread that answers it.

Opened from the help page (``/faq``) when no answer fits, or from the host
panel's "Report a problem", which attaches what the platform knew about the
machine at that moment (``context``: its readiness, issues and last log lines).

* **A ticket is its owner's.** Every read and write by a person checks the
  ticket is theirs and answers "not found" otherwise. Staff (platform admins)
  read and answer every ticket from the admin queue.
* **Where it stands** is ``open`` (waiting on Xcelsior), ``answered``
  (waiting on the person) or ``closed``. A staff reply moves it to
  ``answered``; the person's reply moves it back to ``open``. Either side may
  close it; a closed ticket takes no replies (open a new one).
* **Who is told.** A new ticket and a person's reply leave a notice for every
  admin; a staff reply leaves the person a notice, a web push and, with email
  notifications on, an email in the brand template.
* **Bounded.** ``NEW_PER_DAY`` tickets a person may open a day; bodies up to
  ``MAX_BODY`` characters (``ck_support_ticket_messages_body``, migration 223).

Functions take a ``dict_row`` connection from ``db.auth_connection()`` (the
tables are in the identity domain) and leave commit to it.
"""

from __future__ import annotations

import json
import logging
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping

log = logging.getLogger("xcelsior.support_tickets")

CATEGORIES = ("hosting", "renting", "billing", "account", "other")
STATUSES = ("open", "answered", "closed")
MAX_SUBJECT = 200
MAX_BODY = 8000
NEW_PER_DAY = 5
#: Log lines attached to a ticket about a machine.
CONTEXT_EVENTS = 50

_TICKET_COLUMNS = (
    "ticket_id, number, user_id, email, category, subject, status, host_id, issue_code,"
    " created_at, updated_at, closed_at"
)


#: Why the store refused a request, in the words the person reads.
REFUSALS = {
    "en": {
        "empty_body": "Write what you need help with.",
        "long_body": "Keep it under {max} characters.",
        "no_email": "Sign in with an account that has an email address.",
        "category": "Choose what this is about.",
        "subject": "Give it a short subject.",
        "daily_limit": "You opened {count} tickets today. Add to one of them, or email support.",
        "not_found": "Ticket not found",
        "status": "Unknown status",
        "closed": "This ticket is closed. Open a new one if you still need help.",
    },
    "fr": {
        "empty_body": "Écrivez ce pour quoi vous avez besoin d'aide.",
        "long_body": "Restez sous {max} caractères.",
        "no_email": "Connectez-vous avec un compte qui a une adresse courriel.",
        "category": "Choisissez le sujet de votre demande.",
        "subject": "Donnez-lui un court objet.",
        "daily_limit": (
            "Vous avez ouvert {count} billets aujourd'hui. Ajoutez à l'un d'eux, ou écrivez "
            "au soutien."
        ),
        "not_found": "Billet introuvable",
        "status": "Statut inconnu",
        "closed": "Ce billet est fermé. Ouvrez-en un nouveau si vous avez encore besoin d'aide.",
    },
}


class TicketError(ValueError):
    """A request the store refuses; ``status`` is the HTTP answer, ``reason`` the
    key of its words in ``REFUSALS``. ``str()`` is the English."""

    def __init__(self, status: int, reason: str, **values: Any):
        self.status = status
        self.reason = reason
        self.values = values
        super().__init__(self.words("en"))

    def words(self, lang: str) -> str:
        from host_issues import lang_of

        return REFUSALS[lang_of(lang)][self.reason].format(**self.values)


def _epoch(value: Any) -> float | None:
    return value.timestamp() if isinstance(value, datetime) else value


def ticket_view(row: Mapping[str, Any], *, staff: bool = False) -> dict[str, Any]:
    out = {
        "ticket_id": row["ticket_id"],
        "number": int(row["number"]),
        "category": row["category"],
        "subject": row["subject"],
        "status": row["status"],
        "host_id": row.get("host_id"),
        "issue_code": row.get("issue_code"),
        "created_at": _epoch(row["created_at"]),
        "updated_at": _epoch(row["updated_at"]),
        "closed_at": _epoch(row.get("closed_at")),
    }
    if staff:
        out["email"] = row.get("email")
        out["user_id"] = row.get("user_id")
        context = row.get("context")
        if isinstance(context, str):
            try:
                context = json.loads(context)
            except ValueError:
                context = {}
        if context is not None or "context" in row:
            out["context"] = context or {}
    return out


def message_view(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "message_id": int(row["message_id"]),
        "author": row["author"],
        "body": row["body"],
        "created_at": _epoch(row["created_at"]),
    }


def _clean_body(value: Any) -> str:
    from host_events import clean_text

    body = str(value or "").replace("\r\n", "\n").strip()
    if not body:
        raise TicketError(422, "empty_body")
    if len(body) > MAX_BODY:
        raise TicketError(422, "long_body", max=MAX_BODY)
    # Text a person pastes from a terminal can carry a key; keep it out of the
    # thread the way the machine log does, but keep their line breaks.
    return "\n".join(clean_text(line, MAX_BODY) for line in body.split("\n"))


def machine_context(host_id: str, lang: str = "en") -> dict[str, Any]:
    """What the panel showed for a machine, for a ticket about it."""
    import host_events
    from host_health import host_views

    views = host_views([host_id], lang)
    view = views[0] if views else None
    events = host_events.list_events(host_id, limit=CONTEXT_EVENTS)
    return {
        "host": (
            {
                "host_id": view["host_id"],
                "name": view["name"],
                "readiness": view["readiness"]["state"],
                "online": view["online"],
                "agent_version": view["agent"]["version"],
                "verification": view["verification"]["state"],
                "issues": [i["code"] for i in view["issues"]],
                "network": view["network"],
            }
            if view
            else None
        ),
        "events": [
            {
                "at": e["at"],
                "source": e["source"],
                "kind": e["kind"],
                "level": e["level"],
                "message": e["message"],
                "issue_code": e["issue_code"],
            }
            for e in events
        ],
    }


def opened_today(conn, user_id: str, now: datetime) -> int:
    row = conn.execute(
        "SELECT count(*) AS n FROM support_tickets WHERE user_id = %s AND created_at >= %s",
        (user_id, now - timedelta(days=1)),
    ).fetchone()
    return int(row["n"])


def open_ticket(
    conn,
    *,
    user: Mapping[str, Any],
    category: str,
    subject: str,
    body: str,
    host_id: str | None = None,
    issue_code: str | None = None,
    context: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """A new ticket and its first message. The caller checked ``host_id`` is theirs."""
    from psycopg.types.json import Jsonb

    from host_events import clean_text
    from host_issues import KINDS

    current = now or datetime.now(timezone.utc)
    user_id = str(user.get("user_id") or "")
    email = str(user.get("email") or "")
    if not user_id or not email:
        raise TicketError(403, "no_email")
    if category not in CATEGORIES:
        raise TicketError(422, "category")
    subject = clean_text(subject, MAX_SUBJECT)
    if not subject:
        raise TicketError(422, "subject")
    text = _clean_body(body)
    if opened_today(conn, user_id, current) >= NEW_PER_DAY:
        raise TicketError(429, "daily_limit", count=NEW_PER_DAY)
    code = issue_code if issue_code in KINDS else None
    ticket_id = f"tkt-{secrets.token_hex(6)}"
    row = conn.execute(
        f"""INSERT INTO support_tickets (ticket_id, user_id, email, category, subject, host_id,
                                         issue_code, context, created_at, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING {_TICKET_COLUMNS}""",
        (
            ticket_id,
            user_id,
            email,
            category,
            subject,
            host_id or None,
            code,
            Jsonb(dict(context or {})),
            current,
            current,
        ),
    ).fetchone()
    conn.execute(
        "INSERT INTO support_ticket_messages (ticket_id, author, author_user_id, body, created_at)"
        " VALUES (%s, 'user', %s, %s, %s)",
        (ticket_id, user_id, text, current),
    )
    return ticket_view(row)


def _get(conn, ticket_id: str, *, user_id: str | None, staff: bool) -> Mapping[str, Any]:
    columns = _TICKET_COLUMNS + (", context" if staff else "")
    if staff:
        row = conn.execute(
            f"SELECT {columns} FROM support_tickets WHERE ticket_id = %s", (ticket_id,)
        ).fetchone()
    else:
        row = conn.execute(
            f"SELECT {columns} FROM support_tickets WHERE ticket_id = %s AND user_id = %s",
            (ticket_id, user_id),
        ).fetchone()
    if row is None:
        raise TicketError(404, "not_found")
    return row


def list_tickets(conn, *, user_id: str, limit: int = 100) -> list[dict[str, Any]]:
    rows = conn.execute(
        f"SELECT {_TICKET_COLUMNS} FROM support_tickets WHERE user_id = %s"
        " ORDER BY updated_at DESC LIMIT %s",
        (user_id, max(1, min(limit, 200))),
    ).fetchall()
    return [ticket_view(r) for r in rows]


def queue(conn, *, status: str = "open", limit: int = 200) -> list[dict[str, Any]]:
    """The staff queue: tickets in ``status`` (or every ticket for ``all``), oldest wait first."""
    if status == "all":
        rows = conn.execute(
            f"SELECT {_TICKET_COLUMNS} FROM support_tickets ORDER BY updated_at DESC LIMIT %s",
            (max(1, min(limit, 500)),),
        ).fetchall()
    else:
        if status not in STATUSES:
            raise TicketError(422, "status")
        order = "ASC" if status == "open" else "DESC"
        rows = conn.execute(
            f"SELECT {_TICKET_COLUMNS} FROM support_tickets WHERE status = %s"
            f" ORDER BY updated_at {order} LIMIT %s",
            (status, max(1, min(limit, 500))),
        ).fetchall()
    return [ticket_view(r, staff=True) for r in rows]


def thread(
    conn, ticket_id: str, *, user_id: str | None = None, staff: bool = False
) -> dict[str, Any]:
    ticket = _get(conn, ticket_id, user_id=user_id, staff=staff)
    rows = conn.execute(
        "SELECT message_id, author, body, created_at FROM support_ticket_messages"
        " WHERE ticket_id = %s ORDER BY message_id",
        (ticket_id,),
    ).fetchall()
    return {"ticket": ticket_view(ticket, staff=staff), "messages": [message_view(r) for r in rows]}


def reply(
    conn,
    ticket_id: str,
    *,
    author_user_id: str,
    body: str,
    staff: bool,
    now: datetime | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Add to the thread. Returns (ticket, message)."""
    current = now or datetime.now(timezone.utc)
    ticket = _get(conn, ticket_id, user_id=None if staff else author_user_id, staff=staff)
    if ticket["status"] == "closed":
        raise TicketError(409, "closed")
    text = _clean_body(body)
    message = conn.execute(
        "INSERT INTO support_ticket_messages (ticket_id, author, author_user_id, body, created_at)"
        " VALUES (%s, %s, %s, %s, %s) RETURNING message_id, author, body, created_at",
        (ticket_id, "staff" if staff else "user", author_user_id, text, current),
    ).fetchone()
    updated = conn.execute(
        f"UPDATE support_tickets SET status = %s, updated_at = %s WHERE ticket_id = %s"
        f" RETURNING {_TICKET_COLUMNS}",
        ("answered" if staff else "open", current, ticket_id),
    ).fetchone()
    return ticket_view(updated, staff=staff), message_view(message)


def close(
    conn,
    ticket_id: str,
    *,
    user_id: str | None,
    staff: bool,
    now: datetime | None = None,
) -> dict[str, Any]:
    current = now or datetime.now(timezone.utc)
    ticket = _get(conn, ticket_id, user_id=user_id, staff=staff)
    if ticket["status"] == "closed":
        return ticket_view(ticket, staff=staff)
    conn.execute(
        "INSERT INTO support_ticket_messages (ticket_id, author, author_user_id, body, created_at)"
        " VALUES (%s, 'system', %s, %s, %s)",
        (
            ticket_id,
            user_id,
            "Closed by Xcelsior." if staff else "Closed by you.",
            current,
        ),
    )
    row = conn.execute(
        f"UPDATE support_tickets SET status = 'closed', closed_at = %s, updated_at = %s"
        f" WHERE ticket_id = %s RETURNING {_TICKET_COLUMNS}",
        (current, current, ticket_id),
    ).fetchone()
    return ticket_view(row, staff=staff)


# ── Who is told ──────────────────────────────────────────────────────


def admin_emails(conn) -> list[str]:
    rows = conn.execute(
        "SELECT email FROM users WHERE (is_admin = 1 OR role = 'admin') AND email <> ''"
    ).fetchall()
    return [str(r["email"]) for r in rows]


def notify_staff(ticket: Mapping[str, Any], *, what: str) -> None:
    """A notice for every admin: a new ticket, or a person's reply. Never raises."""
    from db import NotificationStore, auth_connection

    try:
        with auth_connection() as conn:
            emails = admin_emails(conn)
        title = (
            f"New ticket #{ticket['number']}: {ticket['subject']}"
            if what == "new"
            else f"Reply on ticket #{ticket['number']}: {ticket['subject']}"
        )
        for email in emails:
            NotificationStore.create(
                email,
                "support_ticket",
                title,
                f"{ticket['category'].capitalize()} question waiting on Xcelsior.",
                {"ticket_id": ticket["ticket_id"], "number": ticket["number"]},
                action_url=f"/dashboard/admin/tickets?ticket={ticket['ticket_id']}",
                entity_type="support_ticket",
                entity_id=ticket["ticket_id"],
                priority=1,
            )
    except Exception:
        log.warning("staff notice for ticket %s failed", ticket.get("ticket_id"), exc_info=True)


REPLY_COPY = {
    "en": {
        "title": "Xcelsior answered ticket #{number}",
        "subject": "We answered your question: {subject}",
        "caption": "Ticket #{number}",
        "lead": "We replied to your ticket. Read the answer and reply in the same thread if you "
        "need more help.",
        "button": "Read the answer",
        "why": "You get this email because you opened this ticket.",
        "manage": "Manage email notifications",
        "kicker": "Support",
    },
    "fr": {
        "title": "Xcelsior a répondu au billet nº {number}",
        "subject": "Nous avons répondu à votre question : {subject}",
        "caption": "Billet nº {number}",
        "lead": "Nous avons répondu à votre billet. Lisez la réponse et répondez dans le même fil "
        "si vous avez encore besoin d'aide.",
        "button": "Lire la réponse",
        "why": "Vous recevez ce courriel parce que vous avez ouvert ce billet.",
        "manage": "Gérer les notifications par courriel",
        "kicker": "Soutien",
    },
}


def render_reply_email(
    lang: str, *, number: int, subject: str, root: str, link: str, name: str | None = None
):
    from email_brand import Email, compose, greeting

    from host_issues import lang_of

    lang = lang_of(lang)
    copy = REPLY_COPY[lang]
    return compose(
        Email(
            kind="account",
            subject=copy["subject"].format(subject=subject),
            preview=copy["lead"],
            caption=copy["caption"].format(number=number),
            headline=subject,
            greeting=greeting(name, lang),
            lead=(copy["lead"],),
            action=(copy["button"], link),
            reason=copy["why"],
            footer_links=((copy["manage"], f"{root}/dashboard/settings"),),
            lang=lang,
            kicker=copy["kicker"],
        ),
        root,
    )


def notify_owner_of_reply(
    ticket: Mapping[str, Any],
    *,
    send: Callable[[str, str, str, str], bool] | None = None,
    root: str | None = None,
) -> None:
    """The person's notice, push and email for a staff reply. Never raises."""
    from db import NotificationStore, UserStore

    import host_notices

    try:
        owner = UserStore.get_user_by_id(str(ticket["user_id"]))
        if not owner or not owner.get("email"):
            return
        lang = host_notices.locale_of(owner)
        copy = REPLY_COPY[lang]
        path = f"/dashboard/support?ticket={ticket['ticket_id']}"
        NotificationStore.create(
            str(owner["email"]),
            "support_reply",
            copy["title"].format(number=ticket["number"]),
            ticket["subject"],
            {"ticket_id": ticket["ticket_id"], "number": ticket["number"]},
            action_url=path,
            entity_type="support_ticket",
            entity_id=ticket["ticket_id"],
            priority=1,
        )
        if not _wants_email(owner):
            return
        base = root
        if base is None:
            from ai_assistant_config import BASE_URL

            base = BASE_URL
        base = base.rstrip("/")
        mail = render_reply_email(
            lang,
            number=int(ticket["number"]),
            subject=str(ticket["subject"]),
            root=base,
            link=f"{base}{path}",
            name=owner.get("name"),
        )
        deliver = send
        if deliver is None:
            from scheduler import ALERT_CONFIG, send_email

            if not ALERT_CONFIG.get("email_enabled"):
                return

            def deliver(subject: str, text: str, html: str, to: str) -> bool:
                return bool(send_email(subject, text, to_email=to, html_body=html))

        deliver(mail.subject, mail.text, mail.html, str(owner["email"]))
    except Exception:
        log.warning("reply notice for ticket %s failed", ticket.get("ticket_id"), exc_info=True)


def _wants_email(user: Mapping[str, Any]) -> bool:
    from synthetic_accounts import is_synthetic_address

    if not str(user.get("email") or "").strip() or is_synthetic_address(user.get("email")):
        return False
    return bool(int(user.get("notifications_enabled", 1) or 0))
