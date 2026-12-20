"""Telling a host, without being asked, that its machine changed.

The host panel shows the state of a machine to an owner who looks. These are
the notices for an owner who is not looking: a bell notice and a web push
(``NotificationStore``), and for the changes that cost them rentals an email
in the brand template (``email_brand``). Each says the same thing the panel
says, from the same catalog (``hosts/host_issues.py``), and links to the panel
with the issue open.

When a host is told:

- its machine stops being able to take rentals (it lost its verification, it
  was paused for failed rentals, it went offline for ``OFFLINE_NOTICE_SEC``),
  with the issue that blocks it;
- a worker update it was sent did not finish;
- it can take rentals again, after one of the above.

Each notice is sent once per episode: a ``notice.sent`` line in the machine's
log (``host_events``) carries its key, and a notice whose key was sent in the
last ``REPEAT_AFTER_SEC`` is not sent again. The log line also shows the owner,
on the panel, that they were told and how.

Email follows the other notice emails: only to an account with email
notifications on, not when ``preferences.host_alert_emails`` is ``false``,
never to the synthetic monitor's accounts, in the account's language.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable

from email_brand import Email, RenderedEmail, compose, greeting

import host_events
from host_issues import describe, lang_of

log = logging.getLogger("xcelsior.host_notices")

PREFERENCE_KEY = "host_alert_emails"
#: A machine offline this long gets a notice; a shorter blip only shows on the panel.
OFFLINE_NOTICE_SEC = 10 * 60
#: The same notice is not sent again within this long.
REPEAT_AFTER_SEC = 24 * 3600

COPY = {
    "en": {
        "attention_title": "{name}: {issue}",
        "ready_title": "{name} is ready for rentals again",
        "ready_body": "Every check passed. Renters can launch on it again.",
        "subject_attention": "Your machine {name} needs attention",
        "subject_ready": "Your machine {name} is ready again",
        "kicker": "Hosting",
        "machine": "Machine",
        "problem": "What happened",
        "whose": "Whose move",
        "fix": "What to do",
        "button": "Open the host panel",
        "why": "You get this email because you host on Xcelsior and this machine changed.",
        "manage": "Manage email notifications",
        "ready_lead": "{name} passed every check and is taking rentals again.",
    },
    "fr": {
        "attention_title": "{name} : {issue}",
        "ready_title": "{name} est de nouveau prête pour les locations",
        "ready_body": "Toutes les vérifications sont réussies. Les locataires peuvent la relancer.",
        "subject_attention": "Votre machine {name} demande votre attention",
        "subject_ready": "Votre machine {name} est de nouveau prête",
        "kicker": "Hébergement",
        "machine": "Machine",
        "problem": "Ce qui s'est passé",
        "whose": "À qui d'agir",
        "fix": "Que faire",
        "button": "Ouvrir le panneau d'hôte",
        "why": (
            "Vous recevez ce courriel parce que vous hébergez sur Xcelsior et que cette "
            "machine a changé."
        ),
        "manage": "Gérer les notifications par courriel",
        "ready_lead": "{name} a réussi toutes les vérifications et reprend les locations.",
    },
}


def panel_path(host_id: str, issue_code: str | None = None) -> str:
    """The host panel, with this machine selected and the issue open."""
    from urllib.parse import urlencode

    query = {"host": host_id}
    if issue_code:
        query["issue"] = issue_code
    return f"/dashboard/hosting?{urlencode(query)}"


def panel_url(host_id: str, issue_code: str | None = None, *, root: str | None = None) -> str:
    return f"{_root(root)}{panel_path(host_id, issue_code)}"


def session_panel_url(session_id: str, *, root: str | None = None) -> str:
    """The host panel following one install started from it."""
    from urllib.parse import urlencode

    return f"{_root(root)}/dashboard/hosting?{urlencode({'session': session_id})}"


def _preferences(user: dict) -> dict:
    prefs: Any = user.get("preferences") or {}
    if isinstance(prefs, str):
        try:
            prefs = json.loads(prefs)
        except ValueError:
            prefs = {}
    return prefs if isinstance(prefs, dict) else {}


def wants_email(user: dict) -> bool:
    """Whether this account gets host emails. On unless the person turned them off."""
    from synthetic_accounts import is_synthetic_address

    if not str(user.get("email") or "").strip() or is_synthetic_address(user.get("email")):
        return False
    if not int(user.get("notifications_enabled", 1) or 0):
        return False
    return _preferences(user).get(PREFERENCE_KEY, True) is not False


def locale_of(user: dict) -> str:
    return lang_of(_preferences(user).get("locale"))


def render_attention(
    lang: str, *, machine: str, issue: dict, root: str, link: str, name: str | None = None
) -> RenderedEmail:
    """The email for a machine that stopped taking rentals: the issue, whose move, the fix."""
    lang = lang_of(lang)
    copy = COPY[lang]
    steps = tuple(issue.get("steps") or ())
    lead = (issue["plain"],) + tuple(f"{n}. {step}" for n, step in enumerate(steps, start=1))
    return compose(
        Email(
            kind="host",
            subject=copy["subject_attention"].format(name=machine),
            preview=f"{issue['title']}. {issue['plain']}",
            caption=copy["machine"] + " " + machine,
            headline=issue["title"],
            greeting=greeting(name, lang),
            lead=lead,
            details=(
                (copy["machine"], machine),
                (copy["whose"], issue["who_label"]),
            ),
            details_label=copy["problem"],
            action=(copy["button"], link),
            notes=tuple(f"$ {c}" for c in issue.get("commands") or ()),
            reason=copy["why"],
            footer_links=((copy["manage"], f"{root}/dashboard/settings"),),
            lang=lang,
            kicker=copy["kicker"],
        ),
        root,
    )


def render_ready(
    lang: str, *, machine: str, root: str, link: str, name: str | None = None
) -> RenderedEmail:
    """The email for a machine that can take rentals again."""
    lang = lang_of(lang)
    copy = COPY[lang]
    return compose(
        Email(
            kind="host",
            subject=copy["subject_ready"].format(name=machine),
            preview=copy["ready_lead"].format(name=machine),
            headline=copy["ready_title"].format(name=machine),
            greeting=greeting(name, lang),
            lead=(copy["ready_lead"].format(name=machine),),
            details=((copy["machine"], machine),),
            action=(copy["button"], link),
            reason=copy["why"],
            footer_links=((copy["manage"], f"{root}/dashboard/settings"),),
            lang=lang,
            kicker=copy["kicker"],
        ),
        root,
    )


def _owner_and_name(host_id: str) -> tuple[dict | None, str]:
    from db import UserStore, pg_connection

    with pg_connection() as conn:
        row = conn.execute(
            "SELECT owner_user_id, payload FROM hosts WHERE host_id = %s", (host_id,)
        ).fetchone()
    if row is None:
        return None, host_id
    owner_id = row["owner_user_id"] if isinstance(row, dict) else row[0]
    payload = row["payload"] if isinstance(row, dict) else row[1]
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            payload = {}
    name = str((payload or {}).get("hostname") or host_id)
    owner = UserStore.get_user_by_id(str(owner_id)) if owner_id else None
    return owner, name


def _sent_recently(host_id: str, key: str, now: float) -> bool:
    from datetime import datetime, timezone

    from control_plane.db import control_plane_transaction

    since = datetime.fromtimestamp(now - REPEAT_AFTER_SEC, timezone.utc)
    with control_plane_transaction() as conn:
        row = conn.execute(
            "SELECT 1 FROM host_events WHERE host_id = %s AND kind = 'notice.sent'"
            " AND data->>'key' = %s AND at >= %s LIMIT 1",
            (host_id, key, since),
        ).fetchone()
    return row is not None


Sender = Callable[[str, str, str, str], bool]


def _smtp() -> Sender | None:
    from scheduler import ALERT_CONFIG, send_email

    if not ALERT_CONFIG.get("email_enabled"):
        return None

    def deliver(subject: str, text: str, html: str, to: str) -> bool:
        return bool(send_email(subject, text, to_email=to, html_body=html))

    return deliver


def notify_issue(
    host_id: str,
    code: str,
    *,
    key: str | None = None,
    facts: dict | None = None,
    email: bool = True,
    now: float | None = None,
    send: Sender | None = None,
    root: str | None = None,
) -> bool:
    """Tell the owner their machine has ``code``. Returns whether a notice went out. Never raises."""
    current = now if now is not None else time.time()
    key = key or code
    try:
        if _sent_recently(host_id, key, current):
            return False
        owner, machine = _owner_and_name(host_id)
        if not owner or not owner.get("email"):
            return False
        lang = locale_of(owner)
        issue = describe(code, lang, **(facts or {}))
        copy = COPY[lang]
        from db import NotificationStore

        NotificationStore.create(
            str(owner["email"]),
            "host_issue",
            copy["attention_title"].format(name=machine, issue=issue["title"]),
            issue["plain"],
            {"host_id": host_id, "issue_code": code, "who": issue["who"]},
            action_url=panel_path(host_id, code),
            entity_type="host",
            entity_id=host_id,
            priority=2 if issue["severity"] == "blocking" else 1,
        )
        emailed = False
        if email and wants_email(owner):
            emailed = _email(
                owner,
                render_attention(
                    lang,
                    machine=machine,
                    issue=issue,
                    root=_root(root),
                    link=panel_url(host_id, code, root=root),
                    name=owner.get("name"),
                ),
                send,
            )
        _record_sent(host_id, key, code, emailed)
        return True
    except Exception:
        log.warning("host notice %s for %s was not sent", code, host_id, exc_info=True)
        return False


def notify_ready(
    host_id: str,
    *,
    after: str,
    now: float | None = None,
    send: Sender | None = None,
    root: str | None = None,
) -> bool:
    """Tell the owner the machine can take rentals again, after the problem ``after``.

    Sent only when the owner was told about that problem, so a machine that
    passes its first check, or recovers before anyone was told, sends nothing.
    """
    current = now if now is not None else time.time()
    key = f"ready-after:{after}"
    try:
        if not _sent_recently(host_id, after, current) or _sent_recently(host_id, key, current):
            return False
        owner, machine = _owner_and_name(host_id)
        if not owner or not owner.get("email"):
            return False
        lang = locale_of(owner)
        copy = COPY[lang]
        from db import NotificationStore

        NotificationStore.create(
            str(owner["email"]),
            "host_ready",
            copy["ready_title"].format(name=machine),
            copy["ready_body"],
            {"host_id": host_id},
            action_url=panel_path(host_id),
            entity_type="host",
            entity_id=host_id,
        )
        emailed = False
        if wants_email(owner):
            emailed = _email(
                owner,
                render_ready(
                    lang,
                    machine=machine,
                    root=_root(root),
                    link=panel_url(host_id, root=root),
                    name=owner.get("name"),
                ),
                send,
            )
        _record_sent(host_id, key, None, emailed)
        return True
    except Exception:
        log.warning("ready notice for %s was not sent", host_id, exc_info=True)
        return False


def _root(root: str | None) -> str:
    if root is not None:
        return root.rstrip("/")
    from ai_assistant_config import BASE_URL

    return BASE_URL.rstrip("/")


def _email(owner: dict, mail: RenderedEmail, send: Sender | None) -> bool:
    deliver = send or _smtp()
    if deliver is None:
        return False
    try:
        return bool(deliver(mail.subject, mail.text, mail.html, str(owner["email"])))
    except Exception:
        log.warning("host notice email to an owner failed", exc_info=True)
        return False


def _record_sent(host_id: str, key: str, code: str | None, emailed: bool) -> None:
    how = "a notification and an email" if emailed else "a notification"
    host_events.record(
        host_id,
        "notice.sent",
        f"We sent you {how} about this.",
        source="server",
        issue_code=code,
        data={"key": key, "email": emailed},
    )


def after_verification(host_id: str, before: Any, after: Any, *, now: float | None = None) -> None:
    """The notices a verification result calls for: lost it, held, or ready again."""
    from host_health import verification_issues

    current = now if now is not None else time.time()
    was = _state(before)
    now_state = _state(after)
    if now_state == "verified" and was in ("deverified",):
        for code in _blocking_codes(before, current):
            notify_ready(host_id, after=code, now=current)
        return
    if now_state != "deverified":
        return
    issues = [
        i for i in verification_issues(after, "en", now=current) if i["severity"] == "blocking"
    ]
    if not issues:
        return
    first = issues[0]
    # One episode per failing set: the same failure on the next retry is not news.
    notify_issue(host_id, first["code"], now=current)


def _state(v: Any) -> str:
    if v is None:
        return "unverified"
    return str(getattr(v.state, "value", None) or v.state)


def _blocking_codes(v: Any, now: float) -> list[str]:
    from host_health import verification_issues

    if v is None:
        return []
    return [i["code"] for i in verification_issues(v, "en", now=now) if i["severity"] == "blocking"]
