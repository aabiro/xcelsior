"""The email a person gets when a GPU they watched on a profile is free.

"Notify me when it's free" (``pod.set_notify``) always leaves a notice in the
app and a web push. This is the email copy of the same notice, sent once by
``pod.send_free_gpu_alerts`` after the request is forgotten. It follows the
receipt emails (``billing/receipt_emails.py``):

* only to an account with email notifications on (``notifications_enabled``),
  and not when ``preferences.gpu_free_emails`` is ``false``;
* never to the synthetic monitor's accounts;
* in the language the person used when they asked (``preferences.locale``,
  written by ``pod.set_notify``), English or French.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote

from email_brand import Email, RenderedEmail, compose, greeting

PREFERENCE_KEY = "gpu_free_emails"
LOCALE_KEY = "locale"
LOCALES = ("en", "fr")

COPY = {
    "en": {
        "subject": "A GPU you watched is free",
        "caption": "Free now on @{handle}'s rack",
        "body": "@{handle}'s {model} is free to launch. It's first come, first served, so "
        "if you still want it, now is the time.",
        "host": "Host",
        "gpu": "GPU",
        "button": "Open @{handle}'s rack",
        "why": "You asked to hear when this GPU is free. This is the only email about it.",
        "manage": "Manage email notifications",
        "kicker": "GPU available",
    },
    "fr": {
        "subject": "Un GPU que vous suiviez est libre",
        "caption": "Libre maintenant dans le rack de @{handle}",
        "body": "Le {model} de @{handle} est libre : vous pouvez le lancer. Premier arrivé, "
        "premier servi : si vous le voulez toujours, c'est le moment.",
        "host": "Hôte",
        "gpu": "GPU",
        "button": "Ouvrir le rack de @{handle}",
        "why": (
            "Vous avez demandé à être prévenu quand ce GPU serait libre. "
            "C'est le seul courriel à ce sujet."
        ),
        "manage": "Gérer les notifications par courriel",
        "kicker": "GPU disponible",
    },
}

GpuFreeEmail = RenderedEmail


def _preferences(user: dict) -> dict:
    prefs: Any = user.get("preferences") or {}
    if isinstance(prefs, str):
        try:
            prefs = json.loads(prefs)
        except ValueError:
            prefs = {}
    return prefs if isinstance(prefs, dict) else {}


def wanted(user: dict) -> bool:
    """Whether this account gets the email. Default on: the person asked for the notice."""
    from synthetic_accounts import is_synthetic_address

    if not str(user.get("email") or "").strip() or is_synthetic_address(user.get("email")):
        return False
    if not int(user.get("notifications_enabled", 1) or 0):
        return False
    return _preferences(user).get(PREFERENCE_KEY, True) is not False


def locale_of(user: dict) -> str:
    """The language to write in: the one the person last asked in, else English."""
    value = str(_preferences(user).get(LOCALE_KEY) or "").strip().lower()[:2]
    return value if value in LOCALES else "en"


def locale_from_cookie(value: Any) -> str | None:
    """``en`` or ``fr`` from the site's ``xcelsior-locale`` cookie, else None."""
    value = str(value or "").strip().lower()[:2]
    return value if value in LOCALES else None


def render(
    locale: str, *, handle: str, model: str, root: str, name: str | None = None
) -> RenderedEmail:
    """The email in ``locale`` (``en`` or ``fr``), greeting ``name`` when there is one."""
    lang = locale if locale in COPY else "en"
    copy = COPY[lang]
    body = copy["body"].format(handle=handle, model=model)
    profile_url = f"{root}/@{quote(handle, safe='')}"
    return compose(
        Email(
            kind="host",
            subject=copy["subject"],
            preview=body,
            caption=copy["caption"].format(handle=handle),
            headline=model,
            greeting=greeting(name, lang),
            lead=(body,),
            details=((copy["host"], f"@{handle}"), (copy["gpu"], model)),
            action=(copy["button"].format(handle=handle), profile_url),
            reason=copy["why"],
            footer_links=((copy["manage"], f"{root}/dashboard/settings"),),
            lang=lang,
            kicker=copy["kicker"],
        ),
        root,
    )
