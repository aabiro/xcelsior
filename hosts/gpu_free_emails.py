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
from dataclasses import dataclass
from html import escape
from typing import Any
from urllib.parse import quote

from email_brand import (
    CYAN,
    FONT,
    LEGAL_NAME,
    LOCKUP_LIGHT_PNG,
    TEXT,
    TEXT_MUTED,
    TEXT_SECONDARY,
    VIOLET,
    render_email_layout,
)

PREFERENCE_KEY = "gpu_free_emails"
LOCALE_KEY = "locale"
LOCALES = ("en", "fr")

COPY = {
    "en": {
        "subject": "A GPU you watched is free",
        "body": "@{handle}'s {model} is free to launch.",
        "button": "Open @{handle}'s rack",
        "why": "You asked to hear when this GPU is free. This is the only email about it.",
        "manage": "Manage email notifications",
    },
    "fr": {
        "subject": "Un GPU que vous suiviez est libre",
        "body": "Le {model} de @{handle} est libre : vous pouvez le lancer.",
        "button": "Ouvrir le rack de @{handle}",
        "why": (
            "Vous avez demandé à être prévenu quand ce GPU serait libre. "
            "C'est le seul courriel à ce sujet."
        ),
        "manage": "Gérer les notifications par courriel",
    },
}


@dataclass(frozen=True)
class GpuFreeEmail:
    subject: str
    text: str
    html: str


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


def render(locale: str, *, handle: str, model: str, root: str) -> GpuFreeEmail:
    """The email in ``locale`` (``en`` or ``fr``)."""
    copy = COPY[locale if locale in COPY else "en"]
    subject = copy["subject"]
    body = copy["body"].format(handle=handle, model=model)
    button = copy["button"].format(handle=handle)
    profile_url = f"{root}/@{quote(handle, safe='')}"
    settings_url = f"{root}/dashboard/settings"
    text = "\n".join(
        [
            subject,
            "",
            body,
            "",
            button,
            profile_url,
            "",
            copy["why"],
            "",
            LEGAL_NAME,
            copy["manage"],
            settings_url,
        ]
    )
    rows = f"""
      <tr><td style="padding:30px 24px;font-family:{FONT}">
        <a href="{escape(root)}" style="text-decoration:none;color:{TEXT}"><img src="{escape(root + LOCKUP_LIGHT_PNG)}" width="150" alt="Xcelsior" style="display:block;width:150px;height:auto;border:0"></a>
        <h1 style="margin:28px 0 8px;font-size:25px;line-height:1.25;color:{TEXT};font-weight:700">{escape(subject)}</h1>
        <p dir="auto" style="margin:0 0 24px;font-size:16px;line-height:1.5;color:{TEXT_SECONDARY};overflow-wrap:anywhere">{escape(body)}</p>
        <table role="presentation" cellpadding="0" cellspacing="0"><tr><td bgcolor="{VIOLET}" style="border-radius:8px">
          <a href="{escape(profile_url)}" style="display:inline-block;padding:12px 20px;color:#ffffff;font-size:16px;line-height:20px;font-weight:600;text-decoration:none;border-radius:8px">{escape(button)}</a>
        </td></tr></table>
        <p style="margin:24px 0 0;font-size:14px;line-height:1.5;color:{TEXT_MUTED}">{escape(copy["why"])}</p>
      </td></tr>
"""
    footer = f"""
      <p style="margin:0;color:{TEXT_MUTED};font-size:13px;line-height:1.6">{LEGAL_NAME}</p>
      <p style="margin:4px 0 0;font-size:13px;line-height:1.6"><a href="{escape(settings_url)}" style="color:{CYAN};text-decoration:underline">{escape(copy["manage"])}</a></p>
"""
    html = render_email_layout(subject, body, rows=rows, footer=footer, lang=locale)
    return GpuFreeEmail(subject, text, html)
