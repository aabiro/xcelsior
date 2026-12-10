"""One look for every email Xcelsior sends, modelled on a Stripe receipt.

A white card on a very light grey page, the mark small at the top, one
headline (a statement, or a figure under a short caption), ``Hi {first name},``
and the one thing that happened in plain words, a two-column table of details
with hairline rules, one button, a few quiet notes, and the footer under the
card.

Each kind of email gets its own accent and headline shape so the family has
variety without losing its bones:

* ``account`` (verify, reset, email change, team): a violet statement.
* ``money`` (money in or out): an emerald figure.
* ``activity`` (a GPU run and its receipt): a blue figure.
* ``host`` (hosting, payouts, a GPU that came free): an amber statement or figure.
* ``update`` (product news): an indigo statement under a hero image.

Every message has a plain-text part with the same order and wording
(:func:`compose`). Subjects carry no dates or times; a date appears once, in
the details table, written for people (:func:`human_date`). Mail clients get
table layout and inline styles only: no external CSS, no web fonts, no
background images, and white text only on a solid button colour, so a client
that darkens the page cannot leave it unreadable.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape

LEGAL_NAME = "Xcelsior Compute Inc."
#: The gradient mark on a transparent ground: readable on white and, when a
#: client darkens the page, on dark. The word "Xcelsior" beside it is text.
ICON_PNG = "/site-assets/assets/png/icon-gradient-512.png"

PAGE = "#f6f9fc"
CARD = "#ffffff"
INK = "#1a1f36"
BODY = "#414552"
MUTED = "#687385"
HAIRLINE = "#e6ebf1"
FONT = (
    "-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Helvetica Neue',Helvetica,Arial,sans-serif"
)

#: Kind -> (accent, kicker). Each accent carries white button text at 4.5:1 or better.
KINDS: dict[str, tuple[str, str]] = {
    "account": ("#6d28d9", "Your account"),
    "money": ("#047857", "Wallet"),
    "activity": ("#0369a1", "Run receipt"),
    "host": ("#b45309", "Hosting"),
    "update": ("#4f46e5", "Product update"),
}

#: Gmail shows the preview, then whatever text follows it. These invisible
#: joiners fill that space so the first line of the body is not pulled in.
_PREVIEW_SPACER = "&#847;&zwnj;&nbsp;" * 80

_COPY = {
    "en": {
        "hi": "Hi",
        "link_help": "Button not working? Paste this link into your browser:",
    },
    "fr": {
        "hi": "Bonjour",
        "link_help": "Le bouton ne fonctionne pas? Collez ce lien dans votre navigateur :",
    },
}


def first_name(name: str | None) -> str:
    """The name to greet someone by: "Aaryn Biro" -> "Aaryn"; none -> ""."""
    words = (name or "").strip().split()
    if not words or "@" in words[0]:
        return ""
    return words[0][:40]


def greeting(name: str | None, lang: str = "en") -> str:
    """``Hi Aaryn,`` or, when there is no usable name, ``Hi,``. Never an address."""
    hello = _COPY.get(lang, _COPY["en"])["hi"]
    first = first_name(name)
    return f"{hello} {first}," if first else f"{hello},"


def human_date(value: float | int | datetime | None, *, time: bool = True) -> str:
    """A moment written for people: ``Dec 10, 2026, 1:42 AM UTC`` (or the date alone)."""
    if value is None:
        return ""
    moment = (
        value if isinstance(value, datetime) else datetime.fromtimestamp(float(value), timezone.utc)
    )
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    moment = moment.astimezone(timezone.utc)
    day = f"{moment:%b} {moment.day}, {moment.year}"
    if not time:
        return day
    hour = moment.hour % 12 or 12
    return f"{day}, {hour}:{moment:%M} {'AM' if moment.hour < 12 else 'PM'} UTC"


@dataclass(frozen=True)
class RenderedEmail:
    subject: str
    text: str
    html: str


@dataclass(frozen=True)
class Email:
    """What one email says, in the order it says it. :func:`compose` draws it."""

    kind: str
    subject: str
    preview: str
    headline: str
    greeting: str
    lead: tuple[str, ...]
    #: When set, ``headline`` is a figure (an amount, a GPU) shown under this caption.
    caption: str = ""
    details: tuple[tuple[str, str], ...] = ()
    details_label: str = "Details"
    action: tuple[str, str] | None = None
    #: Print the button's link under it, for the links people must not lose.
    show_link: bool = False
    notes: tuple[str, ...] = ()
    #: Why this person got the email, under the card.
    reason: str = ""
    footer_links: tuple[tuple[str, str], ...] = ()
    lang: str = "en"
    kicker: str = ""


def _style(size: int, line: str, color: str, weight: int = 400, extra: str = "") -> str:
    return (
        f"margin:0;font-family:{FONT};font-size:{size}px;line-height:{line};"
        f"font-weight:{weight};color:{color};{extra}"
    )


def accent_of(kind: str) -> str:
    return KINDS.get(kind, KINDS["account"])[0]


def logo_row(root: str) -> str:
    """The mark and the word, small, at the top left of the card."""
    root = escape(root.rstrip("/"))
    return f"""
<tr><td style="padding:32px 40px 0">
  <table role="presentation" cellpadding="0" cellspacing="0" border="0"><tr>
    <td style="vertical-align:middle"><a href="{root}" style="text-decoration:none"><img src="{root}{ICON_PNG}" width="24" height="24" alt="" style="display:block;width:24px;height:24px;border:0"></a></td>
    <td style="vertical-align:middle;padding-left:8px"><a href="{root}" style="{_style(17, '24px', INK, 600, 'text-decoration:none;letter-spacing:-0.01em')}">Xcelsior</a></td>
  </tr></table>
</td></tr>"""


def button(label: str, url: str, kind: str) -> str:
    accent = accent_of(kind)
    return (
        '<table role="presentation" cellpadding="0" cellspacing="0" border="0"><tr>'
        f'<td bgcolor="{accent}" style="border-radius:8px;background-color:{accent}">'
        f'<a href="{escape(url)}" style="display:inline-block;padding:13px 24px;font-family:{FONT};'
        f"font-size:15px;line-height:20px;font-weight:600;color:#ffffff;text-decoration:none;"
        f'border-radius:8px">{escape(label)}</a></td></tr></table>'
    )


def details_table(rows: tuple[tuple[str, str], ...] | list[tuple[str, str]], label: str) -> str:
    """Two columns, label left and value right, hairline rules between rows."""
    last = len(rows) - 1
    cells = []
    for n, (name, value) in enumerate(rows):
        bottom = f"border-bottom:1px solid {HAIRLINE};" if n == last else ""
        edge = f"border-top:1px solid {HAIRLINE};{bottom}padding:12px 0;"
        cells.append(
            f'<tr><th scope="row" align="left" valign="top" width="42%" style="{edge}'
            f'font-family:{FONT};font-size:15px;line-height:22px;font-weight:400;color:{MUTED}">'
            f"{escape(name)}</th>"
            f'<td align="right" valign="top" dir="auto" style="{edge}padding-left:16px;'
            f"font-family:{FONT};font-size:15px;line-height:22px;font-weight:500;color:{INK};"
            f'overflow-wrap:anywhere;word-break:break-word">{escape(value)}</td></tr>'
        )
    return (
        f'<table aria-label="{escape(label)}" width="100%" cellpadding="0" cellspacing="0" '
        f'border="0" style="border-collapse:collapse;table-layout:fixed">{"".join(cells)}</table>'
    )


def render_email_layout(
    subject: str,
    preview: str,
    *,
    rows: str,
    footer: str,
    lang: str = "en",
) -> str:
    """The page and the card around prepared rows, with the footer under the card.

    ``lang`` is the language the email is written in, for screen readers and
    mail clients (``en``, ``fr``).
    """
    lang = escape(lang)
    return f"""<!doctype html>
<html lang="{lang}" dir="ltr" xmlns="http://www.w3.org/1999/xhtml">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="x-apple-disable-message-reformatting">
  <meta name="color-scheme" content="light">
  <meta name="supported-color-schemes" content="light">
  <title>{escape(subject)}</title>
</head>
<body style="margin:0;padding:0;background-color:{PAGE};-webkit-text-size-adjust:100%;-ms-text-size-adjust:100%">
<div lang="{lang}" dir="ltr" style="display:none;max-height:0;max-width:0;overflow:hidden;opacity:0;mso-hide:all;font-size:1px;line-height:1px;color:{PAGE}">{escape(preview)}{_PREVIEW_SPACER}</div>
<table role="presentation" lang="{lang}" dir="ltr" width="100%" cellpadding="0" cellspacing="0" border="0" bgcolor="{PAGE}" style="background-color:{PAGE}">
  <tr><td align="center" style="padding:40px 12px">
    <!--[if mso]><table role="presentation" width="600" align="center" cellpadding="0" cellspacing="0" border="0"><tr><td><![endif]-->
    <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="width:100%;max-width:600px">
      <tr><td bgcolor="{CARD}" style="background-color:{CARD};border:1px solid {HAIRLINE};border-radius:12px">
        <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0">
          {rows}
          <tr><td height="40" style="height:40px;line-height:40px;font-size:1px">&nbsp;</td></tr>
        </table>
      </td></tr>
      <tr><td align="center" style="padding:24px 24px 0;font-family:{FONT}">
        {footer}
      </td></tr>
    </table>
    <!--[if mso]></td></tr></table><![endif]-->
  </td></tr>
</table>
</body>
</html>"""


def footer_html(
    reason: str, links: tuple[tuple[str, str], ...] | list[tuple[str, str]], extra: str = ""
) -> str:
    """The quiet lines under the card: why you got this, a few links, the sender."""
    parts = []
    if reason:
        parts.append(f'<p style="{_style(12, "18px", MUTED)}">{escape(reason)}</p>')
    if links:
        anchors = " &nbsp;&middot;&nbsp; ".join(
            f'<a href="{escape(url)}" style="color:{MUTED};text-decoration:underline">{escape(label)}</a>'
            for label, url in links
        )
        parts.append(
            f'<p style="{_style(12, "18px", MUTED, extra="margin-top:8px")}">{anchors}</p>'
        )
    parts.append(
        f'<p style="{_style(12, "18px", MUTED, extra="margin-top:8px")}">{escape(LEGAL_NAME)}</p>'
    )
    if extra:
        parts.append(extra)
    return "\n".join(parts)


def compose(email: Email, root: str) -> RenderedEmail:
    """Draw ``email`` as HTML and as plain text, in the same order and words."""
    copy = _COPY.get(email.lang, _COPY["en"])
    accent = accent_of(email.kind)
    kicker = email.kicker or KINDS.get(email.kind, KINDS["account"])[1]

    if email.caption:
        headline_html = (
            f'<p style="{_style(15, "22px", MUTED)}">{escape(email.caption)}</p>'
            f'<p dir="auto" style="{_style(40, "48px", INK, 600, "letter-spacing:-0.02em;margin-top:4px;overflow-wrap:anywhere")}">'
            f"{escape(email.headline)}</p>"
        )
        headline_text = f"{email.caption}: {email.headline}"
    else:
        headline_html = (
            f'<h1 dir="auto" style="{_style(26, "34px", INK, 600, "letter-spacing:-0.01em")}">'
            f"{escape(email.headline)}</h1>"
        )
        headline_text = email.headline

    lead_html = "".join(
        f'<p dir="auto" style="{_style(16, "26px", BODY, extra="margin-top:16px;overflow-wrap:anywhere")}">'
        f"{escape(paragraph)}</p>"
        for paragraph in email.lead
    )
    rows = [
        logo_row(root),
        f"""
<tr><td style="padding:36px 40px 0">
  <p style="{_style(12, '16px', accent, 600, 'letter-spacing:0.08em;text-transform:uppercase;margin-bottom:10px')}">{escape(kicker)}</p>
  {headline_html}
</td></tr>
<tr><td style="padding:28px 40px 0">
  <p dir="auto" style="{_style(16, '26px', INK)}">{escape(email.greeting)}</p>
  {lead_html}
</td></tr>""",
    ]
    if email.details:
        rows.append(
            f'<tr><td style="padding:28px 40px 0">'
            f"{details_table(email.details, email.details_label)}</td></tr>"
        )
    if email.action:
        label, url = email.action
        link = (
            f'<p style="{_style(13, "20px", MUTED, extra="margin-top:16px")}">{escape(copy["link_help"])}<br>'
            f'<a href="{escape(url)}" style="color:{accent};text-decoration:underline;word-break:break-all">'
            f"{escape(url)}</a></p>"
            if email.show_link
            else ""
        )
        rows.append(
            f'<tr><td style="padding:32px 40px 0">{button(label, url, email.kind)}{link}</td></tr>'
        )
    if email.notes:
        notes = "".join(
            f'<p dir="auto" style="{_style(14, "22px", MUTED, extra="margin-top:12px")}">{escape(n)}</p>'
            for n in email.notes
        )
        rows.append(f'<tr><td style="padding:20px 40px 0">{notes}</td></tr>')

    html = render_email_layout(
        email.subject,
        email.preview,
        rows="".join(rows),
        footer=footer_html(email.reason, email.footer_links),
        lang=email.lang,
    )

    lines = [headline_text, "", email.greeting, ""]
    for paragraph in email.lead:
        lines += [paragraph, ""]
    if email.details:
        lines += [f"{name}: {value}" for name, value in email.details]
        lines.append("")
    if email.action:
        lines += [f"{email.action[0]}:", email.action[1], ""]
    for note in email.notes:
        lines += [note, ""]
    lines.append("--")
    if email.reason:
        lines.append(email.reason)
    lines += [f"{label}: {url}" for label, url in email.footer_links]
    lines.append(LEGAL_NAME)
    return RenderedEmail(email.subject, "\n".join(lines), html)
