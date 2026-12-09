"""Shared layout and design tokens for Xcelsior's sent email templates."""

from html import escape

LEGAL_NAME = "Xcelsior Compute Inc."
LOCKUP_LIGHT_PNG = "/site-assets/assets/png/lockup-light.png"
NAVY = "#0a0e1a"
SURFACE = "#0d1320"
BORDER = "#1a2235"
TEXT = "#e8edf5"
TEXT_SECONDARY = "#a3b1c6"
TEXT_MUTED = "#7e8fa0"
CYAN = "#00d4ff"
VIOLET = "#7c3aed"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"


def render_email_layout(
    subject: str, preview: str, *, rows: str, footer: str, lang: str = "en-CA"
) -> str:
    """Wrap prepared HTML rows and footer content in the Product Updates layout.

    ``lang`` is the language the email is written in, for screen readers and
    mail clients (``en``, ``fr``).
    """
    lang = escape(lang)
    return f"""<!doctype html>
<html lang="{lang}" dir="ltr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="dark">
  <meta name="supported-color-schemes" content="dark">
  <title>{escape(subject)}</title>
</head>
<body style="margin:0;padding:0;background-color:{NAVY};color:{TEXT};font-family:{FONT}">
<div lang="{lang}" dir="ltr" style="display:none;max-height:0;overflow:hidden;opacity:0;mso-hide:all">{escape(preview)}</div>
<table role="presentation" lang="{lang}" dir="ltr" width="100%" cellpadding="0" cellspacing="0" border="0" bgcolor="{NAVY}" style="background-color:{NAVY}">
  <tr><td align="center" style="padding:24px 12px">
    <table role="presentation" width="600" cellpadding="0" cellspacing="0" border="0" bgcolor="{SURFACE}" style="width:100%;max-width:600px;background-color:{SURFACE};border:1px solid {BORDER};border-radius:16px;overflow:hidden">
      {rows}
      <tr><td bgcolor="{NAVY}" style="padding:24px;background-color:{NAVY};border-top:1px solid {BORDER};font-family:{FONT}">
        {footer}
      </td></tr>
    </table>
  </td></tr>
</table>
</body>
</html>"""
