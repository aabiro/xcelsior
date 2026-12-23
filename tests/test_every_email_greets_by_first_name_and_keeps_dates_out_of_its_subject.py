"""Every email reads like a person wrote it, and looks like the rest of the family.

On 2026-12-10 the owner topped up $5 and the receipt in Gmail read like a log:
a number that looks like a timestamp in the subject, the date and time twice
in the body in two formats, and a line item that repeated every amount
("Compute credits — $5.00 CAD + tax $0.65"). That receipt is Stripe's; ours
follow these rules instead, for every email in ``tests/_email_samples.py``:

* No subject carries a date, a time or a timestamp.
* Every email opens ``Hi {first name},`` (``Bonjour`` in French), or plain
  ``Hi,`` when there is no name. Never a full name, an address or "Hi there".
* Every email has a plain-text part that says the same things in the same order.
* A date appears once, in the details, written for people.
* A money email names its currency once.
* No glyph stands in for an icon, and white text sits only on a solid colour.
* The one accent is the brand's blue, on every email.
"""

from __future__ import annotations

import html
import json
import pathlib
import re

import pytest

from email_brand import (
    ACCENT,
    BODY,
    CARD,
    HAIRLINE,
    ICON_PNG,
    INK,
    MUTED,
    PAGE,
    greeting,
    human_date,
)
from tests._email_samples import MOMENT, every_email, zero_balance_emails

ROOT = pathlib.Path(__file__).resolve().parent.parent
EMAILS = every_email()

_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
DATE_OR_TIME = re.compile(
    rf"""
    \b\d{{1,2}}:\d{{2}}\b                      # 01:42, 1:42
    | \b\d{{4}}-\d{{2}}-\d{{2}}                # 2026-12-10
    | \b\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?\b   # 12/10, 12/10/2026
    | \b{_MONTH}\s+\d{{1,2}}\b                 # Dec 10
    | \b\d{{1,2}}\s+{_MONTH}                   # 10 December
    | \b{_MONTH}\s+\d{{4}}\b                   # October 2026
    | \b(?:UTC|GMT|EST|EDT|PST|PDT)\b        # capitals only: "est" is French
    """,
    re.VERBOSE,
)

#: Samples whose recipient has no name on file (or no account yet).
NAMELESS = {"verify-email-no-name", "team-invited", "wise-topup-needed"}


def _visible(markup: str) -> str:
    """What a reader sees: no head, no hidden preview, no tags, entities decoded."""
    markup = re.sub(r"<head>.*?</head>", " ", markup, flags=re.S)
    markup = re.sub(r"<div[^>]*display:none[^>]*>.*?</div>", " ", markup, flags=re.S)
    markup = re.sub(r"<!--.*?-->", " ", markup, flags=re.S)
    markup = re.sub(r"</?(?:p|td|th|tr|table|div|li|ul|h1|br)\b[^>]*>", " ", markup)
    text = html.unescape(re.sub(r"<[^>]+>", "", markup))
    return " ".join(text.split())


def _draft_issue_subjects() -> list[str]:
    folder = ROOT / "core" / "product_update_issues"
    issues = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]
    return [i["subject"] for i in issues if i.get("status") == "draft"]


def test_the_pattern_recognises_the_dates_people_write():
    """Calibration: a pattern that matches nothing would pass every subject."""
    for sloppy in (
        "Deposit received 2026-12-10 01:42 UTC",
        "Your receipt for Dec 10",
        "Paid on 9 December 2026",
        "What's new in Xcelsior: October 2026",
        "Payment 12/10/2026",
        "Received 01:42 EST",
    ):
        assert DATE_OR_TIME.search(sloppy), sloppy
    for fine in (
        "Your RTX 2060 run is complete",
        "Wise needs $100.00 more",
        "Un GPU que vous suiviez est libre",
    ):
        assert not DATE_OR_TIME.search(fine), fine


@pytest.mark.parametrize("subject", [m.subject for m in EMAILS.values()] + _draft_issue_subjects())
def test_no_subject_carries_a_date_a_time_or_a_timestamp(subject):
    assert not DATE_OR_TIME.search(subject), subject


@pytest.mark.parametrize("name", sorted(EMAILS))
def test_every_email_greets_by_first_name_or_plain_hi(name):
    message = EMAILS[name]
    if name in NAMELESS:
        expected = "Hi,"
    elif name.endswith("-fr"):
        expected = "Bonjour Aaryn,"
    else:
        expected = "Hi Aaryn,"
    for part in (message.text, _visible(message.html)):
        assert expected in part, (name, part[:300])
        assert "Aaryn Biro," not in part
        assert "Hi there" not in part and "Hey " not in part


def test_a_greeting_never_uses_an_address_or_a_full_name():
    assert greeting("Aaryn Biro") == "Hi Aaryn,"
    assert greeting("aaryn@example.com") == "Hi,"
    assert greeting("   ") == "Hi,"
    assert greeting(None, "fr") == "Bonjour,"


@pytest.mark.parametrize("name", sorted(EMAILS))
def test_every_email_has_a_plain_text_part_in_the_same_order(name):
    message = EMAILS[name]
    assert message.text.strip() and message.html.strip()
    seen = _visible(message.html)
    at = 0
    for line in message.text.splitlines():
        line = line.strip().removeprefix("- ")
        if not line or line == "--" or line.startswith(("http", "mailto:")):
            continue
        for fragment in line.rstrip(":").split(": "):
            if fragment.startswith(("http", "mailto:")):
                continue  # a link's address is its href, not its words
            found = seen.find(fragment.strip(), at)
            assert found >= 0, f"{name}: {fragment!r} is missing from the HTML, or out of order"
            at = found + len(fragment.strip())


@pytest.mark.parametrize("name", ["run-receipt", "payout-destination-changed"])
def test_the_date_appears_once_and_reads_like_a_person_wrote_it(name):
    message = EMAILS[name]
    when = human_date(MOMENT)
    assert when == "Dec 10, 2026, 1:42 AM UTC"
    assert message.text.count(when) == 1
    assert _visible(message.html).count(when) == 1
    for part in (message.text, message.html):
        assert part.count("UTC") == 1
        assert "2026-12-10" not in part


@pytest.mark.parametrize("name", ["run-receipt", "run-receipt-failed", "wise-topup-needed"])
def test_a_money_email_names_its_currency_once(name):
    message = EMAILS[name]
    for part in (message.text, _visible(message.html)):
        assert part.count("CA$") == 1, part
        assert "CAD" not in part


@pytest.mark.parametrize("name", sorted(EMAILS))
def test_no_glyph_stands_in_for_an_icon(name):
    message = EMAILS[name]
    for part in (message.text, _visible(message.html), message.subject):
        icons = [ch for ch in part if 0x2190 <= ord(ch) <= 0x21FF or ord(ch) >= 0x1F000]
        assert not icons, (name, icons)


@pytest.mark.parametrize("name", sorted(EMAILS))
def test_white_text_sits_only_on_a_solid_colour(name):
    """A client that darkens the page must not leave white text on a dark ground."""
    markup = EMAILS[name].html
    for found in re.finditer(r"color:#ffffff", markup, flags=re.I):
        cell = markup.rfind("<td", 0, found.start())
        assert re.match(r'<td bgcolor="#[0-9a-f]{6}"', markup[cell:], flags=re.I), (
            name,
            markup[cell : found.end()],
        )


@pytest.mark.parametrize("name", sorted({**EMAILS, **zero_balance_emails()}))
def test_every_email_uses_the_one_blue_accent(name):
    """The run receipt is the model: no email brings a colour of its own."""
    markup = {**EMAILS, **zero_balance_emails()}[name].html
    colours = {c.lower() for c in re.findall(r"#[0-9a-fA-F]{6}\b", markup)}
    assert ACCENT in colours, f"{name} shows no accent"
    assert colours <= {ACCENT, PAGE, CARD, INK, BODY, MUTED, HAIRLINE}, (name, colours)


def test_the_mark_every_email_shows_is_a_file_we_serve():
    assert (ROOT / "api" / "frontend" / "public" / ICON_PNG.lstrip("/")).is_file()
    for name, message in EMAILS.items():
        if name != "product-update":  # its hero image carries the mark
            assert f'{ICON_PNG}"' in message.html, name
