"""The settings copy about held handles states the hold the code enforces.

Settings tells a person that their old username keeps pointing to them for a
number of days after a rename. That number lives in `core/usernames.py`
(`HANDLE_HOLD_DAYS`); the English and French sentences are a copy of it, and
this test fails the day the two disagree.
"""

from __future__ import annotations

import pathlib
import re

import usernames

I18N = pathlib.Path(__file__).resolve().parent.parent / "api" / "frontend" / "src" / "lib" / "i18n"
KEY = "auth.username.redirect_note"


def _sentence(locale: str) -> str:
    source = (I18N / f"{locale}.ts").read_text(encoding="utf-8")
    match = re.search(rf'^\s+"{re.escape(KEY)}":\s*"((?:\\.|[^"\\])*)"', source, re.M)
    assert match, f"{KEY} is missing from {locale}.ts"
    return match.group(1)


def test_the_held_handle_sentence_states_the_enforced_hold_in_both_languages():
    for locale in ("en", "fr"):
        numbers = re.findall(r"\d+", _sentence(locale))
        assert numbers == [str(usernames.HANDLE_HOLD_DAYS)], (
            f"{locale}.ts says a held handle lasts {numbers} days; "
            f"core/usernames.py holds it for {usernames.HANDLE_HOLD_DAYS}"
        )
