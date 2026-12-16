"""The Terms of Service describe only what Xcelsior sells: on-demand rental.

Reserved terms, the Queue and spot are not on sale, so a Terms sentence about
how one is paid, refunded or interrupted would bind the customer and Xcelsior
to something nobody can buy. Read from the English and French sources the
Terms page renders.
"""

import re
from pathlib import Path

import pytest

I18N = Path(__file__).resolve().parents[1] / "api" / "frontend" / "src" / "lib" / "i18n"
TERMS_KEY = re.compile(r'^\s*"(terms\.[a-z0-9_]+)":\s*"((?:[^"\\]|\\.)*)"', re.M)

NOT_SOLD = {
    "en": re.compile(
        r"\breserved\b|\breservations?\b|\b7, 30 or 90\b|\bqueue\b|\bspot\b|"
        r"\binterruptible\b|\bpreempt",
        re.I,
    ),
    "fr": re.compile(
        r"\bréservations?\b|\bréservée?s?\b|\b7, 30 ou 90\b|file d'attente|\bspot\b|"
        r"\binterruptible\b|\bpréempt",
        re.I,
    ),
}


def _terms(lang: str) -> dict[str, str]:
    return dict(TERMS_KEY.findall((I18N / f"{lang}.ts").read_text(encoding="utf-8")))


@pytest.mark.parametrize("lang", ["en", "fr"])
def test_no_terms_sentence_names_a_way_to_rent_that_is_not_sold(lang: str) -> None:
    terms = _terms(lang)
    assert len(terms) > 40, "the Terms keys were not found"
    named = {key: text for key, text in terms.items() if NOT_SOLD[lang].search(text)}
    assert not named, f"{lang} Terms describe a rental that is not on sale: {named}"


def test_the_billing_section_says_rentals_are_on_demand() -> None:
    assert "on demand only" in _terms("en")["terms.s5_p4"]
    assert "à la demande uniquement" in _terms("fr")["terms.s5_p4"]
