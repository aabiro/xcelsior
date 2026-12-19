"""Every problem a host can meet is written once, in English and French, and says
what happened, whose move it is, what to do and the one action that starts again.

The host panel, the notices, the worker's journal line, the installer's closing
message, Xcel AI and the help page all read ``hosts/host_issues.py``. These
tests hold the catalog whole: a code with no copy, a layer that is not a check,
or a sentence that reads "for  minutes" or "()" on the help page fails here.
"""

from __future__ import annotations

import re

import pytest

import host_issues as hi
from verification import VERIFICATION_CHECKS

PLACEHOLDER = re.compile(r"\{[a-z_]+\}")
#: The facts that sit inline in a sentence; every other fact is a labelled row.
INLINE_FACTS = {"minutes", "age", "count", "layer"}


def test_the_shield_layers_are_the_verification_checks_in_order():
    checks = [check.__name__.removeprefix("check_") for check in VERIFICATION_CHECKS]
    assert list(hi.LAYERS) == checks
    for code in hi.LAYERS:
        assert hi.KINDS[code].layer == code


@pytest.mark.parametrize("lang", hi.LANGS)
def test_every_code_has_copy_a_short_label_and_a_known_action(lang):
    assert set(hi.COPY[lang]) == set(hi.KINDS), "copy and codes differ"
    assert set(hi.SHORT[lang]) == set(hi.KINDS), "short labels and codes differ"
    for code, kind in hi.KINDS.items():
        copy = hi.COPY[lang][code]
        assert copy["title"].strip() and copy["plain"].strip(), code
        assert copy["steps"], f"{code} has no step to take"
        assert kind.who in hi.WHO and kind.fix_on in hi.FIX_ON, code
        assert kind.action in hi.ACTIONS and kind.severity in hi.SEVERITIES, code
        assert 0 < len(hi.SHORT[lang][code].split()) <= 4, code
        for layer in hi.LAYERS:
            assert hi.LAYER_NAMES[lang][layer] and hi.LAYER_PURPOSE[lang][layer]


@pytest.mark.parametrize("lang", hi.LANGS)
def test_a_machines_numbers_are_rows_beside_the_sentence_not_inside_it(lang):
    for code in hi.KINDS:
        copy = hi.COPY[lang][code]
        for text in (copy["title"], copy["plain"], *copy["steps"]):
            used = {m.strip("{}") for m in PLACEHOLDER.findall(text)}
            assert used <= INLINE_FACTS, f"{lang} {code} puts {used - INLINE_FACTS} inline"


@pytest.mark.parametrize("lang", hi.LANGS)
def test_the_help_page_reads_every_issue_without_a_hole(lang):
    for code in hi.KINDS:
        issue = hi.describe_generic(code, lang)
        for text in (issue["title"], issue["plain"], *issue["steps"]):
            assert "{" not in text and "()" not in text, f"{lang} {code}: {text!r}"
            assert "  " not in text and " ." not in text and " ," not in text, text
        assert issue["facts"] == [], f"{code} shows a machine's facts on the help page"
        assert issue["docs_url"] == f"{hi.DOCS_URL}#issue-{code.replace('_', '-')}"
        assert issue["support_email"] == hi.SUPPORT_EMAIL


def test_a_machines_facts_are_labelled_rows_and_a_missing_one_leaves_no_trace():
    issue = hi.describe(
        "network_quality",
        "en",
        measured="1.1 Mbps with 10% packet loss and 1 ms jitter",
        required="at least 100 Mbps",
        details="",
    )
    assert issue["facts"] == [
        {"key": "measured", "label": "Measured", "value": issue["facts"][0]["value"]},
        {"key": "required", "label": "Needed", "value": "at least 100 Mbps"},
    ]
    assert "1.1 Mbps" in issue["facts"][0]["value"]
    assert "1.1 Mbps" not in issue["plain"]
    text = hi.text_summary(issue)
    assert "Measured: 1.1 Mbps" in text
    offline = hi.describe("offline", "fr", minutes=12)
    assert "12 minutes" in offline["plain"]


def test_an_unknown_code_fails_loudly_rather_than_reaching_a_host_blank():
    with pytest.raises(KeyError):
        hi.describe("no_such_problem")


def test_a_locale_is_read_as_english_or_french():
    assert hi.lang_of("fr-CA") == "fr"
    assert hi.lang_of("FR") == "fr"
    assert hi.lang_of("de") == "en"
    assert hi.lang_of(None) == "en"


def test_every_issue_names_its_four_classes_in_words():
    for lang in hi.LANGS:
        assert set(hi.WHO_LABELS[lang]) == set(hi.WHO)
        assert set(hi.ACTION_LABELS[lang]) == set(hi.ACTIONS)
        assert len(hi.TIPS[lang]) == len(hi.TIPS["en"])
