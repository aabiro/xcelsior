"""Each billing decision has one home, and a second copy of it fails here.

``billing/decisions.py`` lists every billing decision: the ``pricing_configs``
setting it lives in, the one function a decision goes through, and the files
that decide with it. This holds the registry to the tree:

* every setting of the pricing config is registered, and every registered
  setting is one;
* every reader exists, and every file said to decide with a setting calls it;
* a setting is named only where the registry says, so a new file that reads
  the column (a second embodiment) has to be registered first;
* a constant, environment variable or literal that held a decision before its
  home does not come back outside the migration seed and the startup check;
* every payout rail that pays out takes its minimum from
  ``provider_payouts.minimum_micros``, and a rail that does not pay out yet
  (PayPal) decides no minimum of its own.
"""

from __future__ import annotations

import importlib
import os
import re
import subprocess
from functools import cache
from pathlib import Path

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

import decisions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
THIS = "tests/test_each_billing_decision_has_one_home.py"
#: Files a retired name may stay in everywhere: migrations are history.
HISTORY = ("api/migrations/",)
#: Text files that are code or configuration, where a setting's name means a read.
CODE = (".py", ".ts", ".tsx", ".js", ".mjs", ".json", ".html", ".yml", ".yaml", ".sh", ".toml")
#: Text files a retired name is looked for in: code, plus documents and templates.
TEXT = CODE + (".md", ".mdx", ".txt", ".example", ".cfg", ".ini", ".env")


@cache
def _files() -> tuple[str, ...]:
    """Every file in the tree that git keeps or would keep."""
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return tuple(path for path in listed if (ROOT / path).is_file())


@cache
def _text(path: str) -> str:
    try:
        return (ROOT / path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return ""


def _is(path: str, suffixes: tuple[str, ...]) -> bool:
    name = path.rsplit("/", 1)[-1]
    return name.endswith(suffixes) or name.startswith(".env")


def _is_a_test(path: str) -> bool:
    """Tests may set and read any setting; a name in one is not a second home."""
    return (
        path.startswith("tests/")
        or "/__tests__/" in path
        or path.endswith((".test.ts", ".test.tsx"))
    )


def _reader(dotted: str):
    module, _, function = dotted.rpartition(".")
    return getattr(importlib.import_module(module), function)


def test_every_setting_of_the_pricing_config_is_a_registered_decision():
    import price_book

    registered = [decision.setting for decision in decisions.DECISIONS]
    assert len(registered) == len(set(registered)), "a setting is registered twice"
    assert set(registered) == set(price_book.CONFIG_FIELDS), (
        "billing/decisions.py and price_book.CONFIG_FIELDS disagree: "
        f"unregistered {sorted(set(price_book.CONFIG_FIELDS) - set(registered))}, "
        f"not a setting {sorted(set(registered) - set(price_book.CONFIG_FIELDS))}"
    )


@pytest.mark.parametrize("decision", decisions.DECISIONS, ids=lambda d: d.setting)
def test_each_decision_says_what_it_decides_and_its_reader_exists(decision):
    assert decision.decides and decision.unit and decision.migration
    assert decision.readers, f"{decision.setting} has no file that decides with it"
    assert callable(_reader(decision.reader)), decision.reader
    for other in decision.not_the_same_as:
        assert other in decisions.by_setting(), other


@pytest.mark.parametrize("decision", decisions.DECISIONS, ids=lambda d: d.setting)
def test_each_file_that_decides_with_a_setting_calls_its_reader(decision):
    function = decision.reader.rpartition(".")[2]
    call = re.compile(rf"\b{re.escape(function)}\b")
    missing = [path for path in decision.readers if not call.search(_text(path))]
    assert not missing, (
        f"{missing} are registered as deciding with {decision.setting} but never call "
        f"{decision.reader}, its one reader"
    )


@pytest.mark.parametrize(
    "decision",
    [decision for decision in decisions.DECISIONS if decision.named_in is not None],
    ids=lambda d: d.setting,
)
def test_a_setting_is_named_only_where_the_registry_says(decision):
    allowed = set(decisions.HOMES) | set(decision.named_in or ()) | set(decision.readers)
    name = re.compile(rf"\b{re.escape(decision.setting)}\b")
    copies = sorted(
        path
        for path in _files()
        if _is(path, CODE)
        and not _is_a_test(path)
        and not path.startswith(HISTORY)
        and path not in allowed
        and name.search(_text(path))
    )
    assert not copies, (
        f"{copies} name {decision.setting}, whose one home is the pricing config. "
        f"Read it through {decision.reader}; if the file really decides with it, "
        "register it in billing/decisions.py"
    )


def _retired_cases():
    for decision in decisions.DECISIONS:
        for retired in decision.retired:
            yield pytest.param(decision, retired, id=f"{decision.setting}:{retired.pattern}")


@pytest.mark.parametrize(("decision", "retired"), list(_retired_cases()))
def test_no_retired_copy_of_a_decision_comes_back(decision, retired):
    pattern = re.compile(retired.pattern)
    exempt = {THIS, "billing/decisions.py", *decision.retired_in}
    found = []
    for path in _files():
        if path in exempt or path.startswith(HISTORY) or not _is(path, TEXT):
            continue
        if retired.under and not path.startswith(retired.under):
            continue
        for number, line in enumerate(_text(path).splitlines(), 1):
            if pattern.search(line):
                found.append(f"{path}:{number}: {line.strip()[:120]}")
    assert not found, (
        f"{retired.pattern!r} held {decision.setting} before the pricing config did, "
        f"and is back:\n" + "\n".join(found)
    )


@pytest.mark.parametrize(
    "decision", [d for d in decisions.DECISIONS if d.retired_in], ids=lambda d: d.setting
)
def test_a_file_excused_from_a_retired_copy_still_holds_one(decision):
    """An excuse outlives its reason silently, and then hides a real copy."""
    patterns = [re.compile(retired.pattern) for retired in decision.retired]
    for path in decision.retired_in:
        assert any(p.search(_text(path)) for p in patterns), (
            f"{path} is excused from {decision.setting}'s retired copies but holds none; "
            "drop it from retired_in"
        )


def test_every_rail_that_pays_out_takes_the_one_minimum():
    import provider_payouts

    paying = {rail.name for rail in decisions.PAYOUT_RAILS if rail.pays_out}
    assert paying == set(provider_payouts.METHODS), (
        "billing/decisions.py PAYOUT_RAILS and provider_payouts.METHODS disagree on "
        "which rails pay out"
    )
    for rail in decisions.PAYOUT_RAILS:
        if rail.pays_out:
            assert re.search(
                r"\bminimum_micros\(", _text(rail.module)
            ), f"the {rail.name} rail pays out without provider_payouts.minimum_micros"


@pytest.mark.parametrize("rail", decisions.PAYOUT_RAILS, ids=lambda r: r.name)
def test_no_rail_decides_a_minimum_of_its_own(rail):
    own = re.compile(
        r"_MIN_PAYOUT|PAYOUT_MIN\b|MIN_WITHDRAWAL|\b(?:12|20)_000_000\b"
        r"|def\s+\w*min\w*_payout\w*\s*\(|^\s*\w*MIN\w*PAYOUT\w*\s*="
    )
    found = [
        f"{rail.module}:{number}: {line.strip()}"
        for number, line in enumerate(_text(rail.module).splitlines(), 1)
        if own.search(line)
    ]
    assert not found, f"the {rail.name} rail keeps its own minimum:\n" + "\n".join(found)


def test_the_payout_variables_seed_and_compare_only():
    """The startup check reads the payout variables through one table."""
    from billing_terms import BOOTSTRAP_VARIABLES

    names = {
        re.sub(r"^\\b|\\b$", "", retired.pattern)
        for decision in decisions.DECISIONS
        for retired in decision.retired
        if retired.pattern.startswith(r"\bXCELSIOR_PAYOUT") or "WISE_MIN" in retired.pattern
    }
    assert names == set(BOOTSTRAP_VARIABLES)
    for name, (setting, _parse) in BOOTSTRAP_VARIABLES.items():
        assert setting in decisions.by_setting(), name


def test_operational_limits_are_not_pricing_settings():
    import price_book

    for limit in decisions.OPERATIONAL_LIMITS:
        assert limit.why and limit.home
        assert limit.name not in price_book.CONFIG_FIELDS


def test_each_billing_number_not_yet_in_the_config_lives_where_the_registry_says():
    """Known and named, so moving or copying one is noticed and registered."""
    import price_book

    for pending in decisions.NOT_YET_IN_THE_CONFIG:
        assert pending.why and pending.decides and pending.lives_in, pending.name
        assert pending.name not in price_book.CONFIG_FIELDS, pending.name
        for path, text in pending.lives_in:
            assert text in (ROOT / path).read_text(encoding="utf-8"), (
                f"{pending.name}: {path} no longer writes {text!r}; register where it lives now "
                "in decisions.NOT_YET_IN_THE_CONFIG, or the decision it became"
            )


#: Copy that cannot read the database and types a billing number in a sentence:
#: published docs, the MCP server's text and the legal terms. The written copy
#: (``core/billing_terms_in_force.json``) follows production's config, so after
#: a config change and its snapshot each figure here that differs fails until
#: the sentence is rewritten in the same release.
_PROSE = (
    "api/fern/pages/",
    "api/support_docs/",
    "api/mcp/src/",
    "api/mcp-cli/",
    "api/wizard/src/",
    "api/frontend/src/",
    "api/templates/",
    "llms.txt",
)
_WORDS = {"one": 1, "une": 1, "two": 2, "deux": 2, "three": 3, "trois": 3, "seven": 7, "sept": 7}
_FIGURES = {
    # setting: (sentence, the copy's value as the sentence states it)
    "payout_first_hold_s": (
        r"first (?:withdrawal|payout)[^.;\n]{0,60}?\b(\d+|one|two|three|seven)[- ]days?",
        lambda t: t.payout_first_hold_s // 86_400,
    ),
    "payout_minimum_micros": (
        r"(?:withdrawals? (?:start|minimum)|minimum (?:withdrawal|payout)|smallest "
        r"(?:withdrawal|payout)|payouts? start)[^.;\n]{0,30}?\$\s?(\d+(?:\.\d\d)?)",
        lambda t: t.payout_minimum_micros / 1_000_000,
    ),
    "min_credit_purchase_micros": (
        r"(?:smallest|minimum) (?:top-?up|deposit)[^.;\n]{0,30}?\$\s?(\d+(?:\.\d\d)?)",
        lambda t: t.min_credit_purchase_micros / 1_000_000,
    ),
    "failure_credit_hours": (
        r"cr[ée]dit (?:of up to|pouvant atteindre) (\w+) (?:hours?|heures?)",
        lambda t: t.failure_credit_hours,
    ),
    "volume_storage_rate_micros": (
        r"\$\s?(0\.\d+)\s?(?:CAD )?(?:per|/) ?GB",
        lambda t: t.volume_storage_rate_micros / 1_000_000,
    ),
}


def _stated(raw: str) -> float:
    return float(_WORDS.get(raw.lower(), raw))


def test_every_billing_number_the_prose_types_is_the_written_copy_of_the_config():
    from billing_terms import load_in_force_copy

    terms = load_in_force_copy().terms
    files = [
        path
        for path in _files()
        if path.startswith(_PROSE)
        and not re.search(r"__tests__|\.test\.|/tests?/|generated|/sdk/", path)
        and path.endswith((".ts", ".tsx", ".mdx", ".md", ".txt", ".html", ".json"))
    ]
    found: dict[str, set[str]] = {setting: set() for setting in _FIGURES}
    wrong = []
    for path in files:
        text = (ROOT / path).read_text(encoding="utf-8")
        for setting, (sentence, value) in _FIGURES.items():
            for match in re.finditer(sentence, text, re.IGNORECASE):
                found[setting].add(path)
                if _stated(match.group(1)) != value(terms):
                    line = text.count("\n", 0, match.start()) + 1
                    wrong.append(f"{path}:{line}: {match.group(0)!r} (the copy: {value(terms)})")
    assert not wrong, "copy that types a billing number the config no longer has:\n" + "\n".join(
        wrong
    )
    # The scan still sees the sentences it was written for.
    assert {
        "api/fern/pages/billing.mdx",
        "api/mcp/src/tools/descriptions.ts",
        "api/mcp/src/tools/diagnostics.ts",
    } <= found["payout_first_hold_s"]
    assert "api/fern/pages/billing.mdx" in found["payout_minimum_micros"]
    assert "api/fern/pages/billing.mdx" in found["min_credit_purchase_micros"]
    assert {
        "api/frontend/src/lib/i18n/en.ts",
        "api/frontend/src/lib/i18n/fr.ts",
        "api/frontend/src/lib/i18n/en-public.ts",
        "api/frontend/src/lib/i18n/fr-public.ts",
    } <= found["failure_credit_hours"]


def test_the_support_docs_quote_the_minimum_top_up_xcel_ai_reads_filled():
    import release_facts

    raw = (ROOT / "api/support_docs/payments.mdx").read_text(encoding="utf-8")
    assert "The smallest top-up is {minimumTopUp};" in raw
    assert f"The smallest top-up is {release_facts.minimum_top_up()};" in release_facts.render(raw)
