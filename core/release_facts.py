"""Figures and versions the product quotes in more than one place.

Each value is read from the one file that decides it, so a copy cannot drift:

- the MCP tool count: ``api/mcp/tool-surface.json``, which ``npm run
  surface:update`` writes from the server's code. Prose quotes it rounded down
  to the ten, as "80+ tools" (``{mcpToolCountFloor}+``), so the claim stays
  true as tools are added; only machine-read surfaces carry the exact count;
- the Xcel AI tool count: the assistant's own tool list;
- a package version: that package's manifest;
- the wizard release every instruction pins, and the SPIRE release:
  ``install.sh``'s pin lines;
- the number of host verification checks ("7 checks"): the length of
  ``VERIFICATION_CHECKS`` in ``hosts/verification.py``;
- the founding cohort ("the first 25 outside hosts"): ``FOUNDING_COHORT_SIZE``
  here, the one place it is decided. ``core/badges.py`` awards the founding
  badge from it;
- the take rate and what a host keeps ("Xcelsior keeps 20%, hosts keep 80%"):
  the pricing config in force (``pricing_configs``, read by
  ``billing/take_rate.py``), through its written copy
  ``core/take_in_force.json`` (``core/take_terms.py``), since this module runs
  with ``core`` alone on its path. While the ladder is on with levels set to
  different takes, no one figure is every host's: :func:`take_rate_pct` and
  :func:`host_keep_pct` refuse. Copy that quotes the share uses
  :func:`host_keep_figure` ("80%", or "80% to 88%" while the levels differ) or
  :func:`host_keep_terms` (a sentence naming each level's), so it is true in
  both states and never refuses to generate. Most copy names no figure at all
  and points to the billing page, which is written from the config in force;
- a provider's first-withdrawal hold ("7 days"), the smallest withdrawal
  ("$20"), the smallest top-up ("$5.00"), the volume rate and the renter's
  host-failure credit hours: settings in the pricing config in force
  (``pricing_configs``, migration 224), through their written copy
  ``core/billing_terms_in_force.json`` (``core/billing_terms.py``), written
  from the database like the take's;
- the currency ("CAD"): ``CURRENCY`` in ``billing/money.py``, the one place
  the code names it, until the pricing engine's ``pricing_config`` holds it;
- the figures the help page (``/faq``) quotes: the payout days of each ladder
  tier and the drops that cost a tier (``hosts/ladder.py``), the most GPUs one
  machine reports (``hosts/gpu_telemetry.py``), the verification bars, waits
  and the job-failure pause (``VERIFICATION_THRESHOLDS`` in
  ``hosts/verification.py``), and a renter's host-failure credit
  (its hours from the pricing config as above; its limits from
  ``billing/host_failures.py``, the defaults a deployment runs with unless its
  environment sets others);
- what a support ticket may be, its categories and the longest subject and
  message (``core/support_tickets.py``), which the ticket form holds to.

Code reads these functions. Text that is served (``llms.txt``) holds
placeholders such as ``{mcpToolCount}`` and is rendered when it is read. Files
that cannot read anything at run time (the frontend build, the registry's
``server.json``) get their copy written by
``api/scripts/generate_release_facts.py``, and a test fails when a copy is not
what that script would write.

To fill the placeholders in a document by hand (a launch draft, a deck)::

    python3 core/release_facts.py render path/to/draft.md
"""

from __future__ import annotations

import ast
import json
import re
import sys
import tomllib
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Callable, NamedTuple

from billing_terms import BillingTermsCopy, cad, days
from billing_terms import load_in_force_copy as load_billing_terms_copy
from take_terms import BP, LEVELS, InForceCopy, load_in_force_copy, pct

if TYPE_CHECKING:  # the packet mode reads billing/snapshot_contract.py only when used
    from snapshot_contract import BillingSnapshot, Feature

ROOT = Path(__file__).resolve().parents[1]

MCP_SURFACE = ROOT / "api" / "mcp" / "tool-surface.json"
API_PROJECT = ROOT / "pyproject.toml"
MCP_SERVER_PACKAGE = ROOT / "api" / "mcp" / "package.json"
MCP_CLI_PACKAGE = ROOT / "api" / "mcp-cli" / "package.json"
INSTALLER = ROOT / "api" / "scripts" / "install.sh"
VERIFICATION = ROOT / "hosts" / "verification.py"
WORKER_AGENT = ROOT / "workers" / "worker_agent.py"
MONEY = ROOT / "billing" / "money.py"
LADDER = ROOT / "hosts" / "ladder.py"
GPU_TELEMETRY = ROOT / "hosts" / "gpu_telemetry.py"
HOST_FAILURES = ROOT / "billing" / "host_failures.py"
SUPPORT_TICKETS = ROOT / "core" / "support_tickets.py"

#: How many outside host accounts make the founding cohort: the first this many
#: admitted, by admission time, with Xcelsior's own accounts left out (plan
#: R33, D7). Founding is a permanent badge and title, not a tier floor.
FOUNDING_COHORT_SIZE = 25

_WIZARD_PIN = re.compile(r'^readonly WIZARD_PACKAGE="(@xcelsior-gpu/wizard@\d+\.\d+\.\d+)"$', re.M)


@lru_cache(maxsize=None)
def _manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def mcp_tool_count() -> int:
    """Tools the hosted MCP server publishes to a customer."""
    return len(_manifest(MCP_SURFACE)["tools"])


def mcp_tool_count_floor() -> int:
    """The tool count rounded down to the ten: prose says "80+ tools" from it."""
    return mcp_tool_count() // 10 * 10


def xcel_ai_tool_count() -> int:
    """Tools the in-app assistant can call.

    Imported when asked for: the assistant module is large and imports the
    database layer, which a caller that only wants a version should not pay for.
    """
    from ai_assistant import _build_tools

    return len(_build_tools())


@lru_cache(maxsize=None)
def verification_check_count() -> int:
    """Checks a host must pass to be verified: ``VERIFICATION_CHECKS``' length.

    Read from the source rather than imported: the module imports the host
    metadata layer, which a build that only wants a number should not need.
    """
    tree = ast.parse(VERIFICATION.read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "VERIFICATION_CHECKS" for t in node.targets)
            and isinstance(node.value, ast.List)
        ):
            return len(node.value.elts)
    raise RuntimeError(f"{VERIFICATION} no longer defines VERIFICATION_CHECKS as a list")


def founding_cohort_size() -> int:
    """Outside host accounts in the founding cohort."""
    return FOUNDING_COHORT_SIZE


def _assigned(path: Path, name: str) -> ast.expr:
    """The expression a module assigns to ``name`` at its top level, read without importing it."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return node.value
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == name
            and node.value is not None
        ):
            return node.value
    raise RuntimeError(f"{path} no longer assigns {name}")


@lru_cache(maxsize=None)
def worker_agent_version() -> str:
    """The worker agent's own version (``VERSION`` in ``workers/worker_agent.py``), read without importing it."""
    return str(ast.literal_eval(_assigned(WORKER_AGENT, "VERSION")))


class NoOneTake(RuntimeError):
    """Copy asked for one take while the ladder's levels pay different ones."""


@lru_cache(maxsize=None)
def take_in_force() -> InForceCopy:
    """The take terms in force, as their written copy holds them (``core/take_in_force.json``)."""
    return load_in_force_copy()


def _one_take_bp() -> int:
    terms = take_in_force().terms
    if terms.single_bp is None:
        raise NoOneTake(
            "the ladder is on and its levels pay different takes, so no one take is every "
            "host's: copy names each level's ({takeRatePctOperator}, ...; host_keep_terms())"
        )
    return terms.single_bp


def take_rate_pct() -> int | float:
    """What Xcelsior keeps of every rental, in percent: 20.

    The one take every host pays under the config in force; refused
    (:class:`NoOneTake`) while the ladder's levels pay different takes.
    """
    return pct(_one_take_bp())


def host_keep_pct() -> int | float:
    """What a host keeps of every rental, in percent: 80. Refused like :func:`take_rate_pct`."""
    return pct(BP - _one_take_bp())


def take_rate_pct_by_level() -> dict[str, int | float]:
    """What Xcelsior keeps at each ladder level, in percent."""
    return {level: pct(bp) for level, bp in take_in_force().terms.by_level().items()}


def host_keep_pct_by_level() -> dict[str, int | float]:
    """What a host keeps at each ladder level, in percent."""
    return {level: pct(BP - bp) for level, bp in take_in_force().terms.by_level().items()}


def host_keep_figure(locale: str = "en") -> str:
    """What a host keeps of every rental, as short copy writes it: "80%".

    True for every host in both states of the ladder switch: one figure while
    every host pays the same take, the lowest to the highest level's ("80% to
    88%") while the levels differ. French writes "80 %" and "80 % à 88 %".
    """
    keeps = host_keep_pct_by_level()
    low, high = min(keeps.values()), max(keeps.values())

    def written(value: int | float) -> str:
        return f"{value} %".replace(".", ",") if locale == "fr" else f"{value}%"

    if low == high:
        return written(low)
    return (
        f"{written(low)} à {written(high)}"
        if locale == "fr"
        else f"{written(low)} to {written(high)}"
    )


def _listed(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def host_keep_terms() -> str:
    """What a host keeps, in one sentence that is true for every host.

    One figure while every host pays the same take; each level's while the
    ladder's levels differ.
    """
    if take_in_force().terms.single_bp is not None:
        return (
            f"A host keeps {host_keep_pct()}% of every rental and Xcelsior keeps "
            f"{take_rate_pct()}%: one rate for every host, at every ladder level, from the "
            "first rental."
        )
    keeps = host_keep_pct_by_level()
    return (
        "What a host keeps of every rental rises with its ladder level: "
        + _listed([f"{keeps[level]}% as {_article(level)} {level.title()}" for level in LEVELS])
        + ". Xcelsior keeps the rest, and a run keeps the take it was placed at."
    )


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


@lru_cache(maxsize=None)
def billing_terms_in_force() -> BillingTermsCopy:
    """The billing settings in force, as their written copy holds them (``core/billing_terms_in_force.json``)."""
    return load_billing_terms_copy()


def first_withdrawal_hold_days() -> int | float:
    """How long a provider's first withdrawal waits, in days: 7."""
    return days(billing_terms_in_force().terms.payout_first_hold_s)


def _dollars(micros: int) -> str:
    """A whole amount as "$20", any other as "$12.50"."""
    amount = cad(micros)
    return f"${amount}" if isinstance(amount, int) else f"${amount:.2f}"


def minimum_withdrawal() -> str:
    """The smallest withdrawal, as copy writes it: "$20"."""
    return _dollars(billing_terms_in_force().terms.payout_minimum_micros)


def minimum_withdrawal_amount() -> int | float:
    """The smallest withdrawal as a number, for a page that formats money itself: 20."""
    return cad(billing_terms_in_force().terms.payout_minimum_micros)


def minimum_top_up() -> str:
    """The smallest top-up, as copy writes it: "$5.00"."""
    return f"${cad(billing_terms_in_force().terms.min_credit_purchase_micros):.2f}"


def minimum_top_up_amount() -> int | float:
    """The smallest top-up as a number: 5."""
    return cad(billing_terms_in_force().terms.min_credit_purchase_micros)


def volume_rate_per_gb_month() -> int | float:
    """What a volume costs per GB-month, in CAD, from the written copy of the config in force."""
    return cad(billing_terms_in_force().terms.volume_storage_rate_micros)


def _figure(value: object) -> object:
    """A number as copy shows it: 100.0 is 100; tuples become lists."""
    if isinstance(value, float) and value == int(value):
        return int(value)
    if isinstance(value, (tuple, list)):
        return [_figure(v) for v in value]
    return value


def _weekdays(node: ast.expr) -> list[int]:
    """A weekday tuple as ``hosts/ladder.py`` writes it: a literal, or ``tuple(range(n))``."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "tuple"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Call)
        and isinstance(node.args[0].func, ast.Name)
        and node.args[0].func.id == "range"
    ):
        return list(range(*(int(ast.literal_eval(a)) for a in node.args[0].args)))
    return [int(day) for day in ast.literal_eval(node)]


@lru_cache(maxsize=None)
def payout_weekdays_by_tier() -> dict[str, list[int]]:
    """The weekdays (Monday = 0) automatic withdrawals run at each ladder tier."""
    node = _assigned(LADDER, "PAYOUT_WEEKDAYS")
    if not isinstance(node, ast.Dict):
        raise RuntimeError(f"{LADDER} no longer writes PAYOUT_WEEKDAYS as a dict")
    return {
        str(ast.literal_eval(key)): _weekdays(value)
        for key, value in zip(node.keys, node.values)
        if key is not None
    }


@lru_cache(maxsize=None)
def ladder_demotion() -> dict[str, dict[str, int]]:
    """The dropped jobs, within how many days, that take a tier back down."""
    value = ast.literal_eval(_assigned(LADDER, "DEMOTION"))
    return {str(tier): {"drops": int(d), "days": int(days)} for tier, (d, days) in value.items()}


@lru_cache(maxsize=None)
def max_gpus_per_machine() -> int:
    """The most GPUs one machine's worker reports (``MAX_GPUS_PER_REPORT``)."""
    return int(ast.literal_eval(_assigned(GPU_TELEMETRY, "MAX_GPUS_PER_REPORT")))


def support_ticket_limits() -> dict[str, object]:
    """What a support ticket may be: its categories and the longest subject and message."""
    return {
        "categories": list(ast.literal_eval(_assigned(SUPPORT_TICKETS, "CATEGORIES"))),
        "subjectMax": int(ast.literal_eval(_assigned(SUPPORT_TICKETS, "MAX_SUBJECT"))),
        "bodyMax": int(ast.literal_eval(_assigned(SUPPORT_TICKETS, "MAX_BODY"))),
    }


#: The ``VERIFICATION_THRESHOLDS`` the help page quotes, by their key there.
HELP_THRESHOLDS = (
    "min_network_throughput_mbps",
    "max_network_loss_pct",
    "max_network_jitter_ms",
    "max_gpu_temp_celsius",
    "job_failure_threshold",
    "job_failure_window_sec",
    "reverify_interval_sec",
    "retry_backoff_sec",
    "network_retry_backoff_sec",
    "network_retry_attempts",
    "network_retry_wait_sec",
    "owner_checks_per_hour",
)


@lru_cache(maxsize=None)
def verification_figures() -> dict[str, object]:
    """The verification bars and waits a host reads about, in the units copy uses.

    Read from the source rather than imported, like the check count. Seconds
    become the minutes or hours the copy says.
    """
    node = _assigned(VERIFICATION, "VERIFICATION_THRESHOLDS")
    if not isinstance(node, ast.Dict):
        raise RuntimeError(f"{VERIFICATION} no longer writes VERIFICATION_THRESHOLDS as a dict")
    raw: dict[str, object] = {}
    for key, value in zip(node.keys, node.values):
        name = ast.literal_eval(key) if key is not None else None
        if name in HELP_THRESHOLDS:
            raw[str(name)] = ast.literal_eval(value)
    missing = [name for name in HELP_THRESHOLDS if name not in raw]
    if missing:
        raise RuntimeError(f"{VERIFICATION} no longer sets {', '.join(missing)}")

    def minutes(seconds: object) -> object:
        if isinstance(seconds, (tuple, list)):
            return [minutes(s) for s in seconds]
        return _figure(float(str(seconds)) / 60)

    return {
        "minNetworkThroughputMbps": _figure(raw["min_network_throughput_mbps"]),
        "maxNetworkLossPct": _figure(raw["max_network_loss_pct"]),
        "maxNetworkJitterMs": _figure(raw["max_network_jitter_ms"]),
        "maxGpuTempCelsius": _figure(raw["max_gpu_temp_celsius"]),
        "jobFailureThreshold": _figure(raw["job_failure_threshold"]),
        "jobFailureWindowMinutes": minutes(raw["job_failure_window_sec"]),
        "reverifyIntervalHours": _figure(float(str(raw["reverify_interval_sec"])) / 3600),
        "retryBackoffMinutes": minutes(raw["retry_backoff_sec"]),
        "networkRetryBackoffMinutes": minutes(raw["network_retry_backoff_sec"]),
        "networkRetryAttempts": _figure(raw["network_retry_attempts"]),
        "networkRetryWaitSec": _figure(raw["network_retry_wait_sec"]),
        "ownerChecksPerHour": _figure(raw["owner_checks_per_hour"]),
    }


def _setting_default(path: Path, function: str) -> int:
    """The default a module's ``function`` passes to its ``_setting(name, default)``."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name == function:
            for call in ast.walk(node):
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == "_setting"
                    and len(call.args) == 2
                ):
                    return int(ast.literal_eval(call.args[1]))
    raise RuntimeError(f"{path} no longer gives {function} a _setting default")


@lru_cache(maxsize=None)
def host_failure_credit() -> dict[str, object]:
    """A renter's credit when the machine running a rental fails, and its limits."""
    return {
        "hours": billing_terms_in_force().terms.failure_credit_hours,
        "perWindow": _setting_default(HOST_FAILURES, "credits_per_window"),
        "windowDays": _setting_default(HOST_FAILURES, "credit_window_days"),
        "offerMinutes": _setting_default(HOST_FAILURES, "offer_seconds") // 60,
    }


@lru_cache(maxsize=None)
def api_version() -> str:
    with API_PROJECT.open("rb") as fh:
        return tomllib.load(fh)["project"]["version"]


def package_version(manifest: Path) -> str:
    return _manifest(manifest)["version"]


@lru_cache(maxsize=None)
def wizard_package() -> str:
    """The provider setup wizard every instruction pins: the release install.sh runs.

    Not ``api/wizard/package.json``: the source tree may already carry the next,
    unpublished version, and a pin has to name one people can install.
    install.sh needs the literal anyway (it runs on a provider's host, which has
    no repository), so that line is where the released version is recorded.
    """
    match = _WIZARD_PIN.search(INSTALLER.read_text(encoding="utf-8"))
    if match is None:
        raise RuntimeError(f"{INSTALLER} no longer pins the wizard to a release")
    return match.group(1)


@lru_cache(maxsize=None)
def spire_version() -> str:
    """The SPIRE release: install.sh pins the host agent's tarball (with its
    checksums), and the server images and the rollout script follow it."""
    match = re.search(
        r'^SPIRE_VERSION="(\d+\.\d+\.\d+)"$', INSTALLER.read_text(encoding="utf-8"), re.M
    )
    if match is None:
        raise RuntimeError(f"{INSTALLER} no longer pins SPIRE")
    return match.group(1)


def currency() -> str:
    """The one currency, as ISO 4217 writes it: ``CURRENCY`` in ``billing/money.py``."""
    return str(ast.literal_eval(_assigned(MONEY, "CURRENCY")))


#: Placeholder -> the function that fills it. Only the ones a text uses are
#: computed, so rendering a document that names no assistant count never
#: imports the assistant.
PLACEHOLDERS: dict[str, Callable[[], object]] = {
    "{mcpToolCount}": mcp_tool_count,
    "{mcpToolCountFloor}": mcp_tool_count_floor,
    "{xcelAiToolCount}": xcel_ai_tool_count,
    "{wizardPackage}": wizard_package,
    "{apiVersion}": api_version,
    "{verificationCheckCount}": verification_check_count,
    "{foundingCohortSize}": founding_cohort_size,
    "{takeRatePct}": take_rate_pct,
    "{hostKeepPct}": host_keep_pct,
    **{
        "{takeRatePct" + level.title() + "}": (lambda level=level: take_rate_pct_by_level()[level])
        for level in LEVELS
    },
    **{
        "{hostKeepPct" + level.title() + "}": (lambda level=level: host_keep_pct_by_level()[level])
        for level in LEVELS
    },
    "{hostKeepTerms}": host_keep_terms,
    "{hostKeepShare}": host_keep_figure,
    "{firstWithdrawalHoldDays}": first_withdrawal_hold_days,
    "{minimumWithdrawal}": minimum_withdrawal,
    "{minimumTopUp}": minimum_top_up,
    "{volumeRatePerGbMonth}": volume_rate_per_gb_month,
    "{currency}": currency,
}

_PLACEHOLDER = re.compile(r"\{[A-Za-z]+\}")


def render(text: str) -> str:
    """Fill every known placeholder in ``text``; leave other braces alone."""
    for token in set(_PLACEHOLDER.findall(text)) & PLACEHOLDERS.keys():
        text = text.replace(token, str(PLACEHOLDERS[token]()))
    return text


def frontend_facts() -> dict:
    """What the Next.js build reads. Its build context is ``api/frontend`` only."""
    return {
        "$comment": (
            "Written by api/scripts/generate_release_facts.py from the files that "
            "decide each value (core/release_facts.py names them). Do not edit: "
            "regenerate, and tests/test_release_facts.py fails until you do."
        ),
        "mcpToolCount": mcp_tool_count(),
        "mcpToolCountFloor": mcp_tool_count_floor(),
        "verificationCheckCount": verification_check_count(),
        "wizardPackage": wizard_package(),
        "foundingCohortSize": founding_cohort_size(),
        "hostKeepShare": host_keep_figure(),
        "hostKeepShareFr": host_keep_figure("fr"),
        "takeRatePctByLevel": take_rate_pct_by_level(),
        "hostKeepPctByLevel": host_keep_pct_by_level(),
        "currency": currency(),
        "firstWithdrawalHoldDays": first_withdrawal_hold_days(),
        "minimumWithdrawalAmount": minimum_withdrawal_amount(),
        "minimumTopUpAmount": minimum_top_up_amount(),
        "payoutWeekdaysByTier": payout_weekdays_by_tier(),
        "ladderDemotion": ladder_demotion(),
        "maxGpusPerMachine": max_gpus_per_machine(),
        "verification": verification_figures(),
        "hostFailureCredit": host_failure_credit(),
        "supportTicket": support_ticket_limits(),
    }


# ── Packets: a private template filled from a billing snapshot ─────────
#
# A packet (an investor or partner page, a forecast's numbers page) quotes
# billing figures. Its template is private and never committed; the figures
# come from a Contract B snapshot (``billing/snapshot_contract.py``), and the
# rendered page says at the top which snapshot, config and book they are from.
#
# Figures:
#
#   {{knob:payout_minimum_micros|cad}}     a setting; formats: cad, days, pct
#   {{knob:take_ladder_bp.zenith|pct}}    one entry of a table setting
#   {{rate:standard:RTX 4090:24:PCIe}}    a live book rate per GPU-hour
#   {{rate:standard:H100:80:SXM:hf}}       ... of a high-frequency variant
#
# Nothing that is not live is described as live. The snapshot lists every
# pricing mode, tier and on-or-off switch with its status: live, unbuilt,
# retired or off. A figure whose feature is not live (a rate at a tier not on
# sale, a tier's multiplier, a setting that applies only while a switch that is
# off is on) is refused unless the figure carries that status (``|unbuilt``,
# ``|off``: it renders with "(unbuilt)" or "(off)") or sits in a block of that
# status, ``{{unbuilt}} ... {{/unbuilt}}`` (rendered "Not built yet: ..."),
# ``{{retired}}`` ("Retired: ...") or ``{{off}}`` ("Switched off: ..."). Outside
# a block, prose may not name a feature that is not live: "Reserved" or "Queue
# pricing" while LAUNCH_PRICING_MODES is on-demand only is refused, as is "Pro
# tier" while only the standard tier is sold. A live figure marked otherwise is
# refused too, as a false label.


class PacketRefused(ValueError):
    """A template asks for something the snapshot cannot state truthfully."""


_PACKET_FIGURE = re.compile(r"\{\{\s*([^{}]*?)\s*\}\}")
#: What each status's block says first. Its keys are the contract's statuses
#: that are not live (``snapshot_contract.NOT_LIVE``); a test holds the two equal.
_PACKET_BLOCK_LABEL = {
    "unbuilt": "Not built yet: ",
    "retired": "Retired: ",
    "off": "Switched off: ",
}


def _packet_block_marker() -> re.Pattern[str]:
    statuses = "|".join(map(re.escape, _PACKET_BLOCK_LABEL))
    return re.compile(rf"\{{\{{\s*(/?)({statuses})\s*\}}\}}")


def _packet_formats() -> dict[str, str]:
    """Format name -> the unit a value must be in to take it. Money is written
    in the one currency billing charges in (:func:`currency`)."""
    return {currency().lower(): "micros", "days": "seconds", "pct": "basis points"}


_PACKET_MODE_NOUNS = r"instances?|pricing|rentals?|mode|plans?|capacity|rates?|jobs?|discounts?"


def _packet_decimal(value: int, per: int) -> str | None:
    """``value / per`` written exactly, or None when no finite decimal is exact
    (3600 seconds is 1/24 of a day): a packet never prints a rounded figure."""
    from decimal import Context, Decimal, Inexact

    try:
        # 80 digits hold any 64-bit value over any of the scales here exactly.
        quotient = Context(prec=80, traps=[Inexact]).divide(Decimal(value), Decimal(per))
    except Inexact:
        return None
    text = f"{quotient:f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _packet_dollars(micros: int) -> str:
    """Exact dollars, at least to the cent: ``$13.45``, ``$1.36653``, ``-$0.000005``."""
    text = _packet_decimal(abs(micros), 1_000_000)
    assert text is not None  # a millionth always terminates
    whole, _, cents = text.partition(".")
    return f"{'-' if micros < 0 else ''}${int(whole):,}.{cents.ljust(2, '0')}"


def _packet_formatted(
    value: object, unit: str, fmt: str | None, what: str, snapshot_currency: str
) -> str:
    """``value`` as copy writes it. A value in micros, seconds or basis points
    names its format (``|cad``, ``|days``, ``|pct``): a raw 13450000 in a page
    reads as a number it is not, so nothing is written raw by default."""
    if isinstance(value, dict):
        raise PacketRefused(f"{what} is a table; name one entry, as {what}.<key>")
    formats = _packet_formats()
    if fmt is not None and fmt not in formats:
        raise PacketRefused(f"{what}: unknown format {fmt!r}; use {', '.join(formats)}")
    required = [name for name, scale in formats.items() if scale in unit]
    if fmt is None:
        if required:
            raise PacketRefused(f"{what} is in {unit}: write it as |{required[0]}")
        return str(value).lower() if isinstance(value, bool) else str(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise PacketRefused(f"{what} is not a number; it takes no format")
    if fmt not in required:
        raise PacketRefused(f"{what} is in {unit}, so it cannot be written as {fmt}")
    if fmt == currency().lower():
        if snapshot_currency != currency():
            raise PacketRefused(
                f"{what}: the snapshot's money is {snapshot_currency}, not {currency()}"
            )
        return _packet_dollars(value)
    if fmt == "days":
        days = _packet_decimal(value, 86_400)
        if days is None:
            raise PacketRefused(f"{what} is {value} seconds, which no decimal number of days is")
        return days
    percent = _packet_decimal(value, 100)
    assert percent is not None  # a hundredth always terminates
    return percent + "%"


def _packet_mentions(snapshot: BillingSnapshot) -> list[tuple[Feature, re.Pattern[str]]]:
    """``(feature, pattern)`` for every pricing mode, tier and switch that is not live."""
    found = []
    for feature in snapshot.sellable.features:
        if feature.live:
            continue
        if feature.kind == "pricing_mode":
            words = feature.name.replace("_", " ")
            title = re.escape(words.title())
            noun = rf"(?i:\b{re.escape(words)}[- ](?:{_PACKET_MODE_NOUNS})\b)"
            found.append((feature, re.compile(rf"\b{title}\b|{noun}")))
        elif feature.kind == "tier":
            found.append((feature, re.compile(rf"(?i)\b{re.escape(feature.name)}[- ]tiers?\b")))
        else:
            words = re.sub(r"_on$", "", feature.name).replace("_", "[- ]")
            found.append((feature, re.compile(rf"(?i)\b{words}\b")))
    return found


class _Gate(NamedTuple):
    """A feature a figure depends on; with ``unless``, live only while that feature is not."""

    feature: Feature | None
    unless: bool = False


def _packet_label(
    gates: list[_Gate], what: str, flag: str | None, block: str | None, seen: set[str]
) -> str:
    """The label a figure carries, given every feature it depends on, or :class:`PacketRefused`.

    Each feature that is not live needs the figure marked with its status or set
    in a block of it; a mark must be the status of one of them, else the label
    is false. ``seen`` collects each such status, so a block can show it is
    about something with its status.
    """
    if any(gate.feature is None for gate in gates):  # the contract lists every feature named
        raise PacketRefused(f"{what}: the snapshot does not list a feature it depends on")
    # (what the feature is, whether the figure is live with it, the figure's status)
    states: list[tuple[str, bool, str]] = []
    for feature, unless in gates:
        if feature is None:
            continue
        live = feature.live != unless
        status = ("live" if live else "off") if unless else feature.status
        states.append(
            (f"{feature.name} is {'live' if feature.live else feature.status}", live, status)
        )
    down = [(said, status) for said, live, status in states if not live]
    seen.update(status for _, status in down)
    if flag is not None and flag not in {status for _, status in down}:
        said = ", ".join(said for said, _, _ in states) or "it is in force"
        raise PacketRefused(f"{what}: {said}, not {flag}")
    for said, status in down:
        if status not in (flag, block):
            raise PacketRefused(
                f"{what}: {said}; mark the figure |{status} or put it in a {{{{{status}}}}} block"
            )
    return f" ({flag})" if flag is not None and flag != block else ""


def _packet_figure(body: str, snapshot: BillingSnapshot, block: str | None, seen: set[str]) -> str:
    what = "{{" + body + "}}"
    parts = [part.strip() for part in body.split("|")]
    spec, flags = parts[0], parts[1:]
    statuses = [flag for flag in flags if flag in _PACKET_BLOCK_LABEL]
    formats = [flag for flag in flags if flag not in _PACKET_BLOCK_LABEL]
    if len(statuses) > 1 or len(formats) > 1:
        raise PacketRefused(f"{what}: at most one format and one status")
    flag = statuses[0] if statuses else None
    fmt = formats[0] if formats else None
    kind, _, rest = spec.partition(":")
    sellable = snapshot.sellable
    if kind == "knob":
        setting, _, key = rest.partition(".")
        try:
            knob = snapshot.knob(setting)
        except ValueError as exc:
            raise PacketRefused(f"{what}: {exc}") from exc
        value = knob.value
        if key:
            if not isinstance(value, dict) or key not in value:
                raise PacketRefused(f"{what}: {setting} has no entry {key!r}")
            value = value[key]
        gates: list[_Gate] = []
        if knob.applies_while:
            gates.append(_Gate(sellable.feature("switch", knob.applies_while)))
        if knob.applies_unless:
            gates.append(_Gate(sellable.feature("switch", knob.applies_unless), unless=True))
        if knob.keyed_by_tier and key:
            gates.append(_Gate(sellable.feature("tier", key)))
        label = _packet_label(gates, what, flag, block, seen)
        return _packet_formatted(value, knob.unit, fmt, rest, snapshot.currency) + label
    if kind == "rate":
        fields = rest.split(":")
        high_frequency = fields[-1] == "hf"
        if high_frequency:
            fields = fields[:-1]
        # The model is everything between the tier and the VRAM, so a model
        # whose name holds a colon can still be named.
        if len(fields) < 4 or not re.fullmatch(r"[0-9]+", fields[-2]):
            raise PacketRefused(
                f"{what}: a rate is rate:<tier>:<GPU model>:<VRAM GB>:<form factor>[:hf]"
            )
        tier, model, vram, form = fields[0], ":".join(fields[1:-2]), fields[-2], fields[-1]
        tier_feature = sellable.feature("tier", tier)
        if tier_feature is None:
            raise PacketRefused(f"{what}: no tier {tier!r}")
        label = _packet_label([_Gate(tier_feature)], what, flag, block, seen)
        key = (tier, model, int(vram), form, high_frequency)
        rows = [
            row
            for row in snapshot.price_rows
            if (row.tier, row.gpu_model, row.vram_gb, row.form_factor, row.high_frequency) == key
        ]
        if len(rows) != 1:
            raise PacketRefused(f"{what}: the live book has {len(rows)} such rates, not one")
        rate = _packet_formatted(rows[0].list_rate_micros, "micros", fmt, spec, snapshot.currency)
        return rate + label
    raise PacketRefused(f"{what}: a figure is knob:... or rate:...")


def _packet_line(template: str, at: int) -> int:
    return template.count("\n", 0, at) + 1


def _packet_segments(template: str) -> list[tuple[str | None, int, str]]:
    """``(block status or None, offset, text)`` in order; blocks neither nest nor stay open."""
    segments: list[tuple[str | None, int, str]] = []
    at, inside = 0, None
    for marker in _packet_block_marker().finditer(template):
        closing, status = marker.group(1) == "/", marker.group(2)
        if closing and inside != status:
            raise PacketRefused(
                f"line {_packet_line(template, marker.start())}: {{{{/{status}}}}} closes no "
                f"{{{{{status}}}}} block"
            )
        if not closing and inside is not None:
            raise PacketRefused(
                f"line {_packet_line(template, marker.start())}: blocks do not nest"
            )
        segments.append((inside, at, template[at : marker.start()]))
        at, inside = marker.end(), (None if closing else status)
    if inside is not None:
        raise PacketRefused(f"a {{{{{inside}}}}} block is never closed")
    segments.append((None, at, template[at:]))
    return segments


def render_packet(template: str, snapshot: dict | str | bytes | Path) -> str:
    """``template`` with every figure filled from ``snapshot``, the versions at the top.

    ``snapshot`` is a dict, JSON text or a path, read by
    ``snapshot_contract.load_billing_snapshot``, which refuses any schema
    version but the one this code reads. Raises :class:`PacketRefused` for a
    figure the snapshot does not have, or one that would describe something
    that is not live as live.
    """
    from snapshot_contract import BillingSnapshotError, load_billing_snapshot

    try:
        snap = load_billing_snapshot(snapshot)
    except BillingSnapshotError as exc:
        raise PacketRefused(str(exc)) from exc
    mentions = _packet_mentions(snap)
    out = []
    for block, offset, text in _packet_segments(template):
        prose = _PACKET_FIGURE.sub(lambda m: " " * len(m.group(0)), text)
        seen = {feature.status for feature, pattern in mentions if pattern.search(prose)}
        if block is None:
            for feature, pattern in mentions:
                hit = pattern.search(prose)
                if hit:
                    raise PacketRefused(
                        f"line {_packet_line(template, offset + hit.start())}: {hit.group(0)!r} names "
                        f"{feature.name}, which is {feature.status}; put it in a "
                        f"{{{{{feature.status}}}}} block"
                    )
        # A brace the figures did not take is the template's mistake; a value
        # read from the snapshot (a GPU model's name) may hold braces of its own.
        loose = [at for at in (prose.find("{{"), prose.find("}}")) if at >= 0]
        if loose:
            raise PacketRefused(
                f"line {_packet_line(template, offset + min(loose))}: a figure is not closed: "
                "{{ or }} is left"
            )

        def fill(m: re.Match[str], block: str | None = block, seen: set[str] = seen) -> str:
            try:
                return _packet_figure(m.group(1), snap, block, seen)
            except PacketRefused as exc:
                raise PacketRefused(
                    f"line {_packet_line(template, offset + m.start())}: {exc}"
                ) from exc

        filled = _PACKET_FIGURE.sub(fill, text)
        if block is not None and text.strip() and block not in seen:
            raise PacketRefused(
                f"line {_packet_line(template, offset)}: a {{{{{block}}}}} block names nothing "
                f"that is {block}, so its label would be false"
            )
        if block is not None and filled.strip():
            filled = _PACKET_BLOCK_LABEL[block] + filled.lstrip()
        out.append(filled)
    book = "none live" if snap.book_version is None else str(snap.book_version)
    header = (
        f"Billing figures ({snap.currency}) from snapshot v{snap.schema_version}: "
        f"config {snap.config_version}, book {book}, read {snap.generated_at}.\n\n"
    )
    return header + "".join(out)


_PACKET_USAGE = (
    "usage: python3 core/release_facts.py render FILE\n"
    "       python3 core/release_facts.py packet --snapshot FILE --template FILE [--out FILE]\n"
)


def _packet_main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parents[1]
    for name in ("billing", "core", ""):
        path = str(root / name) if name else str(root)
        if path not in sys.path:
            sys.path.insert(0, path)
    from snapshot_contract import BillingSnapshotError, export_destination, write_atomically

    names, values = argv[::2], argv[1::2]
    if (
        len(argv) % 2
        or len(set(names)) != len(names)
        or not {"--snapshot", "--template"} <= set(names) <= {"--snapshot", "--template", "--out"}
        or any(not value or value.startswith("-") for value in values)
    ):
        sys.stderr.write(_PACKET_USAGE)
        return 2
    options = dict(zip(names, values))
    template, snapshot = Path(options["--template"]), Path(options["--snapshot"])
    try:
        out = (
            export_destination(options["--out"], not_onto=(template, snapshot))
            if "--out" in options
            else None
        )
        page = render_packet(template.read_text(encoding="utf-8"), snapshot)
        if out is not None:
            write_atomically(out, page)
    except (PacketRefused, BillingSnapshotError, OSError, UnicodeDecodeError) as exc:
        sys.stderr.write(f"refused: {exc}\n")
        return 1
    if out is None:
        sys.stdout.write(page)
    return 0


def _main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "render":
        sys.stdout.write(render(Path(argv[1]).read_text(encoding="utf-8")))
        return 0
    if argv[:1] == ["packet"]:
        return _packet_main(argv[1:])
    sys.stderr.write(_PACKET_USAGE)
    return 2


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
