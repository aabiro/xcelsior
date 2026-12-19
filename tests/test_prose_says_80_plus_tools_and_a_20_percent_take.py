"""Prose quotes the tool floor, sells no spot, and names one take rate.

Three rules the published copy has broken before:

* The MCP tool count in prose is the floor, the count rounded down to the ten
  (``release_facts.mcp_tool_count_floor()``), never an exact count and never a
  floor the surface has left behind. A floor typed into copy outlives the count
  it was written from, so copy fills it from ``{mcpToolCountFloor}``.
* Spot is not sold. There is no spot, no bidding and no preemption: once a run
  starts, no host and no other customer can take its GPU away. The public docs
  (Fern, support docs, the README and ``llms.txt``) do not offer spot
  instances, spot prices or ``pricing_mode: "spot"``.
* What a host keeps is decided by the pricing config in force, and the public
  docs type no share. A percentage beside "keep", "cut", "fee" or
  "commission" appears only inside the terms the release facts generator
  writes (the billing page's provider terms and the earn page's deal) and in
  ``llms.txt``'s placeholders, so a take change or the ladder switch never
  leaves a doc stating an old or a single share.

Changelogs record what each release had, generated specs and manifests are
written by tools, and tests quote the patterns they forbid; none is scanned.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import release_facts as facts

ROOT = Path(__file__).resolve().parents[1]

#: Not prose: history by design, generated output, machine-read manifests, and
#: the tests that name what they forbid.
NOT_PROSE = (
    ":!**/CHANGELOG.md",
    ":!CHANGELOG.md",
    ":!**/package-lock.json",
    ":!**/openapi*.json",
    ":!api/mcp/tool-surface.json",
    ":!**/server*.json",
    ":!tests/**",
)

#: The docs people and agents read to learn what Xcelsior sells.
PUBLIC_DOCS = (
    "api/fern/pages/*.mdx",
    "api/support_docs/*.mdx",
    "README.md",
    "llms.txt",
)


def _grep(pattern: str, *pathspec: str) -> list[str]:
    out = subprocess.run(
        ["git", "grep", "-nIE", pattern, "--", *pathspec],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode not in (0, 1):
        raise RuntimeError(out.stderr)
    return [line for line in out.stdout.splitlines() if line]


def _tracked(*pathspec: str) -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "--", *pathspec],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [ROOT / line for line in out.stdout.splitlines() if line]


# ── the tool floor ───────────────────────────────────────────────────

_TYPED_FLOOR = re.compile(
    r"\b(\d+)\+[ -]?(?:MCP |customer |scoped |published |agent )?(?:tools|outils)\b", re.I
)


def test_a_typed_tool_floor_is_the_current_floor() -> None:
    floor = facts.mcp_tool_count_floor()
    hits = []
    for line in _grep(r"[0-9]+\+[ -]?([A-Za-z]+ )?([Tt]ools|[Oo]utils)\b", ".", *NOT_PROSE):
        text = line.split(":", 2)[2]
        hits += [line for m in _TYPED_FLOOR.finditer(text) if int(m.group(1)) != floor]
    assert not hits, f"say {floor}+ tools ({{mcpToolCountFloor}}+ where text is rendered):\n" + (
        "\n".join(hits)
    )


def test_the_floor_is_the_count_rounded_down_to_the_ten() -> None:
    count = facts.mcp_tool_count()
    floor = facts.mcp_tool_count_floor()
    assert floor % 10 == 0 and floor <= count < floor + 10, (count, floor)


# ── spot is not sold ─────────────────────────────────────────────────

#: Spot as a product: the word itself (not "spot-check", "sweet spot", "on the
#: spot", or a negation such as "no spot market"), an interruptible or
#: preemptible instance, and the spot pricing mode or endpoints.
_SPOT = re.compile(
    r"(?<![\w/-])spot(?![\w-]*check)(?![\w])"
    r"|/spot-prices"
    r"|pricing_mode\W{0,4}spot"
    r"|\binterruptible\b|\bpreemptible\b",
    re.I,
)
_NOT_SOLD = re.compile(r"(?:\b(?:no|not|never|nor)|sweet|on the)\s+$", re.I)


def test_the_public_docs_do_not_sell_spot() -> None:
    hits = []
    for path in _tracked(*PUBLIC_DOCS):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for m in _SPOT.finditer(line):
                if m.group(0).lower() == "spot" and _NOT_SOLD.search(line[: m.start()]):
                    continue
                hits.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()[:140]}")
    assert not hits, "spot is retired; the docs sell on-demand only:\n" + "\n".join(hits)


# ── one take rate ────────────────────────────────────────────────────

#: Words that make a percentage a statement about what Xcelsior or a host keeps.
_TAKE_WORDS = re.compile(
    r"\b(?:keeps?|kept|commission|take rate|platform (?:cut|fee|share)|(?:the|a|its) cut"
    r"|cut of|fees?|host share|provider share|revenue share)\b",
    re.I,
)
_PERCENT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s?%")
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")


def _cells(line: str) -> list[str]:
    return line.strip().strip("|").split("|")


def _percent_contexts(text: str):
    """Yield (line number, percentage, the words that give it meaning).

    Prose: the sentence the percentage is in. A table cell: the cell
    and its column's header, so "**85%**" under "You keep" is read as a keep.
    """
    lines = text.splitlines()
    header: list[str] | None = None
    for n, line in enumerate(lines, 1):
        is_row = line.lstrip().startswith("|")
        if not is_row:
            header = None
        elif n < len(lines) and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[n]):
            header = _cells(line)
        if is_row and header is not None:
            for i, cell in enumerate(_cells(line)):
                for m in _PERCENT.finditer(cell):
                    yield n, m.group(1), cell + " " + (header[i] if i < len(header) else "")
            continue
        for sentence in _SENTENCE_END.split(line):
            for m in _PERCENT.finditer(sentence):
                yield n, m.group(1), sentence


def _generator():
    import importlib.util

    path = ROOT / "api/scripts/generate_release_facts.py"
    spec = importlib.util.spec_from_file_location("generate_release_facts", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _outside_the_written_terms(text: str) -> str:
    """The text with each block the generator writes blanked, line count kept."""
    generator = _generator()
    for begin, end in (
        (generator.BILLING_BEGIN, generator.BILLING_END),
        (generator.EARN_BEGIN, generator.EARN_END),
    ):
        start, stop = text.find(begin), text.find(end)
        if 0 <= start < stop:
            text = text[:start] + "\n" * text.count("\n", start, stop) + text[stop:]
    return text


def test_the_public_docs_type_no_share_outside_the_written_terms() -> None:
    hits = []
    for path in _tracked(*PUBLIC_DOCS):
        text = _outside_the_written_terms(path.read_text(encoding="utf-8"))
        for n, value, context in _percent_contexts(text):
            if _TAKE_WORDS.search(context):
                hits.append(f"{path.relative_to(ROOT)}:{n}: {value}% in {context.strip()[:140]!r}")
    assert not hits, (
        "A public doc types what a host keeps. Point to the billing page, or put the "
        "sentence in the generator's written terms:\n" + "\n".join(hits)
    )


def test_the_take_rate_check_reads_tables_and_prose() -> None:
    """The scanner sees a keep in a table column and leaves uptime alone."""
    table = "| Tier | Paid | You keep |\n|---|---|---|\n| Operator | 99.5% uptime | **85%** |\n"
    found = [(v, bool(_TAKE_WORDS.search(c))) for _, v, c in _percent_contexts(table)]
    assert found == [("99.5", False), ("85", True)]
    prose = "Hosts keep 85% to start. Measured uptime is 99.9% this month on every GPU host we run."
    flagged = [v for _, v, c in _percent_contexts(prose) if _TAKE_WORDS.search(c)]
    assert flagged == ["85"]


def test_the_wizard_quotes_the_servers_take_rate() -> None:
    """The wizard runs on a host without the repository, so it carries a written copy."""
    flow = (ROOT / "api/wizard/src/wizard-flow.ts").read_text(encoding="utf-8")
    assert 'import { HOST_KEEP_SHARE } from "./take-rate.generated.js";' in flow
    assert "export { HOST_KEEP_SHARE };" in flow
    written = (ROOT / "api/wizard/src/take-rate.generated.ts").read_text(encoding="utf-8")
    share = re.search(r'^export const HOST_KEEP_SHARE = "([^"]+)";$', written, re.M)
    assert share, "api/wizard/src/take-rate.generated.ts no longer names the share"
    assert share.group(1) == facts.host_keep_figure()
    for source in (ROOT / "api/wizard/src").glob("*.ts*"):
        if source.name == "take-rate.generated.ts" or ".test." in source.name:
            continue
        text = source.read_text(encoding="utf-8")
        assert not re.search(r"\bkeeps? \d+ ?%|\d+ ?% of every rental", text), source.name
