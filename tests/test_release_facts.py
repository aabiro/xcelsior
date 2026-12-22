"""Every count and version the product quotes comes from one file.

`core/release_facts.py` names the file that decides each value. Code reads it;
served text renders placeholders from it; the few files that cannot read
anything at run time get a copy from `api/scripts/generate_release_facts.py`,
checked here. What remains (base-image and SPIRE pins in Dockerfiles and compose
files, values drawn into images) is held to its source by a test below.

How this came about: `llms.txt` told agents 87 MCP tools for a week after the
surface reached 89, while the website said 89. The website's number was right
only because someone remembered to edit a default in TypeScript and its twin in
`.env.example`, and an environment override could still have put a third number
on the page. The MCP server reported 2.0.0 while its registry entry said 2.0.2.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import tomllib
from pathlib import Path

import release_facts as facts

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "api" / "frontend"
LAUNCH_KIT = FRONTEND / "public" / "brand-system" / "assets" / "social" / "mcp-launch"


def _generator():
    spec = importlib.util.spec_from_file_location(
        "generate_release_facts", ROOT / "api" / "scripts" / "generate_release_facts.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tracked(*pathspec: str) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--", *pathspec],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in out.stdout.splitlines() if line]


# ── the sources ──────────────────────────────────────────────────────


def test_each_fact_reads_the_file_that_decides_it() -> None:
    surface = json.loads((ROOT / "api/mcp/tool-surface.json").read_text())
    assert facts.mcp_tool_count() == len(surface["tools"]) > 0
    with (ROOT / "pyproject.toml").open("rb") as fh:
        assert facts.api_version() == tomllib.load(fh)["project"]["version"]
    server = json.loads((ROOT / "api/mcp/package.json").read_text())
    assert facts.package_version(facts.MCP_SERVER_PACKAGE) == server["version"]
    installer = (ROOT / "api/scripts/install.sh").read_text()
    assert f'readonly WIZARD_PACKAGE="{facts.wizard_package()}"' in installer
    assert f'SPIRE_VERSION="{facts.spire_version()}"' in installer


def test_the_help_page_quotes_the_figures_the_code_runs(monkeypatch) -> None:
    """The /faq answers read these from release-facts.json; each is the code's own value.

    The payout and failure-credit figures are settings in the pricing config
    (migration 224), quoted from its written copy; the copy follows production's
    config, so the startup check, not this test, compares it with a database.
    """
    from gpu_telemetry import MAX_GPUS_PER_REPORT
    from host_failures import credit_window_days, credits_per_window, offer_seconds
    from ladder import DEMOTION, PAYOUT_WEEKDAYS
    from billing_terms import load_in_force_copy
    from verification import VERIFICATION_THRESHOLDS as T

    terms = load_in_force_copy().terms

    for name in (
        "XCELSIOR_HOST_FAILURE_OFFER_SEC",
        "XCELSIOR_HOST_FAILURE_CREDITS_PER_WINDOW",
        "XCELSIOR_HOST_FAILURE_CREDIT_WINDOW_DAYS",
    ):
        monkeypatch.delenv(name, raising=False)
    assert facts.payout_weekdays_by_tier() == {k: list(v) for k, v in PAYOUT_WEEKDAYS.items()}
    assert facts.ladder_demotion() == {
        tier: {"drops": drops, "days": days} for tier, (drops, days) in DEMOTION.items()
    }
    assert facts.max_gpus_per_machine() == MAX_GPUS_PER_REPORT
    assert facts.first_withdrawal_hold_days() == terms.payout_first_hold_s / 86_400
    assert facts.minimum_withdrawal_amount() == terms.payout_minimum_micros / 1_000_000
    figures = facts.verification_figures()
    assert figures["minNetworkThroughputMbps"] == T["min_network_throughput_mbps"]
    assert figures["maxNetworkLossPct"] == T["max_network_loss_pct"]
    assert figures["maxNetworkJitterMs"] == T["max_network_jitter_ms"]
    assert figures["maxGpuTempCelsius"] == T["max_gpu_temp_celsius"]
    assert figures["jobFailureThreshold"] == T["job_failure_threshold"]
    assert figures["jobFailureWindowMinutes"] == T["job_failure_window_sec"] / 60
    assert figures["reverifyIntervalHours"] == T["reverify_interval_sec"] / 3600
    assert figures["retryBackoffMinutes"] == [s / 60 for s in T["retry_backoff_sec"]]
    assert figures["networkRetryBackoffMinutes"] == [s / 60 for s in T["network_retry_backoff_sec"]]
    assert figures["networkRetryAttempts"] == T["network_retry_attempts"]
    assert figures["networkRetryWaitSec"] == T["network_retry_wait_sec"]
    assert figures["ownerChecksPerHour"] == T["owner_checks_per_hour"]
    assert facts.host_failure_credit() == {
        "hours": terms.failure_credit_hours,
        "perWindow": credits_per_window(),
        "windowDays": credit_window_days(),
        "offerMinutes": offer_seconds() // 60,
    }


def test_the_ticket_form_holds_to_the_limits_the_ticket_api_enforces() -> None:
    """The form's categories and longest subject and message are support_tickets' own."""
    import support_tickets as st

    assert facts.support_ticket_limits() == {
        "categories": list(st.CATEGORIES),
        "subjectMax": st.MAX_SUBJECT,
        "bodyMax": st.MAX_BODY,
    }


def test_render_fills_known_placeholders_and_leaves_other_braces() -> None:
    text = "{mcpToolCount} tools, {wizardPackage}, api {apiVersion}, and {notAFact}"
    assert facts.render(text) == (
        f"{facts.mcp_tool_count()} tools, {facts.wizard_package()}, "
        f"api {facts.api_version()}, and {{notAFact}}"
    )


def test_llms_txt_holds_placeholders_and_renders_them_all() -> None:
    """Agents read the MCP floor ("80+ customer tools") and what a host keeps from it.

    What a host keeps is ``{hostKeepTerms}``, a sentence true under any take in
    force: ``/llms.txt`` and the support chat render this file while the API
    runs, so it names no single take that stops being every host's when the
    ladder's levels differ.
    """
    raw = (ROOT / "llms.txt").read_text()
    for token in ("{mcpToolCountFloor}", "{xcelAiToolCount}", "{wizardPackage}", "{hostKeepTerms}"):
        assert token in raw, token
    assert "{mcpToolCount}" not in raw, "prose quotes the floor, not the exact count"
    for one_figure in ("{takeRatePct}", "{hostKeepPct}"):
        assert one_figure not in raw, f"{one_figure} cannot render while the levels differ"
    rendered = facts.render(raw)
    assert not re.search(
        r"\{(?:" + "|".join(t.strip("{}") for t in facts.PLACEHOLDERS) + r")\}", rendered
    )
    assert f"{facts.mcp_tool_count_floor()}+ customer tools" in rendered
    assert f"{facts.xcel_ai_tool_count()} tools across" in rendered
    prose = " ".join(rendered.split())
    assert facts.host_keep_terms() in prose


def test_llms_txt_renders_while_the_ladders_levels_take_different_shares(monkeypatch) -> None:
    from take_terms import InForceCopy, TakeTerms

    ladder = {"operator": 2000, "veteran": 1800, "elite": 1500, "zenith": 1200}
    monkeypatch.setattr(
        facts, "take_in_force", lambda: InForceCopy(TakeTerms(2000, True, ladder), 99)
    )
    prose = " ".join(facts.render((ROOT / "llms.txt").read_text()).split())
    assert "88% as a Zenith" in prose and "80% as an Operator" in prose


# ── the written copies ───────────────────────────────────────────────


def test_generate_release_facts_copies_are_current() -> None:
    """The currency gate for `api/scripts/generate_release_facts.py`."""
    stale = [str(p.relative_to(ROOT)) for p in _generator().stale()]
    assert not stale, f"stale copies: {stale}. Run `python3 api/scripts/generate_release_facts.py`."


def test_the_registry_entry_names_the_versions_in_the_manifests() -> None:
    entry = json.loads((ROOT / "api/mcp/server.json").read_text())
    cli = json.loads((ROOT / "api/mcp-cli/package.json").read_text())
    assert entry["version"] == facts.package_version(facts.MCP_SERVER_PACKAGE)
    assert [p["version"] for p in entry["packages"] if p["identifier"] == cli["name"]] == [
        cli["version"]
    ]


# ── no hand-typed copies ─────────────────────────────────────────────


def test_no_tracked_file_types_either_tool_count() -> None:
    """A count followed by "tools" is a copy; it should be a placeholder or a read.

    The plan doc keeps a dated count history, changelogs record what each
    release had, and this module's docstring tells how a typed count went
    stale; none claims to be current.
    """
    history = {"api/docs/mcp-agent-native-implementation-plan.md", "tests/test_release_facts.py"}
    counts = "|".join(sorted({str(facts.mcp_tool_count()), str(facts.xcel_ai_tool_count())}))
    out = subprocess.run(
        [
            "git",
            "grep",
            "-nIE",
            rf"\b({counts})[ -](MCP |customer |scoped |published |agent )?(tools|outils|Tools|Outils)\b",
            "--",
            ".",
            ":!**/package-lock.json",
            ":!**/CHANGELOG.md",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    hits = [line for line in out.stdout.splitlines() if line.split(":", 1)[0] not in history]
    assert not hits, "typed tool counts:\n" + "\n".join(hits)

    # Prose says the floor ("80+ tools"); a floor the count has left behind is
    # as stale as a typed count.
    floor = facts.mcp_tool_count_floor()
    typed_floor = (
        r"\b([0-9]+)\+[ -]?(MCP |customer |scoped |published |agent )?(tools|outils|Tools|Outils)\b"
    )
    out = subprocess.run(
        [
            "git",
            "grep",
            "-nIE",
            typed_floor,
            "--",
            ".",
            ":!**/package-lock.json",
            ":!**/CHANGELOG.md",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    stale = [
        line
        for line in out.stdout.splitlines()
        if line.split(":", 1)[0] not in history
        and any(int(n) != floor for n, *_ in re.findall(typed_floor, line.split(":", 2)[2]))
    ]
    assert not stale, f"typed tool floors other than {floor}+:\n" + "\n".join(stale)


def test_the_website_reads_the_count_and_has_no_override() -> None:
    config = (FRONTEND / "src/lib/mcp-tool-count.ts").read_text()
    assert 'from "./release-facts.json"' in config
    assert not re.search(r"=\s*\d+;", config), "a typed default is a second source"
    for path in ("docker-compose.yml", ".env.example", "README.md", "api/frontend/Dockerfile"):
        assert "NEXT_PUBLIC_MCP_TOOL_COUNT" not in (ROOT / path).read_text(), path


def test_translations_say_the_tool_floor_never_the_exact_count() -> None:
    """Copy says "80+ tools": the floor holds as tools are added, an exact count does not."""
    for locale in ("en", "fr"):
        for suffix in ("", "-public"):
            text = (FRONTEND / f"src/lib/i18n/{locale}{suffix}.ts").read_text()
            entry = re.search(r'"home\.cmp_agents_x":\s*"([^"]*)"', text)
            assert entry and "{mcpToolCountFloor}" in entry.group(1), (locale, suffix)
            assert "{mcpToolCount}" not in text, (locale, suffix)


def test_static_docs_do_not_quote_a_tool_count() -> None:
    """Fern, the support docs and the README cannot render placeholders, so they
    say the floor ("80+ tools") or nothing, never an exact count."""
    floor = facts.mcp_tool_count_floor()
    for relative in (
        "README.md",
        "api/fern/pages/mcp.mdx",
        "api/fern/pages/llm-integration.mdx",
        "api/support_docs/mcp.mdx",
    ):
        text = (ROOT / relative).read_text()
        assert not re.search(
            r"\b\d+[ -](?:MCP tools|customer tools|tool reference|tools across)\b", text
        ), relative
        for typed in re.findall(r"\b(\d+)\+ (?:\w+ )?tools\b", text):
            assert int(typed) == floor, f"{relative}: {typed}+ tools, the floor is {floor}"


def test_version_literals_live_only_in_their_manifests() -> None:
    api = (ROOT / "api/api.py").read_text()
    assert "version=api_version()" in api
    assert not re.search(r'(?:version=|get_tracer\("xcelsior\.api",\s*)"\d+\.\d+\.\d+"', api)
    assert not re.search(r"\bv\d+\.\d+\.\d+\b", (ROOT / "core/cli.py").read_text().splitlines()[1])
    for relative in (
        "api/mcp/src/server.ts",
        "api/mcp/src/index.ts",
        "api/mcp/src/observability/tracing.ts",
        "api/mcp/src/protocol-smoke.ts",
    ):
        text = (ROOT / relative).read_text()
        assert "PACKAGE_VERSION" in text, relative
        assert not re.search(
            r'version:\s*"\d+\.\d+\.\d+"|getTracer\("[^"]+",\s*"\d', text
        ), relative
    assert not re.search(r'protocol:\s*"\d{4}-', (ROOT / "api/mcp/src/index.ts").read_text())


# ── copies that cannot read: held to the source ──────────────────────


def test_launch_kit_images_show_the_current_count() -> None:
    """Pixels cannot read a file. When this fails, run
    api/frontend/scripts/build-mcp-launch-kit.mjs, which re-cuts the images
    named in baked-in.json and updates the values there."""
    baked = json.loads((LAUNCH_KIT / "baked-in.json").read_text())
    tools = json.loads((ROOT / "api/mcp/tool-surface.json").read_text())["tools"]
    # Three images say the floor ("80+ tools"), as prose does, so a new tool
    # does not stale them; the tools/list screenshot lists every tool, so its
    # split (which sums to the exact count) is held below.
    floor = baked["mcpToolCountFloor"]
    assert floor["value"] == facts.mcp_tool_count_floor(), floor["images"]
    read_only = sum(1 for t in tools if t["annotations"].get("readOnlyHint"))
    destructive = sum(1 for t in tools if t["annotations"].get("destructiveHint"))
    split = baked["toolsListSplit"]
    assert (split["readOnly"], split["destructive"], split["other"]) == (
        read_only,
        destructive,
        len(tools) - read_only - destructive,
    ), split["images"]
    for section in ("mcpToolCountFloor", "toolsListSplit", "capturedOnly"):
        for image in baked[section]["images"]:
            assert (LAUNCH_KIT / f"{image}.png").is_file(), image


def test_one_node_base_image_for_every_node_build() -> None:
    pins = {}
    for relative in ("api/frontend/Dockerfile", "api/mcp/Dockerfile"):
        text = (ROOT / relative).read_text()
        match = re.search(r"^ARG NODE_IMAGE=(\S+)$", text, re.M)
        assert match, relative
        assert "@sha256:" in match[1], f"{relative}: pin the digest"
        froms = re.findall(r"^FROM (\S+)", text, re.M)
        assert froms and all(f == "${NODE_IMAGE}" for f in froms), (relative, froms)
        pins[relative] = match[1]
    assert len(set(pins.values())) == 1, pins


def test_every_spire_reference_names_the_installers_release() -> None:
    version = facts.spire_version()
    seen = 0
    for relative in _tracked("api/infra/**", "docker-compose*.yml", "api/scripts/**"):
        text = (ROOT / relative).read_text(errors="replace")
        for found in re.findall(r"spiffe/spire-(?:server|agent):([0-9][^\s\"']*)", text):
            seen += 1
            assert found == version, f"{relative}: SPIRE {found}, install.sh pins {version}"
    assert seen >= 3
    rollout = (ROOT / "api/infra/spire/rollout-enrollment.sh").read_text()
    assert "scripts/install.sh" in rollout and "spire-server:${SPIRE_VERSION" in rollout


def test_ci_service_images_agree() -> None:
    images = set()
    for relative in _tracked(".github/workflows/*.yml"):
        images.update(re.findall(r"image:\s*(postgres:\S+)", (ROOT / relative).read_text()))
    assert len(images) == 1, images


def test_the_desktop_app_has_one_version() -> None:
    desktop = ROOT / "api" / "desktop"
    npm = json.loads((desktop / "package.json").read_text())["version"]
    tauri = json.loads((desktop / "src-tauri" / "tauri.conf.json").read_text())
    assert tauri["version"] == "../package.json", "Tauri reads the version from package.json"
    with (desktop / "src-tauri" / "Cargo.toml").open("rb") as fh:
        assert tomllib.load(fh)["package"]["version"] == npm


def test_the_assistant_builds_its_host_prompts_while_the_ladders_levels_differ(monkeypatch):
    """The assistant reads the take when it builds a prompt, never when it is imported.

    A single take read at import would stop the API from starting once the
    ladder's levels take different shares; the prompts name each level's.
    """
    import ai_assistant
    from take_terms import InForceCopy, TakeTerms

    ladder = {"operator": 2000, "veteran": 1800, "elite": 1500, "zenith": 1200}
    monkeypatch.setattr(
        facts, "take_in_force", lambda: InForceCopy(TakeTerms(2000, True, ladder), 99)
    )
    pricing = ai_assistant._prompt_pricing({})
    summary = ai_assistant._prompt_provider_summary({})
    for prompt in (pricing, summary):
        assert "88% as a Zenith" in prompt, prompt
        assert "same at every" not in prompt
    assert "88% as Zenith" in pricing and "a bigger share" in pricing


def test_the_support_docs_quote_the_volume_rate_and_type_none() -> None:
    """Migration 224 gave the volume rate one home; the pages Xcel AI reads quote it."""
    for name in ("payments.mdx", "volumes.mdx"):
        text = (ROOT / "api/support_docs" / name).read_text(encoding="utf-8")
        assert "${volumeRatePerGbMonth} CAD per GB-month" in text, name
    typed = re.compile(r"\$\d+(?:\.\d+)? CAD per GB-month")
    for rel in _tracked("api/support_docs/*.mdx", "api/fern/pages/*.mdx", "llms.txt"):
        assert not typed.search((ROOT / rel).read_text(encoding="utf-8")), rel


def test_xcel_ai_reads_every_doc_with_its_figures_filled(monkeypatch) -> None:
    """The corpus quotes the figures in force, never a placeholder, and follows the copy."""
    import dataclasses

    import ai_assistant
    from billing_terms import BillingTermsCopy, load_in_force_copy

    docs = dict(ai_assistant.collect_public_docs())
    for source, text in docs.items():
        assert not set(facts._PLACEHOLDER.findall(text)) & facts.PLACEHOLDERS.keys(), source
    rate = facts.volume_rate_per_gb_month()
    assert f"${rate} CAD per GB-month" in docs["support_docs/volumes.mdx"]
    assert f"**${rate} CAD per GB-month**" in docs["support_docs/payments.mdx"]

    written = load_in_force_copy()
    changed = BillingTermsCopy(
        dataclasses.replace(written.terms, volume_storage_rate_micros=45_000),
        written.config_version + 1,
    )
    monkeypatch.setattr(facts, "billing_terms_in_force", lambda: changed)
    docs = dict(ai_assistant.collect_public_docs())
    assert "$0.045 CAD per GB-month" in docs["support_docs/volumes.mdx"]
