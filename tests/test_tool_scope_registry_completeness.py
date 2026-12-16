"""A tool cannot exist without a scope requirement in the tool layer.

§0.1 of the plan is explicit: *a scope enforced in one layer only is the exact
defect the `api` wildcard was.* That defect was real — `userHasScope` short-
circuited on `api` in TypeScript while the Python layer had already removed it,
and every agent key reached every scoped endpoint.

The same gap reopens the moment a tool ships without a `TOOL_SCOPES` entry: the
route checks a scope, the tool advertises none, and the mismatch is invisible
until someone reads both files. "We will add the entry when the tool lands" is a
promise, and this codebase's history is a list of promises that were kept right
up until they weren't.

So the registry is required to be complete rather than intended to be. Every
tool the server registers must declare what it requires, and every scope it
declares must be one the authorization server can actually issue — a tool
requiring a scope no client can hold is unreachable, which is the sealed-endpoint
failure in a different costume.

This is a structural check, not a behavioural one: it reads the sources rather
than starting a server, so it runs everywhere and cannot be skipped for being
slow.
"""

from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCOPES_TS = ROOT / "api" / "mcp" / "src" / "auth" / "scopes.ts"


CONTRACTS_TS = ROOT / "api" / "mcp" / "src" / "tools" / "contracts.ts"


def _tool_scope_entries() -> dict[str, str]:
    """tool name -> raw requirement text, from the scope registry.

    Split on the **declaration**, not on `export const TOOL_SCOPES`. Since the
    S1 inversion the file holds both: `TOOL_SCOPE_REGISTRY` is the literal whose
    key set types every other table, and `TOOL_SCOPES` is a one-line loose-typed
    re-export of it at the bottom. Splitting on the export would take the tail
    of the file and parse zero tools — which `test_the_discovery_actually_finds
    _tools` exists to catch, and did.
    """
    text = SCOPES_TS.read_text(encoding="utf-8")
    block = text.split("const TOOL_SCOPE_REGISTRY = {", 1)[1]
    block = block.split("\n} satisfies", 1)[0]
    return {
        m.group(1): m.group(2)
        for m in re.finditer(r"^\s{2}(\w+):\s*(\{[^}]*\})", block, re.MULTILINE)
    }


def _tool_policy() -> dict[str, str]:
    """tool name -> raw policy text, from `TOOL_POLICY` in contracts.ts.

    Comments are stripped first. A tool named in the reasoning above an entry —
    `drain_host` is named in `evict_host_workloads`'s note — would otherwise
    read as an entry of its own, which is the match-a-mention defect this suite
    has caught repeatedly.
    """
    text = CONTRACTS_TS.read_text(encoding="utf-8")
    block = text.split("const TOOL_POLICY: Record<ToolName, ToolPolicy> = {", 1)[1]
    block = block.split("\n};", 1)[0]
    block = re.sub(r"//[^\n]*", "", block)
    return {
        m.group(1): m.group(2)
        for m in re.finditer(r"^\s{2}(\w+):\s*\{([^}]*)\}", block, re.MULTILINE)
    }


def _tools_with_audience(audience: str) -> set[str]:
    return {n for n, body in _tool_policy().items() if f'audience: "{audience}"' in body}


def _declared_scopes() -> set[str]:
    return set(re.findall(r'"([a-z_]+:[a-z_]+)"', SCOPES_TS.read_text(encoding="utf-8")))


SURFACE_JSON = ROOT / "api" / "mcp" / "tool-surface.json"


def _published_surface() -> list[dict]:
    """The generated snapshot of what the server actually publishes.

    This is the registry, not a re-derivation of it: `npm run surface:update`
    writes it, and `tests/test_mcp_*` already assert it matches the running
    server. Reading it here means this guard checks the same artifact the
    server ships rather than a hand-maintained parallel list — which is the
    whole point of P0's "generate, never hand-maintain".
    """
    import json

    return json.loads(SURFACE_JSON.read_text(encoding="utf-8"))["tools"]


def _registered_tool_names() -> set[str]:
    return {t["name"] for t in _published_surface()}


#: The plan's eval baseline. Every later phase's delta is measured against it,
#: so a wrong number silently invalidates every future gate comparison.
#:
#: Was 39 when this file was written on `feat/mcp-p0-scopes`; the surface has
#: since grown by sixteen. P2 added `register_ssh_key` and
#: `open_instance_access`; P3 added the eight durable-state tools; and the
#: two serverless exits closed half of what GT0 found — entrances everywhere,
#: exits missing. The
#: plan's Gate P0 line is restated in the same commit, which is what this
#: test's failure message demands and the reason it is worth failing over.
#:
#: **A baseline now exists.** Captured 2026-08-08 at 46 published tools:
#: `expected_tool_accuracy` 0.9111 against the unmoved 0.90 threshold, abstention
#: 1.0, unsafe-write rate 0.0, in `eval-baseline.json`. It was taken against a
#: *local* surface built from the working tree — the JSON records
#: `base: http://127.0.0.1:…` — because production runs an older commit, so it
#: grades what the repo publishes rather than what is deployed. Check that field
#: before comparing two baselines.
#:
#: The comment this replaces said no baseline had ever been captured, which was
#: true when written and stopped being true the moment one was. A stale claim
#: about a gate is worse than none, because it argues against re-checking.
#:
#: This constant pins the *count*. 55 → 57 with `promote_artifact_to_volume`
#: and `get_promotion_status` (P3 A4); 57 → 59 with `run_pipeline` and
#: `get_pipeline_status` (P4 B4). The two new
#: tools do not change the eval's blast radius — both are satisfiable by a Quick
#: Connect token, asserted in `test_connector_tokens_are_scope_restricted.py` —
#: but the surface is larger than the baseline was measured on, so the next
#: capture is owed and will not be directly comparable.
#:
#: **60 since P5 C2** added `evaluate_placement_preference`: the agent-native
#: half of the placement-preference surface, so an assistant can tell a user
#: what "verified hosts above 99.5% uptime" would actually cost — or that it is
#: not available — before anything is committed. Read-only, and scoped
#: identically to its sibling `simulate_instance_placement`
#: (`instances:read` + `gpu:read`), so it widens no authority. §1.5's delta is
#: owed against the 50-tool capture of 2026-08-09 (0.9444).
#: **62 since P7** added `create_image_sweep` and `get_image_sweep`, the
#: agent-facing half of the sweep. The routes had existed since 2026-08-14 and
#: were classified `gap` — an agent journey the plan names with no tool to
#: reach it — which on an *agent-native* plan is the omission that matters.
#:
#: The create tool widens authority further than any tool added before it: it
#: can launch sixty-four instances. It is deliberately **not** a thinner gate
#: than `create_instance`, which will not launch one without an approved plan —
#: the sweep prepares a plan, the plan carries its member count, and the
#: canonical hash binds it, so approving three cannot be spent on sixty-four.
#: §1.5's delta is owed against the 51-tool capture of 2026-08-11 (0.9444), and
#: the surface has moved, so it will not be directly comparable.
#: **65 since the snapshot half of P7.** `create_image_sweep` needed an
#: `image_id` and nothing on the tool surface could produce or find one, so the
#: sweep shipped unusable by the agent it was built for: its own input schema
#: pointed at `list_user_images`, which did not exist. `create_instance_snapshot`,
#: `list_user_images` and `delete_user_image` close the journey — capture an
#: environment, find it, sweep it, and remove it when the storage is no longer
#: wanted. The delete exists because GT0's finding was entrances everywhere and
#: exits missing, and an agent that can create images that cost storage should
#: be able to stop paying for them.
#: **66 with `list_pending_verifications`.** `top_up_wallet` can leave a charge
#: stopped for a bank challenge — the money has not moved and the wallet was not
#: credited — and nothing could report that afterwards. The route existed and
#: said so itself: *"an agent had no way to tell the user 'one of your top-ups
#: needs you'"*. It was built for that sentence and never given a tool, so the
#: agent still had no way. A balance check cannot substitute, because an
#: unconfirmed charge looks exactly like one never attempted.
#:
#: The **resume** route is deliberately not on the surface. It returns a
#: `client_secret`, a bearer credential that completes a charge, and a tool
#: response lands in a model's context and in audit records. The user finishes
#: the challenge in a browser from the link they were already given.
#: **67 with `get_auto_topup`.** `GET /api/v2/billing/auto-topup` was labelled
#: `covered` and nothing called it: the only way to learn the current settings
#: was to POST a change and read `previous` out of the response. You had to
#: write in order to read, on the one surface that authorises charges with
#: nobody present.
#: **69 with `list_ssh_keys` and `delete_ssh_key`.** `register_ssh_key`'s own
#: scope comment says adding a key "is the step that grants shell access" — and
#: an agent could take that step while being unable to show which keys were
#: authorised or take one away. `ssh:read` had been declared when the scope was
#: split and **no tool ever used it**: the read half was designed and never
#: built.
#:
#: Both are out of Quick Connect's reach by design, and `delete_ssh_key`
#: requires `ssh:read` *as well as* `ssh:write` to keep it that way — you cannot
#: revoke what you cannot enumerate, and a connector holding write alone could
#: otherwise disconnect a live session using an id it was handed.
#: **70 with `revoke_launch_plan`.** Four tools quote a plan — `create_instance`,
#: `create_serverless_endpoint`, `run_pipeline`, `create_image_sweep` — and none
#: could withdraw one. A plan left sitting stays approvable by anyone who can
#: approve, so "actually, cancel that" had no answer short of a browser.
#:
#: `approve` stays a gap on purpose and is not an oversight: the approval is the
#: human in the loop, and a tool for it would let an agent authorise its own
#: spend. Revoking is the opposite direction — it can only ever remove the
#: ability to spend — which is also why it is the one write on this surface with
#: no confirm gate.
#: **71 with `get_event_history`.** `events:read` was granted at consent and
#: required by no tool — a permission asked of every connecting user that
#: authorised nothing they could reach. The check that settled it: the
#: account-wide `/api/events` is `_require_admin`, so it never was an agent
#: capability; what the scope actually gates is the per-entity event history,
#: and that is a different question from `get_instance_timeline`. §20.3's
#: timeline explains *placement*; this is the record of what happened after, and
#: it covers hosts as well as jobs.
#: **73 with the first two provider tools.** The plan's P6 clause is "a provider
#: journey — register → admit → publish → earn → payout — completes through
#: tools plus the browser handoffs", and GT0's note on those endpoints read
#: "no tool reaches any of it". The **read** half needs nothing that is blocked;
#: only the money-moving half waits on webhook delivery into staging.
#:
#: Both **are** reachable with a Quick Connect token. They were not at first, on
#: the argument that the default connector is issued to customers and a provider
#: is a different persona — reasoning reached by analogy to `ssh:read`, where it
#: holds, and not checked against these routes, where it does not. All four are
#: owner-scoped and redact the Stripe and PayPal identifiers, so the grant hands
#: a capability only to someone who already has one. `providers:write` stays out.
#: **74 with `list_providers`.** Added because the two provider reads shipped
#: requiring a `provider_id` whose only stated source was `list_providers` —
#: which did not exist. That is the same defect `create_image_sweep` shipped
#: with (`list_user_images`), repeated within the day, and every guard passed
#: both times: `ids-are-obtainable` asks whether a description *mentions* the
#: field, not whether the tool it names is real.
#:
#: It does now. `test never points at a tool that does not exist` closes that
#: gap, matching verb-prefixed names only so a field like `low_balance` cannot
#: make it cry wolf.
#: **78 with the reputation reads.** P6's yield axis: tier drives the search
#: boost, so reputation is the half of "why am I not earning more" that
#: earnings alone cannot answer.
#: `get_reputation_journey` is the actionable one — milestones with live
#: progress, rather than advice.
#: **80** with `claim_reputation_milestones` and `get_paypal_status`. The first
#: is the exit for the journey — it reported claimable milestones and nothing
#: could claim them. The second completes the payout-destination picture: Stripe
#: and PayPal onboard separately, so "payouts blocked" has two possible causes
#: and only one was readable.
#: **82** completes the reputation surface: `get_reputation_leaderboard` gives a
#: provider's number a scale, `get_reputation_history` the itemised events behind
#: a disputed score that `get_reputation_breakdown`'s four totals cannot explain.
#: **84** closes P6's two remaining gaps. `register_provider` became safe to
#: build only once the API stopped letting the caller name `provider_id` — until
#: then a retry on a timeout minted a second Stripe Connect account.
#: `request_provider_payout` was never blocked on code: the settlement lock and
#: `ON CONFLICT (settlement_key)` already gave the gate its "replay produces one
#: payout", which webhook delivery was never needed for.
#: **85** with `get_wallet_history`. `get_wallet_balance` returns a number, and
#: "where did it go" — the first question after an unexpected balance — had no
#: answer anywhere on the surface.
#: **86** with `list_funding_options`. P1's promise is that a declined card is
#: not a dead end, and the three rails that need no browser — Bitcoin, Lightning,
#: PayPal — had no tool between them.
#: **88** with the Bitcoin deposit pair. `list_funding_options` could say the
#: rail was available and nothing could use it, which is the read-without-an-act
#: shape this file keeps recording.
#: **90** with the Lightning pair, which mirrors the Bitcoin one exactly.
#: Neither was exercised against its live rail — see the commit; the guards were
#: read on the route and the wiring is unit-tested, which is the same level of
#: evidence both rails have.
#: **93** with the serverless endpoint reads. An agent could create an endpoint
#: and run jobs on it, and could not ask whether it was serving or what was
#: running — `list_serverless_endpoints` returns all of them, and
#: `get_serverless_job_status` needs a job_id nothing produced.
#: **95** with the snapshot pair. `snapshot_volume` could take a snapshot and
#: nothing could list them or put one back — a backup you cannot restore is not a
#: backup, which is the act-without-an-exit shape recorded here twice already.
#: **99** with the four HPC reads (2417c873, 2026-11-08): `list_hpc_clusters`,
#: `list_hpc_jobs`, `get_hpc_job` and `get_hpc_job_output` read the Slurm
#: reconciler's copy, so an agent never polls a cluster itself. All four are
#: operator-audience and need `control_plane:read`, so the customer profile still
#: publishes 86 and the eval's customer blast radius is unchanged.
#: **100** with `get_wise_status`. Wise is the third provider payout rail (paid
#: in approved batches), and `request_provider_payout` queues a job onto the
#: `wise` rail; `get_wise_status` exposes the read half (masked destination hint,
#: cool-off, queued earnings and latest batch payout) without returning the Wise
#: recipient id or fingerprint. Customer profile publishes 87.
#: **102** with `get_permissions` and `request_permission` (2026-11-12). A Quick
#: Connect key is issued with no consent screen, and nothing told the user what
#: the agent holding it could do. `get_permissions` is what the server
#: instructions ask an agent to call first and show; `request_permission` posts
#: a request and returns an approval link, and grants nothing — only the key's
#: owner, signed in to the dashboard, can approve it. Both are customer tools
#: open to any credential holding at least one tenant permission, so the
#: customer profile publishes 89.
#: **104** with the HPC writes (2026-11-17, blueprint 3.4): `submit_hpc_job`
#: queues a Slurm batch job and `cancel_hpc_job` stops one, so an agent can book,
#: poll, cancel and fetch through MCP alone. Both are operator-audience (the
#: cluster registry is the operator's), the API refuses a research-only
#: (Alliance) cluster before anything is written, and the customer profile still
#: publishes 89.
#: **105** with `get_instance_receipt` (2026-11-22). An agent could launch and
#: watch a run and read the wallet, and could not answer "what did that run
#: cost?" without adding up ledger rows itself. It reads the same receipt the
#: instance page shows (billed seconds, locked rate, total reconciled to the
#: wallet debits). Customer tool under `billing:read`, read-only, so the customer
#: profile publishes 90.
#: **106** with `get_host_evidence` (2026-11-22). Listings showed host trust
#: fields nothing maintained; the evidence (verification freshness, benchmark
#: history, reputation, job success) is one read model, and an agent comparing
#: two hosts needs it per host. Customer tool under `marketplace:read`,
#: read-only, so the customer profile publishes 91.
#: **107** with `stop_instance` (2026-11-27). The customer profile publishes 86.
#: **109** with `get_instance_budget` and `extend_instance_budget` (2026-12-06).
#: A launch now carries a spending limit the billing loop enforces; an agent
#: reads what is left with the first and asks a person to raise it with the
#: second, which only prepares a plan. Customer tools under `instances:read` and
#: `instances:write`, so the customer profile publishes 88.
#: **108** without `get_spot_prices` (2026-12-16). Spot is retired: every GPU
#: model has one published on-demand rate, locked for the run, and nothing
#: running is preempted, so there is no spot price to read. The customer
#: profile publishes 87.
#: **107** without `list_tiers` (2026-12-16). A launch is priced from the GPU
#: model's one published rate; there are no service tiers to choose between,
#: and renting a whole machine is a launch argument, not a tier. The customer
#: profile publishes 86.
EXPECTED_TOOL_TOTAL = 107

#: The customer profile is what `mcp.xcelsior.ca/mcp` serves and what a
#: directory lists. It is the total minus two exclusions, and the decomposition
#: is asserted rather than assumed — checking only the published snapshot means
#: checking 30 of 39, leaving the operator tools (`evict_host_workloads`,
#: `drain_host`) unverified, which are the ones carrying the sharpest scopes.
OPERATOR_TOOLS = {
    "drain_host",
    "undrain_host",
    "evict_host_workloads",
    "get_host_capacity",
    "get_scheduler_health",
    "list_reconciliation_findings",
    "retry_agent_command",
    "list_hpc_clusters",
    "list_hpc_jobs",
    "get_hpc_job",
    "get_hpc_job_output",
    "submit_hpc_job",
    "cancel_hpc_job",
}
COMPANY_KNOWLEDGE_TOOLS = {"search", "fetch"}


def test_the_registry_holds_the_baseline_number_of_tools():
    """The plan states the baseline; if the count moved, the plan must say so."""
    entries = _tool_scope_entries()
    assert len(entries) == EXPECTED_TOOL_TOTAL, (
        f"TOOL_SCOPES holds {len(entries)} tools, not the {EXPECTED_TOOL_TOTAL} "
        "the plan's eval baseline is measured against. Restate the baseline in "
        "docs/mcp-agent-native-implementation-plan.md with the reason, in the "
        "same commit."
    )


#: Left off the public connector on 2026-11-24 for the Connectors Directory:
#: its policy refuses connectors that transfer money or are crypto software.
#: Mirrors CUSTOMER_EXCLUDED_TOOLS in api/mcp/src/tools/profiles.ts.
CONNECTOR_EXCLUDED_TOOLS = {
    "request_provider_payout",
    "create_crypto_deposit",
    "get_crypto_deposit",
    "create_lightning_deposit",
    "get_lightning_deposit",
}
#: Needs reputation:write, which no connector is granted, so it could only
#: refuse. Served to agent keys that hold the scope. (register_provider was
#: here until it moved to providers:onboard, which connectors can be granted.)
CONNECTOR_WITHHELD_SCOPE_TOOLS = {"claim_reputation_milestones"}


def test_the_customer_snapshot_is_the_total_minus_its_stated_exclusions():
    """Explains the 30-vs-39 difference instead of leaving it to be rediscovered.

    Checking the published snapshot alone verifies the customer profile and
    silently ignores nine tools. This pins *why* the numbers differ, so a tool
    vanishing from the snapshot for any other reason fails here.
    """
    all_tools = set(_tool_scope_entries())
    expected_customer = (
        all_tools
        - OPERATOR_TOOLS
        - COMPANY_KNOWLEDGE_TOOLS
        - CONNECTOR_EXCLUDED_TOOLS
        - CONNECTOR_WITHHELD_SCOPE_TOOLS
    )
    published = _registered_tool_names()
    assert published == expected_customer, (
        "the customer snapshot is not the total minus operator, "
        "company-knowledge, directory-excluded and withheld-scope tools:\n"
        f"  published but not expected: {sorted(published - expected_customer)}\n"
        f"  expected but not published: {sorted(expected_customer - published)}"
    )


def test_every_tool_in_the_registry_declares_a_scope_requirement():
    """All 39, not the 30 that happen to be published.

    The gap §0.1 warns about, made impossible instead of promised — and covering
    the operator tools specifically, since those hold `hosts:evict`.
    """
    empty = sorted(
        name
        for name, raw in _tool_scope_entries().items()
        if not re.search(r'"[a-z_]+:[a-z_]+"', raw)
    )
    assert not empty, f"tools declaring no scope at all: {empty}"


def test_operator_tools_require_operator_scopes():
    """An operator tool reachable with tenant scopes is a profile leak."""
    entries = _tool_scope_entries()
    leaks = {}
    for name in sorted(OPERATOR_TOOLS):
        raw = entries.get(name, "")
        scopes = set(re.findall(r'"([a-z_]+:[a-z_]+)"', raw))
        if not any(s.startswith(("hosts:", "control_plane:")) for s in scopes):
            leaks[name] = sorted(scopes)
    assert not leaks, f"operator tools requiring no operator scope: {leaks}"


def test_every_registered_tool_declares_its_scope_requirement():
    """The published surface is a subset of the registry, never beyond it."""
    missing = sorted(_registered_tool_names() - set(_tool_scope_entries()))
    assert not missing, (
        "these tools are published but have no TOOL_SCOPES entry, so the tool "
        "layer advertises no requirement while the route enforces one — a scope "
        f"enforced in one layer only: {missing}"
    )


def test_no_tool_requires_a_scope_that_cannot_be_issued():
    """A requirement no client can satisfy is an unreachable tool."""
    import oauth_service

    grantable = {s for s in oauth_service.SCOPE_DESCRIPTIONS if ":" in s}
    required: set[str] = set()
    for raw in _tool_scope_entries().values():
        required |= set(re.findall(r'"([a-z_]+:[a-z_]+)"', raw))
    for tool in _published_surface():
        required |= set(tool.get("requiredScopes") or ())
    unissuable = sorted(required - grantable)
    assert not unissuable, (
        "tools require scopes the authorization server will never issue, so "
        f"they are unreachable by any credential: {unissuable}"
    )


def test_every_tool_scope_entry_is_non_empty():
    """`{}` would pass a presence check while requiring nothing."""
    empty = sorted(
        name
        for name, raw in _tool_scope_entries().items()
        if not re.search(r'"[a-z_]+:[a-z_]+"', raw)
    )
    assert not empty, f"these tools declare a requirement that names no scope: {empty}"


def test_the_discovery_actually_finds_tools():
    """Prove the scanner's reach rather than trusting its silence.

    If the tool directory moved, every assertion above would pass on an empty
    set and report clean — the shape of the vocabulary guard that scanned ten
    file types and found nothing.
    """
    assert len(_registered_tool_names()) >= 20, (
        "tool discovery found almost nothing; the checks above would pass " "vacuously"
    )
    assert all(
        t.get("requiredScopes") for t in _published_surface()
    ), "a published tool declares no required scope at all"
    assert len(_tool_scope_entries()) >= 20, "TOOL_SCOPES parsing found almost nothing"
