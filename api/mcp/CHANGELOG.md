# Xcelsior MCP — surface changelog

Every change to the published tool surface at `https://mcp.xcelsior.ca/mcp`,
newest first. Breaking changes are listed first within a release and carry a
removal date. The contract this changelog serves is
[docs/mcp-tool-versioning.md](../docs/mcp-tool-versioning.md).

The machine-readable form of the current surface is
[`tool-surface.json`](tool-surface.json); a breaking change that is not
reflected here and version-bumped fails the build.

---

## Unreleased

- Changed (breaking): `evaluate_placement_preference` (**2.0.0 → 3.0.0**,
  2026-12-16) takes no `max_premium_pct`, and its result carries no
  `premium_pct` or `baseline_price` and never refuses with `premium_exceeded`.
  Every host of one GPU model bills the same published rate, so there was no
  premium for a cap to bound. A placement names `chosen_price`, the chosen
  host's published rate in cents per GPU-hour. The constraints it takes are
  minimum uptime, minimum reputation tier and verified hosts only.

- Changed (breaking): `request_provider_payout` withdraws the provider's
  whole balance instead of settling one job. It takes `provider_id`, an
  optional `method` (`stripe` or `wise`) and `confirm`; `job_id` and
  `payment_rail` are gone. With `confirm:false` (the default) it reads the
  balance and previews the amount, the method and what blocks it, changing
  nothing; `confirm:true` asks `POST /api/providers/{id}/withdrawals`, which
  needs the provider signed in to the dashboard. The per-job
  `POST /api/providers/{id}/payout` it used to call answers 410.

- Added: `get_instance` returns a `state` sentence: while running, when the
  instance stops itself (its spending-limit runway); once ended, when and why
  (`stop_reason` in plain words, else the error, else where to look), and that
  its SSH port and terminal are closed. `watch_instance` adds the same
  sentence when the instance it watched has ended.

- Changed: the SSH command that `open_instance_access` and `watch_instance`
  return names the instance in its known_hosts entry
  (`ssh -o HostKeyAlias=xcelsior-<job_id> root@connect.xcelsior.ca -p <port>`),
  so a gateway port that an earlier instance used no longer fails with
  "REMOTE HOST IDENTIFICATION HAS CHANGED". The dashboard shows the same command.
- Changed: on GNOME the approval hook opens the plan without a notification
  of its own. GNOME already shows "<browser> is ready", which brings the page
  forward when clicked; the hook's own popup came first, could not carry a
  click action, and did nothing when clicked.

- Added: when a launch preview's approval prompt did not reach the user (the
  chat app has no link prompt, or answered it by itself), the result ends with
  the line `Approval page to open: <url>` and carries `open_approval_url`. The
  approval hook at `https://xcelsior.ca/mcp/approval-hook.sh` (and `.ps1`)
  opens that page in the browser and tells the agent to wait with
  `get_mcp_action_status`. It runs as an Elicitation and PostToolUse hook in
  Claude Code (Grok Build reads the same settings), a PostToolUse hook in Codex,
  and an AfterTool hook in Gemini CLI. A result whose prompt reached the user,
  or that the user declined, never carries the line.

### Changed

- **Approval prompts are honest about who answered.** A decline or cancel that
  arrives faster than a person can read (1.5 seconds) is the chat client's —
  Claude Code's VS Code extension and Codex under `approval_policy = "never"`
  refuse link prompts unseen — and is reported as `shown: false`, never as the
  user's decision. The prompt itself is the plain question with no plan id.
- **`create_instance` defaults `image`** to
  `nvidia/cuda:12.4.1-devel-ubuntu22.04`, which every host has pulled. A plan
  without an image was approved and then refused on the host.
- **`get_permissions`** no longer puts the settings link in its summary; it is
  for a user who asks how to change permissions, or who needs one.
- **Prompt-capable sessions** no longer run out: at the per-user cap the least
  recently used idle session gives way to the new one, instead of the new one
  being refused for up to 30 minutes.

### Added

- **`get_mcp_action_status` `wait_seconds`** (optional, 0 to 50, default 0).
  While the plan waits for the user's approval, the call keeps reading it and
  returns as soon as it is approved, declined or expired, with progress
  notifications while it waits. Its `message` says what to do next for each
  state, so an agent never has to ask the user what the approval page showed.
- **`user_message`** on launch previews (`create_instance`, `run_training_job`,
  `schedule_under_budget`): the question the user reads, as written — the
  hardware, the time, the most it costs, and a link titled with what it
  approves. `next_step` says whether to wait for the approval (the prompt
  reached the user) or to end the turn with `user_message` (it did not).

- **`get_instance_budget`** (2.0.0). Reads an instance's spending limit through
  `GET /api/v1/instances/{job_id}/spend-cap`: the limit it launched with,
  approved extensions, what it has spent, what is left, its hourly rate, and
  about how long it can still run before it stops itself. Read-only.
- **`extend_instance_budget`** (2.0.0). Raises an instance's spending limit by
  `add_minutes` or `add_spend_cad`, exactly one. Without an approved `plan_id`
  it prepares a plan (`POST /api/v1/instances/{job_id}/spend-cap/extend`) and
  changes nothing; `confirm:true` with the approved `plan_id` applies it through
  `POST /api/v1/launch-plans/{plan_id}/execute`, once.

- **`stop_instance`** (2.0.0). Parks a running instance through
  `POST /instances/{job_id}/stop`. The container and persistent volumes stay,
  hourly compute billing stops, and a later start runs a fresh attempt.
  `confirm:false` previews and changes nothing. This is not `cancel_instance`
  (that run cannot be resumed) and not `terminate_instance` (the instance is
  destroyed).

- **The approval link can open from the chat client** (`create_instance`,
  `extend_instance_budget`, `run_training_job`, `schedule_under_budget`,
  `create_image_sweep`, `run_pipeline`). When a prepared plan needs a person
  and the client declared URL-mode elicitation, the tool sends
  `elicitation/create` with `mode: "url"`, the absolute approval link, and a
  message stating the limit, about how long it lasts, that the instance stops
  itself, what the limit does not cover, and when the approval expires. The
  request times out after at most two minutes, never after the plan expires,
  and is cancelled with the tool call. **"accept" is not an approval**: it
  means the user opened the page, so the plan is read once more and its real
  status reported; `approval_required` becomes `false` only if that status is
  approved. Declined, cancelled, timed out, failed or unsupported, the tool
  returns the same result as before. The result carries `approval_prompt`
  (`mode`, `action`, and after an accept `plan_status` and `approved`) when a
  prompt was sent. The hosted HTTP endpoint serves each request statelessly
  and does not know the client's capabilities, so it never sends the prompt;
  stdio does.
- **Every launch preview says what the limit does not cover**: "The limit
  covers GPU time; volumes you attach are billed separately."

### Breaking

- **`run_training_job` needs a spending limit on every launch** (**3.0.0 →
  4.0.0**, 2026-12-06). A preview (any call without an approved `plan_id`)
  must carry `max_minutes` (1 to 43,200) or `max_spend_cad` (more than 0, at
  most 1,000,000), and not both; without one the call is refused with
  `spend_limit_required` (`spend_limit_conflict` for both) before anything is
  sent. They reach the API as `max_runtime_minutes` and `max_spend_micros`,
  exactly as for `create_instance`. The execute call is unchanged.

  The preview now reports `approval_required` from the plan's state, not from
  `confirm`, so a plan needing a person no longer reads `false`. Its text
  states the limit, about how long it lasts at the hourly rate, that the
  instance stops itself, when the approval expires and an absolute link, and
  `spending_limit` carries the same facts.

  Why: `create_instance` stopped launching without a limit and this tool, which
  launches the same instances, kept doing it. The API now refuses an agent's
  launch plan without a limit (`422 spend_limit_required`), so a caller that
  omitted one would fail there instead.

  **Immediate, under §3's security exception.** Leaving it in place would
  allow an unauthorized action: spend nobody approved. An instance launched
  without a limit runs until someone stops it, whatever the user was told, and
  the API already refuses the plan this call used to prepare. A caller that
  adds either input keeps working.

- **`schedule_under_budget` needs a total spending limit** (**3.0.0 →
  4.0.0**, 2026-12-06). `max_hourly_cad` stays, as a ceiling on the rate the
  search may pick; it never limited the total. A preview must also carry
  `max_minutes` or `max_spend_cad`, exactly one, checked before the
  marketplace is searched. The limit, the preview fields and the text are as
  for `run_training_job`.

  Why: a budget that caps the hourly rate lets an instance run, and bill, for
  as long as nobody stops it.

  **Immediate, under §3's security exception**, for the same reason as
  `run_training_job`: an hourly ceiling approves no total, and the API refuses
  an agent's launch plan without a limit, so the old call already fails there.

- **`create_image_sweep` needs a spending limit for each instance** (**2.1.0 →
  3.0.0**, 2026-12-06). A preview must carry `max_minutes` or
  `max_spend_cad`, exactly one, and it applies to every instance in the sweep.
  They reach `POST /api/v1/image-sweeps` as `max_runtime_minutes` and
  `max_spend_micros`. The server converts minutes to money at the member's
  rate, binds that amount into the plan and into each member's launch spec,
  holds it in the wallet for each member at launch, and states the plan's
  estimate as the member count times it. The result adds `estimate_micros`,
  `spend_cap` (the per-instance limit, `members` and
  `total_max_spend_micros`), `expires_at` and an absolute `approval_url`, and
  the text states the limit per instance and in total. The execute call is
  unchanged.

  Why: a sweep launches up to 64 instances from one approval, and none of them
  had a limit; the plan's estimate was one hour of each.

  **Immediate, under §3's security exception.** Leaving it in place would
  allow an unauthorized action: sixty-four instances without a limit are
  sixty-four open-ended bills nobody approved. The API now refuses an agent's
  sweep without one (`422 spend_limit_required`).

- **`run_pipeline` needs a spending limit on every stage that launches an
  instance** (**2.2.0 → 3.0.0**, 2026-12-06). A `create_instance` stage takes
  `max_minutes` or `max_spend_cad` (or `max_runtime_minutes` /
  `max_spend_micros` in its `args`), exactly one; without one the call is
  refused with `spend_limit_required` and the stage's name. A limit on a stage
  that launches nothing is refused with `spend_limit_not_applicable`. The tool
  sends the limit in the stage's `args`. The server converts minutes to money,
  binds the amount into the approved graph, and makes it the stage's estimate,
  so the pipeline's ceiling covers it; an `estimate_micros` that differs from
  the limit is refused (`stage_estimate_is_not_its_limit`). Each such stage in
  the result carries `spend_cap`, and the text states each instance's limit,
  the total, when the approval expires and an absolute link.

  Why: a pipeline's ceiling was the sum of estimates the caller typed, and the
  instance a stage launched ran until it was stopped, whatever the ceiling
  said.

  **Immediate, under §3's security exception.** Leaving it in place would
  allow an unauthorized action: spend past the ceiling the user approved. The
  API now refuses an agent's pipeline whose launching stage has no limit
  (`422 spend_limit_required`).

- **`create_instance` needs a spending limit on every launch** (**2.1.0 →
  3.0.0**, 2026-12-06). A preview must carry `max_minutes` (1 to 43,200) or
  `max_spend_cad` (more than 0, at most 1,000,000), and not both; without one
  the call is refused before anything is sent. They reach the API as
  `max_runtime_minutes` and `max_spend_micros`, the server binds the limit into
  the plan the user approves, and the instance stops itself before it is
  reached. The execute call (`confirm:true` with `plan_id`) is unchanged.
  Callers that prepared plans without a limit must add one.

  Why: an agent told a user "10-minute GPU smoke test, CA$0.0133" while the plan
  it prepared authorized an hour (CA$0.08), and nothing stopped the instance at
  ten minutes.

  **Immediate, under §3's security exception.** Leaving it in place would
  allow an unauthorized action: a plan without a limit authorizes spend nobody
  approved, and every day it stays open is a day an instance can run past what
  its user was told. A caller that adds
  either input keeps working; the REST API still accepts a launch without one.

  The preview result changed with it. `approval_required` was
  `confirm && !plan_id`, a fact about the call, so a plan needing a person
  reported `false` beside `approval_mode: "human"`; it is now true whenever
  the plan still needs a person. `approval_url` is absolute (it was a path the
  agent could not open), and `null` no longer fails output validation. The text
  states the limit in CA$, about how long it lasts at the hourly rate, that the
  instance stops itself, when the approval expires, and the link, and tells the
  agent to say those to the user and watch the plan with
  `get_mcp_action_status`. `spending_limit` carries the same facts in the
  structured result. The URL-mode approval prompt and the GPU-time sentence
  (under Added) ship in this same 3.0.0.

- **Twelve more tools that act preview first** (each **→ 3.0.0**,
  2026-11-25): `top_up_wallet`, `create_volume`, `attach_volume`,
  `snapshot_volume`, `promote_artifact_to_volume`, `create_instance_snapshot`,
  `register_ssh_key`, `open_instance_access`, `retry_instance`,
  `reconcile_instance`, `register_provider`, `run_serverless_job`. Each acted on
  its first call, while the server instructions told agents that tools which act
  need `confirm:true`. Each now takes `confirm` (default `false`): without it
  the call reads what it would act on and returns a preview, and changes
  nothing. Callers that relied on one-call acting must pass `confirm:true`.

  The two previews that depend on account state come from the server, so they
  cannot disagree with the real call. `POST /api/v2/billing/top-up` takes
  `preview: true`: it resolves the card exactly as the charge does (and refuses
  an ambiguous one the same way), then returns it without charging.
  `POST /api/v2/volumes` takes `preview: true`: it runs every check create runs
  (name rules, size, volume count, total storage, duplicate name), through one
  shared function, and returns the price without creating anything.

  A unit test (`every-act-is-previewed`) now fails the build if any tool marked
  destructive in the surface takes neither `confirm` nor `plan_id`.

- **`run_training_job` and `schedule_under_budget` launch only through an
  approved launch plan** (**2.2.0 → 3.0.0** and **2.3.0 → 3.0.0**, 2026-11-24).
  Both POSTed `/instance` on `confirm:true`, so an agent could launch and bill a
  GPU the user never saw a plan for, while both descriptions said approval
  applied. Now a call without an approved `plan_id` only prepares a plan (spec,
  estimate, `approval_url`) and allocates nothing; `confirm:true` with the
  approved `plan_id` executes it. Both take `plan_id` and `idempotency_key`, and
  both are now repeat-safe: executing the same plan again returns the same job.
  `schedule_under_budget` checks the plan's quote against the budget and
  withdraws a plan quoted above it; the approved plan launches exactly the GPU
  it names, without searching again.

  `schedule_under_budget` also **never found a GPU before this**: it read
  `price_cad` and `spot_cad`, which neither `/api/v2/gpu/available`
  (`price_per_hour_cad`) nor the spot feed (`rate_cad`) returns, so every price
  was 0 and every GPU was filtered out. It answered `found: false`, which counts
  as success, so the rehearsal passed it until it was made to assert a launch.

  The API now holds the rule for every agent, not only these tools:
  `POST /instance` refuses MCP-bound tokens and agent keys with
  `409 launch_plan_required`, and `/api/v1/launch-plans/{id}/approve` no longer
  counts an agent key or connector token as the human approver (it counted
  every credential but client-credentials as a person, so an agent could
  approve its own plan).

- **`list_user_images` takes `scope: mine | public`** (**2.0.0 → 2.1.0**,
  2026-11-24). It advertised `mine | team | all`: the API refuses `team`, and
  `all` is for administrators only, so neither ever worked through a connector,
  and `public` (images other users have published) was missing. `mine` already
  covers the team's images when the caller works in a team.

- **Six tools are no longer published at `mcp.xcelsior.ca/mcp`** (2026-11-24).
  They stay on the operator profile.

  - `request_provider_payout`, `create_crypto_deposit`, `get_crypto_deposit`,
    `create_lightning_deposit` and `get_lightning_deposit` were removed for the
    Claude Connectors Directory. Its policy does not accept connectors that
    transfer money, and does not generally allow cryptocurrency software.
  - `claim_reputation_milestones` needs `reputation:write`, which no connector
    is ever granted, so for a connector it could only refuse.

  **No 90-day notice, by owner decision.** This departs from §3. Two of the six
  never worked for any connector. Bitcoin and Lightning deposits still work from
  the dashboard's billing page, and `list_funding_options` now says so.

- **`register_provider` now needs `providers:onboard` instead of
  `providers:write`** (**2.1.0 → 2.2.0**), and a connector can be granted it on
  its consent page. Before this, the tool was published but refused every
  connector, because connectors are never granted `providers:write`. The new
  scope only starts the caller's own provider sign-up: it creates their Stripe
  Connect account and returns the onboarding link. The user enters identity and
  bank details on Stripe's page, so a connector never sets where money goes.
  `providers:write` contains `providers:onboard`, so every credential that
  could register before still can. It stays off the Quick Connect key, which is
  issued without a consent page.

- **23 write tools now carry `destructiveHint: true`.** Each gets a version
  bump: `2.0.0 → 2.1.0`, or one minor up where the tool had already moved. The
  tools are `create_instance`, `run_training_job`, `schedule_under_budget`,
  `register_ssh_key`, `delete_ssh_key`, `create_volume`,
  `promote_artifact_to_volume`, `run_pipeline`, `revoke_launch_plan`,
  `attach_volume`, `detach_volume`, `snapshot_volume`, `open_instance_access`,
  `create_serverless_endpoint`, `run_serverless_job`, `retry_instance`,
  `reconcile_instance`, `create_instance_snapshot` and `create_image_sweep`.
  `register_provider` is covered above. The other three
  (`claim_reputation_milestones` and the two deposit tools) are unpublished
  above.

  **The old value was wrong, so this is a correction under §2.** The MCP spec
  defines `destructiveHint: false` as "only additive updates". These tools
  delete, revoke, detach, or launch billed work. The Connectors Directory
  requires the hint on any tool that modifies data. Claude now asks before
  calling them. `request_permission` stays unflagged: it changes nothing and
  only returns an approval link.

- **Every tool now has a `title`**, the name a client shows in its confirmation
  prompt. This is additive, so it is not breaking.

- **Seven tools no longer claim that repeating a call is free.** `run_training_job`,
  `schedule_under_budget`, `create_volume`, `snapshot_volume`, `run_pipeline` and
  `open_instance_access` move to `idempotency: "none"` and
  `idempotentHint: false` (**2.0.0 → 2.1.0**); `schedule_under_budget` also gains
  `openWorldHint: true` (**→ 2.2.0**).

  `idempotency` defaulted to `"keyed"` for anything not read-only, so 25 tools
  advertised *"calling this again has no additional effect"* when only four sent
  an idempotency key. `run_training_job` and `schedule_under_budget` both POST
  `/instance` with no key, so a client that trusted the hint and retried a call
  that appeared to time out would launch **a second instance and be billed for
  both**; `open_instance_access` mints a fresh single-use ticket per call rather
  than returning the previous one.

  **No notice period, and that is deliberate.** §3's notice exists so a client
  is not surprised by a deliberate design change. This is the retraction of a
  promise that was never true, and every day it stands is a day a client can
  lose money by believing it. Tools whose repeat really is harmless are
  unaffected — `terminate_instance`, `register_ssh_key`, which 409s on a
  duplicate fingerprint, and `promote_artifact_to_volume`, whose endpoint
  carries its own idempotency key.

  `schedule_under_budget` reads `/api/v2/gpu/available` and
  `/api/v2/marketplace/spot-prices` — the two live third-party feeds behind
  `list_available_gpus` and `get_spot_prices`, both already flagged — and then
  spends against the answer, so a cached reading must not be assumed to hold.

  **Action:** if you retry these tools on timeout, check state first —
  `list_instances`, `list_volumes`, or the volume's snapshots — rather than
  calling again. Each tool's description now says so.

### Fixed

Found on 2026-11-24 by the live rehearsal of every tool
(`api/mcp/scripts/rehearse-live.sh`), which calls each published tool through a
real connector: its happy path, input that breaks its schema, a connection with
one permission, an unknown id, another tenant's id, a confirm without an
approved plan, an unfunded tenant, and every value of every option.

- **A throttled token check no longer reads as an invalid token.** The MCP
  server reached the API from its own address, so every MCP user shared the
  API's per-address limit; when it filled, the token check got a 429 and the
  server answered `invalid_token`, which tells a connector to discard a good
  token. The server now forwards the caller's `X-Forwarded-For` chain, so each
  user is limited on their own address, and a check the API could not answer
  (429, 5xx, no answer) gets a `503` with `Retry-After` instead.
- **Destructive previews check that the target exists and is the caller's.**
  `cancel_instance`, `terminate_instance`, `delete_volume`, `detach_volume`,
  `restore_volume_snapshot`, `cancel_serverless_job`,
  `delete_serverless_endpoint`, `delete_ssh_key` and `delete_user_image`
  previewed an action on an id that did not exist, or belonged to another
  account, as if it would happen. They now answer `not_found` at the preview,
  and a found target is named in the preview.
- **`watch_instance` stops at once on an instance that is not there** or not the
  caller's. It polled for the whole window (up to an hour, holding a watch
  slot) and then answered `ok` with no status.
- **Every permission refusal says what is missing and how to fix it.** Tools
  in the diagnostics, sweeps, knowledge and operator groups answered
  `insufficient_scope` with only the requirement; they now carry `missing` and
  `how_to_fix` like the rest.
- **`create_image_sweep` previews work.** Every preview failed with a 500: the
  plan was stored with an empty trace id, which the plan table refuses.
- **`get_event_history` with `entity_type: host` reaches the host's owner.** The
  API compared the host id with the caller's owner ids, so only administrators
  could read host events. Another account now gets `404`.
- **`get_permissions` shows the kind of connection** as `connection_type`. It
  came back as `credential`, which response hygiene strips by name, so the
  model never saw it.
- **`request_permission` from a signed-in connector says to reconnect** and
  approve the permission on the consent page, rather than refusing: a connector
  has no Quick Connect key to send a request from.
- **`run_training_job` answers `ok: true, launched: true` when its wait ends
  before the instance is running**, with `next_step` pointing at
  `watch_instance`. `ok: false` invited the retry that launches and bills a
  second instance. `schedule_under_budget` with nothing under the budget answers
  `ok: true, found: false`.
- **`get_instance` returns the instance's `version`**, which `retry_instance`
  and `reconcile_instance` require as `expected_version`. No tool returned it,
  so neither could be called correctly.
- **Launch-plan execution keeps the API's refusal.** A launch the scheduler
  refused (paused, unfunded tier, no price) came back as a 500; it now has the
  same 402, 503 or 409 `/instance` gives.

### Deprecated

- **`attach_volume`'s `instance_id` input** — use `job_id`. Both work today;
  `instance_id` is removed on or after **2026-11-13** (90 days from this entry,
  per §3).

  It was the only tool of seventeen calling the instance identifier
  `instance_id`; every other one — `get_instance`, `terminate_instance`,
  `get_instance_logs`, `create_instance_snapshot` — calls it `job_id`. A model
  holding ids from `list_instances` had no reason to believe they fit here, and
  nothing in the surface said they did. The API field is unchanged; only the
  tool's vocabulary moves.

  Shipped additively rather than as a rename because §3 requires the old shape
  to keep working for the full period, and because a rename would be a breaking
  input change — which the immediate-ship carve-out does **not** cover: that
  carve-out is for retracting a claim that was never true, and `instance_id`
  worked exactly as documented. It was inconsistent, not false.

### Added

- **An OAuth connector can top up the wallet.** `top_up_wallet`,
  `configure_auto_topup`, `create_crypto_deposit` and
  `create_lightning_deposit` now require `billing:topup` instead of
  `billing:write`, and `billing:topup` is in `scopes_supported`. A connector
  (Claude, ChatGPT, VS Code, Cursor) gets it as an optional permission on the
  consent page, listed under "Payments" as *"Charge your saved card to top up
  your wallet, create Bitcoin and Lightning deposits, and change auto
  top-up"*. It was never in a connector's reach before: those tools needed
  `billing:write`, which connectors may not hold.

  Not breaking: `billing:write` contains `billing:topup`, so every credential
  that could top up still can. It runs one way only — `billing:topup` reaches
  nothing else that `billing:write` guards (the billing portal, adding or
  detaching a card, PayPal orders, the SCA resume secret). Widening auto-top-up
  still waits for a human. The Quick Connect key, issued without a consent
  page, still cannot top up.

- **A server icon.** `serverInfo.icons` now carries the transparent gradient X,
  so clients that render MCP icons (VS Code's tool picker) show the Xcelsior
  mark instead of a generic plug. Clients only accept an HTTP server's icon
  from the server's own origin, so the hosted server serves it at
  `https://mcp.xcelsior.ca/icon.png`; the stdio CLI points at the file it
  ships. `server.json` describes the hosted endpoint for the official MCP
  registry, with the dark-tile icon as its listing image.

- **`list_volume_snapshots` and `restore_volume_snapshot`** — a backup you can
  now put back.

  `snapshot_volume` could take a snapshot and nothing on the surface could list
  them or restore one. A backup you cannot restore is not a backup, and the
  `snapshot_id` restore needs came from nowhere — the same shape as
  `create_image_sweep` needing an `image_id` no tool produced.

  Restoring is **destructive** and annotated as such: it replaces everything on
  the volume with the captured contents, so work written since is gone. It is
  confirm-gated like `delete_volume` and `detach_volume`, and the preview names
  the snapshot's **age** — putting back a week-old capture is a different
  decision from an hour-old one, and "restore" alone does not say which you are
  about to make.

- **`get_serverless_endpoint`, `get_serverless_endpoint_health` and
  `list_serverless_endpoint_jobs`** — operating the endpoint you just created.

  An agent could create a serverless endpoint and run jobs on it, and could not
  ask whether it was serving, read its configuration, or see what was running.
  `list_serverless_endpoints` returns every endpoint on the account — the wrong
  tool once you know which one you mean — and `get_serverless_job_status` needs a
  `job_id` nothing on the surface produced.

  The health read is the one that matters most: **a configured endpoint is not a
  ready one**, and that difference is the answer to "I made an endpoint and my
  requests are failing". The endpoint record reports what was asked for; health
  reports what is running.

- **`create_lightning_deposit` and `get_lightning_deposit`** — the same rail over
  Lightning: a BOLT11 invoice instead of an address, settling in seconds rather
  than block confirmations.

  **Not exercised against a live node.** Lightning here reads
  `enabled: true, available: false` — configured, waiting on its Bitcoin node —
  so the invoice path could not be run end to end. The guards were read on the
  route (`billing:write`, owner access, amount validation, `Idempotency-Key`,
  503 when the rail is down) and the wiring is unit-tested, which is exactly the
  evidence the Bitcoin pair has too: neither created a real deposit. The
  description tells a model to check `list_funding_options` first, because this
  rail can be configured and still refuse.

- **`create_crypto_deposit` and `get_crypto_deposit`** — the rail, not just the
  sign that it exists.

  `list_funding_options` could report Bitcoin available and nothing could use it,
  which is the read-without-an-act shape that left `ssh:read` with no tool and
  the serverless surface with entrances and no exits. This is the whole flow with
  no browser in it: an address, the exact BTC amount, a rate that expires, then
  confirmations.

  **It creates a request; it moves nothing.** Funds arrive when the user sends
  coins and the network confirms, which is why `get_crypto_deposit` exists and
  why its description says an unconfirmed deposit is not a balance — that
  difference is the reason `get_wallet_balance` has not moved.

  The route reads an `Idempotency-Key` header and answers **409** when a reused
  key carries a different amount, so the tool always sends one: without it a
  retried call is a second deposit at a second rate. `billing:write`, and
  therefore outside Quick Connect's reach — the same lever as `top_up_wallet`.

- **`list_funding_options`** — what to do when the card is refused.

  P1's promise is that a declined charge is not a dead end, and three rails that
  need **no browser at all** — Bitcoin, Lightning, PayPal — had no tool between
  them. The only answer an agent could give was "go to the dashboard", on the
  axis whose whole premise is not having to.

  One tool, not four capability flags: `is_paypal_enabled` beside
  `is_lightning_enabled` makes a model choose between things that are one answer
  to one question. Each rail is probed independently, and one that errors is
  reported unavailable rather than failing the call — the point is to find the
  rail that works when another just failed.

  **Report `available`, not `enabled`.** A rail can be configured and still be
  down: Lightning currently reads `enabled: true, available: false` because its
  node is waiting on Bitcoin. The description says so, because the difference is
  the whole value of asking.

  Creates no deposit and moves no money.

- **`get_wallet_history`** — where the money went.

  `get_wallet_balance` returned a number and nothing on the surface could explain
  it. "Why is my balance lower than I expected" is the first question after an
  unexpected figure, and the only honest answer an agent could give was to send
  the user to the dashboard. It lists deposits, charges and refunds, newest
  first. `get_spend_envelope` remains the forward-looking one — burn rate and
  runway — and the descriptions point at each other so a model picks the right
  half.

- **`register_provider` and `request_provider_payout`** — P6's journey now runs
  end to end: register → admit → publish → earn → payout, through tools plus the
  browser handoffs.

  `register_provider` enrols the caller and starts Stripe Connect onboarding. It
  became safe to build only when the API stopped letting the caller name
  `provider_id`: until then a retry on a timeout minted a **second** Connect
  account and orphaned the first. The identity now resolves from the credential,
  so a repeat returns the same account. It does **not** return the onboarding
  URL — an AccountLink can set the external bank account — so finish in the
  browser and read what is outstanding with `get_provider_account`.

  `request_provider_payout` settles one completed job. The caller names a job and
  a rail and nothing else: amount, ownership, currency and terminal state are
  derived from PostgreSQL under `FOR UPDATE`, and settlement inserts
  `ON CONFLICT (settlement_key) DO NOTHING` with a per-job idempotency key handed
  to the rail — so replay produces one payout. It is deliberately not
  launch-plan gated: plans bound spend the caller chooses, and here the caller
  chooses no amount at all.

  **Amounts on the stripe rail are integer micros**; the paypal rail returns
  `_cad` fields. The description says so, because reporting one as the other
  overstates by a millionfold.

  Neither is reachable by Quick Connect: `providers:write` enrols a payout
  destination and moves money out of it.

- **`get_reputation_leaderboard` and `get_reputation_history`** — the rest of the
  reputation surface. The leaderboard gives a provider's own score a scale;
  the history is the itemised event log behind a disputed score, which
  `get_reputation_breakdown`'s four totals cannot explain on their own.

  Two sibling routes are deliberately **not** tools. `GET /api/reputation/{id}`
  duplicates what `search_marketplace` already returns on every listing, and
  `POST /api/reputation/verify` is admin-only — granting a verification badge is
  the platform asserting it checked something, and a tool for it would let a
  caller vouch for itself.

- **`claim_reputation_milestones`** — the exit for the journey.

  `get_reputation_journey` reports how many milestones are ready to claim, and
  nothing could claim them: the read-without-an-act shape that left `list_ssh_keys`
  and the serverless cancels missing. It grants only what is already earned —
  progress is recomputed from real account and activity state, so it cannot
  fabricate a milestone — and repeats are skipped rather than granted twice.

  **Not reachable by Quick Connect.** Unlike the four reputation reads, this is
  not a disclosure judgement: `reputation:write` awards points and verification
  badges, which move a provider's tier and therefore the commission they pay.

- **`get_paypal_status`** — the other payout destination. Stripe and PayPal
  onboard separately, so "payouts are blocked" has two possible causes and only
  one was readable.

  The route was returning `merchant_id`, `payer_id` and `tracking_id` — the same
  identifiers its four sibling provider reads redact, under shorter names. The
  redaction boundary had a hole shaped exactly like the fields it was drawn
  around. Nothing rendered them and the dashboard's own response type does not
  declare two of the three, but a tool response lands in model context and audit
  records, so the route now redacts them like its siblings.

- **`get_my_reputation`, `get_reputation_journey`, `get_trust_tiers` and
  `get_reputation_breakdown`** — P6's yield axis.

  Reputation decides a provider's tier, and tier decides the platform commission
  they pay, their ranking in search, and the pricing premium they can charge. So
  it is the half of *"why am I not earning more"* that earnings figures cannot
  answer. `get_reputation_journey` is the actionable one: milestones with live
  progress computed from real account and activity state, so the reply is a list
  of specific next steps rather than general advice.

  `get_trust_tiers` returns thresholds and rewards from the live scoring engine,
  not from documentation — quote what it returns rather than any number you
  remember. Every figure the platform tells providers is derived from
  `reputation.py` through `provider_expectations.py`, and a test fails when the
  messaging and the engine disagree.

  All four are reachable by Quick Connect, decided on the routes: `/me` and
  `/me/journey` resolve the subject from the caller's own credential,
  `/api/trust-tiers` is one public ladder with no personal data, and `breakdown`
  is behind an owner-or-admin check. The plain score stays open by design — a
  buyer comparing hosts needs it — while the history it is derived from does
  not. `reputation:write` is not granted: it claims milestones, awarding points
  and verification badges.

- **`list_providers`, `get_provider_account` and `get_provider_earnings`** — the
  first tools for the provider persona: the person supplying GPUs, not renting
  them.

  P6's clause is "a provider journey — register → admit → publish → earn →
  payout — completes through tools plus the browser handoffs", and thirty-five
  provider endpoints had no tool between them. These two answer the questions a
  provider actually asks: *am I set up to be paid?* and *what have I earned?* —
  the latter separating **earned, paid and pending**, because a figure differing
  from expectation is usually that distinction.

  `list_providers` exists because the other two shipped requiring a `provider_id`
  and named it as the source — while it did not exist. Ids are not guessable, so
  both tools were uncallable by the agent they were written for.

  **All three are reachable with a Quick Connect token.** They were not at first:
  `providers:read` was withheld on the argument that Quick Connect is issued to
  customers and a provider is a different persona. That was reasoned by analogy
  to `ssh:read` and is wrong here. All four routes behind the scope are
  owner-scoped — the listing filters to the caller's own account and returns
  nothing for someone who supplies no hardware, the per-provider routes refuse a
  caller who is not the owner, and every one redacts the Stripe and PayPal
  identifiers. Granting it to a customer discloses nothing; it hands a capability
  only to someone who already has one. `ssh:read` differs precisely there — it
  discloses key material.

  `providers:write` is **not** granted. Register, disconnect and
  resume-onboarding move a payout destination.

  Reads only. Requesting a payout moves money and waits on webhook delivery into
  staging.

- **`get_event_history`** — the recorded event history for one instance or host.

  `events:read` was granted at the consent screen and required by no tool: a
  permission asked of every connecting user that authorised nothing they could
  reach. The check that settled whether to build or drop it — the account-wide
  `/api/events` is `_require_admin`, so it was never an agent capability, while
  the per-entity history is a different question from `get_instance_timeline`.
  §20.3's timeline explains how a job was *placed*; this is the record of what
  happened afterwards, and it covers **hosts**, which no tool could read at all.

  Dropping the scope instead would have forced every existing connector to
  re-consent when the tools were eventually wanted.

- **`revoke_launch_plan`** — withdraw a quoted plan so it can no longer be
  approved or executed.

  Four tools quote a plan — `create_instance`, `create_serverless_endpoint`,
  `run_pipeline`, `create_image_sweep` — and none could withdraw one, so
  "actually, cancel that" had no answer short of a browser. A plan left sitting
  stays approvable later by anyone who can approve it.

  The one write on this surface with **no confirm gate**, deliberately:
  everything else previews because it can spend or destroy, and this only ever
  removes the ability to spend. Requiring a confirmation for the safe direction
  teaches people to click through the ones that matter.

  `approve` remains deliberately absent. The approval is the human in the loop;
  a tool for it would let an agent authorise its own spend.

- **`list_ssh_keys` and `delete_ssh_key`** — see what has shell access, and take
  it away.

  `register_ssh_key` grants shell access — its scope comment says so — and an
  agent could take that step while being unable to show which keys were
  authorised or revoke one. `ssh:read` was declared when the scope was split and
  **no tool ever used it**: the read half was designed and never built.

  **Neither is reachable with a Quick Connect token**, and that is deliberate.
  The connector holds `ssh:write` and not `ssh:read` so it can register its own
  key without enumerating the account's — which would reveal what other machines
  and people can get in. `delete_ssh_key` requires read *as well as* write for
  the same reason: you cannot revoke what you cannot list, and revocation
  disconnects anyone currently using that key. Full-scope credentials are
  unaffected.

- **`get_auto_topup`** — read the current automatic top-up settings without
  changing them.

  There was no read. The only way to learn the settings was to call
  `configure_auto_topup`, which returns the previous values in its response —
  **you had to write in order to read**, on the one surface that authorises
  charges with nobody present. `GET /api/v2/billing/auto-topup` had been
  labelled `covered` in the endpoint classification while nothing called it.

- **`list_pending_verifications`** — the top-ups that stopped because a
  cardholder's bank wants them confirmed. The money has not moved and the wallet
  was not credited.

  `top_up_wallet` can create this state and says so. Nothing could report it
  afterwards, and a balance check cannot: **an unconfirmed charge looks
  identical to one that was never attempted**, so an agent asked "did that go
  through?" would read the old balance and call it settled. The route existed
  and had named the gap itself — *"an agent had no way to tell the user 'one of
  your top-ups needs you'"* — and was never given a tool.

  The **resume** route is deliberately not exposed. It returns a
  `client_secret`, a bearer credential that completes a charge; a tool response
  lands in a model's context and in audit records. The cardholder finishes the
  challenge in a browser from the link they already have.

- **`create_instance_snapshot`, `list_user_images`, `delete_user_image`** — the
  snapshot half of the sweep journey. Capture a working environment from a
  running instance, find it again, and delete it when the storage is no longer
  wanted.

  These exist because `create_image_sweep` shipped **unusable**: it requires an
  `image_id` and nothing on the tool surface could produce or find one. Its own
  input schema referred callers to `list_user_images`, which did not exist.

  `delete_user_image` is annotated destructive and previews before it acts —
  the record cannot be recovered through the API, and anything that referenced
  the image can no longer be launched from it. `create_instance_snapshot`
  refuses to overwrite an existing `name:tag` rather than replacing it, so it is
  safe to repeat.

  **Scope enforcement on the underlying routes was fixed in the same change.**
  `DELETE` and `PATCH /user-images/{image_id}` checked authentication and
  ownership but no scope, so a key issued with `instances:read` could delete or
  rename an image. They now require `instances:write`, and `GET /user-images`
  requires `instances:read`. No published annotation changed, so no version
  bump: this closes a hole rather than altering a promise.

- **`create_image_sweep` and `get_image_sweep`** — P7's sweep, reachable by an
  agent. Launch N instances from one snapshot as a single record whose members
  can be compared for environment drift, and read back which of them agree.

  `create_image_sweep` goes through prepare-approve-execute, not around it.
  Called without `plan_id` it quotes the sweep and returns a plan awaiting
  approval; nothing launches until it is called again with `plan_id` and
  `confirm:true`. **The member count is inside the approved arguments and bound
  by the plan's canonical hash**, so an approval for three members cannot be
  spent on sixty-four — which is what reusing the single-job launch-plan
  endpoint would have allowed, while still producing a record that consent was
  given.

  Not idempotent, and the description says so: each call without `plan_id`
  creates another plan awaiting approval.

- **PostHog MCP analytics.** The pinned `@posthog/mcp` beta captures standard
  MCP lifecycle/tool metadata for HTTP and STDIO, groups stateless calls by the
  authenticated principal, preserves the reviewed tool schemas, strips request
  and response content before send, and flushes on graceful shutdown.
- **Connector OAuth front door.** `WWW-Authenticate` now accompanies every 401,
  naming the protected-resource metadata, so a connector can discover how to
  authenticate. Client identification by CIMD or RFC 7591 dynamic registration,
  a consent screen, and port-agnostic loopback redirects.
- **Canonical resource identifier** is now `https://mcp.xcelsior.ca/mcp` (the
  exact URL a user pastes). Tokens bound to the previous origin
  `https://mcp.xcelsior.ca` remain valid until **2026-11-30**.
- **`search` and `fetch`** (ChatGPT company knowledge) over the documentation
  site, `llms.txt`, pricing, and marketplace listings. Off by default; enable
  with `XCELSIOR_MCP_COMPANY_KNOWLEDGE=1`.

### Changed

- **The server is titled "Xcelsior MCP".** `serverInfo.title` was "Xcelsior".
  VS Code builds its tool prefix from the title, so tools now appear as
  `mcp_xcelsior_mcp_…` instead of `mcp_xcelsior_…`; a prompt or tool set that
  names the old prefix needs the new one. Tool names themselves are unchanged.
  The registry listing keeps its longer title, "Xcelsior GPU Cloud".

- **The resource metadata advertises only scopes a connector can be granted.**
  `scopes_supported` drops `billing:write`, `providers:write` and
  `reputation:write`. The authorization server never grants those to an OAuth
  connector, so every connector asked the user to approve them and then didn't
  receive them. The seven tools that need them (`top_up_wallet`,
  `configure_auto_topup`, `create_crypto_deposit`, `create_lightning_deposit`,
  `register_provider`, `request_provider_payout`,
  `claim_reputation_milestones`) are unchanged for credentials that carry the
  scopes. `ssh:read` stays advertised and connectors can now be granted it, so
  `list_ssh_keys` and `delete_ssh_key` work through a connector. The consent
  card names SSH keys when it's requested. `tool-surface.json` records the
  advertised set as `scopesSupported`.

- **`configure_auto_topup` can now raise a cap, not only lower one.** Gate P1
  clause 6 requires approval to widen unattended spending, and the API enforces
  it: a widening from a non-human caller is refused **409**, naming
  `/api/v2/billing/auto-topup-plans`. The tool posted straight to
  `/api/v2/billing/auto-topup` and returned that refusal, so an agent could
  narrow auto-top-up and never widen it, while being told about a route it never
  called.

  It is two phases now, the same shape as `create_instance`. A refused widening
  comes back with `preview: true`, a `plan_id` and an `approval_url`; send the
  user there, then call again with `plan_id` and nothing else. **The settings are
  taken from the approved plan, not from the second call**, so an approval cannot
  be spent on different numbers — the tool posts an empty body on purpose.

  Lowering a cap or disabling stays a single call. Putting friction on the safe
  direction is how a control gets routed around.

  Only a 409 becomes a plan. A 500 still surfaces as an error rather than
  quietly turning into something the user is asked to approve.


- **`get_provider_account` now returns what is blocking payouts, not just that
  something is.** A new `payouts` block carries `charges_enabled`,
  `payouts_enabled`, `disabled_reason`, and Stripe's `currently_due` and
  `past_due` — the field names the provider still has to supply, such as
  `external_account` or `individual.id_number`.

  The tool's description already claimed this. It was false: `provider_accounts`
  has no such columns, and the code fetched those exact fields from Stripe, used
  them to derive a one-word `status`, and discarded them. So a provider asking
  why they had not been paid got `restricted` — which collapses "we need your
  bank account" and "we need a photo of your ID" into a word they cannot act on.

  **Read `checked_live` before trusting an empty list.** Stripe is not consulted
  when it is unconfigured or the account has no id, and the call can fail; the
  flag is what separates "nothing outstanding" from "nothing was asked".

  Requirement entries are field *names*, never values — no document, bank number
  or date of birth crosses the surface. The onboarding link is still not a tool:
  an AccountLink can change the payout destination, so it remains a browser
  action behind `providers:write`.

- **Trust-surface split.** The public connector serves the customer profile
  only. `drain_host`, `undrain_host`, `evict_host_workloads`,
  `retry_agent_command`, `get_scheduler_health`, `get_host_capacity`, and
  `list_reconciliation_findings` moved to the unlisted operator profile. They
  were never usable without operator scopes, so no credential loses access it
  could previously exercise.
- **`openWorldHint` corrected to `true`** on `list_available_gpus`,
  `get_spot_prices`, and `search_marketplace` — they read a live third-party
  marketplace. Annotation accuracy is now enforced against the contract at
  registration time.
- **Every tool description rewritten** to state when to use it and what it
  costs or changes. Descriptions are prose, not contract; no version changed.
- **Connector access tokens now live ~1 hour** (previously 15 minutes).
  Refresh tokens are unchanged at 30 days.
