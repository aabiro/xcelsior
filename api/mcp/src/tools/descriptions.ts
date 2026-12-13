/**
 * Tool descriptions, in one reviewed place.
 *
 * A directory reviewer calls every tool and compares what happened to what the
 * description promised, so descriptions are a correctness surface, not copy.
 * They live here rather than beside each `registerTool` call for the same
 * reason annotations do: one place to review, one place that can drift, and a
 * registration that throws when a tool has no entry.
 *
 * Every description follows the same three beats, because a model choosing
 * between 30 tools needs the trigger more than the mechanism:
 *
 *   1. What it does, concretely.
 *   2. `Use when …` — the situation that should select this tool over its
 *      neighbours, including when *not* to.
 *   3. Cost and impact — what it spends, what it changes, whether it can be
 *      undone. Read-only tools say so; spending tools say what they spend.
 *
 * `tests/unit/descriptions.test.ts` enforces all three.
 */

import type { ToolName } from "../auth/scopes.js";

/**
 * Keyed by `ToolName`, so a tool registered with no description here **fails to
 * compile**, and a description for a tool that no longer exists fails the same
 * way. Previously both were caught — if at all — by a test reading this file
 * with a regex.
 */
const DESCRIPTIONS: Record<ToolName, string> = {
  // ── Discovery ───────────────────────────────────────────────────────────
  list_available_gpus:
    "List free marketplace GPUs with VRAM, region, count, and CAD hourly rate, plus capacity " +
    "counts for online hosts and total, available, allocated, held, and unavailable GPUs. " +
    "Use when the user asks what hardware is available, whether nodes are online, or why " +
    "nothing is free. The gpus array contains only free GPUs; an empty array does not mean " +
    "nodes are offline. Check capacity and the inventory breakdown by model and region. " +
    "For the caller's running jobs, use list_instances with status running. Each gpus row " +
    "aggregates hosts; its evidence says how many are verified or overdue and when one was last " +
    "benchmarked, and host_ids lead to get_host_evidence. When verified_only is true, only " +
    "currently verified hosts take jobs, so only their GPUs are counted as free. Read-only and " +
    "free. Counts use the placement snapshot and fresh worker observations; inventory changes continuously.",

  get_spot_prices:
    "Get live interruptible (spot) hourly rates in CAD for each GPU model, with the on-demand " +
    "rate and the saving. Use when the workload can checkpoint and resume, which is most " +
    "training and batch work — a spot rate is never above on-demand, so spot is worth offering " +
    "there. Do not use for a workload that cannot tolerate preemption. Read-only and free; spot " +
    "rates start from Xcelsior's published rate card and move with live supply and demand " +
    "throughout the day.",

  get_pricing_reference:
    "Get Xcelsior's on-demand hourly rate table in CAD, by GPU model. Use when quoting a price " +
    "or comparing models, instead of estimating a rate from memory. Read-only and free. This is " +
    "the reference table, not a quote for a specific host — call estimate_job_cost for what a " +
    "particular job will actually cost.",

  search_marketplace:
    "Search live marketplace listings by GPU model, minimum VRAM, region, host reputation, and " +
    "current verification (verified_only), sorted by price, reputation, region, or VRAM. Each " +
    "offer carries its host's evidence: verification (verified, overdue, deverified, unverified) " +
    "with the last and next check, the latest xcelsior-bench run (date, version, verdict, fp16 " +
    "TFLOPS, memory bandwidth, allocatable VRAM, peak temperature and thermal-throttle share under " +
    "sustained load), reputation tier and score, and the 30-day job success rate (runs not ended " +
    "by a host fault). price_per_hour_cad is the price a launch is billed, from the published " +
    "rate card; ask_cents_per_hour is not billed. Use when the user has a constraint to satisfy — a region, a VRAM floor, " +
    "a trusted host — or wants to compare hosts. Read-only and free. Listings belong to " +
    "independent hosts and change without notice.",

  get_host_evidence:
    "Get one host's evidence in full: verification state and freshness (last check, next check, " +
    "overdue), the latest xcelsior-bench run with its sustained-load numbers and the dates and " +
    "verdicts of up to ten earlier runs, reputation tier and score, and the 30-day job success " +
    "rate with the counts behind it, plus outside_use when the host is running its own compute " +
    "on a GPU (such a GPU is not offered until that stops). The same read model the marketplace " +
    "listings show. Use to compare two hosts or to check a host before launching on it. Returns " +
    "404 for an unknown host. Read-only and free.",

  list_tiers:
    "List Standard, Premium and Dedicated service tiers and their queue and isolation policies. " +
    "Supply gpu_model to include exact Stripe Prices, the optional GPU-only exclusivity add-on " +
    "and qualified whole-host GPU counts. Use before choosing a paid launch tier. Read-only and free.",

  // ── Compute ─────────────────────────────────────────────────────────────
  list_instances:
    "List the authenticated account's GPU instances, optionally filtered by status, with cursor " +
    "pagination. Use when the user asks what is running, what they are being billed for, or to " +
    "find a job_id for another tool. Read-only and free; it does not affect running work.",

  get_instance:
    "Get the full record for one instance by job_id: status, host, GPU, pricing mode, and " +
    "timestamps. Use when the user asks about a specific job, or after a launch to confirm what " +
    "was actually allocated. Read-only and free.",

  get_instance_logs:
    "Get the most recent buffered log lines an instance has printed — its output, stdout and " +
    "stderr. Use when the user asks what a job is printing, what it is doing right now, or why " +
    "it failed; the instance id can come from earlier in the conversation rather than from a " +
    "fresh listing. It returns a snapshot, so call it again for newer output rather than " +
    "expecting a stream. Read-only and free. If the user asks to be told when the job finishes, " +
    "or to be notified on completion or failure, that is watch_instance — this tool returns " +
    "immediately and will not wait for anything.",

  create_instance:
    "Prepare or execute a server-bound plan to rent a GPU instance. Use when the user has " +
    "decided to launch; call should_i_run_this first if affordability is unsettled. Called " +
    "without a plan_id it only *prepares* a plan and returns the canonical spec, a cost " +
    "estimate, and an approval URL — nothing is allocated and nothing is billed. Execution " +
    "requires that prepared plan_id plus approval; confirm:true expresses your intent but never " +
    "substitutes for approval. Every launch needs a spending limit: max_minutes or max_spend_cad " +
    "when preparing the plan, and the instance stops itself when it reaches that limit. Tell the " +
    "user the limit, about how long it lasts and when the approval expires. Executing starts " +
    "per-second billing against the wallet until the limit is reached or the instance is " +
    "cancelled or terminated. When the user expects terminal access, follow the execution " +
    "with watch_instance using terminal_watch. Send the user the returned copy-paste SSH command " +
    "when it is ready, alongside the host-key fingerprint when available.",

  cancel_instance:
    "Cancel a queued or running instance and stop its hourly billing. Use when the user wants to " +
    "stop paying for a job — this is the normal way to end work. Call it with confirm:false " +
    "first: that returns a preview of what will stop and changes nothing, so you do not need " +
    "get_instance beforehand — the preview comes from the tool that will do the work, which a " +
    "status read does not. Then call again with confirm:true. Cancelling ends the run: in-flight " +
    "work not already checkpointed is lost, and the instance cannot be resumed.",

  terminate_instance:
    "Permanently terminate an instance and release its host allocation. Use only when the user " +
    "explicitly wants the instance destroyed rather than stopped — prefer cancel_instance for " +
    "ordinary shutdown. Call it with confirm:false first: that returns a preview of exactly what " +
    "will be destroyed and changes nothing, so you do not need get_instance beforehand — the " +
    "preview comes from the tool that will do the work, which a status read does not. Then call " +
    "again with confirm:true. Stops hourly billing immediately, and is irreversible: " +
    "instance-local state is destroyed and cannot be recovered.",

  stop_instance:
    "Stop a running instance and end its compute billing while keeping the container and any " +
    "persistent volumes. Use this when the user wants the instance parked and able to start " +
    "again, instead of cancel_instance, which cannot be resumed, or terminate_instance, which " +
    "destroys it. Call it with confirm:false first: that previews the instance and changes " +
    "nothing. Then call again with confirm:true. Stopping ends hourly compute billing. Storage " +
    "billing for an allocated volume continues. A later start runs a fresh attempt from the " +
    "admitted workload, and files that lived only in the container are not restored.",

  get_instance_budget:
    "Get an instance's spending limit and how much of it is left: the limit it launched with, " +
    "approved extensions, what it has spent, what remains, its hourly rate, and about how long " +
    "it can still run before it stops itself. Use when the user asks how long an instance has " +
    "left or why it stopped, or before extend_instance_budget to see how much more it needs. The " +
    "job_id comes from list_instances or create_instance. An instance launched without a limit " +
    "reports capped:false. Read-only and free.",

  extend_instance_budget:
    "Raise an instance's spending limit, by more running time at its rate (add_minutes) or by " +
    "an amount (add_spend_cad). Use when an instance is about to stop at its limit and the user " +
    "wants it to keep running; get_instance_budget says how much is left. Called without a " +
    "plan_id it only prepares a plan and returns an approval link, the amount and when the " +
    "approval expires; nothing changes until the user approves and you call again with " +
    "confirm:true and that plan_id. confirm:true never substitutes for approval. Applying it " +
    "lets the instance spend that much more GPU time, billed to the wallet, and it still stops " +
    "itself at the new limit. It does not top up the wallet. Repeating the apply call with the " +
    "same plan_id raises the limit once.",

  // ── Guardrails ──────────────────────────────────────────────────────────
  should_i_run_this:
    "Decide whether a proposed GPU job is affordable: estimates cost, reads the wallet balance, " +
    "checks an optional max_hourly_cad ceiling, and returns an approve/decline verdict with " +
    "reasons. Use this instead of estimate_job_cost whenever you are about to launch — it " +
    "answers whether the job *should* run, not merely what it costs. Read-only and free; it " +
    "never launches anything.",

  // ── Workflows ───────────────────────────────────────────────────────────
  run_training_job:
    "End-to-end training launch from a git repo and init script. Use when the user wants a " +
    "repo trained on a GPU in one step rather than orchestrating create + poll themselves. " +
    "Called without a plan_id it only *prepares* a launch plan — the canonical spec, a cost " +
    "estimate and an approval URL — and nothing is allocated or billed. Executing needs that " +
    "plan_id, approved by the user; confirm:true expresses intent and never substitutes for " +
    "approval. Every launch needs a spending limit, max_minutes or max_spend_cad, when " +
    "preparing the plan; the instance stops itself at it. Tell the user the limit, about how " +
    "long it lasts and when the approval expires. Executing starts hourly billing, waits up to " +
    "wait_timeout_seconds for the instance to reach running, and returns connection details " +
    "plus a log tail. Repeating the execute call with the same plan_id returns the same job; " +
    "it never launches a second.",

  schedule_under_budget:
    "Find the cheapest available GPU at or below a maximum hourly rate per GPU and prepare a " +
    "launch plan for it. Use when price is the binding constraint and the user has not picked " +
    "a specific host. Called without a plan_id it searches (read-only, free) and prepares a " +
    "plan whose quote is checked against the budget — a quote above it is withdrawn, not " +
    "offered. max_hourly_cad is a rate ceiling, not a total: preparing also needs a spending " +
    "limit, max_minutes or max_spend_cad, and the instance stops itself at it. Nothing is " +
    "allocated or billed until the user approves the plan and you call again with " +
    "confirm:true and that plan_id; the approved plan launches exactly the GPU and price it " +
    "names, and repeating that call returns the same job.",

  // ── Access ──────────────────────────────────────────────────────────────
  register_ssh_key:
    "Register an SSH *public* key on the account — the contents of a .pub file, one line " +
    "beginning with 'ssh-ed25519', 'ssh-rsa' or 'ecdsa-sha2-'. Use when the user wants a shell " +
    "on an instance and their key is refused, or before launching work they intend to drive " +
    "interactively. Never send a private key: if the user pastes one, tell them it is " +
    "compromised and to generate a new pair, and do not call this tool with it. Free — it moves " +
    "no money and disturbs no running job — but it creates standing access: anyone holding the " +
    "matching private key can open a shell on the user's instances and read the data on them, " +
    "so confirm before adding a key the user did not just name. The key is pushed into running " +
    "interactive instances, so it takes effect without a relaunch. Registering a key that is " +
    "already on the account changes nothing and is safe to repeat." +
    " Call it with confirm:false (the default) first: that previews the key's type and its SHA256 fingerprint (what `ssh-keygen -lf` prints), and adds nothing, and changes nothing. Then call again with confirm:true to act.",

  list_ssh_keys:
    "Show which SSH public keys can currently open a shell on this account's instances, with " +
    "their fingerprints and when each was added. Use when the user asks what has access, before " +
    "adding a key so you can say whether it is already there, or when they suspect a key they no " +
    "longer recognise. Read-only and free. Registering a key is the step that grants shell " +
    "access, so this is how you show what that has amounted to. Returns the key_id that delete_ssh_key " +
    "needs — ids are not guessable, so revoking starts here.",

  delete_ssh_key:
    "Remove an SSH public key, revoking its shell access — including on instances already " +
    "running, which have the key withdrawn from them. Use when a key belongs to a laptop that is " +
    "gone, a person who has left, or one the user does not recognise from list_ssh_keys. Call it " +
    "with confirm:false first for a preview of which key would go. Recoverable only by the " +
    "person holding the private half: re-registering the same public key restores access, and " +
    "nobody else can do it for them. Free, and it changes nothing about billing — instances keep " +
    "running and accruing their hourly cost; only the way in is closed. Anyone connected through " +
    "that key is disconnected.",

  open_instance_access:
    "Get a way in to a running instance: either the SSH endpoint to connect to, or a " +
    "single-use ticket for the browser/websocket terminal. Use when the user wants a shell on " +
    "something already running, after watch_instance reports it reached running. method:'ssh' " +
    "reads the endpoint and is free; method:'terminal' creates a short-lived ticket that the " +
    "first connection consumes and cannot be replayed. Read-only with respect to the instance: " +
    "it never launches, cancels or reconfigures anything, and it does not change what the job " +
    "costs — the instance goes on billing at its hourly rate whether or not anyone connects. " +
    "SSH needs a key the account has already registered; if the connection is refused, " +
    "register_ssh_key is the fix." +
    " Not idempotent: every call mints a new single-use ticket and does not return the previous one. Request it once and use it." +
    " Call it with confirm:false (the default) first: that previews whether it would return the SSH endpoint or mint a terminal ticket, and mints nothing, and changes nothing. Then call again with confirm:true to act.",

  cancel_serverless_job:
    "Cancel an inference job that is still running on a serverless endpoint. Use when the user " +
    "wants to stop work in progress — a job that is taking too long, was submitted by mistake, " +
    "or is no longer needed. Call it with confirm:false first for a preview. Cancelling stops " +
    "the job billing for further GPU seconds, and ends the run: whatever it had not yet returned " +
    "is lost and the job cannot be resumed, so submit a new one instead.",

  delete_serverless_endpoint:
    "Permanently delete a serverless endpoint. Use when the user is finished with a deployed " +
    "model — prefer cancel_serverless_job if they only want to stop one run. Call it with " +
    "confirm:false first for a preview. Deleting stops the endpoint's idle cost and cancels jobs " +
    "still in flight on it, and is irreversible: the endpoint_id stops resolving and a " +
    "replacement is a new deployment with a new id.",

  // ── Durable state ───────────────────────────────────────────────────────
  list_volumes:
    "List the account's persistent volumes: id, name, size, region, status, and what each is " +
    "attached to. Use when the user asks what storage they have, before creating another one, " +
    "or to find a volume_id for attach. Read-only and free to call — though the volumes " +
    "themselves bill per GB-month whether attached or not.",

  get_volume:
    "Get one volume by id: size, encryption, region, status, and its current attachment. Use " +
    "when the user asks about a specific volume, or before detaching, to see which instance " +
    "would lose its filesystem. Read-only and free.",

  create_volume:
    "Create a persistent volume that outlives any instance. Use when work must survive a " +
    "relaunch — checkpoints, datasets, model weights — because an instance's own disk is " +
    "destroyed with it. Creates storage that bills per GB-month from the moment it exists, " +
    "attached or not, so size it for what is needed rather than rounding up." +
    " Not idempotent: calling it twice creates two volumes, both billed per GB-month. Check list_volumes before retrying." +
    " Call it with confirm:false (the default) first: that previews the volume and its monthly cost, through the same checks a create runs, and creates nothing, and changes nothing. Then call again with confirm:true to act.",

  attach_volume:
    "Attach a volume to a running instance at a mount path. Use after launching, so the job " +
    "writes somewhere durable instead of into the container. Free in itself — the volume was " +
    "already billing — and it changes what the instance can see: a job started before the " +
    "attach may need restarting to notice the new path." +
    " Takes job_id, the instance id list_instances returns; instance_id is a deprecated alias " +
    "that still works.",
  detach_volume:
    "Detach a volume from the instance it is mounted on. Use when moving storage to another " +
    "instance, or before deleting the instance it is attached to. Call it with confirm:false " +
    "first: that returns a preview naming the instance that would lose its filesystem. " +
    "Detaching pulls the mount out from under anything writing to it, so unwritten data is " +
    "lost even though the volume itself is not destroyed — and the volume keeps billing per " +
    "GB-month either way, so detaching saves nothing." +
    " Call it with confirm:false (the default) first: that previews which volume would mount on which instance, and where, and changes nothing. Then call again with confirm:true to act.",

  delete_volume:
    "Permanently delete a volume and everything stored on it. Use only when the user says the " +
    "data is no longer needed — prefer detach_volume when they merely want it off an instance. " +
    "Call it with confirm:false first for a preview. Stops the per-GB-month billing, and is " +
    "irreversible: the contents cannot be recovered, so snapshot first if there is any doubt.",

  run_pipeline:
    "Quotes a multi-stage job — train, then evaluate, then serve — as ONE approval covering "
    + "every stage, with the total committed spend stated before anything runs. Use when the user "
    + "describes work with steps that depend on each other, instead of launching each and asking "
    + "three times. Each stage declares what happens if it fails (halt, continue, or retry) and "
    + "that choice is fixed when the graph is approved. The pipeline cannot spend more than the "
    + "quoted total: a stage that would exceed it never starts. A stage that launches an instance "
    + "needs a spending limit (max_minutes or max_spend_cad); that limit is its estimate, and the "
    + "instance stops itself at it. **Returns as soon as the pipeline "
    + "is quoted, before it has run or even been approved** — say it is awaiting approval, and "
    + "check get_pipeline_status before reporting any stage as done." +
    " Not idempotent: each call creates another plan awaiting approval, so retrying a call that appeared to fail leaves two plans for the same work.",
  revoke_launch_plan:
    "Withdraw a launch plan so it can no longer be approved or executed. Use when the user " +
    "changes their mind about something you quoted, when a plan was prepared for the wrong " +
    "spec, or when they say to cancel before anything has started — a plan left sitting is " +
    "still approvable later by anyone who can approve. Costs nothing and refunds nothing, " +
    "because nothing has run: it only removes the ability to spend. Safe to call twice; a plan " +
    "already withdrawn reports it. A plan that has already executed cannot be revoked — the " +
    "instance it created is stopped with terminate_instance instead. The plan_id comes from " +
    "whichever tool quoted it: create_instance, run_pipeline or create_image_sweep.",

  get_pipeline_status:
    "Reports which pipeline stage is running, which finished, and which were skipped and why. "
    + "Use when a pipeline was started and the user asks how far along it is, or before claiming "
    + "any stage completed — run_pipeline returns while the work is still ahead of it. Read-only "
    + "and free.",
  promote_artifact_to_volume:
    "Copies a finished run's outputs — weights, checkpoints — from artifact storage onto a "
    + "volume, which has no retention clock. This creates a durable copy — it does not move or "
    + "delete the originals. Use when a run produced something worth keeping "
    + "past its expiry, or when the user asks to save results somewhere permanent. The copied "
    + "data bills per GB-month as volume storage for as long as it is kept, so it is a standing "
    + "cost rather than a one-off. **Returns as soon as the copy STARTS, not when it finishes.** "
    + "A large checkpoint takes minutes; say it is running and check get_promotion_status before "
    + "telling anyone their files are safe. Asking twice for the same job does not copy twice." +
    " Returns a promotion_id; the copy is still running when this returns, so pass that id to " +
    "get_promotion_status before telling the user their files are on the volume." +
    " Call it with confirm:false (the default) first: that previews which run's outputs would be copied onto which volume, and changes nothing. Then call again with confirm:true to act.",

  get_promotion_status:
    "Reports whether a promotion started by promote_artifact_to_volume has finished, and how "
    + "much it has copied. Use when you started a promotion and need to know whether the files "
    + "have actually landed — the promotion tool returns while the copy is still running, so "
    + "this is what tells you it is safe to say the work is saved. Read-only and free.",
  snapshot_volume:
    "Creates a point-in-time snapshot of a volume, so its current contents can be restored " +
    "later. Use before anything destructive — a delete, a risky job, a version bump — and when " +
    "the user wants a checkpoint they can return to. The snapshot is new stored data and bills " +
    "per GB-month like the volume it came from." +
    " Not idempotent: each call creates another snapshot and snapshots are billed for storage. List the volume's snapshots before retrying." +
    " Call it with confirm:false (the default) first: that previews which volume would be snapshotted and its size, and changes nothing. Then call again with confirm:true to act.",

  list_volume_snapshots:
    "List a volume's snapshots, with when each was taken. Use before restoring, to choose which " +
    "capture to go back to, or when the user asks what backups exist — snapshot_volume creates " +
    "them and this is the only tool that shows them. The snapshot_id for restore_volume_snapshot " +
    "comes from here and cannot be guessed. Read-only and free.",

  restore_volume_snapshot:
    "Roll a volume back to one of its snapshots. Use when the user wants to undo changes on a " +
    "volume or recover work they have overwritten. Call it with confirm:false first: that " +
    "returns a preview naming the snapshot and when it was taken, and changes nothing — the age " +
    "matters, because putting back a week-old capture is a different decision from an hour-old " +
    "one. Then call again with confirm:true. This REPLACES everything on the volume: anything " +
    "written since that snapshot is destroyed and cannot be recovered. Detach the volume from a " +
    "running instance first if it is attached, or the instance keeps writing to what you are " +
    "replacing. Free to call, and irreversible once confirmed.",

  get_artifact_expiry:
    "Show when a job's artifacts will be deleted: each file with its creation time and the date " +
    "its retention window ends. Use when the user asks how long results are kept, and " +
    "unprompted after a job finishes — the clock is otherwise invisible, which is how finished " +
    "work quietly disappears. Read-only and free. Artifacts expire; a volume does not, so copy " +
    "anything that matters onto one before the window closes.",

  // ── Monitoring ──────────────────────────────────────────────────────────
  watch_instance:
    "Wait for an instance to reach a phase you name — finished, failed, running — polling its " +
    "status, telemetry, and recent logs for up to 60 minutes and returning as soon as it gets " +
    "there. Use when the user asks to be told when something finishes, to be notified when it " +
    "is done, or to wait for a result, rather than calling get_instance_logs repeatedly and " +
    "guessing. Read-only: it never cancels or modifies the instance, and abandoning the watch " +
    "leaves the job running and still billing. The instance keeps accruing hourly cost for as " +
    "long as it runs, whether or not you are watching. For an interactive terminal handoff, " +
    "set wait_for_ssh:true to return the public SSH command once the instance reports working " +
    "SSH access. Send connection.command to the user in a code block with any reported host " +
    "fingerprint. This requires instances:connect and never issues a terminal ticket.",

  // ── Serverless ──────────────────────────────────────────────────────────
  list_serverless_endpoints:
    "List the account's serverless inference endpoints and their state. Use to find an endpoint_id " +
    "or set include_presets:true to discover models offered for endpoint creation with their published token rates. " +
    "For the GPU-time rate of a capped invocation, preview run_serverless_job. " +
    "Read-only and free.",

  create_serverless_endpoint:
    "Prepare or execute a server-bound plan to create a serverless inference endpoint for a " +
    "model. Use when inference is bursty or low volume. The preview shows first-hour GPU " +
    "costs and possible recurring model-cache charges. Storage is prorated " +
    "until the volume is deleted. Use confirm:false to preview. After approval, execute with plan_id and confirm:true.",

  should_i_run_pel_job:
    "Decide whether serverless inference is affordable before committing to it: estimates token " +
    "and GPU cost against the wallet balance and returns a verdict. Use before " +
    "create_serverless_endpoint when deploying a model, and before run_serverless_job on " +
    "anything large or repeated — deploying an endpoint commits to standing capacity, so the " +
    "check belongs there too, not only at invocation. Checking the wallet balance directly " +
    "answers a smaller question: it says what is available, not what this will cost. Read-only " +
    "and free; it never deploys an endpoint or invokes one.",

  run_serverless_job:
    "Use to preview and enqueue one paid inference job from an existing endpoint. Supply its " +
    "endpoint_id and exact input. The preview gives the GPU-time rate, maximum cost, and a dashboard " +
    "approval link. After approval, pass plan_id with confirm:true. Reuse that same plan_id " +
    "to recover the original submission after a timeout. Poll get_serverless_job_status with " +
    "the endpoint_id and job id returned by execution to retrieve the result and charges.",

  get_serverless_endpoint:
    "Get one serverless endpoint by id: its model, scaling settings, status and URL. Use when you " +
    "already hold an endpoint_id and need its configuration — list_serverless_endpoints returns " +
    "every endpoint on the account, which is the wrong tool once you know which one you mean. " +
    "For whether it is actually serving traffic rather than how it is configured, use " +
    "get_serverless_endpoint_health. Read-only and free.",

  get_serverless_endpoint_health:
    "Check whether a serverless endpoint is actually serving: readiness, workers, and recent " +
    "error state. Use when inference is failing or slow, or before sending a job to an endpoint " +
    "created a moment ago — a configured endpoint is not a ready one, and this is the difference " +
    "between them. Prefer it to reading the endpoint record, which reports what was asked for " +
    "rather than what is running. Read-only and free.",

  list_serverless_endpoint_jobs:
    "List the jobs on one serverless endpoint, newest first. Use when the user asks what is " +
    "running or what has run on an endpoint, or to find a job_id — get_serverless_job_status " +
    "answers about a job you can already name, and this is where that name comes from. " +
    "Read-only and free.",

  get_serverless_job_status:
    "Get the status and, when finished, the result of a serverless inference job. Use to poll a " +
    "handle returned by run_serverless_job. Read-only and free.",

  // ── Diagnostics ─────────────────────────────────────────────────────────
  explain_instance_placement:
    "Explain why the scheduler placed an instance on the host it chose, from persisted placement " +
    "facts. Use when the user asks why a job landed where it did, or why it did not land " +
    "somewhere they expected. Read-only and free.",

  simulate_instance_placement:
    "Answer whether a proposed spec would actually schedule — run it through the real scheduler " +
    "and get back where it would be placed, or why it would not be, without allocating " +
    "anything. Use when the user asks whether something is possible, whether it would fit, or " +
    "whether a combination of GPU model, count, and region can be satisfied at all. Browsing " +
    "inventory does not answer this: list_available_gpus and search_marketplace show what " +
    "exists, not whether one host can satisfy four of them in the region asked for. Read-only " +
    "and free: no capacity is reserved and nothing is billed.",

  evaluate_placement_preference:
    "Check what a placement preference would actually get you, before committing to anything. " +
    "Takes a spec plus constraints — minimum uptime, minimum reputation tier, verified hosts " +
    "only — and an optional cap on the premium over the cheapest eligible host. Returns the host " +
    "it would pick and that premium, or a clear refusal naming the constraint that failed and " +
    "the best value actually available, so the user can decide whether to relax it. The premium " +
    "is measured on hosts' asking prices; a launch is billed the published rate for the GPU " +
    "model whichever host it lands on, so it is not an extra charge. Use whenever a user says " +
    "they want reliable, verified, or high-uptime capacity: this answers whether that is " +
    "possible right now, rather than quietly placing on something that does not meet it. Differs from " +
    "simulate_instance_placement, which only answers whether any host is available at all. " +
    "Read-only and free: nothing is reserved and nothing is billed.",

  get_instance_timeline:
    "Get the durable attempt timeline for an instance: every scheduling attempt, transition, and " +
    "failure, in order. Use when a job is stuck or failed and the current status alone does not " +
    "explain it. Read-only and free.",

  get_instance_receipt:
    "Get the receipt for an instance's finished runs, read from the ledger that billed them: " +
    "exact billed seconds, the rate each run was locked at (micros per hour), the total in " +
    "micros, the wallet debits it reconciles to (`reconciled` is true when owed, charged and " +
    "debited agree to the micro), and the host's verification when the run was placed. " +
    "`hourly_rounded_micros` is a comparison only: the same runs billed in whole hours at the " +
    "same rate. Returns no_finished_run while nothing has finished, and instance_not_found for " +
    "an instance that is not yours. Use when the user asks what a run cost, wants proof of " +
    "per-second billing, or is checking a charge against their wallet. Read-only and free.",

  get_event_history:
    "Get the recorded event history for one instance or host — what actually happened to it and " +
    "when, from the platform's event log. Use when the user asks why something stopped, what " +
    "changed overnight, or what a host has been doing; it also covers hosts, which no other tool " +
    "reads. This is not get_instance_timeline: that explains how a job was *placed* (reserve, " +
    "command, lease) and this is the record of what happened afterwards, so a placement question " +
    "goes there and a behaviour question comes here. The entity_id is a job_id from " +
    "list_instances, or a host_id from get_host_capacity. Read-only and free.",

  list_providers:
    "List the provider accounts this credential can see — normally the caller's own. " +
    "Use when helping someone who supplies GPUs, before anything else: it is the only source of " +
    "the provider_id that get_provider_account and get_provider_earnings require, and ids are " +
    "not guessable. For a caller who is not a provider the list comes back empty, which is " +
    "itself the answer. Read-only and free.",

  get_provider_account:
    "Show a GPU provider's account and exactly what is blocking their payouts. Returns a " +
    "`payouts` block: charges_enabled, payouts_enabled, a disabled_reason, and currently_due " +
    "and past_due — Stripe's list of what the provider still has to supply, such as " +
    "external_account for a bank account or individual.id_number for identity. Use when " +
    "someone renting out hardware asks why they have not been paid, what is left to complete, " +
    "or whether their account is live: name the outstanding items and send them to the " +
    "earnings page in the browser to finish. Check `checked_live` first — when it is false " +
    "Stripe was not reachable and the empty lists mean nothing was asked, not that nothing is " +
    "outstanding. This is the provider side of the marketplace, the person supplying GPUs " +
    "rather than renting them. Read-only and free; the provider_id comes from list_providers, " +
    "which returns nothing for an account that supplies no hardware.",

  get_provider_earnings:
    "Get a provider's aggregate earnings and payout history: what has been earned, what has " +
    "already been paid out, and what is pending. Use when someone supplying GPUs asks how much " +
    "they have made, when they were last paid, or why a figure differs from what they expected " +
    "— earned is not the same as paid, and this separates them. Read-only and free, and it " +
    "moves no money: requesting a payout is a separate action.",

  get_my_reputation:
    "Get the caller's own reputation score and trust tier. Use when a provider asks how they " +
    "are rated, why their tier changed, or what their standing is — tier sets the search boost " +
    "placement ranks their hosts by, so it decides how often they get work rather than being a " +
    "vanity number. It does not change the platform commission (the host ladder sets that) or " +
    "the rate renters pay. Someone who hosts no hardware " +
    "comes back as a new user with no score, which is itself the answer. Read-only and free.",

  get_reputation_journey:
    "List the caller's reputation milestones with live progress and how many are ready to " +
    "claim. Use when a provider asks what to do next to earn more or reach the next tier: this " +
    "returns concrete steps with real progress against each, so the answer is specific rather " +
    "than general advice. Progress is computed from actual account and activity state, so a " +
    "milestone shown as complete is genuinely earned. Read-only and free — claiming a reward is " +
    "a separate action — that is claim_reputation_milestones, which needs reputation:write and " +
    "is deliberately outside the default connector's grant.",

  get_trust_tiers:
    "List every trust tier with its score threshold, its search boost (how placement weights " +
    "the host) and what it takes to reach it. Every tier pays the same platform commission — " +
    "only the host ladder lowers it — and pricing_premium_pct changes no price a renter pays, " +
    "so never tell a provider a tier earns them more per hour. Use when a provider asks what a higher tier is worth or " +
    "what it takes to reach one, and pair it with get_my_reputation to say how far away they " +
    "are. The numbers come from the live scoring engine rather than documentation, so quote " +
    "what this returns instead of any figure you remember. Read-only and free.",

  get_reputation_breakdown:
    "Explain how a reputation score was arrived at: points from completed jobs, uptime bonus, " +
    "penalties and decay, derived from the event history. Use when a provider disputes a score " +
    "or asks why it fell — this separates a penalty from ordinary decay, which are different " +
    "problems with different fixes. The entity_id is the caller's own provider_id from " +
    "list_providers or a host_id from get_host_capacity; asking about anyone else is refused. " +
    "Read-only and free.",

  get_reputation_leaderboard:
    "List the highest-scoring hosts or users on the platform, with their reputation scores. " +
    "Use when a provider asks where they stand relative to others, or what a competitive score " +
    "looks like — get_my_reputation gives their number and this gives it a scale. For choosing " +
    "a host to rent, prefer search_marketplace, which ranks only hardware actually available " +
    "and can sort and filter by reputation directly. Read-only and free.",

  get_reputation_history:
    "List the individual reputation events for an entity: what happened, when, and how many " +
    "points each moved. Use when a provider disputes a score and the four totals from " +
    "get_reputation_breakdown are not enough to explain it — this is the itemised log those " +
    "totals are computed from, so it names the specific job or penalty behind a drop. The " +
    "entity_id is the caller's own provider_id from list_providers or a host_id from " +
    "get_host_capacity; asking about anyone else is refused. Read-only and free.",

  claim_reputation_milestones:
    "Claim every reputation milestone the caller has already earned but not yet collected: it " +
    "creates a one-time grant per milestone and returns what was awarded with the refreshed " +
    "score and tier. Use when get_reputation_journey shows milestones ready to claim — each " +
    "grant adds points and, for the security milestones, a verification badge, which can move " +
    "the provider into a higher tier and a larger search boost. It cannot invent " +
    "progress: every milestone is re-checked against real account and activity state, so " +
    "anything not genuinely earned is skipped. Free, and it moves no money. Safe to repeat — " +
    "already-claimed milestones are skipped rather than granted twice. Touches only the " +
    "caller\'s own account, and needs reputation:write. Call it with confirm:false (the default) " +
    "first: that describes the claim and changes nothing. Then call again with confirm:true.",

  register_provider:
    "Enrol the caller as a GPU provider so they can be paid for hosting: creates their provider " +
    "account and starts Stripe Connect onboarding. Use when someone wants to supply hardware " +
    "and list_providers comes back empty, which means they are not enrolled yet. Free, and it " +
    "moves no money. Safe to repeat — the provider identity is derived from the credential, so " +
    "calling again returns the same account rather than a second one. Collect legal_name and " +
    "province first, and corporation_name for a company. It does not finish onboarding: " +
    "identity and bank details are entered in the browser, so send them to the earnings page " +
    "afterwards and use get_provider_account to see what is still outstanding. Needs " +
    "providers:onboard, which a connector asks for on its consent page; it never sets where " +
    "payouts go." +
    " Call it with confirm:false (the default) first: that previews the details it would register, and changes nothing. Then call again with confirm:true to act.",

  request_provider_payout:
    "Preview, then ask for, a withdrawal of a provider's whole earnings balance to Stripe or Wise. " +
    "A provider's earnings collect in a balance and leave it only by withdrawal; there is no " +
    "payout per job. Use when a provider asks to be paid: call it with confirm:false (the default) " +
    "first, which reads the balance and previews the amount, the method and anything that blocks " +
    "it (a method that is not ready, a withdrawal already on its way, a balance under the minimum), " +
    "and changes nothing. Calling it costs nothing: the amount is the balance the API computed, not " +
    "supplied by you, and the destination is the provider's own account. With confirm:true it creates " +
    "a withdrawal request, and the API decides: it holds a first withdrawal for a few days, sends one " +
    "far above earlier withdrawals to an admin for review, and requires the provider signed in to " +
    "the dashboard, so an agent credential is refused and the answer says to use the earnings page. " +
    "Safe to repeat: a provider has one withdrawal on its way at a time, and a repeat is refused " +
    "until it is paid. **Amounts are integer micros in *_micros fields (divide by 1,000,000 for " +
    "CAD) and dollars in *_cad fields.** Needs providers:write. A paid withdrawal is irreversible " +
    "through this tool.",

  get_paypal_status:
    "Get a provider's PayPal payout onboarding state: whether PayPal is enabled on the platform, " +
    "how far the provider got, and when they finished. Use when a provider asks about PayPal " +
    "specifically, or when get_provider_account shows payouts blocked and you need to know " +
    "whether their PayPal side is the reason — Stripe and PayPal are separate destinations with " +
    "separate onboarding. The merchant and payer identifiers are deliberately not returned. " +
    "Read-only and free; the provider_id comes from list_providers.",

  get_wise_status:
    "Get a provider's Wise payout state: whether Wise payouts are enabled on the platform, the " +
    "masked destination hint and target currency, whether the post-change cool-off is still " +
    "active, queued earnings waiting for the next batch, the minimum payout threshold, and the " +
    "latest batch payout status. Use when a provider asks about Wise payouts, why their Wise " +
    "earnings are still queued, or when a newly linked Wise destination will become payable. " +
    "Wise recipient identifiers and fingerprints are deliberately not returned. Read-only and " +
    "free; the provider_id comes from list_providers.",

  get_active_lease:
    "Get the current attempt and lease health for an instance — which host holds it and whether " +
    "the lease is being renewed. Use when an instance appears running but unresponsive, to tell " +
    "a live job from an abandoned lease. Read-only and free.",

  get_mcp_action_status:
    "Get the current state of an action plan owned by the authenticated principal, including " +
    "whether it has been approved. Use after a tool returns approval_required: once the user has " +
    "the approval link, call it with wait_seconds (up to 50) and it returns the moment they " +
    "approve or decline, so you can launch at once. Repeat while it says the plan is still " +
    "waiting; never ask the user what the page showed. Read-only and free; checking a plan does " +
    "not approve or execute it.",

  // ── Diagnostics, operator profile ───────────────────────────────────────
  get_scheduler_health:
    "Get platform-wide control-plane health and scheduling backlog. Operator tool: it reports on " +
    "the whole platform, not one tenant. Use when diagnosing why placements across the fleet are " +
    "slow or stalled. Read-only and free.",

  get_host_capacity:
    "Get redacted GPU capacity and allocation for one platform host. Operator tool. Use when " +
    "deciding whether a host has room, or investigating why it is not receiving placements. " +
    "Read-only and free.",

  list_reconciliation_findings:
    "List durable reconciliation findings — places where recorded control-plane state and " +
    "observed reality disagree. Operator tool. Use when auditing fleet consistency or before " +
    "acting on a host. Read-only and free; listing a finding does not resolve it.",

  list_hpc_clusters:
    "List the Slurm clusters Xcelsior reconciles, with each one's health as the reconciler last " +
    "saw it (SSH transport, controller, accounting) and any adapter jobs it found with no " +
    "mapping. Operator tool. Use when checking whether a cluster is reachable before trusting " +
    "its job states, or when job states look stale. Read-only and free; it never contacts a cluster.",

  list_hpc_jobs:
    "List Slurm jobs as the reconciler last observed them: Slurm state, reason, exit code, " +
    "whether the job is settled (left the controller with a finished accounting record), its " +
    "verdict once settled, and elapsed time against its time limit. Filter " +
    "by cluster and by open, settled or all. Each job says how old its observation is and " +
    "whether it is stale. Operator tool. Use when following Slurm jobs or looking for ones that " +
    "failed or stopped reporting. Read-only and free; it never contacts a cluster, so call it as " +
    "often as you like.",

  get_hpc_job:
    "Get one Slurm job as the reconciler last observed it, by its Xcelsior job id (from " +
    "list_hpc_jobs). A job still in the controller is never settled, because Slurm can requeue " +
    "it under the same id. verdict is succeeded only for COMPLETED with ExitCode and " +
    "DerivedExitCode 0:0, so a script that exits 0 after a failed step reads failed. " +
    "reported_progress is the job's own progress report, when it writes one. Operator tool. " +
    "Use when watching one job to completion or explaining its outcome. Read-only and free; " +
    "it never contacts a cluster.",

  get_hpc_job_output:
    "Get the tail of a Slurm job's stdout (out) or stderr (err), by its Xcelsior job id, from " +
    "the copy the reconciler keeps. A copy older than the cluster's poll interval queues one " +
    "fetch (refresh_pending); read again after poll_interval_seconds. A settled job's copy is " +
    "final. Operator tool. Use when following a job's progress or finding why it failed. " +
    "Read-only and free; it never contacts a cluster, however often you call it.",

  submit_hpc_job:
    "Queue a batch job on a registered Slurm cluster (cluster_id from list_hpc_clusters) that " +
    "is open to agents. The control plane submits it on its next pass; poll get_hpc_job with " +
    "the returned job.xcelsior_job_id until in_slurm is true and the job settles, then read " +
    "get_hpc_job_output. idempotency_key is required: the same key returns the same job, so " +
    "retry with it, never with a new key. A research-only cluster (any Alliance system, such " +
    "as nibi) is refused with research_only_cluster, and a cluster closed to agents with " +
    "agent_access_denied. A charged run debits the wallet from Slurm's accounting after it " +
    "finishes. Operator tool. Use when an operator asks for work to run on a Slurm cluster. " +
    "Call it with confirm:false (the default) first: that previews the job and submits nothing. " +
    "Then call again with confirm:true.",

  cancel_hpc_job:
    "Cancel a Slurm job by its Xcelsior job id. Without confirm:true it returns a preview and " +
    "changes nothing. With it, a job not yet in Slurm is terminated at once and a running one " +
    "is marked for cancel, which the reconciler sends to the cluster on its next pass; watch " +
    "get_hpc_job for the settled state. A finished job answers already_finished. Work the job " +
    "has not written out is lost. A charged job pays for the time it ran and nothing after. " +
    "Operator tool. Use when the operator wants a Slurm job stopped.",

  // ── Operations ──────────────────────────────────────────────────────────
  retry_instance:
    "Retry a failed instance, creating a fresh fenced attempt while preserving the job's " +
    "identity and history. Use when an instance failed for a transient reason and the user wants " +
    "it to run again. Requires expected_version, the `version` get_instance returns, and an " +
    "idempotency key, so a " +
    "repeated call cannot produce a second attempt. Starts hourly billing again once the new " +
    "attempt runs." +
    " Call it with confirm:false (the default) first: that previews the instance and its current state, and changes nothing. Then call again with confirm:true to act.",

  reconcile_instance:
    "Force reconciliation of one instance so its recorded state is re-derived from what the host " +
    "actually reports. Use when an instance's status looks wrong or stale — for example, running " +
    "in our records but gone on the host. Requires expected_version (the `version` get_instance " +
    "returns) and an idempotency key. " +
    "Corrects bookkeeping only: it does not start, stop, or move the workload, and it changes " +
    "nothing about what the instance is billing." +
    " Call it with confirm:false (the default) first: that previews the instance and its current state, and changes nothing. Then call again with confirm:true to act.",

  drain_host:
    "Stop new placements on a platform host. Operator tool. Use before maintenance, or to stop " +
    "sending work to a host that is misbehaving. Workloads already running on the host keep " +
    "running and keep billing — draining is not eviction. Reversible with undrain_host; to " +
    "actually remove workloads, use evict_host_workloads, which needs a separate scope and its " +
    "own approval. Call it with confirm:false (the default) first: that previews the host and " +
    "changes nothing. Then call again with confirm:true.",

  undrain_host:
    "Return a drained host to service so the scheduler places new work on it again. Operator " +
    "tool. Use after maintenance completes. Requires expected_version and an idempotency key. " +
    "Affects future placements only; nothing currently running is changed. No direct cost, but " +
    "the host resumes accepting billable work. Call it with confirm:false (the default) first: " +
    "that previews the host and changes nothing. Then call again with confirm:true.",

  evict_host_workloads:
    "Prepare or execute eviction from a drained platform host. Operator tool, separately scoped " +
    "from drain_host. Use when workloads must leave for maintenance or an emergency. Without " +
    "confirm:true and a human-approved plan_id it only previews exact fenced attempts. Execution " +
    "issues graceful TERM without force escalation and returns pending until terminal attempt, " +
    "lease and allocation settlement; repeat the same plan to read progress. Uncheckpointed work " +
    "is lost when its container exits. Compute jobs requeue for a new placement and billing period; " +
    "serverless worker identities terminate for pool replacement. Drain alone never stops work.",

  retry_agent_command:
    "Retry a failed or dead-lettered worker command, preserving its identity and audit history. " +
    "Operator tool. Use when a control-plane command failed transiently and must be reissued " +
    "without creating a duplicate. Requires expected_version and an idempotency key, so retrying " +
    "cannot double-apply the command. Costs nothing by itself, but the command it reissues acts " +
    "on real infrastructure. Call it with confirm:false (the default) first: that previews the " +
    "retry and changes nothing. Then call again with confirm:true.",

  // ── Permissions ─────────────────────────────────────────────────────────
  get_permissions:
    "List what this connection is allowed to do on the user's Xcelsior account, in plain words, " +
    "what it is not allowed to do, which tools that locks, and where the user changes it. Use " +
    "when you first connect, so the user knows what they have handed over, and again whenever a " +
    "tool is refused with insufficient_scope or the user asks what you can do. Read-only and " +
    "free; it changes nothing.",

  request_permission:
    "Ask the user to give this connection a permission it lacks, returning an approval link for " +
    "them to open. Use when a tool was refused with insufficient_scope and the user wants the " +
    "task done; pass that refusal's `missing` permissions. Do not use it speculatively or for " +
    "permissions the task does not need. It grants nothing and costs nothing by itself: only the " +
    "user can approve, signed in to their dashboard, and they can remove the permission later. " +
    "Asking again for the same permissions returns the same link. A connection made by signing " +
    "in gets no link: the answer says to reconnect and approve on the consent screen instead.",

  // ── Billing ─────────────────────────────────────────────────────────────
  get_wallet_balance:
    "Get the account's wallet balance and available credits in CAD. Use before committing to " +
    "spend, or when the user asks what they have left. Read-only and free.",

  create_lightning_deposit:
    "Create a Lightning invoice to add funds, returning the BOLT11 invoice to pay and when it " +
    "expires. Use when the user wants to fund over Lightning rather than on-chain — it settles " +
    "in seconds instead of waiting for block confirmations, which is the reason to prefer it. " +
    "Call it with confirm:false (the default) first: that previews the invoice and creates nothing. " +
    "Then call again with confirm:true. " +
    "Check list_funding_options first: this rail can be configured and still be down, and it " +
    "answers 503 when it is. It creates an invoice, it moves nothing until the invoice is paid. " +
    "Safe to retry with the same idempotency_key; a different amount under a key already used is " +
    "refused rather than creating a second invoice. Needs billing:topup.",

  get_lightning_deposit:
    "Check a Lightning deposit: whether the invoice was paid and whether the wallet has been " +
    "credited. Use after create_lightning_deposit rather than inferring from get_wallet_balance, " +
    "which cannot tell an unpaid invoice from a paid one that has not settled. The deposit_id " +
    "comes from create_lightning_deposit. Read-only and free.",

  create_crypto_deposit:
    "Create a Bitcoin deposit and return the address to send to, the exact BTC amount, and when " +
    "the quoted rate expires. Use after list_funding_options shows crypto available and the user " +
    "wants to fund without a card or a browser — this is the whole rail, no dashboard step. " +
    "Call it with confirm:false (the default) first: that previews the deposit and creates nothing. " +
    "Then call again with confirm:true. It " +
    "creates a request, it does not move money: nothing is added until the user sends the coins " +
    "and the network confirms, which get_crypto_deposit reports. Safe to retry with the same " +
    "idempotency_key; retrying with a different amount under a key already used is refused " +
    "rather than quietly creating a second deposit. The rate is locked only until it expires, so " +
    "state the amount and the deadline back to the user. Needs billing:topup.",

  get_crypto_deposit:
    "Check a Bitcoin deposit: whether the coins arrived, how many confirmations, and whether the " +
    "wallet has been credited. Use after create_crypto_deposit to tell the user where their " +
    "funding is, and prefer it to guessing from get_wallet_balance — an unconfirmed deposit is " +
    "not a balance yet, and the difference is why the number has not moved. The deposit_id comes " +
    "from create_crypto_deposit. Read-only and free.",

  list_funding_options:
    "List the ways this account can add funds, and which are working right now: card, Bitcoin, " +
    "Lightning and PayPal, with the current BTC rate when crypto is available. Use when a card " +
    "is declined or the user has none on file: another rail may be open, so a refused charge is " +
    "usually not a dead end. Bitcoin and Lightning deposits are made from the dashboard's billing " +
    "page. A rail can be configured and still be unavailable, so report what " +
    "`available` says rather than what `enabled` says. Read-only and free; it creates no " +
    "deposit and moves no money.",

  get_wallet_history:
    "List the wallet's transactions — deposits, charges and refunds, newest first, each with an " +
    "amount and what it was for. Use when a balance is lower than expected, or the user asks " +
    "where their money went or what they were billed for: get_wallet_balance returns the number " +
    "and this is the only tool that explains it. For what the balance will do next rather than " +
    "what it did, use get_spend_envelope, which answers burn rate and runway. Returns one page " +
    "with `total` and `next_cursor`; pass that cursor as `before` for older transactions, and " +
    "stop when it is null. Read-only and free.",

  get_spend_envelope:
    "How long the balance lasts at the current burn rate, and which instances are consuming it. " +
    "Returns balance, burn rate per hour, seconds until zero, and a per-instance breakdown. Use " +
    "before starting long unattended work, when the user asks how long they can keep running, or " +
    "when deciding whether to top up. Read-only and free.\n\n" +
    "At zero the platform stops running instances automatically with reason 'low_balance' — work " +
    "is interrupted, not merely billed. If auto-top-up is configured it charges first; check " +
    "get_wallet_balance for that. This projects the *balance*, not the *work*: nothing here " +
    "estimates when a job will finish. An instance also stops at its own spending limit, which " +
    "can come first; get_instance_budget says when. Treat the runway as 'how long before it " +
    "stops if nobody acts', not 'whether the job will make it'.",

  estimate_job_cost:
    "Estimate what a GPU job will cost in CAD: hourly rate and projected total for the duration, " +
    "on-demand by default or spot when the workload can checkpoint. Use when the user asks what " +
    "something would cost. Read-only and free — it estimates only. If you are about to launch, " +
    "call should_i_run_this instead, which also checks the balance.",

  list_invoices:
    "List the account's billing invoices with their periods and amounts in CAD. Use when the " +
    "user asks what they have been charged or wants a specific invoice. Read-only and free.",

  configure_auto_topup:
    "Set up or change automatic wallet top-ups: when the balance falls below the threshold, the " +
    "saved card is charged for the amount, without anyone present. " +
    "Use this when the user wants to stop running out mid-job, or asks to change, pause or stop " +
    "existing auto top-ups. Call it with enabled=false to turn it off. " +
    "CHANGES UNATTENDED SPENDING: raising the amount or the threshold means larger or more " +
    "frequent charges that happen with nobody watching, so state the new numbers back to the user " +
    "and get their agreement before calling. Lowering them or disabling needs no such care — it " +
    "only ever reduces what can happen. " +
    "Every change is recorded on the account, and the response includes the previous settings so " +
    "you can tell the user exactly what changed. " +
    "Call it with confirm:false (the default) first: that previews the new settings and the card " +
    "that will be kept, and changes nothing. Then call again with confirm:true. " +
    "Raising a cap still needs an approved plan; lowering one applies on that confirmed call. When a widening needs approval " +
    "the response comes back with preview:true, a plan_id and an approval_url instead of a " +
    "change: send the user to that URL, then call this again passing plan_id and nothing else. " +
    "The settings are taken from the approved plan rather than the second call, so an approval " +
    "cannot be spent on different numbers. Charged funds cannot be recovered by changing " +
    "this setting. Do not retry blindly after a timeout: inspect the returned plan or current " +
    "settings before creating another change.",

  get_auto_topup:
    "Show the current automatic top-up settings: whether it is on, the balance that triggers a " +
    "charge, and how much is charged. Use when the user asks what their auto top-up is set to, " +
    "before changing it so you can state what is changing, or when a wallet was topped up with " +
    "nobody present and they want to know why. Read-only and free — configure_auto_topup is what " +
    "changes them, and calling that to find out the current values would alter the unattended " +
    "spending you were only trying to read.",

  top_up_wallet:
    "Charge a card already saved on the account and credit the wallet. " +
    "Use this when the user asks to add funds — 'put $20 on my account', 'top me up' — or when a " +
    "balance check shows they will run out mid-job. " +
    "Say the amount in CAD; identify the card the way the user did — 'the Visa', 'the one ending " +
    "4242' — using card_brand and/or card_last4, or omit both to use their default card. Call " +
    "list_payment_methods first if you are unsure what is on file. " +
    "Not idempotent without a stable idempotency key: a repeat can charge twice. " +
    "MOVES REAL MONEY: confirm the amount with the user before calling, and never retry a call " +
    "that timed out without passing the same idempotency key — the charge may already have gone " +
    "through. If more than one saved card matches, this refuses and lists them rather than " +
    "guessing; ask which one. If the bank requires verification the card is NOT charged and a link " +
    "is returned for the user to confirm in a browser — list_pending_verifications shows later " +
    "whether that was ever done, which a balance check cannot tell you. " +
    "The wallet is credited when the payment processor confirms, moments later — not when this " +
    "returns, so do not report a new balance you have not read. A completed charge is " +
    "irreversible through this tool; any refund is a separate authorized action." +
    " Call it with confirm:false (the default) first: that previews the card the server would charge and the amount, and charges nothing, and changes nothing. Then call again with confirm:true to act.",

  list_payment_methods:
    "List the cards already saved on the account: brand, last four digits, expiry, and which one " +
    "is the default. Use when the user asks what is on file, or before a top-up so you can name " +
    "the card — 'the Visa ending 4242' — rather than guessing. Read-only and free. " +
    "Cards are added by the user in the dashboard, never here; this reads what is already there " +
    "and returns no card number and no secret.",

  // ── Company knowledge (optional; only registered when enabled) ──────────
  list_pending_verifications:
    "List top-ups that stopped because the cardholder's bank wants them to confirm — the money " +
    "has not moved and the wallet was not credited. Use when a user asks whether a top-up went " +
    "through, when a balance is lower than they expect after topping up, or when top_up_wallet " +
    "returned a verification link earlier in the conversation and you need to know whether it " +
    "was ever followed. A balance check cannot answer this: an unconfirmed charge looks " +
    "identical to one that was never attempted. Read-only and free, and it returns no " +
    "credential — completing the challenge happens in a browser, from the link the user was " +
    "given, and nothing here can finish a payment on their behalf.",

  create_instance_snapshot:
    "Create a reusable image from a running instance's container, so the exact environment can be " +
    "launched again later or run across several machines at once. Use when the user wants to " +
    "keep a working setup, reproduce a result, or prepare an image to sweep — installing " +
    "packages again on a fresh instance is what this avoids. The image is built on the host in " +
    "the background and is not usable until it reports ready; list_user_images shows the " +
    "status. Costs storage while it exists, and taking the same name and tag twice is refused " +
    "rather than overwriting, so an existing image must be deleted first." +
    " Call it with confirm:false (the default) first: that previews which instance would be saved under which image name, and changes nothing. Then call again with confirm:true to act.",

  list_user_images:
    "List the saved images this account can launch from, with their status, size, and the job " +
    "each was captured from. Use to find an image_id — create_image_sweep and a snapshot-based " +
    "launch both need one and it cannot be guessed — or to check whether a snapshot taken " +
    "earlier has finished building. Read-only and free.",

  delete_user_image:
    "Permanently delete a saved image, stopping its storage cost. Use when the user says an " +
    "image is no longer needed, or when a snapshot must be retaken under a name that is " +
    "already taken, since create_instance_snapshot refuses to overwrite. Irreversible through " +
    "the API: anything that referenced the image — a past sweep, a launch you might want to " +
    "reproduce — can no longer be launched from it. Check list_user_images first if there is " +
    "any doubt about which image is which.",

  create_image_sweep:
    "Find out whether one image actually behaves the same on different machines, by running it " +
    "on several at once and comparing what each container ended up with — package versions, " +
    "environment, entrypoint. Use when something works on one host and not another, when a " +
    "result will not reproduce, or when the user asks whether an environment is really " +
    "identical across nodes; that question cannot be answered from list_instances, which shows " +
    "what is running but not what is inside it. Not the tool for simply wanting several " +
    "instances — that is create_instance called N times, and it produces no record to compare " +
    "across. Each instance needs a spending limit, max_minutes or max_spend_cad, and stops " +
    "itself at it; the sweep may spend N times that limit. Called without plan_id it only " +
    "quotes the sweep and " +
    "returns a plan awaiting approval, and nothing runs until that plan is approved and this " +
    "tool is called again with plan_id and confirm:true. The approved plan carries the member " +
    "count, so approving three cannot launch sixty-four. " +
    "Not idempotent: each call without plan_id creates another plan awaiting approval, so " +
    "retrying a call that appeared to fail leaves two plans for the same work. Returns a " +
    "sweep_id once it launches; pass that to get_image_sweep to see whether the members agree.",

  get_image_sweep:
    "Get one sweep: its members, which of them launched, the hosts they landed on, and whether " +
    "their environments are byte-identical. Use after create_image_sweep to see whether the " +
    "members agree, and to find which field differs when they do not — the verdict names the " +
    "differing keys rather than only reporting a mismatch. A member that never reported a " +
    "fingerprint is unknown, never counted as agreeing. Read-only and free.",

  search:
    "Search Xcelsior's published knowledge — product documentation, the platform overview, the " +
    "GPU pricing table, and live marketplace listings — and return citable results. Use when the " +
    "user asks how something works, what a term means, or what Xcelsior offers, rather than " +
    "asking about their own account. Returns an id, a title, and an absolute URL for each hit; " +
    "pass an id to fetch to read the full document. Read-only and free. Covers published " +
    "material only, so results reflect the docs site and can change without notice.",

  fetch:
    "Retrieve the full text of one document returned by search, along with the public URL a " +
    "reader can open. Use after search, with an id it returned — ids are not guessable and an " +
    "unknown one returns not_found rather than a nearby match. Read-only and free.",
};

/**
 * Indexed loosely for the same reason `TOOL_SCOPES` is: `audit/context.ts`
 * looks up whatever name arrived, and a missing entry must read as `undefined`
 * rather than be a type error that invites a cast. The completeness guarantee
 * lives on the declaration above.
 */
export const TOOL_DESCRIPTIONS: Record<string, string> = DESCRIPTIONS;
