/**
 * The preview every launch path returns: what a person is asked to approve.
 *
 * `create_instance` was the first tool to say the limit, the time it buys, that
 * the instance stops itself, when the approval expires and a link that opens.
 * `run_training_job`, `schedule_under_budget`, `create_image_sweep` and
 * `run_pipeline` launch instances too, and each said less: one reported
 * `approval_required` from the call rather than the plan, and none stated a
 * limit, because none had one. They share this module so the facts an agent
 * must tell a user are written once.
 *
 * Each `describe…` returns the structured result, the plan's approval facts,
 * and the one-paragraph `prompt` an approval request in the client shows
 * (`lib/approval-prompt.ts`).
 */
import { z } from "zod";
import { structuredResult } from "./format.js";
import {
  LAUNCHING_STAGE_ACTIONS,
  MAX_RUNTIME_MINUTES,
  MAX_SPEND_CAD,
  chooseLimit,
  formatCad,
  formatDuration,
  numberOrNull,
  planApproval,
  runwayPhrase,
  spendCapFacts,
  tellTheUser,
  type PlanApproval,
  type SpendCapFacts,
} from "./spend-cap.js";

/** What a limit does not cover, said beside every limit a preview states. */
export const GPU_TIME_ONLY = "The limit covers GPU time; volumes you attach are billed separately.";

/** A prepared plan, described for the agent and for an approval prompt. */
export interface PreparedPreview {
  /** The structured result; `message` is also the text result. */
  result: Record<string, unknown> & { message: string };
  approval: PlanApproval;
  /** What an approval request shown in the client says. */
  prompt: string;
  /**
   * The tool that executes the plan once it is approved, when one tool does.
   * `presentPreview` names it in the next step it gives the agent.
   */
  executeWith?: string;
}

/** What the person asked to launch, as the tool received it. */
export interface LaunchRequest {
  gpuModel?: unknown;
  numGpus?: unknown;
  image?: unknown;
  /** The launch's choice for a host failure (`restart_elsewhere_on_host_failure`). */
  restartElsewhereOnHostFailure?: boolean;
}

/**
 * What the plan does if its machine fails mid-run, as the preview states it.
 * The server binds the choice into the plan's canonical spec, so the approval
 * covers it.
 */
export function hostFailurePhrase(request: LaunchRequest): string {
  return request.restartElsewhereOnHostFailure
    ? "If the machine fails mid-run: the run ends as a host failure, a new rental of the same GPU " +
        "starts at once at the front of the line on another machine (with its own quote, funding " +
        "hold and spending limit), and a failure credit is added within the account's limit."
    : "If the machine fails mid-run: the run ends as a host failure, a failure credit is added " +
        "within the account's limit, and the user is offered a new rental at the front of the line on another machine, which starts " +
        "only when they confirm it.";
}

/** The image every catalog worker has pulled: Ubuntu 22.04 with CUDA 12.4. */
export const DEFAULT_IMAGE = "nvidia/cuda:12.4.1-devel-ubuntu22.04";

/**
 * `Ubuntu 22.04 with CUDA 12.4` for an NVIDIA CUDA image, else the image's
 * name. Null when there is none.
 */
export function imagePhrase(image: unknown): string | null {
  if (typeof image !== "string" || !image.trim()) return null;
  const cuda = /^(?:docker\.io\/)?nvidia\/cuda:(\d+\.\d+)(?:\.\d+)?-[a-z]+-ubuntu(\d+\.\d+)$/.exec(image.trim());
  return cuda ? `Ubuntu ${cuda[2]} with CUDA ${cuda[1]}` : image.trim();
}

/** `1 × RTX 2060`, `2 × GPUs`, or `a GPU`. */
function hardwarePhrase(request: LaunchRequest): string {
  const count = numberOrNull(request.numGpus) ?? 1;
  const model = typeof request.gpuModel === "string" && request.gpuModel.trim()
    ? request.gpuModel.trim()
    : null;
  if (model) return `${count} × ${model}`;
  return count === 1 ? "a GPU" : `${count} GPUs`;
}

/** `until 05:03 UTC (in about 1 hour)` */
function untilPhrase(approval: PlanApproval): string {
  if (!approval.expiry) return "";
  const { stamp, relative } = approval.expiry;
  return `until ${stamp}${relative ? ` (${relative})` : ""}`;
}

/**
 * What the user reads: the question, what it costs, and a link titled with
 * what it approves. The agent sends it as written, so it never depends on an
 * agent summarizing a list of facts, and it never carries the plan's id.
 *
 * Null when no person has to approve, or the server did not confirm a limit
 * (the user must not be told a price nobody enforces).
 */
function launchUserMessage(approval: PlanApproval, cap: SpendCapFacts, request: LaunchRequest): string | null {
  if (!approval.needsApproval || !approval.approvalUrl || cap.limitMicros === null) return null;
  const hardware = hardwarePhrase(request);
  const image = imagePhrase(request.image);
  const duration = cap.minutes === null ? null : formatDuration(cap.minutes);
  const rate = cap.hourlyMicros ? `${formatCad(cap.hourlyMicros)}/hour` : null;
  const ask =
    `May I start ${hardware}${image ? ` (${image})` : ""}` +
    `${duration ? ` for up to ${duration}` : ""}? ` +
    `${rate ? `At ${rate} it costs` : "It costs"} at most ${formatCad(cap.limitMicros)}, ` +
    "and it stops itself at that limit. Nothing runs until you approve it.";
  const title =
    `Approve ${hardware}${duration ? ` · ${duration}` : ""} · up to ${formatCad(cap.limitMicros)}`;
  const until = untilPhrase(approval);
  return `${ask}\n\n[${title}](${approval.approvalUrl})${until ? `\nThe link works ${until}.` : ""}`;
}

/** The prompt a client shows: the same question, short, with no ids. */
function launchPrompt(approval: PlanApproval, cap: SpendCapFacts, request: LaunchRequest, protectedLaunch: boolean): string {
  const hardware = hardwarePhrase(request);
  const image = imagePhrase(request.image);
  const duration = cap.minutes === null ? null : formatDuration(cap.minutes);
  const rate = cap.hourlyMicros ? ` at ${formatCad(cap.hourlyMicros)}/hour` : "";
  const limit = cap.limitMicros === null
    ? ""
    : `, at most ${formatCad(cap.limitMicros)}${rate}. It stops itself at that limit`;
  const until = untilPhrase(approval);
  if (protectedLaunch) {
    return `${hardware}${image ? ` (${image})` : ""}${duration ? ` for up to ${duration}` : ""}${limit}. ` +
      (until ? `This plan is locked and valid ${until}.` : "This plan is locked.");
  }
  return (
    `Approve on Xcelsior: ${hardware}${image ? ` (${image})` : ""}` +
    `${duration ? ` for up to ${duration}` : ""}${limit}. ` +
    "This opens the plan in your browser, where you approve or decline it." +
    `${until ? ` The link works ${until}.` : ""}`
  );
}

function capitalized(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/**
 * The two ways to state a limit, as tool inputs.
 *
 * Optional in the schema and required in the handler: the execute call carries
 * only `plan_id`, and the limit is already bound into the approved plan.
 */
export function limitInputs(subject = "the instance") {
  return {
    max_minutes: z
      .number()
      .int()
      .min(1)
      .max(MAX_RUNTIME_MINUTES)
      .optional()
      .describe(
        `How long ${subject} may run, in minutes. The server turns this into a spending ` +
          `limit at the quoted hourly rate and ${subject} stops itself when it is reached. ` +
          "Give this or max_spend_cad when preparing a plan, never both.",
      ),
    max_spend_cad: z
      .number()
      .gt(0)
      .max(MAX_SPEND_CAD)
      .optional()
      .describe(
        `The most ${subject} may spend on GPU time, in CAD. ${capitalized(subject)} stops ` +
          "itself when it is reached. Give this or max_minutes when preparing a plan, never both.",
      ),
  };
}

/** The limit in the fields the API enforces. */
export type LimitFields = { max_runtime_minutes: number } | { max_spend_micros: number };

/** A tool result, as `structuredResult` builds one. */
export type ToolResult = {
  content: Array<{ type: "text"; text: string }>;
  structuredContent: Record<string, unknown>;
  isError?: boolean;
  /** Result metadata, such as the challenge that reopens ChatGPT's sign-in. */
  _meta?: Record<string, unknown>;
};

/**
 * Exactly one limit, as API fields, or the refusal to return before anything
 * is sent. A plan without a limit is the plan that authorized an hour while
 * the agent told the user ten minutes.
 */
export function requireLimit(
  minutes: number | undefined,
  cad: number | undefined,
  options: { perInstance?: boolean } = {},
): { ok: true; fields: LimitFields } | { ok: false; result: ToolResult } {
  const limit = chooseLimit(minutes, cad);
  if (limit.kind === "minutes") return { ok: true, fields: { max_runtime_minutes: limit.minutes } };
  if (limit.kind === "micros") return { ok: true, fields: { max_spend_micros: limit.micros } };
  const missing = limit.kind === "missing";
  const message = missing
    ? options.perInstance
      ? "Not prepared: every launch needs a spending limit. Say how long each instance may run " +
        "(max_minutes) or how much each may spend (max_spend_cad), and tell the user that " +
        "number and the total for all of them. Each instance stops itself at that limit. " +
        "Nothing was sent to Xcelsior."
      : "Not prepared: every launch needs a spending limit. Say how long the instance may " +
        "run (max_minutes) or how much it may spend (max_spend_cad), and tell the user that " +
        "number. The instance stops itself at that limit, so choose what the work needs: a " +
        "10-minute smoke test is max_minutes: 10. Nothing was sent to Xcelsior."
    : "Not prepared: give max_minutes or max_spend_cad, not both. Only one limit is " +
      "enforced, so choose the one you will tell the user. Nothing was sent to Xcelsior.";
  return {
    ok: false,
    result: structuredResult({
      ok: false,
      preview: true,
      error: missing ? "spend_limit_required" : "spend_limit_conflict",
      required_one_of: ["max_minutes", "max_spend_cad"],
      message,
    }, message),
  };
}

/** An approval prompt's text: `text`, then when the approval expires. */
export function promptWithExpiry(text: string, approval: PlanApproval): string {
  return `${text}${expirySentence(approval)}`;
}

/** `when the approval expires …` is appended by tellTheUser; this is the prompt's. */
function expirySentence(approval: PlanApproval): string {
  if (!approval.expiry) return "";
  const { stamp, relative } = approval.expiry;
  return ` The approval expires at ${stamp}${relative ? ` (${relative})` : ""}.`;
}

/** `CA$0.0133 of GPU time, about 10 minutes at CA$0.08/hr` */
function limitPhrase(cap: SpendCapFacts): string {
  if (cap.limitMicros === null) return "";
  const runway = runwayPhrase(cap.minutes, cap.hourlyMicros);
  return `${formatCad(cap.limitMicros)} of GPU time${runway ? `, ${runway}` : ""}`;
}

function stopsEarly(cap: SpendCapFacts): string {
  return cap.stopMarginSeconds
    ? ` (about ${cap.stopMarginSeconds} seconds early, so the bill stays within it)`
    : "";
}

function spendingLimit(cap: SpendCapFacts): Record<string, unknown> | null {
  if (cap.limitMicros === null) return null;
  return {
    amount: formatCad(cap.limitMicros),
    max_spend_micros: cap.limitMicros,
    approx_minutes: cap.minutes === null ? null : Math.round(cap.minutes * 10) / 10,
    hourly_rate: cap.hourlyMicros ? `${formatCad(cap.hourlyMicros)}/hr` : null,
    stops_itself_at_limit: true,
  };
}

function limitFacts(cap: SpendCapFacts, which = "the spending limit"): string[] {
  const facts: string[] = [];
  if (cap.limitMicros !== null) facts.push(`${which} (${formatCad(cap.limitMicros)})`);
  if (cap.minutes !== null) facts.push(`about how long it lasts (${formatDuration(cap.minutes)})`);
  return facts;
}

/**
 * A launch preview an agent cannot misreport.
 *
 * The result that prompted this carried `approval_required: false` beside
 * `approval_mode: "human"`, no price, no expiry and a relative link, and its
 * text said only "Review and approve this launch plan". The agent filled the
 * gaps itself and was wrong. So the text states each fact the user has to be
 * told: the limit, the time it buys, that the instance stops itself, when the
 * approval expires, and a link that opens.
 *
 * `tool` is the tool that executes the plan once it is approved.
 */
export function describeLaunchPreview(
  plan: Record<string, unknown>,
  tool: string,
  request: LaunchRequest = {},
): PreparedPreview {
  const approval = planApproval(plan);
  const cap = spendCapFacts(plan);
  const id = approval.planId;
  const lines = [`Prepared launch plan ${id}. Nothing is running and nothing has been charged yet.`];
  if (cap.limitMicros !== null) {
    lines.push(
      `Spending limit: ${limitPhrase(cap)}. The instance stops itself at this limit` +
        `${stopsEarly(cap)}. Running longer needs another approval, through ` +
        "extend_instance_budget.",
    );
    lines.push(GPU_TIME_ONLY);
  } else {
    lines.push(
      "Warning: the server did not confirm a spending limit on this plan. Do not tell the user " +
        "it has one.",
    );
  }
  if (tool === "create_instance") lines.push(hostFailurePhrase(request));
  lines.push(...approval.lines);

  const userMessage = launchUserMessage(approval, cap, request);
  if (userMessage) {
    // The next step (wait for the approval, or end the turn with this
    // message) depends on whether the client showed the prompt, so
    // presentPreview adds it.
    lines.push(
      "Tell the user with user_message, as written: it asks for their approval and says the " +
        `spending limit (${formatCad(cap.limitMicros!)})` +
        `${cap.minutes !== null ? `, about how long it lasts (${formatDuration(cap.minutes)})` : ""}` +
        `${approval.expiry ? ` and when the approval expires (${approval.expiry.stamp})` : ""}, ` +
        "with the approval link.",
    );
  } else {
    const tell = tellTheUser(limitFacts(cap), approval);
    lines.push(
      approval.needsApproval
        ? `${tell}Then watch the plan with get_mcp_action_status (plan_id ${id}); once it is ` +
            `approved, call ${tool} with confirm:true and plan_id ${id}.`
        : `${tell}Then call ${tool} with confirm:true and plan_id ${id} to launch; ` +
            "get_mcp_action_status shows the plan's state.",
    );
  }

  const message = lines.join("\n");
  return {
    result: {
      ...plan,
      preview: true,
      approval_required: approval.needsApproval,
      approval_url: approval.approvalUrl,
      spending_limit: spendingLimit(cap),
      ...(tool === "create_instance"
        ? { restart_elsewhere_on_host_failure: request.restartElsewhereOnHostFailure === true }
        : {}),
      ...(userMessage ? { user_message: userMessage } : {}),
      message,
    },
    approval,
    prompt: launchPrompt(approval, cap, request, plan.passphrase_required === true),
    ...(userMessage || plan.passphrase_required === true ? { executeWith: tool } : {}),
  };
}

/**
 * A sweep preview: N instances, each with the same limit, and the total.
 *
 * The total is what the person is approving — the plan's estimate is the
 * member count times the per-instance limit — so it is stated beside the
 * per-instance figure rather than left for the agent to multiply.
 */
export function describeSweepPreview(
  plan: Record<string, unknown>,
  request: { imageId?: unknown; count?: unknown } = {},
): PreparedPreview {
  const approval = planApproval(plan);
  const cap = spendCapFacts(plan);
  const id = approval.planId;
  const spendCap = (plan.spend_cap ?? null) as Record<string, unknown> | null;
  const members = numberOrNull(plan.members) ?? numberOrNull(request.count);
  const total =
    numberOrNull(spendCap?.total_max_spend_micros) ??
    numberOrNull(plan.estimate_micros) ??
    (cap.limitMicros !== null && members !== null ? cap.limitMicros * members : null);
  const count = members === null ? "the" : `${members}`;
  const image = request.imageId ? ` from image ${String(request.imageId)}` : "";

  const lines = [
    `Prepared image sweep plan ${id}: ${count} instances${image}. Nothing is running and ` +
      "nothing has been charged yet.",
  ];
  if (cap.limitMicros !== null) {
    lines.push(
      `Spending limit: ${limitPhrase(cap)} per instance` +
        `${total !== null ? `, up to ${formatCad(total)} for all ${count} instances` : ""}. ` +
        `Each instance stops itself at its limit${stopsEarly(cap)}. Running one longer needs ` +
        "another approval, through extend_instance_budget.",
    );
    lines.push(GPU_TIME_ONLY);
  } else {
    lines.push(
      "Warning: the server did not confirm a spending limit on this sweep. Do not tell the " +
        "user it has one.",
    );
  }
  lines.push(...approval.lines);

  const facts = limitFacts(cap, "the spending limit per instance");
  if (total !== null) facts.push(`the most the sweep can spend (${formatCad(total)})`);
  const tell = tellTheUser(facts, approval);
  lines.push(
    approval.needsApproval
      ? `${tell}Then watch the plan with get_mcp_action_status (plan_id ${id}); once it is ` +
          `approved, call create_image_sweep with confirm:true and plan_id ${id}.`
      : `${tell}Then call create_image_sweep with confirm:true and plan_id ${id} to launch.`,
  );

  const message = lines.join("\n");
  const prompt =
    (plan.passphrase_required === true
      ? `Locked image sweep of ${count} instances${image}.`
      : `Approve image sweep plan ${id} in Xcelsior: ${count} instances.`) +
    (cap.limitMicros !== null
      ? ` Spending limit: ${limitPhrase(cap)} per instance` +
        `${total !== null ? `, up to ${formatCad(total)} in all` : ""}. Each instance stops ` +
        `itself at its limit. ${GPU_TIME_ONLY}`
      : "") +
    expirySentence(approval);
  const perInstance = spendingLimit(cap);
  return {
    result: {
      ...plan,
      preview: true,
      action_type: "create_image_sweep",
      approval_required: approval.needsApproval,
      approval_url: approval.approvalUrl,
      spending_limit: perInstance === null
        ? null
        : {
            ...perInstance,
            per: "instance",
            members,
            total_amount: total === null ? null : formatCad(total),
            total_max_spend_micros: total,
          },
      message,
    },
    approval,
    prompt,
    ...(plan.passphrase_required === true ? { executeWith: "create_image_sweep" } : {}),
  };
}

/** What the run_pipeline result always said: quoted is not approved, and not running. */
const PIPELINE_NOTE =
  "This pipeline is QUOTED and NOT YET APPROVED — nothing has run. Tell the user the total " +
  "above is what they are approving, and that no stage starts until they approve it. After " +
  "approval, use get_pipeline_status to see which stage is live; do not report any stage as " +
  "finished until that says so.";

/**
 * A pipeline preview: the total, and the limit of every stage that launches
 * an instance. The server makes such a stage's estimate its limit, so the
 * total is the sum of what each instance may spend plus the other stages.
 */
export function describePipelinePreview(data: Record<string, unknown>): PreparedPreview {
  const approval = planApproval(data);
  const id = approval.planId;
  const stages = (Array.isArray(data.stages) ? data.stages : []) as Array<Record<string, unknown>>;
  const total = numberOrNull(data.approved_max_micros);
  const launching = stages.filter((stage) => LAUNCHING_STAGE_ACTIONS.has(String(stage.action_type)));

  const lines = [
    `Prepared pipeline plan ${id} with ${stages.length} ${stages.length === 1 ? "stage" : "stages"}. ` +
      "It is quoted and not yet approved: nothing has run and nothing has been charged.",
  ];
  const facts: string[] = [];
  const promptStages: string[] = [];
  launching.forEach((stage, position) => {
    const cap = spendCapFacts(stage);
    const index = numberOrNull(stage.index) ?? stages.indexOf(stage);
    const label = `Stage ${index + 1} ("${String(stage.name ?? "")}")`;
    if (cap.limitMicros === null) {
      lines.push(
        `Warning: the server did not confirm a spending limit for ${label}. Do not tell the ` +
          "user it has one.",
      );
      return;
    }
    lines.push(
      `${label} launches an instance with a spending limit of ${limitPhrase(cap)}; the ` +
        `instance stops itself at that limit${stopsEarly(cap)}.`,
    );
    const minutes = cap.minutes === null ? "" : `, about ${formatDuration(cap.minutes)}`;
    facts.push(
      `${position === 0 ? "the spending limit of " : ""}stage "${String(stage.name ?? "")}"` +
        ` (${formatCad(cap.limitMicros)}${minutes})`,
    );
    promptStages.push(
      ` Stage "${String(stage.name ?? "")}" launches an instance limited to ` +
        `${formatCad(cap.limitMicros)}${minutes}; it stops itself at that limit.`,
    );
  });
  if (launching.length) lines.push(GPU_TIME_ONLY);
  if (total !== null) {
    lines.push(
      `The pipeline may spend up to ${formatCad(total)} in all; a stage that would take it ` +
        "past that never starts.",
    );
    facts.push(`the most the pipeline can spend (${formatCad(total)})`);
  }
  lines.push(...approval.lines);
  const tell = tellTheUser(facts, approval);
  lines.push(
    `${tell}No stage starts until the user approves it. After approval, use ` +
      `get_pipeline_status (plan_id ${id}) to see which stage is live; do not report any stage ` +
      "as finished until that says so.",
  );

  const message = lines.join("\n");
  const prompt =
    `Approve pipeline plan ${id} in Xcelsior: ${stages.length} ` +
    `${stages.length === 1 ? "stage" : "stages"}` +
    `${total !== null ? `, up to ${formatCad(total)} in all` : ""}.` +
    promptStages.join("") +
    (promptStages.length ? ` ${GPU_TIME_ONLY}` : "") +
    expirySentence(approval);
  return {
    result: {
      ...data,
      preview: true,
      status: "awaiting_approval",
      approval_required: approval.needsApproval,
      approval_url: approval.approvalUrl,
      note: PIPELINE_NOTE,
      message,
    },
    approval,
    prompt,
  };
}
