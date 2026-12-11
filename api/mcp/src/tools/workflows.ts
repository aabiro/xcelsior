import { z } from "zod";
import type { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import type { XcelsiorApiClient } from "../client/api.js";
import { apiProblem, formatApiError } from "../client/errors.js";
import { jsonText, structuredResult } from "../lib/format.js";
import { waitForInstance } from "../lib/polling.js";
import {
  DEFAULT_IMAGE,
  describeLaunchPreview,
  describePipelinePreview,
  limitInputs,
  requireLimit,
} from "../lib/launch-preview.js";
import { presentPreview, type ApprovalContext } from "../lib/approval-prompt.js";
import { answerRefusedStart, signInSchemes } from "../lib/approval-step-up.js";
import { PLAN_APP_TOOL_META } from "../lib/plan-app.js";
import { LAUNCHING_STAGE_ACTIONS, MAX_RUNTIME_MINUTES, MAX_SPEND_CAD, cadToMicros } from "../lib/spend-cap.js";
import { scopeDenial } from "../auth/denial.js";
import type { AuthUser } from "../auth/bearer.js";

function scopeDenied(tool: string, user: AuthUser | undefined) {
  const denial = scopeDenial(tool, user);
  return denial ? jsonText(denial) : null;
}

/** A row of `/api/v2/gpu/available`, as that route writes it. */
type GpuRow = {
  gpu_model?: string;
  vram_gb?: number;
  price_per_hour_cad?: number;
  count_available?: number;
  region?: string;
};

/** A row of `/api/v2/marketplace/spot-prices` (`SpotQuote.to_api_dict`). */
type SpotRow = { gpu_model?: string; rate_cad?: number; spot_cents?: number };

/**
 * Prepare a launch plan: the only way these workflows spend money.
 *
 * Both workflows used to POST /instance on confirm:true, so "approval applies"
 * in their descriptions was not true: an agent could launch and bill a GPU
 * without the user ever seeing the plan. Now confirm:true without an approved
 * plan_id only prepares one, exactly as create_instance does, and the preview
 * is create_instance's: `approval_required` comes from the plan's state (it was
 * `confirm`, a fact about the call), and the text states the limit, the time it
 * buys, that the instance stops itself, the expiry and an absolute link.
 */
async function prepareLaunchPlan(
  client: XcelsiorApiClient,
  spec: Record<string, unknown>,
  opts: { tool: string; idempotencyKey?: string; context: ApprovalContext },
) {
  // A plan without an image is approved and then refused by the host ("no
  // image specified"), so the user approved a launch that could never start.
  const image = withDefaultImage(spec.image);
  try {
    const plan = await client.post<Record<string, unknown>>("/api/v1/launch-plans", { ...spec, image }, {
      idempotencyKey: opts.idempotencyKey,
      retry: opts.idempotencyKey ? "idempotent" : "none",
    });
    const request = { gpuModel: spec.gpu_model, numGpus: spec.num_gpus, image };
    return presentPreview(describeLaunchPreview(plan, opts.tool, request), opts.context);
  } catch (e) {
    return jsonText({ preview: true, ...apiProblem(e) });
  }
}

/** The image a launch runs: the caller's, or the default every host has pulled. */
function withDefaultImage(image: unknown): string {
  return typeof image === "string" && image.trim() ? image.trim() : DEFAULT_IMAGE;
}

/** A pipeline stage as the tool takes it. */
type StageInput = {
  name: string;
  action_type: string;
  on_failure?: "halt" | "continue" | "retry";
  max_attempts?: number;
  estimate_micros?: number;
  max_minutes?: number;
  max_spend_cad?: number;
  args?: Record<string, unknown>;
};

/**
 * The stages as the API takes them, or why not.
 *
 * A stage that launches an instance carries exactly one limit: the stage's
 * `max_minutes` or `max_spend_cad`, or the API's own `max_runtime_minutes` or
 * `max_spend_micros` already in its args. It reaches the API in the args, where
 * the server binds it as money and makes it the stage's estimate. A limit on a
 * stage that launches nothing would be a limit nobody enforces, so it is
 * refused rather than dropped.
 */
function stagesWithLimits(
  stages: StageInput[],
): { ok: true; stages: Array<Record<string, unknown>> } | { ok: false; error: string; stage: string; message: string } {
  const out: Array<Record<string, unknown>> = [];
  for (const stage of stages) {
    const { max_minutes, max_spend_cad, ...rest } = stage;
    const args = { ...(stage.args ?? {}) };
    const given = [
      max_minutes !== undefined,
      max_spend_cad !== undefined,
      args.max_runtime_minutes !== undefined && args.max_runtime_minutes !== null,
      args.max_spend_micros !== undefined && args.max_spend_micros !== null,
    ].filter(Boolean).length;
    if (!LAUNCHING_STAGE_ACTIONS.has(stage.action_type)) {
      if (max_minutes !== undefined || max_spend_cad !== undefined) {
        return {
          ok: false,
          error: "spend_limit_not_applicable",
          stage: stage.name,
          message:
            `Not prepared: stage "${stage.name}" (${stage.action_type}) launches no instance, so ` +
            "max_minutes and max_spend_cad do not apply to it. Nothing was sent to Xcelsior.",
        };
      }
      out.push(rest);
      continue;
    }
    if (given !== 1) {
      return {
        ok: false,
        error: given === 0 ? "spend_limit_required" : "spend_limit_conflict",
        stage: stage.name,
        message: given === 0
          ? `Not prepared: stage "${stage.name}" launches an instance and needs a spending limit. ` +
            "Give the stage max_minutes or max_spend_cad, and tell the user that number; the " +
            "instance stops itself at it. Nothing was sent to Xcelsior."
          : `Not prepared: stage "${stage.name}" has more than one spending limit. Give ` +
            "max_minutes or max_spend_cad, not both. Nothing was sent to Xcelsior.",
      };
    }
    if (max_minutes !== undefined) args.max_runtime_minutes = max_minutes;
    if (max_spend_cad !== undefined) args.max_spend_micros = cadToMicros(max_spend_cad);
    out.push({ ...rest, args });
  }
  return { ok: true, stages: out };
}

type Executed =
  | { ok: true; jobId: string; job: Record<string, unknown> }
  | { ok: false; problem: Record<string, unknown> };

/** Execute an approved plan. The server refuses one that is not approved. */
async function executeLaunchPlan(
  client: XcelsiorApiClient,
  planId: string,
  idempotencyKey?: string,
): Promise<Executed> {
  try {
    const data = await client.post<Record<string, unknown>>(
      `/api/v1/launch-plans/${encodeURIComponent(planId)}/execute`,
      { confirm: true },
      { idempotencyKey, retry: idempotencyKey ? "idempotent" : "none" },
    );
    const job = (data.job ?? data.instance ?? {}) as Record<string, unknown>;
    const jobId = String(job.job_id ?? data.job_id ?? "");
    if (!jobId) {
      return {
        ok: false,
        problem: { ok: false, error: "the plan executed but returned no job_id", plan_id: planId, data },
      };
    }
    return { ok: true, jobId, job };
  } catch (e) {
    return { ok: false, problem: { ...apiProblem(e), plan_id: planId } };
  }
}

export function registerWorkflowTools(
  server: McpServer,
  client: XcelsiorApiClient,
  user?: AuthUser,
): void {
  server.registerTool(
    "run_training_job",
    {
      inputSchema: z.object({
        name: z.string().min(1).max(128),
        gpu_model: z.string().default("RTX 4090"),
        vram_needed_gb: z.number().min(0).default(0),
        num_gpus: z.number().int().min(1).max(64).default(1),
        image: z.string().optional(),
        git_repo: z.string().max(512).optional(),
        init_script: z.string().max(4096).optional(),
        pricing_mode: z.enum(["on_demand", "spot"]).default("on_demand"),
        host_id: z.string().optional(),
        // Required on the preview, enforced in the handler: the execute call
        // carries only plan_id, and the approved plan already holds the limit.
        ...limitInputs(),
        confirm: z
          .boolean()
          .default(false)
          .describe("Intent to launch. Launching also needs plan_id, approved by the user"),
        plan_id: z
          .string()
          .min(1)
          .max(160)
          .optional()
          .describe("The plan a call without it prepared. Executes only once the user has approved it"),
        idempotency_key: z.string().uuid().optional(),
        wait_timeout_seconds: z.number().int().min(30).max(1800).default(300),
        log_tail: z.number().int().min(1).max(200).default(50),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
      _meta: { ...PLAN_APP_TOOL_META, ...signInSchemes("run_training_job") },
    },
    async (args, extra) => {
      const denied = scopeDenied("run_training_job", user);
      if (denied) return denied;

      const spec = {
        name: args.name,
        gpu_model: args.gpu_model,
        vram_needed_gb: args.vram_needed_gb,
        num_gpus: args.num_gpus,
        image: args.image,
        git_repo: args.git_repo,
        init_script: args.init_script,
        pricing_mode: args.pricing_mode,
        host_id: args.host_id,
        interactive: true,
      };

      if (!args.confirm || !args.plan_id) {
        const limit = requireLimit(args.max_minutes, args.max_spend_cad);
        if (!limit.ok) return limit.result;
        return prepareLaunchPlan(client, { ...spec, ...limit.fields }, {
          tool: "run_training_job",
          idempotencyKey: args.idempotency_key,
          context: { server, extra, client, user },
        });
      }

      const executed = await executeLaunchPlan(client, args.plan_id, args.idempotency_key);
      if (!executed.ok) {
        return (
          (await answerRefusedStart(client, user, args.plan_id, executed.problem, "run_training_job")) ??
          jsonText(executed.problem)
        );
      }
      const jobId = executed.jobId;

      try {
        const wait = await waitForInstance(client, jobId, {
          timeoutMs: args.wait_timeout_seconds * 1000,
        });

        let logs: unknown = null;
        try {
          logs = await client.get(`/instances/${encodeURIComponent(jobId)}/logs`, {
            limit: args.log_tail,
          });
        } catch {
          logs = { note: "logs not yet available" };
        }

        // A launch that is still starting when the wait ends has not failed.
        // Only a run that ended in failure is not ok.
        return jsonText({
          ok: wait.ok || wait.timedOut,
          launched: true,
          plan_id: args.plan_id,
          job_id: jobId,
          status: wait.instance.status,
          timed_out: wait.timedOut,
          instance: wait.instance,
          logs,
          ...(wait.timedOut
            ? {
                next_step:
                  "The instance is launched and still starting. Follow it with watch_instance " +
                  "and this job_id. Calling run_training_job again with the same plan_id " +
                  "returns this same job; it does not launch another.",
              }
            : {}),
        });
      } catch (e) {
        // The launch happened; only following it failed. Say so, with the id,
        // so nobody launches again to find out.
        return jsonText({
          ok: false,
          launched: true,
          plan_id: args.plan_id,
          job_id: jobId,
          error: formatApiError(e),
          next_step: "The instance was launched. Follow it with watch_instance and this job_id.",
        });
      }
    },
  );

  server.registerTool(
    "schedule_under_budget",
    {
      inputSchema: z.object({
        max_hourly_cad: z
          .number()
          .positive()
          .describe(
            "The most to pay per GPU per hour. A rate ceiling, not a total: the total is " +
              "max_minutes or max_spend_cad.",
          ),
        gpu_model: z.string().optional(),
        vram_needed_gb: z.number().min(0).default(0),
        num_gpus: z.number().int().min(1).max(64).default(1),
        pricing_mode: z.enum(["on_demand", "spot"]).default("spot"),
        name: z.string().min(1).max(128).optional(),
        ...limitInputs(),
        confirm: z
          .boolean()
          .default(false)
          .describe("Intent to launch. Launching also needs plan_id, approved by the user"),
        plan_id: z
          .string()
          .min(1)
          .max(160)
          .optional()
          .describe("The plan a call without it prepared for the cheapest match. Executes only once approved"),
        idempotency_key: z.string().uuid().optional(),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: true },
      _meta: { ...PLAN_APP_TOOL_META, ...signInSchemes("schedule_under_budget") },
    },
    async (args, extra) => {
      const denied = scopeDenied("schedule_under_budget", user);
      if (denied) return denied;

      // The approved plan is the launch: it fixed the GPU and the price the
      // user agreed to. Searching again here could pick something else.
      if (args.confirm && args.plan_id) {
        const executed = await executeLaunchPlan(client, args.plan_id, args.idempotency_key);
        if (!executed.ok) {
          return (
            (await answerRefusedStart(client, user, args.plan_id, executed.problem, "schedule_under_budget")) ??
            jsonText(executed.problem)
          );
        }
        return jsonText({
          ok: true,
          launched: true,
          plan_id: args.plan_id,
          job_id: executed.jobId,
          job: executed.job,
          next_step: "Follow it with watch_instance and this job_id.",
        });
      }

      // Before the search: the rate ceiling bounds the price per hour, not how
      // long the instance runs, so the plan needs its own total limit.
      const limit = requireLimit(args.max_minutes, args.max_spend_cad);
      if (!limit.ok) return limit.result;

      try {
        const [gpuRes, spotRes] = await Promise.all([
          client.get("/api/v2/gpu/available"),
          client.get("/api/v2/marketplace/spot-prices"),
        ]);
        // Read the fields these routes actually write. This read `price_cad`
        // and `spot_cad`, which neither returns, so every price was 0 and
        // every GPU was filtered out: the tool never found anything.
        const gpus = ((gpuRes as { gpus?: GpuRow[] }).gpus || []) as GpuRow[];
        const spotList = ((spotRes as { spot_prices?: SpotRow[] }).spot_prices || []) as SpotRow[];
        const spotByModel = new Map(
          spotList.map((s) => [
            String(s.gpu_model || ""),
            Number(s.rate_cad) || (Number(s.spot_cents) || 0) / 100,
          ]),
        );

        const candidates = gpus
          .filter((g) => (g.count_available || 0) > 0)
          .filter((g) => !args.gpu_model || g.gpu_model === args.gpu_model)
          .map((g) => {
            const model = String(g.gpu_model || "");
            const listed = Number(g.price_per_hour_cad) || 0;
            const hourly = args.pricing_mode === "spot" ? spotByModel.get(model) || listed : listed;
            return { ...g, hourly_cad: hourly };
          })
          .filter((g) => g.hourly_cad > 0 && g.hourly_cad <= args.max_hourly_cad)
          .sort((a, b) => a.hourly_cad - b.hourly_cad);

        if (!candidates.length) {
          // Nothing under the budget is an answer, not a failure.
          return jsonText({
            ok: true,
            found: false,
            message: `No GPUs found under $${args.max_hourly_cad.toFixed(2)}/hr`,
            max_hourly_cad: args.max_hourly_cad,
          });
        }

        const pick = candidates[0];
        const spec = {
          name: args.name || `mcp-budget-${Date.now()}`,
          gpu_model: pick.gpu_model,
          vram_needed_gb: args.vram_needed_gb,
          num_gpus: args.num_gpus,
          pricing_mode: args.pricing_mode,
          // ChatGPT's "start the cheapest GPU" came here, and the plan it was
          // approved for had no image, so the host refused it at start.
          image: DEFAULT_IMAGE,
          interactive: true,
          ...limit.fields,
        };

        let plan: Record<string, unknown>;
        try {
          plan = await client.post<Record<string, unknown>>("/api/v1/launch-plans", spec, {
            idempotencyKey: args.idempotency_key,
            retry: args.idempotency_key ? "idempotent" : "none",
          });
        } catch (e) {
          return jsonText({ preview: true, selected: pick, ...apiProblem(e) });
        }

        // The listing is a summary; the plan's quote is the price that would
        // be charged. A plan over the budget is withdrawn, not offered.
        const estimate = (plan.estimate ?? {}) as Record<string, unknown>;
        const burnMicros = Number(estimate.hourly_burn_micros);
        const perGpuCad = Number.isFinite(burnMicros) ? burnMicros / 1_000_000 / args.num_gpus : NaN;
        if (Number.isFinite(perGpuCad) && perGpuCad > args.max_hourly_cad + 1e-9) {
          if (plan.plan_id) {
            try {
              await client.post(`/api/v1/launch-plans/${encodeURIComponent(String(plan.plan_id))}/revoke`, {
                reason: "quoted above the caller's budget",
              });
            } catch {
              // An unapproved plan expires on its own; it can spend nothing.
            }
          }
          return jsonText({
            ok: true,
            found: false,
            selected: pick,
            quoted_hourly_cad_per_gpu: Number(perGpuCad.toFixed(4)),
            max_hourly_cad: args.max_hourly_cad,
            message:
              `${pick.gpu_model} is listed under the budget, but the launch quote is ` +
              `$${perGpuCad.toFixed(2)}/hr per GPU, above $${args.max_hourly_cad.toFixed(2)}. ` +
              "No plan was kept and nothing was launched.",
          });
        }

        const preview = describeLaunchPreview(plan, "schedule_under_budget", {
          gpuModel: pick.gpu_model, numGpus: args.num_gpus, image: (plan.canonical_spec as Record<string, unknown> | undefined)?.image,
        });
        preview.result = { ...preview.result, ok: true, found: true, selected: pick };
        return presentPreview(preview, { server, extra, client, user });
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );
  server.registerTool(
    "run_pipeline",
    {
      inputSchema: z.object({
        name: z.string().max(120).optional().describe("What this pipeline is for"),
        stages: z
          .array(
            z.object({
              name: z.string().min(1).max(64),
              action_type: z.string().min(1).max(64),
              on_failure: z.enum(["halt", "continue", "retry"]).optional(),
              max_attempts: z.number().int().min(1).max(10).optional(),
              estimate_micros: z
                .number()
                .int()
                .min(0)
                .optional()
                .describe(
                  "What a stage that launches no instance is expected to spend, in micros. A " +
                    "create_instance stage is estimated at its spending limit; leave this out for one.",
                ),
              max_minutes: z
                .number()
                .int()
                .min(1)
                .max(MAX_RUNTIME_MINUTES)
                .optional()
                .describe(
                  "create_instance stages only: how long the stage's instance may run, in minutes. " +
                    "It stops itself at that limit. Give this or max_spend_cad, never both.",
                ),
              max_spend_cad: z
                .number()
                .gt(0)
                .max(MAX_SPEND_CAD)
                .optional()
                .describe(
                  "create_instance stages only: the most the stage's instance may spend on GPU " +
                    "time, in CAD. It stops itself at that limit. Give this or max_minutes, never both.",
                ),
              args: z
                .record(z.string(), z.unknown())
                .optional()
                .describe("The action's own arguments. A create_instance stage needs gpu_model."),
            }),
          )
          .min(1)
          .max(20)
          .describe(
            "Stages in the order they must run. Each one's on_failure is fixed at approval. A " +
              "stage that launches an instance (create_instance) needs max_minutes or max_spend_cad.",
          ),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: false },
    },
    async ({ name, stages }, extra) => {
      const denied = scopeDenied("run_pipeline", user);
      if (denied) return denied;
      // Before any API call, as create_instance refuses a launch without one.
      const limited = stagesWithLimits(stages as StageInput[]);
      if (!limited.ok) {
        return structuredResult({
          ok: false,
          preview: true,
          error: limited.error,
          stage: limited.stage,
          required_one_of: ["max_minutes", "max_spend_cad"],
          message: limited.message,
        }, limited.message);
      }
      try {
        const data = (await client.post("/api/v1/pipelines", {
          name: name ?? "pipeline",
          stages: limited.stages,
        })) as Record<string, unknown>;
        // The pipeline is quoted, not approved and not running. Saying so is
        // the mechanism — an agent that reports "pipeline started" when it
        // means "pipeline awaiting approval" is the failure this phase's whole
        // approval story exists to prevent.
        return presentPreview(describePipelinePreview(data), { server, extra, client });
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "revoke_launch_plan",
    {
      inputSchema: z.object({
        plan_id: z.string().min(1).max(160).describe("From whatever tool quoted it"),
        reason: z.string().max(500).optional(),
      }),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
    },
    async ({ plan_id, reason }) => {
      const denied = scopeDenied("revoke_launch_plan", user);
      if (denied) return denied;
      try {
        // No confirm gate, deliberately. Every other write on this surface has
        // one because it can spend or destroy; this only ever *removes* the
        // ability to spend, and making a user confirm the safe direction
        // teaches them to click through the prompts that matter.
        const data = (await client.post(
          `/api/v1/launch-plans/${encodeURIComponent(plan_id)}/revoke`,
          reason ? { reason } : {},
        )) as Record<string, unknown>;
        return jsonText({
          ...data,
          note:
            "Withdrawn. Nothing ran, so there is nothing to refund. Quoting again " +
            "produces a new plan; this id cannot be revived.",
        });
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );

  server.registerTool(
    "get_pipeline_status",
    {
      inputSchema: z.object({ plan_id: z.string().min(1).max(160) }),
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    },
    async ({ plan_id }) => {
      const denied = scopeDenied("get_pipeline_status", user);
      if (denied) return denied;
      try {
        const data = (await client.get(
          `/api/v1/pipelines/${encodeURIComponent(plan_id)}`,
        )) as Record<string, unknown>;
        const finished = data.finished === true;
        const failed = data.failed === true;
        const notStarted = data.execution_status === "not_started";
        return jsonText({
          ...data,
          note: notStarted
            ? "This pipeline has not started and cannot run yet."
            : finished
              ? failed
                ? "The pipeline stopped. Read each stage's failure_code — a 'skipped' stage did not fail, it never ran."
                : "Every stage finished successfully."
              : "Still running. Do not report any stage as done unless its state says succeeded.",
        });
      } catch (e) {
        return jsonText({ error: formatApiError(e) });
      }
    },
  );
}
