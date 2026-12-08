/**
 * Reading and raising an instance's spending limit.
 *
 * Every launch now carries a limit and stops itself at it (see
 * `lib/spend-cap.ts`). These are the two halves an agent needs after that: how
 * much is left, and a way to ask for more. Raising a limit spends money the
 * user did not approve at launch, so it goes through the same
 * prepare → approve → execute path as `create_instance` — never a side effect
 * of anything else, a wallet top-up included.
 */
import { z } from "zod";
import type { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import type { XcelsiorApiClient } from "../client/api.js";
import { apiProblem } from "../client/errors.js";
import { jsonText, structuredResult } from "../lib/format.js";
import {
  MAX_RUNTIME_MINUTES,
  MAX_SPEND_CAD,
  chooseLimit,
  formatCad,
  formatDuration,
  numberOrNull,
  planApproval,
  runwayPhrase,
  tellTheUser,
} from "../lib/spend-cap.js";
import { promptWithExpiry, type PreparedPreview, type ToolResult } from "../lib/launch-preview.js";
import { presentPreview } from "../lib/approval-prompt.js";
import { scopeDenial } from "../auth/denial.js";
import type { AuthUser } from "../auth/bearer.js";

function scopeDenied(tool: string, user: AuthUser | undefined) {
  const denial = scopeDenial(tool, user);
  return denial ? jsonText(denial) : null;
}

/** One paragraph from `GET /api/v1/instances/{job_id}/spend-cap`. */
export function describeBudget(jobId: string, status: Record<string, unknown>): string {
  const spent = numberOrNull(status.spent_micros);
  if (status.capped !== true) {
    return (
      `Instance ${jobId} has no spending limit: it runs until it is stopped or the wallet runs ` +
      `out.${spent !== null ? ` It has spent ${formatCad(spent)} so far.` : ""}`
    );
  }
  const cap = numberOrNull(status.cap_micros);
  const launch = numberOrNull(status.launch_cap_micros);
  const extensions = numberOrNull(status.extensions_micros) ?? 0;
  const remaining = numberOrNull(status.remaining_micros);
  const hourly = numberOrNull(status.hourly_burn_micros);
  const seconds = numberOrNull(status.remaining_seconds);
  const margin = numberOrNull(status.stop_margin_seconds);

  const parts: string[] = [];
  if (cap !== null) {
    const origin = launch !== null
      ? ` (launched with ${formatCad(launch)}${extensions > 0 ? `, plus ${formatCad(extensions)} in approved extensions` : ""})`
      : "";
    parts.push(`Spending limit on instance ${jobId}: ${formatCad(cap)}${origin}.`);
  }
  const used: string[] = [];
  if (spent !== null) used.push(`${formatCad(spent)} spent`);
  if (remaining !== null) used.push(`${formatCad(remaining)} left`);
  if (used.length) {
    const runway = seconds !== null ? runwayPhrase(seconds / 60, hourly) : "";
    parts.push(`${used.join(", ")}${runway ? `, ${runway}` : ""}.`);
  }
  if (status.stopped_at_cap === true) {
    parts.push("It was stopped at its limit.");
  } else if (status.running === false) {
    parts.push("It is not running.");
  } else {
    parts.push(
      `It stops itself${margin !== null ? ` about ${margin} seconds before` : " at"} the limit. ` +
        "To let it run longer, use extend_instance_budget.",
    );
  }
  return parts.join(" ");
}

export function registerBudgetTools(
  server: McpServer,
  client: XcelsiorApiClient,
  user?: AuthUser,
): void {
  server.registerTool(
    "get_instance_budget",
    {
      inputSchema: z.object({
        job_id: z.string().min(1).max(160).describe("A job_id from list_instances or create_instance"),
      }),
      outputSchema: z.object({
        ok: z.boolean().optional(),
        job_id: z.string().optional(),
        capped: z.boolean().optional(),
        cap_micros: z.number().nullable().optional(),
        spent_micros: z.number().nullable().optional(),
        remaining_micros: z.number().nullable().optional(),
        remaining_seconds: z.number().nullable().optional(),
      }).passthrough(),
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    },
    async ({ job_id }) => {
      const denied = scopeDenied("get_instance_budget", user);
      if (denied) return denied;
      try {
        const data = await client.get<Record<string, unknown>>(
          `/api/v1/instances/${encodeURIComponent(job_id)}/spend-cap`,
        );
        return structuredResult(data, describeBudget(job_id, data));
      } catch (e) {
        const problem = apiProblem(e);
        return structuredResult(problem, `get_instance_budget failed: ${String(problem.detail)}`);
      }
    },
  );

  server.registerTool(
    "extend_instance_budget",
    {
      inputSchema: z.object({
        job_id: z.string().min(1).max(160).describe("The instance to raise the limit on, from list_instances"),
        add_minutes: z
          .number()
          .int()
          .min(1)
          .max(MAX_RUNTIME_MINUTES)
          .optional()
          .describe(
            "More running time, in minutes, converted to money at the instance's rate. Give this " +
              "or add_spend_cad when preparing a plan, never both.",
          ),
        add_spend_cad: z
          .number()
          .gt(0)
          .max(MAX_SPEND_CAD)
          .optional()
          .describe(
            "More money the instance may spend on GPU time, in CAD. Give this or add_minutes when " +
              "preparing a plan, never both.",
          ),
        confirm: z
          .boolean()
          .default(false)
          .describe("Intent to apply. Applying also needs plan_id, approved by the user"),
        plan_id: z
          .string()
          .min(1)
          .max(160)
          .optional()
          .describe("The plan a call without it prepared. Applies only once the user has approved it"),
        idempotency_key: z.string().uuid().optional(),
      }),
      outputSchema: z.object({
        ok: z.boolean().optional(),
        preview: z.boolean().optional(),
        applied: z.boolean().optional(),
        plan_id: z.string().optional(),
        approval_required: z.boolean().optional(),
        approval_url: z.string().nullable().optional(),
        expires_at: z.string().nullable().optional(),
        add_micros: z.number().nullable().optional(),
      }).passthrough(),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: false },
    },
    async ({ job_id, add_minutes, add_spend_cad, confirm, plan_id, idempotency_key }, extra) => {
      const denied = scopeDenied("extend_instance_budget", user);
      if (denied) return denied;
      const retry = idempotency_key ? "idempotent" as const : "none" as const;

      if (!confirm || !plan_id) {
        const choice = chooseLimit(add_minutes, add_spend_cad);
        if (choice.kind === "missing" || choice.kind === "both") {
          const message = choice.kind === "missing"
            ? "Not prepared: say how much longer the instance may run (add_minutes) or how much " +
              "more it may spend (add_spend_cad), and tell the user that number. Nothing was sent " +
              "to Xcelsior."
            : "Not prepared: give add_minutes or add_spend_cad, not both. Nothing was sent to Xcelsior.";
          return structuredResult({
            ok: false,
            preview: true,
            error: choice.kind === "missing" ? "extension_amount_required" : "extension_amount_conflict",
            required_one_of: ["add_minutes", "add_spend_cad"],
            message,
          }, message);
        }
        try {
          const plan = await client.post<Record<string, unknown>>(
            `/api/v1/instances/${encodeURIComponent(job_id)}/spend-cap/extend`,
            choice.kind === "minutes" ? { add_minutes: choice.minutes } : { add_micros: choice.micros },
            { idempotencyKey: idempotency_key, retry },
          );
          const described = describeExtensionPreview(
            job_id,
            plan,
            choice.kind === "minutes" ? choice.minutes : null,
          );
          return "done" in described
            ? described.done
            : presentPreview(described.preview, { server, extra, client });
        } catch (e) {
          const problem: Record<string, unknown> = { preview: true, ...apiProblem(e), job_id };
          const message = problem.code === "instance_not_capped"
            ? `Instance ${job_id} has no spending limit, so there is nothing to raise. It runs ` +
              "until it is stopped."
            : `extend_instance_budget failed: ${String(problem.detail)}`;
          return structuredResult(problem, message);
        }
      }

      try {
        const data = await client.post<Record<string, unknown>>(
          `/api/v1/launch-plans/${encodeURIComponent(plan_id)}/execute`,
          { confirm: true },
          { idempotencyKey: idempotency_key, retry },
        );
        if (data.applied !== true) {
          return structuredResult(
            data,
            `Plan ${plan_id} executed, but the server reported no change to a spending limit: ` +
              JSON.stringify(data),
          );
        }
        const status = (data.spend_cap ?? {}) as Record<string, unknown>;
        const jobId = String(data.job_id ?? status.job_id ?? job_id);
        const added = numberOrNull(data.add_micros);
        const again = data.idempotent === true
          ? "This plan had already been applied; nothing changed this time. "
          : "";
        return structuredResult(
          data,
          `${again}Applied plan ${plan_id}${added !== null ? `: the limit was raised by ${formatCad(added)}` : ""}. ` +
            describeBudget(jobId, { capped: true, ...status }),
        );
      } catch (e) {
        const problem: Record<string, unknown> = { ...apiProblem(e), plan_id };
        return structuredResult(problem, `extend_instance_budget failed: ${String(problem.detail)}`);
      }
    },
  );
}

/**
 * The extension preview, with the same facts a launch preview states. `done`
 * when a person's click already applied it, so there is nothing to approve.
 */
function describeExtensionPreview(
  jobId: string,
  plan: Record<string, unknown>,
  requestedMinutes: number | null,
): { done: ToolResult } | { preview: PreparedPreview } {
  const addMicros = numberOrNull(plan.add_micros);
  const hourly = numberOrNull(plan.hourly_burn_micros);
  // The server's estimate at the instance's current rate; what was asked for
  // when it gave none.
  const minutes = numberOrNull(plan.add_minutes_estimate)
    ?? requestedMinutes
    ?? (addMicros !== null && hourly ? (addMicros * 60) / hourly : null);
  const amount = addMicros !== null ? formatCad(addMicros) : null;
  const runway = runwayPhrase(minutes, hourly);

  if (plan.applied === true) {
    const status = (plan.spend_cap ?? {}) as Record<string, unknown>;
    return {
      done: structuredResult(
        { ...plan, preview: false },
        `Raised the spending limit on instance ${jobId}${amount ? ` by ${amount}` : ""}. ` +
          describeBudget(jobId, { capped: true, ...status }),
      ),
    };
  }

  const approval = planApproval(plan);
  const id = approval.planId;
  const lines = [
    `Prepared plan ${id} to raise the spending limit on instance ${jobId}` +
      `${amount ? ` by ${amount}` : ""}${runway ? ` (${runway})` : ""}. Nothing has changed yet: ` +
      "until it is applied the instance still stops at its current limit.",
  ];
  if (!runway) lines.push("Call get_instance_budget to see how long that lasts at the instance's rate.");
  lines.push(...approval.lines);

  const facts: string[] = [];
  if (amount) facts.push(`how much more the instance may spend (${amount})`);
  if (minutes !== null) facts.push(`about how much longer that lets it run (${formatDuration(minutes)})`);
  const tell = tellTheUser(facts, approval);
  const apply = `call extend_instance_budget with job_id ${jobId}, confirm:true and plan_id ${id}`;
  lines.push(
    approval.needsApproval
      ? `${tell}Then watch the plan with get_mcp_action_status (plan_id ${id}); once it is approved, ${apply}.`
      : `${tell}Then ${apply}.`,
  );

  const result = {
    ...plan,
    preview: true,
    approval_required: approval.needsApproval,
    approval_url: approval.approvalUrl,
    message: lines.join("\n"),
  };
  const prompt = promptWithExpiry(
    `Approve raising the spending limit on instance ${jobId}${amount ? ` by ${amount}` : ""}` +
      `${runway ? ` (${runway})` : ""} in Xcelsior. It still stops itself at the new limit.`,
    approval,
  );
  return { preview: { result, approval, prompt } };
}
