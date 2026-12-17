/**
 * Waiting for a person to approve a plan, inside one tool call.
 *
 * An agent that had sent the approval link could only call
 * get_mcp_action_status once, see "quoted", and then either poll in a loop of
 * its own or ask the user "what did the page show?" — a question asked after
 * the fact, about something the server already knows. `wait_seconds` keeps
 * reading the plan until it leaves the waiting states or the wait runs out, so
 * the agent learns of the approval within seconds and can launch at once.
 *
 * The wait is bounded (and cancelled with the call), and each read sends a
 * progress notification when the client asked for them, so clients that reset
 * their timeout on progress do not give up on a long wait.
 */
import type { XcelsiorApiClient } from "../client/api.js";
import { apiProblem } from "../client/errors.js";
import type { ToolExtra } from "./approval-prompt.js";
import { structuredResult } from "./format.js";
import type { ToolResult } from "./launch-preview.js";

/**
 * How long, in all, an agent keeps waiting in one turn before it hands the link over.
 *
 * Five minutes was too short: signing in on a phone, in the wrong account
 * first, took the owner five minutes and eight seconds (2026-12-09). The
 * approval hooks (api/frontend/public/mcp/approval-hook.*) state the same.
 */
export const WAIT_IN_TURN_MINUTES = 10;

/** The longest one call waits. Under the 60-second tool timeout some clients default to. */
export const MAX_WAIT_SECONDS = 50;

/** How often the plan is read while waiting. */
export const POLL_MS = 2_000;

const WAITING = new Set(["quoted", "awaiting_approval"]);

/** The tool that executes an approved plan, by the plan's action. */
const EXECUTED_BY: Record<string, string> = {
  create_instance: "create_instance",
  create_image_sweep: "create_image_sweep",
  extend_spend_cap: "extend_instance_budget",
  run_serverless_job: "run_serverless_job",
  create_serverless_endpoint: "create_serverless_endpoint",
  configure_auto_topup: "configure_auto_topup",
};

export interface PlanWaitOptions {
  /** Test seams. */
  pollMs?: number;
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
  now?: () => number;
}

function defaultSleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal?.aborted) return resolve();
    const finish = () => {
      clearTimeout(timer);
      signal?.removeEventListener("abort", finish);
      resolve();
    };
    const timer = setTimeout(finish, ms);
    signal?.addEventListener("abort", finish, { once: true });
  });
}

export function readPlan(data: Record<string, unknown>): Record<string, unknown> {
  const plan = data.plan;
  return plan && typeof plan === "object" ? (plan as Record<string, unknown>) : data;
}

/** Keep browser-only data out of the tool result. The secret filter remains strict. */
export function agentPlan(plan: Record<string, unknown>): Record<string, unknown> {
  const { launch_revision: _revision, passphrase_required, ...view } = plan;
  return typeof passphrase_required === "boolean" ? { ...view, unlock_required: passphrase_required } : view;
}

/** The status a reader should act on: a waiting plan past its expiry has expired. */
export function effectiveStatus(plan: Record<string, unknown>): string {
  const status = String(plan.status ?? "");
  const expired = plan.lapsed === true ||
    ((plan.passphrase_required === true || plan.unlock_required === true) && Date.parse(String(plan.expires_at)) <= Date.now());
  if (expired && (WAITING.has(status) || status === "approved")) return "expired";
  return status;
}

/** What the agent should do next, for each status. */
export function planStatusSentence(plan: Record<string, unknown>, waitedSeconds: number): string {
  const id = String(plan.plan_id ?? "");
  const status = effectiveStatus(plan);
  const tool = EXECUTED_BY[String(plan.action_type ?? "")] ?? "the tool that prepared it";
  const link = typeof plan.approval_url === "string" ? plan.approval_url : null;
  switch (status) {
    case "approved":
      if (plan.passphrase_required === true) {
        return `Plan ${id} needs a fresh private unlock on Xcelsior. Do not execute it or ask in chat.`;
      }
      return (
        `Plan ${id} is approved: the user approved it on the page. Execute it now: call ${tool} ` +
        `with confirm:true and plan_id ${id}, then tell the user in one line that it is starting.`
      );
    case "quoted":
    case "awaiting_approval":
      if (plan.passphrase_required === true) {
        return (
          `Plan ${id} is still locked. Check get_mcp_action_status with plan_id ${id} and ` +
          `wait_seconds ${MAX_WAIT_SECONDS} while waiting, for up to ${WAIT_IN_TURN_MINUTES} minutes in all. ` +
          "Do not ask for a passphrase or verbal approval, open another prompt, or start it yet. " +
          "If it stays locked, leave the plan pending in Xcelsior."
        );
      }
      // "Call it again with wait_seconds" named no number: an agent called it
      // with none, got this answer at once, and ended its turn; the owner
      // approved four minutes later and the chat stayed silent (2026-12-09).
      return (
        `Plan ${id} is still waiting for the user's approval` +
        `${waitedSeconds > 0 ? ` (checked for ${waitedSeconds} seconds)` : ""}. Call ` +
        `get_mcp_action_status with plan_id ${id} and wait_seconds ${MAX_WAIT_SECONDS} again now, ` +
        `and keep calling it that way while it says the plan is still waiting, for up to about ` +
        `${WAIT_IN_TURN_MINUTES} minutes in all. It returns the moment the user approves or ` +
        `declines. Don't ask the user what the page showed: this tool reports it. If it is still ` +
        `waiting after that, end your turn: give the approval link and ask the user to tell you ` +
        `once they have approved, because nothing reaches you after your turn ends.` +
        `${link ? ` The approval link: ${link}` : ""}`
      );
    case "executing":
      return `Plan ${id} is being executed now. Check again in a few seconds for its result.`;
    case "succeeded":
      if (plan.action_type === "create_image_sweep") {
        const sweep = plan.sweep_result as Record<string, unknown> | undefined;
        const count = typeof sweep?.launched_count === "number" && typeof sweep.requested_count === "number"
          ? ` ${sweep.launched_count} of ${sweep.requested_count} instances submitted.` : "";
        return `Plan ${id} has already been executed.${count} Check get_image_sweep with sweep_id ${String(plan.job_id)}. Never submit it again.`;
      }
      if (plan.passphrase_required === true && plan.job_id) {
        return `Plan ${id} has already been executed. Job ${String(plan.job_id)} was submitted. ` +
          "Continue with watch_instance. Do not execute it again or ask for another approval.";
      }
      return (
        `Plan ${id} has already been executed` +
        `${plan.job_id ? `; it started job ${String(plan.job_id)}` : ""}. Don't execute it again.`
      );
    case "revoked":
      return (
        `Plan ${id} was declined, so nothing will launch from it. Tell the user plainly that it ` +
        "won't run, and ask whether they want something different before preparing a new plan."
      );
    case "expired":
      if (plan.passphrase_required === true) {
        return `Plan ${id} expired. Nothing started. Stop here and leave it expired.`;
      }
      return (
        `Plan ${id} expired before it was approved, so nothing will launch from it and nothing ` +
        "was charged. If the user still wants it, prepare a new plan and send them its link."
      );
    default:
      return `Plan ${id} is ${status || "in an unknown state"}. Nothing will launch from it.`;
  }
}

/**
 * Read a plan, waiting up to `waitSeconds` while it is still waiting for a
 * person. Returns the plan with `waited_seconds` and a `message` that says
 * what to do next.
 */
export async function waitForPlan(
  client: XcelsiorApiClient,
  planId: string,
  waitSeconds: number,
  extra?: ToolExtra,
  options: PlanWaitOptions = {},
): Promise<ToolResult> {
  const now = options.now ?? Date.now;
  const sleep = options.sleep ?? defaultSleep;
  const pollMs = options.pollMs ?? POLL_MS;
  const budgetMs = Math.max(0, Math.min(waitSeconds, MAX_WAIT_SECONDS)) * 1000;
  const started = now();
  const progressToken = extra?._meta?.progressToken;
  const path = `/api/v1/launch-plans/${encodeURIComponent(planId)}`;
  let reads = 0;

  for (;;) {
    let data: Record<string, unknown>;
    try {
      data = await client.get<Record<string, unknown>>(path);
    } catch (error) {
      const problem = apiProblem(error);
      return structuredResult(problem, `get_mcp_action_status failed: ${String(problem.detail)}`);
    }
    reads += 1;
    const plan = readPlan(data);
    const elapsed = now() - started;
    if (plan.passphrase_required === true && plan.plan_id !== planId) {
      return structuredResult({ ok: false, code: "wrong_plan" }, "Unable to verify this plan. Stop here.");
    }
    const waiting = WAITING.has(effectiveStatus(plan));
    const stop = !waiting || elapsed + pollMs > budgetMs || extra?.signal?.aborted;
    if (stop) {
      const waited = Math.round(elapsed / 1000);
      const message = planStatusSentence(plan, waited);
      const view = data === plan ? agentPlan(plan) : { ...data, plan: agentPlan(plan) };
      return structuredResult({ ...view, waited_seconds: waited, message }, message);
    }
    if (progressToken !== undefined && extra?.sendNotification) {
      await extra.sendNotification({
        method: "notifications/progress",
        params: {
          progressToken,
          progress: reads,
          message: plan.passphrase_required === true ? "Waiting for a private unlock on Xcelsior" : "Waiting for the user to approve the plan",
        },
      }).catch(() => undefined);
    }
    await sleep(pollMs, extra?.signal);
  }
}
