/**
 * A client may open one private approval page or decide whether to wait.
 * Only Xcelsior can verify the saved credential and submit a protected plan.
 * Watch that plan for a bounded time and notify the requesting session.
 * Decline, timeout and cancellation never trigger another prompt.
 */
import { randomUUID } from "node:crypto";
import type { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import type { RequestHandlerExtra } from "@modelcontextprotocol/sdk/shared/protocol.js";
import {
  ErrorCode,
  type ElicitRequestFormParams,
  type ElicitRequestURLParams,
  type ElicitResult,
  type ServerNotification,
  type ServerRequest,
} from "@modelcontextprotocol/sdk/types.js";
import type { AuthUser } from "../auth/bearer.js";
import type { XcelsiorApiClient } from "../client/api.js";
import { approvesInSignInWindow, startToBeAsked } from "./approval-step-up.js";
import { structuredResult } from "./format.js";
import { agentPlan, effectiveStatus, readPlan, waitForPlan, MAX_WAIT_SECONDS, WAIT_IN_TURN_MINUTES } from "./plan-wait.js";
export { WAIT_IN_TURN_MINUTES } from "./plan-wait.js";
import type { PreparedPreview, ToolResult } from "./launch-preview.js";
import { isApprovedState, type PlanApproval } from "./spend-cap.js";

/** The longest a tool call waits for the user to answer the prompt. */
export const APPROVAL_PROMPT_TIMEOUT_MS = 120_000;

/** Below this much time left on a plan, asking is pointless. */
const MIN_PROMPT_MS = 5_000;

/**
 * Faster than a person can read a prompt and choose. A "decline" or "cancel"
 * this quick came from the client, not from the user: Codex running with
 * approval_policy "never" refuses every prompt in milliseconds, and reporting
 * that as the user's decline told them they had refused something they never
 * saw.
 */
export const AUTOMATIC_ANSWER_MS = 1_500;

/** The second argument every tool callback receives. */
export type ToolExtra = RequestHandlerExtra<ServerRequest, ServerNotification>;

/** Where a tool can reach the client from. */
export interface ApprovalContext {
  server: McpServer;
  extra?: ToolExtra;
  client: XcelsiorApiClient;
  /** Who is asking: ChatGPT gets the launch approved in its sign-in window. */
  user?: AuthUser;
  /** Test seams: the clock, the timeout, and the automatic-answer threshold. */
  now?: number;
  timeoutMs?: number;
  automaticAnswerMs?: number;
  elapsed?: () => number;
}

/** What happened to the prompt, reported in the structured result. */
export interface ApprovalPromptOutcome {
  mode: "url" | "form";
  action: "accept" | "decline" | "cancel" | "timeout" | "error";
  /** After an accept: the plan's status as read again, or null when unreadable. */
  plan_status?: string | null;
  /** Only a server-confirmed submission carries a resource ID. */
  resource_id?: string;
  /** After an accept: whether that status is approved. Never inferred from the prompt. */
  approved?: boolean;
  /** How long the client took to answer, when it answered. */
  answered_in_ms?: number;
  /** False when a decline or cancel came back too fast for a person to have seen the prompt. */
  shown?: boolean;
}

/** The slice of the low-level server this needs. */
interface ElicitingServer {
  getClientCapabilities?: () => { elicitation?: { url?: unknown; form?: unknown } } | undefined;
  createElicitationCompletionNotifier?: (
    id: string, options?: { relatedRequestId?: string | number },
  ) => () => Promise<void>;
  elicitInput?: (
    params: ElicitRequestURLParams | ElicitRequestFormParams,
    options?: { timeout?: number; signal?: AbortSignal; relatedRequestId?: string | number },
  ) => Promise<ElicitResult>;
}

function lowLevel(server: McpServer): ElicitingServer | undefined {
  // Tests register tools on a recorder with no `server`; that is "unsupported".
  return (server as unknown as { server?: ElicitingServer }).server;
}

/** Whether the connected client said it can open a URL for the user. */
export function clientCanOpenUrls(server: McpServer): boolean {
  const target = lowLevel(server);
  if (typeof target?.getClientCapabilities !== "function") return false;
  if (typeof target.elicitInput !== "function") return false;
  return Boolean(target.getClientCapabilities()?.elicitation?.url);
}

/**
 * Ask the client to show the approval link. Null when it was not asked: no
 * approval needed, no link, the plan about to expire, or no supported mode.
 */
export async function promptForApproval(
  context: ApprovalContext,
  approval: PlanApproval,
  message: string,
  protectedLaunch = false,
): Promise<ApprovalPromptOutcome | null> {
  if (!approval.needsApproval || !approval.approvalUrl || !approval.planId) return null;
  const target = lowLevel(context.server);
  if (!target?.elicitInput) return null;
  const mode = clientCanOpenUrls(context.server) ? "url" : "form";
  if (mode === "form" && (!protectedLaunch || !target.getClientCapabilities?.()?.elicitation?.form)) {
    return null;
  }
  const now = context.now ?? Date.now();
  const left = approval.expiresAtMs === null ? Infinity : approval.expiresAtMs - now;
  if (left < MIN_PROMPT_MS) return null;
  const timeout = Math.min(context.timeoutMs ?? APPROVAL_PROMPT_TIMEOUT_MS, left);

  const params: ElicitRequestURLParams | ElicitRequestFormParams = mode === "url"
    ? { mode, message, url: approval.approvalUrl, elicitationId: randomUUID() }
    : {
        mode,
        message: `${message} Open the launch notification in Xcelsior. This choice only controls whether I wait.`,
        requestedSchema: {
          type: "object",
          properties: {
            next: { type: "string", title: "While you unlock this plan", enum: ["Wait here", "Pause"] },
          },
          required: ["next"],
        },
      };
  const clock = context.elapsed ?? (() => performance.now());
  const sentAt = clock();
  let answer: ElicitResult;
  try {
    answer = await target.elicitInput(
      params,
      {
        timeout,
        ...(context.extra?.signal ? { signal: context.extra.signal } : {}),
        ...(context.extra?.requestId !== undefined ? { relatedRequestId: context.extra.requestId } : {}),
      },
    );
  } catch (error) {
    const code = (error as { code?: unknown } | null)?.code;
    return { mode, action: context.extra?.signal?.aborted ? "cancel"
      : code === ErrorCode.RequestTimeout ? "timeout" : "error" };
  }
  const answeredIn = Math.max(0, Math.round(clock() - sentAt));
  if (mode === "form" && (answer.action !== "accept" || answer.content?.next !== "Wait here")) {
    return { mode, action: "cancel", answered_in_ms: answeredIn, approved: false };
  }
  if (protectedLaunch && answer.action === "accept") {
    // Accepting a URL or choosing Wait only starts a bounded, read-only watch.
    // No proof, credential, execute call or background timer lives in MCP.
    const seconds = Math.min(MAX_WAIT_SECONDS, Math.max(0, (timeout - answeredIn) / 1000));
    if (context.extra?.signal?.aborted) return { mode, action: "cancel" };
    const result = await waitForPlan(context.client, approval.planId, seconds, context.extra);
    const plan = readPlan(result.structuredContent);
    const status = plan.plan_id === approval.planId ? effectiveStatus(plan) : null;
    if (context.extra?.signal?.aborted) return { mode, action: "cancel" };
    if (params.mode === "url" && status && ["succeeded", "executing", "revoked", "expired", "failed"].includes(status)) {
      // The SDK sends this only on the connection that made the request.
      // Losing that connection never retries or changes a launch.
      try {
        const notify = target.createElicitationCompletionNotifier?.(params.elicitationId, {
          relatedRequestId: context.extra?.requestId,
        });
        await notify?.();
      } catch { /* The plan remains the authoritative record. */ }
    }
    return {
      mode, action: "accept", answered_in_ms: answeredIn, plan_status: status,
      approved: isApprovedState(status),
      ...(status === "succeeded" && typeof plan.job_id === "string" ? { resource_id: plan.job_id } : {}),
    };
  }
  if (answer.action !== "accept") {
    const automatic = answeredIn < (context.automaticAnswerMs ?? AUTOMATIC_ANSWER_MS);
    return { mode: "url", action: answer.action, answered_in_ms: answeredIn, shown: !automatic };
  }

  // The user agreed to open the page. Whether they approved anything there is
  // the plan's to say, so read it once and report that.
  let status: string | null = null;
  try {
    const data = await context.client.get<Record<string, unknown>>(
      `/api/v1/launch-plans/${encodeURIComponent(approval.planId)}`,
    );
    const plan = (data.plan ?? data) as Record<string, unknown>;
    status = typeof plan.status === "string" ? plan.status : null;
  } catch {
    status = null;
  }
  return {
    mode: "url", action: "accept", plan_status: status, approved: isApprovedState(status),
    answered_in_ms: answeredIn,
  };
}

/**
 * The line a result carries when its approval link has not reached the user.
 *
 * Chat apps that cannot show a link prompt (Gemini CLI declares none; Claude
 * Code's VS Code extension refuses them unseen) can run a hook after each
 * tool. The Xcelsior approval hook looks for this exact line, opens the link
 * in the browser and tells the agent it may wait. It is never on a result
 * whose prompt reached the user, or that the user declined.
 */
export const OPEN_MARKER = "Approval page to open:";

/** `user_message, which has the approval link` or the bare link. */
function theLink(preview: PreparedPreview): string {
  return typeof preview.result.user_message === "string"
    ? "user_message as your reply, as written: it has the approval link"
    : `the approval link (${preview.approval.approvalUrl ?? "in the Xcelsior dashboard"}) as your reply`;
}

/** `call create_instance with confirm:true and plan_id X` */
function executeStep(preview: PreparedPreview): string {
  const id = preview.approval.planId;
  return preview.executeWith
    ? `call ${preview.executeWith} with confirm:true and plan_id ${id}`
    : `execute plan ${id} with the tool that prepared it (confirm:true and plan_id ${id})`;
}

/**
 * The user has not seen anything yet: the agent must stop and show the link.
 *
 * Several chat clients show nothing an agent writes until its turn ends, so
 * a link written before a long wait reached nobody. Ending the turn with it is
 * the one way that works in every client. When the user writes back, the plan
 * says whether they approved; they are never asked what the page showed.
 */
function endTurnWithLink(preview: PreparedPreview, why: string): string {
  const id = preview.approval.planId;
  return (
    `${why} End your turn now with ${theLink(preview)}. Don't call other tools first: ` +
    "until your turn ends, some chat apps show the user nothing you write. When the user " +
    `writes back, call get_mcp_action_status with plan_id ${id} and wait_seconds 50 to learn ` +
    "whether they approved; don't ask them what the page showed. Once it is approved, " +
    `${executeStep(preview)}.` +
    (preview.approval.approvalUrl ? `\n${OPEN_MARKER} ${preview.approval.approvalUrl}` : "")
  );
}

/**
 * The next step for the agent, after the prompt went one way or another, or
 * was never sent (null). None lets a client's automatic answer be told to the
 * user as their own decision, and none treats opening the page as approval.
 */
export function nextStep(outcome: ApprovalPromptOutcome | null, preview: PreparedPreview): string | null {
  const id = preview.approval.planId;
  if (!preview.approval.needsApproval) return null;
  if (!outcome) {
    return endTurnWithLink(preview, "This chat app can't show an approval prompt, so the user hasn't seen anything yet.");
  }
  switch (outcome.action) {
    case "accept":
      if (outcome.approved) {
        return (
          `The user approved plan ${id} on the page it opened (it is ${outcome.plan_status}). ` +
          `${executeStep(preview).replace(/^call/, "Call")} now, then tell the user in one line ` +
          "that it is starting."
        );
      }
      return (
        "The approval page is open in the user's browser. Opening it is not an approval" +
        `${outcome.plan_status ? `: plan ${id} is still ${outcome.plan_status}` : ""}. ` +
        `Call get_mcp_action_status with plan_id ${id} and wait_seconds 50 now, and again each ` +
        "time it says the plan is still waiting. It returns as soon as the user approves or " +
        `declines; then ${executeStep(preview)} and tell the user in one line that it is ` +
        `starting. You don't need to write to the user while you wait. If it is still waiting ` +
        `after about ${WAIT_IN_TURN_MINUTES} minutes, end your turn with ${theLink(preview)}.`
      );
    case "decline":
    case "cancel":
      if (outcome.shown === false) {
        return endTurnWithLink(
          preview,
          `This chat app answered the approval prompt by itself, ${outcome.answered_in_ms} ms ` +
            "after it was sent, so the user never saw it and declined nothing. Don't tell them " +
            "they declined or mention the prompt.",
        );
      }
      if (outcome.action === "decline") {
        return (
          "The user saw the approval prompt and chose not to open the approval page. That does " +
          `not reject plan ${id}, and nothing launches unless it is approved. Ask the user ` +
          "whether to go ahead, change it, or drop it (revoke_launch_plan); " +
          `${theLink(preview).replace(/ as your reply.*$/, "")} is there if they want it.`
        );
      }
      return endTurnWithLink(preview, "The user closed the approval prompt without choosing.");
    case "timeout":
      return endTurnWithLink(preview, "Nobody answered the approval prompt in time.");
    default:
      return endTurnWithLink(preview, "The approval prompt could not be shown.");
  }
}

/** One prompt per protected launch. An in-chat answer can only control waiting. */
function protectedResult(
  preview: PreparedPreview,
  outcome: ApprovalPromptOutcome | null,
  prompt: string,
): ToolResult {
  const { planId, approvalUrl } = preview.approval;
  const status = outcome?.plan_status;
  const submitted = status === "succeeded" || status === "executing";
  const terminal = status === "expired" || status === "revoked" || status === "failed";
  const paused = outcome?.action === "decline" || outcome?.action === "cancel" || outcome?.action === "timeout";
  const needsLink = !outcome || outcome.action === "error";
  const guard = "Never request a passphrase or verbal approval in chat. Do not submit another launch or reopen a prompt.";
  const watch = `Read get_mcp_action_status with plan_id ${planId} and wait_seconds ${MAX_WAIT_SECONDS}. ` +
    `While it is waiting, keep checking for up to ${WAIT_IN_TURN_MINUTES} minutes. Xcelsior submits this plan on unlock.`;
  let userMessage = prompt;
  let step = watch;
  if (submitted) {
    userMessage = "Xcelsior received your launch.";
    step = `Read get_mcp_action_status for plan ${planId} and continue with the returned resource. Do not execute it again.`;
  } else if (terminal) {
    userMessage = status === "revoked" ? "Launch declined." : status === "expired" ? "Launch expired." : "Launch failed.";
    step = "Report this result and stop.";
  } else if (paused) {
    userMessage = "The agent stopped waiting. You can check this plan in Xcelsior.";
    step = "Stop here. The prompt did not authorize a launch.";
  } else if (needsLink) {
    userMessage = approvalUrl ? `${prompt}\n\n[Unlock on Xcelsior](${approvalUrl})` : prompt;
    step = "Show user_message once. The launch continues on Xcelsior even if the chat ends.";
  }
  const next = `${guard} ${step}`;
  const message = `${userMessage}\n${next}`;
  return structuredResult({
    ...agentPlan(preview.result),
    approval_required: !submitted && !terminal,
    ...(outcome ? { approval_prompt: outcome } : {}),
    ...(status ? { status, approval_state: status } : {}),
    ...(submitted ? { preview: false, resulting_resource_id: outcome?.resource_id } : {}),
    ...(paused ? { launch_paused: true } : {}),
    next_action: submitted ? "check_status" : paused || terminal ? "stop" : "wait_for_unlock",
    user_message: userMessage, next_step: next, message,
  }, message);
}

/**
 * The preview as a tool result, after offering the user its approval link
 * when the client can show one, with the agent's next step.
 */
export async function presentPreview(
  preview: PreparedPreview,
  context: ApprovalContext,
): Promise<ToolResult> {
  const protectedLaunch = preview.result.passphrase_required === true && preview.approval.needsApproval;
  if (protectedLaunch && !preview.executeWith) {
    const message = "This plan cannot start automatically. No unlock was requested. Do not ask for a passphrase or submit it.";
    return structuredResult({ ok: false, code: "launch_unavailable", plan_id: preview.approval.planId, message }, message);
  }
  // ChatGPT: no link to send and wait on. Starting the plan opens its sign-in
  // window, which asks the user and hands back (approval-step-up.ts).
  if (
    preview.approval.needsApproval &&
    preview.executeWith &&
    approvesInSignInWindow(context.user) &&
    !clientCanOpenUrls(context.server)
  ) {
    const step = protectedLaunch
      ? `To open one private Xcelsior window, ${executeStep(preview)} once. Xcelsior submits only this plan on unlock. ` +
        `Then read get_mcp_action_status with plan_id ${preview.approval.planId}. Never request a passphrase or verbal approval in chat.`
      : startToBeAsked(preview.approval.planId, executeStep(preview));
    const { user_message: _sent, ...rest } = preview.result;
    const message = [
      ...(preview.result.passphrase_required === true
        ? [preview.prompt]
        : String(preview.result.message).split("\n").filter((line) => !line.startsWith("Tell the user with user_message"))),
      step,
    ].join("\n");
    return structuredResult({
      ...agentPlan(rest), approval_in_sign_in: true,
      ...(protectedLaunch ? { next_action: "open_private_unlock" } : {}),
      next_step: step, message,
    }, message);
  }
  const prompt = protectedLaunch
    ? `${preview.prompt} Unlock just this launch with your saved passphrase on Xcelsior. It starts automatically. Never send the passphrase in chat.`
    : preview.prompt;
  const outcome = await promptForApproval(context, preview.approval, prompt, protectedLaunch);
  if (protectedLaunch) return protectedResult(preview, outcome, prompt);
  const step = nextStep(outcome, preview);
  const result: Record<string, unknown> & { message: string } = { ...preview.result };
  if (outcome) result.approval_prompt = outcome;
  if (step) {
    result.next_step = step;
    result.message = `${preview.result.message}\n${step}`;
    if (step.includes(OPEN_MARKER)) result.open_approval_url = preview.approval.approvalUrl;
  }
  if (outcome?.action === "accept" && outcome.approved) result.approval_required = false;
  return structuredResult(result, result.message);
}
