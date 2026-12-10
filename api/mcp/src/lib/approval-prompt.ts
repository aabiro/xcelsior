/**
 * Putting an approval link in front of the user, in their chat client.
 *
 * A prepared plan waits for a person to approve it on the dashboard. Until now
 * the only way the link reached that person was the agent repeating it, and an
 * agent that summarized the result could drop it. A client that declared
 * URL-mode elicitation (Codex does) can show the link itself: the server sends
 * `elicitation/create` with `mode: "url"`, the client asks the user whether to
 * open it, and answers accept, decline or cancel.
 *
 * Two rules make this safe:
 *
 * - **"accept" is not an approval.** It means the user agreed to open the page.
 *   The approval happens on the page, or does not. So after an accept the plan
 *   is read once more and its real status is reported; nothing here ever
 *   treats the prompt's answer as consent.
 * - **It never holds a tool call open for long.** The request carries a
 *   bounded timeout (and never outlives the plan's expiry), and is cancelled
 *   with the tool call. Declined, cancelled, timed out, failed, or a client
 *   without the capability: the tool returns the same text result it always
 *   did, which carries the link.
 *
 * Hosted clients that negotiate URL mode keep their MCP session so the request
 * can arrive on the tool response stream and the reply can return in a POST.
 * The stateless transport retains the text result for other clients.
 */
import { randomUUID } from "node:crypto";
import type { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import type { RequestHandlerExtra } from "@modelcontextprotocol/sdk/shared/protocol.js";
import {
  ErrorCode,
  type ElicitRequestURLParams,
  type ElicitResult,
  type ServerNotification,
  type ServerRequest,
} from "@modelcontextprotocol/sdk/types.js";
import type { AuthUser } from "../auth/bearer.js";
import type { XcelsiorApiClient } from "../client/api.js";
import { approvesInSignInWindow, startToBeAsked } from "./approval-step-up.js";
import { structuredResult } from "./format.js";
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
  mode: "url";
  action: "accept" | "decline" | "cancel" | "timeout" | "error";
  /** After an accept: the plan's status as read again, or null when unreadable. */
  plan_status?: string | null;
  /** After an accept: whether that status is approved. Never inferred from the prompt. */
  approved?: boolean;
  /** How long the client took to answer, when it answered. */
  answered_in_ms?: number;
  /** False when a decline or cancel came back too fast for a person to have seen the prompt. */
  shown?: boolean;
}

/** The slice of the low-level server this needs. */
interface ElicitingServer {
  getClientCapabilities?: () => { elicitation?: { url?: unknown } } | undefined;
  elicitInput?: (
    params: ElicitRequestURLParams,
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
 * approval needed, no link, the plan about to expire, or no URL-mode support.
 */
export async function promptForApproval(
  context: ApprovalContext,
  approval: PlanApproval,
  message: string,
): Promise<ApprovalPromptOutcome | null> {
  if (!approval.needsApproval || !approval.approvalUrl || !approval.planId) return null;
  if (!clientCanOpenUrls(context.server)) return null;
  const now = context.now ?? Date.now();
  const left = approval.expiresAtMs === null ? Infinity : approval.expiresAtMs - now;
  if (left < MIN_PROMPT_MS) return null;
  const timeout = Math.min(context.timeoutMs ?? APPROVAL_PROMPT_TIMEOUT_MS, left);

  const target = lowLevel(context.server)!;
  const clock = context.elapsed ?? (() => performance.now());
  const sentAt = clock();
  let answer: ElicitResult;
  try {
    answer = await target.elicitInput!(
      { mode: "url", message, url: approval.approvalUrl, elicitationId: randomUUID() },
      {
        timeout,
        ...(context.extra?.signal ? { signal: context.extra.signal } : {}),
        ...(context.extra?.requestId !== undefined ? { relatedRequestId: context.extra.requestId } : {}),
      },
    );
  } catch (error) {
    const code = (error as { code?: unknown } | null)?.code;
    return { mode: "url", action: code === ErrorCode.RequestTimeout ? "timeout" : "error" };
  }
  const answeredIn = Math.max(0, Math.round(clock() - sentAt));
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

/**
 * How long, in all, an agent keeps waiting in one turn before it hands the link over.
 *
 * Five minutes was too short: signing in on a phone, in the wrong account
 * first, took the owner five minutes and eight seconds (2026-12-09). The
 * approval hooks (api/frontend/public/mcp/approval-hook.*) state the same.
 */
export const WAIT_IN_TURN_MINUTES = 10;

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

/**
 * The preview as a tool result, after offering the user its approval link
 * when the client can show one, with the agent's next step.
 */
export async function presentPreview(
  preview: PreparedPreview,
  context: ApprovalContext,
): Promise<ToolResult> {
  // ChatGPT: no link to send and wait on. Starting the plan opens its sign-in
  // window, which asks the user and hands back (approval-step-up.ts).
  if (
    preview.approval.needsApproval &&
    preview.executeWith &&
    approvesInSignInWindow(context.user)
  ) {
    const step = startToBeAsked(preview.approval.planId, executeStep(preview));
    const { user_message: _sent, ...rest } = preview.result;
    const message = [
      ...String(preview.result.message).split("\n").filter((line) => !line.startsWith("Tell the user with user_message")),
      step,
    ].join("\n");
    return structuredResult({ ...rest, approval_in_sign_in: true, next_step: step, message }, message);
  }
  const outcome = await promptForApproval(context, preview.approval, preview.prompt);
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
