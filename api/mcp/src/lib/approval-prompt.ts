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
 * On the hosted HTTP transport each request is served by a fresh, stateless
 * server, so the client's capabilities from `initialize` are not known there
 * and the prompt is skipped. Over stdio (and any stateful transport) it runs.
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
import type { XcelsiorApiClient } from "../client/api.js";
import { structuredResult } from "./format.js";
import type { PreparedPreview, ToolResult } from "./launch-preview.js";
import { isApprovedState, type PlanApproval } from "./spend-cap.js";

/** The longest a tool call waits for the user to answer the prompt. */
export const APPROVAL_PROMPT_TIMEOUT_MS = 120_000;

/** Below this much time left on a plan, asking is pointless. */
const MIN_PROMPT_MS = 5_000;

/** The second argument every tool callback receives. */
export type ToolExtra = RequestHandlerExtra<ServerRequest, ServerNotification>;

/** Where a tool can reach the client from. */
export interface ApprovalContext {
  server: McpServer;
  extra?: ToolExtra;
  client: XcelsiorApiClient;
  /** Test seam: the clock and the timeout. */
  now?: number;
  timeoutMs?: number;
}

/** What happened to the prompt, reported in the structured result. */
export interface ApprovalPromptOutcome {
  mode: "url";
  action: "accept" | "decline" | "cancel" | "timeout" | "error";
  /** After an accept: the plan's status as read again, or null when unreadable. */
  plan_status?: string | null;
  /** After an accept: whether that status is approved. Never inferred from the prompt. */
  approved?: boolean;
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
  if (answer.action !== "accept") return { mode: "url", action: answer.action };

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
  return { mode: "url", action: "accept", plan_status: status, approved: isApprovedState(status) };
}

/** The sentence an accepted prompt adds. A declined one adds nothing. */
function acceptedSentence(outcome: ApprovalPromptOutcome, planId: string): string {
  if (outcome.approved) {
    return (
      `The user opened the approval page from the prompt, and plan ${planId} is now ` +
      `${outcome.plan_status}: it was approved on the page.`
    );
  }
  if (outcome.plan_status) {
    return (
      "The user opened the approval page from the prompt. Opening it is not an approval: " +
      `plan ${planId} is still ${outcome.plan_status}. Wait for the user to approve it on the ` +
      `page, and check with get_mcp_action_status (plan_id ${planId}) before going on.`
    );
  }
  return (
    "The user opened the approval page from the prompt. That is not an approval, and the " +
    `plan's status could not be read again. Check it with get_mcp_action_status (plan_id ` +
    `${planId}) before going on.`
  );
}

/**
 * The preview as a tool result, after offering the user its approval link
 * when the client can show one.
 */
export async function presentPreview(
  preview: PreparedPreview,
  context: ApprovalContext,
): Promise<ToolResult> {
  const outcome = await promptForApproval(context, preview.approval, preview.prompt);
  if (!outcome) return structuredResult(preview.result, preview.result.message);
  const result: Record<string, unknown> & { message: string } = {
    ...preview.result,
    approval_prompt: outcome,
  };
  if (outcome.action === "accept") {
    result.message = `${preview.result.message}\n${acceptedSentence(outcome, preview.approval.planId)}`;
    if (outcome.approved) result.approval_required = false;
  }
  return structuredResult(result, result.message);
}
