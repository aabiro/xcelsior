/**
 * ChatGPT gets a launch approved through its own sign-in window.
 *
 * ChatGPT can't show an approval link and wait: people approved on the plan
 * page in another tab, came back, found the chat still asking, approved again
 * and went in circles until they typed "I approved". Signing in, though,
 * works: ChatGPT opens the Xcelsior window, and when it hands back the chat
 * carries on by itself.
 *
 * So when ChatGPT tries to start a plan nobody has approved yet, the server
 * notes the plan (approval-challenge) and the tool answers the way ChatGPT
 * re-links on: an error result carrying `_meta["mcp/www_authenticate"]` with
 * `insufficient_scope`. ChatGPT reopens its sign-in, the window shows the
 * launch with "Approve and start" or "Don't start", and either way hands back
 * with the connection intact. The retried call then starts the instance, or
 * says it was declined.
 *
 * Only ChatGPT: Claude and Claude Code re-link on an HTTP 403 instead and never
 * on a tool result, and the clients with an approval hook already wait for the
 * plan page.
 */
import type { AuthUser } from "../auth/bearer.js";
import { buildWwwAuthenticate } from "../auth/challenge.js";
import { TOOL_SCOPES } from "../auth/scopes.js";
import type { XcelsiorApiClient } from "../client/api.js";
import { loadConfig } from "../config.js";
import { apiProblem } from "../client/errors.js";
import { structuredResult } from "./format.js";
import type { ToolResult } from "./launch-preview.js";

/** ChatGPT's client id is its metadata document on chatgpt.com. */
export function approvesInSignInWindow(user?: AuthUser): boolean {
  const id = String(user?.client_id ?? "");
  try {
    const url = new URL(id);
    return url.protocol === "https:" && (url.hostname === "chatgpt.com" || url.hostname.endsWith(".chatgpt.com"));
  } catch {
    return false;
  }
}

/**
 * Declares that a launch tool needs the OAuth sign-in. ChatGPT reopens its
 * sign-in window for a tool's challenge only when the tool declares this.
 */
export function signInSchemes(tool: string): { securitySchemes: Array<{ type: "oauth2"; scopes: string[] }> } {
  return { securitySchemes: [{ type: "oauth2", scopes: [...(TOOL_SCOPES[tool]?.allOf ?? [])] }] };
}

/** The preview's next step for ChatGPT: start it now, and the window asks. */
export function startToBeAsked(planId: string, executeStep: string): string {
  return (
    "Tell the user in one line what it costs: the spending limit, about how long it lasts and " +
    `when the approval expires. Then ${executeStep} right away. ChatGPT opens an Xcelsior ` +
    "window where the user approves or declines it, then comes back here. If the call answers " +
    `that plan ${planId} needs approval, call it again once that window has closed: it starts ` +
    "the instance if they approved and says so if they declined. Don't send the approval link " +
    "or ask the user what they chose."
  );
}

/**
 * What a refused execute should tell ChatGPT, or null to report the refusal
 * as it is. `problem` is the API's refusal; `tool` re-runs the plan.
 */
export async function answerRefusedStart(
  client: XcelsiorApiClient,
  user: AuthUser | undefined,
  planId: string,
  problem: Record<string, unknown>,
  tool: string,
): Promise<ToolResult | null> {
  if (!approvesInSignInWindow(user)) return null;
  const code = String(problem.code ?? "");
  if (code === "plan_revoked") {
    const message =
      `The user declined plan ${planId}: nothing was started and nothing was charged. Tell ` +
      "them plainly that it won't run, and ask whether they want something different before " +
      "preparing a new plan.";
    return structuredResult({ ...problem, plan_id: planId, message }, message);
  }
  if (code !== "plan_not_approved" && !(tool === "create_image_sweep" && code === "approval_required")) return null;

  let asked: Record<string, unknown>;
  try {
    asked = await client.post<Record<string, unknown>>(
      `/api/v1/launch-plans/${encodeURIComponent(planId)}/approval-challenge`,
      {},
    );
  } catch (error) {
    if (apiProblem(error).code === "launch_prompt_pending") {
      const message = `Check get_mcp_action_status for plan ${planId}. Use the existing Xcelsior notification. ` +
        "Do not reopen sign-in, prepare a new plan, or ask for a passphrase in chat.";
      return structuredResult({ ok: false, code: "launch_prompt_pending", plan_id: planId, message }, message);
    }
    return null;
  }
  const summary = typeof asked.summary === "string" && asked.summary ? asked.summary : `plan ${planId}`;
  const config = loadConfig();
  const challenge = buildWwwAuthenticate({
    realm: config.authRealm,
    resourceMetadataUrl: config.resourceMetadataUrl,
    error: "insufficient_scope",
    errorDescription: `Approve on Xcelsior: start ${summary}`,
  });
  const message = asked.passphrase_required === true
    ? `Unlock ${summary} in the private Xcelsior window. After it closes, read get_mcp_action_status for plan ${planId}. ` +
      "Xcelsior submits the launch on unlock. Do not request another approval, open a second window or ask for a passphrase in chat."
    : `Plan ${planId} needs the user's approval, and ChatGPT is asking them in an Xcelsior ` +
    `window: start ${summary}. Once that window has closed, call ${tool} with confirm:true and ` +
    `plan_id ${planId} again. It starts the instance if they approved and says so if they ` +
    "declined. Don't send the approval link or ask the user what they chose.";
  return {
    content: [{ type: "text", text: message }],
    structuredContent: {
      ok: false,
      code: "approval_required",
      plan_id: planId,
      approval_url: asked.approval_url ?? null,
      expires_at: asked.expires_at ?? null,
      message,
    },
    isError: true,
    _meta: { "mcp/www_authenticate": [challenge] },
  };
}
