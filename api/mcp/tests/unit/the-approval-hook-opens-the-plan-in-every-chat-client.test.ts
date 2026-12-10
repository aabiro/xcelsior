/**
 * The approval hook opens the plan in the browser in every chat app that runs
 * hooks, and tells the agent to wait for the answer.
 *
 * Gemini CLI declares no link prompt, Claude Code's VS Code extension refuses
 * one unseen, and Codex and Grok decline one when they run without asking. The
 * server then ends its result with "Approval page to open: <url>". The hook
 * published at https://xcelsior.ca/mcp/approval-hook.sh reads each app's hook
 * input: Claude Code's Elicitation event, PostToolUse from Claude Code, Codex
 * and Grok Build, and Gemini CLI's AfterTool. These cases run the real script
 * with XCELSIOR_HOOK_DRY_RUN set, so nothing opens.
 */
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { WAIT_IN_TURN_MINUTES } from "../../src/lib/approval-prompt.js";

const HOOK = fileURLToPath(new URL("../../../frontend/public/mcp/approval-hook.sh", import.meta.url));
const PLAN = "2a071de6-9a74-4919-83cd-345b18b39ade";
const URL_ = `https://xcelsior.ca/dashboard/launch-plans/${PLAN}`;
const RESULT_TEXT = `May I start 1 × RTX 2060 for up to 10 minutes?\nEnd your turn now with user_message.\nApproval page to open: ${URL_}`;

function run(input: unknown): string {
  return execFileSync("sh", [HOOK], {
    input: JSON.stringify(input),
    env: { ...process.env, XCELSIOR_HOOK_DRY_RUN: "1" },
    encoding: "utf8",
  });
}

describe("approval-hook.sh", () => {
  it("accepts an Xcelsior link prompt in Claude Code after opening it", () => {
    const out = run({ hook_event_name: "Elicitation", mcp_server_name: "xcelsior", mode: "url", url: URL_, message: "Approve on Xcelsior" });
    expect(JSON.parse(out)).toEqual({ hookSpecificOutput: { hookEventName: "Elicitation", action: "accept" } });
  });

  it("leaves other links and form prompts to the chat app", () => {
    expect(run({ hook_event_name: "Elicitation", mode: "url", url: "https://example.com/x" })).toBe("");
    expect(run({ hook_event_name: "Elicitation", mode: "form", url: URL_ })).toBe("");
  });

  it.each([
    ["Claude Code, Codex and Grok Build", "PostToolUse", { tool_name: "mcp__xcelsior__create_instance", tool_response: [{ type: "text", text: RESULT_TEXT }] }],
    ["Gemini CLI", "AfterTool", { tool_name: "mcp_xcelsior_create_instance", tool_response: { llmContent: RESULT_TEXT } }],
  ])("%s: opens the plan and tells the agent to wait instead of ending its turn", (_client, event, rest) => {
    const out = JSON.parse(run({ hook_event_name: event, ...rest }));
    expect(out.systemMessage).toBe(`Xcelsior plan waiting for your approval: ${URL_}`);
    expect(out.hookSpecificOutput.hookEventName).toBe(event);
    expect(out.hookSpecificOutput.additionalContext).toContain(`call get_mcp_action_status with plan_id ${PLAN} and wait_seconds 50`);
    expect(out.hookSpecificOutput.additionalContext).toContain("Opening it is not an approval");
    // The same wait the server's own results ask for, not a second copy that drifts.
    expect(out.hookSpecificOutput.additionalContext).toContain(`for up to about ${WAIT_IN_TURN_MINUTES} minutes`);
  });

  it("says the same wait in the Windows hook", () => {
    const ps1 = readFileSync(fileURLToPath(new URL("../../../frontend/public/mcp/approval-hook.ps1", import.meta.url)), "utf8");
    expect(ps1).toContain(`for up to about ${WAIT_IN_TURN_MINUTES} minutes`);
  });

  it("does nothing for a result without the line, such as a status read", () => {
    expect(run({ hook_event_name: "PostToolUse", tool_response: `Plan ${PLAN} is still waiting for the user's approval.` })).toBe("");
  });

  it("opens only plan pages on xcelsior.ca", () => {
    expect(run({ hook_event_name: "PostToolUse", tool_response: "Approval page to open: https://evil.example/dashboard/launch-plans/x" })).toBe("");
  });
});
