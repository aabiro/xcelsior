/**
 * Every chat client gets the same approval experience, whatever it can show.
 *
 * The experience, as the owner set it out: the agent asks in plain words,
 * with the price, before anything is spent; the question reaches the user at
 * the moment the plan is ready, as a prompt in the chat or, failing that, as a
 * link titled with what it approves; the agent learns of the approval without
 * asking what the page showed; and nothing the client did on its own is ever
 * reported as the user's decision.
 *
 * Each row below is a client as it actually behaves, over a real MCP
 * connection: what it declares, and how (and how fast) it answers a link
 * prompt. Claude Code's VS Code extension and Codex under approval_policy
 * "never" declare URL prompts and then refuse them within milliseconds,
 * without showing anything.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { ElicitRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import { registerComputeTools } from "../../src/tools/compute.js";
import { registerDiagnosticTools } from "../../src/tools/diagnostics.js";
import { TOOL_CONTRACTS } from "../../src/tools/contracts.js";
import { loadConfig } from "../../src/config.js";
import type { AuthUser } from "../../src/auth/bearer.js";

type Result = { content: { text: string }[]; structuredContent: Record<string, any> };

const NOW = "2026-12-08T04:03:00Z";
const URL = `${loadConfig().siteUrl}/dashboard/launch-plans/plan-2060`;
const PLAN = {
  ok: true,
  plan_id: "plan-2060",
  status: "quoted",
  action_type: "create_instance",
  approval_mode: "human",
  expires_at: "2026-12-08T05:03:00Z",
  approval_url: "/dashboard/launch-plans/plan-2060",
  estimate: { hourly_burn_micros: 80_000, estimate_micros: 13_334, currency: "CAD" },
  spend_cap: { max_spend_micros: 13_334, hourly_burn_micros: 80_000, runway_minutes: 10, stop_margin_seconds: 60 },
};
const ASK = {
  name: "rtx2060-ssh-test",
  gpu_model: "RTX 2060",
  max_minutes: 10,
};

/** How a client answers a link prompt: the action, and after how long. */
type Answer = { action: "accept" | "decline" | "cancel"; afterMs: number } | null;

interface Profile {
  client: string;
  capabilities: Record<string, unknown>;
  answer: Answer;
  /** What the user experiences: the page opens and the agent waits, or the agent ends its turn with the link. */
  expect: "wait" | "end-turn-with-link";
}

const BOTH = { elicitation: { form: {}, url: {} } };
const PROFILES: Profile[] = [
  { client: "Claude Code in a terminal (the user opens the link)", capabilities: BOTH, answer: { action: "accept", afterMs: 4_000 }, expect: "wait" },
  { client: "Claude Code with the Xcelsior approval hook (opens the browser itself)", capabilities: BOTH, answer: { action: "accept", afterMs: 40 }, expect: "wait" },
  { client: "Claude Code in VS Code without the hook (refuses unseen)", capabilities: BOTH, answer: { action: "decline", afterMs: 3 }, expect: "end-turn-with-link" },
  { client: "Codex, approval_policy on-request (the user opens the link)", capabilities: { elicitation: { url: {} } }, answer: { action: "accept", afterMs: 6_000 }, expect: "wait" },
  { client: "Codex, approval_policy never (refuses unseen)", capabilities: { elicitation: { url: {} } }, answer: { action: "decline", afterMs: 2 }, expect: "end-turn-with-link" },
  { client: "a client that cancels unseen", capabilities: BOTH, answer: { action: "cancel", afterMs: 1 }, expect: "end-turn-with-link" },
  { client: "a client with form prompts only (claude.ai connectors)", capabilities: { elicitation: {} }, answer: null, expect: "end-turn-with-link" },
  { client: "a client without prompts", capabilities: {}, answer: null, expect: "end-turn-with-link" },
];

/** A connected client and server, and the plan status the API reports. */
async function connect(profile: Profile) {
  let status = "quoted";
  const api = {
    async post(path: string) {
      if (path === "/api/v1/launch-plans") return PLAN;
      throw new Error(`unexpected POST ${path}`);
    },
    async get(path: string) {
      if (path === "/api/v1/launch-plans/plan-2060") return { ok: true, plan: { ...PLAN, status } };
      throw new Error(`unexpected GET ${path}`);
    },
  };
  const server = new McpServer({ name: "xcelsior", version: "1" });
  const scopes = [...new Set(Object.values(TOOL_CONTRACTS).flatMap((c) => [...c.requiredScopes]))];
  const user = { scopes } as AuthUser;
  registerComputeTools(server, api as never, user);
  registerDiagnosticTools(server, api as never, user);
  const client = new Client({ name: profile.client, version: "1" }, { capabilities: profile.capabilities });
  const prompts: Array<{ message: string; url: string }> = [];
  if (profile.answer) {
    const answer = profile.answer;
    client.setRequestHandler(ElicitRequestSchema, async (request) => {
      const params = request.params as { message: string; url: string };
      prompts.push({ message: params.message, url: params.url });
      vi.advanceTimersByTime(answer.afterMs);
      return { action: answer.action } as never;
    });
  }
  const [clientSide, serverSide] = InMemoryTransport.createLinkedPair();
  await server.connect(serverSide);
  await client.connect(clientSide);
  return {
    client,
    prompts,
    approveOnThePage: () => { status = "approved"; },
    close: async () => { await client.close(); await server.close(); },
  };
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date", "performance"] });
  vi.setSystemTime(new Date(NOW));
});
afterEach(() => {
  vi.useRealTimers();
});

describe.each(PROFILES)("$client", (profile) => {
  it("asks in plain words, with the price, and never reports the client's answer as the user's", async () => {
    const session = await connect(profile);
    try {
      const result = (await session.client.callTool({ name: "create_instance", arguments: ASK })) as unknown as Result;
      const out = result.structuredContent;
      const text = result.content[0].text;

      // The question the user reads, whichever way it reaches them.
      expect(out.user_message).toContain("May I start 1 × RTX 2060 (Ubuntu 22.04 with CUDA 12.4) for up to 10 minutes?");
      expect(out.user_message).toContain("At CA$0.08/hour it costs at most CA$0.0133");
      expect(out.user_message).toContain(`[Approve 1 × RTX 2060 · 10 minutes · up to CA$0.0133](${URL})`);
      expect(out.user_message.replace(URL, "")).not.toContain("plan-2060");
      expect(out.user_message).toContain("The link works until 2026-12-08 05:03 UTC (in about 1 hour).");
      expect(out.canonical_spec ?? {}).not.toHaveProperty("image", "");

      // A prompt, when sent, is the same question with no ids in it.
      if (profile.answer) {
        expect(session.prompts).toHaveLength(1);
        expect(session.prompts[0].url).toBe(URL);
        expect(session.prompts[0].message).toMatch(/^Approve on Xcelsior: 1 × RTX 2060/);
        expect(session.prompts[0].message).not.toContain("plan-2060");
      } else {
        expect(session.prompts).toHaveLength(0);
      }

      // Nobody is told they declined something they never saw.
      if (profile.answer && profile.answer.action !== "accept") {
        expect(out.approval_prompt).toMatchObject({ shown: false });
        expect(text).toMatch(/never saw it and declined nothing/);
      }

      if (profile.expect === "wait") {
        expect(text).toMatch(/The approval page is open in the user's browser/);
        expect(text).toMatch(/get_mcp_action_status with plan_id plan-2060 and wait_seconds 50 now/);
        expect(text).toMatch(/You don't need to write to the user while you wait/);
        // Nothing for a hook to open: the page is already open.
        expect(text).not.toContain("Approval page to open:");
        expect(out).not.toHaveProperty("open_approval_url");
      } else {
        expect(text).toMatch(/End your turn now with user_message as your reply, as written: it has the approval link/);
        expect(text).toMatch(/don't ask them what the page showed/);
        // The line the approval hook (Gemini CLI AfterTool, Codex and Claude
        // Code PostToolUse) opens in the browser.
        expect(text).toContain(`\nApproval page to open: ${URL}`);
        expect(out.open_approval_url).toBe(URL);
      }
      expect(out.approval_required).toBe(true);
    } finally {
      await session.close();
    }
  });

  it("learns of the approval from the plan, and is told to launch", async () => {
    const session = await connect(profile);
    try {
      await session.client.callTool({ name: "create_instance", arguments: ASK });
      session.approveOnThePage();
      const status = (await session.client.callTool({
        name: "get_mcp_action_status",
        arguments: { plan_id: "plan-2060", wait_seconds: 50 },
      })) as unknown as Result;
      expect(status.structuredContent.plan.status).toBe("approved");
      expect(status.content[0].text).toMatch(
        /Plan plan-2060 is approved: the user approved it on the page\. Execute it now: call create_instance with confirm:true and plan_id plan-2060/,
      );
    } finally {
      await session.close();
    }
  });
});
