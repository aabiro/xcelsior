/**
 * ChatGPT gets a launch approved through its own sign-in window.
 *
 * In ChatGPT people approved on the plan page in another tab, came back, found
 * the chat still asking, approved again and went in circles until they typed
 * "I approved". ChatGPT can't wait on a link, but its sign-in hands back to the
 * chat by itself. So for ChatGPT the preview says to start the plan right away,
 * and starting a plan nobody approved answers with the challenge ChatGPT
 * re-links on. Its sign-in window then asks about the launch (the API side is
 * tests/test_chatgpt_approves_a_launch_in_its_sign_in_window.py), and the
 * retried call starts the instance, or says it was declined.
 *
 * Over a real MCP connection through the production server, so the challenge
 * is checked after the audit wrapper and response hygiene.
 */
import { describe, expect, it } from "vitest";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { createMcpServer } from "../../src/server.js";
import { ApiError } from "../../src/client/errors.js";
import { TOOL_CONTRACTS } from "../../src/tools/contracts.js";
import { approvesInSignInWindow } from "../../src/lib/approval-step-up.js";
import type { AuthUser } from "../../src/auth/bearer.js";
import type { XcelsiorApiClient } from "../../src/client/api.js";

const CHATGPT = "https://chatgpt.com/oauth/client.json";
const PLAN = {
  ok: true,
  plan_id: "plan-2060",
  status: "quoted",
  action_type: "create_instance",
  approval_mode: "human",
  expires_at: "2099-12-08T05:03:00Z",
  approval_url: "/dashboard/launch-plans/plan-2060",
  canonical_spec: { name: "ten-minutes", gpu_model: "RTX 2060", num_gpus: 1, pricing_mode: "spot" },
  estimate: { hourly_burn_micros: 32_000, estimate_micros: 5_333, currency: "CAD" },
  spend_cap: { max_spend_micros: 5_333, hourly_burn_micros: 32_000, runway_minutes: 10, stop_margin_seconds: 60 },
};
const SUMMARY = "ten-minutes · 1× RTX 2060 (spot), at most CA$0.00533, about 10 min";

type Call = {
  isError?: boolean;
  content: Array<{ text: string }>;
  structuredContent?: Record<string, any>;
  _meta?: Record<string, any>;
};

function refusal(code: string, detail: string): ApiError {
  return new ApiError("conflict", 409, undefined, { status: 409, code, detail } as never);
}

async function connect(clientId: string) {
  const state = { status: "quoted", asked: 0, posts: [] as string[] };
  const api = {
    async post(path: string) {
      if (path === "/api/v1/mcp/tool-audit") return { ok: true };
      state.posts.push(path);
      if (path === "/api/v1/launch-plans") return PLAN;
      if (path === "/api/v1/launch-plans/plan-2060/approval-challenge") {
        state.asked += 1;
        return { ok: true, plan_id: "plan-2060", expires_at: PLAN.expires_at, summary: SUMMARY };
      }
      if (path === "/api/v1/launch-plans/plan-2060/execute") {
        if (state.status === "approved") {
          return {
            ok: true,
            job: { job_id: "job-1", phase: "pending" },
            plan: { ...PLAN, status: "succeeded", job_id: "job-1" },
          };
        }
        if (state.status === "revoked") throw refusal("plan_revoked", "a revoked plan cannot be executed");
        throw refusal("plan_not_approved", "plan must be approved before execute");
      }
      throw new Error(`unexpected POST ${path}`);
    },
    async get(path: string) {
      if (path === "/api/v1/launch-plans/plan-2060") return { ok: true, plan: { ...PLAN, status: state.status } };
      if (path === "/api/v2/gpu/available") {
        return { gpus: [{ gpu_model: "RTX 2060", vram_gb: 6, price_per_hour_cad: 0.08, count_available: 1 }] };
      }
      if (path.startsWith("/api/v1/spot") || path.includes("spot")) {
        return { spot_prices: [{ gpu_model: "RTX 2060", rate_cad: 0.032, spot_cents: 3.2 }] };
      }
      throw new Error(`unexpected GET ${path}`);
    },
  } as unknown as XcelsiorApiClient;
  const scopes = [...new Set(Object.values(TOOL_CONTRACTS).flatMap((c) => [...c.requiredScopes]))];
  const user = { scopes, client_id: clientId, auth_type: "oauth_access_token" } as AuthUser;
  const server = createMcpServer(api, user);
  const client = new Client({ name: "chat", version: "1" });
  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
  await Promise.all([server.connect(serverTransport), client.connect(clientTransport)]);
  const call = async (name: string, args: Record<string, unknown>) =>
    (await client.callTool({ name, arguments: args })) as unknown as Call;
  return { state, call, close: () => client.close() };
}

describe("ChatGPT is recognised by its client id", () => {
  it.each([
    [CHATGPT, true],
    ["https://chatgpt.com/other/client.json", true],
    ["https://claude.ai/oauth/claude-code-client-metadata", false],
    ["xcelsior-connector", false],
    ["https://chatgpt.com.example.net/client.json", false],
    [undefined, false],
  ])("%s → %s", (clientId, expected) => {
    expect(approvesInSignInWindow({ client_id: clientId } as AuthUser)).toBe(expected);
  });
});

describe("the launch tools declare the sign-in", () => {
  // ChatGPT reopens its sign-in for a tool's challenge only when the tool
  // declares that it needs one.
  it("in their metadata, with the scopes each needs", async () => {
    const server = createMcpServer({} as XcelsiorApiClient, { scopes: ["instances:write"] } as AuthUser);
    const client = new Client({ name: "chat", version: "1" });
    const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
    await Promise.all([server.connect(serverTransport), client.connect(clientTransport)]);
    const { tools } = await client.listTools();
    for (const name of ["create_instance", "run_training_job", "schedule_under_budget"]) {
      const schemes = tools.find((t) => t.name === name)?._meta?.securitySchemes as Array<Record<string, any>>;
      expect(schemes, name).toEqual([{ type: "oauth2", scopes: expect.arrayContaining(["instances:write"]) }]);
    }
    await client.close();
  });
});

describe("in ChatGPT", () => {
  it("the preview says to start it right away, with the price, and sends no link to wait on", async () => {
    const { call, close } = await connect(CHATGPT);
    const preview = await call("create_instance", { name: "ten-minutes", gpu_model: "RTX 2060", max_minutes: 10 });
    const data = preview.structuredContent!;
    expect(preview.isError).toBeFalsy();
    expect(data.approval_in_sign_in).toBe(true);
    expect(data.user_message).toBeUndefined();
    expect(data.next_step).toContain("call create_instance with confirm:true and plan_id plan-2060 right away");
    expect(data.next_step).toContain("what it costs");
    expect(data.message).not.toContain("user_message");
    expect(data.message).not.toContain("End your turn");
    await close();
  });

  it("starting it before approval reopens the sign-in window, which asks about this launch", async () => {
    const { state, call, close } = await connect(CHATGPT);
    const refused = await call("create_instance", { name: "ten-minutes", confirm: true, plan_id: "plan-2060" });
    expect(refused.isError).toBe(true);
    expect(state.asked).toBe(1);
    const [challenge] = refused._meta!["mcp/www_authenticate"] as string[];
    expect(challenge).toMatch(/^Bearer /);
    expect(challenge).toContain('resource_metadata="');
    expect(challenge).toContain('/.well-known/oauth-protected-resource"');
    expect(challenge).toContain('error="insufficient_scope"');
    expect(challenge).toContain(`error_description="Approve on Xcelsior: start ${SUMMARY}"`);
    expect(refused.structuredContent!.code).toBe("approval_required");
    expect(refused.content[0].text).toContain("call create_instance with confirm:true and plan_id plan-2060 again");
    await close();
  });

  it("once approved in that window, the retried call starts the instance", async () => {
    const { state, call, close } = await connect(CHATGPT);
    await call("create_instance", { name: "ten-minutes", confirm: true, plan_id: "plan-2060" });
    state.status = "approved";
    const started = await call("create_instance", { name: "ten-minutes", confirm: true, plan_id: "plan-2060" });
    expect(started.isError).toBeFalsy();
    expect(started._meta?.["mcp/www_authenticate"]).toBeUndefined();
    expect(started.structuredContent!.terminal_watch).toMatchObject({ job_id: "job-1" });
    await close();
  });

  it("declined in that window, the retried call says so and asks nothing again", async () => {
    const { state, call, close } = await connect(CHATGPT);
    state.status = "revoked";
    const declined = await call("create_instance", { name: "ten-minutes", confirm: true, plan_id: "plan-2060" });
    expect(declined._meta?.["mcp/www_authenticate"]).toBeUndefined();
    expect(state.asked).toBe(0);
    expect(declined.content[0].text).toContain("The user declined plan plan-2060: nothing was started");
    await close();
  });

  it("schedule_under_budget asks the same way", async () => {
    const { state, call, close } = await connect(CHATGPT);
    const refused = await call("schedule_under_budget", {
      name: "t", max_hourly_cad: 1, num_gpus: 1, pricing_mode: "spot", max_minutes: 10,
      confirm: true, plan_id: "plan-2060",
    });
    expect(state.asked).toBe(1);
    expect((refused._meta!["mcp/www_authenticate"] as string[])[0]).toContain('error="insufficient_scope"');
    expect(refused.content[0].text).toContain("call schedule_under_budget with confirm:true and plan_id plan-2060 again");
    await close();
  });
});

describe("in other chat apps", () => {
  it("nothing changes: an unapproved plan is refused as before, with no sign-in challenge", async () => {
    const { state, call, close } = await connect("xcelsior-connector");
    const refused = await call("create_instance", { name: "ten-minutes", confirm: true, plan_id: "plan-2060" });
    expect(refused._meta?.["mcp/www_authenticate"]).toBeUndefined();
    expect(state.asked).toBe(0);
    expect(refused.structuredContent!.code).toBe("plan_not_approved");
    await close();
  });
});
