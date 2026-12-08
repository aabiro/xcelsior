/**
 * An approval link reaches the user in their chat client, and opening it is not an approval.
 *
 * A prepared plan used to reach its person only through the agent repeating
 * the link. A client that declared URL-mode elicitation is now asked to show
 * the link itself, with a message that states the limit, the time it buys,
 * that the instance stops itself and when the approval expires. The request
 * has a bounded timeout. An "accept" means only that the user opened the page,
 * so the plan is read once more and its real status reported, and the agent
 * is sent to wait for the approval. Anything else (decline, cancel, timeout,
 * failure, no capability) sends the agent to end its turn with the link; a
 * refusal faster than a person can read is the client's, never the user's.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { ElicitRequestSchema, ErrorCode, McpError } from "@modelcontextprotocol/sdk/types.js";
import { registerWorkflowTools } from "../../src/tools/workflows.js";
import { registerSweepTools } from "../../src/tools/sweeps.js";
import { registerComputeTools } from "../../src/tools/compute.js";
import { registerBudgetTools } from "../../src/tools/budget.js";
import { TOOL_CONTRACTS } from "../../src/tools/contracts.js";
import { loadConfig } from "../../src/config.js";
import { APPROVAL_PROMPT_TIMEOUT_MS } from "../../src/lib/approval-prompt.js";
import type { AuthUser } from "../../src/auth/bearer.js";

type Result = { content: { text: string }[]; structuredContent: Record<string, any>; isError?: boolean };
type Handler = (args: Record<string, unknown>, extra?: unknown) => Promise<Result>;
type Elicit = (params: any, options: any) => Promise<{ action: string }>;

const NOW = "2026-12-06T16:05:00Z";
const EXPIRES = "2026-12-06T17:05:00Z";
const SITE = loadConfig().siteUrl;

const PLAN = {
  ok: true,
  plan_id: "plan-30m",
  status: "quoted",
  approval_mode: "human",
  expires_at: EXPIRES,
  approval_url: "/dashboard/launch-plans/plan-30m",
  estimate: { hourly_burn_micros: 400_000, estimate_micros: 200_000, currency: "CAD" },
  spend_cap: { max_spend_micros: 200_000, hourly_burn_micros: 400_000, runway_minutes: 30, stop_margin_seconds: 60 },
};

const RESPONSES: Record<string, unknown> = {
  "/api/v1/launch-plans": PLAN,
  "/api/v1/image-sweeps": {
    ok: true, preview: true, plan_id: "plan-30m", members: 2, estimate_micros: 400_000,
    spend_cap: { ...PLAN.spend_cap, members: 2, total_max_spend_micros: 400_000 },
    approval_url: PLAN.approval_url, approval_state: "quoted", expires_at: EXPIRES,
  },
  "/api/v1/pipelines": {
    ok: true, preview: true, plan_id: "plan-30m", approval_state: "quoted",
    stages: [{ index: 0, name: "train", action_type: "create_instance", estimate_micros: 200_000, spend_cap: PLAN.spend_cap }],
    approved_max_micros: 200_000, currency: "CAD", approval_url: PLAN.approval_url, expires_at: EXPIRES,
  },
  "/api/v1/instances/job-1/spend-cap/extend": {
    ok: true, applied: false, preview: true, plan_id: "plan-30m", status: "quoted", approval_mode: "human",
    approval_url: PLAN.approval_url, expires_at: EXPIRES, add_micros: 200_000, add_minutes_estimate: 30,
  },
};

const MARKET: Record<string, unknown> = {
  "/api/v2/gpu/available": { gpus: [{ gpu_model: "RTX 3060", price_per_hour_cad: 0.5, count_available: 1 }] },
  "/api/v2/marketplace/spot-prices": { spot_prices: [{ gpu_model: "RTX 3060", rate_cad: 0.4 }] },
};

/** Tools registered on a recorder whose low-level server can (or cannot) elicit. */
function harness(opts: { capabilities?: unknown; elicit?: Elicit; reread?: () => unknown } = {}) {
  const tools = new Map<string, { schema: z.ZodObject<z.ZodRawShape>; handler: Handler }>();
  const gets: string[] = [];
  const elicit = vi.fn<Elicit>(opts.elicit ?? (async () => ({ action: "decline" })));
  const server = {
    registerTool(name: string, config: { inputSchema: z.ZodObject<z.ZodRawShape> }, handler: Handler) {
      tools.set(name, { schema: config.inputSchema, handler });
    },
    server: {
      getClientCapabilities: () => opts.capabilities,
      elicitInput: elicit,
    },
  };
  const client = {
    async get(path: string) {
      gets.push(path);
      if (path in MARKET) return MARKET[path];
      if (path === "/api/v1/launch-plans/plan-30m") {
        return opts.reread ? opts.reread() : { ok: true, plan: { ...PLAN } };
      }
      throw new Error(`unexpected GET ${path}`);
    },
    async post(path: string) {
      if (path in RESPONSES) return RESPONSES[path];
      throw new Error(`unexpected POST ${path}`);
    },
  };
  const scopes = [...new Set(Object.values(TOOL_CONTRACTS).flatMap((c) => [...c.requiredScopes]))];
  const user = { scopes } as AuthUser;
  registerWorkflowTools(server as never, client as never, user);
  registerSweepTools(server as never, client as never, user);
  registerComputeTools(server as never, client as never, user);
  registerBudgetTools(server as never, client as never, user);
  const signal = new AbortController().signal;
  const call = (tool: string, input: Record<string, unknown>) => {
    const entry = tools.get(tool)!;
    return entry.handler(entry.schema.parse(input), { signal, requestId: 7 });
  };
  return { call, elicit, gets, signal };
}

const URL_CAPABLE = { elicitation: { url: {} } };
const LAUNCH = { name: "x", max_minutes: 30 };
const URL = `${SITE}/dashboard/launch-plans/plan-30m`;

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date", "performance"] });
  vi.setSystemTime(new Date(NOW));
});
afterEach(() => {
  vi.useRealTimers();
});

describe.each([
  ["create_instance", LAUNCH],
  ["run_training_job", { name: "t", gpu_model: "RTX 3060", git_repo: "https://example.com/r.git", max_minutes: 30 }],
  ["schedule_under_budget", { name: "b", max_hourly_cad: 1, max_minutes: 30 }],
  ["create_image_sweep", { image_id: "img-1", count: 2, gpu_model: "RTX 3060", max_minutes: 30 }],
  ["run_pipeline", { stages: [{ name: "train", action_type: "create_instance", max_minutes: 30, args: { gpu_model: "RTX 3060" } }] }],
  ["extend_instance_budget", { job_id: "job-1", add_minutes: 30 }],
])("%s, for a client that can open a URL", (tool, input) => {
  it("asks it to show the absolute approval link, with a bounded timeout", async () => {
    const h = harness({ capabilities: URL_CAPABLE });
    await h.call(tool, input);
    expect(h.elicit).toHaveBeenCalledTimes(1);
    const [params, options] = h.elicit.mock.calls[0];
    expect(params).toMatchObject({ mode: "url", url: URL });
    expect(params.elicitationId).toMatch(/^[0-9a-f-]{36}$/);
    expect(params.message).toContain("CA$0.20");
    expect(params.message).toMatch(/stops itself/);
    expect(params.message).toContain("2026-12-06 17:05 UTC");
    expect(options.timeout).toBeGreaterThan(0);
    expect(options.timeout).toBeLessThanOrEqual(APPROVAL_PROMPT_TIMEOUT_MS);
    expect(options.signal).toBe(h.signal);
    expect(options.relatedRequestId).toBe(7);
  });
});

describe("the prompt's message", () => {
  it("asks in plain words: the hardware, the time, the most it costs, the expiry, and no ids", async () => {
    const h = harness({ capabilities: URL_CAPABLE });
    await h.call("create_instance", { ...LAUNCH, gpu_model: "RTX 2060" });
    const message: string = h.elicit.mock.calls[0][0].message;
    expect(message).toBe(
      "Approve on Xcelsior: 1 × RTX 2060 (Ubuntu 22.04 with CUDA 12.4) for up to 30 minutes, " +
        "at most CA$0.20 at CA$0.40/hour. It stops itself at that limit. This opens the plan " +
        "in your browser, where you approve or decline it. The link works until " +
        "2026-12-06 17:05 UTC (in about 1 hour).",
    );
    expect(message).not.toContain("plan-30m");
  });
});

describe("the user's message", () => {
  it("is a question with the price and a link titled with what it approves", async () => {
    const h = harness();
    const result = await h.call("create_instance", { ...LAUNCH, gpu_model: "RTX 2060" });
    expect(result.structuredContent.user_message).toBe(
      "May I start 1 × RTX 2060 (Ubuntu 22.04 with CUDA 12.4) for up to 30 minutes? At " +
        "CA$0.40/hour it costs at most CA$0.20, and it stops itself at that limit. Nothing runs " +
        "until you approve it.\n\n" +
        `[Approve 1 × RTX 2060 · 30 minutes · up to CA$0.20](${URL})\n` +
        "The link works until 2026-12-06 17:05 UTC (in about 1 hour).",
    );
    expect(result.content[0].text).toMatch(/Tell the user with user_message, as written/);
  });
});

describe("the timeout", () => {
  it("never outlives the plan", async () => {
    vi.setSystemTime(new Date("2026-12-06T17:04:00Z"));
    const h = harness({ capabilities: URL_CAPABLE });
    await h.call("create_instance", LAUNCH);
    expect(h.elicit.mock.calls[0][1].timeout).toBe(60_000);
  });

  it("is not asked for a plan about to expire", async () => {
    vi.setSystemTime(new Date("2026-12-06T17:04:57Z"));
    const h = harness({ capabilities: URL_CAPABLE });
    const result = await h.call("create_instance", LAUNCH);
    expect(h.elicit).not.toHaveBeenCalled();
    expect(result.structuredContent).not.toHaveProperty("approval_prompt");
  });
});

describe("an accepted prompt is not an approval", () => {
  it("reads the plan once, says it is still waiting, and sends the agent to wait for it", async () => {
    const h = harness({ capabilities: URL_CAPABLE, elicit: async () => ({ action: "accept" }) });
    const result = await h.call("create_instance", LAUNCH);
    expect(h.gets.filter((p) => p === "/api/v1/launch-plans/plan-30m")).toHaveLength(1);
    expect(result.structuredContent.approval_required).toBe(true);
    expect(result.structuredContent.approval_prompt).toMatchObject({
      mode: "url", action: "accept", plan_status: "quoted", approved: false,
    });
    const text = result.content[0].text;
    expect(text).toMatch(/Opening it is not an approval: plan plan-30m is still quoted/);
    expect(text).toMatch(/get_mcp_action_status with plan_id plan-30m and wait_seconds 50 now/);
    expect(text).toMatch(/call create_instance with confirm:true and plan_id plan-30m/);
    expect(text).toContain(URL);
  });

  it("reports an approval only when the plan says it was approved on the page", async () => {
    const h = harness({
      capabilities: URL_CAPABLE,
      elicit: async () => ({ action: "accept" }),
      reread: () => ({ ok: true, plan: { ...PLAN, status: "approved" } }),
    });
    const result = await h.call("create_instance", LAUNCH);
    expect(result.structuredContent.approval_required).toBe(false);
    expect(result.structuredContent.approval_prompt).toMatchObject({ plan_status: "approved", approved: true });
    expect(result.content[0].text).toMatch(/The user approved plan plan-30m on the page/);
    expect(result.content[0].text).toMatch(/Call create_instance with confirm:true and plan_id plan-30m now/);
  });

  it("stays unapproved when the plan cannot be read again", async () => {
    const h = harness({
      capabilities: URL_CAPABLE,
      elicit: async () => ({ action: "accept" }),
      reread: () => {
        throw new Error("down");
      },
    });
    const result = await h.call("create_instance", LAUNCH);
    expect(result.structuredContent.approval_required).toBe(true);
    expect(result.structuredContent.approval_prompt).toMatchObject({ plan_status: null, approved: false });
    expect(result.content[0].text).toMatch(/Opening it is not an approval\./);
  });
});

/** An answer that arrives after `ms` on the (fake) clock. */
function after(ms: number, answer: () => Promise<{ action: string }>): Elicit {
  return async () => {
    vi.advanceTimersByTime(ms);
    return answer();
  };
}

describe("a prompt that is not accepted sends the agent to end its turn with the link", () => {
  it.each([
    ["timeout", async () => { throw new McpError(ErrorCode.RequestTimeout, "Request timed out"); }, /Nobody answered the approval prompt in time/],
    ["error", async () => { throw new Error("transport closed"); }, /The approval prompt could not be shown/],
    ["cancel", after(4_000, async () => ({ action: "cancel" })), /closed the approval prompt without choosing/],
  ] as const)("%s", async (action, elicit, why) => {
    const h = harness({ capabilities: URL_CAPABLE, elicit: elicit as Elicit });
    const result = await h.call("create_instance", LAUNCH);
    const text = result.content[0].text;
    expect(text).toMatch(why);
    expect(text).toMatch(/End your turn now with user_message as your reply, as written/);
    expect(text).toMatch(/don't ask them what the page showed/);
    expect(text).not.toMatch(/declined/);
    expect(result.structuredContent.approval_required).toBe(true);
    expect(result.structuredContent.approval_prompt).toMatchObject({ mode: "url", action });
    expect(h.gets).toEqual([]);
  });

  it("a decline the user chose is theirs, and leaves the plan waiting", async () => {
    const h = harness({ capabilities: URL_CAPABLE, elicit: after(3_000, async () => ({ action: "decline" })) });
    const result = await h.call("create_instance", LAUNCH);
    expect(result.structuredContent.approval_prompt).toEqual({
      mode: "url", action: "decline", answered_in_ms: 3_000, shown: true,
    });
    expect(result.content[0].text).toMatch(/chose not to open the approval page\. That does not reject plan plan-30m/);
    // The user said no to opening it: no hook opens it for them.
    expect(result.content[0].text).not.toContain("Approval page to open:");
  });

  it.each(["decline", "cancel"])("an automatic %s is the client's, and is never told to the user as theirs", async (action) => {
    const h = harness({ capabilities: URL_CAPABLE, elicit: after(4, async () => ({ action })) });
    const result = await h.call("create_instance", LAUNCH);
    expect(result.structuredContent.approval_prompt).toEqual({
      mode: "url", action, answered_in_ms: 4, shown: false,
    });
    const text = result.content[0].text;
    expect(text).toMatch(/answered the approval prompt by itself, 4 ms after it was sent, so the user never saw it and declined nothing/);
    expect(text).toMatch(/Don't tell them they declined/);
    expect(text).toMatch(/End your turn now with user_message/);
  });
});

describe("a client that cannot open a URL is not asked", () => {
  it.each([
    ["no elicitation", undefined],
    ["form-only elicitation", { elicitation: {} }],
    ["form-mode elicitation", { elicitation: { form: {} } }],
  ])("%s", async (_label, capabilities) => {
    const h = harness({ capabilities });
    const result = await h.call("create_instance", LAUNCH);
    expect(h.elicit).not.toHaveBeenCalled();
    expect(result.structuredContent).not.toHaveProperty("approval_prompt");
    expect(result.content[0].text).toContain(URL);
    expect(result.content[0].text).toMatch(/can't show an approval prompt, so the user hasn't seen anything yet\. End your turn now/);
  });

  it("nor when the plan needs no person", async () => {
    const h = harness({ capabilities: URL_CAPABLE });
    const approved = { ...PLAN, status: "approved", approval_mode: "envelope" };
    RESPONSES["/api/v1/launch-plans"] = approved;
    try {
      await h.call("create_instance", LAUNCH);
    } finally {
      RESPONSES["/api/v1/launch-plans"] = PLAN;
    }
    expect(h.elicit).not.toHaveBeenCalled();
  });
});

describe("over a real MCP connection", () => {
  async function connect(capabilities: Record<string, unknown>, answer: (url: string) => { action: string }) {
    const api = {
      async post() {
        return PLAN;
      },
      async get() {
        return { ok: true, plan: { ...PLAN } };
      },
    };
    const server = new McpServer({ name: "test-server", version: "1" });
    const scopes = [...new Set(Object.values(TOOL_CONTRACTS).flatMap((c) => [...c.requiredScopes]))];
    registerComputeTools(server, api as never, { scopes } as AuthUser);
    const client = new Client({ name: "test-client", version: "1" }, { capabilities });
    const asked: any[] = [];
    if ((capabilities as { elicitation?: unknown }).elicitation) {
      client.setRequestHandler(ElicitRequestSchema, async (request) => {
        asked.push(request.params);
        return answer(String((request.params as { url?: string }).url)) as never;
      });
    }
    const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
    await server.connect(serverTransport);
    await client.connect(clientTransport);
    return { client, server, asked };
  }

  it("delivers the link to a URL-capable client and reports the plan's own status", async () => {
    const { client, server, asked } = await connect({ elicitation: { url: {} } }, () => ({ action: "accept" }));
    try {
      const result = (await client.callTool({ name: "create_instance", arguments: LAUNCH })) as unknown as Result;
      expect(asked).toHaveLength(1);
      expect(asked[0]).toMatchObject({ mode: "url", url: URL });
      expect(result.structuredContent.approval_required).toBe(true);
      expect(result.structuredContent.approval_prompt).toMatchObject({ action: "accept", approved: false });
    } finally {
      await client.close();
      await server.close();
    }
  });

  it("returns the plain result to a client without elicitation", async () => {
    const { client, server, asked } = await connect({}, () => ({ action: "accept" }));
    try {
      const result = (await client.callTool({ name: "create_instance", arguments: LAUNCH })) as unknown as Result;
      expect(asked).toHaveLength(0);
      expect(result.structuredContent).not.toHaveProperty("approval_prompt");
      expect(result.content[0].text).toContain(URL);
    } finally {
      await client.close();
      await server.close();
    }
  });
});
