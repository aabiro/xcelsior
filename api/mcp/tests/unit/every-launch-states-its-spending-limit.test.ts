/**
 * Every launch carries a spending limit, and the preview says it out loud.
 *
 * An agent told a user "10-minute GPU smoke test, CA$0.0133" while the plan it
 * prepared authorized an hour (CA$0.08), and nothing stopped the instance at
 * ten minutes. The result it read said `approval_required: false` beside
 * `approval_mode: "human"`, carried no price and no expiry, and linked to a
 * relative path. Now a preview without a limit is refused before anything is
 * sent, the limit reaches the API in the fields the server enforces, and the
 * text states the limit, the time it buys, that the instance stops itself,
 * when the approval expires, and a link that opens.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";
import { registerComputeTools } from "../../src/tools/compute.js";
import { loadConfig } from "../../src/config.js";
import { formatCad } from "../../src/lib/spend-cap.js";
import type { AuthUser } from "../../src/auth/bearer.js";

type Result = {
  content: { text: string }[];
  structuredContent: Record<string, any>;
  isError?: boolean;
};
type Handler = (args: Record<string, unknown>) => Promise<Result>;

const NOW = "2026-12-06T16:05:00Z";
const EXPIRES = "2026-12-06T16:20:00Z";
const SITE = loadConfig().siteUrl;

/** The preview the server returns for a ten-minute limit at CA$0.08/hr. */
const PLAN = {
  ok: true,
  plan_id: "plan-10m",
  status: "quoted",
  approval_mode: "human",
  expires_at: EXPIRES,
  approval_url: "/dashboard/launch-plans/plan-10m",
  estimate: { hourly_burn_micros: 80_000, estimate_micros: 13_334, currency: "CAD" },
  spend_cap: {
    max_spend_micros: 13_334,
    hourly_burn_micros: 80_000,
    runway_minutes: 10,
    stop_margin_seconds: 60,
  },
  next_action: "approve",
};

function harness(plan: Record<string, unknown> = PLAN) {
  const tools = new Map<string, { schema: z.ZodObject<z.ZodRawShape>; handler: Handler }>();
  const posts: { path: string; body: any }[] = [];
  const server = {
    registerTool(name: string, config: { inputSchema: z.ZodObject<z.ZodRawShape> }, handler: Handler) {
      tools.set(name, { schema: config.inputSchema, handler });
    },
  };
  const client = {
    async get() {
      throw new Error("create_instance should not read anything");
    },
    async post(path: string, body: unknown) {
      posts.push({ path, body });
      if (path.endsWith("/execute")) {
        return { ok: true, job: { job_id: "job-1" }, plan: { plan_id: "plan-10m", spend_cap: PLAN.spend_cap }, idempotent: false };
      }
      return plan;
    },
  };
  registerComputeTools(server as never, client as never, { scopes: ["instances:write"] } as AuthUser);
  const call = (input: Record<string, unknown>) => {
    const tool = tools.get("create_instance")!;
    return tool.handler(tool.schema.parse(input));
  };
  return { call, posts };
}

const SPEC = { name: "smoke-test", gpu_model: "RTX 4090", num_gpus: 1 };

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(new Date(NOW));
});
afterEach(() => {
  vi.useRealTimers();
});

describe("a launch preview without a spending limit", () => {
  it("is refused without calling the API", async () => {
    const h = harness();
    const result = await h.call({ ...SPEC });
    expect(h.posts).toEqual([]);
    expect(result.isError).toBe(true);
    expect(result.structuredContent).toMatchObject({ ok: false, error: "spend_limit_required" });
    expect(result.content[0].text).toMatch(/max_minutes/);
    expect(result.content[0].text).toMatch(/max_spend_cad/);
    expect(result.content[0].text).toMatch(/tell the user/i);
  });

  it("is refused for confirm:true without a plan_id too, since that also prepares a plan", async () => {
    const h = harness();
    const result = await h.call({ ...SPEC, confirm: true });
    expect(h.posts).toEqual([]);
    expect(result.structuredContent.error).toBe("spend_limit_required");
  });

  it("is refused when both a time and a money limit are given", async () => {
    const h = harness();
    const result = await h.call({ ...SPEC, max_minutes: 10, max_spend_cad: 0.5 });
    expect(h.posts).toEqual([]);
    expect(result.isError).toBe(true);
    expect(result.structuredContent.error).toBe("spend_limit_conflict");
  });
});

describe("the limit reaches the API in the fields the server enforces", () => {
  it("sends max_minutes as max_runtime_minutes", async () => {
    const h = harness();
    await h.call({ ...SPEC, max_minutes: 10 });
    expect(h.posts.map((p) => p.path)).toEqual(["/api/v1/launch-plans"]);
    expect(h.posts[0].body).toMatchObject({ ...SPEC, max_runtime_minutes: 10 });
    expect(h.posts[0].body).not.toHaveProperty("max_minutes");
    expect(h.posts[0].body).not.toHaveProperty("max_spend_micros");
  });

  it("sends max_spend_cad as integer micros in max_spend_micros", async () => {
    const h = harness();
    await h.call({ ...SPEC, max_spend_cad: 0.0133 });
    expect(h.posts[0].body).toMatchObject({ max_spend_micros: 13_300 });
    expect(Number.isInteger(h.posts[0].body.max_spend_micros)).toBe(true);
    expect(h.posts[0].body).not.toHaveProperty("max_spend_cad");
    expect(h.posts[0].body).not.toHaveProperty("max_runtime_minutes");
  });

  it("sends no limit on execute, where the approved plan already holds it", async () => {
    const h = harness();
    const result = await h.call({ ...SPEC, confirm: true, plan_id: "plan-10m", max_minutes: 10 });
    expect(h.posts).toEqual([{ path: "/api/v1/launch-plans/plan-10m/execute", body: { confirm: true } }]);
    expect(result.isError).toBeUndefined();
    expect(result.content[0].text).toContain("CA$0.0133");
  });

  it("does not ask for a limit on execute", async () => {
    const h = harness();
    const result = await h.call({ confirm: true, plan_id: "plan-10m", name: "smoke-test" });
    expect(h.posts.map((p) => p.path)).toEqual(["/api/v1/launch-plans/plan-10m/execute"]);
    expect(result.isError).toBeUndefined();
  });
});

describe("a plan that needs a person", () => {
  it("reports approval_required true, whatever confirm was", async () => {
    for (const confirm of [false, true]) {
      const h = harness();
      const result = await h.call({ ...SPEC, max_minutes: 10, confirm });
      expect(result.structuredContent.approval_required, `confirm:${confirm}`).toBe(true);
      expect(result.structuredContent.approval_mode).toBe("human");
    }
  });

  it("links to the approval page by an absolute URL", async () => {
    const h = harness();
    const result = await h.call({ ...SPEC, max_minutes: 10 });
    expect(result.structuredContent.approval_url).toBe(`${SITE}/dashboard/launch-plans/plan-10m`);
    expect(result.structuredContent.approval_url).toMatch(/^https?:\/\//);
  });

  it("states the limit, the time it buys, that it stops itself, the expiry and the link", async () => {
    const h = harness();
    const text = (await h.call({ ...SPEC, max_minutes: 10 })).content[0].text;
    expect(text).toContain("CA$0.0133");
    expect(text).toContain("about 10 minutes at CA$0.08/hr");
    expect(text).toMatch(/stops itself/);
    expect(text).toContain("2026-12-06 16:20 UTC");
    expect(text).toContain("in about 15 minutes");
    expect(text).toMatch(/approval expires/i);
    expect(text).toContain(`${SITE}/dashboard/launch-plans/plan-10m`);
    expect(text).toMatch(/Tell the user/);
    expect(text).toContain("get_mcp_action_status");
  });

  it("puts the same facts in the structured result", async () => {
    const h = harness();
    const out = (await h.call({ ...SPEC, max_minutes: 10 })).structuredContent;
    expect(out.spending_limit).toEqual({
      amount: "CA$0.0133",
      max_spend_micros: 13_334,
      approx_minutes: 10,
      hourly_rate: "CA$0.08/hr",
      stops_itself_at_limit: true,
    });
    expect(out.expires_at).toBe(EXPIRES);
    expect(out.message).toBe((await harness().call({ ...SPEC, max_minutes: 10 })).content[0].text);
  });
});

describe("a plan no person needs to approve", () => {
  it("reports approval_required false and no link", async () => {
    const h = harness({ ...PLAN, approval_mode: "standing_policy", approval_url: null });
    const result = await h.call({ ...SPEC, max_minutes: 10 });
    expect(result.structuredContent.approval_required).toBe(false);
    expect(result.structuredContent.approval_url).toBeNull();
    expect(result.content[0].text).toMatch(/No person needs to approve/);
  });

  it("keeps an approved plan's state", async () => {
    const h = harness({ ...PLAN, status: "approved" });
    const result = await h.call({ ...SPEC, max_minutes: 10 });
    expect(result.structuredContent.approval_required).toBe(false);
  });
});

describe("a preview the server did not cap", () => {
  it("warns rather than repeating a limit nobody enforces", async () => {
    const h = harness({ ...PLAN, spend_cap: null });
    const result = await h.call({ ...SPEC, max_minutes: 10 });
    expect(result.structuredContent.spending_limit).toBeNull();
    expect(result.content[0].text).toMatch(/did not confirm a spending limit/);
  });
});

describe("CA$ amounts", () => {
  it("keep the digits that matter for small values", () => {
    expect(formatCad(13_334)).toBe("CA$0.0133");
    expect(formatCad(80_000)).toBe("CA$0.08");
    expect(formatCad(500_000)).toBe("CA$0.50");
    expect(formatCad(40)).toBe("CA$0.00004");
    expect(formatCad(0)).toBe("CA$0.00");
    expect(formatCad(1_234_567_000)).toBe("CA$1,234.57");
  });
});
