/**
 * Every launch path carries a spending limit, and its preview says so.
 *
 * `create_instance` stopped accepting a launch without a limit, and the four
 * other tools that launch instances kept preparing plans without one:
 * `run_training_job`, `schedule_under_budget`, `create_image_sweep` (up to
 * sixty-four instances) and `run_pipeline`. Each now refuses a preview without
 * exactly one limit before anything is sent, sends it in the fields the server
 * enforces, reports `approval_required` from the plan's state, and states the
 * limit, the time it buys, that the instance stops itself, the expiry and an
 * absolute link.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";
import { registerWorkflowTools } from "../../src/tools/workflows.js";
import { registerSweepTools } from "../../src/tools/sweeps.js";
import { registerComputeTools } from "../../src/tools/compute.js";
import { TOOL_CONTRACTS } from "../../src/tools/contracts.js";
import { loadConfig } from "../../src/config.js";
import { GPU_TIME_ONLY } from "../../src/lib/launch-preview.js";
import type { AuthUser } from "../../src/auth/bearer.js";

type Result = { content: { text: string }[]; structuredContent: Record<string, any>; isError?: boolean };
type Handler = (args: Record<string, unknown>) => Promise<Result>;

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

const SWEEP = {
  ok: true,
  preview: true,
  plan_id: "sweep-plan",
  members: 3,
  estimate_cad: 0.6,
  estimate_micros: 600_000,
  spend_cap: {
    max_spend_micros: 200_000,
    hourly_burn_micros: 400_000,
    runway_minutes: 30,
    stop_margin_seconds: 60,
    members: 3,
    total_max_spend_micros: 600_000,
  },
  approval_url: "/dashboard/launch-plans/sweep-plan",
  approval_state: "quoted",
  expires_at: EXPIRES,
};

const PIPELINE = {
  ok: true,
  preview: true,
  plan_id: "pipe-plan",
  approval_state: "quoted",
  stages: [
    {
      index: 0, name: "train", action_type: "create_instance", on_failure: "halt", max_attempts: 1,
      estimate_micros: 200_000,
      spend_cap: { max_spend_micros: 200_000, hourly_burn_micros: 400_000, runway_minutes: 30, stop_margin_seconds: 60 },
    },
    { index: 1, name: "serve", action_type: "create_serverless_endpoint", on_failure: "halt", max_attempts: 1, estimate_micros: 250 },
  ],
  approved_max_micros: 200_250,
  currency: "CAD",
  approval_url: "/dashboard/launch-plans/pipe-plan",
  expires_at: EXPIRES,
};

const MARKET: Record<string, unknown> = {
  "/api/v2/gpu/available": { gpus: [{ gpu_model: "RTX 3060", price_per_hour_cad: 0.5, count_available: 1 }] },
  "/api/v2/marketplace/spot-prices": { spot_prices: [{ gpu_model: "RTX 3060", rate_cad: 0.4 }] },
};

function harness(responses: Record<string, unknown> = {}) {
  const tools = new Map<string, { schema: z.ZodObject<z.ZodRawShape>; handler: Handler }>();
  const posts: { path: string; body: any }[] = [];
  const gets: string[] = [];
  const server = {
    registerTool(name: string, config: { inputSchema: z.ZodObject<z.ZodRawShape> }, handler: Handler) {
      tools.set(name, { schema: config.inputSchema, handler });
    },
  };
  const client = {
    async get(path: string) {
      gets.push(path);
      if (path in MARKET) return MARKET[path];
      throw new Error(`unexpected GET ${path}`);
    },
    async post(path: string, body: unknown) {
      posts.push({ path, body });
      if (path in responses) return responses[path];
      if (path === "/api/v1/launch-plans") return PLAN;
      if (path === "/api/v1/image-sweeps") return SWEEP;
      if (path === "/api/v1/pipelines") return PIPELINE;
      throw new Error(`unexpected POST ${path}`);
    },
  };
  const scopes = [...new Set(Object.values(TOOL_CONTRACTS).flatMap((c) => [...c.requiredScopes]))];
  const user = { scopes } as AuthUser;
  registerWorkflowTools(server as never, client as never, user);
  registerSweepTools(server as never, client as never, user);
  registerComputeTools(server as never, client as never, user);
  const call = (tool: string, input: Record<string, unknown>) => {
    const entry = tools.get(tool)!;
    return entry.handler(entry.schema.parse(input));
  };
  return { call, posts, gets };
}

const TRAIN = { name: "t", gpu_model: "RTX 3060", git_repo: "https://example.com/r.git" };
const BUDGET = { name: "b", max_hourly_cad: 1 };
const IMAGE_SWEEP = { image_id: "img-1", count: 3, gpu_model: "RTX 3060" };

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(new Date(NOW));
});
afterEach(() => {
  vi.useRealTimers();
});

describe.each([
  ["run_training_job", TRAIN],
  ["schedule_under_budget", BUDGET],
  ["create_image_sweep", IMAGE_SWEEP],
])("%s without exactly one limit", (tool, input) => {
  it("is refused before anything is sent, searched or quoted", async () => {
    const h = harness();
    const result = await h.call(tool, { ...input });
    expect(h.posts).toEqual([]);
    expect(h.gets).toEqual([]);
    expect(result.isError).toBe(true);
    expect(result.structuredContent).toMatchObject({ ok: false, error: "spend_limit_required" });
    expect(result.content[0].text).toMatch(/max_minutes/);
    expect(result.content[0].text).toMatch(/max_spend_cad/);
  });

  it("is refused for confirm:true without a plan_id, which also prepares a plan", async () => {
    const h = harness();
    const result = await h.call(tool, { ...input, confirm: true });
    expect(h.posts).toEqual([]);
    expect(result.structuredContent.error).toBe("spend_limit_required");
  });

  it("is refused when both a time and a money limit are given", async () => {
    const h = harness();
    const result = await h.call(tool, { ...input, max_minutes: 30, max_spend_cad: 0.2 });
    expect(h.posts).toEqual([]);
    expect(result.structuredContent.error).toBe("spend_limit_conflict");
  });
});

describe.each([
  ["run_training_job", TRAIN, "/api/v1/launch-plans"],
  ["schedule_under_budget", BUDGET, "/api/v1/launch-plans"],
  ["create_image_sweep", IMAGE_SWEEP, "/api/v1/image-sweeps"],
])("%s sends the limit in the fields the server enforces", (tool, input, path) => {
  it("sends max_minutes as max_runtime_minutes", async () => {
    const h = harness();
    await h.call(tool, { ...input, max_minutes: 30 });
    const post = h.posts.find((p) => p.path === path)!;
    expect(post.body).toMatchObject({ max_runtime_minutes: 30 });
    expect(post.body).not.toHaveProperty("max_minutes");
    expect(post.body).not.toHaveProperty("max_spend_micros");
  });

  it("sends max_spend_cad as integer micros", async () => {
    const h = harness();
    await h.call(tool, { ...input, max_spend_cad: 0.2 });
    const post = h.posts.find((p) => p.path === path)!;
    expect(post.body).toMatchObject({ max_spend_micros: 200_000 });
    expect(post.body).not.toHaveProperty("max_spend_cad");
    expect(post.body).not.toHaveProperty("max_runtime_minutes");
  });
});

describe.each([
  ["run_training_job", TRAIN],
  ["schedule_under_budget", BUDGET],
])("%s preview", (tool, input) => {
  it("reports approval_required from the plan, whatever confirm was", async () => {
    for (const confirm of [false, true]) {
      const result = await harness().call(tool, { ...input, max_minutes: 30, confirm });
      expect(result.structuredContent.approval_required, `confirm:${confirm}`).toBe(true);
    }
    const approved = await harness({ "/api/v1/launch-plans": { ...PLAN, status: "approved" } })
      .call(tool, { ...input, max_minutes: 30 });
    expect(approved.structuredContent.approval_required).toBe(false);
  });

  it("states the limit, the time, that it stops itself, the expiry and an absolute link", async () => {
    const result = await harness().call(tool, { ...input, max_minutes: 30 });
    const text = result.content[0].text;
    expect(text).toContain("CA$0.20");
    expect(text).toContain("about 30 minutes at CA$0.40/hr");
    expect(text).toMatch(/stops itself/);
    expect(text).toContain(GPU_TIME_ONLY);
    expect(text).toContain("2026-12-06 17:05 UTC");
    expect(text).toContain(`${SITE}/dashboard/launch-plans/plan-30m`);
    expect(text).toContain(`call ${tool} with confirm:true and plan_id plan-30m`);
    expect(result.structuredContent.approval_url).toBe(`${SITE}/dashboard/launch-plans/plan-30m`);
    expect(result.structuredContent.spending_limit).toMatchObject({ max_spend_micros: 200_000, approx_minutes: 30 });
    expect(result.structuredContent.message).toBe(text);
  });
});

describe("schedule_under_budget keeps its search result beside the preview", () => {
  it("says what it found", async () => {
    const out = (await harness().call("schedule_under_budget", { ...BUDGET, max_minutes: 30 })).structuredContent;
    expect(out).toMatchObject({ ok: true, found: true, preview: true });
    expect(out.selected.gpu_model).toBe("RTX 3060");
  });
});

describe("create_instance's preview says what the limit does not cover", () => {
  it("names volumes as billed separately", async () => {
    const text = (await harness().call("create_instance", { name: "x", max_minutes: 30 })).content[0].text;
    expect(text).toContain(GPU_TIME_ONLY);
  });
});

describe("create_image_sweep preview", () => {
  it("states the limit per instance, the total, the expiry and an absolute link", async () => {
    const result = await harness().call("create_image_sweep", { ...IMAGE_SWEEP, max_minutes: 30 });
    const text = result.content[0].text;
    expect(text).toContain("3 instances from image img-1");
    expect(text).toContain("CA$0.20 of GPU time, about 30 minutes at CA$0.40/hr per instance");
    expect(text).toContain("up to CA$0.60 for all 3 instances");
    expect(text).toMatch(/Each instance stops itself at its limit/);
    expect(text).toContain(GPU_TIME_ONLY);
    expect(text).toContain("2026-12-06 17:05 UTC");
    expect(text).toContain(`${SITE}/dashboard/launch-plans/sweep-plan`);
    expect(result.structuredContent.approval_required).toBe(true);
    expect(result.structuredContent.spending_limit).toMatchObject({
      per: "instance",
      max_spend_micros: 200_000,
      members: 3,
      total_max_spend_micros: 600_000,
      total_amount: "CA$0.60",
    });
  });

  it("reports approval_required from the plan's state", async () => {
    const result = await harness({ "/api/v1/image-sweeps": { ...SWEEP, approval_state: "approved" } })
      .call("create_image_sweep", { ...IMAGE_SWEEP, max_minutes: 30 });
    expect(result.structuredContent.approval_required).toBe(false);
  });

  it("does not ask for a limit to execute an approved plan", async () => {
    const h = harness({ "/api/v1/image-sweep-plans/sweep-plan/execute": { ok: true, sweep: { sweep_id: "s1" } } });
    const result = await h.call("create_image_sweep", { ...IMAGE_SWEEP, confirm: true, plan_id: "sweep-plan" });
    expect(h.posts.map((p) => p.path)).toEqual(["/api/v1/image-sweep-plans/sweep-plan/execute"]);
    expect(result.isError).toBeUndefined();
  });
});

describe("run_pipeline", () => {
  const train = { name: "train", action_type: "create_instance", args: { gpu_model: "RTX 3060" } };
  const serve = { name: "serve", action_type: "create_serverless_endpoint", estimate_micros: 250 };

  it("refuses a stage that launches an instance without a limit, naming it", async () => {
    const h = harness();
    const result = await h.call("run_pipeline", { stages: [train, serve] });
    expect(h.posts).toEqual([]);
    expect(result.isError).toBe(true);
    expect(result.structuredContent).toMatchObject({ error: "spend_limit_required", stage: "train" });
  });

  it("refuses a stage with two limits", async () => {
    const h = harness();
    const result = await h.call("run_pipeline", {
      stages: [{ ...train, max_minutes: 30, args: { ...train.args, max_spend_micros: 1 } }],
    });
    expect(h.posts).toEqual([]);
    expect(result.structuredContent.error).toBe("spend_limit_conflict");
  });

  it("refuses a limit on a stage that launches nothing", async () => {
    const h = harness();
    const result = await h.call("run_pipeline", {
      stages: [{ ...train, max_minutes: 30 }, { ...serve, max_minutes: 30 }],
    });
    expect(h.posts).toEqual([]);
    expect(result.structuredContent).toMatchObject({ error: "spend_limit_not_applicable", stage: "serve" });
  });

  it("sends the limit in the stage's args, in the server's fields", async () => {
    const h = harness();
    await h.call("run_pipeline", { stages: [{ ...train, max_minutes: 30 }, serve] });
    const sent = h.posts[0].body.stages;
    expect(sent[0].args).toEqual({ gpu_model: "RTX 3060", max_runtime_minutes: 30 });
    expect(sent[0]).not.toHaveProperty("max_minutes");
    expect(sent[1]).toEqual(serve);

    const cad = harness();
    await cad.call("run_pipeline", { stages: [{ ...train, max_spend_cad: 0.2 }] });
    expect(cad.posts[0].body.stages[0].args).toEqual({ gpu_model: "RTX 3060", max_spend_micros: 200_000 });
  });

  it("accepts a limit already in the args", async () => {
    const h = harness();
    const result = await h.call("run_pipeline", {
      stages: [{ ...train, args: { ...train.args, max_spend_micros: 200_000 } }],
    });
    expect(result.isError).toBeUndefined();
    expect(h.posts[0].body.stages[0].args.max_spend_micros).toBe(200_000);
  });

  it("states each instance's limit, the total, that nothing runs yet, the expiry and a link", async () => {
    const result = await harness().call("run_pipeline", { stages: [{ ...train, max_minutes: 30 }, serve] });
    const text = result.content[0].text;
    expect(text).toContain(
      'Stage 1 ("train") launches an instance with a spending limit of CA$0.20 of GPU time, ' +
        "about 30 minutes at CA$0.40/hr",
    );
    expect(text).toMatch(/stops itself/);
    expect(text).toContain("up to CA$0.20 in all");
    expect(text).toContain(GPU_TIME_ONLY);
    expect(text).toContain("2026-12-06 17:05 UTC");
    expect(text).toContain(`${SITE}/dashboard/launch-plans/pipe-plan`);
    expect(text).toMatch(/No stage starts until the user approves it/);
    expect(result.structuredContent).toMatchObject({
      status: "awaiting_approval",
      approval_required: true,
      approval_url: `${SITE}/dashboard/launch-plans/pipe-plan`,
    });
  });
});
