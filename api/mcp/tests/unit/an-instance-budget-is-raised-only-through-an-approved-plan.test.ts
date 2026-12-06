/**
 * An instance's spending limit is read freely and raised only through a plan.
 *
 * `get_instance_budget` reads `GET /api/v1/instances/{job_id}/spend-cap`.
 * `extend_instance_budget` follows create_instance's shape: without an approved
 * plan_id it prepares one (`POST .../spend-cap/extend`) and changes nothing;
 * with one it executes that plan (`POST /api/v1/launch-plans/{id}/execute`).
 * Raising a limit authorizes more spend, so an amount is required, exactly one
 * kind of it, and the preview says what the user must hear before approving.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";
import { registerBudgetTools } from "../../src/tools/budget.js";
import { ApiError } from "../../src/client/errors.js";
import { loadConfig } from "../../src/config.js";
import type { AuthUser } from "../../src/auth/bearer.js";

type Result = {
  content: { text: string }[];
  structuredContent: Record<string, any>;
  isError?: boolean;
};
type Handler = (args: Record<string, unknown>) => Promise<Result>;
type Call = { method: "get" | "post"; path: string; body?: any };

const SITE = loadConfig().siteUrl;

const STATUS = {
  ok: true,
  job_id: "job-1",
  capped: true,
  launch_cap_micros: 13_334,
  extensions_micros: 0,
  cap_micros: 13_334,
  spent_micros: 6_000,
  remaining_micros: 7_334,
  hourly_burn_micros: 80_000,
  remaining_seconds: 330,
  stop_margin_seconds: 60,
  running: true,
  stopped_at_cap: false,
};

const EXTEND_PREVIEW = {
  ok: true,
  applied: false,
  preview: true,
  plan_id: "plan-ext",
  status: "quoted",
  approval_mode: "human",
  approval_url: "/dashboard/launch-plans/plan-ext",
  expires_at: "2026-12-06T16:20:00Z",
  add_micros: 40_000,
  add_minutes_estimate: 30,
  next_action: "approve",
};

const EXECUTED = {
  ok: true,
  applied: true,
  plan_id: "plan-ext",
  job_id: "job-1",
  add_micros: 40_000,
  spend_cap: { ...STATUS, extensions_micros: 40_000, cap_micros: 53_334, remaining_micros: 47_334, remaining_seconds: 2_130 },
  idempotent: false,
};

function harness(opts: { scopes?: string[]; post?: (path: string, body: unknown) => unknown; status?: unknown } = {}) {
  const tools = new Map<string, { schema: z.ZodObject<z.ZodRawShape>; handler: Handler }>();
  const calls: Call[] = [];
  const server = {
    registerTool(name: string, config: { inputSchema: z.ZodObject<z.ZodRawShape> }, handler: Handler) {
      tools.set(name, { schema: config.inputSchema, handler });
    },
  };
  const client = {
    async get(path: string) {
      calls.push({ method: "get", path });
      return opts.status ?? STATUS;
    },
    async post(path: string, body: unknown) {
      calls.push({ method: "post", path, body });
      if (opts.post) return opts.post(path, body);
      return path.endsWith("/execute") ? EXECUTED : EXTEND_PREVIEW;
    },
  };
  registerBudgetTools(
    server as never,
    client as never,
    { scopes: opts.scopes ?? ["instances:read", "instances:write"] } as AuthUser,
  );
  const call = (name: string, input: Record<string, unknown>) => {
    const tool = tools.get(name)!;
    return tool.handler(tool.schema.parse(input));
  };
  return { call, calls };
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(new Date("2026-12-06T16:05:00Z"));
});
afterEach(() => {
  vi.useRealTimers();
});

describe("get_instance_budget", () => {
  it("reads the instance's spend-cap and nothing else", async () => {
    const h = harness();
    const result = await h.call("get_instance_budget", { job_id: "job-1" });
    expect(h.calls).toEqual([{ method: "get", path: "/api/v1/instances/job-1/spend-cap" }]);
    expect(result.isError).toBeUndefined();
    expect(result.structuredContent).toMatchObject({ capped: true, cap_micros: 13_334 });
  });

  it("says the limit, what is spent and left, and how long that lasts", async () => {
    const text = (await harness().call("get_instance_budget", { job_id: "job-1" })).content[0].text;
    expect(text).toContain("CA$0.0133");
    expect(text).toContain("CA$0.006 spent");
    expect(text).toContain("CA$0.00733 left");
    expect(text).toContain("about 6 minutes at CA$0.08/hr");
    expect(text).toMatch(/stops itself about 60 seconds before the limit/);
  });

  it("says plainly when an instance has no limit", async () => {
    const h = harness({
      status: { ok: true, job_id: "job-2", capped: false, cap_micros: null, spent_micros: 250_000, remaining_micros: null },
    });
    const text = (await h.call("get_instance_budget", { job_id: "job-2" })).content[0].text;
    expect(text).toMatch(/no spending limit/);
    expect(text).toContain("CA$0.25");
  });

  it("is refused to a credential without instances:read, before any call", async () => {
    const h = harness({ scopes: ["gpu:read"] });
    const result = await h.call("get_instance_budget", { job_id: "job-1" });
    expect(h.calls).toEqual([]);
    expect(result.structuredContent.error).toBe("insufficient_scope");
  });
});

describe("extend_instance_budget preview", () => {
  it("is refused without an amount, before any call", async () => {
    const h = harness();
    const result = await h.call("extend_instance_budget", { job_id: "job-1" });
    expect(h.calls).toEqual([]);
    expect(result.isError).toBe(true);
    expect(result.structuredContent.error).toBe("extension_amount_required");
    expect(result.content[0].text).toMatch(/add_minutes/);
  });

  it("is refused with both a time and a money amount", async () => {
    const h = harness();
    const result = await h.call("extend_instance_budget", { job_id: "job-1", add_minutes: 30, add_spend_cad: 1 });
    expect(h.calls).toEqual([]);
    expect(result.structuredContent.error).toBe("extension_amount_conflict");
  });

  it("posts add_minutes to the extend route", async () => {
    const h = harness();
    await h.call("extend_instance_budget", { job_id: "job-1", add_minutes: 30 });
    expect(h.calls).toEqual([
      { method: "post", path: "/api/v1/instances/job-1/spend-cap/extend", body: { add_minutes: 30 } },
    ]);
  });

  it("posts add_spend_cad as integer add_micros", async () => {
    const h = harness();
    await h.call("extend_instance_budget", { job_id: "job-1", add_spend_cad: 0.04 });
    expect(h.calls).toEqual([
      { method: "post", path: "/api/v1/instances/job-1/spend-cap/extend", body: { add_micros: 40_000 } },
    ]);
  });

  it("needs approval, links absolutely, and states the amount, time and expiry", async () => {
    const result = await harness().call("extend_instance_budget", { job_id: "job-1", add_spend_cad: 0.04 });
    const out = result.structuredContent;
    expect(out.approval_required).toBe(true);
    expect(out.approval_url).toBe(`${SITE}/dashboard/launch-plans/plan-ext`);
    const text = result.content[0].text;
    expect(text).toContain("CA$0.04");
    expect(text).toContain("about 30 minutes");
    expect(text).toContain("2026-12-06 16:20 UTC");
    expect(text).toMatch(/approval expires/i);
    expect(text).toContain(`${SITE}/dashboard/launch-plans/plan-ext`);
    expect(text).toMatch(/Tell the user/);
    expect(text).toContain("get_mcp_action_status");
    expect(text).toContain("confirm:true and plan_id plan-ext");
  });

  it("previews even when confirm:true is sent without a plan_id", async () => {
    const h = harness();
    await h.call("extend_instance_budget", { job_id: "job-1", add_minutes: 30, confirm: true });
    expect(h.calls.map((c) => c.path)).toEqual(["/api/v1/instances/job-1/spend-cap/extend"]);
  });

  it("says there is nothing to raise on an instance with no limit", async () => {
    const h = harness({
      post: () => {
        throw new ApiError("conflict", 409, undefined, {
          status: 409,
          code: "instance_not_capped",
          detail: "the instance has no spending limit",
        });
      },
    });
    const result = await h.call("extend_instance_budget", { job_id: "job-1", add_minutes: 30 });
    expect(result.isError).toBe(true);
    expect(result.structuredContent).toMatchObject({ code: "instance_not_capped", status: 409 });
    expect(result.content[0].text).toMatch(/no spending limit/);
  });

  it("is refused to a credential without instances:write, before any call", async () => {
    const h = harness({ scopes: ["instances:read"] });
    const result = await h.call("extend_instance_budget", { job_id: "job-1", add_minutes: 30 });
    expect(h.calls).toEqual([]);
    expect(result.structuredContent.error).toBe("insufficient_scope");
  });
});

describe("extend_instance_budget execute", () => {
  it("executes the approved plan through the launch-plan route, not the extend route", async () => {
    const h = harness();
    const result = await h.call("extend_instance_budget", {
      job_id: "job-1",
      confirm: true,
      plan_id: "plan-ext",
    });
    expect(h.calls).toEqual([
      { method: "post", path: "/api/v1/launch-plans/plan-ext/execute", body: { confirm: true } },
    ]);
    expect(result.isError).toBeUndefined();
    expect(result.structuredContent).toMatchObject({ applied: true, job_id: "job-1" });
    expect(result.content[0].text).toContain("raised by CA$0.04");
    expect(result.content[0].text).toContain("CA$0.0533");
  });

  it("sends no amount on execute, where the approved plan already holds it", async () => {
    const h = harness();
    await h.call("extend_instance_budget", { job_id: "job-1", add_minutes: 30, confirm: true, plan_id: "plan-ext" });
    expect(h.calls).toHaveLength(1);
    expect(h.calls[0].body).toEqual({ confirm: true });
  });

  it("passes on the server's refusal of an unapproved plan", async () => {
    const h = harness({
      post: () => {
        throw new ApiError("conflict", 409, undefined, {
          status: 409,
          code: "plan_not_approved",
          detail: "plan must be approved before execute",
        });
      },
    });
    const result = await h.call("extend_instance_budget", { job_id: "job-1", confirm: true, plan_id: "plan-ext" });
    expect(result.isError).toBe(true);
    expect(result.structuredContent).toMatchObject({ code: "plan_not_approved", plan_id: "plan-ext" });
  });
});
