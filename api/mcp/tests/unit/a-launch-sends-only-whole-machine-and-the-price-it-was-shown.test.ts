import { describe, expect, it } from "vitest";
import { z } from "zod";
import { registerComputeTools } from "../../src/tools/compute.js";
import { registerDiscoveryTools } from "../../src/tools/discovery.js";
import type { AuthUser } from "../../src/auth/bearer.js";

function harness() {
  type Handler = (args: Record<string, unknown>) => Promise<unknown>;
  const tools = new Map<string, { schema: z.ZodObject<z.ZodRawShape>; handler: Handler }>();
  const calls: unknown[] = [];
  const server = {
    registerTool(name: string, config: { inputSchema: z.ZodObject<z.ZodRawShape> }, handler: Handler) {
      tools.set(name, { schema: config.inputSchema, handler });
    },
  };
  const client = {
    async get(path: string, query: unknown) { calls.push({ path, query }); return { ok: true }; },
    async post(path: string, body: unknown) { calls.push({ path, body }); return { ok: true, plan_id: "plan-rate" }; },
  };
  const user = { scopes: ["gpu:read", "instances:write"] } as AuthUser;
  registerComputeTools(server as never, client as never, user);
  registerDiscoveryTools(server as never, client as never, user);
  const call = async (name: string, input: Record<string, unknown>) => {
    const tool = tools.get(name)!;
    return tool.handler(tool.schema.parse(input));
  };
  return { calls, call, tools };
}

const body = (calls: unknown[]) => (calls[0] as { body: Record<string, unknown> }).body;

describe("a launch is priced at its GPU type's rate today", () => {
  it("there is no tier tool to call", () => {
    expect(harness().tools.has("list_tiers")).toBe(false);
  });

  it("forwards whole_machine and the rate the user was shown into the preview", async () => {
    const h = harness();
    await h.call("create_instance", { name: "whole", gpu_model: "RTX 4090", num_gpus: 4, max_minutes: 30, whole_machine: true, max_rate_micros: 550_000 });
    expect(h.calls).toEqual([expect.objectContaining({ path: "/api/v1/launch-plans", body: expect.objectContaining({ whole_machine: true, max_rate_micros: 550_000, num_gpus: 4 }) })]);
    expect(body(h.calls)).not.toHaveProperty("price_id");
  });

  it("refuses a rate that is not a positive whole number of micros", async () => {
    const h = harness();
    for (const max_rate_micros of [0, -1, 1.5, "550000"]) {
      await expect(h.call("create_instance", { name: "bad", gpu_model: "RTX 4090", max_minutes: 30, max_rate_micros })).rejects.toThrow();
    }
    expect(h.calls).toEqual([]);
  });

  it("sends no service tier, exclusivity add-on or queue bid, even when asked", async () => {
    const h = harness();
    await h.call("create_instance", { name: "old-fields", gpu_model: "RTX 4090", max_minutes: 30, tier: "premium", service_tier_price_id: "price_premium", exclusive_gpu: true, gpu_exclusive_price_id: "price_exclusive", queue_bid_units: 20, queue_bid_price_id: "price_bid", priority: 999 });
    const sent = body(h.calls);
    for (const field of ["tier", "service_tier_price_id", "exclusive_gpu", "gpu_exclusive_price_id", "queue_bid_units", "queue_bid_price_id", "priority"]) {
      expect(sent).not.toHaveProperty(field);
    }
  });
});
