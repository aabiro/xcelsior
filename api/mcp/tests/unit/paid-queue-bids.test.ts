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
      tools.set(name, {schema: config.inputSchema,handler});
    },
  };
  const client = {
    async get(path: string, query: unknown) { calls.push({path,query}); return {ok:true}; },
    async post(path: string, body: unknown) { calls.push({path,body}); return {ok:true,plan_id:"plan-paid"}; },
  };
  const user = {scopes:["gpu:read","instances:write"]} as AuthUser;
  registerComputeTools(server as never,client as never,user);
  registerDiscoveryTools(server as never,client as never,user);
  const call = async (name: string, input: Record<string, unknown>) => {
    const tool = tools.get(name)!;
    return tool.handler(tool.schema.parse(input));
  };
  return {calls,call};
}

describe("paid tier contracts (queue bidding off)",()=>{
  it("lists exact Stripe prices for the requested GPU and pricing mode",async()=>{
    const h=harness();
    await h.call("list_tiers",{gpu_model:"RTX 4090",pricing_mode:"on_demand"});
    expect(h.calls).toEqual([{path:"/api/pricing/service-tiers",query:{gpu_model:"RTX 4090",mode:"on_demand"}}]);
  });

  it("forwards the paid tier and exclusivity identities into a launch preview",async()=>{
    const h=harness();
    await h.call("create_instance",{name:"paid-tier",gpu_model:"RTX 4090",max_minutes:30,tier:"premium",service_tier_price_id:"price_premium",exclusive_gpu:true,gpu_exclusive_price_id:"price_exclusive",priority:999});
    expect(h.calls).toEqual([expect.objectContaining({path:"/api/v1/launch-plans",body:expect.objectContaining({tier:"premium",gpu_exclusive_price_id:"price_exclusive"})})]);
    expect((h.calls[0] as {body:Record<string,unknown>}).body).not.toHaveProperty("priority");
  });

  it("queue bidding is not offered: bid fields are not forwarded",async()=>{
    const h=harness();
    await h.call("create_instance",{name:"no-bid",gpu_model:"RTX 4090",max_minutes:30,queue_bid_units:20,queue_bid_price_id:"price_bid"});
    const body=(h.calls[0] as {body:Record<string,unknown>}).body;
    expect(body).not.toHaveProperty("queue_bid_units");
    expect(body).not.toHaveProperty("queue_bid_price_id");
  });
});
