/**
 * `request_provider_payout` previews a withdrawal of the provider's balance.
 *
 * Provider money leaves only through the balance and its withdrawals. The
 * tool once settled one job and paid it at once (`POST
 * /api/providers/{id}/payout`, now 410 Gone) with no preview. It now reads the
 * balance and previews by default, and only `confirm:true` asks the
 * withdrawal route, which takes the whole balance and decides the holds.
 */

import { describe, expect, it } from "vitest";
import { z } from "zod";
import { registerDiagnosticTools } from "../../src/tools/diagnostics.js";
import type { AuthUser } from "../../src/auth/bearer.js";

type Handler = (args: Record<string, unknown>) => Promise<{ structuredContent: Record<string, unknown> }>;

const BALANCE = {
  ok: true,
  balance: {
    currency: "CAD",
    available_micros: 42_500_000,
    available_cad: 42.5,
    minimum_micros: 20_000_000,
    minimum_cad: 20,
    held_micros: 8_500_000,
    held_cad: 8.5,
    held_jobs: 1,
    can_withdraw: true,
    payout_method: "stripe",
    methods: {
      stripe: { ready: true, note: "" },
      wise: { ready: false, note: "Set a Wise destination to be paid by Wise." },
    },
    open_withdrawal: null,
  },
};

function harness(scopes: string[], balance: unknown = BALANCE) {
  const posts: { path: string; body: unknown }[] = [];
  const gets: string[] = [];
  const handlers = new Map<string, Handler>();
  const schemas = new Map<string, z.ZodObject<z.ZodRawShape>>();
  const server = {
    registerTool(name: string, config: { inputSchema: z.ZodObject<z.ZodRawShape> }, handler: Handler) {
      handlers.set(name, handler);
      schemas.set(name, config.inputSchema);
    },
  };
  const client = {
    async post(path: string, body?: unknown) {
      posts.push({ path, body });
      return { ok: true, withdrawal: { id: 7, status: "held" } };
    },
    async get(path: string) {
      gets.push(path);
      return balance;
    },
  };
  registerDiagnosticTools(
    server as unknown as Parameters<typeof registerDiagnosticTools>[0],
    client as unknown as Parameters<typeof registerDiagnosticTools>[1],
    { scopes } as AuthUser,
  );
  const call = async (args: Record<string, unknown>) => {
    const parsed = schemas.get("request_provider_payout")!.parse(args);
    return (await handlers.get("request_provider_payout")!(parsed as Record<string, unknown>)).structuredContent;
  };
  return { call, posts, gets, schemas };
}

describe("request_provider_payout", () => {
  it("takes no job and no amount: it withdraws the balance", () => {
    const shape = harness(["providers:write"]).schemas.get("request_provider_payout")!.shape;
    expect(Object.keys(shape).sort()).toEqual(["confirm", "method", "provider_id"]);
  });

  it("previews a withdrawal of the whole balance by default and changes nothing", async () => {
    const { call, posts, gets } = harness(["providers:write"]);
    const result = await call({ provider_id: "prov-1" });
    expect(posts, "a preview moved money").toEqual([]);
    expect(gets).toEqual(["/api/providers/prov-1/balance"]);
    expect(result).toMatchObject({
      preview: true,
      method: "stripe",
      amount_micros: 42_500_000,
      amount_cad: 42.5,
      can_withdraw: true,
      blockers: [],
    });
    expect(String(result.message)).toMatch(/Nothing has changed/);
  });

  it("names what blocks the withdrawal in the preview", async () => {
    const { call, posts } = harness(["providers:write"]);
    const result = await call({ provider_id: "prov-1", method: "wise" });
    expect(posts).toEqual([]);
    expect(result.can_withdraw).toBe(false);
    expect(result.blockers).toEqual(["Set a Wise destination to be paid by Wise."]);
  });

  it("asks the withdrawal route only with confirm:true, and never the per-job route", async () => {
    const { call, posts } = harness(["providers:write"]);
    await call({ provider_id: "prov-1", method: "stripe", confirm: true });
    expect(posts).toEqual([{ path: "/api/providers/prov-1/withdrawals", body: { method: "stripe" } }]);
    expect(posts.some((p) => p.path.endsWith("/payout"))).toBe(false);
  });

  it("refuses without providers:write before reading anything", async () => {
    const { call, posts, gets } = harness(["providers:read"]);
    const result = await call({ provider_id: "prov-1" });
    expect(posts).toEqual([]);
    expect(gets).toEqual([]);
    expect(result.code).toBe("insufficient_scope");
  });
});
