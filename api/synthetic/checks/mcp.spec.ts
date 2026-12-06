/**
 * mcp — the MCP endpoint answers an agent the way it answers a person.
 *
 * Uses the account's own Quick Connect key (Settings → MCP), the path a
 * customer takes to wire up an agent. Then the protocol handshake, the tool
 * list, and two read-only tool calls whose answers must agree with the REST
 * API: the GPUs on offer and the wallet balance. No tool that acts is called.
 */
import { test, expect, json, excerpt, mask } from "../lib/api";
import { settings } from "../lib/env";
import type { APIRequestContext } from "@playwright/test";
import { expectNone } from "../lib/problems";

type Rpc = { result?: Record<string, unknown>; error?: { code: number; message: string } };

/** A JSON-RPC answer from either a JSON body or a single-message event stream. */
function parseRpc(text: string): Rpc {
  const trimmed = text.trim();
  if (trimmed.startsWith("{")) return JSON.parse(trimmed) as Rpc;
  const data = trimmed
    .split(/\r?\n/)
    .filter((line) => line.startsWith("data:"))
    .map((line) => line.slice(5).trim())
    .filter(Boolean);
  if (!data.length) throw new Error(`no JSON-RPC message in the response: ${excerpt(text)}`);
  return JSON.parse(data[data.length - 1]) as Rpc;
}

class McpClient {
  private sessionId = "";
  private id = 0;
  constructor(
    private readonly http: APIRequestContext,
    private readonly key: string,
  ) {}

  private headers(): Record<string, string> {
    return {
      Authorization: `Bearer ${this.key}`,
      Accept: "application/json, text/event-stream",
      "Content-Type": "application/json",
      ...(this.sessionId ? { "Mcp-Session-Id": this.sessionId } : {}),
    };
  }

  async call(method: string, params: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    const res = await this.http.post(settings.mcpUrl, {
      headers: this.headers(),
      data: { jsonrpc: "2.0", id: ++this.id, method, params },
    });
    const text = await res.text();
    expect(res.status(), `MCP ${method} answered ${res.status()}: ${excerpt(text)}`).toBe(200);
    this.sessionId = res.headers()["mcp-session-id"] || this.sessionId;
    const rpc = parseRpc(text);
    expect(rpc.error, `MCP ${method} returned an error: ${JSON.stringify(rpc.error)}`).toBeUndefined();
    return rpc.result ?? {};
  }

  async notify(method: string): Promise<void> {
    const res = await this.http.post(settings.mcpUrl, { headers: this.headers(), data: { jsonrpc: "2.0", method } });
    expect([200, 202, 204], `MCP ${method} notification answered ${res.status()}`).toContain(res.status());
  }

  async tool(name: string, args: Record<string, unknown> = {}): Promise<string> {
    const result = (await this.call("tools/call", { name, arguments: args })) as {
      content?: Array<{ type: string; text?: string }>;
      isError?: boolean;
    };
    const text = (result.content ?? []).map((c) => c.text ?? "").join("\n");
    expect(result.isError, `${name} reported an error: ${excerpt(text)}`).not.toBe(true);
    expect(text.trim().length, `${name} returned no content`).toBeGreaterThan(0);
    return text;
  }
}

test("a stranger is told how to authenticate, not shown an error", async ({ playwright }) => {
  const http = await playwright.request.newContext();
  const res = await http.post(settings.mcpUrl, {
    headers: { Accept: "application/json, text/event-stream", "Content-Type": "application/json" },
    data: { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
  });
  expect(res.status(), "an unauthenticated MCP call").toBe(401);
  expect(res.headers()["www-authenticate"] ?? "", "no OAuth discovery pointer").toContain("resource_metadata=");
  const metadata = await http.get(new URL("/.well-known/oauth-protected-resource", settings.mcpUrl).toString());
  expect(metadata.status(), "protected-resource metadata").toBe(200);
  await http.dispose();
});

test("an agent with the account's key lists tools and reads the same facts as the API", async ({ session, playwright }) => {
  const quick = await json<{ access_token: string | null; mcp_url: string }>(await session.api.get("/api/mcp/quick-connect"));
  expect(quick.access_token, "Quick Connect handed out no key").toBeTruthy();
  mask(quick.access_token);
  expect(quick.mcp_url, "Quick Connect points agents at a different endpoint").toBe(settings.mcpUrl);

  const http = await playwright.request.newContext();
  try {
    const mcp = new McpClient(http, quick.access_token!);
    const init = (await mcp.call("initialize", {
      protocolVersion: "2025-06-18",
      capabilities: {},
      clientInfo: { name: "xcelsior-synthetic-monitor", version: "1.0.0" },
    })) as { serverInfo?: { name?: string }; protocolVersion?: string };
    expect(init.serverInfo?.name, "initialize named no server").toBeTruthy();
    await mcp.notify("notifications/initialized");

    const { tools } = (await mcp.call("tools/list")) as { tools: Array<{ name: string }> };
    const names = new Set(tools.map((t) => t.name));
    expect(tools.length, "suspiciously few tools listed").toBeGreaterThanOrEqual(40);
    for (const name of ["list_available_gpus", "get_wallet_balance", "create_instance"]) {
      expect(names.has(name), `tool ${name} is missing`).toBe(true);
    }

    const inventory = await json<{ gpus: Array<{ gpu_model: string; count_available: number }> }>(
      await session.anon.get("/api/v2/gpu/available"),
    );
    const gpusText = await mcp.tool("list_available_gpus");
    const offered = inventory.gpus.filter((g) => g.count_available > 0).map((g) => g.gpu_model);
    const missing = offered.filter((model) => !gpusText.includes(model));
    expectNone(missing, "GPUs the API offers that the MCP tool does not");

    const { wallet } = await json<{ wallet: { balance_micros: number } }>(
      await session.api.get(`/api/billing/wallet/${session.customerId}`),
    );
    const balanceText = await mcp.tool("get_wallet_balance");
    const dollars = (wallet.balance_micros / 1_000_000).toFixed(2);
    expect(
      balanceText.includes(dollars) || balanceText.includes(String(wallet.balance_micros)),
      `the MCP balance disagrees with the API's ${dollars}: ${excerpt(balanceText)}`,
    ).toBe(true);
  } finally {
    await http.dispose();
  }
});
