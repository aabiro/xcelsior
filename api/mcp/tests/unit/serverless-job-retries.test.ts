import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { AuthUser } from "../../src/auth/bearer.js";
import { XcelsiorApiClient } from "../../src/client/api.js";
import { registerServerlessTools } from "../../src/tools/serverless.js";

afterEach(() => vi.unstubAllGlobals());

async function withServerlessClient(scopes: string[], run: (client: Client) => Promise<void>) {
  const api = new XcelsiorApiClient({ baseUrl: "https://api.example", bearer: "test", maxReadRetries: 1 });
  const server = new McpServer({ name: "test-server", version: "1" });
  const client = new Client({ name: "test-client", version: "1" });
  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
  registerServerlessTools(server, api, { scopes } as AuthUser);
  await server.connect(serverTransport);
  try {
    await client.connect(clientTransport);
    await run(client);
  } finally {
    await client.close();
    await server.close();
  }
}

describe("serverless inference discovery", () => {
  it.each([true, false])("queries published preset prices only when requested (%s)", async (include_presets) => {
    const endpoints = [{ endpoint_id: "my-endpoint", status: "active" }];
    const rates = { input_price_cad_per_m: 0.15, output_price_cad_per_m: 0.45, cached_input_price_cad_per_m: 0.075 };
    const quotes = { "owner/preset": { ...rates, token_billing: true } };
    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith("/preset-token-pricing")) return Response.json({ ok: true, quotes });
      if (url.endsWith("/endpoints")) return Response.json({ ok: true, endpoints });
      throw new Error(`Unexpected request to ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    await withServerlessClient(["inference:read"], async (client) => {
      const result = await client.callTool({
        name: "list_serverless_endpoints",
        arguments: include_presets ? { include_presets } : {},
      });
      expect(result.structuredContent).toEqual({
        ok: true, endpoints,
        ...(include_presets && { preset_prices: [{ model_ref: "owner/preset", ...rates }] }),
      });
      expect(fetchMock.mock.calls.map(([url]) => new URL(url).pathname)).toEqual([
        "/api/v2/serverless/endpoints", ...(include_presets ? ["/api/v2/serverless/preset-token-pricing"] : []),
      ]);
    });
  });
});

describe("serverless inference submission retries", () => {
  it.each([true, false])("only retries a preview when keyed (%s)", async (keyed) => {
    const requestId = "18a6836f-82fb-47d2-a9bf-974436324c28";
    const fetchMock = vi.fn<(url: string, init: RequestInit) => Promise<Response>>()
      .mockResolvedValueOnce(new Response("unavailable", { status: 503 }))
      .mockResolvedValueOnce(Response.json({ plan_id: requestId, preview: true }));
    vi.stubGlobal("fetch", fetchMock);

    await withServerlessClient(["inference:write"], async (client) => {
      const result = await client.callTool({
        name: "run_serverless_job",
        arguments: {
          endpoint_id: "endpoint",
          input: { prompt: "hello" },
          confirm: true,
          ...(keyed && { idempotency_key: requestId }),
        },
      });
      expect(fetchMock, JSON.stringify(result.content)).toHaveBeenCalledTimes(keyed ? 2 : 1);
      for (const [url, init] of fetchMock.mock.calls) {
        expect(url).toBe("https://api.example/api/v1/serverless/job-plans");
        expect(init.body).toBe(JSON.stringify({ endpoint_id: "endpoint", input: { prompt: "hello" } }));
        expect(new Headers(init.headers).get("idempotency-key")).toBe(keyed ? requestId : null);
      }
      expect(result.content).toEqual([
        expect.objectContaining({ text: expect.stringContaining(keyed ? requestId : "error") }),
      ]);
    });
  });

  it("executes only the plan ID even if the client repeats the input", async () => {
    const planId = "18a6836f-82fb-47d2-a9bf-974436324c28";
    const fetchMock = vi.fn<(url: string, init: RequestInit) => Promise<Response>>()
      .mockResolvedValueOnce(new Response("unavailable", { status: 503 }))
      .mockResolvedValueOnce(Response.json({ id: "sjob-test", endpoint_id: "run-endpoint" }));
    vi.stubGlobal("fetch", fetchMock);
    await withServerlessClient(["inference:write"], async (client) => {
      const result = await client.callTool({
        name: "run_serverless_job",
        arguments: { plan_id: planId, confirm: true, input: { prompt: "changed" } },
      });
      expect(result.structuredContent).toMatchObject({ id: "sjob-test" });
      expect(fetchMock).toHaveBeenCalledTimes(2);
      for (const [url, init] of fetchMock.mock.calls) {
        expect(url).toBe(`https://api.example/api/v1/serverless/job-plans/${planId}/execute`);
        expect(init.body).toBe("{}");
        expect(new Headers(init.headers).get("idempotency-key")).toBe(planId);
      }
    });
  });
});
