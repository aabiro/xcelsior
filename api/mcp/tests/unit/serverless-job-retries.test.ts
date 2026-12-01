import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { AuthUser } from "../../src/auth/bearer.js";
import { XcelsiorApiClient } from "../../src/client/api.js";
import { registerServerlessTools } from "../../src/tools/serverless.js";

afterEach(() => vi.unstubAllGlobals());

describe("serverless inference submission retries", () => {
  it.each([true, false])("only retries a submission when keyed (%s)", async (keyed) => {
    const requestId = "18a6836f-82fb-47d2-a9bf-974436324c28";
    const fetchMock = vi.fn<(url: string, init: RequestInit) => Promise<Response>>()
      .mockResolvedValueOnce(new Response("unavailable", { status: 503 }))
      .mockResolvedValueOnce(Response.json({ id: "sjob-test", status: "IN_QUEUE" }));
    vi.stubGlobal("fetch", fetchMock);

    const api = new XcelsiorApiClient({ baseUrl: "https://api.example", bearer: "test", maxReadRetries: 1 });
    const server = new McpServer({ name: "test-server", version: "1" });
    const client = new Client({ name: "test-client", version: "1" });
    const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
    registerServerlessTools(server, api, { scopes: ["inference:write"] } as AuthUser);
    await server.connect(serverTransport);
    try {
      await client.connect(clientTransport);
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
        expect(url).toBe("https://api.example/v1/serverless/endpoint/run");
        expect(init.body).toBe(JSON.stringify({ input: { prompt: "hello" } }));
        expect(new Headers(init.headers).get("idempotency-key")).toBe(keyed ? requestId : null);
      }
      expect(result.content).toEqual([
        expect.objectContaining({ text: expect.stringContaining(keyed ? "sjob-test" : "error") }),
      ]);
    } finally {
      await client.close();
      await server.close();
    }
  });
});
