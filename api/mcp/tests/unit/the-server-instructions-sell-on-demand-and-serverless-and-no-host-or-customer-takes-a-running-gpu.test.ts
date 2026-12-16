/**
 * The server instructions sell on-demand and serverless, and say no host or other customer takes a running GPU.
 *
 * The instructions are the first thing an agent reads about Xcelsior. They
 * describe the two ways to run work (an on-demand instance billed by the
 * second at the one published rate per GPU model, or a serverless endpoint),
 * and they say what a customer can rely on: once a run starts, no host and no
 * other customer can take its GPU away. They also say what does end a run, so
 * an agent never promises that nothing can.
 */
import { describe, expect, it } from "vitest";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import type { XcelsiorApiClient } from "../../src/client/api.js";
import { createMcpServer } from "../../src/server.js";

async function instructions(): Promise<string> {
  const server = createMcpServer({} as XcelsiorApiClient);
  const client = new Client({ name: "instructions-test", version: "1" });
  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
  await Promise.all([server.connect(serverTransport), client.connect(clientTransport)]);
  const text = client.getInstructions() ?? "";
  await client.close();
  return text;
}

describe("the server instructions", () => {
  it("describe on-demand instances and serverless endpoints, both billed by the second", async () => {
    const text = await instructions();
    expect(text).toMatch(/one published rate per GPU model/);
    expect(text).toMatch(/on-demand GPU instance billed by the second/);
    expect(text).toMatch(/serverless inference endpoint/);
  });

  it("say once a run starts no host and no other customer can take its GPU away, and what does end it", async () => {
    const text = await instructions();
    expect(text).toContain("Once a run starts, no host and no other customer can take its GPU away");
    expect(text).toMatch(/max_minutes or max_spend_cad limit/);
    expect(text).toMatch(/wallet balance runs out/);
    expect(text).toMatch(/host machine fails/);
  });

  it("offer no spot instance, no spot price and no preemption", async () => {
    const text = await instructions();
    expect(text).not.toMatch(/\bspot\b|get_spot_prices|interruptible|preempt/i);
  });
});
