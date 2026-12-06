/**
 * serverless — the serverless catalog is open and priced, the account's
 * endpoint list answers, and every endpoint the test account runs returns real
 * model output.
 *
 * What this cannot cover yet, stated rather than faked: real output needs a
 * running endpoint, and a running endpoint holds a GPU and bills per token.
 * The test account has none today, so the output test skips and says why. It
 * starts exercising inference the moment an endpoint exists on the account.
 */
import { test, expect, json } from "../lib/api";
import { expectNone } from "../lib/problems";

type Endpoint = { endpoint_id: string; name?: string; status?: string; model?: string; mode?: string };

test("the serverless catalog is open and every preset is priced", async ({ session }) => {
  const enabled = await json<{ enabled: boolean }>(await session.api.get("/api/v2/serverless/enabled"));
  test.skip(!enabled.enabled, "serverless is switched off for this account on purpose");
  const pricing = await json<{ quotes: Record<string, { input_price_cad_per_m: number; output_price_cad_per_m: number }> }>(
    // Signed in, as the dashboard reads it: the route requires a session.
    await session.api.get("/api/v2/serverless/preset-token-pricing"),
  );
  const models = Object.entries(pricing.quotes ?? {});
  expect(models.length, "no serverless presets are offered").toBeGreaterThan(0);
  const unpriced = models.filter(([, q]) => !(q.input_price_cad_per_m > 0 && q.output_price_cad_per_m > 0)).map(([m]) => m);
  expectNone(unpriced, "presets without a token price");
});

test("every running endpoint on the account returns real output", async ({ session }) => {
  const { endpoints } = await json<{ endpoints: Endpoint[] }>(await session.api.get("/api/v2/serverless/endpoints"));
  expect(Array.isArray(endpoints), "the endpoint list is not a list").toBe(true);
  const running = endpoints.filter((e) => ["ready", "running", "active"].includes(String(e.status)));
  test.skip(
    running.length === 0,
    "the test account runs no serverless endpoint, so real output is not exercised (an owner decision: one costs a GPU and tokens)",
  );
  for (const endpoint of running) {
    const models = await json<{ data?: Array<{ id: string }> }>(
      await session.api.get(`/v1/serverless/${endpoint.endpoint_id}/openai/v1/models`),
    );
    const model = models.data?.[0]?.id;
    expect(model, `${endpoint.endpoint_id} lists no model`).toBeTruthy();
    const completion = await json<{ choices?: Array<{ message?: { content?: string } }> }>(
      await session.api.post(`/v1/serverless/${endpoint.endpoint_id}/openai/v1/chat/completions`, {
        data: { model, max_tokens: 8, messages: [{ role: "user", content: "Reply with the word ready." }] },
        timeout: 45_000,
      }),
    );
    const content = completion.choices?.[0]?.message?.content ?? "";
    expect(content.trim().length, `${endpoint.endpoint_id} answered with no text`).toBeGreaterThan(0);
  }
});
