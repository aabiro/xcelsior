/**
 * inference — a serverless endpoint started from nothing answers with real
 * model output, and is deleted.
 *
 * The vital lane's serverless check reads the catalog and calls any endpoint
 * that is already running; the test account runs none, because one holds a GPU
 * all day. This one makes the endpoint a customer would: the BAAI/bge-m3
 * embeddings preset on SYNTHETIC_SERVERLESS_GPU (the owner's RTX 2060), with no
 * worker kept warm. Its first request starts a worker from nothing (placement,
 * image, model download, engine start), as a customer's first request after a
 * quiet hour does; the check retries while the API answers that the worker is
 * still warming, then expects 1,024-number vectors for two inputs, and deletes
 * the endpoint. A run that dies first leaves an endpoint named
 * synthetic-monitor-inference-*, which the next run deletes.
 *
 * It costs the test account the worker's seconds and a few tokens. It runs
 * every SYNTHETIC_SERVERLESS_EVERY_HOURS hours (default 6), three hours after
 * the launch check's hours (which use the same GPU), in the first half of the
 * hour, and on every run started by hand. It skips while
 * SYNTHETIC_SERVERLESS_GPU is unset.
 */
import { randomBytes } from "node:crypto";
import { test, expect, json } from "../lib/api";

const GPU = (process.env.SYNTHETIC_SERVERLESS_GPU ?? "").trim();
const EVERY_HOURS = Math.max(1, Number(process.env.SYNTHETIC_SERVERLESS_EVERY_HOURS || 6));
const MODEL = "BAAI/bge-m3";
const PREFIX = "synthetic-monitor-inference-";
/** Placement, a 17 GB image (cached on the host), a 2.3 GB model and engine start. */
const COLD_START_MS = 12 * 60_000;

function due(now = new Date()): boolean {
  if (process.env.SYNTHETIC_CANARY_NOW === "1") return true;
  return (now.getUTCHours() + 24 - 3) % EVERY_HOURS === 0 && now.getUTCMinutes() < 30;
}

type Endpoint = { endpoint_id: string; name?: string; status?: string; vram_required_gb?: number };
type Embeddings = { data?: Array<{ embedding?: number[] }>; usage?: { prompt_tokens?: number } };

test("a serverless endpoint started from nothing returns embeddings, and is deleted", async ({ session }) => {
  test.skip(!GPU, "no GPU named for the inference check (SYNTHETIC_SERVERLESS_GPU): it holds a GPU while it runs");
  test.skip(!due(), `the inference check runs every ${EVERY_HOURS} h, three hours after the launch check`);
  test.setTimeout(COLD_START_MS + 4 * 60_000);
  const api = session.api;

  // A crashed run's endpoint, if any: deleted before a new one is made.
  const { endpoints } = await json<{ endpoints: Endpoint[] }>(await api.get("/api/v2/serverless/endpoints"));
  for (const old of endpoints.filter((e) => (e.name ?? "").startsWith(PREFIX))) {
    await json(await api.delete(`/api/v2/serverless/endpoints/${old.endpoint_id}`), 200, "deleting a dead run's endpoint");
  }

  const { endpoint } = await json<{ endpoint: Endpoint }>(
    await api.post("/api/v2/serverless/endpoints", {
      data: {
        name: `${PREFIX}${randomBytes(4).toString("hex")}`,
        mode: "preset",
        managed_engine: "vllm",
        model_ref: MODEL,
        gpu_tier: GPU,
        min_workers: 0,
        max_workers: 1,
        idle_timeout_sec: 60,
      },
    }),
    200,
    `making a ${MODEL} endpoint on ${GPU}`,
  );
  const id = endpoint.endpoint_id;
  expect(id, "the new endpoint has no id").toBeTruthy();
  try {
    const started = Date.now();
    let answer: Embeddings | null = null;
    let last = "";
    while (Date.now() - started < COLD_START_MS) {
      const response = await api.post(`/v1/serverless/${id}/openai/v1/embeddings`, {
        data: { model: MODEL, input: ["ready", "The synthetic monitor asks for two vectors."] },
        timeout: 180_000,
      });
      if (response.status() === 200) {
        answer = (await response.json()) as Embeddings;
        break;
      }
      last = `${response.status()}: ${(await response.text()).slice(0, 300)}`;
      // 503 is the worker still warming: what a customer's client retries on.
      expect(response.status(), `the first request answered ${last}`).toBe(503);
      await new Promise((r) => setTimeout(r, 15_000));
    }
    expect(answer, `no worker answered within ${COLD_START_MS / 60_000} minutes; last: ${last}`).not.toBeNull();
    const vectors = answer?.data ?? [];
    expect(vectors.length, "two inputs did not come back as two vectors").toBe(2);
    for (const v of vectors) {
      expect(v.embedding?.length, "a vector is not bge-m3's 1,024 numbers").toBe(1024);
      expect(v.embedding?.every((x) => Number.isFinite(x)), "a vector holds a number that is not finite").toBe(true);
    }
    expect(answer?.usage?.prompt_tokens ?? 0, "the answer counted no input tokens, so nothing was billed").toBeGreaterThan(0);
    console.log(`inference: ${MODEL} on ${GPU} answered ${Math.round((Date.now() - started) / 1000)} s after the endpoint was made`);
  } finally {
    await json(await api.delete(`/api/v2/serverless/endpoints/${id}`), 200, "deleting the endpoint");
  }
});
