/**
 * boundaries — the edges that break with no deploy and no visible symptom:
 * a bad, forged or expired token is refused, another customer's money is out
 * of reach, a launch that was cancelled cannot be approved or run, and
 * malformed or oversized requests get a clean 4xx instead of a 5xx.
 *
 * Every probe here was run against production by hand first (2026-12-06) and
 * held; this keeps it holding.
 */
import { test, expect, json } from "../lib/api";
import { expectNone } from "../lib/problems";

const b64 = (value: unknown) => Buffer.from(JSON.stringify(value)).toString("base64url");
const PROTECTED = ["/instances", "/api/v2/serverless/endpoints", "/api/agent-keys"];

test("bad, forged, unsigned and tampered tokens are all refused with 401", async ({ session }) => {
  const forgedExpired = `${b64({ alg: "HS256", typ: "JWT" })}.${b64({ sub: "x", exp: 1 })}.c2lnbmF0dXJl`;
  const unsignedAdmin = `${b64({ alg: "none", typ: "JWT" })}.${b64({ sub: "x", exp: 9_999_999_999, is_admin: true })}.`;
  // One character changed in the middle. The account's token is opaque
  // (no dots), so splitting it as a JWT only appended junk; and the last
  // character of a base64 signature can differ only in padding bits, which
  // decode to the same bytes. The middle is the token itself either way.
  const at = Math.floor(session.token.length / 2);
  const tampered = session.token.slice(0, at) + (session.token[at] === "A" ? "B" : "A") + session.token.slice(at + 1);
  const wrong: string[] = [];
  for (const [name, token] of Object.entries({ garbage: "garbage", forgedExpired, unsignedAdmin, tampered })) {
    for (const path of [...PROTECTED, `/api/billing/wallet/${session.customerId}`]) {
      const res = await session.anon.get(path, { headers: { Authorization: `Bearer ${token}` } });
      if (res.status() !== 401) wrong.push(`${name} ${path} → ${res.status()}`);
    }
  }
  expectNone(wrong, "tokens that were not refused with 401");
});

test("another customer's wallet is refused", async ({ session }) => {
  for (const path of ["/api/billing/wallet/cust-00000000", "/api/billing/wallet/cust-00000000/history"]) {
    const res = await session.api.get(path);
    expect([403, 404], `${path} answered ${res.status()}`).toContain(res.status());
  }
  const deposit = await session.api.post("/api/billing/wallet/cust-00000000/deposit", { data: { amount_cad: 1 } });
  expect([403, 404], `a deposit into someone else's wallet answered ${deposit.status()}`).toContain(deposit.status());
});

test("a revoked launch cannot be approved or executed", async ({ session }) => {
  const plan = await json<{ plan_id: string }>(
    await session.api.post("/api/v1/launch-plans", { data: { name: "synthetic-monitor-boundary", gpu_model: "RTX 2060", num_gpus: 1 } }),
  );
  const revoke = await session.api.post(`/api/v1/launch-plans/${plan.plan_id}/revoke`, { data: { reason: "synthetic monitor" } });
  expect(revoke.status(), "revoke").toBe(200);
  const again = await session.api.post(`/api/v1/launch-plans/${plan.plan_id}/revoke`, { data: { reason: "double submit" } });
  expect(again.status(), "a repeated revoke should be a no-op").toBe(200);
  const approve = await session.api.post(`/api/v1/launch-plans/${plan.plan_id}/approve`, { data: {} });
  expect(approve.status(), "approving a revoked plan").toBe(409);
  const execute = await session.api.post(`/api/v1/launch-plans/${plan.plan_id}/execute`, { data: {} });
  expect(execute.status(), "executing a revoked plan").toBe(409);
  const missing = await session.api.get("/api/v1/launch-plans/00000000-0000-0000-0000-000000000000");
  expect(missing.status(), "a plan id that is not ours").toBe(404);
});

test("malformed and oversized requests get a clean 4xx, quickly", async ({ request }) => {
  // A Buffer is sent as it is; a string with a JSON content type is
  // JSON-encoded by Playwright into a valid JSON string, which is not malformed.
  const malformed = await request.post("/api/auth/login", { data: Buffer.from("{not json"), headers: { "Content-Type": "application/json" } });
  expect(malformed.status(), "malformed JSON").toBe(422);
  const missing = await request.post("/api/auth/login", { data: {} });
  expect(missing.status(), "missing fields").toBe(422);
  const started = Date.now();
  const huge = await request.post("/api/auth/login", {
    data: { email: "synthetic-probe@example.invalid", password: "x".repeat(2_000_000) },
  });
  expect(huge.status(), "a 2 MB login body").toBeGreaterThanOrEqual(400);
  expect(huge.status(), "a 2 MB login body").toBeLessThan(500);
  expect(Date.now() - started, "a 2 MB body took too long to refuse (ms)").toBeLessThan(10_000);
});
