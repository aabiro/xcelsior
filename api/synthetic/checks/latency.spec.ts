/**
 * latency — the calls every visit makes answer within a budget.
 *
 * A site that answers in 20 seconds passes every other check and loses every
 * customer. Each call is timed three times and judged on the middle one, so
 * one slow answer is not a failure; three slow answers are. The budgets are
 * several times what production measured (2026-12-06, from outside, through
 * Cloudflare), so a failure here means something is badly slow, not a little.
 */
import { test, expect } from "../lib/api";
import type { APIRequestContext } from "@playwright/test";
import { expectNone } from "../lib/problems";

type Budget = { path: string; ms: number; signedIn?: boolean };

const BUDGETS: Budget[] = [
  { path: "/healthz", ms: 1_500 },
  { path: "/api/status", ms: 3_000 },
  { path: "/api/v2/gpu/available", ms: 3_000 },
  { path: "/api/pricing/reference", ms: 3_000 },
  { path: "/", ms: 4_000 },
  { path: "/api/auth/me", ms: 2_000, signedIn: true },
  { path: "/api/billing/wallet/{c}", ms: 3_000, signedIn: true },
  { path: "/instances", ms: 4_000, signedIn: true },
];

async function median(http: APIRequestContext, path: string): Promise<{ ms: number; status: number }> {
  const times: number[] = [];
  let status = 0;
  for (let i = 0; i < 3; i++) {
    const started = Date.now();
    const res = await http.get(path, { timeout: 30_000 });
    await res.body();
    times.push(Date.now() - started);
    status = res.status();
  }
  times.sort((a, b) => a - b);
  return { ms: times[1], status };
}

test("the calls every visit makes answer within their budgets", async ({ session }) => {
  const slow: string[] = [];
  const measured: string[] = [];
  for (const budget of BUDGETS) {
    const path = budget.path.replace("{c}", session.customerId);
    const { ms, status } = await median(budget.signedIn ? session.api : session.anon, path);
    measured.push(`${budget.path} ${ms} ms`);
    if (status >= 400) slow.push(`${budget.path} answered ${status}`);
    else if (ms > budget.ms) slow.push(`${budget.path} took ${ms} ms (budget ${budget.ms})`);
  }
  test.info().annotations.push({ type: "latency", description: measured.join(", ") });
  expectNone(slow, "calls over their latency budget");
});
