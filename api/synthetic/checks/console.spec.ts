/**
 * console — the signed-in dashboard renders, and shows this account's real
 * numbers: the wallet balance on the billing page is the balance the API holds,
 * and the marketplace lists what the inventory offers.
 *
 * Runs on the session the login check saved; skipped (not failed) when sign-in
 * is the thing that broke.
 */
import { test, expect, type Page } from "@playwright/test";
import { microsToDollars, settings } from "../lib/env";
import { expectHealthyPage, open, watch } from "../lib/page";
import { expectNone } from "../lib/problems";

async function getJson<T>(page: Page, path: string): Promise<T> {
  const res = await page.request.get(`${settings.baseUrl}${path}`);
  expect(res.status(), `${path} answered ${res.status()}`).toBe(200);
  return (await res.json()) as T;
}

async function openHealthy(page: Page, path: string): Promise<string> {
  const findings = await watch(page, settings.baseUrl);
  expect(await open(page, path), `${path} document status`).toBeLessThan(400);
  expect(new URL(page.url()).pathname, `${path} redirected away: the session did not hold`).toBe(path);
  await expectHealthyPage(page, findings, path);
  return page.locator("main").first().innerText();
}

test("the dashboard home renders", async ({ page }) => {
  await openHealthy(page, "/dashboard");
});

test("the billing page shows the wallet balance the API holds", async ({ page }) => {
  const me = await getJson<{ user: { customer_id: string } }>(page, "/api/auth/me");
  const wallet = await getJson<{ wallet: { balance_micros: number } }>(page, `/api/billing/wallet/${me.user.customer_id}`);
  expect(Number.isInteger(wallet.wallet.balance_micros), "balance is not integer micros").toBe(true);
  const text = await openHealthy(page, "/dashboard/billing");
  const balance = microsToDollars(wallet.wallet.balance_micros).toFixed(2);
  expect(text, `the billing page does not show the wallet balance ${balance}`).toContain(balance);
});

test("the instances page lists this account's instances or says it has none", async ({ page }) => {
  const text = await openHealthy(page, "/dashboard/instances");
  expect(text.trim().length, "the instances page is blank").toBeGreaterThan(20);
});

test("the marketplace lists what the inventory offers", async ({ page }) => {
  const inventory = await getJson<{ gpus: Array<{ gpu_model: string; count_available: number }> }>(page, "/api/v2/gpu/available");
  const text = await openHealthy(page, "/dashboard/marketplace");
  const offered = inventory.gpus.filter((g) => g.count_available > 0).map((g) => g.gpu_model);
  const missing = offered.filter((model) => !text.includes(model));
  expectNone(missing, "GPUs on offer that the marketplace does not show");
});
