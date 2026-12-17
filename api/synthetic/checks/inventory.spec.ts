/**
 * inventory — a visitor can browse GPUs and prices, and what the pages show
 * is what the API holds.
 *
 * An HTTP 200 with an empty or wrong body counts as down: a pricing page with
 * no prices, or a GPU list that disagrees with the inventory, is broken.
 */
import { test, expect } from "@playwright/test";
import { json } from "../lib/api";
import { expectHealthyPage, open, watch } from "../lib/page";
import { settings } from "../lib/env";
import { expectNone } from "../lib/problems";

type Gpu = { gpu_model: string; vram_gb: number; count_available: number; price_per_hour_cad: number };
type RateCard = { ok: boolean; pricing: Record<string, { vram_gb?: number; base_rate_cad: number }> };

test("the inventory API answers well-formed GPU offers", async ({ request }) => {
  const body = await json<{ ok: boolean; gpus: Gpu[] }>(await request.get("/api/v2/gpu/available"));
  expect(body.ok, "inventory answered without ok:true").toBe(true);
  expect(Array.isArray(body.gpus), "inventory has no gpus array").toBe(true);
  for (const g of body.gpus) {
    expect(typeof g.gpu_model === "string" && g.gpu_model.trim().length > 0, `nameless GPU: ${JSON.stringify(g)}`).toBe(true);
    expect(g.vram_gb, `${g.gpu_model} VRAM`).toBeGreaterThan(0);
    expect(g.price_per_hour_cad, `${g.gpu_model} price`).toBeGreaterThan(0);
    expect(Number.isInteger(g.count_available) && g.count_available >= 0, `${g.gpu_model} count`).toBe(true);
  }
});

test("the published rate card lists priced GPUs", async ({ request }) => {
  const body = await json<RateCard>(await request.get("/api/pricing/reference"));
  const models = Object.entries(body.pricing ?? {});
  expect(models.length, "rate card is empty").toBeGreaterThanOrEqual(5);
  const unpriced = models.filter(([, rate]) => !(rate.base_rate_cad > 0)).map(([model]) => model);
  expectNone(unpriced, "rate-card models without a price");
});

test("the pricing page shows the live rate card", async ({ page, request }) => {
  const card = await json<RateCard>(await request.get("/api/pricing/reference"));
  const findings = await watch(page, settings.baseUrl);
  expect(await open(page, "/pricing"), "/pricing document status").toBeLessThan(400);
  await expectHealthyPage(page, findings, "/pricing");
  const text = await page.locator("body").innerText();
  const shown = Object.keys(card.pricing ?? {}).filter((model) => text.includes(model));
  expect(shown.length, "the pricing page names none of the rate card's GPUs").toBeGreaterThan(0);
  expect((text.match(/\$\s?\d+(\.\d+)?/g) ?? []).length, "no prices rendered on /pricing").toBeGreaterThan(3);
});

test("the GPU availability page shows the inventory, or says there is none", async ({ page, request }) => {
  const inventory = await json<{ gpus: Gpu[] }>(await request.get("/api/v2/gpu/available"));
  const findings = await watch(page, settings.baseUrl);
  expect(await open(page, "/gpu-availability"), "/gpu-availability document status").toBeLessThan(400);
  await expectHealthyPage(page, findings, "/gpu-availability");
  const text = await page.locator("body").innerText();
  const offered = inventory.gpus.filter((g) => g.count_available > 0).map((g) => g.gpu_model);
  if (offered.length) {
    const missing = offered.filter((model) => !text.includes(model));
    expectNone(missing, "GPUs the inventory offers that the page does not show");
  } else {
    // With nothing free the page keeps listing the fleet and labels each GPU
    // "On request" (gpus.on_request in the frontend's en-public.ts; the table
    // renders it in capitals). With no fleet at all it says there is none.
    // The fleet hint ("An on-request row has ...") is on the page in every
    // state, so only a label that starts a line (or a table cell after the
    // model's line) counts.
    const onRequest = /^[ \t]*on request\b/im.test(text);
    const saysNone = /no gpus|none available|no .*available|sold out|check back/i.test(text);
    expect(onRequest || saysNone, "no inventory, and the page does not say so").toBe(true);
    expect(text, "no inventory, and the page shows a GPU as available").not.toMatch(/^[ \t]*[1-9]\d* available\b/im);
  }
});
