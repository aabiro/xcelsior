/**
 * site — the homepage loads as a real page, and the platform's own status
 * report says its required services are up.
 *
 * Down here means a first-time visitor sees a broken or missing site.
 */
import { test, expect, json } from "../lib/api";
import { expectHealthyPage, open, watch } from "../lib/page";
import { settings } from "../lib/env";
import { expectNone } from "../lib/problems";

test("the homepage renders as a page, not an error", async ({ page }) => {
  const findings = await watch(page, settings.baseUrl);
  const status = await open(page, "/");
  expect(status, "homepage document status").toBeLessThan(400);
  await expectHealthyPage(page, findings, "the homepage");
  // A page that renders but offers no way in is broken for a first visit.
  await expect(
    page.getByRole("link", { name: /sign up|get started|create account|register|start/i }).first(),
    "the homepage offers no way to sign up",
  ).toBeVisible();
});

test("the status report says every required service is operational", async ({ request }) => {
  const body = await json<{ ok: boolean; verdict: string; services: Array<{ name: string; state: string; required: boolean }> }>(
    await request.get("/api/status"),
  );
  expect(Array.isArray(body.services) && body.services.length, "status lists no services").toBeTruthy();
  const down = body.services.filter((s) => s.required && s.state !== "operational").map((s) => `${s.name}: ${s.state}`);
  expectNone(down, `required services not operational (verdict ${body.verdict})`);
});

test("the API answers its liveness probe", async ({ request }) => {
  const body = await json<{ ok: boolean }>(await request.get("/healthz"));
  expect(body.ok, "/healthz answered without ok:true").toBe(true);
});
