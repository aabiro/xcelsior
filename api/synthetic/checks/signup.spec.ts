/**
 * signup — a new customer can reach a working sign-up form, and the sign-up
 * API holds its two rules: an address that already has an account is refused,
 * and nobody can register themselves as a platform admin.
 *
 * Creating a real account is not exercised: every new account creates a
 * wallet, sends a Telegram "New Signup" and a Meta conversion event, so a
 * sign-up canary is the owner's decision. Both API probes use the test
 * account's own address, which already exists, so neither can create an
 * account even if the rules it checks were broken. Each costs one of the ten
 * sign-in attempts an IP has per five minutes.
 */
import { test, expect, json } from "../lib/api";
import { expectHealthyPage, open, watch } from "../lib/page";
import { settings } from "../lib/env";

const strongPassword = () => `Synthetic-${Math.random().toString(36).slice(2, 10)}-Aa9!`;

test("the sign-up page renders a form that can be filled in", async ({ page }) => {
  const findings = await watch(page, settings.baseUrl);
  expect(await open(page, "/register"), "/register document status").toBeLessThan(400);
  await expectHealthyPage(page, findings, "/register");
  await expect(page.locator("#email"), "the sign-up form has no email field").toBeVisible();
  await expect(page.locator("#password"), "the sign-up form has no password field").toBeVisible();
  await expect(page.locator('form button[type="submit"]').first(), "the sign-up form has no submit button").toBeVisible();
});

test("registering an address that already has an account is refused", async ({ session }) => {
  const res = await session.anon.post("/api/auth/register", {
    data: { email: session.email, password: strongPassword(), name: "Synthetic monitor" },
  });
  await json(res, 409, "registering the test account's address again");
});

test("nobody can register as a platform admin", async ({ session }) => {
  const res = await session.anon.post("/api/auth/register", {
    data: { email: session.email, password: strongPassword(), role: "admin" },
  });
  const body = await res.text();
  expect(
    res.status(),
    res.status() === 409
      ? "the admin-role refusal no longer runs before anything else (409 instead of 403)"
      : `registering with role admin answered ${res.status()}: ${body.slice(0, 160)}`,
  ).toBe(403);
});
