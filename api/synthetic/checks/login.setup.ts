/**
 * login — the dedicated test account signs in through the real form and lands
 * on its dashboard.
 *
 * The session it saves is what the console check uses, so when sign-in breaks
 * the console check is skipped rather than reported as a second outage.
 */
import { test as setup, expect } from "@playwright/test";
import { requireAccount, SESSION_FILE, settings } from "../lib/env";
import { silenceAnalytics } from "../lib/page";

setup("the test account signs in through the login form and reaches its dashboard", async ({ page }) => {
  const { email, password } = requireAccount();
  await silenceAnalytics(page);
  await page.goto("/login", { waitUntil: "load" });
  await page.locator("#email").fill(email);
  await page.locator("#password").fill(password);
  const answer = page.waitForResponse((r) => r.url().includes("/api/auth/login") && r.request().method() === "POST");
  await page.locator("form").getByRole("button", { name: /sign in|log in/i }).first().click();
  const response = await answer;
  expect(response.status(), "the login request was refused").toBe(200);

  await page.waitForURL((url) => !url.pathname.startsWith("/login"), { timeout: 30_000 });

  // The cookie session is real: the API knows who this is.
  const me = await page.request.get(`${settings.baseUrl}/api/auth/me`);
  expect(me.status(), "/api/auth/me after sign-in").toBe(200);
  const body = (await me.json()) as { user?: { email?: string; username?: string | null } | null };
  expect(body.user?.email?.toLowerCase(), "the session belongs to someone else, or no one").toBe(email.toLowerCase());

  // An account with no handle picks one before the dashboard opens. The test
  // account does it once, through the same step a person sees, and keeps it.
  if (!body.user?.username) {
    await page.goto("/onboarding/handle?redirect=%2Fdashboard", { waitUntil: "load" });
    const handle = page.locator("#onboarding-handle-input");
    await expect(handle, "the handle step did not show its form").toBeVisible({ timeout: 30_000 });
    if (!(await handle.inputValue())) await handle.fill(`synthetic-${Date.now().toString(36)}`);
    const claim = page.getByRole("button", { name: /^continue$/i });
    await expect(claim, "the suggested handle was not accepted").toBeEnabled({ timeout: 15_000 });
    await claim.click();
  }
  await page.waitForURL((url) => url.pathname.startsWith("/dashboard"), { timeout: 30_000 }).catch(() => {});
  const landed = new URL(page.url()).pathname;
  expect(
    landed.startsWith("/dashboard"),
    `signed in, but landed on ${landed} instead of the dashboard` +
      (landed.startsWith("/onboarding") ? " (the test account's setup is incomplete)" : ""),
  ).toBe(true);

  await page.context().storageState({ path: SESSION_FILE });
});
