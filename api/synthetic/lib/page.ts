import { expect, type Page } from "@playwright/test";

/**
 * What a page did wrong while it loaded. Same signals as the e2e-prod
 * examination (api/frontend/e2e-prod), cut down to the ones that mean a
 * customer is looking at a broken page right now.
 */
export type Findings = {
  pageErrors: string[];
  cspViolations: string[];
  failedRequests: string[];
};

/** Same-origin responses that are correct behaviour, each with its reason. */
const EXPECTED: Array<{ pattern: RegExp; why: string }> = [
  { pattern: /^401 \/api\/auth\/(me|refresh)\b/, why: "anonymous session probe" },
  { pattern: /^FAILED \/[^ ]*\?_rsc=[^ ]+ \(net::ERR_ABORTED\)$/, why: "cancelled RSC prefetch" },
  { pattern: /^FAILED \/api\/stream\b/, why: "event stream closed by navigation" },
];

/**
 * Keep the monitor out of product analytics. Every run would otherwise add a
 * dozen page views from one "visitor" every ten minutes, around the clock.
 * Answered rather than aborted, so it is not counted as a failed request.
 */
export async function silenceAnalytics(page: Page): Promise<void> {
  await page.route(/\/ingest\//, (route) => route.fulfill({ status: 204, body: "" }));
}

/** Attach every listener before navigating, so nothing early is missed. */
export async function watch(page: Page, origin: string): Promise<Findings> {
  const f: Findings = { pageErrors: [], cspViolations: [], failedRequests: [] };
  await silenceAnalytics(page);
  await page.addInitScript(() => {
    (window as unknown as { __csp: string[] }).__csp = [];
    document.addEventListener("securitypolicyviolation", (e) => {
      (window as unknown as { __csp: string[] }).__csp.push(
        `${e.violatedDirective} blocked ${e.blockedURI || "(inline)"}`,
      );
    });
  });
  page.on("pageerror", (err) => f.pageErrors.push(err.message.slice(0, 200)));
  page.on("response", (res) => {
    if (!res.url().startsWith(origin) || res.status() < 500) return;
    // Only server errors: a 4xx on a page can be a correct answer (a 404 for a
    // missing avatar, a 403 for a feature this account lacks). A 5xx never is.
    const line = `${res.status()} ${res.url().replace(origin, "")}`;
    if (!EXPECTED.some((e) => e.pattern.test(line))) f.failedRequests.push(line);
  });
  page.on("requestfailed", (req) => {
    if (!req.url().startsWith(origin)) return;
    const line = `FAILED ${req.url().replace(origin, "")} (${req.failure()?.errorText})`;
    if (!EXPECTED.some((e) => e.pattern.test(line))) f.failedRequests.push(line);
  });
  return f;
}

export async function collectCsp(page: Page, f: Findings): Promise<void> {
  f.cspViolations.push(
    ...(await page.evaluate(() => (window as unknown as { __csp?: string[] }).__csp ?? [])),
  );
}

/** Visible text that means the page rendered, but rendered wrong. */
export async function brokenText(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const bad: string[] = [];
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    const KEY = /^[a-z][a-z0-9_]*(\.[a-z0-9_]+){2,}$/; // dashboard.billing.title
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      const el = n.parentElement;
      if (!el || el.closest("script,style,code,pre,[aria-hidden=true]")) continue;
      const style = getComputedStyle(el);
      if (style.display === "none" || style.visibility === "hidden") continue;
      const text = (n.textContent ?? "").trim();
      if (!text) continue;
      if (/\bundefined\b|\bNaN\b|\[object Object\]|Invalid Date/.test(text) || KEY.test(text)) {
        bad.push(text.slice(0, 120));
      }
    }
    return Array.from(new Set(bad)).slice(0, 10);
  });
}

/** The app's error boundaries, as their headings read. */
const ERROR_BOUNDARY = /^(Dashboard Error|Something went wrong)$/;

/** Assert the page is a real page: a heading, no error boundary, no broken text, no crashes. */
export async function expectHealthyPage(page: Page, f: Findings, label: string): Promise<void> {
  await collectCsp(page, f);
  const boundary = page.getByRole("heading", { name: ERROR_BOUNDARY });
  expect(await boundary.count(), `${label} shows the error boundary instead of the page`).toBe(0);
  await expect(page.locator("h1, h2").first(), `${label} rendered no heading`).toBeVisible();
  expect(f.pageErrors, `${label}: uncaught page errors`).toEqual([]);
  expect(f.failedRequests, `${label}: same-origin requests that failed`).toEqual([]);
  expect(f.cspViolations, `${label}: CSP violations`).toEqual([]);
  expect(await brokenText(page), `${label}: text that means it rendered wrong`).toEqual([]);
}

/** Load a page the way a person does: the document, then the client fetches that fill it. */
export async function open(page: Page, path: string): Promise<number> {
  // Not "networkidle": the dashboard keeps an event stream open, so the network
  // is never idle. Load, then a heading, then a short settle for client data.
  const response = await page.goto(path, { waitUntil: "load" });
  await page.locator("h1, h2").first().waitFor({ state: "visible", timeout: 20_000 }).catch(() => {});
  await page.waitForTimeout(2_500);
  return response?.status() ?? 0;
}
