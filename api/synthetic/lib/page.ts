import { expect, type Page } from "@playwright/test";
import { expectNone } from "./problems";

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
    const HOST = /\.(ca|com|io|ai|dev|org|net|app|sh|co)$/; // docs.xcelsior.ca is a name, not a key
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      const el = n.parentElement;
      if (!el || el.closest("script,style,code,pre,[aria-hidden=true]")) continue;
      const style = getComputedStyle(el);
      if (style.display === "none" || style.visibility === "hidden") continue;
      const text = (n.textContent ?? "").trim();
      if (!text) continue;
      if (/\bundefined\b|\bNaN\b|\[object Object\]|Invalid Date/.test(text) || (KEY.test(text) && !HOST.test(text))) {
        bad.push(text.slice(0, 120));
      }
    }
    return Array.from(new Set(bad)).slice(0, 10);
  });
}

/**
 * What counts as a page's heading. h3 too: a page that is one card or dialog
 * (the launch form at /dashboard/instances/new) titles it with CardTitle, an h3.
 */
const HEADINGS = "h1:visible, h2:visible, h3:visible";

/** The app's error boundaries, as their headings read. */
const ERROR_BOUNDARY = /^(Dashboard Error|Something went wrong)$/;

/** Assert the page is a real page: a heading, no error boundary, no broken text, no crashes. */
export async function expectHealthyPage(page: Page, f: Findings, label: string): Promise<void> {
  expectNone(await pageProblems(page, f, label), `${label} is not a working page`);
}

/**
 * What is wrong with the page as loaded: the error boundary, no heading, an
 * uncaught error, a same-origin request that failed, a CSP violation, or text
 * that means it rendered wrong. Returned rather than asserted, so a sweep over
 * many pages reports every broken page, not only the first.
 */
export async function pageProblems(page: Page, f: Findings, label: string): Promise<string[]> {
  await collectCsp(page, f);
  const out: string[] = [];
  if (await page.getByRole("heading", { name: ERROR_BOUNDARY }).count()) out.push(`${label} shows the error boundary`);
  if (!(await page.locator(HEADINGS).first().isVisible().catch(() => false))) out.push(`${label} rendered no heading`);
  if (f.pageErrors.length) out.push(`${label}: page error ${f.pageErrors[0]}`);
  if (f.failedRequests.length) out.push(`${label}: failed requests ${f.failedRequests.slice(0, 3).join(", ")}`);
  if (f.cspViolations.length) out.push(`${label}: CSP ${f.cspViolations.slice(0, 2).join(", ")}`);
  const broken = await brokenText(page).catch(() => [] as string[]);
  if (broken.length) out.push(`${label}: broken text "${broken[0]}"`);
  return out;
}

/** Load a page the way a person does: the document, then the client fetches that fill it. */
export async function open(page: Page, path: string): Promise<number> {
  // Not "networkidle": the dashboard keeps an event stream open, so the network
  // is never idle. Load, then a heading, then a short settle for client data.
  const response = await page.goto(path, { waitUntil: "load" });
  await page.locator(HEADINGS).first().waitFor({ state: "visible", timeout: 20_000 }).catch(() => {});
  await page.waitForTimeout(2_500);
  return response?.status() ?? 0;
}
