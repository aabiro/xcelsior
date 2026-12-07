/**
 * admin-pages — the admin pages, opened by a customer, load no admin data.
 *
 * Every admin page in the code (manifest/pages.json, kind "admin") is opened
 * in the customer's browser session. Whatever the page renders, no admin API
 * call it makes may answer 2xx: that would be admin data in a customer's
 * browser, a breach even when the page hides it. A 5xx from an admin route
 * is reported too: the route got past its guard far enough to fail.
 *
 * Split from the dashboard check on 2026-12-06 so that a leak pages someone
 * (this check is critical) while a broken dashboard page stays a warning.
 * Runs on the session the login check saved; skipped when sign-in broke.
 */
import { test } from "../lib/api";
import { pages, routes } from "../lib/sweep";
import { visit } from "../lib/pages";
import { expectNone } from "../lib/problems";

test("the admin pages load no admin data for a customer", async ({ context }) => {
  test.setTimeout(240_000);
  const admin = routes
    .filter((r) => r.kind === "admin")
    .map((r) => new RegExp("^" + r.path.replace(/\{[^}]+:path\}/g, ".+").replace(/\{[^}]+\}/g, "[^/]+") + "$"));
  const leaked: string[] = [];
  for (const entry of pages.filter((p) => p.kind === "admin")) {
    const result = await visit(context, entry.path);
    for (const res of result.responses) {
      if (res.status < 300 && admin.some((re) => re.test(res.path))) leaked.push(`${entry.path} loaded ${res.path} (${res.status})`);
      if (res.status >= 500) leaked.push(`${entry.path}: ${res.path} answered ${res.status}`);
    }
  }
  expectNone(leaked, "admin data or server errors on admin pages opened by a customer");
});
