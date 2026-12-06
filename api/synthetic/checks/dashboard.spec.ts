/**
 * dashboard — every page of the signed-in dashboard renders for a customer,
 * and the admin pages show a customer nothing.
 *
 * The list is every dashboard page in the code (manifest/pages.json). Pages
 * with an id in the path are opened at one of the account's own (an
 * instance), or at a launch plan this check creates (a quote: no hold, no
 * charge) and revokes. The admin pages are opened as the customer too: they
 * must not load any admin data (no admin API call may answer 2xx), whatever
 * they render.
 *
 * Runs on the session the login check saved; skipped when sign-in broke.
 */
import { test, expect, json } from "../lib/api";
import { listed, pages, routes } from "../lib/sweep";
import { sample, visit } from "../lib/pages";
import { expectNone } from "../lib/problems";

test("every dashboard page renders for a signed-in customer", async ({ context, session }) => {
  test.setTimeout(600_000);
  const broken: string[] = [];
  const notes: string[] = [];
  let opened = 0;
  let planId = "";
  try {
    for (const entry of pages.filter((p) => p.kind === "dashboard")) {
      let paths = [entry.path];
      if (entry.sample?.plan) {
        const gpus = await json<{ gpus: Array<{ gpu_model: string; count_available: number }> }>(await session.anon.get("/api/v2/gpu/available"));
        const gpu = gpus.gpus.find((g) => g.count_available > 0) ?? gpus.gpus[0];
        const plan = await json<{ plan_id: string }>(
          await session.api.post("/api/v1/launch-plans", {
            data: { name: "synthetic-monitor-page", gpu_model: gpu?.gpu_model ?? "RTX 2060", num_gpus: 1 },
          }),
        );
        planId = plan.plan_id;
        paths = [entry.path.replace("[planId]", planId)];
      } else if (entry.sample) {
        const found = await sample(entry, context, session.api);
        if (found.none) notes.push(`${entry.path} (${found.none})`);
        paths = found.paths;
      }
      for (const path of paths) {
        opened++;
        const result = await visit(context, path);
        broken.push(...result.problems);
        if (result.landed.startsWith("/login")) broken.push(`${path} sent a signed-in customer to the login page`);
        else if (result.landed && result.landed !== path) notes.push(`${path} → ${result.landed}`);
      }
    }
  } finally {
    if (planId) await session.api.post(`/api/v1/launch-plans/${planId}/revoke`, { data: { reason: "synthetic monitor cleanup" } });
  }
  if (notes.length) test.info().annotations.push({ type: "redirected or not opened", description: listed(notes) });
  expectNone(broken, `${broken.length} problems on ${opened} pages: ${listed(broken, 4)}`);
});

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
