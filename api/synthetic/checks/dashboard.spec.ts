/**
 * dashboard — every page of the signed-in dashboard renders for a customer.
 *
 * The list is every dashboard page in the code (manifest/pages.json). Pages
 * with an id in the path are opened at one of the account's own (an
 * instance), or at a launch plan this check creates (a quote: no hold, no
 * charge) and revokes. The admin pages, opened as the customer, are the
 * admin-pages check's: a leak there is critical, a broken page here is not.
 *
 * Runs on the session the login check saved; skipped when sign-in broke.
 */
import { test, json } from "../lib/api";
import { listed, pages } from "../lib/sweep";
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
        // Through /login at any point: the login page may send a signed-in
        // visitor on to /dashboard, which hides the bounce in where it landed.
        if (result.landed.startsWith("/login") || result.visited.some((p) => p.startsWith("/login")))
          broken.push(`${path} sent a signed-in customer to the login page`);
        else if (result.landed && result.landed !== path) notes.push(`${path} → ${result.landed}`);
      }
    }
  } finally {
    if (planId) await session.api.post(`/api/v1/launch-plans/${planId}/revoke`, { data: { reason: "synthetic monitor cleanup" } });
  }
  if (notes.length) test.info().annotations.push({ type: "redirected or not opened", description: listed(notes) });
  expectNone(broken, `${broken.length} problems on ${opened} pages: ${listed(broken, 4)}`);
});
