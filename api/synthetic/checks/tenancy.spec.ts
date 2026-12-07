/**
 * tenancy — one customer cannot reach another's records, tried with a real
 * second customer's ids.
 *
 * The exposure check calls every id-bearing route with an id that belongs to
 * nobody. That cannot catch a guard that checks the record exists but not who
 * owns it: nobody's id is refused for not existing either way. So a second
 * test customer (site-audit-b@xcelsior.ca, tenant B) makes a launch plan (a
 * quote: no hold, no charge), and the test account (A) calls, with B's ids,
 * every customer route that refused nobody's id: wallet, ledger, invoices,
 * usage, free credits, privacy consent and configuration, the plan. Each must
 * be refused. B calls the same URLs first, as the control: a route B cannot
 * read either proves nothing and is listed as unproven, never passed.
 *
 * Then A tries to revoke B's plan (must be refused) and B's plan must still be
 * a quote. B revokes it in a `finally`.
 *
 * GET only, except that one revoke, which production must refuse; if a guard
 * broke, the damage is a revoked quote on the test customer.
 */
import { test, expect, json, tenantB, type Tenant } from "../lib/api";
import { call, classOf, expectedFor, listed, swept, type Probe, type Route } from "../lib/sweep";
import { expectNone } from "../lib/problems";

/** B's ids by route parameter. Anything else (a host, a team B is not in) cannot be filled. */
function fills(b: Tenant, planId: string): Record<string, string> {
  return { customer_id: b.customerId, entity_id: b.customerId, org_id: b.customerId, plan_id: planId };
}

/** Customer routes that refused an id belonging to nobody, called with B's ids instead. */
function probesFor(b: Tenant, planId: string): Probe[] {
  const values = fills(b, planId);
  const out: Probe[] = [];
  for (const route of swept.filter((r: Route) => r.kind === "user" && r.params)) {
    const names = [...route.path.matchAll(/\{([^}:]+)(:path)?\}/g)].map((m) => m[1]);
    if (!names.length || !names.every((n) => n in values)) continue;
    // Only routes that refuse a stranger's id: one that answers it on purpose
    // (a reputation score) is not private, and the exposure check owns it.
    const learned = expectedFor("customer", `GET ${route.path}`);
    if (!learned || !learned.every((s) => ["denied", "refused"].includes(classOf(s)))) continue;
    const url = route.path.replace(/\{([^}:]+)(:path)?\}/g, (_m, name: string) => encodeURIComponent(values[name]));
    out.push({ key: `GET ${route.path}`, url, route, foreign: true });
  }
  return out;
}

test("a customer cannot read or change another customer's records", async ({ session, playwright }) => {
  test.setTimeout(240_000);
  const b = await tenantB(playwright);
  expect(b.customerId, "the second customer signed in without a customer id").toBeTruthy();
  expect(b.customerId, "the second customer is the test account itself").not.toBe(session.customerId);
  const plan = await json<{ plan_id: string; status: string }>(
    await b.api.post("/api/v1/launch-plans", { data: { name: "synthetic-monitor-tenancy", gpu_model: "RTX 2060", num_gpus: 1 } }),
    [200, 201],
    "the second customer's launch plan",
  );
  try {
    const holes: string[] = [];
    const unproven: string[] = [];
    let proven = 0;
    for (const probe of probesFor(b, plan.plan_id)) {
      const own = await call(b.api, probe);
      const theirs = await call(session.api, probe);
      const label = `customer GET ${probe.route.path} with another customer's id → ${theirs.status || "no answer"}`;
      if (classOf(theirs.status) === "ok" || classOf(theirs.status) === "redirect") {
        holes.push(`${label}: another customer's record answered`);
      } else if (theirs.status === 0 || theirs.status >= 500) {
        holes.push(`${label}: failed instead of refusing`);
      } else if (classOf(own.status) !== "ok") {
        unproven.push(`${probe.route.path} (the owner got ${own.status || "no answer"})`);
      } else {
        proven++;
      }
    }
    // The plan: another customer's revoke must be refused and change nothing.
    const revoke = await session.api.post(`/api/v1/launch-plans/${plan.plan_id}/revoke`, {
      data: { reason: "synthetic monitor: another customer must not revoke this" },
    });
    if (revoke.status() < 300) holes.push(`customer POST /api/v1/launch-plans/{plan_id}/revoke with another customer's plan → ${revoke.status()}: revoked it`);
    else if (revoke.status() >= 500) holes.push(`customer POST /api/v1/launch-plans/{plan_id}/revoke with another customer's plan → ${revoke.status()}`);
    const after = await json<{ plan: { status: string } }>(await b.api.get(`/api/v1/launch-plans/${plan.plan_id}`));
    if (after.plan.status !== "quoted") holes.push(`another customer's revoke changed the plan to ${after.plan.status}`);

    test.info().annotations.push({ type: "proven", description: `${proven} routes refused another customer's real id` });
    if (unproven.length) test.info().annotations.push({ type: "unproven", description: listed(unproven) });
    // A run that proves nothing is not a pass: the routes or the ids changed.
    if (!holes.length) expect(proven, `no route proven: the owner could not read its own records (${listed(unproven, 4)})`).toBeGreaterThanOrEqual(5);
    expectNone(holes, `${holes.length} cross-customer reads or writes answered: ${listed(holes, 4)}`);
  } finally {
    await b.api.post(`/api/v1/launch-plans/${plan.plan_id}/revoke`, { data: { reason: "synthetic monitor cleanup" } });
    await b.api.dispose();
  }
});
