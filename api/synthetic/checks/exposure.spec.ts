/**
 * exposure — nothing a stranger was refused now answers them, no admin or
 * machine route answers a customer, and no customer reads another's records.
 *
 * Every GET route in the API (api/synthetic/manifest/routes.json, generated
 * from the code) is called with no credentials; every admin and machine
 * route, and every route with an id in its path (with an id that belongs to
 * nobody), with the test account's. Each answer is compared with what production
 * answered when it was last learned (manifest/expected-status.json). A route
 * that refused a stranger and now answers, a route nobody reviewed that
 * answers a stranger, or an admin route that answers a customer is a hole an
 * attacker finds before we do. Routes with an id are called with an id that
 * belongs to nobody, and `{customer_id}` routes also with the test account's
 * own id (which a stranger must still be refused).
 *
 * Only GET. See lib/sweep.ts for why.
 */
import { test, expect } from "../lib/api";
import { call, judge, learning, listed, probes, record, swept, type Answer } from "../lib/sweep";
import { expectNone } from "../lib/problems";

test("a stranger is refused everywhere a stranger was refused", async ({ session }) => {
  test.setTimeout(360_000);
  const answers: Answer[] = [];
  for (const route of swept) for (const probe of probes(route, session)) answers.push(await call(session.anon, probe));
  if (learning) return record("anon", answers);
  const holes: string[] = [];
  const unlearned: string[] = [];
  for (const answer of answers) {
    const verdict = judge("anon", answer);
    if (verdict.exposure) holes.push(verdict.exposure);
    // A stranger making a guarded route fail is this check's business too:
    // the failure happens before, or instead of, the refusal.
    else if (verdict.health && answer.probe.route.kind !== "public") holes.push(verdict.health);
    if (verdict.unlearned) unlearned.push(answer.probe.key);
  }
  if (unlearned.length) test.info().annotations.push({ type: "unlearned", description: listed(unlearned) });
  expectNone(holes, `${holes.length} of ${answers.length} anonymous calls: ${listed(holes, 4)}`);
});

test("a customer reaches no admin route and no one else's records", async ({ session }) => {
  test.setTimeout(300_000);
  // Every admin and machine route, and every other route with an id in its
  // path called with an id that belongs to nobody (a cross-tenant read).
  const answers: Answer[] = [];
  for (const route of swept) {
    const privileged = route.kind === "admin" || route.kind === "machine";
    for (const probe of probes(route, session)) {
      if (privileged || probe.foreign) answers.push(await call(session.api, probe));
    }
  }
  if (learning) return record("customer", answers);
  const holes: string[] = [];
  const unlearned: string[] = [];
  for (const answer of answers) {
    const verdict = judge("customer", answer);
    const privileged = answer.probe.route.kind === "admin" || answer.probe.route.kind === "machine";
    if (verdict.exposure) holes.push(verdict.exposure);
    else if (verdict.health && privileged) holes.push(verdict.health);
    if (verdict.unlearned) unlearned.push(answer.probe.key);
  }
  if (unlearned.length) test.info().annotations.push({ type: "unlearned", description: listed(unlearned) });
  expectNone(holes, `${holes.length} of ${answers.length} calls: ${listed(holes, 4)}`);
});
