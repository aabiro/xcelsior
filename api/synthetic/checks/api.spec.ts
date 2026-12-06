/**
 * api — every GET route a customer or a visitor uses still answers the way it
 * did: no server errors, nothing that worked now refused or missing, nothing
 * slow enough to time out.
 *
 * The vital checks follow the main journeys closely; this one is broad
 * instead. Every user and public GET route in the API (manifest/routes.json)
 * is called as the test account, and every public one as a stranger, and each
 * answer is compared with what production answered when it was last learned
 * (manifest/expected-status.json). `{customer_id}` routes are called with the
 * account's own id, which must keep working; other routes with an id in the
 * path are the exposure check's (called with an id that belongs to nobody).
 */
import { test, expect } from "../lib/api";
import { call, judge, learning, listed, probes, record, swept, type Answer, type Persona } from "../lib/sweep";
import { expectNone } from "../lib/problems";

async function sweep(persona: Persona, http: Parameters<typeof call>[0], own: { customerId: string }, kinds: string[]) {
  const answers: Answer[] = [];
  for (const route of swept.filter((r) => kinds.includes(r.kind))) {
    for (const probe of probes(route, own)) {
      // Another tenant's id is the exposure check's question, not this one's.
      if (persona === "customer" && probe.foreign) continue;
      answers.push(await call(http, probe));
    }
  }
  if (learning) {
    record(persona, answers);
    return;
  }
  const broken: string[] = [];
  const unlearned: string[] = [];
  for (const answer of answers) {
    const verdict = judge(persona, answer);
    if (verdict.health) broken.push(verdict.health);
    if (verdict.unlearned) unlearned.push(answer.probe.key);
  }
  const slowest = [...answers].sort((a, b) => b.ms - a.ms).slice(0, 3);
  test.info().annotations.push({ type: "slowest", description: slowest.map((a) => `${a.probe.key} ${a.ms} ms`).join(", ") });
  if (unlearned.length) test.info().annotations.push({ type: "unlearned", description: listed(unlearned) });
  expectNone(broken, `${broken.length} of ${answers.length} calls: ${listed(broken, 4)}`);
}

test("every route the dashboard and the API clients use answers as it did", async ({ session }) => {
  test.setTimeout(360_000);
  await sweep("customer", session.api, session, ["user", "public"]);
});

test("every public route answers a stranger as it did", async ({ session }) => {
  test.setTimeout(180_000);
  await sweep("anon", session.anon, session, ["public"]);
});
