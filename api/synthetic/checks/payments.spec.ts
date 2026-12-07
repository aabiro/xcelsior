/**
 * payments — the payment providers' webhooks are live and verify signatures.
 *
 * A top-up is credited when Stripe or PayPal calls back. If the signing secret
 * goes missing (a bad deploy, a rotated key not copied over), every callback
 * is refused with 503, nobody is credited for what they paid, and nothing on
 * the site looks wrong. A webhook that accepts an unsigned request is worse:
 * anyone can credit any wallet.
 *
 * Each probe sends a well-formed but unsigned event, so the only correct
 * answer is a 400 from signature verification: 503 means the provider is not
 * configured, 2xx means an unsigned event was accepted. Nothing is credited
 * and no event is processed.
 *
 * A PayPal webhook registered under the wrong id refuses real events exactly
 * as it refuses this forged one, so the probe cannot see it. The server asks
 * the providers instead (GET /api/billing/webhooks/health, a verdict cached
 * ten minutes) and the last test reads that.
 */
import { test, expect, json } from "../lib/api";
import { expectNone } from "../lib/problems";

const EVENT = { id: "evt_synthetic_monitor", type: "synthetic.monitor.probe", data: { object: {} } };
const UNSIGNED_STRIPE = { "Stripe-Signature": "t=1,v1=0000000000000000000000000000000000000000000000000000000000000000" };

type Probe = { name: string; path: string; headers: Record<string, string>; configured?: () => Promise<boolean> };

test("every payment webhook refuses an unsigned event, and none is unconfigured", async ({ session }) => {
  const probes: Probe[] = [
    { name: "Stripe (wallet top-ups)", path: "/api/providers/webhook", headers: UNSIGNED_STRIPE },
    { name: "Stripe Connect (host payouts)", path: "/api/connect/webhooks", headers: UNSIGNED_STRIPE },
    {
      name: "PayPal",
      path: "/api/billing/paypal/webhook",
      headers: {
        "paypal-transmission-id": "synthetic-monitor",
        "paypal-transmission-time": new Date().toISOString(),
        "paypal-transmission-sig": "c3ludGhldGlj",
        "paypal-cert-url": "https://api.paypal.com/v1/notifications/certs/CERT-synthetic",
        "paypal-auth-algo": "SHA256withRSA",
      },
      configured: async () => {
        const res = await session.anon.get("/api/billing/paypal/enabled");
        return res.ok() && Boolean(((await res.json()) as { enabled?: boolean }).enabled);
      },
    },
  ];
  const wrong: string[] = [];
  for (const probe of probes) {
    if (probe.configured && !(await probe.configured())) {
      test.info().annotations.push({ type: "not configured", description: `${probe.name} is switched off` });
      continue;
    }
    const res = await session.anon.post(probe.path, { data: EVENT, headers: probe.headers });
    const status = res.status();
    const detail = (await res.text()).slice(0, 120);
    if (status === 400) continue;
    if (status < 300) wrong.push(`${probe.name} ACCEPTED an unsigned event (${status})`);
    else if (status === 503) wrong.push(`${probe.name} is not configured on production (503: ${detail})`);
    else wrong.push(`${probe.name} answered ${status} instead of refusing the signature: ${detail}`);
  }
  expectNone(wrong, "payment webhooks that would lose or forge money");
});

test("the Wise payout webhook is refused cleanly", async ({ session }) => {
  const res = await session.anon.post("/api/billing/wise/webhook", {
    data: { event_type: "synthetic.monitor.probe" },
    headers: { "X-Signature-SHA256": "c3ludGhldGlj" },
  });
  const detail = (await res.text()).slice(0, 120);
  if (res.status() === 503 && /not configured/i.test(detail)) {
    test.info().annotations.push({ type: "not configured", description: "Wise payouts are not configured" });
    return;
  }
  expect(res.status(), `Wise webhook: ${detail}`).toBeGreaterThanOrEqual(400);
  expect(res.status(), `Wise webhook: ${detail}`).toBeLessThan(500);
});

/** What each provider must say about its webhook. "off": the provider is not configured, an owner's choice. */
const HEALTHY: Record<string, string[]> = { paypal: ["verified", "off"], wise: ["subscribed", "off"] };

test("each payment provider will deliver its webhooks here", async ({ session }) => {
  const health = await json<Record<string, string>>(await session.anon.get("/api/billing/webhooks/health"));
  const wrong: string[] = [];
  for (const [provider, fine] of Object.entries(HEALTHY)) {
    const verdict = health[provider] ?? "absent";
    if (verdict === "off") test.info().annotations.push({ type: "not configured", description: `${provider} is switched off` });
    if (!fine.includes(verdict)) wrong.push(`${provider} webhook: ${verdict}`);
  }
  expectNone(wrong, "payment webhooks the provider would not deliver here");
});
