/**
 * topup — a customer can pay by card and the wallet is credited.
 *
 * Paying is the step every customer takes before anything else, and nothing
 * else in the monitor makes a payment. This check pays through the real path:
 * a new synthetic account (the registration check's kind: the server's
 * synthetic key and a synthetic-canary+<id>@example.com address) completes its
 * billing address, asks /api/billing/payment-intent for a $5 top-up, pays it
 * with Stripe's test Visa card, and waits for Stripe's webhook to credit the
 * wallet. Then it deletes the account.
 *
 * No real money moves. For a synthetic account, and only for one, the server
 * creates the payment in Stripe's test mode and applies that account's
 * test-mode webhook (billing/stripe_connect.py, `stripe_for_customer`); the
 * credit is recorded as a credit, never as a deposit, so it is not revenue and
 * does not count toward FINTRAC's 24-hour total. The check confirms with the
 * test-mode publishable key (SYNTHETIC_STRIPE_TEST_PUBLISHABLE_KEY), and only
 * after the server said the payment is in test mode, so a server that would
 * have taken the payment live is caught before anything is paid. A live key
 * here is refused.
 *
 * It runs every SYNTHETIC_TOPUP_EVERY_HOURS hours (default 6), one hour after
 * the registration check's hours, in the first half of the hour, and on every
 * run started by hand. It skips without the sign-up key or the publishable key.
 */
import { randomBytes } from "node:crypto";
import { test, expect, json, mask } from "../lib/api";
import { settings } from "../lib/env";

const KEY = (process.env.SYNTHETIC_SIGNUP_KEY ?? "").trim();
const PUBLISHABLE = (process.env.SYNTHETIC_STRIPE_TEST_PUBLISHABLE_KEY ?? "").trim();
const EVERY_HOURS = Math.max(1, Number(process.env.SYNTHETIC_TOPUP_EVERY_HOURS || 6));
const AMOUNT_CAD = 5;

function due(now = new Date()): boolean {
  if (process.env.SYNTHETIC_CANARY_NOW === "1") return true;
  return (now.getUTCHours() + 24 - 1) % EVERY_HOURS === 0 && now.getUTCMinutes() < 30;
}

type Intent = { stripe_intent_id?: string; client_secret?: string; test_mode?: boolean; credit_amount_cad?: number };

test("a new account pays by card and its wallet is credited", async ({ playwright }) => {
  test.skip(!KEY, "no synthetic sign-up key (SYNTHETIC_SIGNUP_KEY): without it the account would be a real one");
  test.skip(!PUBLISHABLE, "no test-mode publishable key (SYNTHETIC_STRIPE_TEST_PUBLISHABLE_KEY)");
  test.skip(!due(), `the top-up canary runs every ${EVERY_HOURS} h, an hour after the registration check`);
  expect(PUBLISHABLE.startsWith("pk_test_"), "SYNTHETIC_STRIPE_TEST_PUBLISHABLE_KEY is not a test-mode key").toBe(true);
  test.setTimeout(6 * 60_000);
  mask(KEY);

  const id = randomBytes(8).toString("hex");
  const email = `synthetic-canary+${id}@example.com`;
  const password = `Synthetic-${randomBytes(12).toString("base64url")}-Aa9!`;
  mask(password);
  const anon = await playwright.request.newContext({
    baseURL: settings.baseUrl,
    extraHTTPHeaders: { "X-Xcelsior-Synthetic": "1" },
  });
  const stripe = await playwright.request.newContext({ baseURL: "https://api.stripe.com" });
  let token = "";
  let deleted = false;
  try {
    const signup = await json<{ synthetic?: boolean; verification_token?: string }>(
      await anon.post("/api/auth/register", {
        data: { email, password, name: "Synthetic monitor" },
        headers: { "X-Xcelsior-Synthetic-Signup": KEY },
      }),
      200,
      "signing up",
    );
    expect(signup.synthetic, "the server took the sign-up as a real one, so this account would pay live").toBe(true);
    mask(signup.verification_token);
    const verified = await json<{ access_token?: string }>(
      await anon.post("/api/auth/verify-email", { data: { token: signup.verification_token } }),
      200,
      "verifying the address",
    );
    token = verified.access_token ?? "";
    expect(token, "verifying the address did not sign the customer in").toBeTruthy();
    mask(token);
    const auth = { Authorization: `Bearer ${token}` };
    const me = await json<{ user?: { customer_id?: string } }>(
      await anon.get("/api/auth/me", { headers: auth }),
      200,
      "reading the new account",
    );
    const customerId = me.user?.customer_id ?? "";
    expect(customerId, "the new account has no customer id").toBeTruthy();

    // Tax is worked out from the account's address, so a payment needs one.
    // Toronto City Hall: a public address, never a customer's.
    await json(
      await anon.patch("/api/auth/me", {
        headers: auth,
        data: {
          account_type: "individual",
          country: "CA",
          province: "ON",
          address_line1: "100 Queen St W",
          city: "Toronto",
          postal_code: "M5H 2N2",
        },
      }),
      200,
      "saving the billing address",
    );

    const { intent } = await json<{ intent: Intent }>(
      await anon.post("/api/billing/payment-intent", {
        headers: auth,
        data: { customer_id: customerId, amount_cad: AMOUNT_CAD, description: "Compute credits" },
      }),
      200,
      "asking for a card payment",
    );
    mask(intent.client_secret);
    expect(
      intent.test_mode,
      "the server made this synthetic account's payment in live mode; nothing was paid",
    ).toBe(true);
    expect(intent.stripe_intent_id ?? "", "the payment has no Stripe id").toMatch(/^pi_/);
    expect(intent.credit_amount_cad, "the payment credits another amount").toBe(AMOUNT_CAD);

    // What Stripe.js does in a browser: confirm with the publishable key.
    const confirmed = await json<{ status?: string; livemode?: boolean }>(
      await stripe.post(`/v1/payment_intents/${intent.stripe_intent_id}/confirm`, {
        headers: { Authorization: `Bearer ${PUBLISHABLE}` },
        form: {
          client_secret: intent.client_secret ?? "",
          payment_method: "pm_card_visa",
          return_url: `${settings.baseUrl}/dashboard/billing`,
        },
      }),
      200,
      "paying with Stripe's test card",
    );
    expect(confirmed.livemode, "Stripe took a live payment").toBe(false);
    expect(confirmed.status, "Stripe did not take the test card's payment").toBe("succeeded");

    // Stripe's webhook credits the wallet, usually within seconds.
    let balance = 0;
    const by = Date.now() + 3 * 60_000;
    while (Date.now() < by) {
      const { wallet } = await json<{ wallet: { balance_micros: number } }>(
        await anon.get(`/api/billing/wallet/${customerId}`, { headers: auth }),
        200,
        "reading the wallet",
      );
      balance = wallet.balance_micros;
      if (balance >= AMOUNT_CAD * 1_000_000) break;
      await new Promise((r) => setTimeout(r, 5_000));
    }
    expect(balance, "three minutes after Stripe took the payment, the wallet was not credited").toBe(
      AMOUNT_CAD * 1_000_000,
    );

    const removal = await anon.delete("/api/auth/me", { headers: { ...auth, "Idempotency-Key": `synthetic-topup-${id}` } });
    expect(removal.status(), `deleting the account answered ${removal.status()}`).toBe(202);
    deleted = true;
  } finally {
    if (token && !deleted) {
      await anon.delete("/api/auth/me", {
        headers: { Authorization: `Bearer ${token}`, "Idempotency-Key": `synthetic-topup-${id}` },
      });
    }
    await stripe.dispose();
    await anon.dispose();
  }
});
